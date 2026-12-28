"""Promotions, feedback, notifications, audit log, exports, settings, accounts, model and system."""

import hmac
from datetime import date, timedelta
from typing import Annotated, Any, Literal
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import JSONResponse, Response

from .auth import EVERYONE, LEADS, OWNER_ONLY, User
from .dates import DateRange, now, today
from .db import Db, between
from .errors import Problem
from .exports import to_csv, to_pdf
from .forecasting import forecast_days
from .model_store import INFO
from .notify import TYPES
from .planning import department_name
from .routes_plan import audit_entries
from .routes_team import load_shifts
from .schemas import FeedbackBody, InviteBody, PreferencesBody, PromotionBody, SettingsBody, StaffingRulesBody, UserPatch, VersionBody
from .settings_store import list_settings, load_resort, save_settings

router = APIRouter()
Lead = Annotated[User, Depends(LEADS)]
Owner = Annotated[User, Depends(OWNER_ONLY)]
Anyone = Annotated[User, Depends(EVERYONE)]
PROMO = "id,title,description,start_date,end_date,discount_percent,room_types,is_active"
FEEDBACK = "id,date,guest_name,rating,comment,sentiment,source"


def log_event(request: Request, user: User, action: str, details: dict[str, Any]) -> None:
    """For actions that change no table (downloads, reset links). Service key: people may never write to the log themselves.
    If the log cannot be written, the action stops."""
    request.app.state.service.insert_quiet(
        "audit_log", {"admin_email": user.email, "actor_id": user.user_id, "actor_role": user.role, "action": action, "details": details}
    )


# Promotions ----------------------------------------------------------------------------------------


def _promo(body: PromotionBody) -> dict[str, Any]:
    if body.end_date < body.start_date:
        raise Problem("invalid", "Please check the marked fields.", {"end_date": "The end date is before the start date."})
    return body.model_dump(mode="json")


@router.get("/promotions")
def promotions(user: Lead):
    return {"promotions": user.db.select("promotions", PROMO, order="start_date.desc,id.desc")}


@router.post("/promotions")
def add_promotion(body: PromotionBody, user: Lead):
    return {"id": user.db.insert("promotions", _promo(body))[0]["id"]}


@router.put("/promotions/{promotion_id}")
def change_promotion(promotion_id: int, body: PromotionBody, user: Lead):
    if not user.db.update("promotions", _promo(body), [("id", f"eq.{promotion_id}")]):
        raise Problem("not_found", "This promotion does not exist.")
    return {"ok": True}


@router.delete("/promotions/{promotion_id}")
def delete_promotion(promotion_id: int, user: Lead):
    if not user.db.delete("promotions", [("id", f"eq.{promotion_id}")]):
        raise Problem("not_found", "This promotion does not exist.")
    return {"ok": True}


# Feedback ------------------------------------------------------------------------------------------


@router.get("/feedback")
def feedback(span: DateRange, user: Lead, sentiment: Literal["positive", "neutral", "negative"] | None = None):
    filters = between("date", *span) + ([("sentiment", f"eq.{sentiment}")] if sentiment else [])
    return {"feedback": user.db.select("feedback", FEEDBACK, filters, order="date.desc,id.desc")}


@router.post("/feedback")
def add_feedback(body: FeedbackBody, request: Request, user: Lead):
    if body.date > today():
        raise Problem("invalid", "Please check the marked fields.", {"date": "Choose today or an earlier day."})
    row = user.db.insert("feedback", {**body.model_dump(mode="json"), "guest_name": body.guest_name or None})[0]
    if body.sentiment == "negative":
        notifier = request.app.state.notifier
        notifier.send(
            notifier.leads(), "feedback_negative", "New negative feedback", f"A guest gave {body.rating} of 5 on {body.date}.", "/feedback?sentiment=negative"
        )
    return {"id": row["id"]}


# Notifications -------------------------------------------------------------------------------------


@router.get("/notifications")
def notifications(user: Anyone, limit: Annotated[int, Query(ge=1, le=200)] = 50):
    own = [("user_id", f"eq.{user.user_id}")]
    return {"unread": user.db.count("notifications", [*own, ("is_read", "eq.false")]),
            "notifications": user.db.select("notifications", "id,type,title,message,related_url,is_read,created_at", own, order="created_at.desc,id.desc", limit=limit)}  # fmt: skip


# The fixed addresses come before the ones with {notification_id}, or "clear-all" would be read as an id.
@router.put("/notifications/read-all")
def read_all(user: Anyone):
    user.db.update("notifications", {"is_read": True}, [("user_id", f"eq.{user.user_id}"), ("is_read", "eq.false")])
    return {"ok": True}


@router.delete("/notifications/clear-all")
def clear_read(user: Anyone):
    return {"ok": True, "removed": len(user.db.delete("notifications", [("user_id", f"eq.{user.user_id}"), ("is_read", "eq.true")]))}


@router.put("/notifications/{notification_id}/read")
def read_one(notification_id: int, user: Anyone):
    if not user.db.update("notifications", {"is_read": True}, [("id", f"eq.{notification_id}"), ("user_id", f"eq.{user.user_id}")]):
        raise Problem("not_found", "This notification does not exist.")
    return {"ok": True}


@router.delete("/notifications/{notification_id}")
def delete_notification(notification_id: int, user: Anyone):
    if not user.db.delete("notifications", [("id", f"eq.{notification_id}"), ("user_id", f"eq.{user.user_id}")]):
        raise Problem("not_found", "This notification does not exist.")
    return {"ok": True}


@router.get("/notification-preferences")
def preferences(request: Request, user: Anyone):
    saved = {
        r["notification_type"]: r
        for r in user.db.select(
            "notification_preferences", "notification_type,is_enabled,channel", [("user_id", f"eq.{user.user_id}")], order="notification_type"
        )
    }
    kinds = ["schedule_published"] if user.role == "staff" else list(TYPES)
    return {"preferences": [{"notification_type": k, "label": TYPES[k], "is_enabled": saved.get(k, {}).get("is_enabled", True), "channel": saved.get(k, {}).get("channel", "in_app")} for k in kinds],
            "email_available": request.app.state.mailer.enabled}  # fmt: skip


@router.put("/notification-preferences")
def save_preferences(body: PreferencesBody, user: Anyone):
    # One by one: the unique rule covers only rows with a user, which "on conflict" cannot name.
    for p in body.preferences:
        row = {"is_enabled": p.is_enabled, "channel": p.channel}
        if not user.db.update("notification_preferences", row, [("user_id", f"eq.{user.user_id}"), ("notification_type", f"eq.{p.notification_type}")]):
            user.db.insert("notification_preferences", {**row, "user_id": user.user_id, "notification_type": p.notification_type})
    return {"ok": True}


# Audit log and exports -----------------------------------------------------------------------------


@router.get("/audit-log")
def audit_log(user: Lead, start_date: date | None = None, end_date: date | None = None, actor: Annotated[str | None, Query(max_length=200)] = None,
              action: Annotated[str | None, Query(max_length=80, pattern=r"^[a-z_.]+$")] = None, limit: Annotated[int, Query(ge=1, le=200)] = 50, offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0):  # fmt: skip
    filters = []
    if start_date:
        filters.append(("created_at", f"gte.{start_date}T00:00:00+03:00"))
    if end_date:
        filters.append(("created_at", f"lt.{end_date + timedelta(days=1)}T00:00:00+03:00"))
    if actor:
        filters.append(("admin_email", f"eq.{actor}"))
    if action:
        filters.append(("action", f"like.{action}*"))
    return {"total": user.db.count("audit_log", filters), "entries": audit_entries(user.db, filters, limit, offset)}


@router.get("/exports/{kind}")
def export(kind: Literal["forecast", "occupancy", "schedule", "feedback", "promotions"], request: Request, span: DateRange, user: Lead,
           format: Literal["csv", "pdf"] = "csv"):  # fmt: skip
    start, end = span
    db = user.db
    if kind == "forecast":
        rows = [{**d, "source": "Set by manager" if d["source"] == "manager" else "Forecast", "demand": {"low": "Quiet", "medium": "Normal", "high": "Busy"}.get(d["demand"]), "events": ", ".join(d["events"]), "holiday": d["holiday"]["name"] if d["holiday"] else None}
                for d in forecast_days(db, request.app.state.models.need(), load_resort(db), start, end)]  # fmt: skip
        cols = [
            ("date", "Date"),
            ("weekday", "Day"),
            ("rooms", "Rooms expected"),
            ("lower", "Low"),
            ("upper", "High"),
            ("occupancy_pct", "Occupancy %"),
            ("demand", "Demand"),
            ("source", "Source"),
            ("holiday", "Holiday"),
            ("events", "Events"),
        ]
        title = "Forecast"
    elif kind == "occupancy":
        rows, title = db.select("daily_occupancy", "date,rooms_sold,adr", between("date", start, end), order="date"), "Actual rooms sold"
        cols = [("date", "Date"), ("rooms_sold", "Rooms sold"), ("adr", "Average rate")]
    elif kind == "schedule":
        rows, title = load_shifts(db, start, end)[0], "Staff schedule"
        rows = [{**r, "status": r["status"].capitalize(), "department": department_name(r["department"])} for r in rows]
        cols = [("date", "Date"), ("shift_start", "Start"), ("shift_end", "End"), ("staff_name", "Name"), ("department", "Department"), ("status", "Status")]
    elif kind == "feedback":
        rows, title = db.select("feedback", FEEDBACK, between("date", start, end), order="date,id"), "Guest feedback"
        cols = [("date", "Date"), ("guest_name", "Guest"), ("rating", "Rating"), ("sentiment", "Mood"), ("comment", "Comment"), ("source", "Source")]
    else:
        # Every promotion that is running on at least one of the chosen days.
        rows, title = db.select("promotions", PROMO, [("start_date", f"lte.{end}"), ("end_date", f"gte.{start}")], order="start_date,id"), "Promotions"
        cols = [
            ("title", "Title"),
            ("start_date", "Start"),
            ("end_date", "End"),
            ("discount_percent", "Discount %"),
            ("room_types", "Room types"),
            ("is_active", "Active"),
            ("description", "Description"),
        ]
    log_event(request, user, "export.downloaded", {"name": kind, "format": format, "start_date": str(start), "end_date": str(end), "rows": len(rows)})
    body = to_csv(cols, rows) if format == "csv" else to_pdf(f"Gezana Solution: {title}", f"{start} to {end}. Made on {today()}.", cols, rows)
    return Response(body, media_type="text/csv; charset=utf-8" if format == "csv" else "application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{kind}-{start}-to-{end}.{format}"'})  # fmt: skip


# Settings (owner) ----------------------------------------------------------------------------------


@router.get("/settings")
def settings(user: Owner):
    return {"settings": list_settings(user.db)}


@router.put("/settings")
def change_settings(body: SettingsBody, user: Owner):
    save_settings(user.db, body.settings, now().isoformat())
    return {"ok": True}


SUGGESTED = [("housekeeping", 15, 3), ("front_desk", 25, 2), ("f_and_b", 30, 2), ("maintenance", 50, 1)]


@router.get("/settings/staffing-rules")
def get_staffing_rules(user: Owner):
    rows = user.db.select(
        "staffing_rules", "department,guest_ratio,min_staff,max_staff,hourly_rate,rate_confirmed_at,required_role,is_active", order="department"
    )
    if not rows:
        return {
            "saved": False,
            "rules": [
                {
                    "department": d,
                    "guest_ratio": r,
                    "min_staff": m,
                    "max_staff": None,
                    "hourly_rate": None,
                    "rate_confirmed": False,
                    "required_role": None,
                    "is_active": True,
                }
                for d, r, m in SUGGESTED
            ],
        }
    return {
        "saved": True,
        "rules": [{**{k: v for k, v in r.items() if k != "rate_confirmed_at"}, "rate_confirmed": bool(r["rate_confirmed_at"])} for r in rows],
    }


@router.put("/settings/staffing-rules")
def save_staffing_rules(body: StaffingRulesBody, user: Owner):
    names = [r.department for r in body.rules]
    if len(set(names)) != len(names):
        raise Problem("invalid", "Each department can be in the list only once.")
    stamp = now().isoformat()
    user.db.upsert(
        "staffing_rules",
        [{**r.model_dump(exclude={"rate_confirmed"}), "rate_confirmed_at": stamp if r.hourly_rate is not None else None} for r in body.rules],
        "department",
    )
    return {"ok": True}


# Accounts (owner) ----------------------------------------------------------------------------------


def _auth_api(request: Request, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Supabase Auth admin calls. This is the one job that always needs the service key."""
    cfg = request.app.state.cfg
    try:
        res = request.app.state.http.request(
            method, f"{cfg.supabase_url}/auth/v1/admin/{path}", json=body, headers={"apikey": cfg.service_key, "Authorization": f"Bearer {cfg.service_key}"}
        )
    except httpx.HTTPError as exc:
        raise Problem("service_down", "The login service is not answering. Nothing was saved. Please try again.") from exc
    if res.status_code == 422:
        raise Problem("conflict", "There is already an account with this email.")
    if res.status_code >= 400:
        raise Problem("server_error", "The login service refused this. Nothing was saved.")
    return res.json() if res.content else {}


USER = "user_id,email,full_name,role,staff_id,is_active,created_at"


@router.get("/users")
def users(user: Owner):
    return {"users": user.db.select("app_users", USER, order="full_name,email")}


def _check_staff_link(db: Db, staff_id: int | None, user_id: str | None = None) -> None:
    if staff_id is None:
        return
    if not db.first("staff", "staff_id", [("staff_id", f"eq.{staff_id}")]):
        raise Problem("invalid", "Please check the marked fields.", {"staff_id": "This person is not in the staff list."})
    other = db.first("app_users", "user_id", [("staff_id", f"eq.{staff_id}"), ("is_active", "eq.true"), *([("user_id", f"neq.{user_id}")] if user_id else [])])
    if other:
        raise Problem("conflict", "Another account is already linked to this person.")


@router.post("/users/invite")
def invite(body: InviteBody, request: Request, user: Owner):
    if user.db.first("app_users", "user_id", [("email", f"eq.{body.email}")]):
        raise Problem("conflict", "There is already an account with this email.")
    _check_staff_link(user.db, body.staff_id)
    try:
        made = _auth_api(request, "POST", "generate_link", {"type": "invite", "email": body.email})
    except Problem as exc:
        if exc.code == "conflict":  # giving a role to a login that somebody else may control would be unsafe
            raise Problem(
                "conflict",
                "This email has an old login that is not part of this app. Delete it in Supabase under Authentication, Users. Then invite the person again.",
            ) from exc
        raise
    try:
        user.db.insert("app_users", {"user_id": made["id"], "email": body.email, "full_name": body.full_name, "role": body.role, "staff_id": body.staff_id})
    except Problem:
        _auth_api(request, "DELETE", f"users/{made['id']}")
        raise
    return {"user_id": made["id"], "invite_link": f"{request.app.state.cfg.site_url}/accept-invite?token={made['hashed_token']}"}


@router.put("/users/{user_id}")
def change_user(user_id: UUID, body: UserPatch, user: Owner):
    changes = body.model_dump(exclude_unset=True)
    changes = {k: v for k, v in changes.items() if v is not None or k == "staff_id"}
    if not changes:
        raise Problem("invalid", "There is nothing to save.")
    _check_staff_link(user.db, changes.get("staff_id"), str(user_id))
    try:
        rows = user.db.update("app_users", changes, [("user_id", f"eq.{user_id}")])
    except Problem as exc:
        if exc.code == "invalid" and ("role" in changes or "is_active" in changes):
            raise Problem("conflict", "There must always be one active owner.") from exc
        raise
    if not rows:
        raise Problem("not_found", "This account does not exist.")
    return {"ok": True}


@router.post("/users/{user_id}/reset-link")
def reset_link(user_id: UUID, request: Request, user: Owner):
    row = user.db.first("app_users", "email,is_active", [("user_id", f"eq.{user_id}")])
    if not row or not row["is_active"]:
        raise Problem("not_found", "This account does not exist or is not active.")
    log_event(request, user, "user.reset_link", {"name": row["email"]})
    email = _auth_api(request, "GET", f"users/{user_id}")["email"]  # the login email can be newer than ours
    made = _auth_api(request, "POST", "generate_link", {"type": "recovery", "email": email})
    return {"reset_link": f"{request.app.state.cfg.site_url}/reset-password?token={made['hashed_token']}"}


# Backup, system and model --------------------------------------------------------------------------

BACKUP = {
    "daily_occupancy": "date", "events": "id", "staff": "staff_id", "staff_schedule": "id", "staffing_rules": "department", "staff_overrides": "id",
    "promotions": "id", "feedback": "id", "pricing_rules": "room_type", "pricing_approvals": "id", "forecast_overrides": "id", "resort_settings": "setting_key",
    "app_users": "email", "staffing_ratios": "id", "actual_vs_predicted": "id", "ethiopian_holidays": "id", "forecast_history": "made_on,target_date", "model_versions": "version", "audit_log": "id",
}  # fmt: skip


@router.get("/backup")
def backup(request: Request, user: Owner):
    log_event(request, user, "backup.downloaded", {})
    # A table that fails stops the backup. A backup that is quietly incomplete is worse than none.
    tables = {t: user.db.select(t, "*", order=key) for t, key in BACKUP.items()}
    return JSONResponse({"made_at": now().isoformat(), "note": "Not included: chat messages, notifications, notification choices and passwords.", "tables": tables},
                        headers={"Content-Disposition": f'attachment; filename="gezana-backup-{today()}.json"'})  # fmt: skip


@router.get("/system")
def system(request: Request, user: Owner):
    state = request.app.state
    loaded = state.models.current()
    ready, mail = state.assistant.ready, state.mailer.enabled
    model = {"status": "ok", "message": f"Version {loaded.version} is in use."} if loaded else {"status": "error", "message": "No forecast model is loaded."}
    if loaded and state.models.last_error:
        model = {"status": "error", "message": f"Version {loaded.version} is in use, but the newest one could not be loaded."}
    user.db.count("staff")
    return {
        "api": {"status": "ok", "message": "Running."}, "database": {"status": "ok", "message": "Answering."}, "model": model,
        "assistant": {"status": "ok" if ready else "off", "message": "A key is set. It is not tested here." if ready else "Not set up."},
        "email": {"status": "ok" if mail else "off", "message": "Set up." if mail else "Emails are not set up."},
    }  # fmt: skip


@router.get("/model")
def model_info(user: Lead):
    rows = user.db.select("model_versions", INFO, order="trained_at.desc", limit=20)
    return {
        "current": next((r for r in rows if r["status"] == "current"), None) or user.db.first("model_versions", INFO, [("status", "eq.current")]),
        "versions": rows,
    }


@router.post("/model/activate")
def activate_model(body: VersionBody, request: Request, user: Owner):
    return {"current": request.app.state.models.activate(body.version, user.email)}


@router.post("/model/rollback")
def rollback_model(request: Request, user: Owner):
    return {"current": request.app.state.models.rollback(user.email)}


@router.post("/model/reload")
def reload_model(body: VersionBody, request: Request, x_api_token: Annotated[str | None, Header()] = None):
    """Called by the training job, not by a person. It has its own secret."""
    expected = request.app.state.cfg.reload_token
    if not expected or not x_api_token or not hmac.compare_digest(x_api_token.encode(), expected.encode()):
        raise Problem("not_logged_in", "Wrong token.")
    info = request.app.state.models.activate(body.version, "training job")
    return {"current": info}
