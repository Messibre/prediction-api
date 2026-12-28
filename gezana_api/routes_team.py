"""Staff, need, schedule and my shifts."""

from collections import Counter
from datetime import date, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request

from .auth import EVERYONE, LEADS, User
from .dates import DateRange, check_range, days_between, today
from .db import Db, between
from .errors import Problem
from .forecasting import NO_RULES, forecast_days, missing_setup, staffing_days, staffing_rules
from .planning import Person, department_name, many, plan_shifts, shift_name
from .schemas import RangeBody, ShiftBody, ShiftPatch, StaffBody, StaffingOverrideBody, StaffPatch
from .settings_store import MISSING_ROOMS, load_resort

router = APIRouter()
Lead = Annotated[User, Depends(LEADS)]
STAFF = "staff_id,name,email,department,role,hourly_rate,availability,is_active"
SHIFT = "id,staff_id,department,date,shift_start,shift_end,status,source"


# Staff ---------------------------------------------------------------------------------------------


@router.get("/staff")
def list_staff(request: Request, user: Lead, include_inactive: bool = False):
    rows = user.db.select("staff", STAFF, None if include_inactive else [("is_active", "eq.true")], order="name,staff_id")
    # Service key: only the owner may read all accounts, but a manager may know if a person can log in.
    linked = {
        r["staff_id"]
        for r in request.app.state.service.select("app_users", "staff_id", [("staff_id", "not.is.null"), ("is_active", "eq.true")], order="staff_id")
    }
    return {"staff": [{**r, "has_account": r["staff_id"] in linked} for r in rows]}


@router.post("/staff")
def add_staff(body: StaffBody, user: Lead):
    row = user.db.insert("staff", body.model_dump(mode="json", exclude_none=True))[0]
    return {"staff_id": row["staff_id"]}


@router.put("/staff/{staff_id}")
def change_staff(staff_id: int, body: StaffPatch, user: Lead):
    changes = body.model_dump(mode="json", exclude_unset=True)
    if not changes:
        raise Problem("invalid", "There is nothing to save.")
    if not user.db.update("staff", changes, [("staff_id", f"eq.{staff_id}")]):
        raise Problem("not_found", "This person does not exist.")
    return {"ok": True}


@router.delete("/staff/{staff_id}")
def deactivate_staff(staff_id: int, user: Lead):
    if not user.db.update("staff", {"is_active": False}, [("staff_id", f"eq.{staff_id}")]):
        raise Problem("not_found", "This person does not exist.")
    # Their shifts stay, because somebody has to decide who takes them.
    return {"ok": True, "future_shifts": user.db.count("staff_schedule", [("staff_id", f"eq.{staff_id}"), ("date", f"gte.{today()}")])}


# Need ----------------------------------------------------------------------------------------------


def _need(request: Request, db: Db, start: date, end: date) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    resort, loaded, rules = load_resort(db), request.app.state.models.current(), staffing_rules(db)
    return staffing_days(db, forecast_days(db, loaded, resort, start, end), rules), rules, missing_setup(resort, loaded, rules)


@router.get("/staffing")
def staffing(request: Request, span: DateRange, user: Lead):
    days, _, missing = _need(request, user.db, *span)
    return {"missing": missing, "days": days}


@router.post("/staffing/override")
def staffing_override(body: StaffingOverrideBody, request: Request, user: Lead):
    if body.date < today():
        raise Problem("invalid", "Please check the marked fields.", {"date": "Choose today or a later day."})
    days, _, _ = _need(request, user.db, body.date, body.date)
    part = next((p for d in days for p in d["departments"] if p["department"] == body.department), None)
    if part is None:
        raise Problem("invalid", "Please check the marked fields.", {"department": "There is no forecast need for this department and day."})
    user.db.rpc(
        "set_staff_override",
        {
            "p_date": body.date.isoformat(),
            "p_department": body.department,
            "p_recommended": part["recommended"],
            "p_approved": body.approved_count,
            "p_reason": body.reason,
        },
    )
    notifier = request.app.state.notifier
    notifier.send(
        notifier.leads(),
        "override_confirmation",
        "Staffing changed",
        f"{user.full_name or user.email} set {department_name(body.department)} on {body.date} to {body.approved_count} people.",
        "/schedule",
    )
    return {"ok": True}


@router.delete("/staffing/override/{day}/{department}")
def remove_staffing_override(day: date, department: str, user: Lead):
    if not user.db.rpc("clear_staff_override", {"p_date": day.isoformat(), "p_department": department}):
        raise Problem("not_found", "There is no team size set by a manager for this day.")
    return {"ok": True}


# Schedule ------------------------------------------------------------------------------------------


def _shift(row: dict[str, Any], names: dict[int, str], active: bool = True) -> dict[str, Any]:
    return {
        **{k: row[k] for k in SHIFT.split(",")},
        "staff_active": active,
        "shift_start": row["shift_start"][:5],
        "shift_end": row["shift_end"][:5],
        "staff_name": names.get(row["staff_id"], "Unknown"),
    }


def load_shifts(db: Db, start: date, end: date) -> tuple[list[dict[str, Any]], dict[int, str]]:
    staff = db.select("staff", "staff_id,name,is_active", order="staff_id")
    names, active = {s["staff_id"]: s["name"] for s in staff}, {s["staff_id"] for s in staff if s["is_active"]}
    return [
        _shift(r, names, r["staff_id"] in active) for r in db.select("staff_schedule", SHIFT, between("date", start, end), order="date,shift_start,id")
    ], names


def coverage(need: list[dict[str, Any]], shifts: list[dict[str, Any]], start: date, end: date) -> list[dict[str, Any]]:
    wanted = {(d["date"], p["department"]): p["needed"] for d in need for p in d["departments"]}
    assigned = Counter((s["date"], s["department"]) for s in shifts if s["staff_active"])
    depts = sorted({k[1] for k in wanted} | {k[1] for k in assigned if k[1]})
    return [
        {"date": d.isoformat(), "department": dep, "needed": wanted.get((d.isoformat(), dep)), "assigned": assigned[(d.isoformat(), dep)]}
        for d in days_between(start, end)
        for dep in depts
    ]


def _warnings(db: Db, start: date, end: date) -> dict[int, list[str]]:
    """Broken rules for each shift that is already in the schedule."""
    people, rows = _people(db, start, end)
    out = {}
    for r in rows:
        day, person = date.fromisoformat(r["date"]), people.get(r["staff_id"])
        if start <= day <= end:
            times = r["shift_start"][:5], r["shift_end"][:5]
            out[r["id"]] = person.without(day, *times).problems(day, *times) if person else ["This person is switched off. Choose somebody else."]
    return out


@router.get("/schedule")
def schedule(request: Request, span: DateRange, user: Lead):
    start, end = check_range(*span, longest=62)
    need, _, missing = _need(request, user.db, start, end)
    shifts, _ = load_shifts(user.db, start, end)
    warnings = _warnings(user.db, start, end)
    shifts = [{**s, "warnings": warnings.get(s["id"], [])} for s in shifts]
    mailer = request.app.state.mailer
    return {
        "start_date": start.isoformat(), "end_date": end.isoformat(), "missing": missing, "shifts": shifts,
        "staff": user.db.select("staff", "staff_id,name,department,role,availability", [("is_active", "eq.true")], order="name,staff_id"),
        "coverage": coverage(need, shifts, start, end),
        "draft_count": sum(s["status"] == "draft" for s in shifts), "published_count": sum(s["status"] == "published" for s in shifts),
        "email": {"enabled": mailer.enabled, "message": "Staff also get an email." if mailer.enabled else "Emails are not set up. Staff see their shifts in the app."},
    }  # fmt: skip


def _people(db: Db, start: date, end: date, skip: set[int] | None = None) -> tuple[dict[int, Person], list[dict[str, Any]]]:
    """Active staff with the shifts they already have, one week on each side, so rest and hours are right across weeks."""
    people = {
        r["staff_id"]: Person.from_row(r) for r in db.select("staff", "staff_id,department,role,availability", [("is_active", "eq.true")], order="staff_id")
    }
    rows = [
        r
        for r in db.select("staff_schedule", SHIFT, between("date", start - timedelta(days=7), end + timedelta(days=7)), order="date,id")
        if r["id"] not in (skip or set())
    ]
    for r in rows:
        if r["staff_id"] in people:
            people[r["staff_id"]].book(date.fromisoformat(r["date"]), r["shift_start"][:5], r["shift_end"][:5])
    return people, rows


@router.post("/schedule/generate")
def generate(body: RangeBody, request: Request, user: Lead):
    start, end = check_range(body.start_date, body.end_date, longest=14)
    if start < today():
        raise Problem("invalid", "Please check the marked fields.", {"start_date": "Choose today or a later day."})
    need_days, rules, missing = _need(request, user.db, start, end)
    if not rules:
        raise Problem("needs_setup", NO_RULES["message"])
    if any(m["key"] == "total_rooms" for m in missing):
        raise Problem("needs_setup", MISSING_ROOMS["message"])
    if len(need_days) != (end - start).days + 1:
        raise Problem("no_model", "There is no forecast for these days yet, so the need is not known.")
    replaced = {
        r["id"]
        for r in user.db.select("staff_schedule", "id", [*between("date", start, end), ("status", "eq.draft"), ("source", "in.(generated,legacy)")], order="id")
    }
    people, rows = _people(user.db, start, end, skip=replaced)
    kept = [r for r in rows if start.isoformat() <= r["date"] <= end.isoformat()]
    filled = Counter((date.fromisoformat(r["date"]), r["department"], shift_name(r["shift_start"])) for r in kept if r["staff_id"] in people)
    roles = {(date.fromisoformat(r["date"]), r["department"]) for r in kept if r["staff_id"] in people
             and any(x["department"] == r["department"] and x["required_role"] and x["required_role"].lower() == (people[r["staff_id"]].role or "").lower() for x in rules)}  # fmt: skip
    need = {(date.fromisoformat(d["date"]), p["department"]): p["needed"] for d in need_days for p in d["departments"]}
    shifts, unfilled = plan_shifts(need, people.values(), {r["department"]: r["required_role"] for r in rules}, filled, roles)
    created = user.db.rpc(
        "replace_draft_schedule",
        {"p_start": start.isoformat(), "p_end": end.isoformat(), "p_shifts": shifts, "p_unfilled": sum(g["missing"] for g in unfilled)},
    )
    return {"created": created, "kept": len(kept), "unfilled": unfilled}


@router.post("/schedule/publish")
def publish(body: RangeBody, request: Request, user: Lead):
    start, end = check_range(body.start_date, body.end_date, longest=62)
    staff_ids = user.db.rpc("publish_schedule", {"p_start": start.isoformat(), "p_end": end.isoformat()}) or []
    mailer, notifier = request.app.state.mailer, request.app.state.notifier
    if not staff_ids:
        raise Problem("conflict", "There are no draft shifts to publish.")
    text = f"Your shifts from {start} to {end} are ready." if start != end else f"Your shifts for {start} are ready."
    people = {p["user_id"]: p for p in notifier.leads()} | {p["user_id"]: p for p in notifier.for_staff(staff_ids)}
    linked = notifier.for_staff(staff_ids)
    notifier.send(linked, "schedule_published", "New shifts", text, "/my-shifts")
    linked_ids = {p["user_id"] for p in linked}
    notifier.send(
        [p for u, p in people.items() if u not in linked_ids],
        "schedule_published",
        "Schedule published",
        f"{many(len(staff_ids), 'shift is', 'shifts are')} published, from {start} to {end}."
        if start != end
        else f"{many(len(staff_ids), 'shift is', 'shifts are')} published for {start}.",
        "/schedule",
    )
    sent = failed = 0
    if mailer.enabled:
        ids = ",".join(str(i) for i in sorted(set(staff_ids)))
        to = [r["email"] for r in user.db.select("staff", "staff_id,email", [("staff_id", f"in.({ids})"), ("email", "not.is.null")], order="staff_id")]
        sent, failed = mailer.send(to, "Your shifts are ready", f"{text}\n\nSee them here: {request.app.state.cfg.site_url}/my-shifts")
    message = (
        "Published. Emails are not set up."
        if not mailer.enabled
        else f"Published. Emails sent: {sent}." + (f" Emails that failed: {failed}." if failed else "")
    )
    return {"published": len(staff_ids), "message": message, "email": {"enabled": mailer.enabled, "sent": sent, "failed": failed}}


def _save_shift(db: Db, new: dict[str, Any], shift_id: int | None) -> dict[str, Any]:
    day = date.fromisoformat(new["date"])
    people, rows = _people(db, day, day, skip={shift_id} if shift_id else None)
    person = people.get(new["staff_id"])
    if not person:
        raise Problem("invalid", "Please check the marked fields.", {"staff_id": "Choose an active person."})
    if new["shift_start"] == new["shift_end"]:
        raise Problem("invalid", "Please check the marked fields.", {"shift_end": "The end time is the same as the start time."})
    if any(r["staff_id"] == new["staff_id"] and r["date"] == new["date"] for r in rows):
        raise Problem("conflict", "This person already has a shift on this day.")
    warnings = person.problems(day, new["shift_start"], new["shift_end"])
    new = {**new, "department": new.get("department") or person.department, "source": "manual"}
    if shift_id:
        saved = db.update("staff_schedule", new, [("id", f"eq.{shift_id}")])
    else:
        saved = db.insert("staff_schedule", {**new, "status": "draft"})
    if not saved:
        raise Problem("not_found", "This shift does not exist.")
    names = {r["staff_id"]: r["name"] for r in db.select("staff", "staff_id,name", [("staff_id", f"eq.{new['staff_id']}")], order="staff_id")}
    return {"shift": _shift(saved[0], names), "warnings": warnings}


@router.post("/schedule/shifts")
def add_shift(body: ShiftBody, user: Lead):
    return _save_shift(user.db, body.model_dump(mode="json"), None)


def _tell(request: Request, staff_ids: set[int], *days: str) -> None:
    notifier = request.app.state.notifier
    notifier.send(
        notifier.for_staff(staff_ids), "schedule_published", "A shift changed", f"Your shifts on {' and '.join(days)} changed. Please check them.", "/my-shifts"
    )


@router.put("/schedule/shifts/{shift_id}")
def change_shift(shift_id: int, body: ShiftPatch, request: Request, user: Lead):
    old = user.db.first("staff_schedule", SHIFT, [("id", f"eq.{shift_id}")])
    if not old:
        raise Problem("not_found", "This shift does not exist.")
    new = {
        "staff_id": old["staff_id"],
        "date": old["date"],
        "shift_start": old["shift_start"][:5],
        "shift_end": old["shift_end"][:5],
        "department": old["department"],
    }
    patch = body.model_dump(mode="json", exclude_none=True)
    if patch.get("staff_id", old["staff_id"]) != old["staff_id"] and "department" not in patch:
        new["department"] = None  # use the new person's department
    result = _save_shift(user.db, new | patch, shift_id)
    if old["status"] == "published":
        _tell(request, {old["staff_id"], result["shift"]["staff_id"]}, *sorted({old["date"], result["shift"]["date"]}))
    return result


@router.delete("/schedule/shifts/{shift_id}")
def delete_shift(shift_id: int, request: Request, user: Lead):
    rows = user.db.delete("staff_schedule", [("id", f"eq.{shift_id}")])
    if not rows:
        raise Problem("not_found", "This shift does not exist.")
    if rows[0]["status"] == "published":
        _tell(request, {rows[0]["staff_id"]}, rows[0]["date"])
    return {"ok": True}


@router.get("/my/shifts")
def my_shifts(span: DateRange, user: Annotated[User, Depends(EVERYONE)]):
    if user.staff_id is None:
        return {"linked": False, "shifts": []}
    rows = user.db.select("staff_schedule", "id,date,shift_start,shift_end,department,published_at,updated_at",
                          [*between("date", *span), ("staff_id", f"eq.{user.staff_id}"), ("status", "eq.published")], order="date,shift_start,id")  # fmt: skip
    return {
        "linked": True,
        "shifts": [
            {
                **{k: v for k, v in r.items() if k != "updated_at"},
                "changed_at": r["updated_at"] if (r["updated_at"] or "") > (r["published_at"] or "") else None,
                "shift_start": r["shift_start"][:5],
                "shift_end": r["shift_end"][:5],
            }
            for r in rows
        ],
    }
