"""Today, forecast, prices, rooms sold, revenue, events."""

from collections import defaultdict
from datetime import date, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Depends, Query, Request

from .auth import EVERYONE, LEADS, User
from .dates import DateRange, days_between, now, today
from .db import Db, between
from .errors import Problem
from .forecasting import NO_PRICES, forecast_days, missing_setup, one, staffing_days, staffing_rules
from .holidays import holiday_on, holidays_between
from .planning import hours, many, suggest_price
from .routes_team import coverage, load_shifts
from .schemas import EventBody, OccupancyBody, OverrideBody, PriceBody, RuleBody
from .settings_store import Resort, load_resort

router = APIRouter()
Lead = Annotated[User, Depends(LEADS)]
Days = Annotated[int, Query(ge=1, le=365)]
NEEDED_DAYS = 14


@router.get("/me")
def me(request: Request, user: Annotated[User, Depends(EVERYONE)]):
    # Service key: staff cannot read settings, but every page needs the currency.
    currency = load_resort(request.app.state.service).currency
    return {"user_id": user.user_id, "email": user.email, "full_name": user.full_name, "role": user.role, "staff_id": user.staff_id,
            "today": today().isoformat(), "currency": currency}  # fmt: skip


@router.get("/forecast")
def forecast(request: Request, tasks: BackgroundTasks, user: Lead, days: Days = 30):
    resort, loaded = load_resort(user.db), request.app.state.models.current()
    tasks.add_task(request.app.state.daily_job)
    rows = forecast_days(user.db, loaded, resort, today(), today() + timedelta(days=days - 1))
    return {"today": today().isoformat(), "total_rooms": resort.total_rooms, "missing": missing_setup(resort, loaded),
            "thresholds": {"low": resort.low, "peak": resort.peak}, "model": loaded.info if loaded else None, "days": rows}  # fmt: skip


def _future(day: date) -> None:
    if day < today():
        raise Problem("invalid", "Please check the marked fields.", {"date": "Choose today or a later day."})


def _within_capacity(rooms: float, resort: Resort, field: str) -> None:
    if resort.total_rooms and rooms > resort.total_rooms:
        raise Problem("invalid", "Please check the marked fields.", {field: f"The resort has {resort.total_rooms} rooms."})


@router.post("/override")
def set_override(body: OverrideBody, request: Request, user: Lead):
    _future(body.date)
    _within_capacity(body.rooms, load_resort(user.db), "rooms")
    point = request.app.state.models.need().points.get(body.date)
    if point is None:
        raise Problem("invalid", "Please check the marked fields.", {"date": "This day is too far away."})
    user.db.rpc("set_forecast_override", {"p_date": body.date.isoformat(), "p_rooms": body.rooms, "p_original": round(point.rooms, 2), "p_reason": body.reason})
    notifier = request.app.state.notifier
    notifier.send(
        notifier.leads(),
        "override_confirmation",
        "Forecast changed",
        f"{user.full_name or user.email} set {body.date} to {body.rooms:g} rooms. Reason: {body.reason}",
        "/forecast",
    )
    return {"ok": True}


@router.delete("/override/{day}")
def remove_override(day: date, user: Lead):
    if not user.db.update("forecast_overrides", {"is_current": False}, [("date", f"eq.{day}"), ("is_current", "eq.true")]):
        raise Problem("not_found", "There is no manager number for this day.")
    return {"ok": True}


def _rules(db: Db) -> list[dict[str, Any]]:
    return db.select(
        "pricing_rules",
        "room_type,base_rate,low_demand_multiplier,medium_demand_multiplier,high_demand_multiplier,weekend_multiplier,holiday_multiplier,is_active",
        order="room_type",
    )


def _special(day: dict[str, Any]) -> str | None:
    if day["holiday"]:
        return f"Holiday: {day['holiday']['name']}"
    return f"Event: {', '.join(day['events'])}" if day["events"] else None


def price_rows(db: Db, resort: Resort, days: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not days:
        return []
    approved = {
        (r["date"], r["room_type"]): r
        for r in db.select(
            "pricing_approvals",
            "date,room_type,approved_price,suggested_price,note,approved_by,updated_at,created_at",
            between("date", days[0]["date"], days[-1]["date"]),
            order="date,room_type",
        )
    }
    rules, out = [r for r in _rules(db) if r["is_active"]], []
    for d in days:
        for rule in rules:
            a = approved.get((d["date"], rule["room_type"]))
            out.append({
                "date": d["date"], "weekday": d["weekday"], "occupancy_pct": d["occupancy_pct"], "demand": d["demand"], "room_type": rule["room_type"],
                "base_rate": float(rule["base_rate"]), **suggest_price(rule, resort, d["weekday"], d["occupancy_pct"], d["demand"], _special(d)),
                "approved": {"price": float(a["approved_price"]), "suggested_price": a["suggested_price"], "note": a["note"], "by": a["approved_by"], "at": a["updated_at"] or a["created_at"]} if a else None,
            })  # fmt: skip
    return out


@router.get("/pricing")
def pricing(request: Request, user: Lead, days: Days = 30):
    resort, loaded = load_resort(user.db), request.app.state.models.current()
    rows = price_rows(user.db, resort, forecast_days(user.db, loaded, resort, today(), today() + timedelta(days=days - 1)))
    room_types = [r["room_type"] for r in _rules(user.db) if r["is_active"]]
    missing = missing_setup(resort, loaded) + ([] if room_types else [NO_PRICES])
    return {"today": today().isoformat(), "currency": resort.currency, "missing": missing, "room_types": room_types, "rows": rows}


@router.post("/pricing/approve")
def approve_price(body: PriceBody, request: Request, user: Lead):
    _future(body.date)
    rule = next((r for r in _rules(user.db) if r["room_type"] == body.room_type and r["is_active"]), None)
    if not rule:
        raise Problem("invalid", "Please check the marked fields.", {"room_type": "This room type does not exist."})
    resort = load_resort(user.db)
    days = forecast_days(user.db, request.app.state.models.current(), resort, body.date, body.date)
    suggested = (
        suggest_price(rule, resort, days[0]["weekday"], days[0]["occupancy_pct"], days[0]["demand"], _special(days[0]))["suggested_price"] if days else None
    )
    user.db.upsert(
        "pricing_approvals",
        {
            "date": body.date.isoformat(),
            "room_type": body.room_type,
            "approved_price": body.approved_price,
            "suggested_price": suggested,
            "note": body.note or None,
        },
        "date,room_type",
    )
    return {"ok": True}


@router.delete("/pricing/approve/{day}/{room_type:path}")
def withdraw_price(day: date, room_type: str, user: Lead):
    _future(day)
    if not user.db.delete("pricing_approvals", [("date", f"eq.{day}"), ("room_type", f"eq.{room_type}")]):
        raise Problem("not_found", "There is no approved price for this day and room type.")
    return {"ok": True}


@router.get("/pricing/rules")
def pricing_rules(user: Lead):
    return {"rules": _rules(user.db)}


@router.put("/pricing/rules")
def save_pricing_rule(body: RuleBody, user: Lead):
    user.db.upsert("pricing_rules", body.model_dump(), "room_type")
    return {"ok": True}


@router.delete("/pricing/rules/{room_type:path}")
def delete_pricing_rule(room_type: str, user: Lead):
    if not user.db.delete("pricing_rules", [("room_type", f"eq.{room_type}")]):
        raise Problem("not_found", "This room type does not exist.")
    return {"ok": True}


@router.get("/occupancy")
def occupancy(span: DateRange, user: Lead):
    rows = user.db.select("daily_occupancy", "date,rooms_sold,adr,updated_by,updated_at", between("date", *span), order="date")
    return {
        "total_rooms": load_resort(user.db).total_rooms,
        "days": [
            {"date": r["date"], "rooms_sold": r["rooms_sold"], "average_rate": r["adr"], "updated_by": r["updated_by"], "updated_at": r["updated_at"]}
            for r in rows
        ],
    }


@router.put("/occupancy")
def save_occupancy(body: OccupancyBody, user: Lead):
    if body.date > today():
        raise Problem("invalid", "Please check the marked fields.", {"date": "Choose today or an earlier day."})
    _within_capacity(body.rooms_sold, load_resort(user.db), "rooms_sold")
    user.db.upsert("daily_occupancy", {"date": body.date.isoformat(), "rooms_sold": body.rooms_sold, "adr": body.average_rate}, "date")
    return {"ok": True}


def _ratio(top: float, bottom: float, digits: int = 2) -> float | None:
    return round(top / bottom, digits) if bottom else None


@router.get("/revenue")
def revenue(request: Request, span: DateRange, user: Lead):
    start, end = span
    db, resort, loaded, now_day = user.db, load_resort(user.db), request.app.state.models.current(), today()
    actual = (
        {
            r["date"]: r
            for r in db.select("daily_occupancy", "date,rooms_sold,adr", between("date", start, min(end, now_day)), order="date")
            if r["rooms_sold"] is not None
        }
        if start <= now_day
        else {}
    )
    ahead = {d["date"]: d for d in forecast_days(db, loaded, resort, start, end)}
    sold_now = {r["room_type"] for r in db.select("pricing_rules", "room_type", [("is_active", "eq.true")], order="room_type")}
    prices = defaultdict(list)
    for r in (
        db.select("pricing_approvals", "date,room_type,approved_price", between("date", max(start, now_day), end), order="date,room_type")
        if end >= now_day
        else []
    ):
        if r["room_type"] in sold_now:
            prices[r["date"]].append(float(r["approved_price"]))
    before = {
        r["target_date"]: r
        for r in db.select("forecast_before", "target_date,predicted_rooms,made_on", between("target_date", start, end), order="target_date")
    }

    days = []
    for day in days_between(start, end):
        iso = day.isoformat()
        old = before.get(iso)
        row: dict[str, Any] = {"date": iso, "kind": "none", "set_by_manager": False, "rooms": None, "occupancy_pct": None, "average_rate": None, "revenue": None,
               "forecast_before": one(float(old["predicted_rooms"])) if old else None, "forecast_made_on": old["made_on"] if old else None}  # fmt: skip
        rate = None
        if iso in actual:
            row["kind"], row["rooms"] = "actual", float(actual[iso]["rooms_sold"])
            rate = float(actual[iso]["adr"]) if actual[iso]["adr"] is not None else None
        elif iso in ahead:
            row["kind"], row["rooms"], row["set_by_manager"] = "forecast", ahead[iso]["rooms"], ahead[iso]["source"] == "manager"
            # With only some room types approved, the average would be wrong, so the day counts as without a price.
            rate = sum(prices[iso]) / len(prices[iso]) if prices[iso] and len(prices[iso]) == len(sold_now) else None
        row["occupancy_pct"] = resort.occupancy(row["rooms"])
        if rate is not None:
            row["average_rate"], row["revenue"] = round(rate, 2), round(rate * row["rooms"], 2)
        days.append(row)

    def total(kind: str) -> dict[str, Any]:
        rows = [d for d in days if d["kind"] == kind]
        priced = [d for d in rows if d["revenue"] is not None]
        money, rooms = sum(d["revenue"] for d in priced), sum(d["rooms"] for d in rows)
        cap = resort.total_rooms or 0
        return {
            "days": len(rows), "revenue": round(money, 2) if priced else None, "rooms": round(rooms, 1) if rows else None,
            "average_rate": _ratio(money, sum(d["rooms"] for d in priced)), "occupancy_pct": _ratio(rooms * 100, cap * len(rows), 1),
            "revpar": _ratio(money, cap * len(priced)), "without": len(rows) - len(priced),
        }  # fmt: skip

    a, f = total("actual"), total("forecast")
    pairs = [
        (d["rooms"], float(before[d["date"]]["predicted_rooms"]))
        for d in days
        if d["kind"] == "actual" and d["date"] in before and d["date"] < now_day.isoformat()
    ]  # today is not finished
    enough = len(pairs) >= NEEDED_DAYS
    errors = [abs(x - y) for x, y in pairs]
    return {
        "start_date": start.isoformat(), "end_date": end.isoformat(), "today": now_day.isoformat(), "currency": resort.currency, "total_rooms": resort.total_rooms,
        "missing": missing_setup(resort, loaded),
        "actual": {"days": a["days"], "revenue": a["revenue"], "rooms_sold": a["rooms"], "average_rate": a["average_rate"], "occupancy_pct": a["occupancy_pct"], "revpar": a["revpar"], "days_without_rate": a["without"]},
        "forecast": {"days": f["days"], "revenue": f["revenue"], "rooms": f["rooms"], "average_rate": f["average_rate"], "occupancy_pct": f["occupancy_pct"], "days_without_price": f["without"]},
        "labour": _labour(db, start, end),
        "accuracy": {
            "status": "ok" if enough else "not_enough_data", "days": len(pairs), "needed_days": NEEDED_DAYS,
            "mae": round(sum(errors) / len(errors), 1) if enough else None, "wape": _ratio(sum(errors) * 100, sum(x for x, _ in pairs), 1) if enough else None,
            "message": f"Compared {len(pairs)} days with the forecast saved before each day." if enough else f"Not enough data yet. {len(pairs)} of {NEEDED_DAYS} days have both a real number and a forecast saved before that day.",
        },
        "days": days,
    }  # fmt: skip


def _labour(db: Db, start: date, end: date) -> dict[str, Any]:
    shifts = db.select("staff_schedule", "id,staff_id,date,shift_start,shift_end", between("date", start, end), order="date,id")
    if not shifts:
        return {"planned_cost": None, "message": "There are no shifts for these days."}
    pay = {s["staff_id"]: s["hourly_rate"] for s in db.select("staff", "staff_id,hourly_rate", order="staff_id")}
    unknown = {s["staff_id"] for s in shifts if pay.get(s["staff_id"]) is None}
    if unknown:
        return {"planned_cost": None, "message": f"Enter the hourly pay of {many(len(unknown), 'person', 'people')} to see this cost."}
    cost = sum(hours(date.fromisoformat(s["date"]), s["shift_start"][:5], s["shift_end"][:5]) * float(pay[s["staff_id"]]) for s in shifts)
    return {"planned_cost": round(cost, 2), "message": f"From {len(shifts)} shifts in the schedule, drafts included."}


@router.get("/events")
def events(span: DateRange, user: Lead):
    return {"events": user.db.select("events", "id,date,event_name,event_type,expected_impact,description", between("date", *span), order="date,id")}


@router.post("/events")
def add_event(body: EventBody, user: Lead):
    return {"event": user.db.insert("events", {**body.model_dump(mode="json"), "source": "manager"})[0]}


@router.put("/events/{event_id}")
def change_event(event_id: int, body: EventBody, user: Lead):
    rows = user.db.update("events", body.model_dump(mode="json"), [("id", f"eq.{event_id}")])
    if not rows:
        raise Problem("not_found", "This event does not exist.")
    return {"event": rows[0]}


@router.delete("/events/{event_id}")
def delete_event(event_id: int, user: Lead):
    if not user.db.delete("events", [("id", f"eq.{event_id}")]):
        raise Problem("not_found", "This event does not exist.")
    return {"ok": True}


@router.get("/holidays")
def holidays(span: DateRange, _: Lead):
    return {"holidays": holidays_between(*span)}


@router.get("/today")
def today_page(request: Request, tasks: BackgroundTasks, user: Lead):
    tasks.add_task(request.app.state.daily_job)
    db, day = user.db, today()
    resort, loaded, rules = load_resort(db), request.app.state.models.current(), staffing_rules(db)
    week = forecast_days(db, loaded, resort, day, day + timedelta(days=6))
    shifts, names = load_shifts(db, day - timedelta(days=1), day + timedelta(days=6))
    ahead = [s for s in shifts if s["date"] >= day.isoformat()]
    cover = coverage(staffing_days(db, week, rules), ahead, day, day + timedelta(days=6))
    decisions = []

    def ask(kind: str, count: int, title: str, detail: str, href: str) -> None:
        if count:
            decisions.append({"kind": kind, "count": count, "title": title, "detail": detail, "href": href})

    prices = [p for p in price_rows(db, resort, week) if p["suggested_price"] is not None]
    waiting = [p for p in prices if not p["approved"]]
    changed = [p for p in prices if p["approved"] and p["suggested_price"] not in (p["approved"]["price"], p["approved"]["suggested_price"])]
    ask(
        "prices",
        len(waiting),
        f"{many(len(waiting), 'price')} to approve",
        f"For the next 7 days, first on {waiting[0]['date'] if waiting else ''}.",
        "/forecast?tab=prices",
    )
    ask(
        "price_check",
        len(changed),
        f"{many(len(changed), 'approved price')} to check",
        f"The suggestion changed after the approval, first on {changed[0]['date'] if changed else ''}.",
        "/forecast?tab=prices",
    )
    drafts = [s for s in ahead if s["status"] == "draft"]
    ask(
        "schedule",
        len(drafts),
        f"{many(len(drafts), 'shift is', 'shifts are')} not published",
        "Staff cannot see draft shifts.",
        f"/schedule?week={drafts[0]['date'] if drafts else ''}",
    )
    short = [c for c in cover if c["needed"] is not None and c["needed"] > c["assigned"]]
    gap = sum(c["needed"] - c["assigned"] for c in short)
    ask(
        "unfilled",
        gap,
        f"{many(gap, 'shift')} without a person",
        "In the next 7 days, compared with the forecast need.",
        f"/schedule?week={min(c['date'] for c in short) if short else ''}",
    )
    known = {
        r["date"]
        for r in db.select(
            "daily_occupancy", "date", [*between("date", day - timedelta(days=7), day - timedelta(days=1)), ("rooms_sold", "not.is.null")], order="date"
        )
    }
    ask(
        "actuals",
        7 - len(known),
        f"Enter rooms sold for {many(7 - len(known), 'day')}",
        "Real numbers from the last 7 days are missing. The forecast learns from them.",
        "/revenue",
    )
    bad = db.count("feedback", [("date", f"gte.{day - timedelta(days=7)}"), ("sentiment", "eq.negative")])
    ask("feedback", bad, f"{many(bad, 'negative comment')}", "From guests in the last 7 days.", "/feedback?sentiment=negative")

    clock, on = now().strftime("%H:%M"), []
    for s in shifts:
        overnight = s["shift_end"] <= s["shift_start"]
        of_today = s["date"] == day.isoformat()
        from_last_night = s["date"] == (day - timedelta(days=1)).isoformat() and overnight and clock < s["shift_end"]
        if s["status"] == "published" and (of_today or from_last_night):
            state = "now" if from_last_night else "later" if clock < s["shift_start"] else "now" if overnight or clock < s["shift_end"] else "finished"
            on.append(
                {
                    "staff_id": s["staff_id"],
                    "name": names.get(s["staff_id"], "Unknown"),
                    "department": s["department"],
                    "shift_start": s["shift_start"],
                    "shift_end": s["shift_end"],
                    "state": state,
                }
            )
    first = week[0] if week else None
    return {
        "today": day.isoformat(), "missing": missing_setup(resort, loaded, rules),
        "occupancy": {k: first[k] for k in ("rooms", "occupancy_pct", "source", "demand", "lower", "upper")} | {"week": week} if first else None,
        "decisions": decisions, "on_shift": on, "changes": audit_entries(db, limit=8), "holiday": holiday_on(day), "events": first["events"] if first else [],
    }  # fmt: skip


def audit_entries(db: Db, filters: list[tuple[str, str]] | None = None, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
    rows = db.select("audit_log", "id,created_at,admin_email,actor_role,action,details", filters, order="id.desc", limit=limit, offset=offset)
    return [
        {
            "id": r["id"],
            "at": r["created_at"],
            "actor": r["admin_email"] or "Unknown",
            "actor_role": r["actor_role"],
            "action": r["action"],
            "details": r["details"] or {},
        }
        for r in rows
    ]
