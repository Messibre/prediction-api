"""Forecast days, staffing need and prices for a range, built from the model, manager decisions and settings."""

from collections import defaultdict
from datetime import date, timedelta
from typing import Any

from .dates import WEEKDAYS, today
from .db import Db, between
from .holidays import holiday_on
from .model_store import Loaded
from .planning import SHIFT_HOURS, staff_needed
from .settings_store import MISSING_ROOMS, Resort

NO_MODEL = {"key": "model", "message": "There is no forecast yet. The training job has to run once.", "href": "/settings"}
NO_RULES = {"key": "staffing_rules", "message": "Enter how many people each department needs.", "href": "/settings"}
NO_RATES = {"key": "hourly_rate", "message": "Enter the hourly pay for each department to see staff cost.", "href": "/settings"}
NO_PRICES = {"key": "pricing_rules", "message": "Add a room type with a base price to get price suggestions.", "href": "/forecast?tab=rules"}


def one(value: float) -> float:
    return round(value, 1)


def forecast_days(db: Db, loaded: Loaded | None, resort: Resort, start: date, end: date) -> list[dict[str, Any]]:
    """Only for days the model covers: from today on. A manager's number is final. Nothing is added for events: the model knows them."""
    if not loaded or end < today():
        return []
    start = max(start, today())
    overrides = {r["date"]: r for r in db.select("forecast_overrides", "date,new_prediction,reason,created_by,created_at",
                 [*between("date", start, end), ("is_current", "eq.true")], order="date")}  # fmt: skip
    events: dict[str, list[str]] = defaultdict(list)
    for e in db.select("events", "date,event_name", between("date", start, end), order="date,id"):
        events[e["date"]].append(e["event_name"])
    cap = resort.total_rooms or float("inf")
    out = []
    for i in range((end - start).days + 1):
        day = start + timedelta(days=i)
        point = loaded.points.get(day)
        if point is None:
            continue
        iso, o = day.isoformat(), overrides.get(day.isoformat())
        rooms = min(cap, float(o["new_prediction"]) if o else point.rooms)
        pct = resort.occupancy(rooms)
        out.append({
            "date": iso, "weekday": WEEKDAYS[day.weekday()], "model_rooms": one(min(cap, point.rooms)), "rooms": one(rooms),
            "lower": None if o else one(min(cap, point.lower)), "upper": None if o else one(min(cap, point.upper)),
            "source": "manager" if o else "forecast", "occupancy_pct": pct, "demand": resort.demand(pct),
            "events": events.get(iso, []), "holiday": holiday_on(day),
            "override": {"rooms": float(o["new_prediction"]), "reason": o["reason"], "by": o["created_by"], "at": o["created_at"]} if o else None,
        })  # fmt: skip
    return out


def staffing_rules(db: Db) -> list[dict[str, Any]]:
    return db.select("staffing_rules", "department,guest_ratio,min_staff,max_staff,hourly_rate,rate_confirmed_at,required_role", [("is_active", "eq.true")], order="department")


def staffing_days(db: Db, days: list[dict[str, Any]], rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not days or not rules:
        return []
    approved = {(r["date"], r["department"]): r for r in db.select("staff_overrides", "date,department,approved_count,reason",
                [*between("date", days[0]["date"], days[-1]["date"]), ("is_current", "eq.true")], order="date,department")}  # fmt: skip
    rates = {r["department"]: float(r["hourly_rate"]) for r in rules if r["rate_confirmed_at"] and r["hourly_rate"] is not None}
    out = []
    for d in days:
        parts, cost = [], 0.0
        for rule in rules:
            dept, o = rule["department"], approved.get((d["date"], rule["department"]))
            recommended = staff_needed(d["rooms"], rule)
            needed = o["approved_count"] if o else recommended
            cost += needed * SHIFT_HOURS * rates.get(dept, 0)
            parts.append({"department": dept, "recommended": recommended, "approved": o["approved_count"] if o else None, "needed": needed, "reason": o["reason"] if o else None})
        out.append({"date": d["date"], "rooms": d["rooms"], "source": d["source"], "departments": parts, "cost": round(cost, 2) if len(rates) == len(rules) else None})
    return out


def missing_setup(resort: Resort, loaded: Loaded | None, rules: list[dict[str, Any]] | None = None) -> list[dict[str, str]]:
    out = []
    if not loaded:
        out.append(NO_MODEL)
    if not resort.total_rooms:
        out.append(MISSING_ROOMS)
    if rules is not None:
        if not rules:
            out.append(NO_RULES)
        elif any(not r["rate_confirmed_at"] or r["hourly_rate"] is None for r in rules):
            out.append(NO_RATES)
    return out
