"""Pure rules with no database: staffing need, prices and the shift planner."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta
from math import ceil
from typing import Any

from .settings_store import Resort

SHIFTS = {"morning": ("08:00", "16:00"), "evening": ("14:00", "22:00"), "night": ("22:00", "06:00")}
# Which shifts a department fills, in order. The front desk is open all day and night.
SHIFT_ORDER = {"front_desk": ["morning", "evening", "night"], "f_and_b": ["morning", "evening"], "maintenance": ["morning", "evening"]}
SHIFT_HOURS = 8
MIN_REST_HOURS = 11
MAX_WEEK_HOURS = 48
MAX_DAYS_IN_A_ROW = 6
DAY_KEYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def many(count: int, word: str, plural: str | None = None) -> str:
    return f"{count} {word if count == 1 else plural or word + 's'}"


def staff_needed(rooms: float, rule: dict[str, Any]) -> int:
    need = max(int(rule["min_staff"]), ceil(round(rooms, 2) / float(rule["guest_ratio"])) if rooms > 0 else 0)
    return min(need, int(rule["max_staff"])) if rule.get("max_staff") is not None else need


def suggest_price(rule: dict[str, Any], resort: Resort, weekday: str, pct: float | None, demand: str | None, special: str | None) -> dict[str, Any]:
    """One price rule for the whole product: base price x demand x weekend x holiday or event."""
    base = float(rule["base_rate"])
    if demand is None:
        return {"suggested_price": None, "reasons": ["Occupancy is not known yet."], "steps": []}
    reasons, steps, price = [], [], base

    def step(label: str, multiplier: float, reason: str) -> None:
        nonlocal price
        price *= multiplier
        steps.append({"label": label, "multiplier": multiplier})
        reasons.append(reason)

    limits = {"high": f"{resort.peak}% or more", "low": f"below {resort.low}%", "medium": f"between {resort.low}% and {resort.peak}%"}
    step(f"{demand.capitalize()} demand", float(rule[f"{demand}_demand_multiplier"]), f"{demand.capitalize()} demand: {pct:g}% of rooms expected ({limits[demand]}).")
    if weekday in resort.weekend_days:
        step("Weekend", float(rule["weekend_multiplier"]), f"{weekday} uses the weekend price.")
    if special:
        step("Holiday or event", float(rule["holiday_multiplier"]), f"{special}.")
    return {"suggested_price": round(price, 2), "reasons": reasons, "steps": steps}


def _span(day: date, start: str, end: str) -> tuple[datetime, datetime]:
    a = datetime.combine(day, time.fromisoformat(start))
    b = datetime.combine(day, time.fromisoformat(end))
    return a, b if b > a else b + timedelta(days=1)


def hours(day: date, start: str, end: str) -> float:
    a, b = _span(day, start, end)
    return (b - a).total_seconds() / 3600


def department_name(key: str | None) -> str:
    return "Food and drinks" if key == "f_and_b" else (key or "").replace("_", " ").capitalize()


def _max_hours(value: Any) -> float:
    """Old rows can hold text here."""
    try:
        return min(MAX_WEEK_HOURS, float(value)) if value else MAX_WEEK_HOURS
    except (TypeError, ValueError):
        return MAX_WEEK_HOURS


def shift_name(start: str) -> str:
    """The usual shift that a shift with its own times stands in for: the one with the nearest start."""
    hour = int(start[:2])
    return min(SHIFTS, key=lambda n: min(abs(hour - int(SHIFTS[n][0][:2])), 24 - abs(hour - int(SHIFTS[n][0][:2]))))


@dataclass
class Person:
    staff_id: int
    department: str
    role: str | None = None
    days_off: set[str] = field(default_factory=set)
    shifts: set[str] | None = None
    max_hours: float = MAX_WEEK_HOURS
    booked: list[tuple[datetime, datetime]] = field(default_factory=list)

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "Person":
        av = row.get("availability") if isinstance(row.get("availability"), dict) else {}
        assert av is not None
        return cls(row["staff_id"], row["department"], row.get("role"), {str(d).lower()[:3] for d in av.get("days_off") or []},
                   set(av["shifts"]) if av.get("shifts") else None, _max_hours(av.get("max_hours_week")))  # fmt: skip

    def problems(self, day: date, start: str, end: str) -> list[str]:
        """Reasons why this person should not take this shift. Empty = fine."""
        a, b = _span(day, start, end)
        out = []
        if DAY_KEYS[day.weekday()] in self.days_off:
            out.append("This is their day off.")
        name = next((n for n, s in SHIFTS.items() if s == (start, end)), None)
        if self.shifts and name and name not in self.shifts:
            out.append(f"They do not work the {name} shift.")
        if any(s.date() == day for s, _ in self.booked):
            out.append("They already have a shift this day.")
        if any(a < e + timedelta(hours=MIN_REST_HOURS) and s < b + timedelta(hours=MIN_REST_HOURS) for s, e in self.booked):
            out.append(f"They would have less than {MIN_REST_HOURS} hours of rest.")
        # Any 7 days in a row that contain this day, not only Monday to Sunday.
        for shift_by in range(7):
            first = day - timedelta(days=shift_by)
            week = [(s, e) for s, e in self.booked if first <= s.date() < first + timedelta(days=7)]
            if sum((e - s).total_seconds() for s, e in week) / 3600 + (b - a).total_seconds() / 3600 > self.max_hours:
                out.append(f"They would work more than {self.max_hours:g} hours in 7 days.")
                break
            if len({s.date() for s, _ in week} | {day}) > MAX_DAYS_IN_A_ROW:
                out.append("They would have no free day in 7 days.")
                break
        return out

    def without(self, day: date, start: str, end: str) -> "Person":
        booked = list(self.booked)
        booked.remove(_span(day, start, end))
        return replace(self, booked=booked)

    def book(self, day: date, start: str, end: str) -> None:
        self.booked.append(_span(day, start, end))


def plan_shifts(need: dict[tuple[date, str], int], staff: Iterable[Person], required_role: dict[str, str | None], filled: Counter | None = None,
                roles_present: set[tuple[date, str]] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:  # fmt: skip
    """Fills shifts fairly: the person with the fewest hours goes first. Never breaks a rule to fill a gap.

    `filled` counts shifts already kept for a day, department and shift name. Returns (shifts, unfilled).
    """
    by_dept: dict[str, list[Person]] = defaultdict(list)
    for p in staff:
        by_dept[p.department].append(p)
    filled, roles_present = filled or Counter(), roles_present or set()
    shifts, gaps = [], []
    for (day, dept), needed in sorted(need.items()):
        order = SHIFT_ORDER.get(dept, ["morning"])
        wanted = [order[i % len(order)] for i in range(needed)]
        for name in SHIFTS:
            for _ in range(min(filled[(day, dept, name)], wanted.count(name))):
                wanted.remove(name)
        role = required_role.get(dept)
        role_open = bool(role) and (day, dept) not in roles_present
        missing: Counter = Counter()
        for name in wanted:
            start, end = SHIFTS[name]
            people = by_dept.get(dept, [])
            pool = [p for p in people if (p.role or "").lower() == (role or "").lower()] if role_open else people
            free = [p for p in pool if not p.problems(day, start, end)]
            if not free:
                missing[f"No {role} is free." if role_open else "No active staff in this department." if not people else "Nobody else is free within the rest, hours and day-off rules."] += 1
                role_open = False
                continue
            pick = min(free, key=lambda p: (sum((e - s).total_seconds() for s, e in p.booked), len(p.booked), p.staff_id))
            pick.book(day, start, end)
            role_open = False
            shifts.append({"staff_id": pick.staff_id, "date": day.isoformat(), "shift_start": start, "shift_end": end, "department": dept})
        gaps += [{"date": day.isoformat(), "department": dept, "missing": n, "reason": reason} for reason, n in missing.items()]
    return shifts, gaps
