"""Resort settings: one list of known keys, their rules, and what counts as confirmed."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .dates import WEEKDAYS
from .db import Db
from .errors import Problem


def _whole(low: int, high: int) -> Callable[[Any], int]:
    def parse(v: Any) -> int:
        if isinstance(v, bool) or not isinstance(v, (int, float, str)):
            raise ValueError
        number = float(v)
        if number != int(number) or not low <= number <= high:
            raise ValueError
        return int(number)

    return parse


def _currency(v: Any) -> str:
    if v not in ("ETB", "USD", "EUR"):
        raise ValueError
    return v


def _weekdays(v: Any) -> list[str]:
    if not isinstance(v, list) or any(d not in WEEKDAYS for d in v):
        raise ValueError
    return [d for d in WEEKDAYS if d in v]


@dataclass(frozen=True)
class Spec:
    label: str
    help: str
    parse: Callable[[Any], Any]
    default: Any  # None = the owner must enter it


SPECS: dict[str, Spec] = {
    "total_rooms": Spec("Number of rooms", "Rooms the resort can sell each night. A whole number from 1 to 5000.", _whole(1, 5000), None),
    "default_currency": Spec("Currency", "ETB, USD or EUR.", _currency, "ETB"),
    "peak_demand_threshold": Spec("High demand from (%)", "A day is high demand from this share of rooms. 1 to 100.", _whole(1, 100), 85),
    "low_demand_threshold": Spec("Low demand below (%)", "A day is low demand below this share of rooms. 0 to 99.", _whole(0, 99), 30),
    "weekend_days": Spec("Weekend days", "Days that use the weekend price.", _weekdays, ["Friday", "Saturday"]),
    "forecast_horizon_days": Spec("Days to forecast", "How many days the forecast page shows first. 7 to 365.", _whole(7, 365), 90),
}


@dataclass(frozen=True)
class Resort:
    total_rooms: int | None
    currency: str
    peak: int
    low: int
    weekend_days: list[str]
    horizon: int

    def occupancy(self, rooms: float | None) -> float | None:
        if rooms is None or not self.total_rooms:
            return None
        return round(rooms / self.total_rooms * 100, 1)

    def demand(self, pct: float | None) -> str | None:
        if pct is None:
            return None
        return "high" if pct >= self.peak else "low" if pct < self.low else "medium"


MISSING_ROOMS = {"key": "total_rooms", "message": "Enter the number of rooms to see occupancy, demand and prices.", "href": "/settings"}


def list_settings(db: Db) -> list[dict[str, Any]]:
    rows = {r["setting_key"]: r for r in db.select("resort_settings", "setting_key,setting_value,updated_by,updated_at,confirmed_at", order="setting_key")}
    out = []
    for key, spec in SPECS.items():
        row = rows.get(key)
        value, usable = spec.default, False
        if row is not None:
            try:
                value, usable = spec.parse(row["setting_value"]), True
            except (ValueError, TypeError):
                pass
        confirmed = bool(usable and row and row["confirmed_at"])
        out.append(
            {"key": key, "value": value, "confirmed": confirmed, "label": spec.label, "help": spec.help,
             "updated_by": row["updated_by"] if row and confirmed else None, "updated_at": row["updated_at"] if row and confirmed else None}  # fmt: skip
        )
    return out


def load_resort(db: Db) -> Resort:
    values = {s["key"]: s for s in list_settings(db)}
    # The old code replaced saved settings with defaults, so unconfirmed values are not trusted.
    v = {k: s["value"] if s["confirmed"] else SPECS[k].default for k, s in values.items()}
    return Resort(v["total_rooms"], v["default_currency"], v["peak_demand_threshold"], v["low_demand_threshold"], v["weekend_days"], v["forecast_horizon_days"])


def save_settings(db: Db, changes: dict[str, Any], stamp: str) -> None:
    fields, rows = {}, []
    for key, value in changes.items():
        spec = SPECS.get(key)
        if spec is None:
            fields[key] = "This setting does not exist."
            continue
        try:
            rows.append({"setting_key": key, "setting_value": spec.parse(value), "confirmed_at": stamp})
        except (ValueError, TypeError):
            fields[key] = spec.help
    if fields:
        raise Problem("invalid", "Please check the marked fields.", fields)
    if not rows:
        raise Problem("invalid", "There is nothing to save.")
    current = {s["key"]: s["value"] for s in list_settings(db)} | {r["setting_key"]: r["setting_value"] for r in rows}
    if current["low_demand_threshold"] >= current["peak_demand_threshold"]:
        raise Problem("invalid", "Please check the marked fields.", {"low_demand_threshold": "This must be lower than the high demand value."})
    db.upsert("resort_settings", rows, "setting_key")
