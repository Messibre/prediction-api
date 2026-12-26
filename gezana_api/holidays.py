import csv
from datetime import date
from functools import lru_cache
from pathlib import Path

FILE = Path(__file__).resolve().parent.parent / "data" / "ethiopian_holidays.csv"


@lru_cache
def _all() -> dict[date, dict]:
    out: dict[date, dict] = {}
    with FILE.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            day = date.fromisoformat(row["ds"])
            tentative = row["tentative"].strip().lower() == "true"
            if day in out:  # two holidays on one day
                out[day] = {"name": f"{out[day]['name']}, {row['name']}", "tentative": out[day]["tentative"] or tentative}
            else:
                out[day] = {"name": row["name"], "tentative": tentative}
    return out


def holiday_on(day: date) -> dict | None:
    return _all().get(day)


def holidays_between(start: date, end: date) -> list[dict]:
    return [{"date": d.isoformat(), **h} for d, h in sorted(_all().items()) if start <= d <= end]
