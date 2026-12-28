from datetime import date, datetime, timedelta
from typing import Annotated
from zoneinfo import ZoneInfo

from fastapi import Depends, Query

from .errors import Problem

RESORT_ZONE = ZoneInfo("Africa/Addis_Ababa")
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def now() -> datetime:
    return datetime.now(RESORT_ZONE)


def today() -> date:
    return now().date()


def days_between(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def check_range(start: date, end: date, longest: int = 400) -> tuple[date, date]:
    if end < start:
        raise Problem("invalid", "Please check the dates.", {"end_date": "The end date is before the start date."})
    if (end - start).days >= longest:
        raise Problem("invalid", "Please check the dates.", {"end_date": f"Choose at most {longest} days."})
    return start, end


def _range(start_date: Annotated[date, Query()], end_date: Annotated[date, Query()]) -> tuple[date, date]:
    return check_range(start_date, end_date)


DateRange = Annotated[tuple[date, date], Depends(_range)]
