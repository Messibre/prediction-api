import re
from datetime import date as Day
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = lambda n: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=n)]  # noqa: E731
Note = Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)]


def _email(v: str) -> str:
    v = v.strip().lower()
    if len(v) > 200 or not re.fullmatch(r"[^\s@<>,;:\"'\x00-\x1f]+@[^\s@<>,;:\"'\x00-\x1f.]+(\.[^\s@<>,;:\"'\x00-\x1f.]+)+", v):
        raise ValueError("Enter a full email address.")
    return v


Email = Annotated[str, AfterValidator(_email)]
Clock = Annotated[str, StringConstraints(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")]
Department = Annotated[str, StringConstraints(pattern=r"^[\p{L}\p{N}][\p{L}\p{M}\p{N}_]{0,39}$", to_lower=True)]  # any alphabet
Money = Annotated[float, Field(ge=0, le=10_000_000, allow_inf_nan=False)]
Multiplier = Annotated[float, Field(ge=0.1, le=10, allow_inf_nan=False)]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OverrideBody(Body):
    date: Day
    rooms: float = Field(ge=0, le=5000, allow_inf_nan=False)
    reason: Text(500)  # type: ignore[valid-type]


class PriceBody(Body):
    date: Day
    room_type: Text(60)  # type: ignore[valid-type]
    approved_price: float = Field(gt=0, le=10_000_000, allow_inf_nan=False)
    note: Note | None = None


class RuleBody(Body):
    room_type: Text(60)  # type: ignore[valid-type]
    base_rate: float = Field(gt=0, le=10_000_000, allow_inf_nan=False)
    low_demand_multiplier: Multiplier
    medium_demand_multiplier: Multiplier
    high_demand_multiplier: Multiplier
    weekend_multiplier: Multiplier
    holiday_multiplier: Multiplier
    is_active: bool = True


class OccupancyBody(Body):
    date: Day
    rooms_sold: float = Field(ge=0, le=5000, allow_inf_nan=False)
    average_rate: Money | None = None


class EventBody(Body):
    date: Day
    event_name: Text(120)  # type: ignore[valid-type]
    event_type: Note | None = None
    expected_impact: Literal["low", "medium", "high"] | None = None
    description: Note | None = None


class Availability(Body):
    days_off: list[Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]] = []
    shifts: list[Literal["morning", "evening", "night"]] = []
    max_hours_week: float | None = Field(default=None, ge=1, le=48)


class StaffBody(Body):
    name: Text(120)  # type: ignore[valid-type]
    email: Email | None = None
    department: Department
    role: Note | None = None
    hourly_rate: Money | None = None
    availability: Availability | None = None
    is_active: bool = True


class StaffPatch(Body):
    name: Text(120) | None = None  # type: ignore[valid-type]
    email: Email | None = None
    department: Department | None = None
    role: Note | None = None
    hourly_rate: Money | None = None
    availability: Availability | None = None
    is_active: bool | None = None

    @model_validator(mode="after")
    def no_empty_required(self):
        for key in ("name", "department", "is_active"):
            if key in self.model_fields_set and getattr(self, key) is None:
                raise ValueError(f"{key} cannot be empty.")
        return self


class StaffingOverrideBody(Body):
    date: Day
    department: Department
    approved_count: int = Field(ge=0, le=500)
    reason: Text(500)  # type: ignore[valid-type]


class RangeBody(Body):
    start_date: Day
    end_date: Day


class ShiftBody(Body):
    staff_id: int
    date: Day
    shift_start: Clock
    shift_end: Clock
    department: Department | None = None


class ShiftPatch(Body):
    staff_id: int | None = None
    date: Day | None = None  # type: ignore[valid-type]
    shift_start: Clock | None = None
    shift_end: Clock | None = None
    department: Department | None = None


class PromotionBody(Body):
    title: Text(120)  # type: ignore[valid-type]
    description: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] | None = None
    start_date: Day
    end_date: Day
    discount_percent: float = Field(gt=0, le=100, allow_inf_nan=False)
    room_types: list[Text(60)] = Field(default=[], max_length=30)  # type: ignore[valid-type]
    is_active: bool = True


class FeedbackBody(Body):
    date: Day
    guest_name: Annotated[str, StringConstraints(strip_whitespace=True, max_length=120)] | None = None
    rating: int = Field(ge=1, le=5)
    comment: Text(4000)  # type: ignore[valid-type]
    sentiment: Literal["positive", "neutral", "negative"]
    source: Literal["email", "survey", "admin"] = "admin"


class PreferenceItem(Body):
    notification_type: Literal["schedule_published", "peak_demand_alert", "feedback_negative", "override_confirmation", "low_occupancy_alert"]
    label: str | None = None
    is_enabled: bool
    channel: Literal["in_app", "email"] = "in_app"


class PreferencesBody(Body):
    preferences: list[PreferenceItem] = Field(max_length=20)


class SettingsBody(Body):
    settings: dict[str, object] = Field(max_length=30)


class StaffingRuleItem(Body):
    department: Department
    guest_ratio: float = Field(ge=1, le=1000, allow_inf_nan=False)
    min_staff: int = Field(ge=0, le=500)
    max_staff: int | None = Field(default=None, ge=0, le=500)
    hourly_rate: Money | None = None
    rate_confirmed: bool | None = None
    required_role: Note | None = None
    is_active: bool = True

    @model_validator(mode="after")
    def max_not_below_min(self):
        if self.max_staff is not None and self.max_staff < self.min_staff:
            raise ValueError("The most staff cannot be lower than the least staff.")
        return self


class StaffingRulesBody(Body):
    rules: list[StaffingRuleItem] = Field(min_length=1, max_length=40)


class InviteBody(Body):
    email: Email
    full_name: Text(120)  # type: ignore[valid-type]
    role: Literal["owner", "manager", "staff"]
    staff_id: int | None = None


class UserPatch(Body):
    full_name: Text(120) | None = None  # type: ignore[valid-type]
    role: Literal["owner", "manager", "staff"] | None = None
    staff_id: int | None = None
    is_active: bool | None = None


class VersionBody(Body):
    version: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._-]{1,80}$")]
