"""Fills the LOCAL stack with invented people and numbers, three logins and a small forecast model. Never run it on a real database.

    python dev/seed.py            # stack on port 54321
Logins: owner@example.test, manager@example.test, staff@example.test. Password: local-only-password
"""

import hashlib
import math
import os
import random
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import jwt
import pandas as pd

URL = f"http://localhost:{os.getenv('API_PORT', '54321')}"
SECRET = "local-only-jwt-secret-with-at-least-32-characters"
PASSWORD = "local-only-password"
MODELS = Path(os.getenv("LOCAL_MODELS", "/tmp/gezana-models"))


def today_here() -> date:
    return datetime.now(ZoneInfo("Africa/Addis_Ababa")).date()


def key(role: str) -> str:
    return jwt.encode({"role": role, "iss": "supabase", "exp": 4102444800}, SECRET, "HS256")


def env(models_too: bool = True) -> dict[str, str]:
    return {
        "APP_ENV": "development", "SUPABASE_URL": URL, "SUPABASE_ANON_KEY": key("anon"), "SUPABASE_SERVICE_ROLE_KEY": key("service_role"),
        "SUPABASE_JWT_SECRET": SECRET, "SITE_URL": os.getenv("SITE_URL", "http://localhost:3000"), "PUBLIC_API_URL": os.getenv("PUBLIC_API_URL", "http://localhost:8000"),
        "RELOAD_TOKEN": "local-only-reload-token-000000",
    }  # fmt: skip


http = httpx.Client(headers={"apikey": key("service_role"), "Authorization": f"Bearer {key('service_role')}", "Prefer": "resolution=merge-duplicates,return=representation"}, timeout=30)


def put(table: str, rows, conflict: str | None = None):
    res = http.post(f"{URL}/rest/v1/{table}", json=rows, params={"on_conflict": conflict} if conflict else None)
    if res.status_code >= 300:
        raise SystemExit(f"{table}: {res.text}")
    return res.json()


def make_user(email: str, name: str, role: str, staff_id: int | None = None) -> str:
    res = http.post(f"{URL}/auth/v1/admin/users", json={"email": email, "password": PASSWORD, "email_confirm": True})
    if res.status_code >= 300:
        raise SystemExit(f"{email}: {res.text}. Run dev/stack.sh reset first.")
    user_id = res.json()["id"]
    put("app_users", {"user_id": user_id, "email": email, "full_name": name, "role": role, "staff_id": staff_id})
    return user_id


def rooms_on(day: date) -> int:
    rng = random.Random(day.toordinal())
    busy = 1.25 if day.weekday() in (4, 5) else 1.0
    return min(120, round((62 + 16 * math.sin(day.timetuple().tm_yday / 58)) * busy + rng.gauss(0, 5)))


def add_model(version: str, shift: float = 0, days: int = 200) -> dict:
    from prophet import Prophet
    from prophet.serialize import model_to_json

    today = today_here()
    history = pd.DataFrame({"ds": pd.date_range(today - timedelta(days=days), periods=days), "y": [rooms_on(today - timedelta(days=days - i)) + shift for i in range(days)]})
    model = Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False, interval_width=0.8)
    model.fit(history)
    raw = model_to_json(model).encode()
    sha = hashlib.sha256(raw).hexdigest()
    path = f"versions/{version}/model.json"
    target = MODELS / sha[:40] / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    row = {"version": version, "hf_repo": f"local:{MODELS}", "hf_revision": sha[:40], "file_path": path, "sha256": sha, "trained_at": datetime.now(UTC).isoformat(),
           "data_from": str(today - timedelta(days=days)), "data_to": str(today - timedelta(days=1)), "row_count": days, "environment": {},
           "metrics": {"mae": 5.1, "wape": 0.074, "coverage": 0.81, "baseline_mae": 7.9, "baseline_wape": 0.116, "baseline_name": "same weekday last week", "folds": 4, "data_is_invented": True}}  # fmt: skip
    put("model_versions", row)
    return row


def main() -> None:
    today = today_here()
    d = lambda n: str(today + timedelta(days=n))  # noqa: E731
    people = [("Hana Example", "front_desk"), ("Dawit Example", "front_desk"), ("Sara Example", "front_desk"), ("ሰላም ምሳሌ", "front_desk"), ("Yonas Example", "front_desk"), ("Meron Example", "front_desk")]
    people += [(f"{n} Example", "housekeeping") for n in ("Abel", "Bethel", "Chaltu", "Eden", "Fikru", "Genet", "Helen", "Israel")]
    people += [(f"{n} Example", "f_and_b") for n in ("Kidist", "Lidya", "Mahlet", "Natnael", "Robel")] + [(f"{n} Example", "maintenance") for n in ("Samuel", "Tigist", "Wondimu")]
    staff = put("staff", [{"name": n, "department": dep, "email": f"person{i}@example.test", "hourly_rate": 90 + i, "role": "receptionist" if dep == "front_desk" else None,
                           "availability": {"days_off": ["sun"]} if i % 5 == 0 else None} for i, (n, dep) in enumerate(people)])  # fmt: skip
    put("daily_occupancy", [{"date": d(-i), "rooms_sold": rooms_on(today - timedelta(days=i)), "adr": 3100 + 25 * (i % 9)} for i in range(2, 200)], "date")
    put("resort_settings", [{"setting_key": k, "setting_value": v, "confirmed_at": datetime.now(UTC).isoformat()} for k, v in {"total_rooms": 120, "default_currency": "ETB"}.items()], "setting_key")
    put("staffing_rules", [{"department": dep, "guest_ratio": r, "min_staff": m, "hourly_rate": pay, "rate_confirmed_at": datetime.now(UTC).isoformat(), "is_active": True}
                           for dep, r, m, pay in (("housekeeping", 15, 3, 95), ("front_desk", 40, 3, 110), ("f_and_b", 30, 2, 100), ("maintenance", 60, 1, 120))], "department")  # fmt: skip
    put("pricing_rules", [{"room_type": n, "base_rate": b, "low_demand_multiplier": 0.9, "medium_demand_multiplier": 1, "high_demand_multiplier": 1.2, "weekend_multiplier": 1.1, "holiday_multiplier": 1.15} for n, b in (("Standard", 3200), ("Lake view", 4600))], "room_type")
    put("events", [{"date": d(3), "event_name": "Invented wedding", "event_type": "wedding", "expected_impact": "high"}, {"date": d(11), "event_name": "Invented teachers' meeting", "event_type": "conference", "expected_impact": "medium"}])
    put("promotions", [{"title": "Weekday rest", "description": "Invented offer: stay three nights from Monday.", "start_date": d(-10), "end_date": d(25), "discount_percent": 15, "room_types": ["Standard"]}])
    put("feedback", [{"date": d(-1), "guest_name": "Guest One", "rating": 2, "comment": "The room was cold at night and nobody answered the phone.", "sentiment": "negative", "source": "survey"},
                     {"date": d(-3), "guest_name": "Guest Two", "rating": 5, "comment": "Lovely view and very kind front desk.", "sentiment": "positive", "source": "survey"}])  # fmt: skip
    # Forecasts "saved before the day", so the accuracy screen has something true to compare in the demo.
    put("forecast_history", [{"made_on": d(-i - 1), "target_date": d(-i), "predicted_rooms": rooms_on(today - timedelta(days=i)) + random.Random(i).gauss(0, 6), "model_version": "invented"} for i in range(1, 60)])
    make_user("owner@example.test", "Olana Owner", "owner")
    make_user("manager@example.test", "Marta Manager", "manager")
    make_user("staff@example.test", "Hana Example", "staff", staff[0]["staff_id"])
    make_user("staff2@example.test", "Dawit Example", "staff", staff[1]["staff_id"])
    row = add_model("demo-1")
    http.post(f"{URL}/rest/v1/rpc/activate_model", json={"p_version": row["version"], "p_actor": "seed"}).raise_for_status()
    print("Seeded. Start the API with:\n  " + " ".join(f"{k}='{v}'" for k, v in env().items()) + " uvicorn main:app --port 8000")


if __name__ == "__main__":
    if "--env" in sys.argv:
        print("\n".join(f"export {k}='{v}'" for k, v in env().items()))
    else:
        main()
