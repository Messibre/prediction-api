"""Each flow that was broken, from the request to the row in the database."""

import csv
import dataclasses
import io
import threading
from datetime import date

import pytest

from .conftest import day, seed


def wipe(raw, table, start, end, column="date"):
    raw.delete(table, [(column, f"gte.{start}"), (column, f"lte.{end}")])


# Settings and forecast ---------------------------------------------------------------------------------


def test_opening_settings_changes_nothing_and_the_forecast_uses_rooms(owner, manager, raw):
    before = raw.select("resort_settings", "*", order="setting_key")
    assert owner("GET", "/settings").status_code == 200
    assert raw.select("resort_settings", "*", order="setting_key") == before
    try:
        assert owner("PUT", "/settings", json={"settings": {"total_rooms": 50}}).status_code == 200
        body = manager("GET", "/forecast?days=30").json()
        assert body["total_rooms"] == 50 and max(d["rooms"] for d in body["days"]) <= 50 and max(d["occupancy_pct"] for d in body["days"]) <= 100
        assert max(d["upper"] for d in body["days"] if d["upper"]) <= 50
    finally:
        owner("PUT", "/settings", json={"settings": {"total_rooms": 120}})
    row = raw.first("audit_log", "admin_email,action,details", [("action", "eq.resort_settings.update"), ("order", "id.desc")])
    assert row["admin_email"] == "owner@example.test" and row["details"]["changed"]["setting_value"] == {"from": 50, "to": 120}


def test_unconfirmed_room_number_is_not_used(owner, manager, raw):
    raw.update("resort_settings", {"confirmed_at": None}, [("setting_key", "eq.total_rooms")])
    try:
        body = manager("GET", "/forecast?days=3").json()
        assert body["total_rooms"] is None and body["days"][0]["occupancy_pct"] is None and body["days"][0]["demand"] is None
        assert "total_rooms" in [m["key"] for m in body["missing"]]
        assert manager("GET", "/pricing?days=3").json()["rows"][0]["suggested_price"] is None
    finally:
        owner("PUT", "/settings", json={"settings": {"total_rooms": 120}})


def test_settings_reject_bad_values(owner):
    for bad in ({"total_rooms": 0}, {"total_rooms": True}, {"total_rooms": 10.5}, {"unknown": 1}, {"low_demand_threshold": 90}, {"weekend_days": ["Funday"]}):
        assert owner("PUT", "/settings", json={"settings": bad}).status_code == 422


def test_demand_does_not_depend_on_days_asked(manager):
    one = manager("GET", "/forecast?days=1").json()["days"][0]
    many = manager("GET", "/forecast?days=90").json()["days"]
    assert one == many[0]
    for d in many:
        want = "high" if d["occupancy_pct"] >= 85 else "low" if d["occupancy_pct"] < 30 else "medium"
        assert d["demand"] == want


def test_override_is_final_even_on_an_event_day_and_has_no_duplicates(manager, raw):
    target = day(3)  # the seeded event day
    for rooms in (41, 40):
        assert manager("POST", "/override", json={"date": target, "rooms": rooms, "reason": "Group booking"}).status_code == 200
    d = manager("GET", "/forecast?days=5").json()["days"][3]
    assert d["events"] and d["rooms"] == 40 and d["source"] == "manager" and d["lower"] is None
    assert d["override"]["by"] == "manager@example.test"
    rows = raw.select("forecast_overrides", "is_current", [("date", f"eq.{target}")], order="id")
    assert sum(r["is_current"] for r in rows) == 1
    assert manager("DELETE", f"/override/{target}").status_code == 200
    assert manager("GET", "/forecast?days=5").json()["days"][3]["source"] == "forecast"
    assert manager("POST", "/override", json={"date": target, "rooms": 500, "reason": "x"}).status_code == 422
    assert manager("POST", "/override", json={"date": target, "rooms": 5, "reason": "x", "created_by": "someone"}).status_code == 422
    assert manager("POST", "/override", json={"date": day(-1), "rooms": 5, "reason": "x"}).status_code == 422


# Prices ------------------------------------------------------------------------------------------------


def test_price_approval_is_saved_and_logged(manager, owner, raw):
    target = day(5)
    raw.delete("pricing_approvals", [("date", f"eq.{target}")])
    row = next(r for r in manager("GET", "/pricing?days=10").json()["rows"] if r["date"] == target and r["room_type"] == "Standard")
    expected = row["base_rate"]
    for step in row["steps"]:
        expected *= step["multiplier"]
    assert row["suggested_price"] == pytest.approx(expected, abs=0.01) and row["reasons"]
    assert (
        manager("POST", "/pricing/approve", json={"date": target, "room_type": "Standard", "approved_price": 3333, "note": "Long weekend"}).status_code == 200
    )
    seen = next(r for r in owner("GET", "/pricing?days=10").json()["rows"] if r["date"] == target and r["room_type"] == "Standard")
    assert seen["approved"]["price"] == 3333 and seen["approved"]["by"] == "manager@example.test"
    saved = raw.first("pricing_approvals", "approved_price,suggested_price,note", [("date", f"eq.{target}"), ("room_type", "eq.Standard")])
    assert saved == {"approved_price": 3333, "suggested_price": row["suggested_price"], "note": "Long weekend"}
    assert owner("GET", "/audit-log?action=pricing_approvals&limit=1").json()["entries"][0]["actor"] == "manager@example.test"
    assert manager("POST", "/pricing/approve", json={"date": target, "room_type": "Castle", "approved_price": 1}).status_code == 422
    assert manager("POST", "/pricing/approve", json={"date": target, "room_type": "Standard", "approved_price": -1}).status_code == 422


def test_approved_price_can_be_withdrawn(manager):
    target = day(14)
    manager("POST", "/pricing/approve", json={"date": target, "room_type": "Standard", "approved_price": 1234})
    seen = next(r for r in manager("GET", "/pricing?days=20").json()["rows"] if r["date"] == target and r["room_type"] == "Standard")
    assert seen["approved"]["suggested_price"] == seen["suggested_price"]
    assert manager("DELETE", f"/pricing/approve/{target}/Standard").status_code == 200
    assert next(r for r in manager("GET", "/pricing?days=20").json()["rows"] if r["date"] == target and r["room_type"] == "Standard")["approved"] is None
    assert manager("DELETE", f"/pricing/approve/{target}/Standard").status_code == 404


def test_event_and_weekend_change_the_price(manager):
    rows = [r for r in manager("GET", "/pricing?days=20").json()["rows"] if r["room_type"] == "Standard"]
    assert any(s["label"] == "Holiday or event" for s in next(r for r in rows if r["date"] == day(3))["steps"])
    for r in rows:
        assert any(s["label"] == "Weekend" for s in r["steps"]) == (r["weekday"] in ("Friday", "Saturday"))


def test_new_room_type_and_delete(manager):
    rule = {
        "room_type": "Villa / 1",
        "base_rate": 9000,
        "low_demand_multiplier": 1,
        "medium_demand_multiplier": 1,
        "high_demand_multiplier": 1.3,
        "weekend_multiplier": 1,
        "holiday_multiplier": 1,
    }
    assert manager("PUT", "/pricing/rules", json=rule).status_code == 200
    assert manager("PUT", "/pricing/rules", json=rule | {"base_rate": 9500}).status_code == 200
    assert [r["base_rate"] for r in manager("GET", "/pricing/rules").json()["rules"] if r["room_type"] == "Villa / 1"] == [9500]
    assert manager("DELETE", "/pricing/rules/Villa%20%2F%201").status_code == 200
    assert "Villa / 1" not in [r["room_type"] for r in manager("GET", "/pricing/rules").json()["rules"]]


# Promotions, feedback, rooms ---------------------------------------------------------------------------


def test_promotion_create_update_delete(manager, raw):
    body = {
        "title": "New offer",
        "description": None,
        "start_date": day(1),
        "end_date": day(4),
        "discount_percent": 10,
        "room_types": ["Lake view"],
        "is_active": True,
    }
    made = manager("POST", "/promotions", json=body)
    assert made.status_code == 200
    pid = made.json()["id"]
    assert raw.first("promotions", "title,start_date,created_by", [("id", f"eq.{pid}")]) == {
        "title": "New offer",
        "start_date": day(1),
        "created_by": "manager@example.test",
    }
    assert manager("PUT", f"/promotions/{pid}", json=body | {"discount_percent": 25}).status_code == 200
    assert next(p for p in manager("GET", "/promotions").json()["promotions"] if p["id"] == pid)["discount_percent"] == 25
    assert manager("PUT", f"/promotions/{pid}", json=body | {"end_date": day(0)}).status_code == 422
    assert manager("DELETE", f"/promotions/{pid}").status_code == 200
    assert manager("DELETE", f"/promotions/{pid}").status_code == 404


def test_feedback_never_takes_room_numbers(manager, raw):
    body = {"date": day(0), "guest_name": "Test Guest", "rating": 1, "comment": "Bad", "sentiment": "negative", "source": "admin"}
    assert manager("POST", "/feedback", json=body | {"actual_rooms_sold": 999}).status_code == 422
    assert manager("POST", "/feedback", json={"date": day(0), "actual_rooms_sold": 999}).status_code == 422
    made = manager("POST", "/feedback", json=body)
    assert raw.first("feedback", "comment", [("id", f"eq.{made.json()['id']}")]) == {"comment": "Bad"}
    log = raw.first("audit_log", "details", [("action", "eq.feedback.insert"), ("order", "id.desc")])
    assert "Test Guest" not in str(log)
    assert manager("GET", "/notifications").json()["notifications"][0]["type"] == "feedback_negative"
    raw.delete("feedback", [("id", f"eq.{made.json()['id']}")])


def test_actual_rooms(manager, raw):
    assert manager("PUT", "/occupancy", json={"date": day(-1), "rooms_sold": 77, "average_rate": 3100}).status_code == 200
    assert raw.first("daily_occupancy", "rooms_sold,adr,updated_by", [("date", f"eq.{day(-1)}")]) == {
        "rooms_sold": 77,
        "adr": 3100,
        "updated_by": "manager@example.test",
    }
    for bad in ({"date": day(1), "rooms_sold": 5}, {"date": day(-1), "rooms_sold": 121}, {"date": day(-1), "rooms_sold": -1}):
        assert manager("PUT", "/occupancy", json=bad).status_code == 422
    wipe(raw, "daily_occupancy", day(-1), day(-1))


# Revenue -----------------------------------------------------------------------------------------------


def test_past_week_shows_the_past_week(manager, raw):
    r = manager("GET", f"/revenue?start_date={day(-8)}&end_date={day(-2)}").json()
    assert [d["date"] for d in r["days"]] == [day(i) for i in range(-8, -1)]
    assert {d["kind"] for d in r["days"]} == {"actual"} and r["forecast"]["days"] == 0 and r["forecast"]["revenue"] is None
    rows = raw.select("daily_occupancy", "rooms_sold,adr", [("date", f"gte.{day(-8)}"), ("date", f"lte.{day(-2)}")], order="date")
    money = sum(x["rooms_sold"] * x["adr"] for x in rows)
    assert r["actual"]["revenue"] == pytest.approx(money, abs=0.1)
    assert r["actual"]["average_rate"] == pytest.approx(money / sum(x["rooms_sold"] for x in rows), abs=0.01)
    assert r["accuracy"]["status"] == "not_enough_data" and r["accuracy"]["wape"] is None
    assert "savings" not in str(r)


def test_actual_and_forecast_stay_apart(manager):
    r = manager("GET", f"/revenue?start_date={day(-5)}&end_date={day(5)}").json()
    assert r["actual"]["days"] == 4 and r["forecast"]["days"] == 6
    for d in r["days"]:
        if d["forecast_made_on"]:
            assert d["forecast_made_on"] < d["date"]
    assert next(d for d in r["days"] if d["date"] == day(-1))["kind"] == "none"


def test_accuracy_uses_only_earlier_forecasts(manager, raw):
    target = day(-20)
    raw.upsert("forecast_history", {"made_on": target, "target_date": target, "predicted_rooms": 1, "model_version": "cheat"}, "made_on,target_date")
    r = manager("GET", f"/revenue?start_date={day(-30)}&end_date={day(-2)}").json()
    d = next(x for x in r["days"] if x["date"] == target)
    assert d["forecast_before"] != 1 and d["forecast_made_on"] == day(-21)
    assert r["accuracy"]["status"] == "ok" and r["accuracy"]["days"] == 29 and r["accuracy"]["wape"] > 0
    raw.delete("forecast_history", [("model_version", "eq.cheat")])


# Schedule ----------------------------------------------------------------------------------------------


@pytest.fixture
def empty_schedule(raw):
    raw.delete("staff_schedule", [("id", "gt.0")])
    yield
    raw.delete("staff_schedule", [("id", "gt.0")])


def check_rules(shifts, staff):
    by_person: dict = {}
    for s in shifts:
        start = date.fromisoformat(s["date"]).toordinal() * 24 + int(s["shift_start"][:2])
        length = (int(s["shift_end"][:2]) - int(s["shift_start"][:2])) % 24
        by_person.setdefault(s["staff_id"], []).append((start, start + length))
    off = {p["staff_id"]: (p["availability"] or {}).get("days_off", []) for p in staff}
    for person, spans in by_person.items():
        spans.sort()
        for (_, e), (s, _) in zip(spans, spans[1:], strict=False):
            assert s - e >= 11
        for s, _ in spans:
            window = [(a, b) for a, b in spans if s // 24 <= a // 24 < s // 24 + 7]
            assert sum(b - a for a, b in window) <= 48 and len(window) <= 6
            if "sun" in off[person]:
                assert date.fromordinal(s // 24).weekday() != 6


def test_generate_edit_publish(manager, staff, client, tokens, raw, empty_schedule):
    span = {"start_date": day(0), "end_date": day(6)}
    q = f"?start_date={day(0)}&end_date={day(6)}"
    made = manager("POST", "/schedule/generate", json=span)
    assert made.status_code == 200, made.text
    s = manager("GET", "/schedule" + q).json()
    assert made.json()["created"] == len(s["shifts"]) == s["draft_count"] > 40
    check_rules(s["shifts"], s["staff"])
    need = sum(c["needed"] for c in s["coverage"])
    assert need == len(s["shifts"]) + sum(u["missing"] for u in made.json()["unfilled"])
    for c in s["coverage"]:
        assert c["assigned"] <= c["needed"]
    again = manager("POST", "/schedule/generate", json=span).json()
    assert again["created"] == made.json()["created"]  # drafts are replaced, not added twice
    assert staff("GET", "/my/shifts" + q).json() == {"linked": True, "shifts": []}  # drafts are hidden

    shifts = manager("GET", "/schedule" + q).json()["shifts"]
    first = shifts[0]
    changed = manager("PUT", f"/schedule/shifts/{first['id']}", json={"shift_start": "09:00", "shift_end": "17:00"})
    assert changed.json()["shift"]["shift_start"] == "09:00" and changed.json()["shift"]["source"] == "manual"
    same_day = next(x for x in shifts if x["date"] == first["date"] and x["staff_id"] != first["staff_id"])
    assert manager("PUT", f"/schedule/shifts/{same_day['id']}", json={"staff_id": first["staff_id"]}).status_code == 409
    kept = manager("POST", "/schedule/generate", json=span).json()
    assert kept["kept"] == 1
    assert next(x for x in manager("GET", "/schedule" + q).json()["shifts"] if x["id"] == first["id"])["shift_start"] == "09:00"

    done = manager("POST", "/schedule/publish", json=span).json()
    assert done["message"] == "Published. Emails are not set up." and done["email"] == {"enabled": False, "sent": 0, "failed": 0}
    assert done["published"] == len(manager("GET", "/schedule" + q).json()["shifts"])
    mine = staff("GET", "/my/shifts" + q).json()["shifts"]
    all_mine = raw.select("staff_schedule", "id", [("staff_id", "eq.1")], order="id")
    assert mine and {x["id"] for x in mine} == {x["id"] for x in all_mine}
    assert staff("GET", "/notifications").json()["notifications"][0]["title"] == "New shifts"
    assert manager("POST", "/schedule/publish", json=span).status_code == 409
    assert client.get("/schedule" + q, headers={"Authorization": f"Bearer {tokens['staff']}"}).status_code == 403


def test_two_people_cannot_double_book_at_the_same_time(manager, empty_schedule):
    body, codes = {"staff_id": 2, "date": day(2), "shift_start": "08:00", "shift_end": "16:00"}, []
    jobs = [threading.Thread(target=lambda: codes.append(manager("POST", "/schedule/shifts", json=body).status_code)) for _ in range(4)]
    [j.start() for j in jobs]
    [j.join() for j in jobs]
    assert sorted(codes) == [200, 409, 409, 409]


def test_need_follows_overrides_and_warnings_are_shown(manager, empty_schedule):
    assert manager("POST", "/staffing/override", json={"date": day(4), "department": "maintenance", "approved_count": 0, "reason": "Closed"}).status_code == 200
    d = manager("GET", f"/staffing?start_date={day(4)}&end_date={day(4)}").json()["days"][0]
    part = next(p for p in d["departments"] if p["department"] == "maintenance")
    assert part["approved"] == 0 and part["needed"] == 0 and part["recommended"] > 0 and d["cost"] > 0
    manager("POST", "/schedule/shifts", json={"staff_id": 3, "date": day(2), "shift_start": "22:00", "shift_end": "06:00"})
    warn = manager("POST", "/schedule/shifts", json={"staff_id": 3, "date": day(3), "shift_start": "08:00", "shift_end": "16:00"}).json()["warnings"]
    assert any("rest" in w for w in warn)
    assert manager("POST", "/schedule/generate", json={"start_date": day(-1), "end_date": day(1)}).status_code == 422


def test_staff_add_edit_switch_off(manager, raw):
    made = manager("POST", "/staff", json={"name": "ትዕግስት New", "department": "front_desk", "hourly_rate": 100, "availability": {"days_off": ["mon"]}})
    sid = made.json()["staff_id"]
    assert manager("PUT", f"/staff/{sid}", json={"hourly_rate": None, "role": "receptionist"}).status_code == 200
    assert raw.first("staff", "hourly_rate,role,is_active", [("staff_id", f"eq.{sid}")]) == {"hourly_rate": None, "role": "receptionist", "is_active": True}
    assert manager("PUT", f"/staff/{sid}", json={"name": None}).status_code == 422
    assert manager("DELETE", f"/staff/{sid}").status_code == 200
    assert sid not in [s["staff_id"] for s in manager("GET", "/staff").json()["staff"]]
    assert sid in [s["staff_id"] for s in manager("GET", "/staff?include_inactive=true").json()["staff"]]
    raw.delete("staff", [("staff_id", f"eq.{sid}")])


# Notifications -----------------------------------------------------------------------------------------


def test_notifications_and_preferences(manager, owner, raw):
    uid = manager("GET", "/me").json()["user_id"]
    raw.delete("notifications", [("id", "gt.0")])
    rows = raw.insert("notifications", [{"user_id": uid, "type": "x", "title": str(i), "message": "m"} for i in range(3)])
    assert manager("GET", "/notifications").json()["unread"] == 3
    assert owner("PUT", f"/notifications/{rows[0]['id']}/read").status_code == 404  # not theirs
    assert owner("DELETE", f"/notifications/{rows[0]['id']}").status_code == 404
    assert manager("PUT", f"/notifications/{rows[0]['id']}/read").status_code == 200
    assert manager("DELETE", "/notifications/clear-all").json() == {"ok": True, "removed": 1}
    assert manager("DELETE", f"/notifications/{rows[1]['id']}").status_code == 200
    assert manager("PUT", "/notifications/read-all").status_code == 200
    assert manager("GET", "/notifications").json()["unread"] == 0
    prefs = manager("GET", "/notification-preferences").json()["preferences"]
    try:
        for _ in range(2):
            assert (
                manager(
                    "PUT",
                    "/notification-preferences",
                    json={"preferences": [p | {"is_enabled": p["notification_type"] != "override_confirmation"} for p in prefs]},
                ).status_code
                == 200
            )
        manager("DELETE", "/notifications/clear-all")
        manager("POST", "/override", json={"date": day(20), "rooms": 30, "reason": "test"})
        assert manager("GET", "/notifications").json()["notifications"] == []  # switched off
        assert owner("GET", "/notifications").json()["notifications"][0]["type"] == "override_confirmation"
    finally:
        manager("PUT", "/notification-preferences", json={"preferences": prefs})
        manager("DELETE", f"/override/{day(20)}")


# Exports, backup and audit -----------------------------------------------------------------------------


def test_exports(manager, raw):
    bad = raw.insert(
        "feedback",
        {"date": day(-6), "guest_name": '=HYPERLINK("http://x")', "rating": 3, "comment": "+1 <b>good</b> ሰላም", "sentiment": "neutral", "source": "survey"},
    )[0]
    q = f"?start_date={day(-6)}&end_date={day(-6)}"
    res = manager("GET", "/exports/feedback" + q)
    rows = list(csv.DictReader(io.StringIO(res.content.decode("utf-8-sig"))))
    assert len(rows) == 1 and rows[0]["Guest"].startswith("'=") and rows[0]["Comment"].startswith("'+1")
    assert f"feedback-{day(-6)}-to-{day(-6)}.csv" in res.headers["content-disposition"]
    raw.delete("feedback", [("id", f"eq.{bad['id']}")])
    f = list(csv.DictReader(io.StringIO(manager("GET", f"/exports/forecast?start_date={day(0)}&end_date={day(4)}").content.decode("utf-8-sig"))))
    assert [r["Date"] for r in f] == [day(i) for i in range(5)] and f[0]["Rooms expected"]
    a = list(csv.DictReader(io.StringIO(manager("GET", f"/exports/occupancy?start_date={day(-4)}&end_date={day(-2)}").content.decode("utf-8-sig"))))
    assert [r["Date"] for r in a] == [day(-4), day(-3), day(-2)]
    for kind in ("forecast", "occupancy", "schedule", "feedback", "promotions"):
        pdf = manager("GET", f"/exports/{kind}?start_date={day(-3)}&end_date={day(6)}&format=pdf")
        assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    assert manager("GET", "/exports/users" + q).status_code == 422
    assert manager("GET", "/audit-log?action=export&limit=1").json()["entries"][0]["details"]["name"] == "promotions"


def test_backup_is_complete_and_logged(owner, raw):
    raw.insert("events", [{"date": day(-900 + i % 300), "event_name": f"bulk {i}"} for i in range(1200)])
    try:
        body = owner("GET", "/backup").json()
        assert len(body["tables"]["events"]) == raw.count("events") > 1200  # more than one page
    finally:
        raw.delete("events", [("event_name", "like.bulk*")])
    assert raw.first("audit_log", "action", [("order", "id.desc"), ("action", "like.backup*")]) == {"action": "backup.downloaded"}


def test_change_is_undone_when_the_log_fails(manager, raw):
    """The log and the change are one transaction."""
    import psycopg

    dsn = f"postgres://postgres:postgres@localhost:{int(seed.URL.rsplit(':', 1)[1]) + 1}/postgres"
    with psycopg.connect(dsn, autocommit=True) as pg:
        pg.execute("alter table audit_log add constraint broken check (action not like 'events.%') not valid")
        try:
            assert manager("POST", "/events", json={"date": day(9), "event_name": "Not saved"}).status_code >= 400
        finally:
            pg.execute("alter table audit_log drop constraint broken")
    assert raw.count("events", [("event_name", "eq.Not saved")]) == 0


def test_today(manager, staff):
    body = manager("GET", "/today").json()
    assert body["occupancy"]["rooms"] and len(body["occupancy"]["week"]) == 7
    assert {d["kind"] for d in body["decisions"]} >= {"prices", "unfilled", "actuals"}
    assert body["changes"] and all(d["count"] > 0 for d in body["decisions"])
    assert staff("GET", "/today").status_code == 403


def test_today_shows_every_published_shift_of_today(manager, raw, empty_schedule, monkeypatch):
    from datetime import datetime

    from gezana_api import routes_plan

    raw.insert("staff_schedule", [
        {"staff_id": 1, "date": day(-1), "shift_start": "22:00", "shift_end": "06:00", "department": "front_desk", "status": "published"},
        {"staff_id": 2, "date": day(0), "shift_start": "08:00", "shift_end": "16:00", "department": "front_desk", "status": "published"},
        {"staff_id": 3, "date": day(0), "shift_start": "22:00", "shift_end": "06:00", "department": "front_desk", "status": "published"},
        {"staff_id": 4, "date": day(1), "shift_start": "08:00", "shift_end": "16:00", "department": "front_desk", "status": "draft"},
    ])  # fmt: skip

    def at(clock):
        monkeypatch.setattr(routes_plan, "now", lambda: datetime.fromisoformat(f"{day(0)}T{clock}:00+03:00"))
        body = manager("GET", "/today").json()
        return {s["staff_id"]: s["state"] for s in body["on_shift"]}, {d["kind"]: d for d in body["decisions"]}

    assert at("05:00")[0] == {1: "now", 2: "later", 3: "later"}
    assert at("09:00")[0] == {2: "now", 3: "later"}
    people, decisions = at("23:00")
    assert people == {2: "finished", 3: "now"} and decisions["schedule"]["href"] == f"/schedule?week={day(1)}"


def test_today_names_approved_prices_that_need_a_check(manager, raw):
    manager("POST", "/pricing/approve", json={"date": day(2), "room_type": "Standard", "approved_price": 3000})
    try:
        assert "price_check" not in {d["kind"] for d in manager("GET", "/today").json()["decisions"]}, "an own price is not a change"
        res = manager("POST", "/override", json={"date": day(2), "rooms": 119, "reason": "Group"})
        assert res.status_code == 200, res.text
        assert {d["kind"]: d["count"] for d in manager("GET", "/today").json()["decisions"]}["price_check"] == 1
    finally:
        manager("DELETE", f"/override/{day(2)}")
        manager("DELETE", f"/pricing/approve/{day(2)}/Standard")


def test_an_answer_that_got_lost_is_not_called_not_saved(app):
    import httpx

    from gezana_api.db import Db
    from gezana_api.errors import Problem

    def ask(method, answer):
        db = Db(httpx.Client(transport=httpx.MockTransport(answer)), "http://db", "k", "t")
        with pytest.raises(Problem) as e:
            db._send(method, "feedback")
        return e.value.unsure, e.value.message

    def lost(request):
        raise httpx.ReadTimeout("late")

    def closed(request):
        raise httpx.ConnectError("closed")

    assert ask("POST", lost)[0] and "do not know" in ask("POST", lost)[1]
    assert not ask("POST", closed)[0] and "Nothing was saved" in ask("POST", closed)[1]
    assert not ask("GET", lost)[0] and ask("POST", lambda r: httpx.Response(504))[0]


def test_system_page_hides_errors(owner):
    assert set(owner("GET", "/system").json()) == {"api", "database", "model", "assistant", "email"}


def test_database_down_is_said_plainly(owner, app, monkeypatch):
    monkeypatch.setattr(app.state, "cfg", dataclasses.replace(app.state.cfg, supabase_url="http://localhost:1"))
    res = owner("PUT", "/occupancy", json={"date": day(-1), "rooms_sold": 5})
    assert res.status_code == 503 and res.json()["error"]["code"] == "service_down" and "localhost" not in res.text


# Found by the independent review ------------------------------------------------------------------------


def test_generate_fills_the_shifts_that_are_really_empty(manager, empty_schedule):
    span = {"start_date": day(2), "end_date": day(2)}
    manager("POST", "/schedule/shifts", json={"staff_id": 5, "date": day(2), "shift_start": "22:00", "shift_end": "06:00", "department": "front_desk"})
    manager("POST", "/schedule/generate", json=span)
    body = manager("GET", f"/schedule?start_date={day(2)}&end_date={day(2)}").json()
    need = next(c["needed"] for c in body["coverage"] if c["department"] == "front_desk")
    starts = sorted(s["shift_start"] for s in body["shifts"] if s["department"] == "front_desk")
    assert starts.count("22:00") == max(1, need // 3) and "08:00" in starts


def test_switched_off_person_does_not_count(manager, raw, empty_schedule):
    sid = manager("POST", "/staff", json={"name": "Leaving", "department": "maintenance"}).json()["staff_id"]
    manager("POST", "/schedule/shifts", json={"staff_id": sid, "date": day(2), "shift_start": "08:00", "shift_end": "16:00"})
    assert manager("DELETE", f"/staff/{sid}").json() == {"ok": True, "future_shifts": 1}
    body = manager("GET", f"/schedule?start_date={day(2)}&end_date={day(2)}").json()
    assert next(c["assigned"] for c in body["coverage"] if c["department"] == "maintenance") == 0
    assert body["shifts"][0]["staff_active"] is False and "switched off" in body["shifts"][0]["warnings"][0]
    raw.delete("staff_schedule", [("staff_id", f"eq.{sid}")])
    raw.delete("staff", [("staff_id", f"eq.{sid}")])


def test_team_size_can_go_back_to_the_forecast(manager):
    def part():
        d = manager("GET", f"/staffing?start_date={day(6)}&end_date={day(6)}").json()["days"][0]
        return next(p for p in d["departments"] if p["department"] == "housekeeping")

    before = part()
    manager("POST", "/staffing/override", json={"date": day(6), "department": "housekeeping", "approved_count": 1, "reason": "x"})
    assert part()["needed"] == 1
    assert manager("DELETE", f"/staffing/override/{day(6)}/housekeeping").status_code == 200
    assert part() == before
    assert manager("DELETE", f"/staffing/override/{day(6)}/housekeeping").status_code == 404


def test_changed_shift_is_marked_and_names_both_days(manager, staff, empty_schedule):
    s = manager("POST", "/schedule/shifts", json={"staff_id": 1, "date": day(3), "shift_start": "08:00", "shift_end": "16:00"}).json()["shift"]
    manager("POST", "/schedule/publish", json={"start_date": day(3), "end_date": day(3)})
    q = f"/my/shifts?start_date={day(0)}&end_date={day(9)}"
    assert staff("GET", q).json()["shifts"][0]["changed_at"] is None
    manager("PUT", f"/schedule/shifts/{s['id']}", json={"date": day(4)})
    assert staff("GET", q).json()["shifts"][0]["changed_at"]
    message = staff("GET", "/notifications").json()["notifications"][0]["message"]
    assert day(3) in message and day(4) in message


def test_long_text_in_pdf_and_strange_csv_cells(manager, raw):
    row = raw.insert("feedback", {"date": day(-6), "rating": 3, "comment": "very long text " * 260, "sentiment": "neutral", "source": "survey"})[0]
    assert manager("GET", f"/exports/feedback?start_date={day(-6)}&end_date={day(-6)}&format=pdf").status_code == 200
    raw.delete("feedback", [("id", f"eq.{row['id']}")])
    from gezana_api.exports import safe_cell

    for bad in ("\uff1d1", "\u00a0=1", "\u200b=1", " +1", "\t1"):
        assert safe_cell(bad).startswith("'")
    assert safe_cell("ሰላም - good") == "ሰላም - good" and safe_cell(-5) == "-5"


def test_deleted_room_type_does_not_change_revenue(manager, raw):
    q = f"/revenue?start_date={day(12)}&end_date={day(12)}"
    manager("POST", "/pricing/approve", json={"date": day(12), "room_type": "Standard", "approved_price": 3000})
    assert manager("GET", q).json()["forecast"]["days_without_price"] == 1, "one of two room types is not a price for the whole house"
    manager("POST", "/pricing/approve", json={"date": day(12), "room_type": "Lake view", "approved_price": 3000})
    raw.insert("pricing_approvals", {"date": day(12), "room_type": "Tent", "approved_price": 100000})
    assert manager("GET", q).json()["forecast"]["average_rate"] == 3000
    raw.delete("pricing_approvals", [("date", f"eq.{day(12)}")])


def test_limits_are_compared_with_the_values_in_use(owner, raw):
    raw.upsert("resort_settings", {"setting_key": "peak_demand_threshold", "setting_value": 95, "confirmed_at": None}, "setting_key")
    try:
        assert owner("PUT", "/settings", json={"settings": {"low_demand_threshold": 90}}).status_code == 422
    finally:
        raw.delete("resort_settings", [("setting_key", "eq.peak_demand_threshold")])


def test_strange_values_are_refused_and_not_a_crash(manager, owner):
    assert manager("GET", "/audit-log?end_date=9999-12-31").status_code == 422
    assert manager("POST", "/schedule/shifts", json={"staff_id": 1, "date": "0001-01-01", "shift_start": "08:00", "shift_end": "16:00"}).status_code == 422
    assert manager("POST", "/events", json={"date": day(9), "event_name": "a\x00b"}).status_code == 422
    assert owner("PUT", "/users/abc", json={"role": "staff"}).status_code == 422
    for bad in ("x@b.co\nBcc:y", "a b@c.de", "a@b", "a@@b.co", "a@b..co", "a,b@c.de"):
        assert manager("POST", "/staff", json={"name": "X", "department": "front_desk", "email": bad}).status_code == 422


def test_old_availability_with_text_does_not_stop_the_plan():
    from gezana_api.planning import Person

    assert Person.from_row({"staff_id": 1, "department": "x", "availability": {"max_hours_week": "full"}}).max_hours == 48
