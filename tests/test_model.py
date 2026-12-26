import time
from pathlib import Path

from gezana_api.config import load_config
from gezana_api.holidays import holiday_on, holidays_between
from gezana_api.model_store import BadModel, fetch_file, read_model

from .conftest import ENV, day, seed

TOKEN = {"X-Api-Token": ENV["RELOAD_TOKEN"]}


def reload(client, version):
    return client.post("/model/reload", json={"version": version}, headers=TOKEN)


def test_load_refuse_and_roll_back(client, owner, manager, raw):
    raw.delete("model_versions", [("version", "like.test-*")])
    try:
        before = [d["model_rooms"] for d in manager("GET", "/forecast?days=7").json()["days"]]
        seed.add_model("test-good", shift=15, days=60)
        assert reload(client, "test-good").status_code == 200
        body = manager("GET", "/forecast?days=7").json()
        assert body["model"]["version"] == "test-good" and [d["model_rooms"] for d in body["days"]] != before

        # A changed file, code instead of JSON, and nonsense numbers: all refused, the good model stays.
        for name, content in (("test-changed", None), ("test-pickle", b"\x80\x04cos\nsystem\n(S'id'\ntR."), ("test-broken", b'{"growth": "linear"}')):
            row = seed.add_model(name, days=40)
            path = Path(row["hf_repo"].removeprefix("local:")) / row["hf_revision"] / row["file_path"]
            path.write_bytes(content or path.read_bytes() + b" ")
            if content:
                import hashlib

                raw.update("model_versions", {"sha256": hashlib.sha256(content).hexdigest()}, [("version", f"eq.{name}")])
            assert reload(client, name).status_code == 422
            assert manager("GET", "/forecast?days=1").json()["model"]["version"] == "test-good"
            assert raw.first("model_versions", "status", [("version", f"eq.{name}")]) == {"status": "rejected"}
            assert reload(client, name).status_code == 422
        assert reload(client, "nope").status_code == 404

        assert owner("POST", "/model/rollback").status_code == 200
        body = manager("GET", "/forecast?days=7").json()
        assert body["model"]["version"] == "demo-1" and [d["model_rooms"] for d in body["days"]] == before
        assert raw.count("model_versions", [("status", "eq.current")]) == 1
        assert owner("POST", "/model/activate", json={"version": "test-good"}).status_code == 200
        assert raw.first("audit_log", "admin_email,action", [("order", "id.desc"), ("action", "eq.model.activated")])["admin_email"] == "owner@example.test"
    finally:
        owner("POST", "/model/activate", json={"version": "demo-1"})
        raw.delete("model_versions", [("version", "like.test-*")])


def test_download_problem_does_not_refuse_the_model(client, raw):
    row = seed.add_model("test-lost", days=40)
    path = Path(row["hf_repo"].removeprefix("local:")) / row["hf_revision"] / row["file_path"]
    away = path.with_suffix(".away")
    try:
        path.rename(away)
        assert reload(client, "test-lost").status_code == 503
        assert raw.first("model_versions", "status", [("version", "eq.test-lost")]) == {"status": "candidate"}
        away.rename(path)
        assert reload(client, "test-lost").status_code == 200
    finally:
        client.app.state.models.activate("demo-1", "test")
        raw.delete("model_versions", [("version", "eq.test-lost")])


def test_going_back_twice_goes_back_two_steps(client, owner, raw):
    try:
        for i, name in enumerate(("test-a", "test-b", "test-c")):
            seed.add_model(name, days=40 + i)
            assert reload(client, name).status_code == 200
        seen = [owner("POST", "/model/rollback").status_code and owner("GET", "/forecast?days=1").json()["model"]["version"] for _ in range(2)]
        assert seen == ["test-b", "test-a"]
    finally:
        client.app.state.models.activate("demo-1", "test")
        raw.delete("model_versions", [("version", "like.test-*")])


def test_unsafe_sources_are_refused():
    cfg = load_config(ENV)
    ok = {"hf_repo": "a/b", "hf_revision": "main", "file_path": "x.json"}
    for change in ({}, {"file_path": "model.joblib"}, {"file_path": "../x.json", "hf_revision": "a" * 40}):
        try:
            fetch_file(cfg, ok | change)
            raise AssertionError("not refused")
        except BadModel:
            pass
    https = {k: "https://example.test" for k in ("SUPABASE_URL", "SITE_URL", "PUBLIC_API_URL")}
    try:
        fetch_file(load_config(ENV | https | {"APP_ENV": "production"}), ok | {"hf_repo": "local:/tmp", "hf_revision": "a" * 40})
        raise AssertionError("not refused")
    except BadModel:
        pass
    try:
        read_model(b"{}", "0" * 64)
        raise AssertionError("not refused")
    except BadModel as exc:
        assert "checksum" in str(exc)


def test_history_is_saved_once_a_day(app, client, raw):
    time.sleep(0.1)
    store = app.state.models
    store.save_history()
    n = raw.count("forecast_history", [("made_on", f"eq.{day(0)}")])
    assert n == 91 and store.save_history() is False
    assert raw.count("forecast_history", [("made_on", f"eq.{day(0)}")]) == n


def test_no_pickle_in_the_code():
    for f in Path("gezana_api").glob("*.py"):
        text = f.read_text()
        assert "import joblib" not in text and "import pickle" not in text


def test_holidays():
    from datetime import date

    assert "Timkat" in holiday_on(date(2024, 1, 20))["name"] and "Timkat" in holiday_on(date(2025, 1, 19))["name"]
    assert "Meskel" in holiday_on(date(2027, 9, 28))["name"] and "Fasika" in holiday_on(date(2026, 4, 12))["name"]
    assert any(h["tentative"] for h in holidays_between(date(2027, 1, 1), date(2027, 12, 31)))


def test_seed_password_is_not_a_default_anywhere():
    for f in [*Path("gezana_api").glob("*.py"), *Path("scripts").glob("*")]:
        assert seed.PASSWORD not in f.read_text(errors="ignore")
