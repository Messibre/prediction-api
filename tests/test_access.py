"""Who may do what: every endpoint, with no login, a bad login and each wrong role."""

import threading
import time
import uuid

import httpx
import jwt
import pytest
from fastapi.routing import APIRoute

from gezana_api import chat, routes_office, routes_plan, routes_team
from gezana_api.auth import PUBLIC_ROUTES, allow
from gezana_api.config import ConfigError, load_config

from .conftest import ENV, As, day, login, seed

ROUTES = [(m, r.path, next(d.call.allowed_roles for d in r.dependant.dependencies if hasattr(d.call, "allowed_roles")))
          for router in (routes_plan.router, routes_team.router, routes_office.router, chat.router) for r in router.routes if isinstance(r, APIRoute)
          for m in r.methods if (m, r.path) not in PUBLIC_ROUTES]  # fmt: skip


def url(path: str) -> str:
    for name, value in {"{day}": day(1), "{room_type:path}": "x", "{kind}": "feedback", "{user_id}": str(uuid.uuid4())}.items():
        path = path.replace(name, value)
    return path.split("{")[0] + "999999" + path.split("}")[-1] if "{" in path else path


def forged(**changes) -> str:
    claims = {"sub": str(uuid.uuid4()), "aud": "authenticated", "role": "authenticated", "exp": int(time.time()) + 600} | changes
    return jwt.encode(claims, seed.SECRET, "HS256")


def test_every_endpoint_is_listed():
    assert len(ROUTES) >= 55


@pytest.mark.parametrize("method,path,roles", ROUTES)
def test_closed(client, tokens, method, path, roles):
    target = url(path)
    assert client.request(method, target, json={}).status_code == 401
    for bad in ("Bearer nonsense", "Basic abc", f"Bearer {ENV['SUPABASE_ANON_KEY']}", f"Bearer {ENV['SUPABASE_SERVICE_ROLE_KEY']}"):
        assert client.request(method, target, json={}, headers={"Authorization": bad}).status_code == 401
    if "staff" not in roles:
        assert client.request(method, target, json={}, headers={"Authorization": f"Bearer {tokens['staff']}"}).status_code == 403
    if "manager" not in roles:
        assert client.request(method, target, json={}, headers={"Authorization": f"Bearer {tokens['manager']}"}).status_code == 403


def test_owner_only_list():
    only_owner = {p for _, p, roles in ROUTES if roles == ("owner",)}
    assert {
        "/backup",
        "/settings",
        "/settings/staffing-rules",
        "/users",
        "/users/invite",
        "/users/{user_id}",
        "/users/{user_id}/reset-link",
        "/system",
        "/model/activate",
        "/model/rollback",
    } == only_owner


@pytest.mark.parametrize("token", [
    forged(exp=int(time.time()) - 60), forged(aud="other"), forged(role="service_role"),
    jwt.encode({"sub": "x", "aud": "authenticated", "role": "authenticated", "exp": 4102444800}, "another-secret-that-is-long-enough-000", "HS256"),
    jwt.encode({"sub": "x", "aud": "authenticated", "role": "authenticated", "exp": 4102444800}, None, "none"),
])  # fmt: skip
def test_bad_tokens(client, token):
    assert client.get("/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_login_without_invite_has_no_access(client):
    res = client.get("/me", headers={"Authorization": f"Bearer {forged()}"})
    assert res.status_code == 403 and res.json()["error"]["code"] == "no_access"


def test_public_health_says_nothing(client):
    res = client.get("/health")
    assert res.json() == {"status": "ok"}
    assert client.get("/").status_code == 404


def test_reload_needs_its_own_secret(client, tokens):
    for headers in ({}, {"X-Api-Token": "wrong"}, {"Authorization": f"Bearer {tokens['owner']}"}):
        assert client.post("/model/reload", json={"version": "demo-1"}, headers=headers).status_code == 401


def test_no_sign_up():
    res = httpx.post(
        f"{seed.URL}/auth/v1/signup", json={"email": "stranger@example.test", "password": "long-password-1"}, headers={"apikey": ENV["SUPABASE_ANON_KEY"]}
    )
    assert res.status_code in (403, 422)


@pytest.mark.parametrize("name", ["SUPABASE_URL", "SUPABASE_ANON_KEY", "SUPABASE_SERVICE_ROLE_KEY", "SUPABASE_JWT_SECRET", "SITE_URL"])
def test_server_refuses_to_start_without_settings(name):
    with pytest.raises(ConfigError):
        load_config({k: v for k, v in ENV.items() if k != name})


def test_config_refuses_unsafe_values():
    for change in ({"APP_ENV": "production"}, {"ALLOWED_ORIGINS": "*"}, {"SUPABASE_JWT_SECRET": "short"}):
        with pytest.raises(ConfigError):
            load_config(ENV | change)


def test_docs_are_closed_in_production():
    from gezana_api.app import create_app

    https = {k: "https://example.test" for k in ("SUPABASE_URL", "SITE_URL", "PUBLIC_API_URL")}
    app = create_app(load_config(ENV | https | {"APP_ENV": "production"}))
    assert app.docs_url is None and app.openapi_url is None and app.redoc_url is None


def test_route_without_a_role_stops_the_server():
    from fastapi import APIRouter, FastAPI

    from gezana_api.auth import assert_all_routes_closed

    router = APIRouter()
    router.get("/open")(lambda: {})
    with pytest.raises(RuntimeError):
        assert_all_routes_closed(FastAPI(), [router])
    assert allow("owner").allowed_roles == ("owner",)


# The database itself also refuses, even if someone skips the API. -------------------------------------


def rest(token: str, method: str, path: str, **kw) -> httpx.Response:
    return httpx.request(method, f"{seed.URL}/rest/v1/{path}", headers={"apikey": ENV["SUPABASE_ANON_KEY"], "Authorization": f"Bearer {token}"}, **kw)


TABLES = ["daily_occupancy", "events", "ethiopian_holidays", "staff", "staff_schedule", "staffing_rules", "staffing_ratios", "staff_overrides", "pricing_rules", "pricing_approvals", "forecast_overrides",
          "actual_vs_predicted", "feedback", "promotions", "notifications", "notification_preferences", "audit_log", "resort_settings", "chat_history", "app_users", "chat_tickets", "chat_usage", "forecast_history", "model_versions", "forecast_before"]  # fmt: skip


@pytest.mark.parametrize("table", TABLES)
def test_no_table_is_public(table, tokens):
    assert rest(ENV["SUPABASE_ANON_KEY"], "GET", table).status_code in (401, 403)
    rows = rest(tokens["staff"], "GET", table)
    if table not in ("staff", "staff_schedule", "notifications", "notification_preferences", "app_users", "chat_history"):
        assert rows.status_code == 403 or rows.json() == []


def test_staff_database_view(tokens):
    me = rest(tokens["staff"], "GET", "staff?select=staff_id,name").json()
    assert [r["name"] for r in me] == ["Hana Example"]
    assert [r["email"] for r in rest(tokens["staff"], "GET", "app_users?select=email").json()] == ["staff@example.test"]
    rest(tokens["staff"], "PATCH", "app_users?email=eq.staff@example.test", json={"role": "owner"})
    assert rest(tokens["staff"], "GET", "app_users?select=role").json() == [{"role": "staff"}]


def test_manager_cannot_change_roles_or_settings_or_log(tokens, raw):
    m = tokens["manager"]
    rest(m, "PATCH", "app_users?email=eq.manager@example.test", json={"role": "owner"})
    assert raw.first("app_users", "role", [("email", "eq.manager@example.test")]) == {"role": "manager"}
    assert rest(m, "POST", "resort_settings", json={"setting_key": "x", "setting_value": 1}).status_code == 403
    assert rest(m, "POST", "audit_log", json={"action": "fake"}).status_code == 403
    assert rest(m, "DELETE", "audit_log?id=gt.0").status_code == 403
    for fn, args in (
        ("activate_model", {"p_version": "demo-1", "p_actor": "x"}),
        ("use_chat_ticket", {"p_hash": "x"}),
        ("count_chat_question", {"p_user": str(uuid.uuid4()), "p_day": day(0), "p_user_limit": 1, "p_total_limit": 1}),
    ):
        assert rest(m, "POST", f"rpc/{fn}", json=args).status_code in (401, 403, 404)


def test_private_rows_stay_private_in_the_database(tokens, manager, raw):
    ids = {r["email"].split("@")[0]: r["user_id"] for r in raw.select("app_users", "email,user_id", order="email")}
    shift = raw.insert("staff_schedule", {"staff_id": 1, "date": day(40), "shift_start": "08:00", "shift_end": "16:00", "status": "draft", "source": "manual"})[
        0
    ]
    note = raw.insert("notifications", {"user_id": ids["manager"], "type": "x", "title": "private", "message": "m"})[0]
    talk = raw.insert("chat_history", {"user_id": ids["manager"], "session_id": "s", "role": "user", "content": "private"})[0]
    try:
        for who in ("staff", "staff2", "owner"):
            assert rest(tokens[who], "GET", f"notifications?id=eq.{note['id']}").json() == []
            assert rest(tokens[who], "GET", f"chat_history?id=eq.{talk['id']}").json() == []
            assert all(r["user_id"] == ids[who] for r in rest(tokens[who], "GET", "notification_preferences").json())
            rest(tokens[who], "DELETE", f"notifications?id=eq.{note['id']}")
        assert rest(tokens["staff"], "GET", f"staff_schedule?id=eq.{shift['id']}").json() == []  # their own draft
        raw.update("staff_schedule", {"status": "published"}, [("id", f"eq.{shift['id']}")])
        assert len(rest(tokens["staff"], "GET", f"staff_schedule?id=eq.{shift['id']}").json()) == 1
        assert rest(tokens["staff2"], "GET", f"staff_schedule?id=eq.{shift['id']}").json() == []
        assert len(rest(tokens["manager"], "GET", f"notifications?id=eq.{note['id']}").json()) == 1
        raw.update("app_users", {"is_active": False}, [("user_id", f"eq.{ids['manager']}")])
        for table in ("notifications", "chat_history", "notification_preferences"):
            assert rest(tokens["manager"], "GET", table).json() == []
    finally:
        raw.update("app_users", {"is_active": True}, [("user_id", f"eq.{ids['manager']}")])
        for table, row in (("staff_schedule", shift), ("notifications", note), ("chat_history", talk)):
            raw.delete(table, [("id", f"eq.{row['id']}")])


def test_rooms_for_a_future_day_are_refused_by_the_database(tokens):
    assert rest(tokens["manager"], "POST", "daily_occupancy", json={"date": day(5), "rooms_sold": 1}).status_code == 400


def test_two_owners_cannot_lock_everybody_out(tokens, raw):
    ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    main = raw.first("app_users", "user_id", [("email", "eq.owner@example.test")])["user_id"]
    raw.insert("app_users", [{"user_id": u, "email": f"{u}@example.test", "full_name": "x", "role": "owner"} for u in ids])
    raw.update("app_users", {"is_active": False}, [("user_id", f"eq.{main}")])
    try:
        for _ in range(12):

            def off(u):
                rest(forged(sub=u), "PATCH", f"app_users?user_id=eq.{ids[1 - ids.index(u)]}", json={"is_active": False})

            jobs = [threading.Thread(target=off, args=(u,)) for u in ids]
            [j.start() for j in jobs]
            [j.join() for j in jobs]
            assert raw.count("app_users", [("role", "eq.owner"), ("is_active", "eq.true")]) >= 1
            raw.update("app_users", {"is_active": True}, [("user_id", f"in.({','.join(ids)})")])
    finally:
        raw.update("app_users", {"is_active": True}, [("user_id", f"eq.{main}")])
        raw.delete("app_users", [("user_id", f"in.({','.join(ids)})")])


def test_email_with_an_old_login_is_not_taken_over(owner):
    email = f"old-{uuid.uuid4().hex[:8]}@example.test"
    key = ENV["SUPABASE_SERVICE_ROLE_KEY"]
    httpx.post(
        f"{seed.URL}/auth/v1/admin/users",
        json={"email": email, "password": "old-password-1", "email_confirm": True},
        headers={"apikey": key, "Authorization": f"Bearer {key}"},
    ).raise_for_status()
    res = owner("POST", "/users/invite", json={"email": email, "full_name": "Old", "role": "manager"})
    assert res.status_code == 409 and "old login" in res.json()["error"]["message"]


def test_staff_cannot_use_lead_functions(tokens):
    for fn, args in (("publish_schedule", {"p_start": day(0), "p_end": day(5)}), ("replace_draft_schedule", {"p_start": day(0), "p_end": day(5), "p_shifts": [], "p_unfilled": 0}),
                     ("set_forecast_override", {"p_date": day(1), "p_rooms": 1, "p_original": 1, "p_reason": "x"})):  # fmt: skip
        assert rest(tokens["staff"], "POST", f"rpc/{fn}", json=args).status_code == 403


def test_trainer_login_reads_two_tables_only():
    t = jwt.encode({"role": "trainer", "exp": 4102444800}, seed.SECRET, "HS256")
    assert rest(t, "GET", "daily_occupancy?select=date,rooms_sold&limit=1").json()
    assert rest(t, "GET", "events?select=date,event_name&limit=1").json()
    for path in ("daily_occupancy?select=adr", "staff", "feedback", "app_users", "resort_settings", "audit_log"):
        assert rest(t, "GET", path).status_code in (401, 403)
    assert rest(t, "PATCH", "model_versions?version=eq.demo-1", json={"status": "current"}).status_code in (401, 403)


def test_trainer_can_register_a_candidate_but_not_make_it_current(raw):
    t = jwt.encode({"role": "trainer", "exp": 4102444800}, seed.SECRET, "HS256")
    row = {
        "version": "trainer-test",
        "hf_repo": "a/b",
        "hf_revision": "a" * 40,
        "file_path": "x.json",
        "sha256": "0" * 64,
        "trained_at": day(0),
        "data_from": day(-9),
        "data_to": day(-1),
        "row_count": 9,
        "metrics": {},
        "environment": {},
    }
    try:
        assert rest(t, "POST", "model_versions", json=row | {"status": "current"}).status_code in (401, 403)
        assert rest(t, "POST", "model_versions", json=row).status_code == 201
        assert raw.first("model_versions", "status", [("version", "eq.trainer-test")]) == {"status": "candidate"}
    finally:
        raw.delete("model_versions", [("version", "eq.trainer-test")])


# Accounts ---------------------------------------------------------------------------------------------


def test_invite_role_change_and_switch_off(client, owner, raw):
    email = f"new-{uuid.uuid4().hex[:8]}@example.test"
    made = owner("POST", "/users/invite", json={"email": email, "full_name": "New Person", "role": "manager"})
    assert made.status_code == 200, made.text
    token = made.json()["invite_link"].split("token=")[1]
    auth = {"apikey": ENV["SUPABASE_ANON_KEY"]}
    session = httpx.post(f"{seed.URL}/auth/v1/verify", json={"type": "invite", "token_hash": token}, headers=auth).json()
    httpx.put(
        f"{seed.URL}/auth/v1/user", json={"password": "a-new-password-1"}, headers=auth | {"Authorization": f"Bearer {session['access_token']}"}
    ).raise_for_status()
    person = As(client, login(email, "a-new-password-1"))
    assert person("GET", "/today").status_code == 200
    assert httpx.post(f"{seed.URL}/auth/v1/verify", json={"type": "invite", "token_hash": token}, headers=auth).status_code >= 400  # one use
    user_id = made.json()["user_id"]
    assert owner("PUT", f"/users/{user_id}", json={"role": "staff"}).status_code == 200
    assert person("GET", "/today").status_code == 403  # at once, with the same token
    link = owner("POST", f"/users/{user_id}/reset-link").json()["reset_link"]
    assert "/reset-password?token=" in link
    assert owner("PUT", f"/users/{user_id}", json={"is_active": False}).status_code == 200
    assert person("GET", "/me").status_code == 403
    assert owner("POST", "/users/invite", json={"email": email, "full_name": "Again", "role": "staff"}).status_code == 409
    actions = [r["action"] for r in raw.select("audit_log", "action", [("admin_email", "eq.owner@example.test")], order="id.desc", limit=5)]
    assert "app_users.update" in actions and "user.reset_link" in actions


def test_last_owner_stays(owner):
    me = owner("GET", "/me").json()["user_id"]
    for change in ({"role": "manager"}, {"is_active": False}):
        assert owner("PUT", f"/users/{me}", json=change).status_code == 409
    assert owner("GET", "/me").json()["role"] == "owner"


def test_headers_limits_and_errors(client, owner, app):
    res = owner("GET", "/me")
    assert res.headers["cache-control"] == "no-store" and res.headers["x-frame-options"] == "DENY"
    assert client.get("/me", headers={"Origin": "https://evil.example"}).headers.get("access-control-allow-origin") is None
    assert owner("POST", "/feedback", content=b"x" * 300_000).status_code == 413
    bad = owner("GET", "/forecast?days=99999")
    assert bad.status_code == 422 and set(bad.json()["error"]) == {"code", "message", "fields"}
    from gezana_api.limits import Buckets

    b = Buckets(3)
    assert [b.take("a") for _ in range(5)] == [True, True, True, False, False] and b.take("b")


def test_strangers_cannot_use_up_the_limit_of_real_people(app, tokens):
    from fastapi.testclient import TestClient

    from gezana_api.limits import Guard

    guard = Guard(app, who=app.state.tokens.known, address_header="cf-connecting-ip", per_address=5, per_user=50)
    c = TestClient(guard)  # everybody comes from one address, as behind a web server
    junk = [c.get("/me", headers={"Authorization": f"Bearer junk{i}", "X-Forwarded-For": f"1.1.1.{i}"}).status_code for i in range(9)]
    assert junk == [401] * 5 + [429] * 4
    assert c.get("/me", headers={"Authorization": f"Bearer {tokens['manager']}"}).status_code == 200
    assert c.get("/me", headers={"CF-Connecting-IP": "9.9.9.9"}).status_code == 401


def test_people_are_counted_as_themselves_with_signing_keys(app):
    """With public keys, a valid token the server never saw must not share the limit of junk requests."""
    import dataclasses
    import json
    import time

    import jwt
    from cryptography.hazmat.primitives.asymmetric import ec

    from gezana_api.auth import TokenChecker

    key, other = ec.generate_private_key(ec.SECP256R1()), ec.generate_private_key(ec.SECP256R1())
    checker = TokenChecker(dataclasses.replace(app.state.cfg, jwks_url="http://localhost:1/keys"))
    jwk = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(key.public_key())) | {"kid": "k1", "use": "sig", "alg": "ES256"}
    checker._jwks.fetch_data = lambda: checker._jwks.jwk_set_cache.put({"keys": [jwk]}) or {"keys": [jwk]}
    checker.load_keys()
    claims = {"sub": "person", "aud": "authenticated", "role": "authenticated", "exp": time.time() + 60}
    assert checker.known("Bearer " + jwt.encode(claims, key, "ES256", {"kid": "k1"})) == "person"
    assert checker.known("Bearer " + jwt.encode(claims, other, "ES256", {"kid": "k1"})) is None
    assert checker.known("Bearer " + jwt.encode(claims, other, "ES256", {"kid": "k2"})) is None
    assert checker.known("Bearer " + jwt.encode(claims | {"exp": 1}, key, "ES256", {"kid": "k1"})) is None


def test_first_owner_script_refuses_a_second_owner():
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "scripts/create_owner.py", "--email", "second@example.test", "--name", "Second"],
        env=ENV | {"PATH": ""},
        capture_output=True,
        text=True,
    )
    assert out.returncode != 0 and "already" in out.stdout + out.stderr
