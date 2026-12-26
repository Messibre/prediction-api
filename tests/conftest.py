"""Tests run against the real local stack: Postgres with the migrations, PostgREST and Supabase Auth. Start it first:

    STACK_NAME=gezana-test DB_PORT=55322 API_PORT=55321 dev/stack.sh reset
    API_PORT=55321 LOCAL_MODELS=/tmp/gezana-test-models python dev/seed.py
"""

import os
import sys
from datetime import date, timedelta
from pathlib import Path

os.environ["API_PORT"] = os.getenv("TEST_API_PORT", "55321")
os.environ.setdefault("LOCAL_MODELS", "/tmp/gezana-test-models")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
import pytest
from fastapi.testclient import TestClient

from dev import seed
from gezana_api.app import create_app
from gezana_api.config import load_config

ENV = seed.env()


@pytest.fixture(scope="session")
def app():
    return create_app(load_config(ENV), per_address=5000)  # all tests come from one address


@pytest.fixture(scope="session")
def client(app):
    with TestClient(app, raise_server_exceptions=False) as c:
        app.state.models.current()
        yield c


def login(email: str, password: str = seed.PASSWORD) -> str:
    res = httpx.post(f"{seed.URL}/auth/v1/token?grant_type=password", json={"email": email, "password": password}, headers={"apikey": ENV["SUPABASE_ANON_KEY"]})
    res.raise_for_status()
    return res.json()["access_token"]


class As:
    def __init__(self, client, token):
        self.client, self.token = client, token
        self.headers = {"Authorization": f"Bearer {token}"}

    def __call__(self, method: str, path: str, **kw):
        return self.client.request(method, path, headers=self.headers, **kw)


@pytest.fixture(scope="session")
def tokens():
    return {r: login(f"{r}@example.test") for r in ("owner", "manager", "staff", "staff2")}


@pytest.fixture(scope="session")
def owner(client, tokens):
    return As(client, tokens["owner"])


@pytest.fixture(scope="session")
def manager(client, tokens):
    return As(client, tokens["manager"])


@pytest.fixture(scope="session")
def staff(client, tokens):
    return As(client, tokens["staff"])


@pytest.fixture
def raw(app):
    """Reads the database directly, to check what was really saved."""
    return app.state.service


def day(n: int) -> str:
    from gezana_api.dates import today

    base: date = today()
    return str(base + timedelta(days=n))
