"""Who is calling, and what may they do. Every route must use `allow(...)`."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jwt
from fastapi import FastAPI, Request
from fastapi.routing import APIRoute

from .config import Config
from .db import Db
from .errors import Problem

log = logging.getLogger("gezana.auth")
OWNER, MANAGER, STAFF = "owner", "manager", "staff"
PUBLIC_ROUTES = {("GET", "/health"), ("POST", "/model/reload")}  # /model/reload has its own secret


@dataclass(frozen=True)
class User:
    user_id: str
    email: str
    full_name: str
    role: str
    staff_id: int | None
    db: Db  # acts as this person: row-level security applies


class TokenChecker:
    def __init__(self, cfg: Config):
        self._secret = cfg.jwt_secret
        self._jwks = jwt.PyJWKClient(cfg.jwks_url, cache_keys=True, timeout=10) if cfg.jwks_url else None
        self._keys: dict[str, Any] = {}  # public keys that were used before, to count requests without asking the network

    def known(self, authorization: str) -> str | None:
        """The person behind a header, without asking the network. For counting requests only, never for access."""
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            return None
        try:
            if jwt.get_unverified_header(token).get("alg") == "HS256" and self._secret:
                return self.user_id(token)
            key = self._keys.get(str(jwt.get_unverified_header(token).get("kid")))
            return self._person(token, key, ["ES256", "RS256"]) if key else None
        except (Problem, jwt.PyJWTError):
            return None

    def load_keys(self) -> None:
        """At start, so the first request of a person is already counted as theirs. Without an answer it happens later."""
        if self._jwks:
            try:
                self._keys = {str(k.key_id): k.key for k in self._jwks.get_signing_keys()}
            except jwt.PyJWTError:
                log.warning("The keys of the login service could not be loaded yet")

    @staticmethod
    def _person(token: str, key: Any, algs: list[str]) -> str:
        claims = jwt.decode(token, key, algorithms=algs, audience="authenticated", options={"require": ["exp", "sub", "aud"]}, leeway=5)
        if claims.get("role") != "authenticated":
            raise jwt.InvalidTokenError("not a login token")
        return str(claims["sub"])

    def user_id(self, token: str) -> str:
        try:
            alg = jwt.get_unverified_header(token).get("alg")
            # The key type decides which algorithms are allowed, so a token cannot choose a weaker check.
            if alg == "HS256" and self._secret:
                return self._person(token, self._secret, ["HS256"])
            if alg in ("ES256", "RS256") and self._jwks:
                found = self._jwks.get_signing_key_from_jwt(token)
                self._keys[str(found.key_id)] = found.key
                return self._person(token, found.key, [alg])
            raise jwt.InvalidTokenError("algorithm not allowed")
        except jwt.PyJWKClientConnectionError as exc:
            raise Problem("service_down", "The login service is not answering. Please try again.") from exc
        except jwt.PyJWTError as exc:
            raise Problem("not_logged_in", "Please log in again.") from exc


def current_user(request: Request) -> User:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise Problem("not_logged_in", "Please log in.")
    state = request.app.state
    user_id = state.tokens.user_id(token)
    db = Db(state.http, state.cfg.supabase_url, state.cfg.anon_key, token)
    row = db.first("app_users", "user_id,email,full_name,role,staff_id,is_active", [("user_id", f"eq.{user_id}")])
    if not row or not row["is_active"]:
        raise Problem("no_access", "This account has no access. Ask the owner to invite you.")
    return User(user_id, row["email"], row["full_name"], row["role"], row["staff_id"], db)


def allow(*roles: str) -> Callable[[Request], User]:
    def check(request: Request) -> User:
        user = current_user(request)
        if user.role not in roles:
            raise Problem("no_access", "You do not have access to this.")
        return user

    check.allowed_roles = roles  # type: ignore[attr-defined]
    return check


LEADS = allow(OWNER, MANAGER)
OWNER_ONLY = allow(OWNER)
EVERYONE = allow(OWNER, MANAGER, STAFF)


def assert_all_routes_closed(app: FastAPI, routers: list) -> None:
    """Stops the server if someone adds a route and forgets to say who may use it."""
    for router in routers:
        for route in router.routes:
            if not isinstance(route, APIRoute):
                continue
            guarded = any(hasattr(d.call, "allowed_roles") for d in route.dependant.dependencies)
            public = all((m, route.path) in PUBLIC_ROUTES for m in route.methods or set())
            if not guarded and not public:
                raise RuntimeError(f"Route {route.path} does not say who may use it")
