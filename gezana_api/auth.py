"""Who is calling, and what may they do. Every route must use `allow(...)`."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

import jwt
from fastapi import FastAPI, Request
from fastapi.routing import APIRoute

from .config import Config
from .db import Db
from .errors import Problem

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
        self._seen: dict[str, str] = {}

    def known(self, authorization: str) -> str | None:
        """The person behind a header, without asking the network. For counting requests only, never for access."""
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            return None
        try:
            if jwt.get_unverified_header(token).get("alg") == "HS256" and self._secret:
                return self.user_id(token)
            return self._seen.get(hashlib.sha256(token.encode()).hexdigest())
        except (Problem, jwt.PyJWTError):
            return None

    def user_id(self, token: str) -> str:
        user = self._check(token)
        self._seen[hashlib.sha256(token.encode()).hexdigest()] = user
        if len(self._seen) > 5000:
            self._seen.pop(next(iter(self._seen)), None)
        return user

    def _check(self, token: str) -> str:
        try:
            alg = jwt.get_unverified_header(token).get("alg")
            # The key type decides which algorithms are allowed, so a token cannot choose a weaker check.
            if alg == "HS256" and self._secret:
                key, algs = self._secret, ["HS256"]
            elif alg in ("ES256", "RS256") and self._jwks:
                key, algs = self._jwks.get_signing_key_from_jwt(token).key, [alg]
            else:
                raise jwt.InvalidTokenError("algorithm not allowed")
            claims = jwt.decode(token, key, algorithms=algs, audience="authenticated", options={"require": ["exp", "sub", "aud"]}, leeway=5)
        except jwt.PyJWKClientConnectionError as exc:
            raise Problem("service_down", "The login service is not answering. Please try again.") from exc
        except jwt.PyJWTError as exc:
            raise Problem("not_logged_in", "Please log in again.") from exc
        if claims.get("role") != "authenticated":
            raise Problem("not_logged_in", "Please log in again.")
        return str(claims["sub"])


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
