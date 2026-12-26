"""Settings from the environment. If something needed for safety is missing, the server does not start."""

import os
from dataclasses import dataclass
from urllib.parse import urlparse


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Config:
    app_env: str
    supabase_url: str
    anon_key: str
    service_key: str
    jwt_secret: str | None
    jwks_url: str | None
    site_url: str
    public_api_url: str
    allowed_origins: tuple[str, ...]
    reload_token: str | None
    hf_token: str | None
    gemini_key: str | None
    gemini_models: tuple[str, ...]
    chat_user_daily: int
    chat_total_daily: int
    address_header: str | None
    smtp_host: str | None
    smtp_port: int
    smtp_user: str | None
    smtp_password: str | None
    smtp_from: str | None

    @property
    def is_dev(self) -> bool:
        return self.app_env == "development"

    @property
    def ws_url(self) -> str:
        return self.public_api_url.replace("https://", "wss://").replace("http://", "ws://")


def load_config(env: dict[str, str] | None = None) -> Config:
    src = dict(os.environ) if env is None else env

    def get(name: str) -> str | None:
        return (src.get(name) or "").strip() or None

    needed = ["SUPABASE_URL", "SUPABASE_ANON_KEY", "SUPABASE_SERVICE_ROLE_KEY", "SITE_URL", "PUBLIC_API_URL"]
    missing = [n for n in needed if not get(n)]
    if not get("SUPABASE_JWT_SECRET") and not get("SUPABASE_JWKS_URL"):
        missing.append("SUPABASE_JWT_SECRET or SUPABASE_JWKS_URL")
    if missing:
        raise ConfigError("The server cannot start. Missing settings: " + ", ".join(missing))

    app_env = get("APP_ENV") or "production"
    if app_env not in ("production", "development"):
        raise ConfigError("APP_ENV must be production or development")
    secret, token = get("SUPABASE_JWT_SECRET"), get("RELOAD_TOKEN")
    if secret and len(secret) < 32:
        raise ConfigError("SUPABASE_JWT_SECRET is too short")
    if token and len(token) < 24:
        raise ConfigError("RELOAD_TOKEN must have at least 24 characters")
    urls = {n: str(get(n)).rstrip("/") for n in ("SUPABASE_URL", "SITE_URL", "PUBLIC_API_URL")}
    if get("SUPABASE_JWKS_URL"):
        urls["SUPABASE_JWKS_URL"] = str(get("SUPABASE_JWKS_URL"))
    for name, url in urls.items():
        parts = urlparse(url)
        local = parts.hostname in ("localhost", "127.0.0.1")
        if parts.scheme != "https" and not (app_env == "development" and local):
            raise ConfigError(f"{name} must start with https://")
    origins = tuple(o.strip().rstrip("/") for o in (get("ALLOWED_ORIGINS") or urls["SITE_URL"]).split(",") if o.strip())
    if "*" in origins:
        raise ConfigError("ALLOWED_ORIGINS cannot be *")
    return Config(
        app_env=app_env,
        supabase_url=urls["SUPABASE_URL"],
        anon_key=str(get("SUPABASE_ANON_KEY")),
        service_key=str(get("SUPABASE_SERVICE_ROLE_KEY")),
        jwt_secret=secret,
        jwks_url=get("SUPABASE_JWKS_URL"),
        site_url=urls["SITE_URL"],
        public_api_url=urls["PUBLIC_API_URL"],
        allowed_origins=origins,
        reload_token=token,
        hf_token=get("HUGGINGFACE_TOKEN"),
        gemini_key=get("GEMINI_API_KEY"),
        gemini_models=tuple(m.strip() for m in (get("GEMINI_MODEL_CHAIN") or "gemini-2.5-flash").split(",") if m.strip()),
        chat_user_daily=int(get("CHAT_DAILY_USER_LIMIT") or 50),
        chat_total_daily=int(get("CHAT_DAILY_TOTAL_LIMIT") or 300),
        address_header=get("CLIENT_ADDRESS_HEADER"),
        smtp_host=get("SMTP_HOST"),
        smtp_port=int(get("SMTP_PORT") or 587),
        smtp_user=get("SMTP_USER"),
        smtp_password=get("SMTP_PASSWORD"),
        smtp_from=get("SMTP_FROM"),
    )
