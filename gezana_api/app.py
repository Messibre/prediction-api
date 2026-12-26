import logging
import threading
from contextlib import asynccontextmanager
from datetime import date, timedelta

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import chat, routes_office, routes_plan, routes_team
from .auth import TokenChecker, assert_all_routes_closed
from .config import Config, load_config
from .dates import today
from .db import Db
from .errors import Problem, install_error_handlers
from .forecasting import forecast_days
from .limits import Guard
from .model_store import ModelStore
from .notify import Mailer, Notifier
from .settings_store import load_resort

log = logging.getLogger("gezana")


def create_app(cfg: Config | None = None, per_address: int = 300) -> FastAPI:
    cfg = cfg or load_config()
    http = httpx.Client(
        timeout=httpx.Timeout(20, connect=5), limits=httpx.Limits(max_connections=50, keepalive_expiry=15), transport=httpx.HTTPTransport(retries=1)
    )
    service = Db(http, cfg.supabase_url, cfg.service_key, cfg.service_key)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # In the background: the liveness check must answer while the model is still loading.
        threading.Thread(target=app.state.daily_job, daemon=True).start()
        threading.Thread(target=app.state.tokens.load_keys, daemon=True).start()
        yield
        http.close()

    app = FastAPI(
        title="Gezana Solution API",
        lifespan=lifespan,
        docs_url="/docs" if cfg.is_dev else None,
        redoc_url=None,
        openapi_url="/openapi.json" if cfg.is_dev else None,
    )
    state = app.state
    state.cfg, state.http, state.service, state.tokens = cfg, http, service, TokenChecker(cfg)
    state.models = ModelStore(cfg, service)
    state.mailer = Mailer(cfg)
    state.notifier = Notifier(service, state.mailer)
    state.assistant = chat.Gemini(cfg)
    state.chat_times = chat.new_chat_times()

    done: dict[str, date | None] = {"day": None}
    job_lock = threading.Lock()

    def daily_job() -> None:
        """Once a day: save the forecast, so accuracy can be measured later, and warn about very busy or quiet days.
        Uses the service key, because it runs for the resort and not for one person."""
        with job_lock:
            if done["day"] == today():
                return
            try:
                if not state.models.current():
                    return
                first_today = state.models.save_history()
                done["day"] = today()
                if first_today:
                    _alerts()
            except Problem as exc:
                log.error("Daily job failed and will be tried again: %s", exc.message)

    def _alerts() -> None:
        days = forecast_days(service, state.models.current(), load_resort(service), today(), today() + timedelta(days=13))
        for level, kind, word in (("high", "peak_demand_alert", "busy"), ("low", "low_occupancy_alert", "quiet")):
            hits = [d["date"] for d in days if d["demand"] == level]
            if hits:
                state.notifier.send(
                    state.notifier.leads(), kind, f"{len(hits)} very {word} days in the next 2 weeks", "Days: " + ", ".join(hits[:14]), "/forecast"
                )

    state.daily_job = daily_job

    install_error_handlers(app)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.allowed_origins),
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
        allow_credentials=False,
    )
    app.add_middleware(Guard, who=state.tokens.known, address_header=cfg.address_header, per_address=per_address, dev=cfg.is_dev)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    routers = [routes_plan.router, routes_team.router, routes_office.router, chat.router]
    for router in routers:
        app.include_router(router)
    assert_all_routes_closed(app, [*routers, app])
    return app
