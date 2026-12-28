"""Loads the forecast model safely.

The database says which model is current: its exact Hugging Face commit and its SHA-256.
The file is Prophet's JSON. Unlike joblib or pickle, reading it cannot run code.
"""

import hashlib
import json
import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from .config import Config
from .dates import today
from .db import Db
from .errors import Problem

log = logging.getLogger("gezana.model")
SPAN = 400
MAX_BYTES = 80 * 1024 * 1024
INFO = "version,trained_at,data_from,data_to,row_count,status,metrics,activated_at,note"
FULL = INFO + ",hf_repo,hf_revision,file_path,sha256"


class BadModel(Exception):
    pass


@dataclass(frozen=True)
class Point:
    rooms: float
    lower: float
    upper: float


@dataclass
class Loaded:
    version: str
    model: Any
    info: dict[str, Any]
    points: dict[date, Point]
    first_day: date


def fetch_file(cfg: Config, row: dict[str, Any]) -> bytes:
    repo, revision, path = row["hf_repo"], row["hf_revision"], row["file_path"]
    if ".." in path or ".." in revision or not path.endswith(".json"):
        raise BadModel("bad file path")
    if repo.startswith("local:"):
        if not cfg.is_dev:
            raise BadModel("local models are for development only")
        return (Path(repo.removeprefix("local:")) / revision / path).read_bytes()
    if len(revision) != 40:
        raise BadModel("the revision must be a full commit id")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo, filename=path, revision=revision, token=cfg.hf_token)).read_bytes()


def read_model(raw: bytes, sha256: str) -> Any:
    if len(raw) > MAX_BYTES:
        raise BadModel("the file is too large")
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise BadModel("the file does not match its checksum")
    from prophet.serialize import model_from_json

    try:
        text = raw.decode()
        json.loads(text)
        return model_from_json(text)
    except Exception as exc:
        raise BadModel("the file is not a readable model") from exc


def predict(model: Any, start: date, days: int) -> dict[date, Point]:
    import numpy as np
    import pandas as pd

    np.random.seed(0)  # the range is simulated; a fixed seed keeps it the same all day
    frame = model.predict(pd.DataFrame({"ds": pd.date_range(start, periods=days)}))
    out = {}
    for ds, y, lo, hi in zip(frame["ds"], frame["yhat"], frame["yhat_lower"], frame["yhat_upper"], strict=True):
        if not all(map(math.isfinite, (y, lo, hi))) or y > 20000:
            raise BadModel("the test forecast has impossible numbers")
        out[ds.date()] = Point(max(0.0, float(y)), max(0.0, float(lo)), max(0.0, float(hi)))
    return out


class ModelStore:
    def __init__(self, cfg: Config, service: Db, fetch: Callable[[Config, dict[str, Any]], bytes] = fetch_file):
        self._cfg, self._db, self._fetch = cfg, service, fetch  # service: only leads may read model_versions, and it runs with no user
        self._lock = threading.RLock()
        self._loaded: Loaded | None = None
        self._checked = -math.inf
        self.last_error: str | None = None

    def _build(self, row: dict[str, Any]) -> Loaded:
        try:
            raw = self._fetch(self._cfg, row)
        except BadModel:
            raise
        except Exception as exc:  # a network problem says nothing about the model, so it is not refused
            log.warning("Model %s could not be downloaded: %s", row["version"], type(exc).__name__)
            raise Problem("service_down", "The model file could not be downloaded. The last good model stays in use. Please try again later.") from exc
        try:
            model = read_model(raw, row["sha256"])
            if getattr(model, "uncertainty_samples", 0) > 5000:
                raise BadModel("it needs too much computing time")
            first = today()
            points = predict(model, first, SPAN)
            if max(p.rooms for p in points.values()) <= 0:
                raise BadModel("the test forecast is always zero")
        except BadModel:
            raise
        except Exception as exc:
            log.exception("Model %s could not be loaded", row["version"])
            raise BadModel("the file could not be used") from exc
        return Loaded(row["version"], model, {k: row[k] for k in INFO.split(",")}, points, first)

    def current(self) -> Loaded | None:
        """The model in use. Checks once a minute if another server changed it."""
        with self._lock:
            if self._loaded and self._loaded.first_day != today():
                self._loaded.points, self._loaded.first_day = predict(self._loaded.model, today(), SPAN), today()
            if time.monotonic() - self._checked < 60:
                return self._loaded
            self._checked = time.monotonic()
            try:
                row = self._db.first("model_versions", FULL, [("status", "eq.current")])
                if row and (not self._loaded or row["version"] != self._loaded.version):
                    self._loaded = self._build(row)
                self.last_error = None
            except BadModel as exc:
                self.last_error = str(exc)  # keep the last good model
                log.error("Current model refused: %s", exc)
            except Problem as exc:
                self.last_error = exc.message
            return self._loaded

    def need(self) -> Loaded:
        loaded = self.current()
        if not loaded:
            raise Problem("no_model", "There is no forecast model yet. The training job has to run once.")
        return loaded

    def activate(self, version: str, actor: str) -> dict[str, Any]:
        row = self._db.first("model_versions", FULL, [("version", f"eq.{version}")])
        if not row:
            raise Problem("not_found", "This model version does not exist.")
        if row["status"] == "rejected":
            raise Problem("invalid", "This model was refused before. It cannot be used.")
        try:
            built = self._build(row)  # outside the lock, so other people keep reading the current forecast
        except BadModel as exc:
            if row["status"] == "candidate":
                self._db.update("model_versions", {"status": "rejected", "note": str(exc)}, [("version", f"eq.{version}")])
            raise Problem("invalid", f"The model was refused: {exc}. The last good model stays in use.") from exc
        with self._lock:
            self._db.rpc("activate_model", {"p_version": version, "p_actor": actor})
            built.info["status"] = "current"
            self._loaded, self._checked, self.last_error = built, time.monotonic(), None
            return built.info

    def rollback(self, actor: str) -> dict[str, Any]:
        """Goes back to the model trained before the current one. Doing it twice goes back two steps."""
        now_used = self._db.first("model_versions", "trained_at", [("status", "eq.current")])
        older = [("trained_at", f"lt.{now_used['trained_at']}")] if now_used else []
        rows = self._db.select("model_versions", "version", [("status", "eq.previous"), *older], order="trained_at.desc", limit=1)
        if not rows:
            raise Problem("conflict", "There is no earlier model to go back to.")
        return self.activate(rows[0]["version"], actor)

    def save_history(self) -> bool:
        """Stores today's forecast once a day. Accuracy is only ever measured against these rows."""
        loaded = self.current()
        if not loaded:
            return False
        day = today()
        rows = [
            {"made_on": day.isoformat(), "target_date": d.isoformat(), "predicted_rooms": round(p.rooms, 2),
             "lower_bound": round(p.lower, 2), "upper_bound": round(p.upper, 2), "model_version": loaded.version}
            for d, p in loaded.points.items() if d <= day + timedelta(days=90)
        ]  # fmt: skip
        return bool(self._db.upsert("forecast_history", rows, "made_on,target_date", keep_existing=True))
