"""Notifications inside the app, and an email adapter that is off until SMTP is set up."""

import logging
import smtplib
import ssl
from collections.abc import Iterable
from email.message import EmailMessage
from typing import Any

from .config import Config
from .db import Db
from .errors import Problem

log = logging.getLogger("gezana.notify")

TYPES = {
    "schedule_published": "Schedule published",
    "peak_demand_alert": "Very busy days coming",
    "low_occupancy_alert": "Very quiet days coming",
    "feedback_negative": "New negative feedback",
    "override_confirmation": "Forecast or staffing changed by a manager",
}


class Mailer:
    def __init__(self, cfg: Config):
        self._cfg = cfg
        self.enabled = bool(cfg.smtp_host and cfg.smtp_from)

    def send(self, to: list[str], subject: str, body: str) -> tuple[int, int]:
        """Returns (sent, failed). Never pretends."""
        if not self.enabled or not to:
            return 0, 0
        cfg, sent = self._cfg, 0
        try:
            with smtplib.SMTP(cfg.smtp_host or "", cfg.smtp_port, timeout=20) as smtp:
                if cfg.smtp_user:
                    smtp.starttls(context=ssl.create_default_context())
                    smtp.login(cfg.smtp_user, cfg.smtp_password or "")
                for address in to:
                    try:
                        msg = EmailMessage()
                        msg["From"], msg["To"], msg["Subject"] = cfg.smtp_from, address, subject
                        msg.set_content(body)
                        smtp.send_message(msg)
                        sent += 1
                    except (smtplib.SMTPException, ValueError):
                        log.warning("One email was refused by the mail server")
        except (OSError, smtplib.SMTPException) as exc:
            log.error("Mail server problem: %s", type(exc).__name__)
        return sent, len(to) - sent


class Notifier:
    """Uses the service key, because a person may not write into another person's notifications."""

    def __init__(self, service: Db, mailer: Mailer):
        self._db, self._mailer = service, mailer

    def leads(self) -> list[dict[str, Any]]:
        return self._db.select("app_users", "user_id,email", [("role", "in.(owner,manager)"), ("is_active", "eq.true")], order="user_id")

    def for_staff(self, staff_ids: Iterable[int]) -> list[dict[str, Any]]:
        ids = ",".join(str(i) for i in sorted(set(staff_ids)))
        return self._db.select("app_users", "user_id,email", [("staff_id", f"in.({ids})"), ("is_active", "eq.true")], order="user_id") if ids else []

    def send(self, people: list[dict[str, Any]], kind: str, title: str, message: str, url: str) -> None:
        """A failed notification is logged. It does not undo the change it is about."""
        if not people:
            return
        try:
            ids = ",".join(p["user_id"] for p in people)
            prefs = {r["user_id"]: r for r in self._db.select("notification_preferences", "user_id,is_enabled,channel",
                     [("user_id", f"in.({ids})"), ("notification_type", f"eq.{kind}")], order="user_id")}  # fmt: skip
            wanted = [p for p in people if prefs.get(p["user_id"], {}).get("is_enabled", True)]
            by_mail = [p for p in wanted if self._mailer.enabled and prefs.get(p["user_id"], {}).get("channel") == "email"]
            in_app = [p for p in wanted if p not in by_mail]
            if in_app:
                self._db.insert("notifications", [{"user_id": p["user_id"], "type": kind, "title": title, "message": message, "related_url": url} for p in in_app])
            if by_mail:
                self._mailer.send([p["email"] for p in by_mail], title, message)
        except Problem as exc:
            log.error("Notification %s was not saved: %s", kind, exc.message)
