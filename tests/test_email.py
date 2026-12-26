"""Emails against a small local mail server that keeps what it receives."""

import dataclasses
import socketserver
import threading

import pytest

from gezana_api.notify import Mailer

from .conftest import day


class Catcher(socketserver.StreamRequestHandler):
    def handle(self):
        def say(text):
            self.wfile.write(f"{text}\r\n".encode())

        say("220 test")
        while line := self.rfile.readline().decode().strip():
            word = line.split(" ")[0].upper()
            if word == "DATA":
                say("354 go")
                body = []
                while (part := self.rfile.readline().decode().rstrip("\r\n")) != ".":
                    body.append(part)
                self.server.mails.append("\n".join(body))
                say("250 ok")
            elif word == "RCPT" and self.server.refuse:
                say("550 no such person")
            elif word == "QUIT":
                return say("221 bye")
            else:
                say("250 ok")


@pytest.fixture
def mail_server():
    with socketserver.ThreadingTCPServer(("localhost", 0), Catcher) as server:
        server.mails, server.refuse = [], False
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield server
        server.shutdown()


@pytest.fixture
def with_email(app, monkeypatch, mail_server):
    cfg = dataclasses.replace(app.state.cfg, smtp_host="localhost", smtp_port=mail_server.server_address[1], smtp_from="desk@example.test")
    monkeypatch.setattr(app.state, "mailer", Mailer(cfg))
    return mail_server


@pytest.fixture
def one_draft(manager, raw):
    raw.delete("staff_schedule", [("id", "gt.0")])
    manager("POST", "/schedule/shifts", json={"staff_id": 1, "date": day(1), "shift_start": "08:00", "shift_end": "16:00"})
    yield {"start_date": day(1), "end_date": day(1)}
    raw.delete("staff_schedule", [("id", "gt.0")])


def test_publish_sends_real_emails_only_to_known_addresses(manager, with_email, one_draft, raw):
    done = manager("POST", "/schedule/publish", json=one_draft).json()
    assert done["email"] == {"enabled": True, "sent": 1, "failed": 0}, done
    assert len(with_email.mails) == 1 and f"To: {raw.first('staff', 'email', [('staff_id', 'eq.1')])['email']}" in with_email.mails[0]


def test_refused_email_is_reported_and_shifts_stay_published(manager, with_email, one_draft, raw):
    with_email.refuse = True
    done = manager("POST", "/schedule/publish", json=one_draft).json()
    assert done["email"] == {"enabled": True, "sent": 0, "failed": 1}
    assert raw.first("staff_schedule", "status", []) == {"status": "published"}


def test_mail_server_off(app, manager, one_draft, monkeypatch):
    monkeypatch.setattr(app.state, "mailer", Mailer(dataclasses.replace(app.state.cfg, smtp_host="localhost", smtp_port=1, smtp_from="desk@example.test")))
    done = manager("POST", "/schedule/publish", json=one_draft).json()
    assert done["message"] == "Published. Emails sent: 0. Emails that failed: 1."
