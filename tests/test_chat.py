import threading
import time

import pytest
from starlette.websockets import WebSocketDisconnect

from gezana_api.chat import clean_text
from gezana_api.errors import Problem

from .conftest import ENV, day

ORIGIN = {"Origin": ENV["SITE_URL"]}


class FakeAssistant:
    ready = True

    def __init__(self):
        self.calls, self.fail, self.wait = [], False, 0.0

    def answer(self, question, data, history):
        time.sleep(self.wait)
        if self.fail:
            raise Problem("service_down", "secret upstream text")
        self.calls.append((question, data, history))
        return f"Answer to: {question}"


@pytest.fixture
def ai(app, raw):
    raw.delete("chat_usage", [("day", "gte.2000-01-01")])
    app.state.chat_times.clear()
    old, app.state.assistant = app.state.assistant, FakeAssistant()
    yield app.state.assistant
    app.state.assistant = old


def ticket(who, session=None):
    return who("POST", "/chat/ticket", json={"session_id": session} if session else {}).json()


def close_code(client, url, headers):
    with client.websocket_connect(url, headers=headers) as ws, pytest.raises(WebSocketDisconnect) as stop:
        ws.receive_json()
    return stop.value.code


def test_ticket_rules(client, manager, ai, raw):
    t = ticket(manager)
    assert close_code(client, "/ws/chat", ORIGIN) == 4401
    assert close_code(client, "/ws/chat?ticket=guess.guess", ORIGIN) == 4401
    assert close_code(client, f"/ws/chat?ticket={t['ticket']}", {"Origin": "https://evil.example"}) == 4403
    assert close_code(client, f"/ws/chat?ticket={t['ticket']}", {}) == 4403
    assert close_code(client, f"/ws/chat?ticket={t['ticket'].split('.')[0]}.other-session", ORIGIN) == 4401
    with client.websocket_connect(f"/ws/chat?ticket={t['ticket']}", headers=ORIGIN) as ws:
        assert ws.receive_json() == {"type": "history", "session_id": t["session_id"], "messages": []}
    assert close_code(client, f"/ws/chat?ticket={t['ticket']}", ORIGIN) == 4401  # used
    old = ticket(manager)
    raw.update("chat_tickets", {"expires_at": "2020-01-01T00:00:00Z"}, [("used_at", "is.null")])
    assert close_code(client, f"/ws/chat?ticket={old['ticket']}", ORIGIN) == 4401


def talk(client, who, messages, session=None):
    t = ticket(who, session)
    with client.websocket_connect(f"/ws/chat?ticket={t['ticket']}", headers=ORIGIN) as ws:
        first, out = ws.receive_json(), []
        for m in messages:
            ws.send_json({"message": m})
            out.append(ws.receive_json())
    return t["session_id"], first, out


def test_history_is_private_and_newest(client, manager, owner, ai, app):
    session, _, out = talk(client, manager, [f"question {i}" for i in range(9)])
    app.state.chat_times.clear()
    talk(client, manager, [f"question {i}" for i in range(9, 13)], session)
    assert out[0]["type"] == "answer" and out[0]["sources"]
    _, first, _ = talk(client, manager, [], session)
    assert len(first["messages"]) == 20 and first["messages"][-1]["content"] == "Answer to: question 12"
    _, stolen, _ = talk(client, owner, [], session)
    assert stolen["messages"] == []


def test_private_data_is_not_sent(client, manager, ai, raw):
    raw.insert("feedback", {"date": day(0), "rating": 1, "comment": "Hana Example at the desk was rude to Abebe Kebede", "sentiment": "negative", "source": "admin"})
    raw.insert("events", {"date": day(8), "event_name": "Wedding of Abebe Kebede 0911223344", "event_type": "wedding"})
    talk(client, manager, ["Which staff work this week and what do guests complain about? revenue price offers"])
    sent = str(ai.calls[0][1])
    assert "guest_comments" in sent and "people_on_shift" in sent and "actual_rooms" in sent
    for secret in ("@example", "Guest One", "Hana", "hourly", "full_name", "created_by"):
        assert secret not in sent
    talk(client, manager, ["Any wedding?"])
    assert "wedding" in str(ai.calls[1][1]) and "Abebe" not in str(ai.calls) and "0911" not in str(ai.calls)
    raw.delete("feedback", [("comment", "like.Hana*")])
    raw.delete("events", [("event_name", "like.Wedding of*")])


def test_only_needed_data(client, manager, ai):
    talk(client, manager, ["Any wedding or conference?"])
    assert set(ai.calls[0][1]) == {"today", "events"}


def test_comment_cleaning():
    text = clean_text("I am abebe, call +251 911 234567 or a@b.com https://x.y. Hana was rude, ሙሉ too. Sara Tesfaye saw it.", ["Abebe Kebede", "Hana Example", "ሙሉ"])
    assert not any(n in text for n in ("abebe", "Hana", "ሙሉ", "Sara", "Tesfaye")) and "911" not in text and "a@b" not in text and "x.y" not in text


def test_failure_and_limits(client, manager, ai, app, monkeypatch):
    ai.fail = True
    _, _, out = talk(client, manager, ["How busy is tomorrow?"])
    assert out[0]["code"] == "assistant_down" and "secret" not in str(out) and "rooms" not in out[0]["message"]
    ai.fail = False
    _, _, out = talk(client, manager, ["", "x" * 1001, "x" * 9000])
    assert [o["code"] for o in out] == ["empty", "too_long", "too_long"]
    app.state.chat_times.clear()
    _, _, out = talk(client, manager, ["hello"] * 11)
    assert out[-1]["code"] == "too_fast" and out[-2]["type"] == "answer"
    import dataclasses

    app.state.chat_times.clear()
    monkeypatch.setattr(app.state, "cfg", dataclasses.replace(app.state.cfg, chat_user_daily=1))
    _, _, out = talk(client, manager, ["again"])
    assert out[0]["code"] == "daily_limit"


def test_slow_answer_does_not_block_others(client, manager, ai):
    ai.wait = 1.5
    job = threading.Thread(target=talk, args=(client, manager, ["How busy is tomorrow?"]))
    job.start()
    time.sleep(0.6)
    start = time.monotonic()
    assert client.get("/health").status_code == 200
    assert time.monotonic() - start < 0.5
    job.join()


def test_not_set_up_is_said_plainly(client, manager, app):
    app.state.chat_times.clear()
    _, _, out = talk(client, manager, ["How busy is tomorrow?"])
    assert out[0] == {"type": "error", "code": "assistant_down", "message": "The assistant is not set up yet."}
