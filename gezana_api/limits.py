"""Request size, request rate and security headers."""

import time
from collections import OrderedDict
from collections.abc import Callable

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .errors import problem_response

MAX_BODY = 256 * 1024
HEADERS = [
    (b"cache-control", b"no-store"),
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'"),
    (b"strict-transport-security", b"max-age=31536000"),
    (b"x-robots-tag", b"noindex"),
]


class Buckets:
    """Allows `limit` requests a minute for each key. Kept in memory, so each server counts for itself."""

    def __init__(self, limit: int, keep: int = 5000):
        self.limit, self.keep = limit, keep
        self._seen: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def take(self, key: str) -> bool:
        now = time.monotonic()
        left, last = self._seen.pop(key, (float(self.limit), now))
        left = min(self.limit, left + (now - last) * self.limit / 60)
        ok = left >= 1
        self._seen[key] = (left - 1 if ok else left, now)
        if len(self._seen) > self.keep:
            self._seen.popitem(last=False)
        return ok


class Guard:
    """Logged-in people are counted by account. Everyone else is counted by address, so junk requests cannot use up
    the limit of a real person, also when many people come through one web server."""

    def __init__(self, app: ASGIApp, who: Callable[[str], str | None], address_header: str | None = None, per_user: int = 300, per_address: int = 300, dev: bool = False):
        self.app, self.dev, self._who = app, dev, who
        self._header = address_header.lower().encode() if address_header else None
        self.users, self.addresses = Buckets(per_user), Buckets(per_address)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            if not self.addresses.take(self._address(scope)):
                await send({"type": "websocket.close", "code": 4429})
                return
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope["headers"])

        async def send_safe(message: Message) -> None:
            if message["type"] == "http.response.start":
                have = {k.lower() for k, _ in message["headers"]}
                skip = {b"content-security-policy"} if self.dev and scope["path"] == "/docs" else set()
                message["headers"] = [*message["headers"], *[h for h in HEADERS if h[0] not in have | skip]]
            await send(message)

        async def refuse(code: str, text: str, status: int | None = None) -> None:
            await problem_response(code, text, status=status)(scope, receive, send_safe)

        if scope["path"] != "/health":
            person = self._who(headers.get(b"authorization", b"").decode("latin-1"))
            if not (self.users.take(person) if person else self.addresses.take(self._address(scope))):
                await refuse("too_many_requests", "Too many requests. Please wait a minute.")
                return
        try:
            size = int(headers.get(b"content-length", b"0"))
        except ValueError:
            size = MAX_BODY + 1
        if size > MAX_BODY:
            await refuse("invalid", "This is too large.", 413)
            return
        # A body without a stated length is read here and stopped at the limit.
        if b"transfer-encoding" in headers:
            chunks, total, more = [], 0, True
            while more:
                message = await receive()
                if message["type"] != "http.request":
                    return
                chunks.append(message.get("body", b""))
                total += len(chunks[-1])
                more = message.get("more_body", False)
                if total > MAX_BODY:
                    await refuse("invalid", "This is too large.", 413)
                    return
            sent = False

            async def replay() -> Message:
                nonlocal sent
                if sent:
                    return await receive()
                sent = True
                return {"type": "http.request", "body": b"".join(chunks), "more_body": False}

            await self.app(scope, replay, send_safe)
            return
        await self.app(scope, receive, send_safe)

    def _address(self, scope: Scope) -> str:
        """The header is set by the hosting proxy. It is used only when the settings name it, because a visitor can write any other header."""
        given = dict(scope["headers"]).get(self._header) if self._header else None
        if given:
            return given.decode("latin-1")[:64]
        return scope["client"][0] if scope.get("client") else "unknown"
