"""Small client for the Supabase REST API (PostgREST).

`Db.for_user` acts as the signed-in person, so row-level security applies.
`Db.service` skips row-level security. Use it only where the comment next to it says why.
"""

import logging
from typing import Any

import httpx

from .errors import Problem

log = logging.getLogger("gezana.db")
PAGE = 1000
Row = dict[str, Any]
Filters = list[tuple[str, str]]


def _down(method: str, sent: bool) -> Problem:
    if method == "GET":
        return Problem("service_down", "The database is not answering. Please try again.")
    if sent:  # the change left, but no answer came back
        return Problem("service_down", "The database did not answer. We do not know if this was saved. Check before you try again.", unsure=True)
    return Problem("service_down", "The database is not answering. Nothing was saved. Please try again.")


class Db:
    def __init__(self, http: httpx.Client, base_url: str, api_key: str, token: str):
        self._http = http
        self._url = f"{base_url}/rest/v1"
        self._headers = {"apikey": api_key, "Authorization": f"Bearer {token}"}

    def _send(self, method: str, path: str, params: Filters | None = None, body: Any = None, prefer: str = "") -> httpx.Response:
        headers = dict(self._headers)
        if prefer:
            headers["Prefer"] = prefer
        try:
            res = self._http.request(method, f"{self._url}/{path}", params=tuple(params or ()), json=body, headers=headers)
        except httpx.HTTPError as exc:
            log.error("Database not reachable: %s", type(exc).__name__)
            raise _down(method, sent=not isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))) from exc
        if res.status_code < 400:
            return res
        try:
            code = str(res.json().get("code", ""))
        except ValueError:
            code = ""
        log.warning("Database refused %s %s: %s %s", method, path, res.status_code, res.text[:400])
        if code == "42501" or res.status_code == 403:
            raise Problem("no_access", "You do not have access to this.")
        if res.status_code == 401:
            raise Problem("not_logged_in", "Please log in again.")
        if code == "23505":
            raise Problem("conflict", "This already exists.")
        if code in ("23514", "23503", "23502", "22P02", "22003", "22007", "22008", "22P05", "22021"):
            raise Problem("invalid", "Some values are not allowed.")
        if res.status_code >= 500:
            raise _down(method, sent=res.status_code in (502, 504))
        raise Problem("server_error", "Something went wrong on the server. Nothing was saved.")

    def select(self, table: str, cols: str, filters: Filters | None = None, *, order: str, limit: int | None = None, offset: int = 0) -> list[Row]:
        """Reads every matching row, page by page. `order` is required so pages never overlap."""
        out: list[Row] = []
        while limit is None or len(out) < limit:
            size = PAGE if limit is None else min(PAGE, limit - len(out))
            params = [("select", cols), *(filters or []), ("order", order), ("limit", str(size)), ("offset", str(offset + len(out)))]
            rows = self._send("GET", table, params).json()
            out.extend(rows)
            if len(rows) < size:
                break
        return out

    def first(self, table: str, cols: str, filters: Filters) -> Row | None:
        rows = self._send("GET", table, [("select", cols), *filters, ("limit", "1")]).json()
        return rows[0] if rows else None

    def count(self, table: str, filters: Filters | None = None) -> int:
        res = self._send("GET", table, [("select", "*"), *(filters or []), ("limit", "0")], prefer="count=exact")
        return int(res.headers["content-range"].split("/")[1])

    def insert(self, table: str, rows: Row | list[Row]) -> list[Row]:
        return self._send("POST", table, body=rows, prefer="return=representation").json()

    def insert_quiet(self, table: str, rows: Row | list[Row]) -> None:
        """For tables where the caller may add rows but not read them back."""
        self._send("POST", table, body=rows, prefer="return=minimal")

    def upsert(self, table: str, rows: Row | list[Row], on_conflict: str, *, keep_existing: bool = False) -> list[Row]:
        how = "ignore-duplicates" if keep_existing else "merge-duplicates"
        return self._send("POST", table, [("on_conflict", on_conflict)], rows, f"resolution={how},return=representation").json()

    def update(self, table: str, changes: Row, filters: Filters) -> list[Row]:
        assert filters, "update needs a filter"
        return self._send("PATCH", table, filters, changes, "return=representation").json()

    def delete(self, table: str, filters: Filters) -> list[Row]:
        assert filters, "delete needs a filter"
        return self._send("DELETE", table, filters, prefer="return=representation").json()

    def rpc(self, name: str, args: Row) -> Any:
        res = self._send("POST", f"rpc/{name}", body=args)
        return res.json() if res.content else None


def between(column: str, start: Any, end: Any) -> Filters:
    return [(column, f"gte.{start}"), (column, f"lte.{end}")]
