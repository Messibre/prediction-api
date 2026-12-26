"""One error shape for every answer. Details go to the server log, never to the browser."""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

log = logging.getLogger("gezana")

STATUS = {
    "not_logged_in": 401, "no_access": 403, "not_found": 404, "invalid": 422, "conflict": 409, "too_many_requests": 429,
    "needs_setup": 409, "no_model": 503, "service_down": 503, "server_error": 500,
}  # fmt: skip


class Problem(Exception):
    def __init__(self, code: str, message: str, fields: dict[str, str] | None = None, unsure: bool = False):
        super().__init__(message)
        self.code, self.message, self.fields = code, message, fields
        self.unsure = unsure  # the change may have been saved, but no answer came back


def problem_response(code: str, message: str, fields: dict[str, str] | None = None, status: int | None = None, unsure: bool = False) -> JSONResponse:
    error: dict = {"code": code, "message": message}
    if fields:
        error["fields"] = fields
    if unsure:
        error["unsure"] = True
    return JSONResponse({"error": error}, status_code=status or STATUS[code], headers={"Cache-Control": "no-store"})


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(Problem)
    async def on_problem(_: Request, exc: Problem):
        return problem_response(exc.code, exc.message, exc.fields, unsure=exc.unsure)

    @app.exception_handler(RequestValidationError)
    async def on_invalid(_: Request, exc: RequestValidationError):
        fields = {}
        for err in exc.errors():
            name = ".".join(str(p) for p in err["loc"] if p not in ("body", "query", "path")) or "form"
            fields[name] = str(err["msg"]).removeprefix("Value error, ")
        return problem_response("invalid", "Please check the marked fields.", fields)

    @app.exception_handler(HTTPException)
    async def on_http(_: Request, exc: HTTPException):
        if exc.status_code in (404, 405):
            return problem_response("not_found", "This address does not exist.", status=exc.status_code)
        return problem_response("server_error", "The request could not be done.", status=exc.status_code)

    @app.exception_handler(OverflowError)
    async def on_far_date(_: Request, exc: OverflowError):
        return problem_response("invalid", "Please check the dates.")

    @app.exception_handler(Exception)
    async def on_crash(request: Request, exc: Exception):
        log.error("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
        return problem_response("server_error", "Something went wrong on the server. Nothing was saved.")
