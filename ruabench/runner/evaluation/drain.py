"""Determine whether a failed policy call may still be running outside its worker."""

from http.client import HTTPException
from ssl import SSLEOFError
from urllib.error import HTTPError, URLError

WORK_FINISHED_HEADER = "X-RUABench-Work-Finished"


class UnconfirmedRemoteWork(RuntimeError):
    """Raise when a policy client loses confirmation of completion or cancellation."""


def remote_work_unconfirmed(error):
    """Follow wrapped transport errors without inferring completion from a disconnect."""
    seen = set()
    while isinstance(error, BaseException) and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, HTTPError):
            return not error.headers or error.headers.get(WORK_FINISHED_HEADER) != "1"
        # requests, httpx and common model SDKs retain the HTTP response on a status error.
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(status, int) and 400 <= status <= 599:
            headers = getattr(response, "headers", None)
            return not headers or headers.get(WORK_FINISHED_HEADER) != "1"
        if isinstance(
            error,
            (
                UnconfirmedRemoteWork,
                TimeoutError,
                EOFError,
                SSLEOFError,
                ConnectionResetError,
                ConnectionAbortedError,
                BrokenPipeError,
                HTTPException,
            ),
        ):
            return True
        if isinstance(error, URLError) and isinstance(error.reason, BaseException):
            error = error.reason
        else:
            error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return False
