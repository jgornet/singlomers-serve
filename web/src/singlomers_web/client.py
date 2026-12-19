"""HTTP client for Switchyard, direct local endpoints, and the Token Factory spoke."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import httpx

from singlomers_web.settings import Settings

STATUS_MESSAGES: dict[int, str] = {
    400: "The server refused an argument or the body.",
    401: "Switchyard refused the key of the application.",
    403: "The Workload of the key does not have the model in its aliases (deploy/token-factory/singlomers-web.yaml).",
    404: "Switchyard has no such model, or the model does not serve the task.",
    413: "The body is above the limit of Switchyard, or the object is above --max-uri-bytes of the server.",
    422: "The pipeline refused the sample.",
    429: "The quota of the Workload is full, and Switchyard gave no time to wait.",
    500: "The server returned an internal error.",
    502: "Switchyard did not reach the server, the GKE Gateway did not reach Switchyard, or S3 refused the server.",
    503: "Switchyard has no place in the queue of the model, or its control plane does not answer.",
    504: "The GKE Gateway closed the connection at GCPBackendPolicy timeoutSec (300 s).",
}


def format_status_error(status: int, raw: str) -> str:
    prefix = STATUS_MESSAGES.get(status)
    detail = raw.strip()[:500]
    if prefix and detail:
        return f"{prefix} {detail}"[:500]
    return (prefix or detail or f"HTTP {status}")[:500]


class RunFailed(Exception):
    def __init__(self, status: int | None, message: str, checks: list[dict] | None = None):
        super().__init__(message)
        self.status = status
        self.checks = checks  # the failed checks of a singlomers-serve error body


def parse_error_body(raw: bytes) -> tuple[str, list[dict] | None]:
    """The message and the checks of an error body. A body that is not the JSON of singlomers-serve is text."""
    text = raw.decode("utf-8", "replace")
    try:
        body = json.loads(text)
    except ValueError:
        return text[:500], None
    if not isinstance(body, dict) or not isinstance(body.get("error"), str):
        return text[:500], None
    checks = body.get("checks")
    return body["error"][:500], checks if isinstance(checks, list) else None


@dataclass
class CallResult:
    cells: int | None
    output_bytes: int
    json: dict | None = None


async def file_chunks(path: Path) -> AsyncIterator[bytes]:
    with open(path, "rb") as file:
        while chunk := await asyncio.to_thread(file.read, 1 << 20):
            yield chunk


class EndpointClient:
    def __init__(self, settings: Settings, http: httpx.AsyncClient, *, retry_delay: float = 5.0):
        self.settings = settings
        self.http = http
        self.retry_delay = retry_delay
        self.listed: list[dict] = []
        self.list_error: str | None = "the model list was not read yet"
        self.spoke_error: str | None = None
        self._states_cache: dict[str, dict] = {}
        self._states_at: float = 0.0

    def auth(self) -> dict[str, str]:
        return {"authorization": f"Bearer {self.settings.key}"} if self.settings.key else {}

    async def models(self) -> list[dict]:
        """Read GET /v1/models of Switchyard with the key. Keep the pass-through models."""
        found = [{"name": name, "source": "endpoint", "callable": True} for name in self.settings.endpoints]
        try:
            response = await self.http.get(
                f"{self.settings.switchyard_url}/v1/models",
                headers=self.auth(),
                timeout=30.0,
            )
            response.raise_for_status()
            entries = response.json()["data"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            self.list_error = f"Switchyard does not answer: {type(error).__name__}: {error}"[:300]
            self.listed = found
            return found
        for entry in entries:
            if (
                not isinstance(entry, dict)
                or entry.get("api_kind") != "http"
                or entry.get("id") in self.settings.endpoints
            ):
                continue
            # With a key of a Workload, Switchyard lists the routes of its namespace under the bare names.
            # A name with "/" is a route of a namespace that this key does not own: the path cannot call it.
            name = str(entry.get("id"))
            found.append({"name": name, "source": "switchyard", "callable": "/" not in name})
        self.list_error, self.listed = None, found
        return found

    async def states(self, *, force: bool = False) -> dict[str, dict]:
        """The state of each Model from GET /v1/models of the spoke, by the name that a caller uses."""
        if not self.settings.spoke_url:
            return {}
        now = time.monotonic()
        if not force and self._states_at and now - self._states_at < 5.0:
            return self._states_cache
        token = self.settings.read_spoke_token()
        headers = {"authorization": f"Bearer {token}"} if token else {}
        try:
            response = await self.http.get(
                f"{self.settings.spoke_url}/v1/models",
                headers=headers,
                timeout=10.0,
            )
            response.raise_for_status()
            rows = response.json()
        except (httpx.HTTPError, ValueError) as error:
            self.spoke_error = f"the spoke does not answer: {type(error).__name__}: {error}"[:300]
            self._states_cache = {}
            self._states_at = now
            return {}
        self.spoke_error = None
        prefix = self.settings.spoke_namespace + "/"
        out: dict[str, dict] = {}
        for row in rows if isinstance(rows, list) else []:
            key = str(row.get("key") or row.get("name") or "")
            if "/" in key and not key.startswith(prefix):
                continue  # a Model of another namespace
            out[key.removeprefix(prefix)] = {
                "state": row.get("state"),
                "queued": row.get("queued"),
                "lastRequestAt": row.get("lastRequestAt"),
            }
        self._states_cache = out
        self._states_at = now
        return out

    def _spoke_headers(self) -> dict[str, str]:
        token = self.settings.read_spoke_token()
        return {"authorization": f"Bearer {token}"} if token else {}

    def _require_spoke(self) -> str:
        if not self.settings.spoke_url:
            raise RunFailed(503, "SPOKE_URL is not configured")
        return self.settings.spoke_url

    async def create_scavenger(self, name: str, spec: dict) -> dict:
        base = self._require_spoke()
        url = f"{base}/v1/scavengers/{self.settings.spoke_namespace}/{quote(name, safe='')}"
        res = await self.http.post(url, headers=self._spoke_headers(), json=spec, timeout=30.0)
        res.raise_for_status()
        return res.json() if res.content else {}

    async def get_scavenger(self, name: str) -> dict | None:
        base = self._require_spoke()
        url = f"{base}/v1/scavengers/{self.settings.spoke_namespace}/{quote(name, safe='')}"
        res = await self.http.get(url, headers=self._spoke_headers(), timeout=15.0)
        if res.status_code == 404:
            return None
        res.raise_for_status()
        return res.json() if res.content else {}

    async def delete_scavenger(self, name: str) -> None:
        base = self._require_spoke()
        url = f"{base}/v1/scavengers/{self.settings.spoke_namespace}/{quote(name, safe='')}"
        res = await self.http.delete(url, headers=self._spoke_headers(), timeout=30.0)
        if res.status_code not in (200, 202, 204, 404):
            res.raise_for_status()

    async def create_model(self, name: str, spec: dict, *, start: bool = True) -> dict:
        base = self._require_spoke()
        query = "?start=1" if start else ""
        url = f"{base}/v1/models/{self.settings.spoke_namespace}/{quote(name, safe='')}{query}"
        res = await self.http.post(url, headers=self._spoke_headers(), json={"spec": spec}, timeout=30.0)
        res.raise_for_status()
        return res.json() if res.content else {}

    async def delete_model(self, name: str) -> None:
        base = self._require_spoke()
        url = f"{base}/v1/models/{self.settings.spoke_namespace}/{quote(name, safe='')}"
        res = await self.http.delete(url, headers=self._spoke_headers(), timeout=30.0)
        if res.status_code not in (200, 202, 204, 404):
            res.raise_for_status()

    async def refresh_forever(self, interval: float = 30.0) -> None:
        while True:
            await self.models()
            await asyncio.sleep(interval)

    async def call(
        self,
        model: str,
        task: str,
        arguments: dict,
        body: Path | bytes,
        media_type: str,
        out: Path | None,
        deadline: float,
        on_wait: Callable[[int], Awaitable[None]],
    ) -> CallResult:
        local = self.settings.endpoints.get(model)
        url = (
            f"{local}/v1/tissue/{task}"
            if local
            else f"{self.settings.switchyard_url}/v1/models/{quote(model, safe='')}/v1/tissue/{task}"
        )
        size = body.stat().st_size if isinstance(body, Path) else len(body)
        headers = {"content-type": media_type, "content-length": str(size), **({} if local else self.auth())}
        refused = 0
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise RunFailed(None, f"the run passed its time limit of {self.settings.request_timeout:.0f} s")
            timeout = httpx.Timeout(connect=30.0, read=left, write=left, pool=30.0)
            content = file_chunks(body) if isinstance(body, Path) else body
            try:
                async with self.http.stream(
                    "POST",
                    url,
                    params=arguments,
                    headers=headers,
                    content=content,
                    timeout=timeout,
                ) as response:
                    retry = response.headers.get("retry-after", "")
                    if response.status_code in (429, 503) and retry.isdigit():
                        wait = max(1, int(retry))
                        if time.monotonic() + wait > deadline:
                            what = (
                                "the quota stayed full for"
                                if response.status_code == 429
                                else "the model did not wake in"
                            )
                            raise RunFailed(response.status_code, f"{what} {self.settings.request_timeout:.0f} s")
                    elif response.status_code != 200:
                        raw = await response.aread()
                        message, checks = parse_error_body(raw[: 1 << 20])  # the checks before the cut to 500
                        raise RunFailed(
                            response.status_code, format_status_error(response.status_code, message), checks
                        )
                    elif out is None:
                        data = await response.aread()
                        return CallResult(None, len(data), json.loads(data))
                    else:
                        written = 0
                        try:
                            with open(os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as file:
                                async for chunk in response.aiter_bytes(1 << 20):
                                    written += len(chunk)
                                    await asyncio.to_thread(file.write, chunk)
                        except BaseException:
                            out.unlink(missing_ok=True)
                            raise
                        cells = response.headers.get("x-singlomers-cells", "")
                        return CallResult(int(cells) if cells.isdigit() else None, written)
            except httpx.ConnectError as error:
                refused += 1
                if refused >= 3:
                    raise RunFailed(None, f"the endpoint refused the connection 3 times: {error}") from error
                await asyncio.sleep(self.retry_delay)
                continue
            except httpx.TimeoutException as error:
                raise RunFailed(
                    None, f"the run passed its time limit of {self.settings.request_timeout:.0f} s"
                ) from error
            except (httpx.HTTPError, ValueError) as error:
                raise RunFailed(None, f"{type(error).__name__}: {error}"[:500]) from error
            await on_wait(wait)  # the run is in `waiting` for `wait` seconds, then the same request goes again
