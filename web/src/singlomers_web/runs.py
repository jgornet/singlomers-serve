"""Run queue and body/URI transport dispatch."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from singlomers_web.client import CallResult, EndpointClient, RunFailed
from singlomers_web.objects import ObjectStore
from singlomers_web.settings import BODY_LIMIT, Settings
from singlomers_web.store import Store


class RunQueue:
    """Manages per-model execution, body vs URI selection, and S3 object lifecycle."""

    def __init__(self, settings: Settings, store: Store, client: EndpointClient, objects: ObjectStore | None = None):
        self.settings = settings
        self.store = store
        self.client = client
        self.objects = objects if objects is not None else (ObjectStore(settings) if settings.s3_bucket else None)

    def form(self, size: int) -> str:
        """The form of a run from the size of its body. RunFailed for a body that no form takes."""
        if size <= BODY_LIMIT:
            return "body"
        if self.objects is None:
            raise RunFailed(
                None,
                f"the request body has {size} bytes. The limit of the body form is {BODY_LIMIT} bytes. "
                "Start the backend with --s3-bucket for the URI form",
            )
        if size > self.settings.max_uri_bytes:
            raise RunFailed(
                None,
                f"the request body has {size} bytes. The limit of the URI form is {self.settings.max_uri_bytes} bytes",
            )
        return "uri"

    async def send(self, run: dict, form: str, body: Path, out: Path, deadline: float, on_wait) -> CallResult:
        arguments = json.loads(run["arguments"])
        if form == "body":
            return await self.client.call(
                run["model"],
                run["task"],
                arguments,
                body,
                "application/x-hdf5",
                out,
                deadline,
                on_wait,
            )
        assert self.objects is not None
        prefix, input_uri, output_uri = self.objects.uris(run["id"], run["task"])
        self.store.set_run(run["id"], object_prefix=prefix)  # recover() deletes the objects of a stopped backend
        try:
            await asyncio.to_thread(self.objects.put, body, f"{prefix}/request.h5ad")
            payload = json.dumps({"input_uri": input_uri, "output_uri": output_uri}).encode()
            answer = await self.client.call(
                run["model"],
                run["task"],
                arguments,
                payload,
                "application/json",
                None,
                deadline,
                on_wait,
            )
            await asyncio.to_thread(self.objects.get, output_uri.split("/", 3)[3], out)
            cells = (answer.json or {}).get("cells")
            return CallResult(cells if isinstance(cells, int) else None, out.stat().st_size)
        finally:
            # shield: a cancel of the run must not stop the delete.
            await asyncio.shield(asyncio.to_thread(self.objects.delete, prefix))
            self.store.set_run(run["id"], object_prefix=None)
