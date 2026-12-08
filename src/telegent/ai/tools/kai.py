"""HTTP boundary for the shared Kai backend; task work runs on the backend."""
from __future__ import annotations

import asyncio
import time
from typing import Any
from urllib.parse import quote

import httpx

from telegent.ai.tools.spec import ToolContext, ToolSpec

DEFAULT_POLL_INTERVAL = 0.25
DEFAULT_POLL_TIMEOUT = 6.0


class KaiTools:
    def __init__(
        self,
        base: str,
        token: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        poll_timeout: float = DEFAULT_POLL_TIMEOUT,
    ):
        self.base = base.rstrip("/")
        self.token = token
        self.transport = transport
        self.poll_interval = poll_interval
        self.poll_timeout = poll_timeout

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"}

    async def _poll_task_request(
        self, client: httpx.AsyncClient, req_id: str, ctx: ToolContext
    ) -> dict[str, Any]:
        deadline = time.monotonic() + self.poll_timeout
        encoded_id = quote(req_id, safe="")
        while True:
            try:
                poll_resp = await client.get(
                    f"{self.base}/requests/{encoded_id}",
                    headers=self._headers(),
                )
                if poll_resp.is_success:
                    poll_data = poll_resp.json()
                    status = poll_data.get("status")
                    if status == "queued":
                        identifier = poll_data.get("identifier")
                        if isinstance(identifier, str) and identifier.strip() and ctx.track_task is not None:
                            ctx.track_task(identifier.strip())
                        result: dict[str, Any] = {
                            "status": "queued",
                            "task_id": req_id,
                            "issue_id": poll_data.get("issue_id"),
                            "identifier": identifier,
                            "agent": poll_data.get("agent") or "Codex",
                        }
                        if "ahead" in poll_data and poll_data["ahead"] is not None:
                            result["ahead"] = poll_data["ahead"]
                        return result
                    if status == "failed":
                        return {
                            "status": "failed",
                            "task_id": req_id,
                            "error": poll_data.get("error") or "Task creation failed",
                        }
            except httpx.HTTPError:
                pass
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return {"status": "pending", "task_id": req_id}
            await asyncio.sleep(min(self.poll_interval, remaining))

    def specs(self) -> list[ToolSpec]:
        return [
            self._make_get_status(),
            self._make_create_task(),
            self._make_capture_note(),
            self._make_request_confirm(),
            self._make_check_task(),
        ]

    def _make_get_status(self) -> ToolSpec:
        async def handler(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
            async with httpx.AsyncClient(
                transport=self.transport, timeout=4.0, follow_redirects=False
            ) as client:
                response = await client.get(
                    f"{self.base}/get_status",
                    headers=self._headers(),
                    params={"user_id": ctx.user_id, "call_id": ctx.call_id},
                )
                if not response.is_success:
                    raise RuntimeError(f"Kai API returned HTTP {response.status_code}")
                return response.json()

        return ToolSpec(
            name="get_status",
            description="Read current server and Kai task status.",
            handler=handler,
            parameters_json_schema={"type": "object", "properties": {}, "required": []},
            timeout=5.0,
            behavior="BLOCKING",
            scheduling=None,
            cancellable=True,
        )

    def _make_create_task(self) -> ToolSpec:
        async def handler(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
            async with httpx.AsyncClient(
                transport=self.transport, timeout=4.0, follow_redirects=False
            ) as client:
                response = await client.post(
                    f"{self.base}/create_task",
                    headers=self._headers(),
                    json={**args, "user_id": ctx.user_id, "call_id": ctx.call_id},
                )
                if not response.is_success:
                    raise RuntimeError(f"Kai API returned HTTP {response.status_code}")
                if response.status_code != 202:
                    raise RuntimeError("Kai task endpoint must return 202 Accepted")
                data = response.json()
                req_id = data.get("id")
                if not isinstance(req_id, str) or not req_id:
                    return {"status": "pending", "task": data}
                return await self._poll_task_request(client, req_id, ctx)

        return ToolSpec(
            name="create_task",
            description=(
                "Queue a work task for Codex asynchronously. Returns MOU identifier, agent and "
                "queue position when ready. Accepted means queued, never finished."
            ),
            handler=handler,
            parameters_json_schema={
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
            },
            timeout=10.0,
            behavior="NON_BLOCKING",
            scheduling="WHEN_IDLE",
            cancellable=False,
        )

    def _make_capture_note(self) -> ToolSpec:
        async def handler(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
            async with httpx.AsyncClient(
                transport=self.transport, timeout=4.0, follow_redirects=False
            ) as client:
                response = await client.post(
                    f"{self.base}/capture_note",
                    headers=self._headers(),
                    json={**args, "user_id": ctx.user_id, "call_id": ctx.call_id},
                )
                if not response.is_success:
                    raise RuntimeError(f"Kai API returned HTTP {response.status_code}")
                return response.json()

        return ToolSpec(
            name="capture_note",
            description="Capture a quick note or idea into the backlog.",
            handler=handler,
            parameters_json_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            timeout=5.0,
            behavior="NON_BLOCKING",
            scheduling="WHEN_IDLE",
            cancellable=False,
        )

    def _make_request_confirm(self) -> ToolSpec:
        async def handler(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
            async with httpx.AsyncClient(
                transport=self.transport, timeout=4.0, follow_redirects=False
            ) as client:
                response = await client.post(
                    f"{self.base}/request_confirm",
                    headers=self._headers(),
                    json={**args, "user_id": ctx.user_id, "call_id": ctx.call_id},
                )
                if not response.is_success:
                    raise RuntimeError(f"Kai API returned HTTP {response.status_code}")
                return response.json()

        return ToolSpec(
            name="request_confirm",
            description="Request human confirmation in Telegram; this does not grant approval.",
            handler=handler,
            parameters_json_schema={
                "type": "object",
                "properties": {"question": {"type": "string"}},
                "required": ["question"],
            },
            timeout=5.0,
            behavior="NON_BLOCKING",
            scheduling="WHEN_IDLE",
            cancellable=False,
        )

    def _make_check_task(self) -> ToolSpec:
        async def handler(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
            raw_ident = args.get("identifier")
            if not isinstance(raw_ident, str) or not raw_ident.strip():
                raise ValueError("identifier must be a non-empty string")
            ident = raw_ident.strip().upper()
            async with httpx.AsyncClient(
                transport=self.transport, timeout=9.0, follow_redirects=False
            ) as client:
                response = await client.get(
                    f"{self.base}/task/{quote(ident, safe='')}",
                    headers=self._headers(),
                    params={"user_id": ctx.user_id, "call_id": ctx.call_id},
                )
                if response.status_code == 404:
                    return {
                        "identifier": ident,
                        "status": "unknown",
                        "verified": False,
                        "error": "Task not found or verification endpoint unavailable",
                    }
                if not response.is_success:
                    raise RuntimeError(f"Kai API returned HTTP {response.status_code}")
                return response.json()

        return ToolSpec(
            name="check_task",
            description=(
                "Verify a task by its MOU identifier (e.g. MOU-963). Only report a task as "
                "done when verified is true."
            ),
            handler=handler,
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "identifier": {
                        "type": "string",
                        "description": "Task identifier, e.g. MOU-963",
                    }
                },
                "required": ["identifier"],
            },
            timeout=10.0,
            behavior="BLOCKING",
            scheduling=None,
            cancellable=True,
        )
