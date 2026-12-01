"""HTTP client for the loopback voice bridge (speech-to-text, text-to-speech, Claude Code)."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx


class BridgeError(RuntimeError):
    """The bridge refused or could not be reached. The message never holds caller text."""


class BridgeClient:
    def __init__(self, base: str, token: str, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._base = base.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}"}
        self._transport = transport

    def _client(self, timeout: float | None) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=self._transport, timeout=timeout, follow_redirects=False,
                                 headers=self._headers)

    @staticmethod
    def _check(response: httpx.Response) -> None:
        if not response.is_success:
            raise BridgeError(f"voice bridge returned HTTP {response.status_code}")

    async def stt(self, pcm16k: bytes) -> str:
        async with self._client(60) as client:
            response = await client.post(f"{self._base}/stt", content=pcm16k,
                                         headers={"Content-Type": "application/octet-stream"})
            self._check(response)
            return str(response.json().get("text", "")).strip()

    async def tts_stream(self, text: str) -> AsyncIterator[bytes]:
        """Yields 24 kHz mono s16le PCM as the bridge generates it."""
        async with self._client(60) as client:
            async with client.stream("POST", f"{self._base}/tts", json={"text": text}) as response:
                self._check(response)
                async for part in response.aiter_bytes():
                    if part:
                        yield part

    async def tts(self, text: str) -> bytes:
        return b"".join([part async for part in self.tts_stream(text)])

    async def ask(self, text: str, *, user_id: int, call_id: int) -> AsyncIterator[dict[str, Any]]:
        """Streams one JSON object per line until the bridge closes the turn."""
        async with self._client(None) as client:
            async with client.stream("POST", f"{self._base}/ask",
                                     json={"text": text, "user_id": user_id, "call_id": call_id}) as response:
                self._check(response)
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(event, dict):
                        yield event

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        async with self._client(10) as client:
            response = await client.post(f"{self._base}/{path}", json=payload)
            self._check(response)
            return response.json()

    async def answer(self, confirm_id: str, allow: bool) -> None:
        await self._post("answer", {"id": confirm_id, "allow": allow})

    async def interrupt(self) -> bool:
        return bool((await self._post("interrupt", {})).get("interrupted"))

    async def reset(self) -> None:
        await self._post("reset", {})

    async def call_ended(self) -> None:
        await self._post("call_ended", {})
