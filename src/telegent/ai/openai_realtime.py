"""OpenAI Realtime transport for incoming Kai calls."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Sequence
from urllib.parse import urlencode

import httpx
from websockets.asyncio.client import connect
from websockets.typing import Subprotocol

from telegent.ai.events import AudioOut, Interrupted, LiveEvent, ToolCallEvent, TranscriptOut, TurnComplete
from telegent.ai.tools.registry import ToolRegistry
from telegent.ai.tools.spec import ToolResponse
from telegent.config import Settings

MAX_REALTIME_SECONDS = 59 * 60  # The upstream session expires after 60 minutes.
MINT_TIMEOUT = 5.0
PCM_BYTES_PER_MS = 48  # 24 kHz, s16le mono
MAX_REPLY_REQUESTS = 2  # first request + one retry after a VAD turn rejected it
# websockets DEBUG includes handshake headers, including the ephemeral credential.
_WIRE_LOG = logging.Logger("telegent.realtime.wire", logging.CRITICAL)
_WIRE_LOG.addHandler(logging.NullHandler())


class RealtimeError(Exception):
    """Sanitized failure. Provider error strings can contain credentials or prompt data."""


class RealtimeMeter:
    def __init__(self, client: httpx.AsyncClient, base: str, log: Any) -> None:
        self._client = client
        self._url = base.rstrip("/") + "/realtime/"
        self._log = log
        self.session_id = ""
        self.budget_exhausted = asyncio.Event()
        self._pending: asyncio.Queue[tuple[str, dict]] = asyncio.Queue()
        self._worker: asyncio.Task | None = None

    async def _post(self, action: str, payload: dict) -> dict:
        response = await self._client.post(self._url + action, json=payload)
        response.raise_for_status()
        return response.json()

    async def mint(self) -> dict:
        try:
            grant = await asyncio.wait_for(self._post("client_secrets", {}), MINT_TIMEOUT)
            session_id = grant["session_id"]
            if not isinstance(session_id, str) or not session_id:
                raise ValueError()
            self.session_id = session_id
            return grant
        except Exception:
            raise RealtimeError("OpenAI Realtime mint refused or unavailable") from None

    def report(self, response_id: str, usage: dict) -> None:
        self._pending.put_nowait((response_id, usage))
        if self._worker is None:
            self._worker = asyncio.create_task(self._send_usage())

    async def _send_usage(self) -> None:
        while True:
            response_id, usage = await self._pending.get()
            try:
                payload = {"session_id": self.session_id, "response_id": response_id, "usage": usage}
                result = await self._retry_report("usage", payload)
                if result.get("continue") is False:
                    self.budget_exhausted.set()
            except Exception:
                self._log.warning("OpenAI Realtime usage report failed.")
                # Stop paid audio if usage can no longer be accounted for.
                self.budget_exhausted.set()
            finally:
                self._pending.task_done()

    async def _retry_report(self, action: str, payload: dict) -> dict:
        try:
            return await asyncio.wait_for(self._post(action, payload), 1.5)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code < 500:
                raise
        except (httpx.TransportError, asyncio.TimeoutError):
            pass
        return await asyncio.wait_for(self._post(action, payload), 1.5)

    async def finish(self, connected_at: float | None) -> None:
        if self._worker is not None:
            try:
                await asyncio.wait_for(self._pending.join(), 3.5)
            except asyncio.TimeoutError:
                self._log.warning("OpenAI Realtime usage reports did not drain before call close.")
            finally:
                self._worker.cancel()
                await asyncio.gather(self._worker, return_exceptions=True)
        if self.session_id:
            try:
                duration = time.monotonic() - connected_at if connected_at is not None else 0
                await self._retry_report("finish", {"session_id": self.session_id,
                                                    "connected": connected_at is not None,
                                                    "duration_seconds": duration})
            except Exception:
                self._log.warning("OpenAI Realtime call closure could not be reported.")


@dataclass
class Playback:
    item_id: str
    content_index: int
    generated_bytes: int = 0
    played_bytes: int = 0
    complete: bool = False
    interrupted: bool = False


@dataclass(frozen=True)
class RealtimeAudio(AudioOut):
    playback: Playback


class OpenAIRealtimeSession:
    def __init__(self, ws: Any, meter: Any) -> None:
        self._ws = ws
        self._meter = meter
        self._send_lock = asyncio.Lock()
        self._audio: dict[tuple[str, int], Playback] = {}
        self._active_response: str | None = None
        self._interrupted_response: str | None = None
        self._awaiting_response = False
        self._caller_speaking = False
        self._tools_pending: set[str] = set()
        # Our tool output or prompt still needs a response that includes it. Cleared only
        # when such a response starts: a VAD turn can win the race and reject our request.
        self._tool_reply = False
        # The server has added our latest input to the conversation, so the next response
        # it starts (ours or a VAD turn) already answers it and every input before it.
        self._deferred_in_conversation = False
        self._latest_input: str | None = None
        self._prompts_sent = 0
        self._reply_requests = 0
        self._stopped = False

    @property
    def caller_speaking(self) -> bool:
        return self._caller_speaking

    async def wait_for_budget_stop(self) -> None:
        await self._meter.budget_exhausted.wait()

    async def stop(self) -> None:
        """Budget stop: send no more caller audio, start no turns, cancel the turn in flight."""
        self._stopped = True
        async with self._send_lock:
            if self._active_response is not None:
                await self._send(type="response.cancel", response_id=self._active_response)

    async def _send(self, **event: Any) -> None:
        try:
            await self._ws.send(json.dumps(event))
        except Exception:
            raise RealtimeError("OpenAI Realtime send failed") from None

    async def send_audio(self, pcm24k: bytes) -> None:
        if self._stopped:
            return
        async with self._send_lock:
            await self._send(type="input_audio_buffer.append", audio=base64.b64encode(pcm24k).decode("ascii"))

    async def send_greeting(self, prompt: str) -> None:
        await self.send_prompt(
            f'{prompt}\nPrvní větu vyslov přesně: „Kai, GPT verze, poslouchám.“ '
            'Pokud už volající promluvil anglicky, řekni „Kai, GPT version, listening.“'
        )

    async def send_prompt(self, text: str) -> None:
        async with self._send_lock:
            self._prompts_sent += 1
            item_id = f"prompt_{self._prompts_sent}"
            await self._send(type="conversation.item.create",
                             item={"id": item_id, "type": "message", "role": "user",
                                   "content": [{"type": "input_text", "text": text}]})
            self._needs_reply(item_id)
            await self._reply_when_idle()

    def _needs_reply(self, latest_input: str) -> None:
        self._tool_reply = True
        self._reply_requests = 0
        # An echo of an earlier input says nothing about this one.
        self._latest_input = latest_input
        self._deferred_in_conversation = False

    async def _reply_when_idle(self) -> None:
        # The cap keeps an unrecognized server echo from turning into a loop of paid replies.
        if (self._tool_reply and not self._active_response and not self._awaiting_response
                and not self._caller_speaking and not self._tools_pending and not self._stopped
                and self._reply_requests < MAX_REPLY_REQUESTS):
            self._awaiting_response = True
            self._reply_requests += 1
            try:
                await self._send(type="response.create")
            except RealtimeError:
                self._awaiting_response = False
                self._reply_requests -= 1
                raise

    async def send_tool_response(self, responses: Sequence[ToolResponse]) -> None:
        async with self._send_lock:
            for response in responses:
                await self._send(type="conversation.item.create",
                                 item={"type": "function_call_output", "call_id": response.id,
                                       "output": json.dumps(response.response, ensure_ascii=False)})
                self._tools_pending.discard(response.id)
            self._needs_reply(responses[-1].id)
            await self._reply_when_idle()

    def _report_usage(self, response: dict) -> None:
        usage = response.get("usage")
        if isinstance(usage, dict):
            self._meter.report(response["id"], usage)

    async def events(self) -> AsyncIterator[LiveEvent]:
        try:
            async for raw in self._ws:
                async for event in self._events(json.loads(raw)):
                    yield event
        except RealtimeError:
            raise
        except Exception:
            raise RealtimeError("OpenAI Realtime connection failed") from None

    async def _events(self, event: dict) -> AsyncIterator[LiveEvent]:
        kind = event["type"]
        # Drop bookkeeping for items the caller has already heard in full.
        self._audio = {key: audio for key, audio in self._audio.items()
                       if not audio.complete or audio.played_bytes < audio.generated_bytes}
        if kind == "response.created":
            self._active_response = event["response"]["id"]
            self._awaiting_response = False
            if self._deferred_in_conversation:
                # A VAD turn started after the deferred input joined the conversation.
                self._tool_reply = False
                self._deferred_in_conversation = False
            if self._stopped:
                async with self._send_lock:
                    await self._send(type="response.cancel", response_id=self._active_response)
        elif kind in ("conversation.item.added", "conversation.item.created"):
            if self._tool_reply and _input_id(event.get("item") or {}) == self._latest_input:
                self._deferred_in_conversation = True
        elif kind == "response.output_audio.delta" and event["response_id"] != self._interrupted_response:
            key = (event["item_id"], event["content_index"])
            audio = self._audio.setdefault(key, Playback(*key))
            pcm = base64.b64decode(event["delta"], validate=True)
            audio.generated_bytes += len(pcm)
            yield RealtimeAudio(pcm, audio)
        elif kind == "response.output_audio.done":
            audio = self._audio.get((event["item_id"], event["content_index"]))
            if audio is not None:
                audio.complete = True
                yield RealtimeAudio(b"", audio)
        elif kind == "response.output_audio_transcript.done" and event["response_id"] != self._interrupted_response:
            yield TranscriptOut(event["transcript"])
        elif kind == "input_audio_buffer.speech_started":
            self._caller_speaking = True
            self._interrupted_response = self._active_response
            queued = list(self._audio.values())
            self._audio.clear()
            for audio in queued:
                audio.interrupted = True
            yield Interrupted()
            async with self._send_lock:
                # Server VAD cancels generation. WebSocket clients truncate unplayed audio.
                for audio in queued:
                    if audio.played_bytes < audio.generated_bytes:
                        await self._send(type="conversation.item.truncate", item_id=audio.item_id,
                                         content_index=audio.content_index,
                                         audio_end_ms=audio.played_bytes // PCM_BYTES_PER_MS)
        elif kind == "input_audio_buffer.speech_stopped":
            self._caller_speaking = False
        elif kind == "response.done":
            response = event["response"]
            self._report_usage(response)
            if self._active_response == response["id"]:
                self._active_response = None
            if response["status"] == "failed":
                raise RealtimeError("OpenAI Realtime response failed")
            calls = []
            if response["status"] == "completed":
                calls = [_tool_call(item) for item in response.get("output", [])
                         if item["type"] == "function_call" and item["status"] == "completed"]
                self._tools_pending.update(call.id for call in calls)
            yield TurnComplete()
            for call in calls:
                yield call
            async with self._send_lock:
                await self._reply_when_idle()
        elif kind == "error":
            if event.get("error", {}).get("code") == "conversation_already_has_active_response":
                self._awaiting_response = False  # A VAD turn already owns this response slot.
            else:
                raise RealtimeError("OpenAI Realtime server error")

    async def close(self) -> None:
        # The call receiver has stopped. Give an in-flight turn a short window
        # to return usage after cancellation before the transport is closed.
        # A requested turn counts too: its creation may still sit unread in the socket.
        if self._active_response is not None or self._awaiting_response:
            try:
                await asyncio.wait_for(self._finish_response(self._active_response), 0.75)
            except Exception:
                pass
        await self._ws.close()

    async def _finish_response(self, response_id: str | None) -> None:
        # Without an id the server cancels the response in progress.
        await self._send(type="response.cancel", **({} if response_id is None else {"response_id": response_id}))
        async for raw in self._ws:
            event = json.loads(raw)
            if event["type"] == "response.done":
                response = event["response"]
                self._report_usage(response)
                if response_id in (None, response["id"]):
                    break


def _input_id(item: dict) -> str | None:
    """Tool outputs are matched by call id, prompts by the item id this client gave them."""
    return item.get("call_id") if item.get("type") == "function_call_output" else item.get("id")


def _tool_call(item: dict) -> ToolCallEvent:
    try:
        args = json.loads(item["arguments"])
    except (ValueError, RecursionError):
        args = None
    if not isinstance(args, dict):
        # Reject malformed arguments without running a registry handler.
        return ToolCallEvent(item["call_id"], "", {})
    return ToolCallEvent(item["call_id"], item["name"], args)


async def _expect(ws: Any, event_type: str) -> dict:
    while True:
        event = json.loads(await ws.recv())
        if event["type"] == event_type:
            return event
        if event["type"] == "error":
            raise RealtimeError("OpenAI Realtime rejected session setup")


async def _configure(ws: Any, live: OpenAIRealtimeSession, registry: ToolRegistry) -> dict:
    await _expect(ws, "session.created")
    await live._send(type="session.update", session={"type": "realtime", "tools": registry.realtime_declarations()})
    return (await _expect(ws, "session.updated"))["session"]


def openai_realtime_factory(settings: Settings, registry: ToolRegistry, log: Any):
    @asynccontextmanager
    async def factory() -> AsyncIterator[OpenAIRealtimeSession]:
        if not settings.kai_api_base or not settings.kai_api_token:
            raise RealtimeError("Kai voice API is unconfigured")
        connected_at = None
        async with httpx.AsyncClient(
            timeout=MINT_TIMEOUT, trust_env=False,
            headers={"Authorization": f"Bearer {settings.kai_api_token}"},
        ) as http:
            meter = RealtimeMeter(http, settings.kai_api_base, log)
            try:
                grant = await meter.mint()
                model, voice = settings.openai_realtime_model, settings.openai_voice
                secret = grant["value"]
                if (grant["model"] != model or grant["voice"] != voice or not secret.startswith("ek_")
                        or grant["expires_at"] <= time.time()):
                    raise RealtimeError("OpenAI Realtime meter and client configuration differ")
                url = "wss://api.openai.com/v1/realtime?" + urlencode({"model": model})
                protocols = [Subprotocol("realtime"), Subprotocol("openai-insecure-api-key." + secret)]
                async with connect(url, subprotocols=protocols, open_timeout=5,
                                   close_timeout=1, proxy=None, logger=_WIRE_LOG) as ws:
                    connected_at = time.monotonic()
                    live = OpenAIRealtimeSession(ws, meter)
                    effective = await asyncio.wait_for(_configure(ws, live, registry), 3)
                    if effective["model"] != model or effective["audio"]["output"]["voice"] != voice:
                        raise RealtimeError("OpenAI Realtime session configuration differs")
                    try:
                        yield live
                    finally:
                        await live.close()
            finally:
                await meter.finish(connected_at)

    return factory
