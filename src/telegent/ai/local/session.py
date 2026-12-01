"""Local voice session: own speech models, Claude Code as the brain.

Implements the same seam as the Gemini adapter (`LiveVoiceSession`). Audio never
leaves the server: the bridge on loopback does speech-to-text, text-to-speech and
runs Claude Code. This class only cuts the caller's audio into utterances, routes
spoken commands (stop, yes/no, new conversation, goodbye) and paces the answer.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, AsyncIterator, Awaitable, Callable, Protocol, Sequence

from telegent.ai.events import (
    AudioOut,
    Interrupted,
    LiveEvent,
    TranscriptIn,
    TranscriptOut,
    TurnComplete,
)
from telegent.ai.local import phrases
from telegent.ai.local.vad import FRAME_BYTES, UtteranceDetector, VadConfig
from telegent.ai.tools.spec import ToolResponse

OUT_RATE = 24000
OUT_CHUNK_BYTES = OUT_RATE * 2 // 10  # 100 ms
MAX_AHEAD_SEC = 0.4  # audio handed over at most this far ahead of real time
UTTERANCE_QUEUE = 4


class Bridge(Protocol):
    async def stt(self, pcm16k: bytes) -> str: ...
    async def tts(self, text: str) -> bytes: ...
    def tts_stream(self, text: str) -> AsyncIterator[bytes]: ...
    def ask(self, text: str, *, user_id: int, call_id: int) -> AsyncIterator[dict[str, Any]]: ...
    async def answer(self, confirm_id: str, allow: bool) -> None: ...
    async def interrupt(self) -> bool: ...
    async def reset(self) -> None: ...
    async def call_ended(self) -> None: ...


class LocalVoiceSession:
    speaks_verbatim = True  # greetings are spoken as given, not sent to a model as instructions

    def __init__(
        self,
        bridge: Bridge,
        *,
        user_id: int,
        call_id: int,
        logger: Any = None,
        hangup: Callable[[], None] | None = None,
        barge_in: bool = True,
        vad: VadConfig | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._bridge = bridge
        self._user_id = user_id
        self._call_id = call_id
        self._log = logger
        self._hangup = hangup
        self._barge_in = barge_in
        self._sleep = sleep
        self._clock = clock
        self._detector = UtteranceDetector(vad)
        self._buffer = b""
        self._events: asyncio.Queue[LiveEvent] = asyncio.Queue()
        self._utterances: asyncio.Queue[bytes] = asyncio.Queue(maxsize=UTTERANCE_QUEUE)
        self._lines: asyncio.Queue[str] = asyncio.Queue()
        self._speaking_until = 0.0
        self._stream_active = False
        self._speech_epoch = 0  # bumped by a barge-in: older audio is dropped
        self._ask_task: asyncio.Task[None] | None = None
        self._confirm: tuple[str, str] | None = None  # (id, question)
        self._closed = False
        self._workers = [
            asyncio.create_task(self._utterance_worker(), name=f"local-stt-{user_id}"),
            asyncio.create_task(self._speech_worker(), name=f"local-tts-{user_id}"),
        ]

    # ------------------------------------------------------------ protocol
    async def send_audio(self, pcm16k: bytes) -> None:
        self._buffer += pcm16k
        while len(self._buffer) >= FRAME_BYTES:
            frame, self._buffer = self._buffer[:FRAME_BYTES], self._buffer[FRAME_BYTES:]
            result = self._detector.feed(frame)
            if result.speech_started and self._barge_in and self._is_speaking():
                self._cut_speech()
            if result.utterance is not None:
                if self._utterances.full():
                    self._utterances.get_nowait()  # keep the newest
                self._utterances.put_nowait(result.utterance)

    async def send_greeting(self, prompt: str) -> None:
        self.say(prompt)

    async def send_prompt(self, text: str) -> None:
        """Model instructions (idle prompts, event feed) have no meaning here; they are dropped."""

    async def send_tool_response(self, responses: Sequence[ToolResponse]) -> None:
        """Claude Code runs its own tools on the server; nothing to return."""

    async def events(self) -> AsyncIterator[LiveEvent]:
        while not self._closed:
            yield await self._events.get()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for task in (*self._workers, self._ask_task):
            if task is not None:
                task.cancel()
        try:
            await self._bridge.call_ended()  # Claude keeps working; the result goes out as a message
        except Exception as exc:  # noqa: BLE001
            self._warn("call_ended", exc)

    # ------------------------------------------------------------ speaking
    def say(self, text: str) -> None:
        text = text.strip()
        if text:
            self._lines.put_nowait(text)

    def _is_speaking(self) -> bool:
        return self._stream_active or self._clock() < self._speaking_until or not self._lines.empty()

    def _cut_speech(self) -> None:
        self._speech_epoch += 1
        self._speaking_until = 0.0
        while not self._lines.empty():
            self._lines.get_nowait()
        self._events.put_nowait(Interrupted())

    async def _tts_parts(self, text: str) -> AsyncIterator[bytes]:
        stream = getattr(self._bridge, "tts_stream", None)
        if stream is None:
            yield await self._bridge.tts(text)
            return
        async for part in stream(text):
            yield part

    async def _speech_worker(self) -> None:
        """Speaks queued lines one by one. Audio is handed over while it is still being generated."""
        while True:
            text = await self._lines.get()
            epoch = self._speech_epoch
            started, sent, pending, announced = 0.0, 0.0, b"", False
            self._stream_active = True
            try:
                async for part in self._tts_parts(text):
                    if epoch != self._speech_epoch:
                        break
                    if not announced:
                        announced, started = True, self._clock()
                        self._events.put_nowait(TranscriptOut(text))
                    pending += part
                    while len(pending) >= OUT_CHUNK_BYTES and epoch == self._speech_epoch:
                        chunk, pending = pending[:OUT_CHUNK_BYTES], pending[OUT_CHUNK_BYTES:]
                        sent = await self._emit_audio(chunk, started, sent)
                if pending and epoch == self._speech_epoch:
                    await self._emit_audio(pending[: len(pending) // 2 * 2], started, sent)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._warn("tts", exc)
            finally:
                self._stream_active = False
            if announced and epoch == self._speech_epoch:
                self._events.put_nowait(TurnComplete())

    async def _emit_audio(self, chunk: bytes, started: float, sent: float) -> float:
        self._events.put_nowait(AudioOut(chunk))
        sent += len(chunk) / 2 / OUT_RATE
        self._speaking_until = started + sent
        ahead = sent - (self._clock() - started)
        if ahead > MAX_AHEAD_SEC:
            await self._sleep(ahead - MAX_AHEAD_SEC)
        return sent

    # ------------------------------------------------------------ listening
    async def _utterance_worker(self) -> None:
        while True:
            pcm = await self._utterances.get()
            try:
                text = await self._bridge.stt(pcm)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._warn("stt", exc)
                continue
            if not text:
                continue
            self._events.put_nowait(TranscriptIn(text))
            try:
                await self._route(text)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._warn("route", exc)
                self.say(phrases.BRIDGE_DOWN)

    def _busy(self) -> bool:
        return self._ask_task is not None and not self._ask_task.done()

    async def _route(self, text: str) -> None:
        if self._confirm is not None:
            confirm_id, question = self._confirm
            decision = phrases.parse_yes_no(text)
            if decision is None:
                self.say(f"{phrases.CONFIRM_UNCLEAR} {question}")
                return
            self._confirm = None
            await self._bridge.answer(confirm_id, decision)
            self.say(phrases.APPROVED if decision else phrases.DENIED)
            return
        if phrases.is_stop(text):
            stopped = await self._bridge.interrupt() if self._busy() else False
            self.say(phrases.STOPPED if stopped else phrases.NOTHING_TO_STOP)
            return
        if phrases.is_goodbye(text):
            self.say(phrases.GOODBYE)
            if self._hangup is not None:
                self._hangup()
            return
        if phrases.is_new_session(text):
            if self._busy():
                await self._bridge.interrupt()
            await self._bridge.reset()
            self.say(phrases.NEW_SESSION)
            return
        if self._busy():
            self.say(phrases.WORKING)
            return
        self._ask_task = asyncio.create_task(self._ask(text), name=f"local-ask-{self._user_id}")

    async def _ask(self, text: str) -> None:
        try:
            async for event in self._bridge.ask(text, user_id=self._user_id, call_id=self._call_id):
                if "confirm" in event:
                    question = str(event.get("question", "")).strip()
                    self._confirm = (str(event["confirm"]), question)
                    self.say(question)
                elif "confirm_done" in event:
                    if self._confirm is not None and self._confirm[0] == str(event["confirm_done"]):
                        self._confirm = None
                elif "say" in event:
                    self.say(str(event["say"]))
                elif "final" in event:
                    self.say(str(event["final"]))
                elif "error" in event:
                    self.say(str(event.get("spoken") or phrases.BRIDGE_DOWN))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._warn("ask", exc)
            self.say(phrases.BRIDGE_DOWN)
        finally:
            self._confirm = None

    def _warn(self, where: str, exc: BaseException) -> None:
        if self._log is not None:  # class name only: the message could echo caller text
            self._log.warning("Local voice %s failed: %s", where, type(exc).__name__)
