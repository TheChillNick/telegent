"""Local voice backend: detector, spoken commands and session routing (no network, no models)."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
from pydantic import ValidationError

from telegent.ai.events import AudioOut, Interrupted, TranscriptIn, TranscriptOut, TurnComplete
from telegent.ai.local import phrases
from telegent.ai.local.session import LocalVoiceSession
from telegent.ai.local.vad import FRAME_BYTES, UtteranceDetector
from telegent.config import Settings

SILENCE = b"\x00" * FRAME_BYTES
LOUD = (np.ones(FRAME_BYTES // 2, dtype=np.int16) * 4000).tobytes()


def feed(detector: UtteranceDetector, frames: list[bytes]):
    return [detector.feed(frame) for frame in frames]


def test_detector_returns_one_utterance_after_silence():
    results = feed(UtteranceDetector(), [SILENCE] * 5 + [LOUD] * 30 + [SILENCE] * 45)
    assert sum(r.speech_started for r in results) == 1
    utterances = [r.utterance for r in results if r.utterance]
    assert len(utterances) == 1 and len(utterances[0]) >= 30 * FRAME_BYTES


def test_detector_drops_a_short_click():
    results = feed(UtteranceDetector(), [SILENCE] * 5 + [LOUD] * 9 + [SILENCE] * 60)
    assert not [r.utterance for r in results if r.utterance]


def test_detector_ignores_steady_noise():
    rng = np.random.default_rng(1)
    noise = [(rng.normal(0, 150, FRAME_BYTES // 2)).astype(np.int16).tobytes() for _ in range(200)]
    results = feed(UtteranceDetector(), noise)
    assert not any(r.speech_started for r in results)


@pytest.mark.parametrize("text,expected", [
    ("Ano.", True), ("Jo, pokračuj", True), ("Jasně!", True), ("Ne.", False), ("Ne, nedělej to", False),
    ("Ano, vlastně ne", False), ("možná později", None), ("", None),
])
def test_yes_no(text, expected):
    assert phrases.parse_yes_no(text) is expected


def test_commands():
    assert phrases.is_stop("Stop!") and phrases.is_stop("Zastav to.") and phrases.is_stop("Přestaň")
    assert not phrases.is_stop("Zastav službu paperclip a podívej se proč padá")
    assert phrases.is_new_session("Nový rozhovor") and phrases.is_goodbye("Tak nashle")
    assert not phrases.is_goodbye("Řekni mi, kdy končí konec hovoru s klientem zítra odpoledne prosím")


class FakeBridge:
    def __init__(self, heard: list[str], stream: list[dict] | None = None, hold: bool = False):
        self.heard, self.stream, self.hold = list(heard), stream or [], hold
        self.asked: list[str] = []
        self.answers: list[tuple[str, bool]] = []
        self.interrupted = self.resets = self.ended = 0
        self.spoken: list[str] = []
        self.release = asyncio.Event()

    async def stt(self, pcm16k: bytes) -> str:
        return self.heard.pop(0)

    async def tts(self, text: str) -> bytes:
        self.spoken.append(text)
        return b"\x01\x00" * 2400  # 100 ms

    async def ask(self, text, *, user_id, call_id):
        self.asked.append(text)
        for event in self.stream:
            yield event
        if self.hold:
            await self.release.wait()

    async def answer(self, confirm_id, allow):
        self.answers.append((confirm_id, allow))

    async def interrupt(self):
        self.interrupted += 1
        self.release.set()
        return True

    async def reset(self):
        self.resets += 1

    async def call_ended(self):
        self.ended += 1


async def speak(session: LocalVoiceSession, times: int = 1) -> None:
    for _ in range(times):
        for frame in [LOUD] * 30 + [SILENCE] * 45:
            await session.send_audio(frame)
        await settle()


async def settle() -> None:
    for _ in range(30):
        await asyncio.sleep(0)


def drain(session: LocalVoiceSession) -> list:
    out = []
    while not session._events.empty():
        out.append(session._events.get_nowait())
    return out


async def test_question_goes_to_claude_and_the_answer_is_spoken():
    bridge = FakeBridge(["Kolik je místa na disku?"], [{"say": "Spouštím příkaz."}, {"final": "Volných je sto giga."}])
    session = LocalVoiceSession(bridge, user_id=1, call_id=2, barge_in=False)
    await speak(session)
    events = drain(session)
    assert bridge.asked == ["Kolik je místa na disku?"]
    assert TranscriptIn("Kolik je místa na disku?") in events
    assert [e.text for e in events if isinstance(e, TranscriptOut)] == ["Spouštím příkaz.", "Volných je sto giga."]
    assert any(isinstance(e, AudioOut) for e in events) and isinstance(events[-1], TurnComplete)
    await session.close()
    assert bridge.ended == 1


async def test_spoken_yes_answers_a_confirmation_and_unclear_repeats_it():
    bridge = FakeBridge(["Pushni to", "ehm", "Ano"], [{"confirm": "c1", "question": "Mám spustit git push?"}], hold=True)
    session = LocalVoiceSession(bridge, user_id=1, call_id=2, barge_in=False)
    await speak(session, 3)
    assert bridge.answers == [("c1", True)]
    assert bridge.asked == ["Pushni to"]  # the yes was not sent to Claude as a new request
    assert any(line.startswith(phrases.CONFIRM_UNCLEAR) for line in bridge.spoken)
    assert phrases.APPROVED in bridge.spoken
    await session.close()


async def test_stop_interrupts_a_running_task_and_a_second_request_waits():
    bridge = FakeBridge(["Udělej velkou věc", "A ještě tohle", "Stop"], [], hold=True)
    session = LocalVoiceSession(bridge, user_id=1, call_id=2, barge_in=False)
    await speak(session, 3)
    assert bridge.asked == ["Udělej velkou věc"] and bridge.interrupted == 1
    assert phrases.WORKING in bridge.spoken and phrases.STOPPED in bridge.spoken
    await session.close()


async def test_goodbye_hangs_up_and_new_conversation_resets():
    hung: list[int] = []
    bridge = FakeBridge(["Nový rozhovor", "Nashle"])
    session = LocalVoiceSession(bridge, user_id=1, call_id=2, barge_in=False, hangup=lambda: hung.append(1))
    await speak(session, 2)
    assert bridge.resets == 1 and hung == [1] and bridge.asked == []
    await session.close()


async def test_barge_in_cuts_the_answer():
    bridge = FakeBridge(["x"])
    session = LocalVoiceSession(bridge, user_id=1, call_id=2)
    session._speaking_until = session._clock() + 30
    for frame in [LOUD] * 12:
        await session.send_audio(frame)
    assert any(isinstance(e, Interrupted) for e in drain(session))
    assert not session._is_speaking()
    await session.close()


def test_local_backend_needs_a_token_and_a_loopback_bridge():
    base = dict(telegram_api_id=1, telegram_api_hash="h", _env_file=None)
    with pytest.raises(ValidationError):
        Settings(**base, voice_backend="local")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Settings(**base, voice_backend="local", voice_bridge_token="t", voice_bridge_base="http://example.com:1")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Settings(**base)  # type: ignore[arg-type]  # gemini still needs its key
    assert Settings(**base, voice_backend="local", voice_bridge_token="t").gemini_api_key == ""  # type: ignore[arg-type]


async def test_streamed_speech_is_cut_into_chunks_and_ends_with_turn_complete():
    class Streaming(FakeBridge):
        async def tts_stream(self, text):
            self.spoken.append(text)
            for size in (1000, 5000, 3001):  # odd sizes, as a generator would send them
                yield b"\x01\x00" * size

    session = LocalVoiceSession(Streaming([]), user_id=1, call_id=2, barge_in=False)
    session.say("Ahoj.")
    await settle()
    events = drain(session)
    audio = [e.pcm24k for e in events if isinstance(e, AudioOut)]
    assert sum(map(len, audio)) == 18002 and all(len(a) % 2 == 0 for a in audio)
    assert isinstance(events[0], TranscriptOut) and isinstance(events[-1], TurnComplete)
    await session.close()
