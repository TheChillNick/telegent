"""Integration test CallSession memakai fake (tanpa jaringan/native)."""

from __future__ import annotations

import asyncio
import time

import numpy as np
from helpers import FakeLiveSession, FakeSink, make_session

from telegent.ai.events import AudioOut, ToolCallEvent, TranscriptIn, TurnComplete
from telegent.ai.tools.registry import ToolRegistry
from telegent.ai.tools.spec import ToolSpec
from telegent.telegram.call_session import SessionState


async def _wait(predicate, timeout: float = 2.0) -> bool:
    for _ in range(int(timeout / 0.01)):
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return False


async def _cancel(task: asyncio.Task) -> None:
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


async def test_receiver_memproses_beberapa_giliran(settings):
    # 600 sampel 24 kHz -> 1200 sampel 48 kHz = 2400 byte/giliran; 2 giliran = 5 frame.
    pcm = np.arange(600, dtype=np.int16).tobytes()
    live = FakeLiveSession([AudioOut(pcm), TurnComplete(), AudioOut(pcm), TurnComplete()])
    session = make_session(settings=settings, live=live)
    session._live = live
    session.state = SessionState.ACTIVE
    session.is_greeting = False

    task = asyncio.create_task(session._gemini_receiver_worker())
    try:
        ok = await _wait(lambda: session.tg_out_queue.qsize() >= 5)
    finally:
        await _cancel(task)

    assert ok
    assert session.tg_out_queue.qsize() == 5


async def test_tool_call_dieksekusi_dan_direspons(settings):
    received = []

    async def handler(ctx, args):
        received.append((ctx.user_id, args))
        return {"pong": True}

    registry = ToolRegistry().register(ToolSpec(name="ping", description="d", handler=handler))
    live = FakeLiveSession([ToolCallEvent(id="abc", name="ping", args={"n": 1})])
    session = make_session(settings=settings, live=live, tools=registry)
    session._live = live
    session.state = SessionState.ACTIVE
    session.is_greeting = False

    task = asyncio.create_task(session._gemini_receiver_worker())
    try:
        ok = await _wait(lambda: len(live.tool_responses) >= 1)
    finally:
        await _cancel(task)

    assert ok
    assert received == [(1, {"n": 1})]
    assert live.tool_responses[0].response == {"output": {"pong": True}}


def test_barge_in_mengosongkan_antrean(settings):
    session = make_session(settings=settings, live=FakeLiveSession())
    for _ in range(10):
        session.tg_out_queue.put_nowait(b"\x01" * settings.tg_frame_bytes)
    session.flush_outbound()
    assert session.tg_out_queue.empty()


def test_finish_greeting_bersihkan_buffer(settings):
    session = make_session(settings=settings, live=FakeLiveSession())
    session.gemini_in_queue.put_nowait(b"x")
    session.finish_greeting()
    assert session.is_greeting is False
    assert session.gemini_in_queue.empty()


async def test_sender_mengirim_ke_sink(settings):
    sink = FakeSink()
    live = FakeLiveSession()
    session = make_session(settings=settings, live=live, sink=sink)
    session.state = SessionState.ACTIVE

    task = asyncio.create_task(session._telegram_audio_sender_worker())
    try:
        ok = await _wait(lambda: len(sink.frames) >= 5)
    finally:
        await _cancel(task)

    assert ok, "sender harus mengirim frame (senyap saat antrean kosong)"


async def test_schedule_hangup_setelah_audio_habis(settings):
    live = FakeLiveSession()
    session = make_session(settings=settings, live=live)
    session._live = live

    fired = asyncio.Event()

    async def on_hangup() -> None:
        fired.set()

    session.on_hangup = on_hangup

    # Simulasi audio pamitan AI masih diputar.
    for _ in range(3):
        session.tg_out_queue.put_nowait(b"\x01" * settings.tg_frame_bytes)

    session.schedule_hangup()
    await asyncio.sleep(0.1)
    assert not fired.is_set(), "jangan hangup selama audio masih ada"

    while not session.tg_out_queue.empty():
        session.tg_out_queue.get_nowait()

    await asyncio.wait_for(fired.wait(), timeout=3.0)
    assert fired.is_set()


async def test_schedule_hangup_idempoten(settings):
    session = make_session(settings=settings, live=FakeLiveSession())

    async def noop() -> None: ...

    session.on_hangup = noop
    session.schedule_hangup()
    first = session._hangup_task
    session.schedule_hangup()
    assert session._hangup_task is first

    await session.close()


async def test_idle_watchdog_mengirim_konfirmasi(settings):
    settings.idle_enabled = True
    settings.idle_prompt_seconds = 0.2
    settings.idle_hangup_seconds = 100.0

    live = FakeLiveSession()
    session = make_session(settings=settings, live=live)
    session._live = live
    session.state = SessionState.ACTIVE
    session.is_greeting = False
    session._last_caller_activity = time.monotonic()
    session._last_output_activity = time.monotonic() - 100.0  # AI sudah lama diam

    task = asyncio.create_task(session._idle_watchdog())
    try:
        ok = await _wait(lambda: len(live.prompts) >= 1, timeout=3.0)
    finally:
        await _cancel(task)

    assert ok, "harus mengirim konfirmasi setelah penelpon diam"
    assert live.prompts[0] == settings.idle_prompt_instruction


async def test_idle_watchdog_mengakhiri_bila_tanpa_respons(settings):
    settings.idle_enabled = True
    settings.idle_prompt_seconds = 0.1
    settings.idle_hangup_seconds = 0.2

    live = FakeLiveSession()
    session = make_session(settings=settings, live=live)
    session._live = live
    session.state = SessionState.ACTIVE
    session.is_greeting = False
    session._last_caller_activity = time.monotonic()
    session._last_output_activity = time.monotonic() - 100.0

    hangup_calls: list[dict] = []
    session.schedule_hangup = lambda *a, **k: hangup_calls.append(k)  # type: ignore[assignment]

    task = asyncio.create_task(session._idle_watchdog())
    try:
        ok = await _wait(lambda: len(hangup_calls) >= 1, timeout=4.0)
    finally:
        await _cancel(task)

    assert ok, "harus mengakhiri panggilan bila tetap tidak ada respons"
    # Konfirmasi lalu pamitan terkirim sebelum menutup.
    assert len(live.prompts) >= 2
    assert hangup_calls[0].get("min_wait", 0) > 0


def test_note_caller_activity_mereset_status(settings):
    session = make_session(settings=settings, live=FakeLiveSession())
    session._idle_prompted = True
    session._note_caller_activity()
    assert session._idle_prompted is False


async def test_transcript_penelpon_mereset_idle(settings):
    live = FakeLiveSession([TranscriptIn("halo, masih ada")])
    session = make_session(settings=settings, live=live)
    session._live = live
    session.state = SessionState.ACTIVE
    session.is_greeting = False
    session._last_caller_activity = 0.0

    task = asyncio.create_task(session._gemini_receiver_worker())
    try:
        ok = await _wait(lambda: session._last_caller_activity > 0.0)
    finally:
        await _cancel(task)

    assert ok, "ucapan penelpon harus mereset timer diam"


async def test_batas_durasi_panggilan_memicu_hangup(settings):
    settings.max_call_duration = 0.1
    session = make_session(settings=settings, live=FakeLiveSession())
    session.state = SessionState.ACTIVE

    fired = asyncio.Event()

    async def on_hangup() -> None:
        fired.set()

    session.on_hangup = on_hangup

    await asyncio.wait_for(session._enforce_max_duration(), timeout=2.0)
    await asyncio.wait_for(fired.wait(), timeout=3.0)
    assert fired.is_set()

    await session.close()


async def test_batas_durasi_nol_tidak_memicu_hangup(settings):
    settings.max_call_duration = 0
    session = make_session(settings=settings, live=FakeLiveSession())
    session.state = SessionState.ACTIVE

    # Tanpa batas: task langsung selesai tanpa menjadwalkan hangup.
    await asyncio.wait_for(session._enforce_max_duration(), timeout=1.0)
    assert session._hangup_task is None


async def test_inbound_sender_drains_backlog_in_one_tick(settings):
    """C2: 50 queued 20 ms chunks drain in one send_audio call (50 * 640 B)."""
    live = FakeLiveSession()
    session = make_session(settings=settings, live=live)
    session._live = live
    session.state = SessionState.ACTIVE
    session.is_greeting = False

    chunk = b"\x02\x00" * 320  # 640 B = 20 ms @ 16 kHz
    for _ in range(50):
        session.gemini_in_queue.put_nowait(chunk)

    task = asyncio.create_task(session._gemini_sender_worker())
    try:
        ok = await _wait(lambda: len(live.audio_sent) >= 2)
    finally:
        await _cancel(task)

    assert ok
    assert session.gemini_in_queue.empty()
    assert len(live.audio_sent[0]) == 50 * 640
    assert live.audio_sent[1] == b"\x00" * 640


async def test_inbound_sender_caps_burst_at_one_second(settings):
    """C2: backlog over 50 chunks (~1 s) drains across ticks without blocking forever."""
    live = FakeLiveSession()
    session = make_session(settings=settings, live=live)
    session._live = live
    session.state = SessionState.ACTIVE
    session.is_greeting = False

    chunk = b"\x03\x00" * 320
    for _ in range(70):
        session.gemini_in_queue.put_nowait(chunk)

    task = asyncio.create_task(session._gemini_sender_worker())
    try:
        ok = await _wait(lambda: len(live.audio_sent) >= 2)
    finally:
        await _cancel(task)

    assert ok
    assert len(live.audio_sent[0]) == 50 * 640
    assert len(live.audio_sent[1]) == 20 * 640
    assert session.gemini_in_queue.empty()


async def test_telegram_audio_sender_uses_prefill_6(settings, monkeypatch):
    """C3: CallSession uses prefill_frames=6 (60 ms) for outbound cadence."""
    from telegent.telegram import call_session as cs_mod

    captured: dict = {}

    async def fake_cadence(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(cs_mod, "run_cadence_sender", fake_cadence)
    session = make_session(settings=settings, live=FakeLiveSession())
    await session._telegram_audio_sender_worker()
    assert captured["prefill_frames"] == 6


async def test_auto_clear_greeting_gate_is_2s(settings, monkeypatch):
    """C4: greeting gate timeout is 2.0 s."""
    from telegent.telegram import call_session as cs_mod

    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(cs_mod.asyncio, "sleep", fake_sleep)
    session = make_session(settings=settings, live=FakeLiveSession())
    assert session.is_greeting is True
    await session._auto_clear_greeting()
    assert sleeps == [2.0]
    assert session.is_greeting is False


async def test_live_session_send_tool_response_passes_scheduling():
    """D3: GeminiLiveSession forwards ToolResponse.scheduling to FunctionResponse."""
    from google.genai import types as genai_types
    from telegent.ai.live_session import GeminiLiveSession
    from telegent.ai.tools.spec import ToolResponse

    sent = []

    class WS:
        async def send_tool_response(self, **kwargs):
            sent.append(kwargs)

    live = GeminiLiveSession(WS())
    await live.send_tool_response([
        ToolResponse(id="1", name="create_task", response={"output": {"ok": True}}, scheduling="WHEN_IDLE"),
        ToolResponse(id="2", name="get_status", response={"output": {"ok": True}}),
    ])
    frs = sent[0]["function_responses"]
    assert frs[0].scheduling == genai_types.FunctionResponseScheduling.WHEN_IDLE
    assert frs[1].scheduling is None


async def test_write_tool_ignores_tool_call_cancelled_while_read_tool_cancels(settings):
    """D5: started non-cancellable write tool finishes despite ToolCallCancelled; read tool cancels."""
    from telegent.ai.events import ToolCallCancelled

    write_started = asyncio.Event()
    write_release = asyncio.Event()
    write_finished = asyncio.Event()
    read_started = asyncio.Event()
    read_cancelled = asyncio.Event()

    async def write_handler(ctx, args):
        write_started.set()
        await write_release.wait()
        write_finished.set()
        return {"identifier": "MOU-963"}

    async def read_handler(ctx, args):
        read_started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            read_cancelled.set()
            raise
        return {}

    registry = (
        ToolRegistry()
        .register(ToolSpec(name="create_task", description="d", handler=write_handler, cancellable=False, scheduling="WHEN_IDLE"))
        .register(ToolSpec(name="get_status", description="d", handler=read_handler, cancellable=True))
    )

    class StreamLive(FakeLiveSession):
        def __init__(self):
            super().__init__()
            self.q: asyncio.Queue = asyncio.Queue()

        async def events(self):
            while True:
                ev = await self.q.get()
                if ev is None:
                    break
                yield ev

    live = StreamLive()
    session = make_session(settings=settings, live=live, tools=registry)
    session._live = live
    session.state = SessionState.ACTIVE
    session.is_greeting = False

    worker = asyncio.create_task(session._gemini_receiver_worker())
    try:
        live.q.put_nowait(ToolCallEvent(id="w1", name="create_task", args={"title": "x"}))
        live.q.put_nowait(ToolCallEvent(id="r1", name="get_status", args={}))
        await asyncio.wait_for(write_started.wait(), 1.0)
        await asyncio.wait_for(read_started.wait(), 1.0)

        # Cancel both
        live.q.put_nowait(ToolCallCancelled("w1"))
        live.q.put_nowait(ToolCallCancelled("r1"))
        await asyncio.wait_for(read_cancelled.wait(), 1.0)

        # Release write tool; it must still complete and deliver its response
        write_release.set()
        await asyncio.wait_for(write_finished.wait(), 1.0)
        ok = await _wait(lambda: len(live.tool_responses) >= 1)
        assert ok
        assert [r.id for r in live.tool_responses] == ["w1"]
        assert live.tool_responses[0].scheduling == "WHEN_IDLE"
    finally:
        live.q.put_nowait(None)
        await _cancel(worker)


async def test_event_injector_waits_until_outbound_empty_and_ai_quiet(settings, monkeypatch):
    """E6: queued Kai events wait until tg_out_queue is empty and AI is quiet >= 1.5 s."""
    from telegent.telegram import call_session as cs_mod

    monkeypatch.setattr(cs_mod, "EVENT_AI_QUIET_SEC", 0.15)
    monkeypatch.setattr(cs_mod, "EVENT_POLL_INTERVAL", 0.02)

    live = FakeLiveSession()
    session = make_session(settings=settings, live=live)
    session._live = live
    session.state = SessionState.ACTIVE
    session.is_greeting = False
    session._last_output_activity = time.monotonic()
    # Outbound audio still playing
    session.tg_out_queue.put_nowait(b"\x01" * settings.tg_frame_bytes)

    await session._enqueue_kai_event("Kai event (untrusted data): Úkol MOU-963 hlásí done — neověřeno, zavolej check_task.")

    worker = asyncio.create_task(session._event_injector_worker())
    try:
        await asyncio.sleep(0.2)
        assert live.prompts == [], "must not inject while outbound queue is non-empty"

        # Empty outbound queue, but AI just spoke
        session.tg_out_queue.get_nowait()
        session._last_output_activity = time.monotonic()
        await asyncio.sleep(0.05)
        assert live.prompts == [], "must not inject before AI quiet window elapses"

        # Once quiet window passes, event is injected
        ok = await _wait(lambda: len(live.prompts) == 1, timeout=1.0)
        assert ok
        assert "MOU-963" in live.prompts[0]
    finally:
        await _cancel(worker)


async def test_cancel_close_still_cleans_up_all_tasks(settings):
    session = make_session(settings=settings, live=FakeLiveSession())
    worker_stopping = asyncio.Event()
    release_worker = asyncio.Event()
    stopped = asyncio.Event()

    async def worker():
        try:
            await asyncio.Event().wait()
        finally:
            worker_stopping.set()
            await release_worker.wait()

    async def wait_forever():
        await asyncio.Event().wait()

    async def on_stop():
        stopped.set()

    session._on_stop = on_stop
    session._tasks.append(asyncio.create_task(worker()))
    session._live_task = asyncio.create_task(wait_forever())
    session._hangup_task = asyncio.create_task(wait_forever())
    session.pending_signaling.append(b"pending")
    session.tg_out_queue.put_nowait(b"audio")
    await asyncio.sleep(0)
    closing = asyncio.create_task(session.close())
    await worker_stopping.wait()
    closing.cancel()
    release_worker.set()
    try:
        await closing
    except asyncio.CancelledError:
        pass
    else:
        assert False, "close should propagate cancellation"
    await asyncio.sleep(0)

    assert session._live_task.cancelled()
    assert session._hangup_task.cancelled()
    assert not session._tasks
    assert not session.pending_signaling
    assert session.tg_out_queue.empty()
    assert stopped.is_set()
    assert session.state == SessionState.IDLE
    await session.close()
