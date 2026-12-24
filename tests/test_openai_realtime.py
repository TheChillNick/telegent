import asyncio
import base64
import json
import logging
import time
from contextlib import asynccontextmanager, nullcontext

import httpx
import pytest

from telegent.app import TelegentApp
from telegent.ai.events import AudioOut, Interrupted, ToolCallEvent, TurnComplete
from telegent.ai.tools.spec import ToolResponse
from telegent.config import Settings


def settings(**overrides):
    return Settings(telegram_api_id=1, telegram_api_hash="test", gemini_api_key="test", **overrides)


def test_select_engine_env_override_and_persistent_alternate(tmp_path, monkeypatch):
    from telegent.ai.engine import select_engine

    monkeypatch.delenv("VOICE_ENGINE", raising=False)
    assert select_engine(settings(session_dir=str(tmp_path))) == "gemini"
    monkeypatch.setenv("VOICE_ENGINE", "openai")
    config = settings(session_dir=str(tmp_path))
    assert select_engine(config) == "openai"
    override = tmp_path / "voice-engine"
    override.write_text("gemini\n")
    assert select_engine(config) == "gemini"
    override.write_text("unrecognized")
    assert select_engine(config) == "openai"
    override.write_text("alternate")
    assert select_engine(config) == "gemini"
    assert select_engine(settings(session_dir=str(tmp_path))) == "openai"
    assert select_engine(config) == "gemini"


def test_realtime_tools_match_the_live_registry():
    app = TelegentApp(settings(kai_api_base="http://localhost/api"))
    declarations = app.tools.realtime_declarations()
    assert {tool["name"] for tool in declarations} == set(app.tools.specs)
    for tool in declarations:
        spec = app.tools.specs[tool["name"]]
        assert tool == {"type": "function", "name": spec.name,
                        "description": spec.description, "parameters": spec.parameters_json_schema}


class FakeSocket:
    def __init__(self, events):
        self.events = iter(events)
        self.sent = []

    async def send(self, raw):
        self.sent.append(json.loads(raw))

    async def close(self):
        pass

    async def recv(self):
        return json.dumps(next(self.events))

    async def __aiter__(self):
        for event in self.events:
            yield json.dumps(event)


class FakeMeter:
    def __init__(self):
        self.reports = []

    def report(self, response_id, usage):
        self.reports.append((response_id, usage))


async def test_realtime_events_audio_barge_in_usage_tool_and_error(caplog):
    from telegent.ai.openai_realtime import OpenAIRealtimeSession, RealtimeError

    audio = b"\x01\x00" * 480
    usage = {"input_tokens": 10, "output_tokens": 20}
    socket = FakeSocket([
        {"type": "response.created", "response": {"id": "resp_1"}},
        {"type": "response.output_audio.delta", "item_id": "item_1", "response_id": "resp_1",
         "content_index": 0, "delta": base64.b64encode(audio).decode()},
        {"type": "input_audio_buffer.speech_started"},
        {"type": "response.output_audio.delta", "item_id": "item_1", "response_id": "resp_1",
         "content_index": 0, "delta": base64.b64encode(audio).decode()},
        {"type": "response.done", "response": {"id": "resp_1", "status": "cancelled", "usage": usage}},
        {"type": "input_audio_buffer.speech_stopped"},
        {"type": "response.created", "response": {"id": "resp_2"}},
        {"type": "response.done", "response": {"id": "resp_2", "status": "completed", "usage": usage, "output": [
            {"type": "function_call", "status": "completed", "call_id": "call_1", "name": "check_task",
             "arguments": '{"identifier":"MOU-1"}'}]}},
        {"type": "error", "error": {"message": "opaque-private-upstream-message"}},
    ])
    meter = FakeMeter()
    live = OpenAIRealtimeSession(socket, meter)
    await live.send_audio(audio)
    assert base64.b64decode(socket.sent.pop()["audio"]) == audio
    events = live.events()
    event = await anext(events)
    assert isinstance(event, AudioOut)
    assert event.pcm24k == audio
    event.playback.played_bytes = 480
    assert isinstance(await anext(events), Interrupted)
    assert isinstance(await anext(events), TurnComplete)
    assert socket.sent.pop() == {"type": "conversation.item.truncate", "item_id": "item_1",
                                 "content_index": 0, "audio_end_ms": 10}
    assert isinstance(await anext(events), TurnComplete)
    assert await anext(events) == ToolCallEvent("call_1", "check_task", {"identifier": "MOU-1"})
    await live.send_tool_response([ToolResponse("call_1", "check_task", {"output": 1})])
    assert socket.sent == [
        {"type": "conversation.item.create", "item": {"type": "function_call_output",
                                                      "call_id": "call_1", "output": '{"output": 1}'}},
        {"type": "response.create"},
    ]
    assert meter.reports == [("resp_1", usage), ("resp_2", usage)]
    with pytest.raises(RealtimeError, match="OpenAI Realtime server error") as caught:
        await anext(events)
    assert "opaque-private-upstream-message" not in str(caught.value) + caplog.text


async def test_factory_uses_only_ephemeral_secret_and_reports_usage_asynchronously(monkeypatch):
    from telegent.ai import openai_realtime as realtime

    requests = []
    model = "gpt-realtime-2.1"
    socket = FakeSocket([
        {"type": "session.created"},
        {"type": "session.updated", "session": {"model": model, "audio": {"output": {"voice": "cedar"}}}},
        {"type": "response.done", "response": {"id": "resp_1", "status": "completed",
                                               "usage": {"input_tokens": 1, "output_tokens": 2}}},
    ])

    def handle(request):
        requests.append((request, json.loads(request.content)))
        if request.url.path.endswith("client_secrets"):
            return httpx.Response(200, json={"value": "ek_test", "session_id": "meter-session",
                                              "expires_at": int(time.time()) + 30,
                                              "model": model, "voice": "cedar"})
        return httpx.Response(200, json={"continue": True})

    client = httpx.AsyncClient
    monkeypatch.setattr(realtime.httpx, "AsyncClient",
                        lambda **kwargs: client(transport=httpx.MockTransport(handle), **kwargs))

    @asynccontextmanager
    async def connect(url, *, subprotocols, **_kwargs):
        assert url == f"wss://api.openai.com/v1/realtime?model={model}"
        assert subprotocols == ["realtime", "openai-insecure-api-key.ek_test"]
        yield socket

    monkeypatch.setattr(realtime, "connect", connect)
    config = settings(kai_api_base="http://127.0.0.1:8452/api",
                      kai_api_token="test-voice-token", openai_realtime_model=model)
    app = TelegentApp(config)
    async with realtime.openai_realtime_factory(config, app.tools, logging.getLogger("test"))() as live:
        await live.send_greeting("Kai, poslouchám.")
        assert [type(event) async for event in live.events()] == [TurnComplete]
    assert socket.sent[0] == {"type": "session.update", "session": {
        "type": "realtime", "tools": app.tools.realtime_declarations()}}
    assert "GPT verze" in socket.sent[1]["item"]["content"][0]["text"]
    assert [request.url.path for request, _ in requests] == [
        "/api/realtime/client_secrets", "/api/realtime/usage", "/api/realtime/finish",
    ]
    assert all(request.headers["Authorization"] == "Bearer test-voice-token" for request, _ in requests)
    assert requests[1][1] == {"session_id": "meter-session", "response_id": "resp_1",
                              "usage": {"input_tokens": 1, "output_tokens": 2}}
    assert requests[2][1]["connected"] is True


async def test_mint_has_a_total_deadline(monkeypatch):
    from telegent.ai import openai_realtime as realtime

    async def no_response(_request):
        await asyncio.Event().wait()

    monkeypatch.setattr(realtime, "MINT_TIMEOUT", 0.01)
    async with httpx.AsyncClient(transport=httpx.MockTransport(no_response)) as http:
        meter = realtime.RealtimeMeter(http, "http://127.0.0.1/api", logging.getLogger("test"))
        with pytest.raises(realtime.RealtimeError, match="mint refused or unavailable"):
            await asyncio.wait_for(meter.mint(), 1)


async def test_call_session_uses_24khz_input_and_drops_an_interrupted_playback_frame():
    from telegent.ai.openai_realtime import OpenAIRealtimeSession, Playback, RealtimeAudio
    from telegent.ai.tools.registry import ToolRegistry
    from telegent.telegram.call_session import CallSession, SessionState

    frames = []

    class Sink:
        async def send_frame(self, frame):
            frames.append(frame)

    live = OpenAIRealtimeSession(FakeSocket([]), FakeMeter())
    call = CallSession(user_id=1, call_id=2, access_hash=3, sink=Sink(),
                       live_factory=lambda: nullcontext(live), tools=ToolRegistry(), settings=settings(),
                       logger=logging.getLogger("test"))
    call._live = live
    call.set_state(SessionState.ACTIVE)
    call.handle_incoming_telegram_pcm(b"\x01\x00" * 960)
    assert call.gemini_in_queue.get_nowait() == b"\x01\x00" * 480

    playback = Playback("item_1", 0, generated_bytes=960)
    await call._enqueue_realtime_audio(RealtimeAudio(b"\x01\x00" * 480, playback))
    await call._send_realtime_frame(call.tg_out_queue.get_nowait())
    assert playback.played_bytes == 480
    held = call.tg_out_queue.get_nowait()
    playback.interrupted = True
    await call._send_realtime_frame(held)
    assert playback.played_bytes == 480
    assert frames == [b"\x01\x00" * 480, bytes(960)]


@pytest.mark.parametrize("engine", ["gemini", "openai"])
async def test_gemini_default_and_failed_openai_follow_existing_factory(tmp_path, monkeypatch, caplog, engine):
    import telegent.app as app_module

    calls = []

    @asynccontextmanager
    async def gemini(*_args):
        calls.append("gemini")
        yield "gemini session"

    @asynccontextmanager
    async def openai(*_args):
        calls.append("openai")
        raise TimeoutError("private-mint-body")
        yield

    app = TelegentApp(settings(session_dir=str(tmp_path), voice_engine=engine))
    monkeypatch.setattr(app, "_live_factory", lambda *_args: gemini)
    monkeypatch.setattr(app_module, "openai_realtime_factory", lambda *_args: openai)
    async with app._incoming_live_factory(1, logging.getLogger("test"))() as live:
        assert live == "gemini session"
    assert calls == (["gemini"] if engine == "gemini" else ["openai", "gemini"])
    assert "private-mint-body" not in caplog.text
    assert caplog.text.count("using Gemini") == (engine == "openai")


def _realtime_call(live, **overrides):
    from telegent.ai.tools.registry import ToolRegistry
    from telegent.telegram.call_session import CallSession, SessionState

    class Sink:
        async def send_frame(self, _frame):
            pass

    call = CallSession(user_id=1, call_id=2, access_hash=3, sink=Sink(),
                       live_factory=lambda: nullcontext(live), tools=ToolRegistry(),
                       settings=settings(**overrides), logger=logging.getLogger("test"))
    call._live = live
    call.set_state(SessionState.ACTIVE)
    call.is_greeting = False
    return call


TOOL_OUTPUT_CREATE = {"type": "conversation.item.create", "item": {
    "type": "function_call_output", "call_id": "call_1", "output": '{"output": 1}'}}
TOOL_OUTPUT_ADDED = {"type": "conversation.item.added", "item": {
    "type": "function_call_output", "call_id": "call_1", "output": '{"output": 1}'}}
CALLER_AUDIO_ADDED = {"type": "conversation.item.added", "item": {
    "type": "message", "role": "user", "content": [{"type": "input_audio"}]}}


async def test_vad_turn_consumes_a_tool_reply_deferred_while_the_caller_spoke():
    from telegent.ai.openai_realtime import OpenAIRealtimeSession

    usage = {"input_tokens": 1, "output_tokens": 2}
    socket = FakeSocket([
        {"type": "input_audio_buffer.speech_started"},
        TOOL_OUTPUT_ADDED,
        {"type": "input_audio_buffer.speech_stopped"},
        CALLER_AUDIO_ADDED,
        {"type": "response.created", "response": {"id": "resp_vad"}},
        {"type": "response.done", "response": {"id": "resp_vad", "status": "completed", "usage": usage}},
    ])
    live = OpenAIRealtimeSession(socket, FakeMeter())
    live._tools_pending.add("call_1")
    events = live.events()
    assert isinstance(await anext(events), Interrupted)
    await live.send_tool_response([ToolResponse("call_1", "check_task", {"output": 1})])
    assert [type(event) async for event in events] == [TurnComplete]
    # The VAD turn already answered the tool output: no second, unprompted answer.
    assert socket.sent == [TOOL_OUTPUT_CREATE]


async def test_deferred_tool_reply_still_sent_when_vad_turn_started_before_the_output_landed():
    from telegent.ai.openai_realtime import OpenAIRealtimeSession

    usage = {"input_tokens": 1, "output_tokens": 2}
    socket = FakeSocket([
        {"type": "input_audio_buffer.speech_started"},
        {"type": "input_audio_buffer.speech_stopped"},
        CALLER_AUDIO_ADDED,
        {"type": "response.created", "response": {"id": "resp_vad"}},
        TOOL_OUTPUT_ADDED,
        {"type": "response.done", "response": {"id": "resp_vad", "status": "completed", "usage": usage}},
    ])
    live = OpenAIRealtimeSession(socket, FakeMeter())
    live._tools_pending.add("call_1")
    events = live.events()
    assert isinstance(await anext(events), Interrupted)
    await live.send_tool_response([ToolResponse("call_1", "check_task", {"output": 1})])
    assert [type(event) async for event in events] == [TurnComplete]
    assert socket.sent == [TOOL_OUTPUT_CREATE, {"type": "response.create"}]


async def test_budget_stop_cancels_the_turn_and_hangs_up_without_draining():
    from telegent.ai.openai_realtime import OpenAIRealtimeSession

    meter = FakeMeter()
    meter.budget_exhausted = asyncio.Event()
    socket = FakeSocket([])
    live = OpenAIRealtimeSession(socket, meter)
    live._active_response = "resp_1"
    call = _realtime_call(live)
    call.tg_out_queue.put_nowait(b"\x00" * 960)  # queued reply that would normally drain first
    hung_up = asyncio.Event()

    async def on_hangup():
        hung_up.set()

    call.on_hangup = on_hangup
    watcher = asyncio.create_task(call._enforce_max_duration())
    meter.budget_exhausted.set()
    # A draining hangup waits at least HANGUP_QUIET_SEC (0.5 s) and for the queue to empty.
    await asyncio.wait_for(hung_up.wait(), 0.4)
    await watcher
    assert call.tg_out_queue.empty()
    assert socket.sent == [{"type": "response.cancel", "response_id": "resp_1"}]
    await live.send_audio(b"\x01\x00" * 480)
    [event async for event in live._events({"type": "response.created", "response": {"id": "resp_vad"}})]
    assert socket.sent[1:] == [{"type": "response.cancel", "response_id": "resp_vad"}]
    await call.close()


async def test_idle_watchdog_treats_ongoing_realtime_speech_as_caller_activity(monkeypatch):
    from telegent.ai.openai_realtime import OpenAIRealtimeSession
    from telegent.telegram import call_session

    monkeypatch.setattr(call_session, "IDLE_CHECK_INTERVAL", 0.02)
    socket = FakeSocket([])
    live = OpenAIRealtimeSession(socket, FakeMeter())
    call = _realtime_call(live, idle_prompt_seconds=0.1, idle_hangup_seconds=0.1)
    call._last_caller_activity = call._last_output_activity = time.monotonic() - 100
    live._caller_speaking = True  # one long utterance: speech_started, no stop yet
    watchdog = asyncio.create_task(call._idle_watchdog())
    try:
        await asyncio.sleep(0.5)
        assert socket.sent == [] and not call._hangup_scheduled
        live._caller_speaking = False
        for _ in range(50):
            if socket.sent:
                break
            await asyncio.sleep(0.02)
        assert socket.sent[0]["item"]["content"][0]["text"] == call._settings.idle_prompt_instruction
    finally:
        watchdog.cancel()
        await asyncio.gather(watchdog, return_exceptions=True)


async def test_hanging_up_mid_reply_still_reports_the_final_usage():
    from telegent.ai.openai_realtime import OpenAIRealtimeSession
    from telegent.ai.tools.registry import ToolRegistry
    from telegent.telegram.call_session import CallSession, SessionState

    usage = {"input_tokens": 3, "output_tokens": 40}

    class SlowCancelSocket(FakeSocket):
        """The final response.done arrives 0.2 s after response.cancel, inside the 0.75 s window."""

        def __init__(self):
            super().__init__([])
            self.cancelled = asyncio.Event()

        async def send(self, raw):
            await super().send(raw)
            if json.loads(raw)["type"] == "response.cancel":
                self.cancelled.set()

        async def __aiter__(self):
            await self.cancelled.wait()
            await asyncio.sleep(0.2)
            yield json.dumps({"type": "response.done",
                              "response": {"id": "resp_1", "status": "cancelled", "usage": usage}})

    class Sink:
        async def send_frame(self, _frame):
            pass

    meter = FakeMeter()
    meter.budget_exhausted = asyncio.Event()
    live = OpenAIRealtimeSession(SlowCancelSocket(), meter)
    live._active_response = "resp_1"  # Kai is mid-reply when the call ends

    @asynccontextmanager
    async def factory():
        try:
            yield live
        finally:
            await live.close()

    call = CallSession(user_id=1, call_id=2, access_hash=3, sink=Sink(), live_factory=factory,
                       tools=ToolRegistry(), settings=settings(idle_enabled=False),
                       logger=logging.getLogger("test"))
    call.start()
    for _ in range(100):
        if call.state == SessionState.ACTIVE and len(call._tasks) >= 4:
            break
        await asyncio.sleep(0.01)
    await asyncio.wait_for(call.close(), 5)
    assert meter.reports == [("resp_1", usage)]
    assert call._live_task.done()


async def _feed(live, event):
    return [item async for item in live._events(event)]


async def test_reply_request_rejected_because_a_vad_turn_won_the_race_is_sent_again():
    from telegent.ai.openai_realtime import OpenAIRealtimeSession

    usage = {"input_tokens": 1, "output_tokens": 2}
    socket = FakeSocket([])
    live = OpenAIRealtimeSession(socket, FakeMeter())
    live._tools_pending.add("call_1")
    await _feed(live, {"type": "input_audio_buffer.speech_started"})
    await _feed(live, {"type": "input_audio_buffer.speech_stopped"})
    # The tool finishes before the VAD turn's response.created reaches us.
    await live.send_tool_response([ToolResponse("call_1", "check_task", {"output": 1})])
    assert socket.sent == [TOOL_OUTPUT_CREATE, {"type": "response.create"}]
    await _feed(live, {"type": "response.created", "response": {"id": "resp_vad"}})
    await _feed(live, TOOL_OUTPUT_ADDED)
    await _feed(live, {"type": "error", "error": {"code": "conversation_already_has_active_response"}})
    await _feed(live, {"type": "response.done", "response": {"id": "resp_vad", "status": "completed",
                                                             "usage": usage}})
    assert socket.sent[2:] == [{"type": "response.create"}]
    await _feed(live, {"type": "response.created", "response": {"id": "resp_tool"}})
    await _feed(live, {"type": "response.done", "response": {"id": "resp_tool", "status": "completed",
                                                             "usage": usage}})
    assert socket.sent[3:] == []


async def test_reply_requests_are_capped_when_the_input_echo_is_not_recognized():
    from telegent.ai.openai_realtime import MAX_REPLY_REQUESTS, OpenAIRealtimeSession

    usage = {"input_tokens": 1, "output_tokens": 2}
    socket = FakeSocket([])
    live = OpenAIRealtimeSession(socket, FakeMeter())
    await live.send_prompt("Ahoj")
    for index in range(4):
        await _feed(live, {"type": "response.created", "response": {"id": f"resp_{index}"}})
        await _feed(live, {"type": "response.done", "response": {"id": f"resp_{index}",
                                                                 "status": "completed", "usage": usage}})
    assert sum(event["type"] == "response.create" for event in socket.sent) == MAX_REPLY_REQUESTS


@pytest.mark.parametrize("first_echo", ["before the second tool finishes", "after the second tool finishes"])
async def test_second_tool_output_is_answered_when_a_vad_turn_covers_only_the_first(first_echo):
    from telegent.ai.openai_realtime import OpenAIRealtimeSession

    usage = {"input_tokens": 1, "output_tokens": 2}
    second_added = {**TOOL_OUTPUT_ADDED, "item": {**TOOL_OUTPUT_ADDED["item"], "call_id": "call_2"}}
    socket = FakeSocket([])
    live = OpenAIRealtimeSession(socket, FakeMeter())
    live._tools_pending.update(("call_1", "call_2"))
    await _feed(live, {"type": "input_audio_buffer.speech_started"})
    await live.send_tool_response([ToolResponse("call_1", "check_task", {"output": 1})])
    if first_echo.startswith("before"):
        await _feed(live, TOOL_OUTPUT_ADDED)
    await _feed(live, {"type": "input_audio_buffer.speech_stopped"})
    await live.send_tool_response([ToolResponse("call_2", "check_task", {"output": 2})])
    if first_echo.startswith("after"):
        await _feed(live, TOOL_OUTPUT_ADDED)
    socket.sent.clear()
    # The VAD turn started with only the first output in the conversation.
    await _feed(live, {"type": "response.created", "response": {"id": "resp_vad"}})
    await _feed(live, second_added)
    await _feed(live, {"type": "error", "error": {"code": "conversation_already_has_active_response"}})
    await _feed(live, {"type": "response.done", "response": {"id": "resp_vad", "status": "completed",
                                                             "usage": usage}})
    assert socket.sent == [{"type": "response.create"}]
    # That reply covers the second output: no third answer.
    await _feed(live, {"type": "response.created", "response": {"id": "resp_tool"}})
    await _feed(live, {"type": "response.done", "response": {"id": "resp_tool", "status": "completed",
                                                             "usage": usage}})
    assert socket.sent == [{"type": "response.create"}]


async def test_second_prompt_is_answered_when_a_vad_turn_covers_only_the_first():
    from telegent.ai.openai_realtime import OpenAIRealtimeSession

    usage = {"input_tokens": 1, "output_tokens": 2}
    socket = FakeSocket([])
    live = OpenAIRealtimeSession(socket, FakeMeter())
    await _feed(live, {"type": "input_audio_buffer.speech_started"})
    await live.send_prompt("First task event")
    await live.send_prompt("Second task event")
    first, second = (event["item"] for event in socket.sent)
    await _feed(live, {"type": "conversation.item.added", "item": first})
    socket.sent.clear()
    await _feed(live, {"type": "input_audio_buffer.speech_stopped"})
    # The VAD turn started with only the first prompt in the conversation.
    await _feed(live, {"type": "response.created", "response": {"id": "resp_vad"}})
    await _feed(live, {"type": "conversation.item.added", "item": second})
    await _feed(live, {"type": "response.done", "response": {"id": "resp_vad", "status": "completed",
                                                             "usage": usage}})
    assert socket.sent == [{"type": "response.create"}]
    await _feed(live, {"type": "response.created", "response": {"id": "resp_prompt"}})
    await _feed(live, {"type": "response.done", "response": {"id": "resp_prompt", "status": "completed",
                                                             "usage": usage}})
    assert socket.sent == [{"type": "response.create"}]


async def test_close_reports_usage_of_a_requested_response_whose_creation_was_not_read():
    from telegent.ai.openai_realtime import OpenAIRealtimeSession

    usage = {"input_tokens": 3, "output_tokens": 40}
    meter = FakeMeter()
    socket = FakeSocket([
        {"type": "response.created", "response": {"id": "resp_1"}},
        {"type": "response.done", "response": {"id": "resp_1", "status": "cancelled", "usage": usage}},
    ])
    live = OpenAIRealtimeSession(socket, meter)
    await live.send_prompt("Ahoj")
    socket.sent.clear()
    await live.close()
    assert socket.sent == [{"type": "response.cancel"}]  # no id yet: cancels the response in progress
    assert meter.reports == [("resp_1", usage)]


async def test_close_without_a_response_does_not_wait_for_usage():
    from telegent.ai.openai_realtime import OpenAIRealtimeSession

    socket = FakeSocket([{"type": "response.done", "response": {"id": "resp_1", "usage": {}}}])
    live = OpenAIRealtimeSession(socket, FakeMeter())
    await live.close()
    assert socket.sent == [] and live._meter.reports == []
