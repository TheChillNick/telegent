"""N12: in an outgoing call no write tool runs until the callee has spoken."""
import asyncio

from helpers import FakeLiveSession, make_session
from telegent.ai.events import TranscriptIn
from telegent.ai.tools.registry import ToolRegistry
from telegent.ai.tools.spec import ToolContext, ToolRequest, ToolSpec
from telegent.telegram.call_session import SessionState

REFUSAL = {"error": "Not yet: the callee has not spoken."}


def make_registry(calls):
    reg = ToolRegistry()

    async def write(ctx, args):
        calls.append(args)
        return {"ok": True}

    async def read(ctx, args):
        return {"ok": True}

    reg.register(ToolSpec("create_task", "w", write, cancellable=False))
    reg.register(ToolSpec("get_status", "r", read))
    return reg


async def test_outgoing_write_tool_refused_until_spoken():
    calls = []
    reg = make_registry(calls)
    spoke = False
    ctx = ToolContext(user_id=1, call_id=1, may_write=lambda: spoke)
    r = await reg.execute(ctx, ToolRequest("1", "create_task", {"title": "x"}))
    assert r.response == REFUSAL and calls == []
    assert "output" in (await reg.execute(ctx, ToolRequest("2", "get_status", {}))).response
    spoke = True
    assert "output" in (await reg.execute(ctx, ToolRequest("3", "create_task", {"title": "x"}))).response
    assert calls == [{"title": "x"}]


async def test_incoming_call_is_not_gated():
    calls = []
    reg = make_registry(calls)
    ctx = ToolContext(user_id=1, call_id=1)
    assert ctx.may_write is None
    r = await reg.execute(ctx, ToolRequest("1", "create_task", {"title": "x"}))
    assert "output" in r.response and calls == [{"title": "x"}]


class QueueLive(FakeLiveSession):
    def __init__(self):
        super().__init__()
        self.q = asyncio.Queue()

    async def events(self):
        while True:
            event = await self.q.get()
            if event is None:
                return
            yield event


async def feed(live, session, event):
    await live.q.put(event)
    await asyncio.sleep(0.01)


async def test_call_session_opens_the_gate_on_first_words(settings):
    live = QueueLive()
    session = make_session(settings=settings, live=live)
    session.outgoing = True
    session.state = SessionState.ACTIVE
    session._live = live
    seen = []
    reg = ToolRegistry()

    async def probe(ctx, args):
        seen.append(ctx.may_write)
        return {}

    reg.register(ToolSpec("probe", "p", probe))
    session._tools = reg
    await session._run_tool(ToolRequest("1", "probe", {}))
    gate = seen[0]
    assert gate is not None and gate() is False
    worker = asyncio.create_task(session._gemini_receiver_worker())
    await feed(live, session, TranscriptIn("  "))
    assert gate() is False
    await feed(live, session, TranscriptIn("ano"))
    assert gate() is True
    await live.q.put(None)
    await worker


async def test_incoming_session_has_no_gate(settings):
    session = make_session(settings=settings, live=FakeLiveSession())
    seen = []
    reg = ToolRegistry()

    async def probe(ctx, args):
        seen.append(ctx.may_write)
        return {}

    reg.register(ToolSpec("probe", "p", probe))
    session._tools = reg
    await session._run_tool(ToolRequest("1", "probe", {}))
    assert seen == [None]
