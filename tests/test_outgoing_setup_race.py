"""A raw PhoneCall update starts media setup; the setup deadline then closes the session mid-setup.
No native media call may START after the session began closing."""
import asyncio
from types import SimpleNamespace as NS

from pyrogram.raw import functions, types

from test_outgoing import setup_app, start_dial
from test_outgoing_deadlines import accept, patch_invoke


def block_in(app, method_name):
    """Make ntg.<method_name> signal entry, then wait for release. Returns (entered, release)."""
    entered, release = asyncio.Event(), asyncio.Event()
    inner = getattr(app.ntg, method_name)
    calls = []

    async def blocking(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            entered.set()
            await release.wait()
        return await inner(*args, **kwargs)

    setattr(app.ntg, method_name, blocking)
    return entered, release


def raw_update_during_confirm(app, established, tasks):
    async def confirm(query, original, **kw):
        # Telegram delivers the same PhoneCall as a raw update before ConfirmCall returns.
        tasks.append(asyncio.create_task(app._handle_call_established(established)))
        await entered.wait()
        return await original(query, **kw)
    return confirm


async def run_race(monkeypatch, blocked_method):
    app, live, invoked, established = setup_app(monkeypatch, kai_call_ring_timeout=5, kai_call_setup_timeout=0.05)
    global entered
    mocks = {n: getattr(app.ntg, n) for n in ('connect_p2p', 'set_stream_sources')}
    entered, release = block_in(app, blocked_method)
    tasks = []
    patch_invoke(app, functions.phone.ConfirmCall, raw_update_during_confirm(app, established, tasks))
    dial, session = await start_dial(app)
    await accept(app, established)
    result = await asyncio.wait_for(dial, 2)
    # cleanup finished: native stop recorded, session unregistered
    app.ntg.stop.assert_awaited_once()
    assert not app.sessions
    stops_before = app.ntg.stop.await_count
    release.set()
    await asyncio.wait_for(tasks[0], 2)  # raw-update handler finishes without raising
    assert app.ntg.stop.await_count == stops_before
    return app, live, session, result, mocks


async def test_late_connect_p2p_does_not_start_stream_sources(monkeypatch):
    app, live, session, result, mocks = await run_race(monkeypatch, 'connect_p2p')
    assert result == 'failed'
    mocks['set_stream_sources'].assert_not_awaited()
    assert not live.greetings


async def test_late_first_stream_source_does_not_start_second(monkeypatch):
    app, live, session, result, mocks = await run_race(monkeypatch, 'set_stream_sources')
    assert result == 'failed'
    assert mocks['set_stream_sources'].await_count == 1
    assert not live.greetings


async def test_normal_raw_update_path_still_answers(monkeypatch):
    app, live, invoked, established = setup_app(monkeypatch, kai_call_ring_timeout=5, kai_call_setup_timeout=5)
    dial, session = await start_dial(app)
    await accept(app, established)
    assert await asyncio.wait_for(dial, 2) == 'answered'
    assert app.ntg.set_stream_sources.await_count == 2
    await session.close()


async def test_late_connect_p2p_error_after_close_does_not_discard_again(monkeypatch):
    app, live, invoked, established = setup_app(monkeypatch, kai_call_ring_timeout=5, kai_call_setup_timeout=0.05)
    entered_, release = asyncio.Event(), asyncio.Event()

    async def failing(*_a, **_k):
        entered_.set()
        await release.wait()
        raise RuntimeError('late')

    app.ntg.connect_p2p = failing
    tasks = []

    async def confirm(query, original, **kw):
        tasks.append(asyncio.create_task(app._handle_call_established(established)))
        await entered_.wait()
        return await original(query, **kw)

    patch_invoke(app, functions.phone.ConfirmCall, confirm)
    dial, _ = await start_dial(app)
    await accept(app, established)
    assert await asyncio.wait_for(dial, 2) == 'failed'
    discards_before = sum(isinstance(q, functions.phone.DiscardCall) for q in invoked)
    release.set()
    await asyncio.wait_for(tasks[0], 2)
    assert sum(isinstance(q, functions.phone.DiscardCall) for q in invoked) == discards_before
    assert app.ntg.stop.await_count == 1


async def test_pending_requestcall_does_not_delay_another_users_incoming_call(monkeypatch):
    """Only an unknown call id may belong to the pending RequestCall. A known incoming call must not wait for it."""
    app, _, _, established = setup_app(monkeypatch, kai_call_ring_timeout=5)
    app.settings.allowed_user_ids = '7,8'
    requested, release = asyncio.Event(), asyncio.Event()

    async def slow(query, original, **kw):
        requested.set()
        await release.wait()
        return await original(query, **kw)

    patch_invoke(app, functions.phone.RequestCall, slow)
    dial = asyncio.create_task(app._call_outgoing('x'))
    await asyncio.wait_for(requested.wait(), 2)

    await app._handle_call_requested(NS(id=20, admin_id=8, access_hash=1, g_a_hash=b'h',
                                        protocol=established.protocol))
    await asyncio.wait_for(app._handle_call_established(NS(**{**vars(established), 'id': 20})), 1)
    assert app.ntg.set_stream_sources.await_count == 2
    await asyncio.wait_for(app._handle_call_discarded(types.PhoneCallDiscarded(
        id=20, reason=types.PhoneCallDiscardReasonHangup())), 1)
    assert 8 not in app.sessions

    # The callee's busy signal arrives before RequestCall returns its id: this one still waits.
    early = asyncio.create_task(app._handle_call_discarded(types.PhoneCallDiscarded(
        id=10, reason=types.PhoneCallDiscardReasonBusy())))
    await asyncio.sleep(0.01)
    assert not early.done()
    release.set()
    assert await asyncio.wait_for(dial, 2) == 'busy'
    await asyncio.wait_for(early, 2)
