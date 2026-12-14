"""MOU-574: the app stop stays inside Docker's 10 s grace.

Item 1 (MOU-559 F1 = MOU-560 R2): a stop during the RequestCall itself hands the id to the late discard.
Item 3 (MOU-559 F2): an id that came in time gets its own DiscardCall wait, and every DiscardCall during
the stop is one try of at most STOP_DISCARD_TIMEOUT.
Item 5 (MOU-560 R5): a failing client stop logs the class only.
"""
import asyncio
import logging
from unittest.mock import AsyncMock

import pytest
from pyrogram.raw import functions, types

import telegent.app as app_module
from test_outgoing import setup_app, start_dial
from test_outgoing_deadlines import accept, discards, patch_invoke
from test_outgoing_gaps import slow_requestcall


SETUP_INTERRUPTED = (
    "Discard interrupted for user=7 by the setup deadline. "
    "Cleanup retries only if the session is still registered."
)


def warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


async def cancel_leftovers(app):
    leftover = list(app._late_discards)
    for task in leftover:  # what asyncio.run does at the end of the stop
        task.cancel()
    await asyncio.gather(*leftover, return_exceptions=True)


async def test_stop_during_the_requestcall_discards_the_late_id_as_missed(monkeypatch, caplog):
    """Default ring deadline (40 s): the stop itself interrupts the RequestCall; the id comes at 0.3 s."""
    app, live, invoked, _ = setup_app(monkeypatch)
    app.app.stop = AsyncMock()
    slow_requestcall(app, seconds=0.3)
    app._outbox_task = asyncio.create_task(app._call_outgoing('SECRET text'))
    await asyncio.sleep(0.1)  # RequestCall in flight, ring deadline far away
    caplog.set_level(logging.INFO)
    await asyncio.wait_for(app._shutdown(), 2)
    d = discards(invoked)
    assert len(d) == 1 and isinstance(d[0].reason, types.PhoneCallDiscardReasonMissed)
    assert not app._late_discards and not app.sessions
    app.app.stop.assert_awaited_once()
    assert warnings(caplog) == [] and 'SECRET' not in caplog.text


async def test_stop_during_a_slow_requestcall_waits_only_the_late_discard_bound(monkeypatch, caplog):
    """MOU-560 P1 F-slow: the stop no longer waits for the RequestCall RPC timeout (was 11.91 s with id at 12 s)."""
    monkeypatch.setattr(app_module, 'LATE_DISCARD_TIMEOUT', 0.2)
    app, live, invoked, _ = setup_app(monkeypatch)
    app.app.stop = AsyncMock()
    slow_requestcall(app, seconds=1.0)
    app._outbox_task = asyncio.create_task(app._call_outgoing('x'))
    await asyncio.sleep(0.1)
    caplog.set_level(logging.INFO)
    loop = asyncio.get_running_loop()
    started = loop.time()
    await asyncio.wait_for(app._shutdown(), 2)
    assert loop.time() - started < 0.6  # the 0.2 s bound, not the 1 s RPC
    assert not discards(invoked)
    app.app.stop.assert_awaited_once()
    assert warnings(caplog) == [
        'Ring discard not sent for 1 call(s): no RequestCall id within 0 s of the stop; '
        'the phone may ring until Telegram ends the call.']
    await cancel_leftovers(app)


async def test_stop_before_the_requestcall_keeps_the_old_path(monkeypatch):
    """A stop while the phone already rings (id known) still sends one Disconnect from _call_outgoing."""
    app, live, invoked, _ = setup_app(monkeypatch)
    app.app.stop = AsyncMock()
    app._outbox_task = asyncio.create_task(app._call_outgoing('x'))
    for _ in range(100):
        session = app.sessions.get(7)
        if session and session.call_id == 10:
            break
        await asyncio.sleep(0.01)
    await asyncio.wait_for(app._shutdown(), 2)
    d = discards(invoked)
    assert len(d) == 1 and isinstance(d[0].reason, types.PhoneCallDiscardReasonDisconnect)
    assert not app._late_discards


async def test_ring_deadline_cancel_without_stop_waits_for_the_id(monkeypatch):
    """The new early hand-off needs the stop: a ring-deadline cancel still waits for the id (MOU-429 R5 path)."""
    app, live, invoked, _ = setup_app(monkeypatch, kai_call_ring_timeout=0.05)
    slow_requestcall(app, seconds=0.2)
    result = await asyncio.wait_for(app._call_outgoing('x'), 2)
    assert result == 'no-answer'
    d = discards(invoked)
    assert len(d) == 1 and isinstance(d[0].reason, types.PhoneCallDiscardReasonMissed)
    assert not app._late_discards


async def test_discard_rpc_after_a_late_id_gets_its_own_wait(monkeypatch, caplog):
    """MOU-559 F2: id at 0.15 s of a 0.2 s id bound, DiscardCall takes 0.2 s: it is not cut at the id bound."""
    monkeypatch.setattr(app_module, 'LATE_DISCARD_TIMEOUT', 0.2)
    monkeypatch.setattr(app_module, 'STOP_DISCARD_TIMEOUT', 0.5)
    app, live, invoked, _ = setup_app(monkeypatch)
    order = []

    async def slow_discard(query, original, **kw):
        await asyncio.sleep(0.2)
        order.append('discard-done')
        return await original(query, **kw)

    async def client_stop():
        order.append('client-stop')

    app.app.stop = client_stop
    slow_requestcall(app, seconds=0.25)  # id 0.15 s after the stop below
    patch_invoke(app, functions.phone.DiscardCall, slow_discard)
    app._outbox_task = asyncio.create_task(app._call_outgoing('x'))
    await asyncio.sleep(0.1)
    caplog.set_level(logging.INFO)
    await asyncio.wait_for(app._shutdown(), 2)
    assert order == ['discard-done', 'client-stop'], order
    assert warnings(caplog) == []
    assert not app._late_discards


async def test_hanging_discard_rpc_is_bounded_and_logged(monkeypatch, caplog):
    """MOU-559 F2: the DiscardCall wait is bounded too; the whole late path is at most id bound + RPC bound."""
    monkeypatch.setattr(app_module, 'LATE_DISCARD_TIMEOUT', 0.2)
    monkeypatch.setattr(app_module, 'STOP_DISCARD_TIMEOUT', 0.2)
    app, live, invoked, _ = setup_app(monkeypatch)
    app.app.stop = AsyncMock()
    never = asyncio.Event()

    async def hanging_discard(query, original, **kw):
        await never.wait()

    slow_requestcall(app, seconds=0.15)
    patch_invoke(app, functions.phone.DiscardCall, hanging_discard)
    app._outbox_task = asyncio.create_task(app._call_outgoing('SECRET text'))
    await asyncio.sleep(0.1)
    caplog.set_level(logging.INFO)
    loop = asyncio.get_running_loop()
    started = loop.time()
    await asyncio.wait_for(app._shutdown(), 2)
    elapsed = loop.time() - started
    assert 0.15 < elapsed < 0.6, elapsed  # id at ~0.05 s, then the 0.2 s RPC bound; never the id bound + more
    # MOU-621 F2: one line on every Python (3.10 used to log the fallback line, 3.13 only the discard's own line)
    assert warnings(caplog) == ['Discard failed for user=7: TimeoutError; the phone may ring until Telegram ends the call.']
    assert 'SECRET' not in caplog.text
    app.app.stop.assert_awaited_once()
    await cancel_leftovers(app)


async def test_failing_client_stop_logs_the_class_only(monkeypatch, caplog):
    """MOU-560 R5: app.py client-stop line uses error_label, never the exception text."""
    app, live, invoked, _ = setup_app(monkeypatch)
    app.app.stop = AsyncMock(side_effect=ConnectionError('SECRET peer 7 text'))
    caplog.set_level(logging.INFO)
    await app._shutdown()
    assert warnings(caplog) == ['Gagal menutup klien Telegram: ConnectionError']
    assert 'SECRET' not in caplog.text


async def test_discard_during_the_stop_is_one_bounded_try(monkeypatch):
    """Stop while the phone rings: the Disconnect DiscardCall uses retries=0, timeout=STOP_DISCARD_TIMEOUT."""
    app, live, invoked, _ = setup_app(monkeypatch)
    app.app.stop = AsyncMock()
    kwargs = []

    async def record(query, original, **kw):
        kwargs.append(kw)
        return await original(query, **kw)

    patch_invoke(app, functions.phone.DiscardCall, record)
    app._outbox_task = asyncio.create_task(app._call_outgoing('x'))
    for _ in range(100):
        session = app.sessions.get(7)
        if session and session.call_id == 10:
            break
        await asyncio.sleep(0.01)
    await asyncio.wait_for(app._shutdown(), 2)
    assert kwargs == [{'retries': 0, 'timeout': app_module.STOP_DISCARD_TIMEOUT, 'sleep_threshold': 0}]
    assert app_module.STOP_DISCARD_TIMEOUT == 2.0


async def test_discard_outside_the_stop_keeps_pyrogram_defaults(monkeypatch):
    """An incoming reject (no stop) keeps Pyrogram's retries and timeout."""
    app, live, invoked, _ = setup_app(monkeypatch)
    kwargs = []

    async def record(query, original, **kw):
        kwargs.append(kw)
        return await original(query, **kw)

    patch_invoke(app, functions.phone.DiscardCall, record)
    await app._discard_call(types.PhoneCallRequested(id=5, access_hash=6, date=0, admin_id=9, participant_id=7,
                                                     g_a_hash=b'', protocol=None), types.PhoneCallDiscardReasonBusy(), 9)
    assert kwargs == [{}]


async def test_stop_while_ringing_bounds_invoke_before_send(monkeypatch, caplog):
    monkeypatch.setattr(app_module, 'STOP_DISCARD_TIMEOUT', 0.2)
    app, _, _, _ = setup_app(monkeypatch)
    app.app.stop = AsyncMock()
    async def hang(query, original, **kw):
        await asyncio.Event().wait()
    patch_invoke(app, functions.phone.DiscardCall, hang)
    app._outbox_task = asyncio.create_task(app._call_outgoing('x'))
    while not (app.sessions.get(7) and app.sessions[7].call_id == 10):
        await asyncio.sleep(0.01)
    start = asyncio.get_running_loop().time()
    await asyncio.wait_for(app._shutdown(), 1)
    assert asyncio.get_running_loop().time() - start <= 0.3
    assert 'Discard failed for user=7: TimeoutError' in caplog.text


async def test_stop_floodwait_does_not_sleep_or_retry(monkeypatch, caplog):
    from pyrogram.session import Session
    from pyrogram.errors import FloodWait
    from types import SimpleNamespace
    monkeypatch.setattr(app_module, 'STOP_DISCARD_TIMEOUT', 0.2)
    app, _, _, _ = setup_app(monkeypatch)
    app.app.stop = AsyncMock()
    sends = []
    async def send(query, timeout):
        sends.append(query)
        raise FloodWait(value=1)
    stub = SimpleNamespace(is_started=asyncio.Event(), WAIT_TIMEOUT=0.01, send=send, client=SimpleNamespace(name='test'))
    async def invoke(query, original, **kw):
        return await Session.invoke(stub, query, **kw)
    patch_invoke(app, functions.phone.DiscardCall, invoke)
    app._outbox_task = asyncio.create_task(app._call_outgoing('x'))
    while not (app.sessions.get(7) and app.sessions[7].call_id == 10):
        await asyncio.sleep(0.01)
    start = asyncio.get_running_loop().time()
    await asyncio.wait_for(app._shutdown(), 1)
    assert asyncio.get_running_loop().time() - start <= 0.3
    assert len(sends) == 1
    assert 'Discard failed for user=7: FloodWait' in caplog.text


async def test_discard_outside_stop_has_no_outer_deadline(monkeypatch):
    monkeypatch.setattr(app_module, 'STOP_DISCARD_TIMEOUT', 0.05)
    app, _, _, _ = setup_app(monkeypatch)
    completed = []
    async def slow(query, original, **kw):
        await asyncio.sleep(0.1)
        completed.append(True)
        return await original(query, **kw)
    patch_invoke(app, functions.phone.DiscardCall, slow)
    await app._discard_call(types.PhoneCallRequested(id=5, access_hash=6, date=0, admin_id=9, participant_id=7,
                                                     g_a_hash=b'', protocol=None), types.PhoneCallDiscardReasonBusy(), 9)
    assert completed == [True]


async def test_late_discard_fallback_wait_is_bounded_and_warns(monkeypatch, caplog):
    monkeypatch.setattr(app_module, 'STOP_DISCARD_TIMEOUT', 0.1)
    app, _, _, _ = setup_app(monkeypatch)
    request = asyncio.get_running_loop().create_future()
    request.set_result(None)
    task = asyncio.create_task(asyncio.Event().wait())
    app._late_discards[task] = request
    start = asyncio.get_running_loop().time()
    await asyncio.wait_for(app._finish_late_discards(), 0.5)
    assert asyncio.get_running_loop().time() - start <= 0.3  # STOP_DISCARD_TIMEOUT + DISCARD_GIVE_UP_MARGIN
    assert 'Ring discard not confirmed for 1 call(s)' in caplog.text
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def test_stop_time_discard_timeout_cancels_the_invoke(monkeypatch):
    """MOU-621 F3: the stop-time deadline cancels the DiscardCall invoke itself (no shielded leftover)."""
    monkeypatch.setattr(app_module, 'STOP_DISCARD_TIMEOUT', 0.05)
    app, _, _, _ = setup_app(monkeypatch)
    app._stop.set()
    seen = []

    async def hang(query, original, **kw):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            seen.append('cancelled')
            raise
    patch_invoke(app, functions.phone.DiscardCall, hang)
    await app._discard_call(types.PhoneCallRequested(id=5, access_hash=6, date=0, admin_id=9, participant_id=7,
                                                     g_a_hash=b'', protocol=None), types.PhoneCallDiscardReasonBusy(), 9)
    assert seen == ['cancelled']


async def test_discard_cancelled_by_the_stop_is_logged_and_reraised(monkeypatch, caplog):
    """MOU-621 F1: a DiscardCall that the stop cancels (outside the stop bound) logs one line and keeps the cancel."""
    app, _, _, _ = setup_app(monkeypatch)
    started = asyncio.Event()

    async def hang(query, original, **kw):
        started.set()
        await asyncio.Event().wait()
    patch_invoke(app, functions.phone.DiscardCall, hang)
    task = asyncio.create_task(app._discard_call(
        types.PhoneCallRequested(id=5, access_hash=6, date=0, admin_id=9, participant_id=7, g_a_hash=b'',
                                 protocol=None), types.PhoneCallDiscardReasonMissed(), 7))
    await started.wait()
    app._stop.set()  # the stop is running (its own discards are bounded; this one started before it)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert warnings(caplog) == ['Discard interrupted for user=7 by the stop; the phone may ring until Telegram '
                                'ends the call.']


async def test_stop_during_the_ring_deadline_discard_logs_the_interrupt(monkeypatch, caplog):
    """MOU-621 F1 row D-deadline-discard-then-stop: ring deadline -> DiscardCall(Missed) hangs -> stop cancels it."""
    app, _, invoked, _ = setup_app(monkeypatch, kai_call_ring_timeout=0.05)
    app.app.stop = AsyncMock()
    started = asyncio.Event()

    async def hang(query, original, **kw):
        started.set()
        await asyncio.Event().wait()
    patch_invoke(app, functions.phone.DiscardCall, hang)
    app._outbox_task = asyncio.create_task(app._call_outgoing('SECRET text'))
    await asyncio.wait_for(started.wait(), 1)
    assert not app._stop.is_set()  # the ring-deadline discard runs with Pyrogram defaults, no stop bound
    caplog.set_level(logging.INFO)
    loop = asyncio.get_running_loop()
    begin = loop.time()
    await asyncio.wait_for(app._shutdown(), 1)
    assert loop.time() - begin < 0.3
    assert warnings(caplog) == ['Discard interrupted for user=7 by the stop; the phone may ring until Telegram '
                                'ends the call.']
    assert 'SECRET' not in caplog.text
    app.app.stop.assert_awaited_once()


async def test_setup_deadline_cancelling_the_discard_does_not_blame_the_stop(monkeypatch, caplog):
    """MOU-651 review: media setup fails -> DiscardCall(Disconnect) hangs -> the setup deadline (not the stop) cancels it."""
    app, _, _, established = setup_app(monkeypatch, kai_call_ring_timeout=5, kai_call_setup_timeout=0.3)
    app.ntg.connect_p2p.side_effect = RuntimeError('SECRET media')
    started = asyncio.Event()

    async def hang_first(query, original, **kw):
        if started.is_set():
            return None  # the cleanup discard after the setup deadline answers
        started.set()
        await asyncio.Event().wait()
    patch_invoke(app, functions.phone.DiscardCall, hang_first)
    caplog.set_level(logging.INFO)
    dial, _ = await start_dial(app)
    await accept(app, established)
    assert await asyncio.wait_for(dial, 3) == 'failed'
    assert started.is_set()
    assert not app._stop.is_set()
    interrupted = [m for m in warnings(caplog) if m.startswith('Discard interrupted')]
    assert interrupted == [SETUP_INTERRUPTED]
    assert any('Outgoing setup timed out after answer' in r.getMessage() for r in caplog.records)
    assert 'SECRET' not in caplog.text


async def test_discard_failure_outside_the_stop_keeps_the_short_line(monkeypatch, caplog):
    """MOU-621 F2: the phone-may-ring suffix is only for the stop; a normal failed discard keeps the old line."""
    app, _, _, _ = setup_app(monkeypatch)

    async def boom(query, original, **kw):
        raise ConnectionError('SECRET peer text')
    patch_invoke(app, functions.phone.DiscardCall, boom)
    await app._discard_call(types.PhoneCallRequested(id=5, access_hash=6, date=0, admin_id=9, participant_id=7,
                                                     g_a_hash=b'', protocol=None), types.PhoneCallDiscardReasonBusy(), 9)
    assert warnings(caplog) == ['Discard failed for user=9: ConnectionError']
    assert 'SECRET' not in caplog.text


async def test_late_discard_fallback_waits_the_margin_past_the_rpc_bound(monkeypatch, caplog):
    """MOU-621 F2: a late discard that ends just after STOP_DISCARD_TIMEOUT is awaited, no fallback line."""
    monkeypatch.setattr(app_module, 'STOP_DISCARD_TIMEOUT', 0.1)
    app, _, _, _ = setup_app(monkeypatch)
    request = asyncio.get_running_loop().create_future()
    request.set_result(None)
    task = asyncio.create_task(asyncio.sleep(0.15))
    app._late_discards[task] = request
    await asyncio.wait_for(app._finish_late_discards(), 0.5)
    assert task.done()
    assert warnings(caplog) == []


_REQ = dict(id=5, access_hash=6, date=0, admin_id=9, participant_id=7, g_a_hash=b'', protocol=None)
_REASONS = (types.PhoneCallDiscardReasonBusy, types.PhoneCallDiscardReasonDisconnect, types.PhoneCallDiscardReasonMissed)


async def test_stop_time_discard_failure_line_is_keyed_on_the_stop_only(monkeypatch, caplog):
    """MOU-733 M1: during the stop every failed DiscardCall gets the suffix, whatever the reason or the error
    (Busy reject, Disconnect while ringing = p1 N-d12, Missed late discard; non-timeout errors = N-real-floodwait);
    outside the stop every reason keeps the short line."""
    app, _, _, _ = setup_app(monkeypatch)

    async def boom(query, original, **kw):
        raise ConnectionError('SECRET peer text')
    patch_invoke(app, functions.phone.DiscardCall, boom)
    for reason in _REASONS:
        await app._discard_call(types.PhoneCallRequested(**_REQ), reason(), 9)
    app._stop.set()
    for reason in _REASONS:
        await app._discard_call(types.PhoneCallRequested(**_REQ), reason(), 9)
    assert warnings(caplog) == ['Discard failed for user=9: ConnectionError'] * 3 + [
        'Discard failed for user=9: ConnectionError; the phone may ring until Telegram ends the call.'] * 3
    assert 'SECRET' not in caplog.text


async def test_discard_that_fails_after_the_stop_began_gets_the_suffix(monkeypatch, caplog):
    """MOU-733 M1: a DiscardCall started before the stop (Pyrogram defaults) that fails while the stop runs logs
    the stop line: the suffix follows the stop, not the bound chosen when the discard started."""
    app, _, _, _ = setup_app(monkeypatch)
    started, fail = asyncio.Event(), asyncio.Event()

    async def fail_later(query, original, **kw):
        assert kw == {}  # started outside the stop: no stop bound
        started.set()
        await fail.wait()
        raise ConnectionError('SECRET peer text')
    patch_invoke(app, functions.phone.DiscardCall, fail_later)
    task = asyncio.create_task(app._discard_call(types.PhoneCallRequested(**_REQ),
                                                 types.PhoneCallDiscardReasonMissed(), 7))
    await asyncio.wait_for(started.wait(), 1)
    app._stop.set()
    fail.set()
    await asyncio.wait_for(task, 1)
    assert warnings(caplog) == ['Discard failed for user=7: ConnectionError; the phone may ring until Telegram '
                                'ends the call.']


async def test_discard_cancelled_outside_the_stop_is_logged_and_reraised(monkeypatch, caplog):
    """MOU-733 M1 / MOU-742: the no-stop F1 branch (setup deadline after a media failure) keeps the cancel too; swallowing it
    would let the cancelled setup task run on past the deadline."""
    app, _, _, _ = setup_app(monkeypatch)
    started = asyncio.Event()

    async def hang(query, original, **kw):
        started.set()
        await asyncio.Event().wait()
    patch_invoke(app, functions.phone.DiscardCall, hang)
    task = asyncio.create_task(app._discard_call(types.PhoneCallRequested(**_REQ),
                                                 types.PhoneCallDiscardReasonDisconnect(), 7))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not app._stop.is_set()
    assert warnings(caplog) == [SETUP_INTERRUPTED]


async def _setup_deadline_cuts_the_media_failure_discard(monkeypatch, caplog, cleanup=None, *, remote_hangup=False):
    """The setup deadline cancels a stalled discard. Only a registered session needs another discard."""
    app, _, _, established = setup_app(monkeypatch, kai_call_ring_timeout=5, kai_call_setup_timeout=0.3)
    app.ntg.connect_p2p.side_effect = RuntimeError('SECRET media')
    sent = []

    async def first_hangs(query, original, **kw):
        sent.append(type(query.reason).__name__)
        if len(sent) == 1:
            if remote_hangup:
                await app._handle_call_discarded(types.PhoneCallDiscarded(
                    id=query.peer.id, reason=types.PhoneCallDiscardReasonHangup()))
            await asyncio.Event().wait()
        assert cleanup is not None
        return await cleanup()
    patch_invoke(app, functions.phone.DiscardCall, first_hangs)
    caplog.set_level(logging.INFO)
    dial, _ = await start_dial(app)
    await accept(app, established)
    assert await asyncio.wait_for(dial, 3) == 'failed'
    assert not app._stop.is_set()
    assert sent == ['PhoneCallDiscardReasonDisconnect'] * (1 if remote_hangup else 2)
    assert 'SECRET' not in caplog.text
    return [m for m in warnings(caplog) if 'Discard' in m]


async def test_setup_deadline_after_remote_hangup_does_not_promise_another_discard(monkeypatch, caplog):
    lines = await _setup_deadline_cuts_the_media_failure_discard(monkeypatch, caplog, remote_hangup=True)
    assert lines == [SETUP_INTERRUPTED]


async def test_setup_deadline_line_is_true_when_the_cleanup_discard_succeeds(monkeypatch, caplog):
    """MOU-733 T2a / MOU-742: the call was answered and the cleanup discard goes through, so the line names the
    deadline and the cleanup discard, not a ringing phone."""
    async def ok():
        return None
    assert await _setup_deadline_cuts_the_media_failure_discard(monkeypatch, caplog, ok) == [SETUP_INTERRUPTED]
    assert 'phone may ring' not in caplog.text


async def test_setup_deadline_line_is_followed_by_the_failed_cleanup_discard(monkeypatch, caplog):
    """MOU-733 T2b / MOU-742: a failing cleanup discard logs its own short line right after it."""
    async def boom():
        raise ConnectionError('SECRET peer text')
    assert await _setup_deadline_cuts_the_media_failure_discard(monkeypatch, caplog, boom) == [
        SETUP_INTERRUPTED,
        'Discard failed for user=7: ConnectionError']
