"""Unit test untuk sistem tool calling."""

from __future__ import annotations

import asyncio

import pytest

from telegent.ai.tools.builtin import make_datetime_tool
from telegent.ai.tools.registry import ToolRegistry
from telegent.ai.tools.spec import ToolContext, ToolRequest, ToolSpec


def _ctx() -> ToolContext:
    return ToolContext(user_id=7, call_id=9)


def test_declarations_kosong_bila_tanpa_tool():
    assert ToolRegistry().declarations() is None


def test_declarations_membentuk_tool_gemini():
    async def handler(ctx, args):
        return {"ok": True}

    registry = ToolRegistry().register(
        ToolSpec(
            name="foo",
            description="contoh",
            handler=handler,
            parameters_json_schema={"type": "object", "properties": {"a": {"type": "string"}}},
        )
    )
    declarations = registry.declarations()
    assert declarations is not None
    fn = declarations[0].function_declarations[0]
    assert fn.name == "foo"
    assert fn.description == "contoh"


def test_register_duplikat_error():
    registry = ToolRegistry()
    registry.register(ToolSpec(name="d", description="d", handler=lambda c, a: {}))
    with pytest.raises(ValueError):
        registry.register(ToolSpec(name="d", description="d", handler=lambda c, a: {}))


async def test_execute_sukses():
    calls = []

    async def handler(ctx, args):
        calls.append((ctx.user_id, args))
        return {"echo": args.get("x")}

    registry = ToolRegistry().register(ToolSpec(name="echo", description="d", handler=handler))
    result = await registry.execute(_ctx(), ToolRequest(id="1", name="echo", args={"x": 5}))
    assert result.response == {"output": {"echo": 5}}
    assert calls == [(7, {"x": 5})]


async def test_execute_tool_tidak_dikenal():
    result = await ToolRegistry().execute(_ctx(), ToolRequest(id="1", name="ghost", args={}))
    assert "error" in result.response


async def test_execute_timeout():
    async def slow(ctx, args):
        await asyncio.sleep(10)
        return {}

    registry = ToolRegistry().register(
        ToolSpec(name="slow", description="d", handler=slow, timeout=0.05)
    )
    result = await registry.execute(_ctx(), ToolRequest(id="1", name="slow", args={}))
    assert "timeout" in result.response["error"]


async def test_execute_error_ditangkap():
    async def boom(ctx, args):
        raise RuntimeError("kaboom")

    registry = ToolRegistry().register(ToolSpec(name="boom", description="d", handler=boom))
    result = await registry.execute(_ctx(), ToolRequest(id="1", name="boom", args={}))
    assert result.response == {"error": "kaboom"}


async def test_datetime_tool():
    from telegent.ai.tools.registry import ToolRegistry as Reg

    registry = Reg().register(make_datetime_tool())
    result = await registry.execute(_ctx(), ToolRequest(id="1", name="get_current_datetime", args={}))
    output = result.response["output"]
    assert output["timezone"] == "Europe/Prague"
    assert "iso" in output and "human" in output


async def test_end_call_tool_memanggil_hangup():
    from telegent.ai.tools.builtin import make_end_call_tool

    called: list[bool] = []
    spec = make_end_call_tool()
    ctx = ToolContext(user_id=1, call_id=2, hangup=lambda: called.append(True))

    result = await spec.handler(ctx, {"reason": "sudah selesai"})

    assert called == [True]
    assert result["status"] == "ending_call"
    assert result["reason"] == "sudah selesai"


async def test_end_call_tool_tanpa_hangup_mengembalikan_error():
    from telegent.ai.tools.builtin import make_end_call_tool

    spec = make_end_call_tool()
    result = await spec.handler(ToolContext(user_id=1, call_id=2), {})
    assert "error" in result


def test_default_tools_berisi_end_call():
    from telegent.ai.tools.builtin import default_tools

    names = {spec.name for spec in default_tools()}
    assert {"get_current_datetime", "end_call"} <= names


async def test_non_blocking_declaration_and_scheduling_carry():
    """D1/D2: NON_BLOCKING declaration and scheduling carried on success, timeout, error."""
    from google.genai import types as genai_types

    async def ok_handler(ctx, args):
        return {"ok": True}

    async def slow_handler(ctx, args):
        await asyncio.sleep(5)
        return {}

    async def err_handler(ctx, args):
        raise RuntimeError("boom")

    registry = (
        ToolRegistry()
        .register(ToolSpec(name="nb_ok", description="d", handler=ok_handler, behavior="NON_BLOCKING", scheduling="WHEN_IDLE"))
        .register(ToolSpec(name="nb_slow", description="d", handler=slow_handler, timeout=0.05, behavior="NON_BLOCKING", scheduling="WHEN_IDLE"))
        .register(ToolSpec(name="nb_err", description="d", handler=err_handler, behavior="NON_BLOCKING", scheduling="WHEN_IDLE"))
    )
    decls = registry.declarations()
    assert decls is not None
    by_name = {fn.name: fn for fn in (decls[0].function_declarations or [])}
    assert by_name["nb_ok"].behavior == genai_types.Behavior.NON_BLOCKING

    r_ok = await registry.execute(_ctx(), ToolRequest(id="1", name="nb_ok", args={}))
    assert r_ok.scheduling == "WHEN_IDLE"
    r_to = await registry.execute(_ctx(), ToolRequest(id="2", name="nb_slow", args={}))
    assert r_to.scheduling == "WHEN_IDLE"
    r_err = await registry.execute(_ctx(), ToolRequest(id="3", name="nb_err", args={}))
    assert r_err.scheduling == "WHEN_IDLE"
