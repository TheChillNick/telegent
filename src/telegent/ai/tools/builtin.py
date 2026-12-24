"""Tool bawaan Telegent."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from telegent.ai.tools.spec import ToolContext, ToolSpec

DEFAULT_TIMEZONE = "Europe/Prague"


async def _get_current_datetime(ctx: ToolContext, args: dict) -> dict:
    tz_name = (args.get("timezone") or DEFAULT_TIMEZONE).strip()
    try:
        zone = ZoneInfo(tz_name)
    except Exception:  # noqa: BLE001 - fallback ke zona default
        tz_name = DEFAULT_TIMEZONE
        zone = ZoneInfo(DEFAULT_TIMEZONE)
    now = datetime.now(zone)
    return {
        "iso": now.isoformat(),
        "human": now.strftime("%A, %d %B %Y %H:%M"),
        "timezone": tz_name,
    }


def make_datetime_tool() -> ToolSpec:
    return ToolSpec(
        name="get_current_datetime",
        description=(
            "Mengambil tanggal dan waktu saat ini. Gunakan saat penelpon menanyakan "
            "hari, tanggal, atau jam. Opsional tentukan zona waktu IANA (default Europe/Prague)."
        ),
        parameters_json_schema={
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "Nama zona waktu IANA, contoh: Europe/Prague",
                }
            },
        },
        handler=_get_current_datetime,
        timeout=2.0,
        behavior="BLOCKING",
    )


def make_end_call_tool() -> ToolSpec:
    return ToolSpec(
        name="end_call",
        description=(
            "Mengakhiri panggilan telepon. Gunakan HANYA ketika penelpon secara jelas "
            "ingin mengakhiri percakapan atau mengucapkan salam perpisahan. "
            "Ucapkan pamitan singkat terlebih dahulu, baru panggil fungsi ini."
        ),
        parameters_json_schema={
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Alasan singkat mengakhiri panggilan (opsional).",
                }
            },
        },
        handler=_end_call,
        timeout=2.0,
        behavior="BLOCKING",
    )


async def _end_call(ctx: ToolContext, args: dict) -> dict:
    if ctx.hangup is None:
        return {"error": "Fitur mengakhiri panggilan tidak tersedia pada sesi ini."}
    reason = (args.get("reason") or "").strip()
    ctx.hangup()
    result: dict = {"status": "ending_call"}
    if reason:
        result["reason"] = reason
    return result


def default_tools() -> list[ToolSpec]:
    """Kumpulan tool bawaan untuk PoC tool calling."""
    return [make_datetime_tool(), make_end_call_tool()]
