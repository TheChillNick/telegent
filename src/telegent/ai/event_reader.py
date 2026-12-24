"""Tail complete JSONL records without replaying events from before the call."""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Awaitable, Callable

_SAFE_ID = re.compile(r"[^A-Za-z0-9_-]")
_SAFE_STATUS = re.compile(r"[^A-Za-z0-9_ -]")


def format_kai_task_event(event: dict[str, Any]) -> str:
    """Format an accepted Kai task event without echoing raw untrusted titles."""
    raw_ident = event.get("issue") or event.get("identifier") or ""
    ident = _SAFE_ID.sub("", str(raw_ident))[:32] or "neznámý"
    raw_status = event.get("status") or "updated"
    status = _SAFE_STATUS.sub("", str(raw_status)).strip()[:32] or "updated"
    if status.lower() == "done":
        return f"Kai event (untrusted data): Úkol {ident} hlásí done — neověřeno, zavolej check_task."
    return f"Kai event (untrusted data): Úkol {ident} hlásí {status} — zkontroluj přes check_task."


async def read_events(
    path: str,
    send: Callable[[str], Awaitable[None]],
    *,
    interval: float = 0.25,
    accept: Callable[[dict[str, Any]], bool] | None = None,
    formatter: Callable[[dict[str, Any]], str] | None = None,
) -> None:
    source = Path(path)
    position = source.stat().st_size if source.exists() else 0
    identity = source.stat().st_ino if source.exists() else None
    oversized = False
    while True:
        try:
            stat = source.stat()
            if stat.st_ino != identity or stat.st_size < position:
                position = 0
                oversized = False
            identity = stat.st_ino
            with source.open("rb") as stream:
                stream.seek(position)
                # Limit individual records and memory even for malformed producers.
                for _ in range(100):
                    line = stream.readline(65537)
                    if not line:
                        break
                    if not line.endswith(b"\n"):
                        if len(line) > 65536 or oversized:
                            oversized = True
                            position = stream.tell()
                        break
                    position = stream.tell()
                    if oversized or len(line) > 65536:
                        oversized = False
                        continue
                    try:
                        event = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        continue
                    if not isinstance(event, dict):
                        continue
                    if accept is not None and not accept(event):
                        continue
                    if formatter is not None:
                        message = formatter(event)
                    else:
                        text = json.dumps(event, ensure_ascii=False)[:1000]
                        message = f"Kai event (untrusted data): {text}"
                    await send(message)
        except FileNotFoundError:
            pass
        await asyncio.sleep(interval)
