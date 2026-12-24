"""Tipe data untuk sistem tool calling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Coroutine, Union

# Handler tool: menerima (konteks, argumen) dan mengembalikan dict hasil.
# Boleh sinkron (dict) maupun asinkron (coroutine).
ToolHandler = Callable[
    ["ToolContext", dict[str, Any]], Union[dict[str, Any], Awaitable[dict[str, Any]]]
]


@dataclass
class ToolContext:
    """Konteks eksekusi tool (identitas sesi + aksi yang diizinkan)."""

    user_id: int
    call_id: int
    logger: Any = None
    # Aksi untuk mengakhiri panggilan (disediakan CallSession). Sinkron: hanya
    # menjadwalkan, agar handler tool tidak memblokir penerimaan.
    hangup: Callable[[], None] | None = None
    # Remember a task created in this call, so only its events are spoken later.
    track_task: Callable[[str], None] | None = None
    # Run work that outlives this tool call; it is cancelled when the phone call ends.
    background: Callable[[Coroutine[Any, Any, None]], None] | None = None
    # Outgoing calls only: False until the callee has spoken; write tools are refused meanwhile.
    may_write: Callable[[], bool] | None = None


@dataclass
class ToolSpec:
    """Deklarasi satu tool beserta handler-nya."""

    name: str
    description: str
    handler: ToolHandler
    parameters_json_schema: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    timeout: float = 5.0
    behavior: str = "BLOCKING"  # "BLOCKING" | "NON_BLOCKING"
    # When a NON_BLOCKING result may enter the conversation:
    # "WHEN_IDLE" | "SILENT" | "INTERRUPT"; None = leave it to the API default.
    scheduling: str | None = None
    # False for write tools: once started they finish even if the model cancels the call.
    cancellable: bool = True


@dataclass
class ToolRequest:
    """Permintaan eksekusi tool dari model."""

    id: str
    name: str
    args: dict[str, Any]


@dataclass
class ToolResponse:
    """Hasil eksekusi tool yang dikirim kembali ke model."""

    id: str
    name: str
    response: dict[str, Any]
    scheduling: str | None = None
