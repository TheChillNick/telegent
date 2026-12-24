"""Resolve the voice engine for one accepted incoming call."""

import os
from pathlib import Path
from typing import Literal

from telegent.config import Settings


def select_engine(settings: Settings) -> Literal["gemini", "openai"]:
    data = Path(settings.session_dir).expanduser()
    try:
        override = (data / "voice-engine").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        override = ""
    mode = settings.voice_engine
    if override in ("gemini", "openai"):
        return "openai" if override == "openai" else "gemini"
    if override != "alternate" and mode != "alternate":
        return "openai" if mode == "openai" else "gemini"

    import fcntl  # The Kai server runs on Linux. Keep other modes portable.

    data.mkdir(parents=True, exist_ok=True)
    state = data / "voice-engine.next"
    # Lock a stable inode across replacement, including when two calls arrive together.
    with (data / "voice-engine.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            next_engine = state.read_text(encoding="utf-8").strip()
        except (FileNotFoundError, UnicodeError):
            next_engine = "gemini"
        selected = "openai" if next_engine == "openai" else "gemini"
        pending = state.with_suffix(".pending")
        pending.write_text("gemini\n" if selected == "openai" else "openai\n", encoding="utf-8")
        os.replace(pending, state)
    return selected
