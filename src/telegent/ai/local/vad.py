"""Energy-based utterance detector for 16 kHz mono s16le audio (no model, no network)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

FRAME_MS = 20
FRAME_BYTES = 640  # 20 ms at 16 kHz, 16-bit mono


@dataclass(frozen=True)
class VadConfig:
    min_rms: float = 350.0  # absolute floor: quieter frames are never speech
    floor_ratio: float = 3.0  # speech must be this many times louder than the noise floor
    start_ms: int = 160  # voiced audio needed before an utterance starts
    end_silence_ms: int = 800  # silence that ends an utterance
    min_voiced_ms: int = 300  # shorter utterances are dropped as noise
    max_utterance_ms: int = 30_000  # forced cut
    preroll_ms: int = 200  # audio kept from before the start


@dataclass(frozen=True)
class VadResult:
    speech_started: bool = False
    utterance: bytes | None = None


class UtteranceDetector:
    """Feed 20 ms chunks; get a start flag and whole utterances back."""

    def __init__(self, config: VadConfig | None = None) -> None:
        self.config = config or VadConfig()
        self._floor = 0.0
        self._preroll: deque[bytes] = deque(maxlen=max(1, self.config.preroll_ms // FRAME_MS))
        self._run = 0  # consecutive voiced frames before the start
        self._active = False
        self._frames: list[bytes] = []
        self._voiced = 0
        self._silence = 0

    @property
    def active(self) -> bool:
        return self._active

    def reset(self) -> None:
        self._preroll.clear()
        self._run = 0
        self._active = False
        self._frames = []
        self._voiced = 0
        self._silence = 0

    def _is_speech(self, frame: bytes) -> bool:
        samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
        if samples.size == 0:
            return False
        rms = float(np.sqrt(np.mean(samples * samples)))
        threshold = max(self.config.min_rms, self._floor * self.config.floor_ratio)
        speech = rms >= threshold
        if not speech and rms > 0.0:  # exact zeros are comfort silence, not the room
            self._floor = rms if self._floor == 0.0 else 0.95 * self._floor + 0.05 * rms
        return speech

    def feed(self, frame: bytes) -> VadResult:
        cfg = self.config
        speech = self._is_speech(frame)
        if not self._active:
            self._preroll.append(frame)
            self._run = self._run + 1 if speech else 0
            if self._run * FRAME_MS < cfg.start_ms:
                return VadResult()
            self._active = True
            self._frames = list(self._preroll)
            self._voiced = self._run
            self._silence = 0
            self._run = 0
            self._preroll.clear()
            return VadResult(speech_started=True)

        self._frames.append(frame)
        if speech:
            self._voiced += 1
            self._silence = 0
        else:
            self._silence += 1
        ended = self._silence * FRAME_MS >= cfg.end_silence_ms
        too_long = len(self._frames) * FRAME_MS >= cfg.max_utterance_ms
        if not (ended or too_long):
            return VadResult()
        frames, voiced = self._frames, self._voiced
        self.reset()
        if voiced * FRAME_MS < cfg.min_voiced_ms:
            return VadResult()
        return VadResult(utterance=b"".join(frames))
