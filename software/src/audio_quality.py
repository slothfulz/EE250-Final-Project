from __future__ import annotations

import numpy as np


def quality_flags(audio: np.ndarray, sample_rate: int, min_seconds: float = 0.25) -> list[str]:
    """Return conservative, explainable quality warnings for one mono waveform."""
    flags: list[str] = []
    if audio.size == 0 or audio.size / sample_rate < min_seconds:
        flags.append("unusually_short")
    if audio.size and float(np.max(np.abs(audio))) >= 0.999:
        flags.append("possible_clipping")
    if audio.size and float(np.sqrt(np.mean(audio * audio))) < 0.003:
        flags.append("very_low_level")
    return flags
