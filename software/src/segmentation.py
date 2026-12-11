from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .audio_quality import quality_flags


@dataclass
class Segment:
    start: float
    end: float
    confidence: float
    warnings: list[str]


def _rms_frames(audio: np.ndarray, frame: int, hop: int) -> np.ndarray:
    if audio.size < frame:
        audio = np.pad(audio, (0, frame - audio.size))
    count = 1 + max(0, (len(audio) - frame) // hop)
    return np.array([np.sqrt(np.mean(audio[i * hop:i * hop + frame] ** 2) + 1e-12) for i in range(count)])


def propose_segments(audio: np.ndarray, sample_rate: int, expected: int | None = None,
                     frame_ms: float = 25, hop_ms: float = 10, threshold_db: float = 35,
                     min_speech_ms: float = 180, merge_gap_ms: float = 220,
                     padding_ms: float = 50) -> list[Segment]:
    """Propose boundaries using adaptive energy activity; do not force a count."""
    frame, hop = max(1, int(sample_rate * frame_ms / 1000)), max(1, int(sample_rate * hop_ms / 1000))
    rms = _rms_frames(audio.astype(float), frame, hop)
    db = 20 * np.log10(rms / max(float(rms.max()), 1e-12))
    active = db >= -threshold_db
    min_frames = max(1, round(min_speech_ms / hop_ms))
    gap_frames = max(0, round(merge_gap_ms / hop_ms))
    spans: list[list[int]] = []
    start = None
    for idx, on in enumerate(active):
        if on and start is None:
            start = idx
        if start is not None and (not on or idx == len(active) - 1):
            end = idx if on and idx == len(active) - 1 else idx - 1
            if end - start + 1 >= min_frames:
                spans.append([start, end])
            start = None
    merged: list[list[int]] = []
    for span in spans:
        if merged and span[0] - merged[-1][1] <= gap_frames:
            merged[-1][1] = span[1]
        else:
            merged.append(span)
    pad = padding_ms / 1000
    duration = len(audio) / sample_rate
    result = []
    for i, (a, b) in enumerate(merged):
        s = max(0.0, a * hop / sample_rate - pad)
        e = min(duration, (b * hop + frame) / sample_rate + pad)
        local = audio[round(s * sample_rate):round(e * sample_rate)]
        warnings = quality_flags(local, sample_rate)
        confidence = max(0.0, min(1.0, 1.0 - len(warnings) * 0.2))
        result.append(Segment(s, e, confidence, warnings))
    return result


def read_pcm16(path: Path) -> tuple[np.ndarray, int]:
    rate, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    scale = float(np.iinfo(data.dtype).max) if np.issubdtype(data.dtype, np.integer) else 1.0
    return data.astype(np.float32) / scale, rate
