from __future__ import annotations

import numpy as np


def f0_features(audio: np.ndarray, sample_rate: int, frame_ms: float = 25,
                hop_ms: float = 10, min_hz: float = 70, max_hz: float = 500) -> tuple[np.ndarray, float]:
    """Estimate a speaker-relative F0 contour with voiced/unvoiced indicators.

    Autocorrelation is intentionally used here as a lightweight baseline. F0 is
    returned as two columns: relative log-pitch and voiced probability (0/1).
    The raw median voiced F0 is returned for diagnostics, not discarded.
    """
    frame = max(64, int(sample_rate * frame_ms / 1000))
    hop = max(1, int(sample_rate * hop_ms / 1000))
    x = np.asarray(audio, dtype=float)
    if len(x) < frame: x = np.pad(x, (0, frame - len(x)))
    window = np.hanning(frame)
    min_lag, max_lag = int(sample_rate / max_hz), int(sample_rate / min_hz)
    values = []
    voiced = []
    for start in range(0, len(x) - frame + 1, hop):
        chunk = x[start:start + frame] * window
        energy = np.sqrt(np.mean(chunk * chunk) + 1e-12)
        if energy < 0.004:
            values.append(np.nan); voiced.append(0.0); continue
        ac = np.correlate(chunk, chunk, mode="full")[frame - 1:]
        ac[:min_lag] = 0
        lag_end = min(max_lag + 1, len(ac))
        lag = min_lag + int(np.argmax(ac[min_lag:lag_end]))
        strength = ac[lag] / max(ac[0], 1e-12)
        if strength < 0.25:
            values.append(np.nan); voiced.append(0.0)
        else:
            values.append(sample_rate / lag); voiced.append(min(1.0, float(strength)))
    f0 = np.asarray(values, dtype=float); voiced = np.asarray(voiced, dtype=float)
    valid = np.isfinite(f0)
    reference = float(np.median(f0[valid])) if valid.any() else float("nan")
    contour = np.zeros_like(f0)
    if valid.any(): contour[valid] = 12 * np.log2(f0[valid] / reference)
    return np.column_stack([contour, voiced]), reference
