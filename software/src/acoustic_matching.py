from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from scipy.signal import stft, butter, sosfiltfilt


@dataclass
class Match:
    distance: float
    path_length: int


def log_spectral_features(audio: np.ndarray, sample_rate: int,
                          frame_ms: float = 25, hop_ms: float = 10,
                          max_hz: float = 5000) -> np.ndarray:
    """Return amplitude-normalized log spectral-envelope frames."""
    nperseg = max(64, int(sample_rate * frame_ms / 1000))
    noverlap = max(0, nperseg - int(sample_rate * hop_ms / 1000))
    _, _, z = stft(audio.astype(float), fs=sample_rate, window="hann",
                   nperseg=nperseg, noverlap=noverlap, boundary=None)
    spectrum = np.log1p(np.abs(z))
    keep = np.fft.rfftfreq(nperseg, 1 / sample_rate) <= max_hz
    spectrum = spectrum[keep].T
    spectrum -= spectrum.mean(axis=1, keepdims=True)
    spectrum /= spectrum.std(axis=1, keepdims=True) + 1e-6
    return spectrum


def preprocess_for_detection(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Remove DC/low-frequency rumble without changing the source recording."""
    audio = np.asarray(audio, dtype=float)
    audio = audio - np.median(audio)
    if sample_rate > 160:
        sos = butter(3, 60, btype="highpass", fs=sample_rate, output="sos")
        audio = sosfiltfilt(sos, audio).astype(np.float32)
    return audio


def noise_floor_db(audio: np.ndarray, sample_rate: int, frame_ms: float = 25,
                   hop_ms: float = 10) -> float:
    """Estimate the quiet-room RMS floor in dBFS using the lower RMS decile."""
    frame = max(1, int(sample_rate * frame_ms / 1000))
    hop = max(1, int(sample_rate * hop_ms / 1000))
    if len(audio) < frame:
        audio = np.pad(audio, (0, frame - len(audio)))
    rms = np.array([np.sqrt(np.mean(audio[i:i + frame] ** 2) + 1e-12)
                    for i in range(0, len(audio) - frame + 1, hop)])
    return float(20 * np.log10(max(np.percentile(rms, 10), 1e-6)))


def speech_activity(audio: np.ndarray, sample_rate: int, margin_db: float = 8) -> tuple[np.ndarray, float]:
    """Return adaptive RMS activity and its absolute noise-floor estimate."""
    frame = max(1, int(sample_rate * .025)); hop = max(1, int(sample_rate * .010))
    if len(audio) < frame:
        audio = np.pad(audio, (0, frame - len(audio)))
    rms = np.array([np.sqrt(np.mean(audio[i:i + frame] ** 2) + 1e-12)
                    for i in range(0, len(audio) - frame + 1, hop)])
    db = 20 * np.log10(np.maximum(rms, 1e-6))
    floor = float(np.percentile(db, 10))
    return db >= floor + margin_db, floor


def dtw_distance(first: np.ndarray, second: np.ndarray, radius_fraction: float = .35) -> Match:
    """Cosine DTW with a Sakoe-Chiba constraint and path-length normalization."""
    cost = np.nan_to_num(cdist(first, second, metric="cosine"), nan=1.0, posinf=1.0, neginf=1.0)
    n, m = cost.shape
    radius = max(abs(n - m), int(max(n, m) * radius_fraction))
    dp = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[0, 0] = 0
    for i in range(1, n + 1):
        lo, hi = max(1, i - radius), min(m, i + radius)
        for j in range(lo, hi + 1):
            choices = (dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
            best = int(np.argmin(choices))
            dp[i, j] = cost[i - 1, j - 1] + choices[best]
            step_choices = (steps[i - 1, j], steps[i, j - 1], steps[i - 1, j - 1])
            steps[i, j] = step_choices[best] + 1
    path = max(1, int(steps[n, m]))
    return Match(float(dp[n, m] / path), path)


def pitch_dtw_distance(first: np.ndarray, second: np.ndarray, radius_fraction: float = .35) -> Match:
    """DTW for [relative-log-F0, voiced-confidence] sequences."""
    n, m = len(first), len(second)
    radius = max(abs(n - m), int(max(n, m) * radius_fraction))
    dp = np.full((n + 1, m + 1), np.inf); steps = np.zeros((n + 1, m + 1), dtype=np.int32); dp[0, 0] = 0
    for i in range(1, n + 1):
        lo, hi = max(1, i - radius), min(m, i + radius)
        for j in range(lo, hi + 1):
            voiced_penalty = abs(first[i - 1, 1] - second[j - 1, 1])
            pitch_cost = abs(first[i - 1, 0] - second[j - 1, 0]) / 12
            cost = pitch_cost + .35 * voiced_penalty
            choices = (dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
            best = int(np.argmin(choices)); dp[i, j] = cost + choices[best]
            step_choices = (steps[i - 1, j], steps[i, j - 1], steps[i - 1, j - 1])
            steps[i, j] = step_choices[best] + 1
    path = max(1, int(steps[n, m]))
    return Match(float(dp[n, m] / path), path)
