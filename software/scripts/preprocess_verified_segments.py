#!/usr/bin/env python3
"""Non-destructively standardize and clean the validated segmented recordings."""
from __future__ import annotations

import argparse
import csv
import sys
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def to_float(audio: np.ndarray) -> np.ndarray:
    """Convert PCM or floating-point audio to a mono-independent [-1, 1] float."""
    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        if np.issubdtype(audio.dtype, np.unsignedinteger):
            midpoint = (info.max + info.min) / 2.0
            scale = max(abs(info.max - midpoint), abs(info.min - midpoint))
            return (audio.astype(np.float64) - midpoint) / scale
        return audio.astype(np.float64) / max(abs(info.min), info.max)
    return audio.astype(np.float64)


def read_audio(path: Path) -> tuple[np.ndarray, int, int]:
    rate, raw = wavfile.read(path)
    channels = 1 if raw.ndim == 1 else raw.shape[1]
    audio = to_float(raw)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return audio, int(rate), channels


def highpass(audio: np.ndarray, rate: int, cutoff_hz: float = 60.0) -> np.ndarray:
    if len(audio) < 16 or rate <= cutoff_hz * 2:
        return audio
    sos = butter(3, cutoff_hz, btype="highpass", fs=rate, output="sos")
    return sosfiltfilt(sos, audio).astype(np.float64)


def frame_rms(audio: np.ndarray, rate: int, frame_ms: float = 25,
              hop_ms: float = 10) -> np.ndarray:
    frame = max(1, int(rate * frame_ms / 1000))
    hop = max(1, int(rate * hop_ms / 1000))
    if len(audio) < frame:
        audio = np.pad(audio, (0, frame - len(audio)))
    values = [np.sqrt(np.mean(audio[i:i + frame] ** 2) + 1e-12)
              for i in range(0, len(audio) - frame + 1, hop)]
    return np.asarray(values, dtype=float)


def activity_intervals(audio: np.ndarray, rate: int, margin_db: float = 8.0,
                       min_ms: float = 30.0, merge_gap_ms: float = 80.0
                       ) -> tuple[np.ndarray, float, float, list[tuple[float, float]]]:
    """Estimate active speech intervals without trimming the output audio."""
    rms = frame_rms(audio, rate)
    db = 20 * np.log10(np.maximum(rms, 1e-6))
    floor_db = float(np.percentile(db, 10))
    threshold_db = floor_db + margin_db
    active = db >= threshold_db
    hop_s = 0.010
    min_frames = max(1, int(round(min_ms / 1000 / hop_s)))
    merge_frames = max(0, int(round(merge_gap_ms / 1000 / hop_s)))

    # Merge short inactive gaps first, then discard tiny active islands.
    i = 0
    while i < len(active):
        if active[i]:
            i += 1
            continue
        start = i
        while i < len(active) and not active[i]:
            i += 1
        if start > 0 and i < len(active) and i - start <= merge_frames:
            active[start:i] = True

    intervals: list[tuple[float, float]] = []
    i = 0
    while i < len(active):
        if not active[i]:
            i += 1
            continue
        start = i
        while i < len(active) and active[i]:
            i += 1
        if i - start >= min_frames:
            intervals.append((start * hop_s, min(len(audio) / rate,
                                                 (i * hop_s) + 0.025)))
    return active, floor_db, threshold_db, intervals


def normalize(audio: np.ndarray) -> tuple[np.ndarray, float]:
    """Apply conservative robust peak normalization and return the gain."""
    reference = float(np.percentile(np.abs(audio), 99.5)) if len(audio) else 0.0
    gain = 1.0 if reference < 1e-8 else min(0.95 / reference, 8.0)
    return np.clip(audio * gain, -0.98, 0.98), float(gain)


def main() -> int:
    parser = argparse.ArgumentParser()
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--input", type=Path,
                        default=project_root / "data" / "segmented")
    parser.add_argument("--output", type=Path,
                        default=project_root / "data" / "preprocessed_16k_mono")
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()

    source_files = sorted(p for speed in ("fast", "normal", "slow")
                          for p in (args.input / speed).glob("*.wav"))
    if not source_files:
        raise SystemExit(f"No WAV files found in {args.input}/fast, normal, or slow")

    rows: list[dict[str, object]] = []
    for source in source_files:
        audio, original_rate, original_channels = read_audio(source)
        if original_rate != args.sample_rate:
            factor = gcd(original_rate, args.sample_rate)
            audio = resample_poly(audio, args.sample_rate // factor,
                                  original_rate // factor)
        filtered = highpass(audio, args.sample_rate)
        _, floor_db, threshold_db, intervals = activity_intervals(filtered, args.sample_rate)
        cleaned, gain = normalize(filtered)

        relative = source.relative_to(args.input)
        destination = args.output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(destination, args.sample_rate,
                       (cleaned * 32767).astype(np.int16))
        rows.append({
            "source_relative_path": relative.as_posix(),
            "processed_relative_path": destination.relative_to(args.output).as_posix(),
            "original_sample_rate_hz": original_rate,
            "original_channels": original_channels,
            "output_sample_rate_hz": args.sample_rate,
            "output_channels": 1,
            "duration_seconds": round(len(cleaned) / args.sample_rate, 6),
            "noise_floor_dbfs_before_gain": round(floor_db, 4),
            "speech_activity_threshold_dbfs": round(threshold_db, 4),
            "speech_active_fraction": round(float(np.mean(activity_intervals(filtered, args.sample_rate)[0])), 6),
            "speech_intervals_seconds": ";".join(f"{s:.3f}-{e:.3f}" for s, e in intervals),
            "normalization_gain": round(gain, 6),
            "highpass_cutoff_hz": 60,
            "verification_status": "verified",
        })

    manifest = args.output / "preprocessing_manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Preprocessed {len(rows)} verified WAV files")
    print(f"Output: {args.output}")
    print(f"Manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
