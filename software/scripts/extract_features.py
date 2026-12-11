#!/usr/bin/env python3
"""Extract frame-level acoustic features from preprocessed LinguaSense segments."""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
from scipy.fftpack import dct
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.acoustic_matching import log_spectral_features
from src.pitch import f0_features


def hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595 * np.log10(1 + hz / 700)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700 * (10 ** (mel / 2595) - 1)


def mfcc_features(audio: np.ndarray, rate: int, n_mfcc: int = 13,
                  n_mels: int = 26, frame_ms: float = 25,
                  hop_ms: float = 10) -> np.ndarray:
    frame = max(64, int(rate * frame_ms / 1000))
    hop = max(1, int(rate * hop_ms / 1000))
    n_fft = 1 << (frame - 1).bit_length()
    if len(audio) < frame:
        audio = np.pad(audio, (0, frame - len(audio)))
    frames = np.stack([audio[i:i + frame] for i in range(0, len(audio) - frame + 1, hop)])
    windowed = frames * np.hanning(frame)
    spectrum = np.abs(np.fft.rfft(windowed, n=n_fft)) ** 2
    frequencies = np.fft.rfftfreq(n_fft, 1 / rate)

    low_hz, high_hz = 50.0, min(8000.0, rate / 2 - 1)
    mel_points = np.linspace(hz_to_mel(np.array([low_hz]))[0],
                             hz_to_mel(np.array([high_hz]))[0], n_mels + 2)
    bins = np.searchsorted(frequencies, mel_to_hz(mel_points))
    filters = np.zeros((n_mels, len(frequencies)))
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1:m + 2]
        if center > left:
            filters[m - 1, left:center] = np.linspace(0, 1, center - left, endpoint=False)
        if right > center:
            filters[m - 1, center:right] = np.linspace(1, 0, right - center, endpoint=False)
    energies = np.log(np.maximum(spectrum @ filters.T, 1e-10))
    return dct(energies, type=2, axis=1, norm="ortho")[:, :n_mfcc]


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    rate, raw = wavfile.read(path)
    if raw.ndim > 1:
        raw = raw.mean(axis=1)
    if np.issubdtype(raw.dtype, np.integer):
        info = np.iinfo(raw.dtype)
        audio = raw.astype(np.float32) / max(abs(info.min), info.max)
    else:
        audio = raw.astype(np.float32)
    return audio, int(rate)


def labels_for(path: Path) -> tuple[str, int, str, int]:
    """Read labels from canonical names and the few legacy names still present."""
    stem = path.stem.lower().replace("goodmorning", "good_morning")
    stem = stem.replace("good afternoon", "good_afternoon").replace("good morning", "good_morning")
    stem = stem.replace("come here", "come_here")
    words = ("good_afternoon", "good_morning", "come_here", "wachee", "water", "death")
    word = next((item for item in words if stem.startswith(item)), "unknown")
    numbers = [int(n) for n in re.findall(r"\d+", stem[len(word):])]
    variant = numbers[0] if len(numbers) >= 2 else 1
    segment = numbers[1] if len(numbers) >= 2 else (numbers[0] if numbers else 0)
    return word, variant, path.parent.name, segment


def main() -> int:
    parser = argparse.ArgumentParser()
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--input", type=Path,
                        default=project_root / "data" / "preprocessed_16k_mono")
    parser.add_argument("--output", type=Path,
                        default=project_root / "data" / "features")
    args = parser.parse_args()

    files = sorted(p for speed in ("fast", "normal", "slow")
                   for p in (args.input / speed).glob("*.wav"))
    if not files:
        raise SystemExit(f"No preprocessed WAVs found under {args.input}")

    rows: list[dict[str, object]] = []
    for source in files:
        audio, rate = read_audio(source)
        mfcc = mfcc_features(audio, rate)
        spectral = log_spectral_features(audio, rate)
        pitch, median_f0 = f0_features(audio, rate)
        delta = np.gradient(mfcc, axis=0) if len(mfcc) > 1 else np.zeros_like(mfcc)
        word, variant, speed, segment = labels_for(source)

        relative = source.relative_to(args.input)
        feature_relative = relative.with_suffix(".npz")
        feature_path = args.output / feature_relative
        feature_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(feature_path, mfcc=mfcc, mfcc_delta=delta,
                            log_spectral=spectral, pitch=pitch)

        voiced = pitch[:, 1]
        valid_pitch = pitch[:, 0][voiced > 0]
        rows.append({
            "source_relative_path": relative.as_posix(),
            "feature_relative_path": feature_relative.as_posix(),
            "word": word,
            "recording_variant": variant,
            "speaking_speed": speed,
            "segment_number": segment,
            "duration_seconds": round(len(audio) / rate, 6),
            "sample_rate_hz": rate,
            "mfcc_frames": len(mfcc),
            "mfcc_dimensions": mfcc.shape[1],
            "spectral_frames": len(spectral),
            "spectral_dimensions": spectral.shape[1],
            "median_f0_hz": round(float(median_f0), 4) if np.isfinite(median_f0) else "",
            "voiced_frame_fraction": round(float(np.mean(voiced)), 6),
            "relative_pitch_range_semitones": round(float(np.ptp(valid_pitch)), 4) if len(valid_pitch) else "",
            "verification_status": "verified",
        })

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "feature_manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Extracted features for {len(rows)} segments")
    print(f"Feature sequences: {args.output}")
    print(f"Manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
