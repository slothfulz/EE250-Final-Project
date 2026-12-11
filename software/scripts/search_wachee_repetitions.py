#!/usr/bin/env python3
"""Search raw Wachee recordings with verified acoustic templates.

This is a candidate generator, not a linguistic correctness classifier. It uses
the manually reviewed Wachee slow (2) segments as templates and selects the
lowest-distance non-overlapping matches in every raw recording.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.acoustic_matching import log_spectral_features


def read_audio(path: Path):
    rate, data = wavfile.read(path)
    if data.ndim > 1: data = data.mean(axis=1)
    scale = float(np.iinfo(data.dtype).max) if np.issubdtype(data.dtype, np.integer) else 1.0
    return data.astype(np.float32) / scale, rate


def score(candidate: np.ndarray, template: np.ndarray) -> float:
    length = min(100, max(20, min(len(candidate), len(template))))
    a = resample(candidate, length, axis=0)
    b = resample(template, length, axis=0)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-8
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-8
    return float(np.mean(1 - np.sum(a * b, axis=1)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", type=Path, default=Path("data/metadata.csv"))
    ap.add_argument("--template-source", default="Wachee slow (2).wav")
    ap.add_argument("--output", type=Path, default=Path("results/acoustic_matching/wachee_candidates.csv"))
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(args.metadata.open()) if r["word_id"] == "W06"]
    template_rows = [r for r in rows if Path(r["original_source_file"]).name == args.template_source]
    if len(template_rows) < 3:
        raise SystemExit("Expected three manually reviewed template segments")
    source_audio, rate = read_audio(Path(template_rows[0]["original_source_file"]))
    templates = []
    for r in sorted(template_rows, key=lambda x: int(x["repetition_number"])):
        templates.append(log_spectral_features(source_audio[round(float(r["start_time_seconds"]) * rate):round(float(r["end_time_seconds"]) * rate)], rate))
    template_lengths = [len(t) for t in templates]
    results = []
    for source in sorted(set(r["original_source_file"] for r in rows)):
        audio, sr = read_audio(Path(source)); features = log_spectral_features(audio, sr)
        expected = {"fast": 3, "normal": 4, "slow": 3}[next(r["speaking_speed"] for r in rows if r["original_source_file"] == source)]
        candidates = []
        for start in range(0, len(features) - 20, 5):
            for length in range(max(20, int(min(template_lengths) * .65)), int(max(template_lengths) * 1.55), 5):
                end = start + length
                if end > len(features): continue
                value = min(score(features[start:end], t) for t in templates)
                candidates.append((value, start, end))
        chosen = []
        for value, start, end in sorted(candidates):
            if all(end <= old_start - 3 or start >= old_end + 3 for _, old_start, old_end in chosen):
                chosen.append((value, start, end))
            if len(chosen) == expected: break
        for n, (value, start, end) in enumerate(sorted(chosen, key=lambda x: x[1]), 1):
            results.append({"source_file": Path(source).name, "word_id": "W06", "speaking_speed": next(r["speaking_speed"] for r in rows if r["original_source_file"] == source), "repetition_number": n, "start_time_seconds": start * .01, "end_time_seconds": end * .01, "duration_seconds": (end - start) * .01, "template_distance": value, "method": "log-spectral template matching; candidate for review"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    print(f"Generated {len(results)} candidate Wachee repetitions across {len(set(r['source_file'] for r in results))} recordings: {args.output}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
