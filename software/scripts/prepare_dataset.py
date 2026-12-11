#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.io import wavfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.metadata import parse_filename
from src.preprocessing import standardize
from src.segmentation import Segment, propose_segments, read_pcm16


def load_overrides(path: Path) -> dict[str, list[Segment]]:
    overrides: dict[str, list[Segment]] = {}
    if not path.exists():
        return overrides
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            overrides.setdefault(row["source_basename"], []).append(
                Segment(float(row["start_time_seconds"]), float(row["end_time_seconds"]),
                        0.5, ["manual_override_pending_verification"]))
    return overrides


def main() -> int:
    parser = argparse.ArgumentParser(description="Standardize and segment LinguaSense recordings")
    parser.add_argument("--input", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--plots", type=Path, default=Path("results/segmentation"))
    parser.add_argument("--overrides", type=Path, default=Path("config/manual_boundaries.csv"))
    args = parser.parse_args()
    files = sorted(p for p in args.input.rglob("*") if p.suffix.lower() in {".wav", ".m4a", ".flac", ".mp3"}) if args.input.exists() else []
    args.output.mkdir(parents=True, exist_ok=True); args.plots.mkdir(parents=True, exist_ok=True)
    rows = []
    reports = []
    overrides = load_overrides(args.overrides)
    if not files:
        print(f"No recordings found under {args.input}; nothing was changed.")
    for source in files:
        info = parse_filename(source)
        standardized = args.output / "standardized" / f"{source.stem}.wav"
        standardize(source, standardized)
        audio, rate = read_pcm16(standardized)
        expected = {"fast": 3, "normal": 4, "slow": 3}.get(info["speaking_speed"])
        segments = propose_segments(audio, rate, expected=expected)
        if source.name in overrides:
            segments = overrides[source.name]
        reports.append({"original_source_file": str(source), **info,
                        "expected_segment_count": expected or "unknown",
                        "actual_segment_count": len(segments),
                        "count_status": ("match" if expected == len(segments) else "review")})
        fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
        times = np.arange(len(audio)) / rate; axes[0].plot(times, audio, linewidth=.35); axes[0].set_ylabel("Amplitude")
        axes[1].plot(times[::max(1, rate // 100)], np.abs(audio[::max(1, rate // 100)]), linewidth=.5); axes[1].set_ylabel("|Amplitude|"); axes[1].set_xlabel("Seconds")
        for segment in segments:
            for ax in axes: ax.axvline(segment.start, color="tab:green"); ax.axvline(segment.end, color="tab:red")
        fig.suptitle(f"{source.name}: {len(segments)} proposed segments")
        fig.tight_layout(); fig.savefig(args.plots / f"{source.stem}.png", dpi=140); plt.close(fig)
        for n, segment in enumerate(segments, 1):
            target = args.output / "segmented" / f"{info['word_id']}_{info['speaker_id']}_{info['speaking_speed']}_{n:02d}.wav"
            start, end = round(segment.start * rate), round(segment.end * rate)
            target.parent.mkdir(parents=True, exist_ok=True)
            wavfile.write(target, rate, np.clip(audio[start:end] * 32767, -32768, 32767).astype(np.int16))
            rows.append({"sample_id": target.stem, **info, "fluency_level": "fluent", "repetition_number": n,
                         "original_source_file": str(source), "segmented_file_path": str(target),
                         "start_time_seconds": segment.start, "end_time_seconds": segment.end,
                         "duration_seconds": segment.end - segment.start, "sampling_rate": rate,
                         "segmentation_confidence": segment.confidence, "segmentation_verified": False,
                         "warnings": ";".join(segment.warnings), "dataset_split": "unassigned"})
    metadata = args.output / "metadata.csv"
    fields = list(rows[0]) if rows else ["sample_id", "word_id", "speaker_id", "speaking_speed", "original_source_file", "segmented_file_path", "segmentation_verified"]
    with metadata.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    report_path = args.plots / "segmentation_report.csv"
    report_fields = list(reports[0]) if reports else ["original_source_file", "expected_segment_count", "actual_segment_count", "count_status"]
    with report_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=report_fields); writer.writeheader(); writer.writerows(reports)
    print(f"Processed {len(files)} source file(s), produced {len(rows)} segment(s). Metadata: {metadata}; report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
