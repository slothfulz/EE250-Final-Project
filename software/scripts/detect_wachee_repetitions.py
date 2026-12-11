#!/usr/bin/env python3
"""Conservative, noise-aware Wachee repetition detector.

Candidate count is a prior, not a forced answer. Only boundaries listed in the
manual-boundary file are treated as verified templates.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.acoustic_matching import (dtw_distance, log_spectral_features,
                                   noise_floor_db, preprocess_for_detection,
                                   speech_activity, pitch_dtw_distance)
from src.pitch import f0_features


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    rate, data = wavfile.read(path)
    if data.ndim > 1: data = data.mean(axis=1)
    scale = float(np.iinfo(data.dtype).max) if np.issubdtype(data.dtype, np.integer) else 1.0
    return preprocess_for_detection(data.astype(np.float32) / scale, rate), rate


def template_rows(manual_path: Path, source_name: str) -> list[dict[str, str]]:
    with manual_path.open(newline="") as handle:
        return [r for r in csv.DictReader(handle) if r["source_basename"] == source_name]


def candidate_score(candidate: tuple[np.ndarray, np.ndarray], templates: list[tuple[np.ndarray, np.ndarray]],
                    alpha: float = .65) -> tuple[float, float, float, float]:
    spectral, pitch = candidate
    distances = sorted((dtw_distance(spectral, template[0], radius_fraction=.25).distance,
                        pitch_dtw_distance(pitch, template[1], radius_fraction=.25).distance)
                       for template in templates)
    # Median of the two best templates reduces sensitivity to one unusual repetition.
    top = distances[:min(2, len(distances))]
    spectral_distance = float(np.median([x[0] for x in top])); pitch_distance = float(np.median([x[1] for x in top]))
    combined = alpha * spectral_distance + (1 - alpha) * pitch_distance
    return combined, spectral_distance, pitch_distance, float(distances[0][0])


def coarse_score(candidate: np.ndarray, template: np.ndarray) -> float:
    """Cheap normalized spectral score used only to shortlist DTW candidates."""
    length = min(80, max(20, min(len(candidate), len(template))))
    a = resample(candidate, length, axis=0)
    b = resample(template, length, axis=0)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-8
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-8
    return float(np.mean(1 - np.sum(a * b, axis=1)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", type=Path, default=Path("data/metadata.csv"))
    ap.add_argument("--manual-boundaries", type=Path, default=Path("config/manual_boundaries.csv"))
    ap.add_argument("--output", type=Path, default=Path("results/acoustic_matching/wachee_detected.csv"))
    ap.add_argument("--plots", type=Path, default=Path("results/acoustic_matching/review"))
    args = ap.parse_args()
    metadata = [r for r in csv.DictReader(args.metadata.open()) if r["word_id"] == "W06"]
    sources = sorted(set(r["original_source_file"] for r in metadata))
    if not sources: raise SystemExit("No Wachee recordings found in metadata")
    verified_templates: list[tuple[np.ndarray, np.ndarray]] = []
    template_source_count = 0
    for source in sources:
        manual = template_rows(args.manual_boundaries, Path(source).name)
        if not manual: continue
        audio, rate = read_audio(Path(source))
        for row in manual:
            start = round(float(row["start_time_seconds"]) * rate)
            end = round(float(row["end_time_seconds"]) * rate)
            segment = audio[start:end]
            verified_templates.append((log_spectral_features(segment, rate), f0_features(segment, rate)[0]))
        template_source_count += 1
    if not verified_templates: raise SystemExit("No verified template boundaries available")

    output_rows: list[dict[str, object]] = []
    reports: list[dict[str, object]] = []
    args.plots.mkdir(parents=True, exist_ok=True)
    for source in sources:
        audio, rate = read_audio(Path(source)); features = log_spectral_features(audio, rate); pitch, median_f0 = f0_features(audio, rate)
        source_rows = [r for r in metadata if r["original_source_file"] == source]
        speed = source_rows[0]["speaking_speed"]; expected = {"fast": 3, "normal": 4, "slow": 3}.get(speed)
        source_manual = template_rows(args.manual_boundaries, Path(source).name)
        if source_manual:
            expected = len(source_manual)
        baseline_count = len(source_rows)
        activity, floor = speech_activity(audio, rate)
        frame_seconds = .01
        candidate_lengths = range(max(20, int(min(len(t[0]) for t in verified_templates) * .65)),
                                  int(max(len(t[0]) for t in verified_templates) * 1.55), 5)
        candidates = []
        for start in range(0, max(0, len(features) - 20), 5):
            for length in candidate_lengths:
                end = start + length
                if end > len(features): continue
                coarse = min(coarse_score(features[start:end], template[0]) for template in verified_templates)
                candidates.append((coarse, start, end))
        if not candidates: continue
        shortlisted = sorted(candidates)[:80]
        candidates = []
        for _, start, end in shortlisted:
            segment_pitch = pitch[start:end]
            aggregate, spectral_distance, tonal_distance, nearest = candidate_score((features[start:end], segment_pitch), verified_templates)
            candidates.append((aggregate, spectral_distance, tonal_distance, nearest, start, end))
        # A soft robust threshold: retain plausible matches but do not force count.
        best_by_start = {}
        for item in candidates:
            best_by_start[item[4]] = min(best_by_start.get(item[4], item), item)
        best_scores = np.array([item[0] for item in best_by_start.values()])
        threshold = float(np.percentile(best_scores, 35) + .20)
        chosen = []
        for aggregate, spectral_distance, tonal_distance, nearest, start, end in sorted(candidates):
            if aggregate > threshold: continue
            if any(not (end <= old_start - 3 or start >= old_end + 3) for _, _, _, _, old_start, old_end in chosen): continue
            chosen.append((aggregate, spectral_distance, tonal_distance, nearest, start, end))
            if expected and len(chosen) >= expected + 1: break
        chosen = sorted(chosen, key=lambda x: x[4])
        count_status = "match" if expected == len(chosen) else "review_count"
        reports.append({"source_file": Path(source).name, "speaking_speed": speed,
                        "expected_count": expected or "unknown", "rms_baseline_count": baseline_count,
                        "template_count": len(verified_templates), "verified_template_sources": template_source_count,
                        "detected_count": len(chosen), "count_status": count_status,
                        "noise_floor_dbfs": floor, "candidate_threshold": threshold,
                        "warning": "only_one_verified_template_source" if template_source_count < 2 else ""})
        times = np.arange(len(audio)) / rate
        fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
        axes[0].plot(times, audio, linewidth=.35); axes[0].set_ylabel("Amplitude")
        axes[1].plot(np.arange(len(activity)) * frame_seconds, activity.astype(float), linewidth=.6)
        axes[1].axhline(.5, color="tab:orange", linestyle="--", linewidth=.8); axes[1].set_ylabel("Activity"); axes[1].set_xlabel("Seconds")
        for n, (aggregate, spectral_distance, tonal_distance, nearest, start, end) in enumerate(chosen, 1):
            left, right = start * frame_seconds, end * frame_seconds
            segment_pitch = pitch[start:end]
            for ax in axes: ax.axvspan(left, right, color="tab:green", alpha=.18); ax.axvline(left, color="tab:green"); ax.axvline(right, color="tab:red")
            axes[0].text((left + right) / 2, axes[0].get_ylim()[1] * .8, f"#{n} {aggregate:.2f}", ha="center", fontsize=8)
            output_rows.append({"source_file": Path(source).name, "original_source_file": Path(source).name,
                                "word_id": "W06", "speaking_speed": speed, "repetition_number": n,
                                "start_time_seconds": left, "end_time_seconds": right,
                                "duration_seconds": right - left, "combined_distance": aggregate,
                                "segmental_distance": spectral_distance, "tonal_distance": tonal_distance,
                                "nearest_template_distance": nearest, "median_f0_hz": median_f0,
                                "voiced_frame_fraction": float(np.mean(segment_pitch[:, 1])), "noise_floor_dbfs": floor,
                                "boundary_confidence": round(max(0.0, min(1.0, 1.0 - aggregate)), 4),
                                "overlap_warning": "", "manual_verification": "pending",
                                "review_flag": "review_count" if count_status != "match" else "review_boundary",
                                "method": "adaptive activity + constrained DTW template matching"})
        fig.suptitle(f"{Path(source).name}: {len(chosen)} acoustic candidates; RMS baseline {baseline_count}")
        fig.tight_layout(); fig.savefig(args.plots / f"{Path(source).stem}.png", dpi=140); plt.close(fig)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0])); writer.writeheader(); writer.writerows(output_rows)
    report_path = args.output.with_name("wachee_detection_report.csv")
    with report_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(reports[0])); writer.writeheader(); writer.writerows(reports)
    print(f"Detected {len(output_rows)} review candidates across {len(sources)} Wachee recordings")
    print(f"Candidates: {args.output}\nReport: {report_path}\nPlots: {args.plots}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
