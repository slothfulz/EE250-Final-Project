#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.io import wavfile

from src.acoustic_matching import dtw_distance, log_spectral_features


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    rate, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    scale = float(np.iinfo(data.dtype).max) if np.issubdtype(data.dtype, np.integer) else 1.0
    return data.astype(np.float32) / scale, rate


def main() -> int:
    parser = argparse.ArgumentParser(description="Leave-one-recording-out Wachee acoustic-template evaluation")
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/acoustic_matching/wachee_matches.csv"))
    args = parser.parse_args()
    rows = [r for r in csv.DictReader(args.metadata.open()) if r["word_id"] == "W06"]
    if len(rows) < 2:
        raise SystemExit("Need at least two Wachee segments for matching")
    features: dict[str, np.ndarray] = {}
    for row in rows:
        path = Path(row["segmented_file_path"])
        audio, rate = read_audio(path)
        features[row["sample_id"]] = log_spectral_features(audio, rate)

    results = []
    for row in rows:
        source = row["original_source_file"]
        other = [r for r in rows if r["original_source_file"] != source]
        distances = sorted((dtw_distance(features[row["sample_id"]], features[r["sample_id"]]).distance, r["sample_id"])
                           for r in other)
        k = min(3, len(distances))
        results.append({"sample_id": row["sample_id"], "source_file": Path(source).name,
                        "duration_seconds": row["duration_seconds"], "nearest_distance": distances[0][0],
                        "mean_top_k_distance": float(np.mean([x[0] for x in distances[:k]])),
                        "nearest_sample_id": distances[0][1], "templates_used": len(other),
                        "interpretation": "relative_match_score; no linguistic correctness label"})
    scores = np.array([float(r["mean_top_k_distance"]) for r in results])
    median = float(np.median(scores)); mad = float(np.median(np.abs(scores - median)))
    threshold = median + 3 * max(mad, .01)
    for result in results:
        result["review_flag"] = "review" if float(result["mean_top_k_distance"]) > threshold else "matched"
        result["robust_review_threshold"] = threshold
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    print(f"Evaluated {len(results)} Wachee segments from {len(set(r['source_file'] for r in results))} recordings")
    print(f"Median top-k DTW distance={median:.4f}; robust review threshold={threshold:.4f}")
    for r in sorted(results, key=lambda x: float(x["mean_top_k_distance"]), reverse=True):
        print(f"{r['source_file']}: {r['sample_id']} score={float(r['mean_top_k_distance']):.4f} {r['review_flag']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
