#!/usr/bin/env python3
"""Compare leave-one-speaker-out results with reproducible random baselines."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with args.manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    rng = np.random.default_rng(args.seed)
    results = []
    for test_speaker in sorted({row["speaker_id"] for row in rows}):
        train = [row for row in rows if row["speaker_id"] != test_speaker]
        test = [row for row in rows if row["speaker_id"] == test_speaker]
        labels, counts = np.unique([row["word"] for row in train], return_counts=True)
        probabilities = counts / counts.sum()
        true = np.array([row["word"] for row in test])
        majority = labels[np.argmax(counts)]
        majority_accuracy = float(np.mean(true == majority))
        trial_scores = []
        for _ in range(args.trials):
            sampled = rng.choice(labels, size=len(test), p=probabilities)
            trial_scores.append(float(np.mean(sampled == true)))
        results.append({
            "test_speaker": test_speaker,
            "test_count": len(test),
            "random_expected_accuracy": round(float(np.sum(probabilities *
                                                        np.array([np.mean(true == label) for label in labels]))), 6),
            "random_simulated_mean": round(float(np.mean(trial_scores)), 6),
            "random_simulated_sd": round(float(np.std(trial_scores)), 6),
            "majority_label": majority,
            "majority_accuracy": round(majority_accuracy, 6),
            "trials": args.trials,
            "seed": args.seed,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        fields = list(results[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    for row in results:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
