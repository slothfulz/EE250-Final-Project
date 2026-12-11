#!/usr/bin/env python3
"""Leakage-safe nearest-centroid baseline for validated LinguaSense features."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def vector_from_npz(path: Path, tone_aware: bool) -> np.ndarray:
    data = np.load(path)
    mfcc = data["mfcc"]
    spectral = data["log_spectral"]
    pitch = data["pitch"]
    voiced = pitch[:, 1]
    valid = pitch[:, 0][voiced > 0]
    # Mean/std pooling makes variable-length segments comparable.
    parts = [mfcc.mean(0), mfcc.std(0), spectral.mean(0), spectral.std(0)]
    if tone_aware:
        parts.extend([
            np.array([pitch[:, 0].mean(), pitch[:, 0].std(),
                      np.ptp(valid) if len(valid) else 0.0,
                      voiced.mean()]),
        ])
    return np.concatenate(parts).astype(float)


def centroid_predictions(
    train_x: np.ndarray,
    train_y: list[str],
    test_x: np.ndarray,
    test_speed: list[str] | None = None,
    train_speed: list[str] | None = None,
) -> tuple[list[str], list[float], list[float]]:
    """Return predictions, nearest distance, and nearest-vs-second margin.

    If speeds are supplied, compare each test item only with word centroids at
    the same annotated speed. Speed is metadata, not a repetition-count prior.
    """
    labels = sorted(set(train_y))
    if test_speed is not None and train_speed is not None:
        centroid_keys = [(label, speed) for label in labels
                         for speed in sorted(set(train_speed))]
        centroids = {
            key: train_x[(np.array(train_y) == key[0]) &
                         (np.array(train_speed) == key[1])].mean(axis=0)
            for key in centroid_keys
            if np.any((np.array(train_y) == key[0]) &
                      (np.array(train_speed) == key[1]))
        }
    else:
        centroids = {label: train_x[np.array(train_y) == label].mean(axis=0)
                     for label in labels}

    predictions, distances, margins = [], [], []
    for index, x in enumerate(test_x):
        candidates = ([(label, centroids[(label, test_speed[index])])
                       for label in labels
                       if (label, test_speed[index]) in centroids]
                      if test_speed is not None and train_speed is not None
                      else [(label, centroids[label]) for label in labels])
        ranked = sorted((float(np.linalg.norm(x - centroid)), label)
                        for label, centroid in candidates)
        predictions.append(ranked[0][1])
        distances.append(ranked[0][0])
        margins.append(ranked[1][0] - ranked[0][0])
    return predictions, distances, margins


def main() -> int:
    parser = argparse.ArgumentParser()
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--manifest", type=Path,
                        default=project_root / "data" / "features" / "feature_manifest.csv")
    parser.add_argument("--output", type=Path,
                        default=project_root / "results" / "feature_baseline")
    args = parser.parse_args()
    with args.manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    feature_root = args.manifest.parent

    results: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    confusion: dict[tuple[str, str, str], int] = {}
    per_word_speed: dict[tuple[str, str, str], list[bool]] = {}
    for test_speaker in sorted({row["speaker_id"] for row in rows}):
        train = [row for row in rows if row["speaker_id"] != test_speaker]
        test = [row for row in rows if row["speaker_id"] == test_speaker]
        model_specs = [
            ("segmental_only", False, 0.0, False),
            ("tone_aware", True, 1.0, False),
            ("tone_weighted", True, 2.0, False),
            ("speed_conditioned_tone_aware", True, 1.0, True),
        ]
        for model_name, tone_aware, tone_weight, speed_conditioned in model_specs:
            train_x = np.stack([vector_from_npz(feature_root / row["feature_relative_path"], tone_aware)
                                for row in train])
            test_x = np.stack([vector_from_npz(feature_root / row["feature_relative_path"], tone_aware)
                               for row in test])
            if tone_aware and tone_weight != 1.0:
                # The final four dimensions are pitch mean/std/range and
                # voiced fraction. Weighting is applied after pooling and
                # before train-only standardization.
                train_x[:, -4:] *= tone_weight
                test_x[:, -4:] *= tone_weight
            center = train_x.mean(0)
            scale = train_x.std(0)
            scale[scale < 1e-8] = 1.0
            predictions, distances, margins = centroid_predictions(
                (train_x - center) / scale,
                [row["word"] for row in train],
                (test_x - center) / scale,
                [row["speaking_speed"] for row in test] if speed_conditioned else None,
                [row["speaking_speed"] for row in train] if speed_conditioned else None,
            )
            correct = sum(pred == row["word"] for pred, row in zip(predictions, test))
            summaries.append({"test_speaker": test_speaker, "model": model_name,
                              "train_count": len(train), "test_count": len(test),
                              "correct": correct, "accuracy": round(correct / len(test), 6)})
            for prediction, distance, margin, row in zip(predictions, distances, margins, test):
                error_type = "correct" if prediction == row["word"] else "word_confusion"
                confusion[(model_name, row["word"], prediction)] = (
                    confusion.get((model_name, row["word"], prediction), 0) + 1)
                key = (model_name, row["word"], row["speaking_speed"])
                per_word_speed.setdefault(key, []).append(prediction == row["word"])
                results.append({"test_speaker": test_speaker, "model": model_name,
                                "source_relative_path": row["source_relative_path"],
                                "word": row["word"], "prediction": prediction,
                                "correct": prediction == row["word"],
                                "error_type": error_type,
                                "nearest_distance": round(distance, 6),
                                "nearest_margin": round(margin, 6),
                                "speaking_speed": row["speaking_speed"],
                                "segment_number": row["segment_number"]})

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)
    with (args.output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader(); writer.writerows(summaries)
    with (args.output / "confusion_matrix.csv").open("w", newline="") as handle:
        fields = ["model", "true_word", "predicted_word", "count"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (model, true_word, predicted_word), count in sorted(confusion.items()):
            writer.writerow({"model": model, "true_word": true_word,
                             "predicted_word": predicted_word, "count": count})
    with (args.output / "error_analysis.csv").open("w", newline="") as handle:
        fields = list(results[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(row for row in results if not row["correct"])
    with (args.output / "per_word_speed.csv").open("w", newline="") as handle:
        fields = ["model", "word", "speaking_speed", "correct", "total", "accuracy"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (model, word, speed), values in sorted(per_word_speed.items()):
            writer.writerow({"model": model, "word": word, "speaking_speed": speed,
                             "correct": sum(values), "total": len(values),
                             "accuracy": round(sum(values) / len(values), 6)})

    for summary in summaries:
        print(summary)
    print(f"Predictions: {args.output / 'predictions.csv'}")
    print(f"Summary: {args.output / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
