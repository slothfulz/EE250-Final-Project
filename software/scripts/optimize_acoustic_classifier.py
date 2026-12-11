#!/usr/bin/env python3
"""Grouped/nested evaluation and staged optimization for LinguaSense.

The outer split is leave-one-speaker-out. Inside each outer training speaker,
three-fold stratified grouped CV selects settings. All feature normalization,
template construction, and distance scaling are fitted on the inner-train
portion only. The script writes folds, configurations, predictions, metrics,
and a dataset audit for reproducibility.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.acoustic_matching import dtw_distance, pitch_dtw_distance
from scripts.extract_features import mfcc_features, read_audio
from src.pitch import f0_features


WORDS = ("come_here", "death", "good_afternoon", "good_morning", "water", "wachee")
MFCC_COUNTS = (8, 13, 20, 26)
FRAME_MS = (20, 25, 30)
HOP_MS = (5, 10, 15)
DTW_WINDOWS = (0.10, 0.20, 0.30, 0.50, None)


@dataclass(frozen=True)
class Config:
    mfcc_count: int = 13
    normalization: str = "cmvn"
    delta_mode: str = "delta"
    frame_ms: int = 25
    hop_ms: int = 10
    dtw_window: float | None = 0.30
    path_normalized: bool = True
    segmental_weight: float = 1.0
    tonal_weight: float = 1.0
    temporal_weight: float = 0.0
    top_k: int = 1
    speed_penalty: float = 0.0
    strict_speed: bool = False
    model: str = "centroid"


def group_id(row: dict[str, str]) -> str:
    return "|".join((row["word"], row["speaker_id"], row["speaking_speed"], row["recording_variant"]))


def grouped_stratified_folds(rows: list[dict[str, str]], n_folds: int = 3) -> list[list[str]]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["word"]].append(group_id(row))
    folds = [[] for _ in range(n_folds)]
    for word in WORDS:
        for index, group in enumerate(sorted(set(groups[word]))):
            folds[index % n_folds].append(group)
    return folds


def audit_rows(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    counts = defaultdict(int)
    for row in rows:
        counts[group_id(row)] += 1
    return [{"group_id": group, "segments": count,
             "word": group.split("|")[0], "speaker_id": group.split("|")[1],
             "speaking_speed": group.split("|")[2], "recording_variant": group.split("|")[3]}
            for group, count in sorted(counts.items())]


def normalize_mfcc(mfcc: np.ndarray, mode: str) -> np.ndarray:
    if mode == "cmn":
        return mfcc - mfcc.mean(axis=0, keepdims=True)
    if mode == "cmvn":
        return (mfcc - mfcc.mean(axis=0, keepdims=True)) / (mfcc.std(axis=0, keepdims=True) + 1e-6)
    raise ValueError(f"unknown normalization: {mode}")


def feature_for(row: dict[str, str], wav_root: Path, config: Config, raw_cache) -> dict[str, np.ndarray | float]:
    path = wav_root / row["source_relative_path"]
    raw_key = (str(path), config.frame_ms, config.hop_ms)
    if raw_key not in raw_cache:
        audio, rate = read_audio(path)
        raw_cache[raw_key] = (audio,
                              mfcc_features(audio, rate, 26, frame_ms=config.frame_ms, hop_ms=config.hop_ms),
                              f0_features(audio, rate, frame_ms=config.frame_ms, hop_ms=config.hop_ms)[0],
                              rate)
    audio, all_mfcc, pitch, rate = raw_cache[raw_key]
    mfcc = normalize_mfcc(all_mfcc[:, :config.mfcc_count], config.normalization)
    delta = np.gradient(mfcc, axis=0) if len(mfcc) > 1 else np.zeros_like(mfcc)
    delta2 = np.gradient(delta, axis=0) if len(delta) > 1 else np.zeros_like(delta)
    if config.delta_mode == "none":
        segmental = mfcc
    elif config.delta_mode == "delta":
        segmental = np.concatenate((mfcc, delta), axis=1)
    elif config.delta_mode == "delta_delta":
        segmental = np.concatenate((mfcc, delta, delta2), axis=1)
    else:
        raise ValueError(config.delta_mode)
    return {"segmental": segmental, "pitch": pitch, "duration": len(audio) / rate}


def pooled_vector(features: dict[str, np.ndarray | float], tone: bool = True) -> np.ndarray:
    segmental = features["segmental"]
    assert isinstance(segmental, np.ndarray)
    parts = [segmental.mean(0), segmental.std(0)]
    if tone:
        pitch = features["pitch"]
        assert isinstance(pitch, np.ndarray)
        parts.append(np.array([pitch[:, 0].mean(), pitch[:, 0].std(), pitch[:, 1].mean()]))
    return np.concatenate(parts).astype(float)


def fit_scale(vectors: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    x = np.stack(vectors)
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1.0
    return center, scale


def centroid_predict(train_rows, test_rows, feature_cache, config: Config):
    train_vectors = [pooled_vector(feature_cache[id(row)], tone=config.tonal_weight > 0) for row in train_rows]
    test_vectors = [pooled_vector(feature_cache[id(row)], tone=config.tonal_weight > 0) for row in test_rows]
    center, scale = fit_scale(train_vectors)
    train_x = (np.stack(train_vectors) - center) / scale
    test_x = (np.stack(test_vectors) - center) / scale
    labels = sorted(set(row["word"] for row in train_rows))
    centroids = {label: train_x[[row["word"] == label for row in train_rows]].mean(0) for label in labels}
    predictions = []
    for vector in test_x:
        predictions.append(min(labels, key=lambda label: float(np.linalg.norm(vector - centroids[label]))))
    return predictions


def pair_components(first, second, config: Config):
    a, b = first, second
    return (dtw_value(a["segmental"], b["segmental"], config),
            pitch_value(a["pitch"], b["pitch"], config),
            abs(np.log(float(a["duration"]) / float(b["duration"]))))


def component_scales(train_rows, feature_cache, config: Config, distance_cache) -> tuple[float, float, float]:
    pairs = [(train_rows[i], train_rows[j]) for i in range(len(train_rows)) for j in range(i)]
    values = [[], [], []]
    for first, second in pairs:
        key = (config_id(config), min(id(first), id(second)), max(id(first), id(second)))
        if key not in distance_cache:
            distance_cache[key] = pair_components(feature_cache[id(first)], feature_cache[id(second)], config)
        for index, value in enumerate(distance_cache[key]):
            values[index].append(value)
    return tuple(max(float(np.median(v)), 1e-6) for v in values)


def dtw_value(first, second, config: Config) -> float:
    first = downsample_sequence(first)
    second = downsample_sequence(second)
    radius = 0.35 if config.dtw_window is None else config.dtw_window
    match = dtw_distance(first, second, radius_fraction=radius)
    return match.distance if config.path_normalized else match.distance * match.path_length


def pitch_value(first, second, config: Config) -> float:
    first = downsample_sequence(first)
    second = downsample_sequence(second)
    radius = 0.35 if config.dtw_window is None else config.dtw_window
    match = pitch_dtw_distance(first, second, radius_fraction=radius)
    return match.distance if config.path_normalized else match.distance * match.path_length


def downsample_sequence(sequence: np.ndarray, maximum: int = 32) -> np.ndarray:
    """Bound DTW cost while retaining the full utterance contour."""
    if len(sequence) <= maximum:
        return sequence
    indices = np.linspace(0, len(sequence) - 1, maximum).astype(int)
    return sequence[indices]


def template_predict(train_rows, test_rows, feature_cache, config: Config, distance_cache):
    scales = component_scales(train_rows, feature_cache, config, distance_cache)
    labels = sorted(set(row["word"] for row in train_rows))
    predictions = []
    for test in test_rows:
        scored = []
        for label in labels:
            refs = [row for row in train_rows if row["word"] == label]
            if config.strict_speed:
                refs = [row for row in refs if row["speaking_speed"] == test["speaking_speed"]]
            if not refs:
                # Strict speed is a preference only when the training fold
                # contains that word/speed. Never drop a class from scoring.
                refs = [row for row in train_rows if row["word"] == label]
            distances = []
            for ref in refs:
                key = (config_id(config), min(id(test), id(ref)), max(id(test), id(ref)))
                if key not in distance_cache:
                    distance_cache[key] = pair_components(feature_cache[id(test)], feature_cache[id(ref)], config)
                seg, tone, temporal = (distance_cache[key][0] / scales[0],
                                       distance_cache[key][1] / scales[1],
                                       distance_cache[key][2] / scales[2])
                speed_penalty = config.speed_penalty * (test["speaking_speed"] != ref["speaking_speed"])
                distances.append(config.segmental_weight * seg + config.tonal_weight * tone +
                                 config.temporal_weight * temporal + speed_penalty)
            scored.append((float(np.mean(sorted(distances)[:config.top_k])), label))
        predictions.append(min(scored)[1])
    return predictions


def metrics(rows: list[dict[str, str]], predictions: list[str]) -> dict[str, object]:
    labels = sorted(set(row["word"] for row in rows) | set(predictions))
    per_class = {}
    precisions, recalls, f1s = [], [], []
    for label in labels:
        tp = sum(p == label and r["word"] == label for r, p in zip(rows, predictions))
        fp = sum(p == label and r["word"] != label for r, p in zip(rows, predictions))
        fn = sum(p != label and r["word"] == label for r, p in zip(rows, predictions))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
        precisions.append(precision); recalls.append(recall); f1s.append(f1)
    return {"accuracy": float(np.mean([p == r["word"] for r, p in zip(rows, predictions)])),
            "macro_precision": float(np.mean(precisions)), "macro_recall": float(np.mean(recalls)),
            "macro_f1": float(np.mean(f1s)), "balanced_accuracy": float(np.mean(recalls)),
            "worst_class_recall": float(min(recalls)), "per_class": per_class}


def evaluate(rows, feature_cache, config, folds=None, distance_cache=None):
    if distance_cache is None:
        distance_cache = {}
    if config.model == "centroid":
        predict = centroid_predict
    else:
        predict = template_predict
    fold_rows = []
    all_predictions = []
    if folds is None:
        folds = [rows]
    for fold in folds:
        test_groups = set(fold)
        test = [row for row in rows if group_id(row) in test_groups]
        train = [row for row in rows if group_id(row) not in test_groups]
        predictions = (predict(train, test, feature_cache, config, distance_cache)
                       if config.model != "centroid" else predict(train, test, feature_cache, config))
        fold_rows.extend(test); all_predictions.extend(predictions)
    return metrics(fold_rows, all_predictions), fold_rows, all_predictions


def config_id(config: Config) -> str:
    return hashlib.sha1(json.dumps(asdict(config), sort_keys=True).encode()).hexdigest()[:12]


def write_csv(path: Path, rows: list[dict[str, object]]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-summary", type=Path)
    args = parser.parse_args()
    with args.manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    wav_root = args.manifest.parent.parent / "preprocessed_16k_mono"
    groups = audit_rows(rows)
    write_csv(args.output / "recording_group_audit.csv", groups)
    folds_rows = []
    outer_speakers = sorted({row["speaker_id"] for row in rows})
    for speaker in outer_speakers:
        outer_train = [row for row in rows if row["speaker_id"] != speaker]
        for fold_number, fold_groups in enumerate(grouped_stratified_folds(outer_train), 1):
            for row in outer_train:
                folds_rows.append({"split": "inner_validation", "outer_test_speaker": speaker,
                                   "fold": fold_number, "group_id": group_id(row),
                                   "source_relative_path": row["source_relative_path"],
                                   "word": row["word"], "speaker_id": row["speaker_id"]})
        for row in rows:
            if row["speaker_id"] == speaker:
                folds_rows.append({"split": "outer_test", "outer_test_speaker": speaker,
                                   "fold": "loso", "group_id": group_id(row),
                                   "source_relative_path": row["source_relative_path"],
                                   "word": row["word"], "speaker_id": row["speaker_id"]})
    write_csv(args.output / "fold_assignments.csv", folds_rows)

    feature_cache = {}
    cache_by_config = {}
    distance_cache_by_config = {}
    raw_cache = {}
    def get_cache(config):
        key = asdict(config)
        key.pop("model", None)
        key = json.dumps(key, sort_keys=True)
        if key not in cache_by_config:
            cache_by_config[key] = {id(row): feature_for(row, wav_root, config, raw_cache) for row in rows}
        return cache_by_config[key]

    search_rows = []
    def inner_score(config, outer_train):
        cache = get_cache(config)
        distance_cache = distance_cache_by_config.setdefault(config_id(config), {})
        fold_groups = grouped_stratified_folds(outer_train)
        scores = []
        for validation_groups in fold_groups:
            score, _, _ = evaluate(outer_train, cache, config, [validation_groups], distance_cache)
            scores.append(score["macro_f1"])
        return float(np.mean(scores))

    # Stage 1: pooled features explore MFCC counts, normalization, deltas,
    # frame/hop defaults, then Stage 2 explores all requested frame/hop pairs.
    stage1 = [Config(mfcc_count=m, normalization=n, delta_mode=d, model="centroid")
              for m in MFCC_COUNTS for n in ("cmn", "cmvn") for d in ("none", "delta", "delta_delta")]
    stage2 = [Config(mfcc_count=m, normalization=n, delta_mode=d, frame_ms=f, hop_ms=h, model="centroid")
              for m, n, d in [(13, "cmvn", "delta"), (20, "cmvn", "delta_delta"), (8, "cmn", "delta")]
              for f in FRAME_MS for h in HOP_MS]
    feature_candidates = stage1 + stage2
    for outer_speaker in outer_speakers:
        outer_train = [row for row in rows if row["speaker_id"] != outer_speaker]
        for stage, candidates in ((1, stage1), (2, stage2)):
            for config in candidates:
                score = inner_score(config, outer_train)
                search_rows.append({"outer_test_speaker": outer_speaker, "stage": stage,
                                    "config_id": config_id(config), "config": json.dumps(asdict(config), sort_keys=True),
                                    "inner_macro_f1": round(score, 6)})

    best_by_speaker = {}
    for speaker in outer_speakers:
        candidates = [r for r in search_rows if r["outer_test_speaker"] == speaker]
        best = max(candidates, key=lambda r: float(r["inner_macro_f1"]))
        best_by_speaker[speaker] = Config(**json.loads(best["config"]))
    write_csv(args.output / "search_results.csv", search_rows)
    selected_config_rows = [
        {"outer_test_speaker": speaker, "selection_stage": "feature_centroid",
         "config_id": config_id(config), "config": json.dumps(asdict(config), sort_keys=True)}
        for speaker, config in best_by_speaker.items()
    ]

    # Stage 3: a small, staged DTW search covers all requested DTW axes without
    # selecting on the held-out speaker. Values are deliberately auditable.
    dtw_candidates = []
    for window in DTW_WINDOWS:
        dtw_candidates.append(Config(mfcc_count=13, normalization="cmvn", delta_mode="delta",
                                     dtw_window=window, path_normalized=True,
                                     segmental_weight=1.0, tonal_weight=1.0,
                                     temporal_weight=0.25, top_k=3, speed_penalty=0.10,
                                     model="template"))
    for top_k in (1, 5):
        dtw_candidates.append(Config(mfcc_count=13, normalization="cmvn", delta_mode="delta",
                                     dtw_window=0.30, path_normalized=True,
                                     segmental_weight=1.0, tonal_weight=1.0,
                                     temporal_weight=0.25, top_k=top_k, speed_penalty=0.10,
                                     model="template"))
    for tonal_weight, temporal_weight in ((0.5, 0.25), (2.0, 0.25), (1.0, 0.0)):
        dtw_candidates.append(Config(mfcc_count=13, normalization="cmvn", delta_mode="delta",
                                     dtw_window=0.30, path_normalized=True,
                                     segmental_weight=1.0, tonal_weight=tonal_weight,
                                     temporal_weight=temporal_weight, top_k=3,
                                     speed_penalty=0.10, model="template"))
    for penalty, strict in ((0.0, False), (0.25, False), (0.0, True)):
        dtw_candidates.append(Config(mfcc_count=13, normalization="cmvn", delta_mode="delta",
                                     dtw_window=0.30, path_normalized=True,
                                     segmental_weight=1.0, tonal_weight=1.0,
                                     temporal_weight=0.25, top_k=3, speed_penalty=penalty,
                                     strict_speed=strict, model="template"))
    for normalized in (False,):
        dtw_candidates.append(Config(mfcc_count=13, normalization="cmvn", delta_mode="delta",
                                     dtw_window=0.30, path_normalized=normalized,
                                     segmental_weight=1.0, tonal_weight=1.0,
                                     temporal_weight=0.25, top_k=3, speed_penalty=0.10,
                                     model="template"))
    for outer_speaker in outer_speakers:
        outer_train = [row for row in rows if row["speaker_id"] != outer_speaker]
        for config in dtw_candidates:
            score = inner_score(config, outer_train)
            search_rows.append({"outer_test_speaker": outer_speaker, "stage": 3,
                                "config_id": config_id(config), "config": json.dumps(asdict(config), sort_keys=True),
                                "inner_macro_f1": round(score, 6)})
    write_csv(args.output / "search_results.csv", search_rows)

    predictions = []
    metric_rows = []
    selected_template_rows = []
    for outer_speaker in outer_speakers:
        outer_train = [row for row in rows if row["speaker_id"] != outer_speaker]
        outer_test = [row for row in rows if row["speaker_id"] == outer_speaker]
        candidates = [r for r in search_rows if r["outer_test_speaker"] == outer_speaker and r["stage"] == 3]
        selected = Config(**json.loads(max(candidates, key=lambda r: float(r["inner_macro_f1"]))["config"]))
        selected_template_rows.append({"outer_test_speaker": outer_speaker, "selection_stage": "template_dtw",
                                       "config_id": config_id(selected),
                                       "config": json.dumps(asdict(selected), sort_keys=True)})
        cache = get_cache(selected)
        distance_cache = distance_cache_by_config.setdefault(config_id(selected), {})
        predict = centroid_predict if selected.model == "centroid" else template_predict
        preds = (predict(outer_train, outer_test, cache, selected, distance_cache)
                 if selected.model != "centroid" else predict(outer_train, outer_test, cache, selected))
        test_rows = outer_test
        score = metrics(test_rows, preds)
        metric_rows.append({"evaluation": "optimized_template_loso", "test_speaker": outer_speaker,
                            "config_id": config_id(selected), **{k: v for k, v in score.items() if k != "per_class"}})
        for row, pred in zip(test_rows, preds):
            predictions.append({"evaluation": "optimized_template_loso", "test_speaker": outer_speaker,
                                "source_relative_path": row["source_relative_path"], "group_id": group_id(row),
                                "word": row["word"], "prediction": pred,
                                "correct": pred == row["word"], "speaking_speed": row["speaking_speed"],
                                "segment_number": row["segment_number"], "config_id": config_id(selected)})
    selected_config_rows.extend(selected_template_rows)
    write_csv(args.output / "selected_configs.csv", selected_config_rows)
    all_rows = [{"word": row["word"], "speaking_speed": row["speaking_speed"]} for row in predictions]
    all_preds = [row["prediction"] for row in predictions]
    overall = metrics(all_rows, all_preds)
    metric_rows.append({"evaluation": "optimized_template_loso", "test_speaker": "all",
                        "config_id": "multiple", **{k: v for k, v in overall.items() if k != "per_class"}})
    class_rows = []
    speed_rows = []
    for word, values in overall["per_class"].items():
        class_rows.append({"evaluation": "optimized_template_loso", "word": word, **values})
    for speed in sorted({row["speaking_speed"] for row in all_rows}):
        indices = [i for i, row in enumerate(all_rows) if row["speaking_speed"] == speed]
        speed_score = metrics([all_rows[i] for i in indices], [all_preds[i] for i in indices])
        speed_rows.append({"evaluation": "optimized_template_loso", "speaking_speed": speed,
                           **{k: v for k, v in speed_score.items() if k != "per_class"}})
    confusion_rows = []
    for true_word in WORDS:
        for predicted_word in WORDS:
            count = sum(row["word"] == true_word and row["prediction"] == predicted_word for row in predictions)
            confusion_rows.append({"evaluation": "optimized_template_loso", "true_word": true_word,
                                   "predicted_word": predicted_word, "count": count})
    write_csv(args.output / "optimized_metrics.csv", metric_rows)
    write_csv(args.output / "per_class_metrics.csv", class_rows)
    write_csv(args.output / "per_speed_metrics.csv", speed_rows)
    write_csv(args.output / "confusion_matrix.csv", confusion_rows)
    write_csv(args.output / "optimized_predictions.csv", predictions)
    if args.baseline_summary and args.baseline_summary.exists():
        baseline_rows = list(csv.DictReader(args.baseline_summary.open(newline="")))
        comparison = [{"evaluation": "original_feature_baseline", **row} for row in baseline_rows]
        comparison.append({"evaluation": "optimized_template_loso", "test_speaker": "all",
                           "accuracy": overall["accuracy"], "macro_f1": overall["macro_f1"]})
        write_csv(args.output / "baseline_comparison.csv", comparison)
    with (args.output / "search_space.json").open("w") as handle:
        json.dump({"mfcc_counts": MFCC_COUNTS, "frame_ms": FRAME_MS, "hop_ms": HOP_MS,
                   "dtw_windows": DTW_WINDOWS, "delta_modes": ["none", "delta", "delta_delta"],
                   "normalizations": ["cmn", "cmvn"], "f0_strategy": "utterance median-relative semitone contour",
                   "note": "Staged candidates are evaluated only in inner grouped CV."}, handle, indent=2)
    print(f"Groups: {len(groups)}; rows: {len(rows)}")
    print(f"Results: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
