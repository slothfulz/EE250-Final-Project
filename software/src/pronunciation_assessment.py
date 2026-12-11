"""Target-conditioned, reference-based pronunciation assessment.

Scores are similarity evidence, not probabilities of correct pronunciation.
The fluent reference set is never modified and learner recordings are never
added to it.
"""
from __future__ import annotations

import csv
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.acoustic_matching import dtw_distance, noise_floor_db, pitch_dtw_distance, speech_activity
from src.preprocessing import standardize
from src.pitch import f0_features
from scripts.extract_features import mfcc_features, read_audio


SUPPORTED_WORDS = ("come_here", "death", "good_afternoon", "good_morning", "water", "wachee")


@dataclass(frozen=True)
class AssessmentConfig:
    mfcc_count: int = 13
    frame_ms: int = 25
    hop_ms: int = 10
    top_k: int = 3
    dtw_window: float = 0.30
    segmental_weight: float = 1.0
    tonal_weight: float = 1.0
    similarity_tau: float = 1.0
    min_speech_fraction: float = 0.08
    max_noise_floor_db: float = -18.0
    # These are provisional match bands, not probabilities of correctness.
    acceptance_threshold: float = 31.0
    strong_match_threshold: float = 60.0


@dataclass
class AssessmentResult:
    target_word: str
    status: str
    acoustic_similarity: float | None
    tonal_similarity: float | None
    overall_similarity: float | None
    match_band: str
    accepted: bool
    acceptance_threshold: float
    acoustic_distance: float | None
    tonal_distance: float | None
    reference_count: int
    tonal_available: bool
    noise_floor_db: float | None
    speech_fraction: float | None
    warnings: list[str]
    feedback: str
    improvement_tips: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _relative_f0(pitch: np.ndarray) -> np.ndarray:
    """Keep voiced relative semitone contour and voiced confidence only."""
    return pitch.astype(float)


def _features(path: Path, config: AssessmentConfig) -> dict[str, object]:
    audio, rate = read_audio(path)
    mfcc = mfcc_features(audio, rate, config.mfcc_count,
                         frame_ms=config.frame_ms, hop_ms=config.hop_ms)
    mfcc = (mfcc - mfcc.mean(axis=0, keepdims=True)) / (mfcc.std(axis=0, keepdims=True) + 1e-6)
    delta = np.gradient(mfcc, axis=0) if len(mfcc) > 1 else np.zeros_like(mfcc)
    pitch, _ = f0_features(audio, rate, frame_ms=config.frame_ms, hop_ms=config.hop_ms)
    return {"audio": audio, "rate": rate, "segmental": np.concatenate((mfcc, delta), axis=1),
            "pitch": _relative_f0(pitch), "duration": len(audio) / rate}


def _trim_activity(audio: np.ndarray, rate: int) -> tuple[np.ndarray, float, float]:
    active, floor = speech_activity(audio, rate)
    if not active.any():
        return audio[:0], floor, 0.0
    frame = max(1, int(rate * .025)); hop = max(1, int(rate * .010))
    starts = np.flatnonzero(active) * hop
    ends = starts + frame
    start = max(0, int(starts[0] - .05 * rate))
    end = min(len(audio), int(ends[-1] + .05 * rate))
    return audio[start:end], floor, float(active.mean())


def _pair_distance(first: dict[str, object], second: dict[str, object], config: AssessmentConfig):
    seg_a, seg_b = first["segmental"], second["segmental"]
    pitch_a, pitch_b = first["pitch"], second["pitch"]
    seg = dtw_distance(seg_a, seg_b, radius_fraction=config.dtw_window).distance
    voiced_a = pitch_a[:, 1] > 0
    voiced_b = pitch_b[:, 1] > 0
    if voiced_a.sum() < 3 or voiced_b.sum() < 3:
        tone = None
    else:
        tone = pitch_dtw_distance(pitch_a, pitch_b, radius_fraction=config.dtw_window).distance
    return float(seg), None if tone is None else float(tone)


def _calibration(references: list[tuple[dict[str, object], str]], config: AssessmentConfig):
    segmental, tonal = [], []
    for i, (first, first_group) in enumerate(references):
        for second, second_group in references[i + 1:]:
            if first_group == second_group:
                continue
            seg, tone = _pair_distance(first, second, config)
            segmental.append(seg)
            if tone is not None:
                tonal.append(tone)
    return (max(float(np.median(segmental)), 1e-6) if segmental else 1.0,
            max(float(np.median(tonal)), 1e-6) if tonal else 1.0)


def _score(distance: float, scale: float, tau: float) -> float:
    return float(np.clip(100 * np.exp(-(distance / scale) / tau), 0, 100))


def _match_band(overall: float | None, config: AssessmentConfig) -> tuple[str, bool]:
    """Classify relative similarity without calling it linguistic correctness."""
    if overall is None:
        return "unavailable", False
    if overall >= config.strong_match_threshold:
        return "strong_match", True
    if overall >= config.acceptance_threshold:
        return "preliminary_match", True
    return "below_threshold", False


def _coaching(acoustic: float | None, tonal: float | None, overall: float | None,
              warnings: list[str], noise_floor: float | None,
              speech_fraction: float | None, max_noise_floor_db: float = -18.0,
              acceptance_threshold: float = 31.0,
              strong_match_threshold: float = 60.0) -> tuple[str, list[str]]:
    """Return cautious, actionable coaching grounded in measured evidence."""
    tips: list[str] = []
    if "insufficient_speech" in warnings:
        return ("The recording did not contain enough speech for reliable assessment.", [
            "Record one complete, continuous utterance rather than a partial word.",
            "Move closer to the microphone and speak clearly at a natural volume.",
        ])
    if "missing_reference_templates" in warnings:
        return ("The recording could not be compared because reference recordings are missing.", [
            "Add verified reference recordings for this target before assessing it.",
        ])

    if noise_floor is not None and noise_floor > max_noise_floor_db:
        tips.append("Reduce background noise and keep the microphone closer to your mouth.")
    elif noise_floor is not None:
        tips.append("Background noise was not flagged as the main issue in this recording.")

    if speech_fraction is not None and speech_fraction < 0.50:
        tips.append("Use a more continuous delivery with fewer pauses or silent sections.")

    if tonal is None:
        tips.append("Tonal similarity was not measured; use a clearly voiced delivery rather than whispering, and hold the voiced vowel long enough for its pitch contour to be tracked.")
    elif tonal < (acoustic or 0):
        tips.append("Replay the reference and imitate its rise-and-fall pitch contour, especially across the stressed syllable.")

    if overall is not None and overall < acceptance_threshold:
        summary = f"The recording is below the preliminary match threshold of {acceptance_threshold:.0f}."
        tips.append("Replay the reference and compare your timing, syllable shape, and overall sound; the system did not isolate one specific cause.")
    elif overall is not None and overall < strong_match_threshold:
        summary = "The recording meets the preliminary acoustic-match band."
        tips.append("You are getting closer. Replay the reference and refine timing, vowel shape, and pitch contour.")
    elif overall is not None:
        summary = "The recording is a strong relative acoustic match to the selected fluent references."
        tips.append("Keep this delivery and continue refining the reference speaker's timing and tonal contour.")
    else:
        summary = "Listen to the reference recording and try the target word again."

    if "tonal_assessment_unavailable" in warnings:
        summary += " Tonal similarity was unavailable, so this result should not be interpreted as a tonal error."
    return summary, tips


def assess_wav(learner_wav: Path, target_word: str, reference_manifest: Path,
               reference_root: Path | None = None, config: AssessmentConfig | None = None) -> AssessmentResult:
    config = config or AssessmentConfig()
    if target_word not in SUPPORTED_WORDS:
        raise ValueError(f"Unsupported target word: {target_word}")
    with tempfile.TemporaryDirectory(prefix="linguasense_assess_") as temporary:
        standardized = standardize(learner_wav, Path(temporary) / "learner.wav")
        audio, rate = read_audio(standardized)
        trimmed, floor, speech_fraction = _trim_activity(audio, rate)
        warnings: list[str] = []
        if len(trimmed) / rate < .25 or speech_fraction < config.min_speech_fraction:
            warnings.append("insufficient_speech")
        if floor > config.max_noise_floor_db:
            warnings.append("excessive_background_noise")
        if warnings and "insufficient_speech" in warnings:
            feedback, tips = _coaching(None, None, None, warnings, floor, speech_fraction,
                                       max_noise_floor_db=config.max_noise_floor_db,
                                       acceptance_threshold=config.acceptance_threshold,
                                       strong_match_threshold=config.strong_match_threshold)
            return AssessmentResult(target_word, "invalid_audio", None, None, None,
                                    "unavailable", False, config.acceptance_threshold,
                                    None, None, 0, False,
                                    floor, speech_fraction, warnings, feedback, tips)
        trimmed_path = Path(temporary) / "trimmed.wav"
        from scipy.io import wavfile
        wavfile.write(trimmed_path, rate,
                      np.clip(trimmed * 32767, -32768, 32767).astype(np.int16))
        learner = _features(trimmed_path, config)

    with reference_manifest.open(newline="") as handle:
        manifest_rows = [row for row in csv.DictReader(handle) if row["word"] == target_word]
    if reference_root is None:
        reference_root = reference_manifest.parent.parent / "preprocessed_16k_mono"
    if not manifest_rows:
        warnings.append("missing_reference_templates")
        feedback, tips = _coaching(None, None, None, warnings, floor, speech_fraction,
                                   max_noise_floor_db=config.max_noise_floor_db,
                                   acceptance_threshold=config.acceptance_threshold,
                                   strong_match_threshold=config.strong_match_threshold)
        return AssessmentResult(target_word, "missing_references", None, None, None,
                                "unavailable", False, config.acceptance_threshold,
                                None, None, 0, False,
                                floor, speech_fraction, warnings, feedback, tips)

    references = []
    for row in manifest_rows:
        path = reference_root / row["source_relative_path"]
        if path.exists():
            references.append((_features(path, config), f"{row['word']}|{row['speaker_id']}|{row['speaking_speed']}|{row['recording_variant']}"))
    if not references:
        warnings.append("missing_reference_templates")
        feedback, tips = _coaching(None, None, None, warnings, floor, speech_fraction,
                                   max_noise_floor_db=config.max_noise_floor_db,
                                   acceptance_threshold=config.acceptance_threshold,
                                   strong_match_threshold=config.strong_match_threshold)
        return AssessmentResult(target_word, "missing_references", None, None, None,
                                "unavailable", False, config.acceptance_threshold,
                                None, None, 0, False,
                                floor, speech_fraction, warnings, feedback, tips)

    seg_scale, tone_scale = _calibration(references, config)
    distances = [_pair_distance(learner, reference, config) for reference, _ in references]
    selected = sorted(distances, key=lambda pair: pair[0])[:max(1, config.top_k)]
    acoustic_distance = float(np.mean([pair[0] for pair in selected]))
    tonal_distances = [pair[1] for pair in selected if pair[1] is not None]
    tonal_distance = float(np.mean(tonal_distances)) if tonal_distances else None
    acoustic_similarity = _score(acoustic_distance, seg_scale, config.similarity_tau)
    tonal_similarity = _score(tonal_distance, tone_scale, config.similarity_tau) if tonal_distance is not None else None
    if tonal_similarity is None:
        warnings.append("tonal_assessment_unavailable")
        overall_similarity = acoustic_similarity
    else:
        overall_similarity = (config.segmental_weight * acoustic_similarity + config.tonal_weight * tonal_similarity) / (config.segmental_weight + config.tonal_weight)
    match_band, accepted = _match_band(overall_similarity, config)
    feedback, tips = _coaching(acoustic_similarity, tonal_similarity, overall_similarity, warnings,
                               floor, speech_fraction,
                               max_noise_floor_db=config.max_noise_floor_db,
                               acceptance_threshold=config.acceptance_threshold,
                               strong_match_threshold=config.strong_match_threshold)
    return AssessmentResult(target_word, "assessment_complete", acoustic_similarity, tonal_similarity,
                            overall_similarity, match_band, accepted, config.acceptance_threshold,
                            acoustic_distance, tonal_distance, len(references),
                            tonal_similarity is not None, floor, speech_fraction, warnings,
                            feedback, tips)
