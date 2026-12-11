import numpy as np

from src.metadata import parse_filename
from src.segmentation import propose_segments
from src.acoustic_matching import noise_floor_db, speech_activity, dtw_distance


def test_filename_parser():
    assert parse_filename(__import__('pathlib').Path('W01_S02_fast.wav'))['speaker_id'] == 's02'


def test_energy_segmentation_finds_two_bursts():
    rate = 16000
    silence = np.zeros(rate // 5)
    burst = np.ones(rate // 3) * .2
    audio = np.concatenate([silence, burst, silence, burst, silence])
    segments = propose_segments(audio, rate, min_speech_ms=100, merge_gap_ms=100)
    assert len(segments) == 2
    assert all(segment.end > segment.start for segment in segments)


def test_noise_floor_and_activity_are_adaptive():
    rng = np.random.default_rng(7)
    rate = 16000
    audio = rng.normal(0, .002, rate)
    audio[rate // 3:rate // 2] += .05
    floor = noise_floor_db(audio, rate)
    activity, _ = speech_activity(audio, rate)
    assert floor < -35
    assert activity.mean() < 0.8


def test_constrained_dtw_is_finite_for_different_lengths():
    rng = np.random.default_rng(3)
    result = dtw_distance(rng.normal(size=(30, 8)), rng.normal(size=(45, 8)))
    assert np.isfinite(result.distance)
    assert result.path_length > 0
