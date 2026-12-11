import io
import json
import struct
from pathlib import Path

import numpy as np
from scipy.io import wavfile
import pytest

from src.iot_protocol import LedController, decode_audio_frame, encode_audio_frame, feedback_payload
from src.pronunciation_assessment import AssessmentConfig, assess_wav
from src.validation import create_metadata_template
from scripts.run_dashboard import reference_path


def test_similarity_boundaries_and_monotonicity():
    from src.pronunciation_assessment import _score
    assert _score(0, 1, 1) == pytest.approx(100)
    assert 0 < _score(2, 1, 1) < _score(1, 1, 1) < 100


def test_match_bands_use_preliminary_threshold():
    from src.pronunciation_assessment import AssessmentConfig, _match_band
    config = AssessmentConfig()
    assert _match_band(None, config) == ("unavailable", False)
    assert _match_band(30.9, config) == ("below_threshold", False)
    assert _match_band(31.0, config) == ("preliminary_match", True)
    assert _match_band(60.0, config) == ("strong_match", True)


def test_tcp_frame_handles_partial_reads():
    header = {"attempt_id": "a1", "target_word": "wachee", "sample_rate": 16000,
              "bits": 16, "channels": 1, "payload_length": 4}
    frame = encode_audio_frame(header, b"abcd")

    class Partial(io.BytesIO):
        def read(self, size=-1):
            return super().read(min(size, 2))

    actual_header, payload = decode_audio_frame(Partial(frame))
    assert actual_header["attempt_id"] == "a1"
    assert payload == b"abcd"


def test_tcp_frame_rejects_bad_payload_length():
    header = {"attempt_id": "a1", "target_word": "water", "sample_rate": 16000,
              "bits": 16, "channels": 1, "payload_length": 4}
    with pytest.raises(ValueError):
        encode_audio_frame(header, b"abc")


def test_led_thresholds_and_attempt_reset():
    led = LedController()
    assert led.recording("a")["mode"] == "solid"
    assert led.update(60, "a")["mode"] == "solid"
    assert led.update(31, "a")["mode"] == "solid"
    assert led.update(30.9, "a")["mode"] == "blink"
    assert led.update(None, "b", valid=False)["mode"] == "off"


def test_feedback_payload_keeps_attempt_id():
    result = {"status": "assessment_complete", "acoustic_similarity": 80,
              "tonal_similarity": 60, "overall_similarity": 70,
              "feedback": "try again"}
    payload = feedback_payload("a2", "come_here", result, "slow_blink", 1.0)
    assert payload["attempt_id"] == "a2"
    assert payload["thresholds_validated"] is False
    assert payload["acceptance_threshold"] == 31.0
    assert payload["accepted"] is False


def test_validation_template_and_isolation(tmp_path: Path):
    path = tmp_path / "validation.csv"
    create_metadata_template(path, rows=2)
    rows = path.read_text().splitlines()
    assert rows[0].startswith("sample_id,target_word")
    assert len(rows) == 3


def test_assessment_rejects_invalid_target(tmp_path: Path):
    audio = tmp_path / "x.wav"
    wavfile.write(audio, 16000, np.zeros(16000, dtype=np.int16))
    with pytest.raises(ValueError):
        assess_wav(audio, "not_a_word", tmp_path / "missing.csv")


def test_reference_path_uses_manifest_and_target(tmp_path: Path):
    root = tmp_path / "references"
    (root / "wachee").mkdir(parents=True)
    reference = root / "wachee" / "wachee_spk01.wav"
    reference.write_bytes(b"RIFF-test")
    manifest = tmp_path / "features" / "feature_manifest.csv"
    manifest.parent.mkdir()
    manifest.write_text(
        "source_relative_path,word\n"
        "wachee/wachee_spk01.wav,wachee\n"
        "missing.wav,water\n"
    )
    assert reference_path(manifest, root, "wachee") == reference
    with pytest.raises(FileNotFoundError):
        reference_path(manifest, root, "water")
