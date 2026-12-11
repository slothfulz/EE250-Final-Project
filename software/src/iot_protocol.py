"""Hardware-independent TCP framing, MQTT payloads, and single-red-LED state."""
from __future__ import annotations

import json
import struct
import time
from dataclasses import dataclass
from typing import BinaryIO


MAX_AUDIO_BYTES = 16_000 * 2 * 15  # configurable safety ceiling: 15 seconds PCM-16


def encode_audio_frame(header: dict[str, object], payload: bytes, max_audio_bytes: int = MAX_AUDIO_BYTES) -> bytes:
    if len(payload) > max_audio_bytes:
        raise ValueError("audio payload exceeds configured limit")
    required = {"attempt_id", "target_word", "sample_rate", "bits", "channels", "payload_length"}
    if not required.issubset(header) or int(header["payload_length"]) != len(payload):
        raise ValueError("incomplete or inconsistent audio header")
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack(">I", len(header_bytes)) + header_bytes + payload


def _read_exact(handle: BinaryIO, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining:
        chunk = handle.read(remaining)
        if not chunk:
            raise ConnectionError("connection ended before complete frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def decode_audio_frame(handle: BinaryIO, max_audio_bytes: int = MAX_AUDIO_BYTES) -> tuple[dict[str, object], bytes]:
    header_length = struct.unpack(">I", _read_exact(handle, 4))[0]
    if header_length > 64 * 1024:
        raise ValueError("header exceeds configured limit")
    try:
        header = json.loads(_read_exact(handle, header_length))
    except json.JSONDecodeError as exc:
        raise ValueError("malformed JSON header") from exc
    payload_length = int(header.get("payload_length", -1))
    if payload_length < 0 or payload_length > max_audio_bytes:
        raise ValueError("invalid payload length")
    payload = _read_exact(handle, payload_length)
    if len(payload) != payload_length:
        raise ValueError("payload length mismatch")
    return header, payload


def target_payload(attempt_id: str, target_word: str) -> dict[str, object]:
    return {"attempt_id": attempt_id, "target_word": target_word}


def status_payload(attempt_id: str, status: str) -> dict[str, object]:
    return {"attempt_id": attempt_id, "status": status}


def feedback_payload(attempt_id: str, target_word: str, result: dict[str, object],
                     led_mode: str, blink_frequency_hz: float, thresholds_validated: bool = False) -> dict[str, object]:
    return {"attempt_id": attempt_id, "target_word": target_word,
            "status": "assessment_complete" if result.get("status") == "assessment_complete" else result.get("status"),
            "acoustic_similarity": result.get("acoustic_similarity"),
            "tonal_similarity": result.get("tonal_similarity"),
            "overall_similarity": result.get("overall_similarity"),
            "match_band": result.get("match_band", "unavailable"),
            "accepted": result.get("accepted", False),
            "acceptance_threshold": result.get("acceptance_threshold", 31.0),
            "feedback": result.get("feedback"), "led_mode": led_mode,
            "blink_frequency_hz": blink_frequency_hz, "thresholds_validated": thresholds_validated}


@dataclass
class LedController:
    # Recording and every score at/above 31 are solid red. Only lower scores blink.
    medium_threshold: float = 31.0
    fast_hz: float = 4.0
    error_pattern: str = "two_short_flashes"
    state: str = "idle"
    last_attempt_id: str | None = None
    _phase_started: float = 0.0

    def recording(self, attempt_id: str) -> dict[str, object]:
        """Keep the LED solid while the microphone/browser is recording."""
        if attempt_id != self.last_attempt_id:
            self._phase_started = time.monotonic()
            self.last_attempt_id = attempt_id
        self.state = "recording"
        return {"mode": "solid", "frequency_hz": 0.0, "on": True}

    def update(self, overall_similarity: float | None, attempt_id: str, valid: bool = True) -> dict[str, object]:
        if attempt_id != self.last_attempt_id:
            self._phase_started = time.monotonic()
            self.last_attempt_id = attempt_id
        if not valid or overall_similarity is None:
            self.state = "off"
            return {"mode": "off", "frequency_hz": 0.0, "on": False}
        if overall_similarity >= self.medium_threshold:
            self.state = "solid"
            return {"mode": "solid", "frequency_hz": 0.0, "on": True}
        self.state = "blink"
        return {"mode": "blink", "frequency_hz": self.fast_hz,
                "on": (time.monotonic() - self._phase_started) % (1 / self.fast_hz) < (0.5 / self.fast_hz)}
