"""Bounded TCP audio receiver using the LinguaSense framed audio protocol."""
from __future__ import annotations

import socket
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from src.iot_protocol import decode_audio_frame


def receive_one(connection: socket.socket, output_dir: Path, timeout_seconds: float = 10.0) -> tuple[dict[str, object], Path]:
    connection.settimeout(timeout_seconds)
    header, payload = decode_audio_frame(connection.makefile("rb"))
    target = output_dir / f"{header['attempt_id']}.wav"
    output_dir.mkdir(parents=True, exist_ok=True)
    if int(header.get("bits", 0)) != 16 or int(header.get("channels", 0)) != 1:
        raise ValueError("receiver currently accepts only mono PCM-16")
    wavfile.write(target, int(header["sample_rate"]),
                  np.frombuffer(payload, dtype="<i2"))
    return header, target


def serve_once(host: str, port: int, output_dir: Path, timeout_seconds: float = 10.0):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port)); server.listen(1)
        connection, _ = server.accept()
        with connection:
            return receive_one(connection, output_dir, timeout_seconds)
