from __future__ import annotations

import shutil
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly


def wav_is_compliant(path: Path, sample_rate: int = 16000, channels: int = 1, bits: int = 16) -> bool:
    try:
        with wave.open(str(path), "rb") as handle:
            return (handle.getframerate() == sample_rate and handle.getnchannels() == channels
                    and handle.getsampwidth() * 8 == bits and handle.getcomptype() == "NONE")
    except (wave.Error, OSError):
        return False


def standardize(path: Path, destination: Path, sample_rate: int = 16000) -> Path:
    """Create a PCM-16 mono WAV copy, preserving compliant files byte-for-byte."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".wav" and wav_is_compliant(path, sample_rate):
        shutil.copy2(path, destination)
        return destination
    import soundfile as sf
    audio, source_rate = sf.read(path, always_2d=True, dtype="float32")
    mono = audio.mean(axis=1)
    if source_rate != sample_rate:
        mono = resample_poly(mono, sample_rate, source_rate)
    sf.write(destination, np.clip(mono, -1, 1), sample_rate, subtype="PCM_16", format="WAV")
    return destination
