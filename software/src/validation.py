"""Metadata and metrics for separately collected pronunciation validation data."""
from __future__ import annotations

import csv
from pathlib import Path

FIELDS = ["sample_id", "target_word", "speaker_id", "recording_id", "audio_path",
          "acoustic_rating", "tonal_rating", "acceptable_pronunciation", "error_type",
          "annotator_id", "notes"]
ERROR_TYPES = ("acceptable", "tonal_error", "segmental_error", "combined_error",
               "wrong_word", "uncertain")


def create_metadata_template(path: Path, rows: int = 30) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for index in range(1, rows + 1):
            writer.writerow({"sample_id": f"learner_{index:03d}", "target_word": "", "speaker_id": "",
                             "recording_id": "", "audio_path": "", "acoustic_rating": "",
                             "tonal_rating": "", "acceptable_pronunciation": "", "error_type": "",
                             "annotator_id": "", "notes": ""})


def ensure_validation_isolated(validation_rows, reference_rows) -> None:
    reference_paths = {row.get("source_relative_path") or row.get("audio_path") for row in reference_rows}
    overlap = {row.get("audio_path") for row in validation_rows} & reference_paths
    if overlap:
        raise ValueError(f"validation samples overlap reference set: {sorted(overlap)}")
