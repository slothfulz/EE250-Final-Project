from __future__ import annotations

import re
from pathlib import Path

PATTERN = re.compile(r"(?P<word>W\d+)[_-](?P<speaker>S\d+)[_-](?P<speed>fast|normal|slow)", re.I)


def parse_filename(path: Path) -> dict[str, str]:
    match = PATTERN.search(path.stem)
    if match:
        values = {key: value.lower() for key, value in match.groupdict().items()}
        return {"word_id": values["word"], "word_text": "", "speaker_id": values["speaker"], "speaking_speed": values["speed"]}

    # The supplied project uses names such as "Good morning fast (2)".
    stem = re.sub(r"\s+", " ", path.stem.strip())
    second_speaker = bool(re.search(r"(?:\s+2|\s*\(2\))$", stem, re.I))
    stem_without_speaker = re.sub(r"(?:\s+2|\s*\(2\))$", "", stem, flags=re.I).strip()
    speed_match = re.search(r"\b(fast|normal|slow)\b", stem_without_speaker, re.I)
    speed = speed_match.group(1).lower() if speed_match else "unknown"
    word_text = stem_without_speaker[:speed_match.start()].strip() if speed_match else stem_without_speaker
    normalized = re.sub(r"[^a-z0-9]+", "_", word_text.lower()).strip("_")
    word_ids = {
        "come_here": "W01", "death": "W02", "good_afternoon": "W03",
        "good_morning": "W04", "water": "W05", "wachee": "W06",
    }
    return {
        "word_id": word_ids.get(normalized, "unknown"), "word_text": word_text,
        "speaker_id": "S02" if second_speaker else "S01", "speaking_speed": speed,
    }
