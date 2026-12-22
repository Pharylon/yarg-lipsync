"""The fixed train / validation / test split, by artist so no artist's voice is in two sets."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SPLIT_PATH = Path(__file__).resolve().parent.parent / "splits" / "split.json"
VALIDATION_PERCENT = 5
TEST_PERCENT = 5
LOWEST_TRUSTED_CORRELATION = 0.45  # between vocal loudness and authored mouth openness
LARGEST_TRUSTED_LAG = 10  # frames


def artist_key(artist: str) -> str:
    """The artist without cover-band notes such as "(WaveGroup)", lower case, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", re.sub(r"\(.*?\)", "", artist.lower()))


def is_trusted(entry: dict) -> bool:
    """False for songs whose authored lipsync does not follow their vocal stem."""
    return ("error" not in entry
            and entry.get("mouth_correlation", 0.0) >= LOWEST_TRUSTED_CORRELATION
            and abs(entry.get("mouth_lag", 99)) <= LARGEST_TRUSTED_LAG)


def split_of(artist: str) -> str:
    bucket = int(hashlib.sha1(artist_key(artist).encode()).hexdigest(), 16) % 100
    if bucket < TEST_PERCENT:
        return "test"
    if bucket < TEST_PERCENT + VALIDATION_PERCENT:
        return "validation"
    return "train"


def write_split(entries: list[dict]) -> dict[str, list[dict]]:
    split = {"train": [], "validation": [], "test": [], "untrusted": []}
    for entry in entries:
        name = split_of(entry["artist"]) if is_trusted(entry) else "untrusted"
        split[name].append({"id": entry["id"], "artist": entry["artist"], "name": entry["name"],
                            "collection": entry["collection"]})
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(split, indent=1))
    return split


def load_split() -> dict[str, list[dict]]:
    return json.loads(SPLIT_PATH.read_text())
