"""Finds songs, and builds the cached training data: per song the log-mel features of the vocal
stem, the authored lipsync curves, the sung notes, and how well the three line up in time."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import chart, features, milo, phonemes

CACHE_ROOT = Path(os.environ.get("YARG_LIPSYNC_CACHE", Path.home() / ".cache" / "yarg-lipsync"))
SONG_CACHE = CACHE_ROOT / "songs"
INDEX_PATH = CACHE_ROOT / "index.json"
MILO_EXTENSIONS = (".milo_xbox", ".milo_ps3", ".milo_wii", ".milo")
FEATURES_PER_LIPSYNC_FRAME = features.FEATURE_FRAMES_PER_SECOND // milo.FRAMES_PER_SECOND
LARGEST_LAG_SEARCHED = 15  # lipsync frames, half a second
ENVELOPE_RANGE = 10.0  # natural-log units below the song's loudest frame that still count, about 43 dB

# Authored lipsync comes in three looks. Rock Band 1 holds every shape at one level (_lo and _hi
# both 140 of 255) with hard steps; Rock Band 3 holds _lo 153 and _hi 102 with smooth blends;
# Rock Band 2 has no fixed level and varies continuously.
STYLE_ROCK_BAND_1 = 0
STYLE_ROCK_BAND_2 = 1
STYLE_ROCK_BAND_3 = 2
STYLE_COUNT = 3
ROCK_BAND_1_LEVEL = 140
ROCK_BAND_3_LO_LEVELS = (152, 153, 154)
SMALLEST_PLATEAU_SHARE = 0.08  # of the non-zero _lo weights that sit on the style's level


@dataclass
class Song:
    id: str
    folder: str
    artist: str
    name: str
    collection: str
    milo: str | None
    midi: str | None
    vocal_stems: list[str] = field(default_factory=list)

    @property
    def cache(self) -> Path:
        return SONG_CACHE / self.id


def _read_ini(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            values[key.strip().lower()] = value.strip()
    return values


def discover_songs(root: Path) -> list[Song]:
    """Every folder under root that has a song.ini."""
    songs = []
    for ini_path in sorted(root.rglob("song.ini")):
        folder = ini_path.parent
        ini = _read_ini(ini_path)
        relative = folder.relative_to(root)
        milos = sorted(path for path in folder.iterdir() if path.name.lower().endswith(MILO_EXTENSIONS))
        midi = folder / "notes.mid"
        songs.append(Song(
            id=hashlib.sha1(str(relative).encode()).hexdigest()[:12],
            folder=str(folder),
            artist=ini.get("artist", ""),
            name=ini.get("name", folder.name),
            collection=relative.parts[0],
            milo=str(milos[0]) if milos else None,
            midi=str(midi) if midi.exists() else None,
            vocal_stems=[str(path) for path in features.find_vocal_stems(folder)]))
    return songs


def best_lag(reference: np.ndarray, follower: np.ndarray) -> tuple[int, float, float]:
    """The shift, in frames, at which follower matches reference best: positive when follower
    happens later. Returns (lag, correlation at that lag, correlation at no lag)."""
    def correlation(lag: int) -> float:
        if lag >= 0:
            first, second = reference, follower[lag:]
        else:
            first, second = reference[-lag:], follower
        length = min(len(first), len(second))
        if length < 100:
            return 0.0
        first, second = first[:length], second[:length]
        if first.std() < 1e-6 or second.std() < 1e-6:
            return 0.0
        return float(np.corrcoef(first, second)[0, 1])

    by_lag = {lag: correlation(lag) for lag in range(-LARGEST_LAG_SEARCHED, LARGEST_LAG_SEARCHED + 1)}
    lag = max(by_lag, key=by_lag.get)
    return lag, by_lag[lag], by_lag[0]


def lipsync_rate_envelope(mel: np.ndarray) -> np.ndarray:
    """Loudness per lipsync frame, floored ENVELOPE_RANGE below the song's loudest frame."""
    envelope = features.loudness_envelope(mel)[::FEATURES_PER_LIPSYNC_FRAME]
    return np.maximum(envelope, envelope.max() - ENVELOPE_RANGE)


def mouth_openness(mouth_weights: np.ndarray) -> np.ndarray:
    """Summed _lo weights per frame, 0-1 scale per channel. Takes [frames, MOUTH_CHANNELS]."""
    return mouth_weights[:, milo.MOUTH_LO_INDEXES].astype(np.float32).sum(axis=1) / 255.0


def style_of(mouth_weights: np.ndarray) -> int:
    """Which authored look the uint8 [frames, MOUTH_CHANNELS] weights have."""
    lo = mouth_weights[:, milo.MOUTH_LO_INDEXES]
    counts = np.bincount(lo.ravel(), minlength=256)
    nonzero = max(1, int(counts[1:].sum()))
    if counts[ROCK_BAND_1_LEVEL] / nonzero >= SMALLEST_PLATEAU_SHARE:
        return STYLE_ROCK_BAND_1
    if sum(counts[level] for level in ROCK_BAND_3_LO_LEVELS) / nonzero >= SMALLEST_PLATEAU_SHARE:
        return STYLE_ROCK_BAND_3
    return STYLE_ROCK_BAND_2


def phoneme_schedule(notes: list[chart.VocalNote], frame_count: int) -> tuple[np.ndarray, int, int]:
    """(phoneme id per lipsync frame, word count, words the dictionary knew)."""
    syllables, word_count, known_count = phonemes.syllables_with_phonemes(notes)
    return phonemes.schedule(syllables, frame_count, milo.FRAMES_PER_SECOND), word_count, known_count


def build_song(song: Song) -> dict:
    """Writes the song's cache files and returns its index entry."""
    entry = asdict(song)
    try:
        song.cache.mkdir(parents=True, exist_ok=True)
        mel = features.log_mel(features.decode_and_mix([Path(stem) for stem in song.vocal_stems]))
        np.save(song.cache / "mel.npy", mel.astype(np.float16))
        envelope = lipsync_rate_envelope(mel)
        entry["seconds"] = len(mel) / features.FEATURE_FRAMES_PER_SECOND
        entry["loudness"] = float(np.percentile(features.loudness_envelope(mel), 95))

        lipsync = milo.read_lipsync(song.milo)
        targets = lipsync.channels(milo.ALL_CHANNELS)
        np.save(song.cache / "targets.npy", targets)
        openness = mouth_openness(targets[:, :len(milo.MOUTH_CHANNELS)])
        entry["lipsync_frames"] = len(targets)
        entry["singing_fraction"] = float((openness > 0.05).mean())
        entry["style"] = style_of(targets[:, :len(milo.MOUTH_CHANNELS)])
        entry["mouth_lag"], entry["mouth_correlation"], entry["mouth_correlation_unshifted"] = best_lag(envelope, openness)
        entry["harmony_parts"] = [part for part in ("part2.lipsync", "part3.lipsync", "part4.lipsync")
                                  if milo.read_lipsync(song.milo, part) is not None]

        if song.midi:
            parts = chart.read_vocal_parts(Path(song.midi))
            (song.cache / "notes.json").write_text(json.dumps(
                {str(part): [asdict(note) for note in notes] for part, notes in parts.items()}))
            entry["chart_parts"] = sorted(parts)
            if 0 in parts:
                schedule, entry["words"], entry["known_words"] = phoneme_schedule(
                    parts[0], (len(mel) + 1) // FEATURES_PER_LIPSYNC_FRAME)
                np.save(song.cache / "schedule.npy", schedule)
                activity = chart.singing_activity(parts[0], len(envelope), milo.FRAMES_PER_SECOND)
                entry["chart_audio_lag"], entry["chart_audio_correlation"], _ = best_lag(activity, envelope)
                entry["chart_mouth_lag"], entry["chart_mouth_correlation"], _ = best_lag(activity, openness)
    except Exception:
        entry["error"] = traceback.format_exc(limit=3)
    return entry


def build(root: Path, workers: int) -> list[dict]:
    """Builds the cache for every song under root that has a milo and a vocal stem."""
    songs = [song for song in discover_songs(root) if song.milo and song.vocal_stems]
    with multiprocessing.Pool(workers) as pool:
        entries = list(pool.imap_unordered(build_song, songs, chunksize=4))
    entries.sort(key=lambda entry: entry["folder"])
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(entries, indent=1))
    return entries


def load_index() -> list[dict]:
    return json.loads(INDEX_PATH.read_text())
