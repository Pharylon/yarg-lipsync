"""The two yardsticks the model is measured against.

"yarg" is what the game's own LipsyncGenerator makes from the chart, dumped by
tools/DumpYargLipsync. "hybrid" keeps that generator's choice of mouth shape and takes how far
the mouth opens from the loudness of the vocal stem, with no machine learning.
"""

from __future__ import annotations

import json

import numpy as np

from . import dataset, milo

YARG_DUMP_ROOT = dataset.CACHE_ROOT / "yarg-generator"
LOUDNESS_CURVE_PATH = dataset.CACHE_ROOT / "loudness-curve.json"
LOUDNESS_BIN_EDGES = np.linspace(-dataset.ENVELOPE_RANGE, 3.0, 40)
FALLBACK_VISEME = "If"
SHAPE_PRESENT_THRESHOLD = 0.02


def load_yarg_dump(song_id: str) -> np.ndarray:
    """The game generator's mouth channels, float32 0-1, [frames, MOUTH_CHANNELS]."""
    names = (YARG_DUMP_ROOT / "channels.txt").read_text().split()
    rows = np.fromfile(YARG_DUMP_ROOT / f"{song_id}.u8", dtype=np.uint8).reshape(-1, len(names))
    return milo.Lipsync(names, rows).channels(milo.MOUTH_CHANNELS).astype(np.float32) / 255.0


def relative_loudness(mel: np.ndarray, loudness: float) -> np.ndarray:
    """Loudness per lipsync frame relative to the song's loud level."""
    return dataset.lipsync_rate_envelope(mel.astype(np.float32)) - loudness


def fit_loudness_curve(songs) -> dict:
    """Measures, on training songs, the mean authored openness at each relative loudness and the
    typical _hi to _lo weight ratio. songs are train.TrainingSong."""
    openness_sums = np.zeros(len(LOUDNESS_BIN_EDGES) + 1)
    frame_counts = np.zeros(len(LOUDNESS_BIN_EDGES) + 1)
    hi_total = lo_total = 0.0
    for song in songs:
        mouth = song.mouth.astype(np.float32) / 255.0
        loudness = relative_loudness(song.mel, song.loudness)[:len(mouth)]
        openness = mouth[:len(loudness), milo.MOUTH_LO_INDEXES].sum(axis=1)
        bins = np.digitize(loudness, LOUDNESS_BIN_EDGES)
        np.add.at(openness_sums, bins, openness)
        np.add.at(frame_counts, bins, 1)
        hi_total += float(mouth[:, milo.MOUTH_HI_INDEXES].sum())
        lo_total += float(mouth[:, milo.MOUTH_LO_INDEXES].sum())
    curve = {"openness_by_bin": (openness_sums / np.maximum(1, frame_counts)).tolist(),
             "hi_to_lo_ratio": hi_total / lo_total}
    LOUDNESS_CURVE_PATH.write_text(json.dumps(curve))
    return curve


def hybrid(yarg_mouth: np.ndarray, mel: np.ndarray, loudness: float, curve: dict) -> np.ndarray:
    """The game generator's shapes, opened as far as the vocal loudness says."""
    openness = np.array(curve["openness_by_bin"])[np.digitize(relative_loudness(mel, loudness), LOUDNESS_BIN_EDGES)]
    frame_count = len(openness)
    shape = np.zeros((frame_count, len(milo.VISEMES)), dtype=np.float32)
    available = min(frame_count, len(yarg_mouth))
    shape[:available] = yarg_mouth[:available, milo.MOUTH_LO_INDEXES]

    # Where the chart has no shape, keep the last one it had; before the first, use the fallback.
    has_shape = shape.sum(axis=1) > SHAPE_PRESENT_THRESHOLD
    last_with_shape = np.maximum.accumulate(np.where(has_shape, np.arange(frame_count), -1))
    filled = shape[np.maximum(last_with_shape, 0)]
    filled[last_with_shape < 0] = 0.0
    filled[last_with_shape < 0, milo.VISEMES.index(FALLBACK_VISEME)] = 1.0
    share = filled / filled.sum(axis=1, keepdims=True)

    result = np.zeros((frame_count, len(milo.MOUTH_CHANNELS)), dtype=np.float32)
    result[:, milo.MOUTH_LO_INDEXES] = share * openness[:, None]
    result[:, milo.MOUTH_HI_INDEXES] = result[:, milo.MOUTH_LO_INDEXES] * curve["hi_to_lo_ratio"]
    return result


def loudness_only(mel: np.ndarray, loudness: float, curve: dict) -> np.ndarray:
    """One fixed mouth shape opened by loudness: what timing and openness alone are worth."""
    return hybrid(np.zeros((0, len(milo.MOUTH_CHANNELS)), dtype=np.float32), mel, loudness, curve)
