"""Brows and eyelids to go with generated mouth curves.

Authored Rock Band faces are not tied to single words: the brows hold a pose for a sung phrase
and ease between poses, and the eyes blink every few seconds and close for some phrases. The
poses are a matter of taste, so they are drawn at random here, with the levels and timings
measured from the authored songs. The same mouth curves always give the same face.

Authored songs from Rock Band 2 on also keep the eyelids a little lowered and a constant squint
while singing. On YARG's characters that reads as sleepy, so it is left out, and fewer phrases are
sung with the eyes shut than Harmonix did.
"""

from __future__ import annotations

import zlib

import numpy as np

from . import milo

SINGING_OPENNESS = 0.08  # summed _lo weights above which the mouth counts as singing
LONGEST_GAP_INSIDE_PHRASE = 15  # frames
SHORTEST_PHRASE = 6
LONGEST_GAP_INSIDE_SECTION = 60

BROW_EASE_FRAMES = 13
EYELID_EASE_FRAMES = 5
BLINK_SHAPE = np.array([0.45, 1.0, 1.0, 0.6, 0.25])  # one blink, frame by frame
SHORTEST_BLINK_INTERVAL = 45
LONGEST_BLINK_INTERVAL = 150
EYES_CLOSED_LEVEL = 1.0
EYES_CLOSED_CHANCE = 0.1  # of phrases long enough
SHORTEST_EYES_CLOSED_PHRASE = 30
POUTY_GAP_CHANCE = 0.5

# What the brows do while a phrase is sung, by the mood drawn for its section:
# (channel, lowest peak, highest peak).
MOODS = {
    "intense": [("Brow_down", 0.6, 0.9), ("Brow_aggressive", 0.5, 0.9)],
    "dramatic": [("Brow_down", 0.6, 0.9), ("Brow_dramatic", 0.5, 0.9)],
    "mellow": [("Brow_pouty", 0.4, 0.8), ("Brow_down", 0.2, 0.4)],
    "open": [("Brow_up", 0.3, 0.6), ("Brow_dramatic", 0.2, 0.4)],
}
MOOD_CHANCES = {"intense": 0.35, "dramatic": 0.35, "mellow": 0.2, "open": 0.1}


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """(first frame, frame after the last) of every run of True."""
    padded = np.concatenate([[False], flags, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _merge(spans: list[tuple[int, int]], longest_gap: int) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start - merged[-1][1] <= longest_gap:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def sung_phrases(mouth: np.ndarray) -> list[tuple[int, int]]:
    singing = mouth[:, milo.MOUTH_LO_INDEXES].sum(axis=1) > SINGING_OPENNESS
    return [(start, end) for start, end in _merge(_runs(singing), LONGEST_GAP_INSIDE_PHRASE)
            if end - start >= SHORTEST_PHRASE]


def _eased(steps: np.ndarray, ease_frames: int) -> np.ndarray:
    """A stepped curve with its steps turned into smooth ramps."""
    window = np.hanning(ease_frames + 2)[1:-1]
    return np.convolve(steps, window / window.sum(), mode="same")


def face_track(mouth: np.ndarray) -> np.ndarray:
    """Face weights 0-1, float32 [frames, FACE_CHANNELS], for mouth weights [frames, MOUTH_CHANNELS]."""
    frame_count = len(mouth)
    column = {name: index for index, name in enumerate(milo.FACE_CHANNELS)}
    face = np.zeros((frame_count, len(milo.FACE_CHANNELS)), dtype=np.float32)
    phrases = sung_phrases(mouth)
    if not phrases:
        return face
    random = np.random.default_rng(zlib.crc32(np.rint(mouth[::30] * 255).astype(np.uint8).tobytes()))

    brows = np.zeros_like(face)
    eyelids = np.zeros(frame_count, dtype=np.float32)
    eyes_closed_before = False
    for section_start, section_end in _merge(phrases, LONGEST_GAP_INSIDE_SECTION):
        mood = random.choice(list(MOOD_CHANCES), p=list(MOOD_CHANCES.values()))
        section_phrases = [phrase for phrase in phrases if section_start <= phrase[0] < section_end]
        for phrase_index, (start, end) in enumerate(section_phrases):
            for channel, lowest_peak, highest_peak in MOODS[mood]:
                brows[start:end, column[channel]] = random.uniform(lowest_peak, highest_peak)
            eyes_closed = (end - start >= SHORTEST_EYES_CLOSED_PHRASE and not eyes_closed_before
                           and random.random() < EYES_CLOSED_CHANCE)
            if eyes_closed:
                eyelids[start:end] = EYES_CLOSED_LEVEL
            eyes_closed_before = eyes_closed
            if phrase_index + 1 < len(section_phrases) and random.random() < POUTY_GAP_CHANCE:
                brows[end:section_phrases[phrase_index + 1][0], column["Brow_pouty"]] = random.uniform(0.5, 0.9)
    for index in range(brows.shape[1]):
        face[:, index] = _eased(brows[:, index], BROW_EASE_FRAMES)
    eyelids = _eased(eyelids, EYELID_EASE_FRAMES)

    frame = int(random.integers(SHORTEST_BLINK_INTERVAL, LONGEST_BLINK_INTERVAL))
    while frame + len(BLINK_SHAPE) < frame_count:
        if eyelids[frame] < 0.5:
            eyelids[frame:frame + len(BLINK_SHAPE)] = np.maximum(eyelids[frame:frame + len(BLINK_SHAPE)], BLINK_SHAPE)
        frame += int(random.integers(SHORTEST_BLINK_INTERVAL, LONGEST_BLINK_INTERVAL))
    face[:, column["Blink"]] = eyelids
    return face
