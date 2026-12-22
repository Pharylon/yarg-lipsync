"""Mouth curves from the charted lyrics by fixed rules, in the look of Rock Band 1's lipsync.

No network, no audio and no trained weights: a table from phoneme to mouth shape, and a few
timing rules measured on the 204 Rock Band 1 era training songs. Those files follow the vocal
notes exactly (no lead) and are made of steps 30 ms apart:

- A consonant before the vowel is a bump that peaks on the note start; one after it peaks on the
  note end. Only the first consonant after the vowel is shown. G, HH, K and NG have no shape.
- The vowel holds for the note. Next to silence it fades over four steps, next to a consonant
  over two.
- A diphthong glides to its second shape on an exponential curve that arrives two steps before
  the note ends.
- When the next note starts within three steps, the fades and bumps are shortened to fit.

A word CMUdict lacks is sounded out from its spelling (phonemes.spell_out). The authored files
hold the "If" shape for such a word instead; guessing moves the mouth more.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import chart, milo, phonemes

LEVEL = 140 / 255  # every shape's _hi and _lo weight when fully on
STEP_FRAMES = 0.03 * milo.FRAMES_PER_SECOND  # the 30 ms grid the authored curves move on
CLOSE_FRAMES = 3 * STEP_FRAMES  # notes nearer than this share the gap between them
TAIL_SECONDS = 2.0  # lipsync kept after the last sung note

VOWEL_SHAPES = {"AA": "Ox", "AE": "Cage", "AH": "If", "AO": "Earth", "AW": "Ox", "AY": "Ox", "EH": "Cage",
                "ER": "Church", "EY": "Cage", "IH": "If", "IY": "Eat", "OW": "Oat", "OY": "Oat", "UH": "Though",
                "UW": "Wet"}
GLIDE_SHAPES = {"AW": "Wet", "AY": "If", "EY": "If", "OW": "Wet", "OY": "If"}
CONSONANT_SHAPES = {"B": "Bump", "M": "Bump", "P": "Bump", "CH": "Told", "D": "Told", "DH": "Told", "JH": "Told",
                    "L": "Told", "N": "Told", "T": "Told", "TH": "Told", "F": "Fave", "V": "Fave", "R": "Roar",
                    "S": "Size", "SH": "Size", "Z": "Size", "ZH": "Size", "W": "Wet", "Y": "Eat"}
SHAPE_WITHOUT_SOUND = "If"  # for a syllable whose word gave it no sound with a shape
GLIDE_STEEPNESS = 10.0  # the glide shape's share is 2 ** (GLIDE_STEEPNESS * (progress - 1))


@dataclass
class Segment:
    """One mouth shape switched on by its rise steps and off by its fall steps. Each step moves
    the weight by an equal share and lands on the frame nearest its time (in frames)."""
    shape: str
    rise: list[float]
    fall: list[float]
    glide_shape: str | None = None
    glide_start: float = 0.0
    glide_end: float = 0.0


def _nearest_frame(time: float) -> int:
    return math.floor(time + 0.5)


def _steps(first: float, count: int) -> list[float]:
    return [first + index * STEP_FRAMES for index in range(count)]


def note_frames(syllable: phonemes.Syllable) -> tuple[float, float]:
    """(start, end) of the syllable in frames; a very short note is given room for its vowel."""
    start = syllable.start * milo.FRAMES_PER_SECOND
    return start, max(syllable.end * milo.FRAMES_PER_SECOND, start + 2 * STEP_FRAMES)


def syllable_segments(syllable: phonemes.Syllable, previous_end: float, next_start: float) -> list[Segment]:
    """The shapes of one syllable. previous_end and next_start are the neighbouring notes' edges
    in frames, infinitely far away when there is no neighbour."""
    step = STEP_FRAMES
    start, end = note_frames(syllable)
    follows_closely = start - previous_end < CLOSE_FRAMES
    followed_closely = next_start - end < CLOSE_FRAMES

    onset = [CONSONANT_SHAPES[consonant] for consonant in syllable.onset if consonant in CONSONANT_SHAPES][-2:]
    coda = CONSONANT_SHAPES.get(syllable.coda[0]) if syllable.coda else None
    vowel = syllable.vowels[0] if syllable.vowels else None
    if vowel:
        held_shape = VOWEL_SHAPES[vowel]
    elif onset:
        held_shape = onset.pop()  # "mmm", "shh": hold the consonant
    else:
        held_shape = SHAPE_WITHOUT_SOUND

    segments: list[Segment] = []
    if onset:
        # The bump waits for the syllable before to finish, but no later than the note start.
        first_rise = min(start, max(start - step, previous_end + 2 * step)) if follows_closely else start - step
        if len(onset) == 1:
            segments.append(Segment(onset[0], _steps(first_rise, 2), _steps(start + step, 2)))
        else:
            segments.append(Segment(onset[0], _steps(first_rise, 2), _steps(start, 2)))
            segments.append(Segment(onset[1], _steps(start, 2), _steps(start + step, 2)))
        held_rise = _steps(start + step, 2)
    elif follows_closely:
        held_rise = _steps(start, 3)
    else:
        held_rise = _steps(start - step, 4)

    if coda:
        held_fall = _steps(end - step, 2)
        segments.append(Segment(coda, _steps(end - step, 2), _steps(end if followed_closely else end + step, 2)))
    elif followed_closely:
        held_fall = _steps(min(end + step, next_start) - 2 * step, 3)
    else:
        held_fall = _steps(end - step, 4)

    segments.append(Segment(held_shape, held_rise, held_fall, GLIDE_SHAPES.get(vowel) if vowel else None,
                            glide_start=start + step * max(1, len(onset)), glide_end=end - 2 * step))
    return segments


def _stairs(step_times: list[float], first_frame: int, frame_count: int) -> np.ndarray:
    """Per frame from first_frame on: 0 before the first step, 1 from the last."""
    stairs = np.zeros(frame_count, dtype=np.float32)
    for time in step_times:
        stairs[min(frame_count, max(0, _nearest_frame(time) - first_frame)):] += 1.0 / len(step_times)
    return stairs


def render(segments: list[Segment], frame_count: int) -> np.ndarray:
    """Float32 [frame_count, len(milo.VISEMES)], 0-1 where 1 is a shape fully on."""
    shapes = np.zeros((frame_count, len(milo.VISEMES)), dtype=np.float32)
    for segment in segments:
        first = max(0, _nearest_frame(segment.rise[0]))
        last = min(frame_count, _nearest_frame(segment.fall[-1]) + 1)
        if last <= first:
            continue
        weight = np.clip(_stairs(segment.rise, first, last - first) - _stairs(segment.fall, first, last - first), 0.0, 1.0)
        if segment.glide_shape:
            glide_start = _nearest_frame(segment.glide_start)
            glide_end = max(_nearest_frame(segment.glide_end), glide_start + 1)
            progress = np.clip((np.arange(first, last) - glide_start) / (glide_end - glide_start), 0.0, 1.0)
            share = np.where(progress > 0.0, 2.0 ** (GLIDE_STEEPNESS * (progress - 1.0)), 0.0).astype(np.float32)
            shapes[first:last, milo.VISEMES.index(segment.glide_shape)] += weight * share
            weight = weight * (1.0 - share)
        shapes[first:last, milo.VISEMES.index(segment.shape)] += weight
    return np.clip(shapes, 0.0, 1.0)


def mouth_for_notes(notes: list[chart.VocalNote], frame_count: int | None = None) -> np.ndarray:
    """Mouth weights 0-1, float32 [frames, len(milo.MOUTH_CHANNELS)], timed to the chart."""
    syllables, _, _ = phonemes.syllables_with_phonemes(notes)
    if frame_count is None:
        frame_count = int((notes[-1].end + TAIL_SECONDS) * milo.FRAMES_PER_SECOND) if notes else 0
    edges = [note_frames(syllable) for syllable in syllables]
    segments: list[Segment] = []
    for index, syllable in enumerate(syllables):
        previous_end = edges[index - 1][1] if index else -math.inf
        next_start = edges[index + 1][0] if index + 1 < len(syllables) else math.inf
        segments.extend(syllable_segments(syllable, previous_end, next_start))
    shapes = render(segments, frame_count) * LEVEL
    mouth = np.zeros((frame_count, len(milo.MOUTH_CHANNELS)), dtype=np.float32)
    mouth[:, milo.MOUTH_HI_INDEXES] = shapes
    mouth[:, milo.MOUTH_LO_INDEXES] = shapes
    return mouth
