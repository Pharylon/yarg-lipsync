"""Scores candidate mouth curves against the authored ones.

Curves are float arrays [frames, len(milo.MOUTH_CHANNELS)] on a 0-1 scale. A candidate may be a few
frames early or late as a whole without that being a fault of its shapes, so each song is scored
at the shift (within LARGEST_SHIFT frames) where its openness matches the authored one best, and
the shift is reported too.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from . import milo

LARGEST_SHIFT = 8
OPEN_THRESHOLD = 0.05  # summed _lo weight above which the mouth counts as open
SINGING_THRESHOLD = 0.15  # authored openness above which the viseme is judged


@dataclass
class Scores:
    error: float  # mean absolute weight error over every mouth channel and frame
    error_while_singing: float  # the same over frames where the authored mouth is open
    openness_correlation: float
    open_f1: float  # agreement on when the mouth is open at all
    viseme_agreement: float  # share of sung frames whose strongest viseme matches
    viseme_overlap: float  # share of sung frames' viseme weight that lands on the authored visemes
    shift: float  # frames the candidate was moved later to line up


def openness(mouth: np.ndarray) -> np.ndarray:
    return mouth[:, milo.MOUTH_LO_INDEXES].sum(axis=1)


def viseme_weights(mouth: np.ndarray) -> np.ndarray:
    """[frames, 15]: each viseme's _hi and _lo weights added."""
    return mouth[:, milo.MOUTH_HI_INDEXES] + mouth[:, milo.MOUTH_LO_INDEXES]


def _shifted(curves: np.ndarray, shift: int) -> np.ndarray:
    """The curves moved later by shift frames, same length, edges zero filled."""
    if shift == 0:
        return curves
    moved = np.zeros_like(curves)
    if shift > 0:
        moved[shift:] = curves[:-shift]
    else:
        moved[:shift] = curves[-shift:]
    return moved


def _correlation(first: np.ndarray, second: np.ndarray) -> float:
    if first.std() < 1e-6 or second.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(first, second)[0, 1])


def match_length(candidate: np.ndarray, frame_count: int) -> np.ndarray:
    if len(candidate) >= frame_count:
        return candidate[:frame_count]
    return np.concatenate([candidate, np.zeros((frame_count - len(candidate), candidate.shape[1]), candidate.dtype)])


def score_song(candidate: np.ndarray, authored: np.ndarray) -> Scores:
    candidate = match_length(candidate, len(authored))
    authored_openness = openness(authored)
    candidate_openness = openness(candidate)
    shift = max(range(-LARGEST_SHIFT, LARGEST_SHIFT + 1),
                key=lambda frames: _correlation(_shifted(candidate_openness, frames), authored_openness))
    candidate = _shifted(candidate, shift)
    candidate_openness = openness(candidate)

    absolute_error = np.abs(candidate - authored)
    authored_open = authored_openness > OPEN_THRESHOLD
    candidate_open = candidate_openness > OPEN_THRESHOLD
    both_open = float((authored_open & candidate_open).sum())
    precision = both_open / max(1.0, float(candidate_open.sum()))
    recall = both_open / max(1.0, float(authored_open.sum()))

    singing = authored_openness > SINGING_THRESHOLD
    authored_visemes = viseme_weights(authored)[singing]
    candidate_visemes = viseme_weights(candidate)[singing]
    if len(authored_visemes):
        agreement = float((authored_visemes.argmax(axis=1) == candidate_visemes.argmax(axis=1)).mean())
        authored_share = authored_visemes / authored_visemes.sum(axis=1, keepdims=True)
        candidate_share = candidate_visemes / np.maximum(1e-6, candidate_visemes.sum(axis=1, keepdims=True))
        overlap = float(np.minimum(authored_share, candidate_share).sum(axis=1).mean())
    else:
        agreement = overlap = 0.0

    return Scores(
        error=float(absolute_error.mean()),
        error_while_singing=float(absolute_error[authored_open].mean()) if authored_open.any() else 0.0,
        openness_correlation=_correlation(candidate_openness, authored_openness),
        open_f1=2 * precision * recall / max(1e-6, precision + recall),
        viseme_agreement=agreement,
        viseme_overlap=overlap,
        shift=float(shift))


def average(scores: list[Scores]) -> Scores:
    return Scores(*[float(np.mean([getattr(score, field.name) for score in scores])) for field in fields(Scores)])


def format_table(rows: dict[str, Scores]) -> str:
    names = [field.name for field in fields(Scores)]
    width = max(len(label) for label in rows) + 2
    lines = [" " * width + "  ".join(f"{name:>20}" for name in names)]
    for label, scores in rows.items():
        lines.append(f"{label:<{width}}" + "  ".join(f"{getattr(scores, name):>20.3f}" for name in names))
    return "\n".join(lines)
