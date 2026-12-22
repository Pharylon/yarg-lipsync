"""Draws authored and candidate mouth curves for a stretch of a song, one row per mouth shape,
with the charted lyrics above, for judging a generator by eye."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import chart, milo

SURFACE = "#ffffff"
PRIMARY_INK = "#191919"
SECONDARY_INK = "#666666"
GRID = "#e6e6e6"
NOTE_BAND = "#efefef"
SERIES_COLOURS = ["#257de0", "#f47230", "#00b894"]
SMALLEST_WEIGHT_SHOWN = 0.05
ROW_HEIGHT_INCHES = 0.62
INCHES_PER_SECOND = 1.6


def plot_window(curves: dict[str, np.ndarray], notes: list[chart.VocalNote], start_seconds: float,
                end_seconds: float, title: str, output_path: Path) -> None:
    """curves: name -> float 0-1 [frames, MOUTH_CHANNELS], all on the same clock; at most three."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first_frame = int(start_seconds * milo.FRAMES_PER_SECOND)
    last_frame = int(end_seconds * milo.FRAMES_PER_SECOND)
    shown = [index for index, _ in enumerate(milo.VISEMES)
             if any(curve[first_frame:last_frame, milo.MOUTH_LO_INDEXES[index]].max(initial=0) >= SMALLEST_WEIGHT_SHOWN
                    for curve in curves.values())]
    figure, axes = plt.subplots(len(shown) + 1, 1, sharex=True, facecolor=SURFACE,
                                figsize=(max(8.0, (end_seconds - start_seconds) * INCHES_PER_SECOND),
                                         (len(shown) + 1.6) * ROW_HEIGHT_INCHES),
                                gridspec_kw={"hspace": 0.12})
    lyric_axis = axes[0]
    lyric_axis.set_ylim(0, 1)
    lyric_axis.axis("off")
    visible_notes = [note for note in notes if note.end > start_seconds and note.start < end_seconds]
    for note in visible_notes:
        lyric_axis.axvspan(note.start, note.end, 0.0, 0.3, color=NOTE_BAND, linewidth=0)
        lyric_axis.text(max(note.start, start_seconds), 0.42, note.lyric, color=PRIMARY_INK, fontsize=8,
                        ha="left", va="bottom", clip_on=True)
    lyric_axis.set_title(title, color=PRIMARY_INK, fontsize=10, loc="left")

    for axis, viseme_index in zip(axes[1:], shown):
        for note in visible_notes:
            axis.axvline(note.start, color=GRID, linewidth=0.8, zorder=0)
        for (name, curve), colour in zip(curves.items(), SERIES_COLOURS):
            frames = np.arange(first_frame, min(last_frame, len(curve)))
            axis.plot(frames / milo.FRAMES_PER_SECOND, curve[frames, milo.MOUTH_LO_INDEXES[viseme_index]],
                      color=colour, linewidth=2, label=name, drawstyle="steps-post")
        axis.set_ylim(-0.04, 1.04)
        axis.set_yticks([])
        axis.set_ylabel(milo.VISEMES[viseme_index], rotation=0, ha="right", va="center", color=PRIMARY_INK, fontsize=9)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        axis.tick_params(colors=SECONDARY_INK, labelsize=8, length=0)
    axes[-1].set_xlim(start_seconds, end_seconds)
    axes[-1].set_xlabel("song time, seconds (weight of each shape's _lo channel, 0 to 1)", color=SECONDARY_INK, fontsize=8)
    axes[1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=len(curves), frameon=False, fontsize=8,
                   labelcolor=SECONDARY_INK)
    figure.savefig(output_path, dpi=110, bbox_inches="tight", facecolor=SURFACE)
    plt.close(figure)
