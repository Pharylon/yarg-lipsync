"""Reads the vocal parts of a Rock Band notes.mid: sung notes and their lyrics, in seconds."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mido
import numpy as np

LOWEST_SUNG_PITCH = 36
HIGHEST_SUNG_PITCH = 84
VOCAL_TRACK_NAMES = {"PART VOCALS": 0, "HARM1": 1, "HARM2": 2, "HARM3": 3,
                     "PART HARM1": 1, "PART HARM2": 2, "PART HARM3": 3}
DEFAULT_MICROSECONDS_PER_BEAT = 500000


@dataclass
class VocalNote:
    start: float
    end: float
    pitch: int
    lyric: str


class TempoMap:
    def __init__(self, midi: mido.MidiFile):
        self._ticks_per_beat = midi.ticks_per_beat
        changes = {0: DEFAULT_MICROSECONDS_PER_BEAT}
        tick = 0
        for message in midi.tracks[0]:
            tick += message.time
            if message.type == "set_tempo":
                changes[tick] = message.tempo
        self._ticks = np.array(sorted(changes), dtype=np.int64)
        self._tempos = np.array([changes[tick] for tick in self._ticks], dtype=np.float64)
        segment_seconds = np.diff(self._ticks) * self._tempos[:-1] / self._ticks_per_beat / 1e6
        self._seconds = np.concatenate([[0.0], np.cumsum(segment_seconds)])

    def seconds(self, tick: int) -> float:
        segment = int(np.searchsorted(self._ticks, tick, side="right")) - 1
        return float(self._seconds[segment]
                     + (tick - self._ticks[segment]) * self._tempos[segment] / self._ticks_per_beat / 1e6)


def read_vocal_parts(midi_path: Path) -> dict[int, list[VocalNote]]:
    """Sung notes by part: 0 is PART VOCALS, 1-3 are HARM1-3. Parts without notes are left out."""
    midi = mido.MidiFile(str(midi_path), clip=True)
    tempo_map = TempoMap(midi)
    parts: dict[int, list[VocalNote]] = {}
    for track in midi.tracks:
        part = VOCAL_TRACK_NAMES.get(track.name.strip())
        if part is None:
            continue
        lyric_by_tick: dict[int, str] = {}
        open_notes: dict[int, int] = {}
        raw_notes: list[tuple[int, int, int]] = []
        tick = 0
        for message in track:
            tick += message.time
            if message.type in ("lyrics", "text"):
                if not message.text.startswith("["):
                    lyric_by_tick[tick] = message.text
            elif message.type in ("note_on", "note_off"):
                if not LOWEST_SUNG_PITCH <= message.note <= HIGHEST_SUNG_PITCH:
                    continue
                if message.type == "note_on" and message.velocity > 0:
                    open_notes[message.note] = tick
                elif message.note in open_notes:
                    raw_notes.append((open_notes.pop(message.note), tick, message.note))
        notes = [VocalNote(tempo_map.seconds(start), tempo_map.seconds(end), pitch, lyric_by_tick.get(start, ""))
                 for start, end, pitch in sorted(raw_notes)]
        if notes:
            parts[part] = notes
    return parts


def singing_activity(notes: list[VocalNote], frame_count: int, frames_per_second: float) -> np.ndarray:
    """1.0 on each frame that falls inside a sung note, else 0.0."""
    activity = np.zeros(frame_count, dtype=np.float32)
    for note in notes:
        first = int(round(note.start * frames_per_second))
        last = int(round(note.end * frames_per_second))
        activity[max(0, first):max(0, min(frame_count, last + 1))] = 1.0
    return activity
