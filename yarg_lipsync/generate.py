"""Writes a lipsync milo beside every song that has none of its own, from the song's charted
lyrics, its vocal stem, or (best) both."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import chart, dataset, face, features, milo, model, rules

GENERATED_FILE_NAME = "generated-lipsync.milo_xbox"
# Authored lipsync from Rock Band 2 onwards runs this many frames ahead of the vocal audio (the
# median over 1,700 songs); the network is trained on curves moved onto the audio, so put it back.
LEAD_FRAMES = 3
SMALLEST_WEIGHT_KEPT = 0.02
# A stem whose loud level is this far (natural-log units) under a typical vocal is taken as silent.
SILENT_STEM_LOUDNESS = 0.0


def mouth_to_lipsync(mouth: np.ndarray) -> milo.Lipsync:
    """Model output (float 0-1, [frames, MOUTH_CHANNELS], on the audio) as file-ready weights,
    with a face track added."""
    led = np.concatenate([mouth[LEAD_FRAMES:], np.zeros((LEAD_FRAMES, mouth.shape[1]), mouth.dtype)])
    led = np.where(led < SMALLEST_WEIGHT_KEPT, 0.0, led)
    weights = np.concatenate([led, face.face_track(led)], axis=1)
    return milo.Lipsync(milo.MOUTH_CHANNELS + milo.FACE_CHANNELS,
                        np.clip(np.rint(weights * 255.0), 0, 255).astype(np.uint8))


TAIL_SECONDS = 2.0  # lipsync kept after the last sung note when there is no audio to give the length


def lead_vocal_notes(song_folder: Path) -> list[chart.VocalNote] | None:
    """The sung notes of PART VOCALS (else HARM1), or None when the song has no vocal chart."""
    midi_path = song_folder / "notes.mid"
    if not midi_path.exists():
        return None
    parts = chart.read_vocal_parts(midi_path)
    return parts.get(0) or parts.get(1)


def lipsync_for_song(network: model.MouthNet, stems: list[Path], notes: list[chart.VocalNote] | None,
                     style: int = model.DEFAULT_STYLE) -> milo.Lipsync | None:
    """None when there is nothing to go on: no vocal chart and no audible vocal stem."""
    mel = None
    loudness = None
    if stems:
        mel = features.log_mel(features.decode_and_mix(stems))
        loudness = model.song_loudness(mel)
        if loudness < SILENT_STEM_LOUDNESS:
            mel = None
    if mel is None and not notes:
        return None
    if mel is not None:
        frame_count = (len(mel) + 1) // dataset.FEATURES_PER_LIPSYNC_FRAME
    else:
        frame_count = int((notes[-1].end + TAIL_SECONDS) * milo.FRAMES_PER_SECOND)
    schedule = dataset.phoneme_schedule(notes, frame_count)[0] if notes else None
    return mouth_to_lipsync(model.predict(network, frame_count, mel, schedule, style, loudness))


def lipsync_by_rules(notes: list[chart.VocalNote]) -> milo.Lipsync:
    """Rock Band 1's look from the chart alone (rules.py), with a face track added. It sits on
    the notes as the Rock Band 1 files do, so it is not moved ahead."""
    mouth = rules.mouth_for_notes(notes)
    weights = np.concatenate([mouth, face.face_track(mouth)], axis=1)
    return milo.Lipsync(milo.MOUTH_CHANNELS + milo.FACE_CHANNELS,
                        np.clip(np.rint(weights * 255.0), 0, 255).astype(np.uint8))


def existing_lipsync_source(song_folder: Path) -> Path | None:
    """A milo or .voc in the folder that this tool did not write."""
    for path in sorted(song_folder.iterdir()):
        name = path.name.lower()
        if name == GENERATED_FILE_NAME:
            continue
        if name.endswith(dataset.MILO_EXTENSIONS) or name.endswith(".voc"):
            return path
    return None


def generate_for_song(network: model.MouthNet | None, song_folder: Path, force: bool, dry_run: bool,
                      style: int = model.DEFAULT_STYLE) -> str:
    """Returns what was done: "written", "kept", or the reason the song was skipped. Without a
    network the lipsync is made by rules from the vocal chart."""
    if existing_lipsync_source(song_folder) is not None:
        return "has its own lipsync"
    target = song_folder / GENERATED_FILE_NAME
    if target.exists() and not force:
        return "kept"
    notes = lead_vocal_notes(song_folder)
    if network is None:
        if not notes:
            return "no vocal chart"
        if dry_run:
            return "would write"
        lipsync = lipsync_by_rules(notes)
    else:
        stems = features.find_vocal_stems(song_folder)
        if not stems and not notes:
            return "no vocal stem or vocal chart"
        if dry_run:
            return "would write"
        lipsync = lipsync_for_song(network, stems, notes, style)
    if lipsync is None:
        return "no vocal chart and a silent vocal stem"
    milo.write_lipsync_milo(target, lipsync)
    return "written"


def clean(root: Path, dry_run: bool) -> list[Path]:
    """Removes every file this tool generated under root."""
    generated = sorted(path for path in root.rglob("*") if path.name.lower() == GENERATED_FILE_NAME)
    if not dry_run:
        for path in generated:
            path.unlink()
    return generated
