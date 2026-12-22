"""Checks the C# builder against the Python tool it was ported from.

Copies the notes.mid of a sample of songs into a scratch tree, runs the builder on it, and compares
every mouth weight it wrote with what the Python tool gives from the chart alone. The face channels
are drawn with another random generator, so only their overall statistics are compared.

Run from the lipsync folder: .venv/bin/python builder/check-against-python.py [song count] [builder executable]
"""

from __future__ import annotations

import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yarg_lipsync import dataset, face, generate, milo, model  # noqa: E402

LIBRARY = Path.home() / "songs" / "all_songs"
SCRATCH = Path.home() / ".cache" / "yarg-lipsync" / "tmp" / "builder-check"
NETWORK = Path.home() / ".cache" / "yarg-lipsync" / "models" / "mouth-v2" / "best.pt"
DEFAULT_BUILDER = Path(__file__).resolve().parent / "bin" / "Release" / "net10.0" / "lipsync-builder"


def python_lipsync(network: model.MouthNet, song_folder: Path) -> milo.Lipsync | None:
    notes = generate.lead_vocal_notes(song_folder)
    if not notes:
        return None
    frame_count = int((notes[-1].end + generate.TAIL_SECONDS) * milo.FRAMES_PER_SECOND)
    schedule = dataset.phoneme_schedule(notes, frame_count)[0]
    return generate.mouth_to_lipsync(model.predict(network, frame_count, None, schedule, model.DEFAULT_STYLE, None))


def face_statistics(weights: np.ndarray) -> dict[str, float]:
    """weights: uint8 [frames, FACE_CHANNELS]."""
    blink = weights[:, milo.FACE_CHANNELS.index("Blink")].astype(np.int32)
    blink_starts = int(((blink[1:] > 64) & (blink[:-1] <= 64)).sum())
    brows = weights[:, [index for index, name in enumerate(milo.FACE_CHANNELS) if name.startswith("Brow")]]
    return {"blinks per minute": blink_starts / (len(weights) / 30 / 60),
            "eyes shut share": float((blink > 200).mean()),
            "frames with brows": float((brows.max(axis=1) > 25).mean()),
            "mean brow level when used": float(brows[brows > 25].mean()) if (brows > 25).any() else 0.0}


def main() -> None:
    song_count = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    builder = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_BUILDER
    songs = sorted(path.parent for path in LIBRARY.rglob("notes.mid"))
    songs = random.Random(1).sample(songs, song_count)

    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    for index, song in enumerate(songs):
        target = SCRATCH / f"{index:03d} {song.name}"
        target.mkdir(parents=True)
        shutil.copy(song / "notes.mid", target / "notes.mid")

    started = time.time()
    run = subprocess.run([str(builder), str(SCRATCH)], capture_output=True, text=True)
    print(f"builder: exit {run.returncode}, {time.time() - started:.1f} s")
    print("\n".join(run.stdout.strip().splitlines()[-6:]))

    network = model.load(NETWORK, "cpu")
    compared = identical = 0
    total_values = differing_values = off_by_more_than_one = 0
    largest_difference = 0
    frame_count_mismatches = []
    missing = []
    python_face, builder_face = [], []
    for index, song in enumerate(songs):
        generated = SCRATCH / f"{index:03d} {song.name}" / generate.GENERATED_FILE_NAME
        expected = python_lipsync(network, song)
        if expected is None:
            if generated.exists():
                missing.append(f"{song.name}: the builder wrote a file for a song with no vocal chart")
            continue
        if not generated.exists():
            missing.append(f"{song.name}: the builder wrote nothing")
            continue
        written = milo.read_lipsync(generated)
        expected_mouth = expected.channels(milo.MOUTH_CHANNELS).astype(np.int32)
        written_mouth = written.channels(milo.MOUTH_CHANNELS).astype(np.int32)
        if expected_mouth.shape != written_mouth.shape:
            frame_count_mismatches.append(f"{song.name}: {written_mouth.shape[0]} frames, Python {expected_mouth.shape[0]}")
            continue
        difference = np.abs(expected_mouth - written_mouth)
        compared += 1
        identical += int(difference.max() == 0)
        total_values += difference.size
        differing_values += int((difference > 0).sum())
        off_by_more_than_one += int((difference > 1).sum())
        largest_difference = max(largest_difference, int(difference.max()))
        python_face.append(expected.channels(milo.FACE_CHANNELS))
        builder_face.append(written.channels(milo.FACE_CHANNELS))

    print(f"\nmouth weights: {compared} songs compared, {identical} identical in every value")
    print(f"  values that differ: {differing_values:,} of {total_values:,} "
          f"({differing_values / max(total_values, 1):.5%}); by more than 1 of 255: {off_by_more_than_one:,}; "
          f"largest difference {largest_difference}")
    for line in frame_count_mismatches + missing:
        print("  PROBLEM", line)
    if python_face:
        python_statistics = face_statistics(np.concatenate(python_face))
        builder_statistics = face_statistics(np.concatenate(builder_face))
        print("\nface channels over all compared songs (Python tool / builder):")
        for name in python_statistics:
            print(f"  {name}: {python_statistics[name]:.3f} / {builder_statistics[name]:.3f}")


if __name__ == "__main__":
    main()
