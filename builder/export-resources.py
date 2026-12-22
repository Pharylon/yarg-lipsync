"""Writes the files the C# builder embeds: the mouth network's weights, the pronunciation
dictionary and the milo directory block, all taken from the Python tool so both stay in step.

Run from the lipsync folder: .venv/bin/python builder/export-resources.py [model name]
"""

from __future__ import annotations

import gzip
import struct
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yarg_lipsync import milo, model, phonemes  # noqa: E402

MODELS = Path.home() / ".cache" / "yarg-lipsync" / "models"
RESOURCES = Path(__file__).resolve().parent / "Resources"
WEIGHTS_MAGIC = b"YLSW"
WEIGHTS_VERSION = 1


def write_weights(model_name: str) -> None:
    checkpoint = torch.load(MODELS / model_name / "best.pt", map_location="cpu", weights_only=False)
    state = checkpoint["state"]
    with open(RESOURCES / "mouth-network.weights", "wb") as output:
        output.write(WEIGHTS_MAGIC + struct.pack("<3I", WEIGHTS_VERSION, checkpoint["width"], len(state)))
        for name, tensor in state.items():
            encoded_name = name.encode("ascii")
            output.write(struct.pack("<I", len(encoded_name)) + encoded_name)
            output.write(struct.pack("<I", tensor.dim()) + struct.pack(f"<{tensor.dim()}I", *tensor.shape))
            output.write(tensor.contiguous().numpy().astype("<f4").tobytes())


def write_dictionary() -> None:
    """One word per line with its phonemes, as phonemes.dictionary() gives them."""
    lines = [f"{word} {' '.join(sounds)}" for word, sounds in phonemes.dictionary().items()
             if all(sound in phonemes.PHONEME_ID for sound in sounds)]
    with gzip.GzipFile(RESOURCES / "pronunciations.txt.gz", "wb", mtime=0) as output:
        output.write("\n".join(lines).encode("latin1"))


def write_milo_directory() -> None:
    (RESOURCES / "lipsync-directory.bin").write_bytes(milo._LIPSYNC_ONLY_DIRECTORY)


if __name__ == "__main__":
    RESOURCES.mkdir(exist_ok=True)
    write_weights(sys.argv[1] if len(sys.argv) > 1 else "mouth-v2")
    write_dictionary()
    write_milo_directory()
    assert model.NO_CHART == len(phonemes.PHONEMES) + 1
    for path in sorted(RESOURCES.iterdir()):
        print(f"{path.name}: {path.stat().st_size:,} bytes")
