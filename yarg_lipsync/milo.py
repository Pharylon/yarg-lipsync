"""Reads Rock Band milo files and their lipsync data, and writes lipsync-only milo files.

The reader is a port of YARG.Core's YARGMiloReader and MiloLipsync. A lipsync is a list of channel
names and one row of 0-255 weights per frame at 30 fps; a weight holds until it is written again.
"""

from __future__ import annotations

import base64
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FRAMES_PER_SECOND = 30
BARRIER = b"\xAD\xDE\xAD\xDE"

MAGIC_UNCOMPRESSED = 0xCABEDEAF
MAGIC_ZLIB = 0xCBBEDEAF
MAGIC_GZIP = 0xCCBEDEAF
MAGIC_ZLIB_FLAGGED = 0xCDBEDEAF
BLOCK_NOT_COMPRESSED_FLAG = 1 << 24
CONTAINER_DATA_OFFSET = 2064

VISEMES = ["Bump", "Cage", "Church", "Earth", "Eat", "Fave", "If", "New", "Oat", "Ox", "Roar", "Size",
           "Though", "Told", "Wet"]
MOUTH_CHANNELS = [f"{viseme}_{level}" for viseme in VISEMES for level in ("hi", "lo")]
FACE_CHANNELS = ["Blink", "Brow_aggressive", "Brow_down", "Brow_dramatic", "Brow_openmouthed", "Brow_pouty",
                 "Brow_up", "Squint", "Wide_eyed"]
EXPRESSION_CHANNELS = [
    "exp_banger_oohface_01", "exp_banger_roar_01", "exp_banger_slackjawed_01", "exp_banger_teethgrit_01",
    "exp_dramatic_happy_eyesclosed_01", "exp_dramatic_happy_eyesopen_01", "exp_dramatic_mouthopen_01",
    "exp_dramatic_pouty_01", "exp_rocker_bassface_aggressive_01", "exp_rocker_bassface_cool_01",
    "exp_rocker_shout_eyesclosed_01", "exp_rocker_shout_eyesopen_01", "exp_rocker_shout_quick_01",
    "exp_rocker_slackjawed_01", "exp_rocker_smile_intense_01", "exp_rocker_smile_mellow_01",
    "exp_rocker_soloface_01", "exp_rocker_teethgrit_happy_01", "exp_rocker_teethgrit_pained_01",
    "exp_spazz_eyesclosed_01", "exp_spazz_snear_intense_01", "exp_spazz_snear_mellow_01",
    "exp_spazz_tongueout_front_01", "exp_spazz_tongueout_side_01",
]
ALL_CHANNELS = MOUTH_CHANNELS + FACE_CHANNELS + EXPRESSION_CHANNELS
MOUTH_LO_INDEXES = [index for index, name in enumerate(MOUTH_CHANNELS) if name.endswith("_lo")]
MOUTH_HI_INDEXES = [index for index, name in enumerate(MOUTH_CHANNELS) if name.endswith("_hi")]

# The directory of a Rock Band 3 milo that holds one CharLipSync named song.lipsync, up to and
# including the barrier before the file. It is the same 466 bytes in all 200 such reference files.
_LIPSYNC_ONLY_DIRECTORY = zlib.decompress(base64.b64decode(
    "eNpjYGCQYWBg4PRPykpNLnHJLAJy2HMyC4or85KBTBYgFgViRiDmds5ILPLJLAiGSPEU5+el6yGUSgMxEwMqYLc3Zfm8H4hB"
    "HHvhs1YgvB+I7S6yvgZh+0DW14fvbr4Ows5ADFK3vwGi2b6BAQOAxI44YIoh60OXc3HAVIsMcNkH0ofLDdjsO4JFPS4+zA/o"
    "ZuzHoR7ZD4wMOMHae2vvAQCloz6b"))
_LIPSYNC_HEADER_V28 = bytes.fromhex("0000000100000002000000000000000000")
_LIPSYNC_TRAILER_V28 = bytes(4)


@dataclass
class MiloEntry:
    type: str
    data: bytes


@dataclass
class Lipsync:
    names: list[str]
    weights: np.ndarray  # uint8, [frames, len(names)]

    def channels(self, wanted: list[str]) -> np.ndarray:
        """The weights of the wanted channels in that order; a channel the file lacks is all zero."""
        index_by_name = {name: index for index, name in enumerate(self.names)}
        result = np.zeros((len(self.weights), len(wanted)), dtype=np.uint8)
        for column, name in enumerate(wanted):
            if name in index_by_name:
                result[:, column] = self.weights[:, index_by_name[name]]
        return result


def _inflate(block: bytes, window_bits: int) -> bytes:
    return zlib.decompressobj(window_bits).decompress(block)


def decompress_container(raw: bytes) -> bytes:
    magic, data_offset, block_count, _ = struct.unpack_from("<4I", raw, 0)
    if magic not in (MAGIC_UNCOMPRESSED, MAGIC_ZLIB, MAGIC_GZIP, MAGIC_ZLIB_FLAGGED):
        raise ValueError("not a milo file")
    block_sizes = struct.unpack_from(f"<{block_count}I", raw, 16)
    blocks = []
    position = data_offset
    for size in block_sizes:
        compressed = magic in (MAGIC_ZLIB, MAGIC_GZIP)
        if magic == MAGIC_ZLIB_FLAGGED:
            compressed = (size & BLOCK_NOT_COMPRESSED_FLAG) == 0
            size &= ~BLOCK_NOT_COMPRESSED_FLAG
        block = raw[position:position + size]
        position += size
        if not compressed:
            blocks.append(block)
        elif magic == MAGIC_ZLIB:
            blocks.append(_inflate(block, -15))
        elif magic == MAGIC_GZIP:
            blocks.append(_inflate(block, 31))
        else:
            blocks.append(_inflate(block[4:-1], -15))
    return b"".join(blocks)


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.position = 0

    def uint32(self) -> int:
        value = struct.unpack_from(">I", self.data, self.position)[0]
        self.position += 4
        return value

    def byte(self) -> int:
        value = self.data[self.position]
        self.position += 1
        return value

    def string(self) -> str:
        length = self.uint32()
        value = self.data[self.position:self.position + length]
        self.position += length
        return value.decode("latin1")

    def until_barrier(self) -> bytes:
        end = self.data.index(BARRIER, self.position)
        value = self.data[self.position:end]
        self.position = end + len(BARRIER)
        return value


def _read_directory(reader: _Reader, entries: dict[str, MiloEntry]) -> None:
    expected_matrix_count = 7
    reader.uint32()  # version
    reader.string()  # type
    reader.string()  # name
    reader.uint32()
    reader.uint32()
    entry_count = reader.uint32()
    names = [(reader.string(), reader.string()) for _ in range(entry_count)]
    reader.uint32()
    if reader.uint32() == expected_matrix_count:
        reader.position -= 4
    else:
        reader.string()
    if reader.uint32() == expected_matrix_count:
        reader.position -= 4
    else:
        reader.uint32()
    matrix_count = reader.uint32()
    reader.position += matrix_count * 12 * 4
    reader.uint32()
    reader.byte()
    reader.uint32()
    for _ in range(reader.uint32()):
        reader.string()
    reader.byte()
    child_count = reader.uint32()
    for _ in range(child_count):
        reader.string()
    if reader.data[reader.position] == 1:
        reader.position += 2
    for _ in range(child_count):
        _read_directory(reader, entries)
    reader.until_barrier()
    for entry_type, entry_name in names:
        try:
            entries[entry_name] = MiloEntry(entry_type, reader.until_barrier())
        except ValueError:
            break


def read_milo(path: str | Path) -> dict[str, MiloEntry]:
    """Every file in the milo by name, subdirectories included."""
    entries: dict[str, MiloEntry] = {}
    _read_directory(_Reader(decompress_container(Path(path).read_bytes())), entries)
    return entries


def parse_lipsync(data: bytes) -> Lipsync:
    position = struct.unpack_from("<I", data, 8)[0] + 17
    name_count = struct.unpack_from(">I", data, position)[0]
    position += 4
    names = []
    for _ in range(name_count):
        length = struct.unpack_from(">I", data, position)[0]
        position += 4
        names.append(data[position:position + length].decode("latin1"))
        position += length
    frame_count, _frame_byte_count = struct.unpack_from(">2I", data, position)
    position += 8

    weights = np.zeros((frame_count, name_count), dtype=np.uint8)
    current = np.zeros(name_count, dtype=np.uint8)
    for frame in range(frame_count):
        change_count = data[position]
        position += 1
        for _ in range(change_count):
            current[data[position]] = data[position + 1]
            position += 2
        weights[frame] = current
    return Lipsync(names, weights)


def read_lipsync(path: str | Path, part: str = "song.lipsync") -> Lipsync | None:
    entry = read_milo(path).get(part)
    if entry is None or len(entry.data) < 32:
        return None
    return parse_lipsync(entry.data)


def encode_lipsync(lipsync: Lipsync) -> bytes:
    """A Rock Band 3 CharLipSync: only the channels that are ever non-zero, as per-frame changes."""
    weights = np.asarray(lipsync.weights, dtype=np.uint8)
    used = [index for index in range(weights.shape[1]) if weights[:, index].any()]
    names = [lipsync.names[index] for index in used]
    weights = weights[:, used]

    frames = bytearray()
    previous = np.zeros(len(used), dtype=np.uint8)
    for row in weights:
        changed = np.nonzero(row != previous)[0]
        frames.append(len(changed))
        for index in changed:
            frames.append(int(index))
            frames.append(int(row[index]))
        previous = row

    out = bytearray(_LIPSYNC_HEADER_V28)
    out += struct.pack(">I", len(names))
    for name in names:
        encoded = name.encode("latin1")
        out += struct.pack(">I", len(encoded)) + encoded
    out += struct.pack(">2I", len(weights), len(frames))
    out += frames
    out += _LIPSYNC_TRAILER_V28
    if BARRIER in out:
        raise ValueError("lipsync data contains the milo barrier bytes")
    return bytes(out)


def build_lipsync_milo(lipsync: Lipsync) -> bytes:
    """An uncompressed Rock Band 3 milo holding the lipsync as song.lipsync."""
    body = _LIPSYNC_ONLY_DIRECTORY + encode_lipsync(lipsync) + BARRIER
    header = struct.pack("<5I", MAGIC_UNCOMPRESSED, CONTAINER_DATA_OFFSET, 1, len(body), len(body))
    return header.ljust(CONTAINER_DATA_OFFSET, b"\0") + body


def write_lipsync_milo(path: str | Path, lipsync: Lipsync) -> None:
    Path(path).write_bytes(build_lipsync_milo(lipsync))
