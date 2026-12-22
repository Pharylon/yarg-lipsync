"""Audio decoding and the log-mel features the model reads.

Feature frame k is centred on sample k * HOP_LENGTH, so at 60 feature frames a second the lipsync
frame j (30 fps) lines up with feature frame 2 * j.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24000
HOP_LENGTH = 400
FEATURE_FRAMES_PER_SECOND = SAMPLE_RATE // HOP_LENGTH
FFT_SIZE = 1024
MEL_BAND_COUNT = 64
MEL_LOWEST_HZ = 60.0
MEL_HIGHEST_HZ = 11000.0
LOG_FLOOR = 1e-6
AUDIO_EXTENSIONS = (".ogg", ".opus", ".mp3", ".wav", ".flac")


def find_vocal_stems(song_folder: Path) -> list[Path]:
    """vocals.ogg, or vocals_1.ogg and vocals_2.ogg, in any supported audio format."""
    return sorted(
        path for path in song_folder.iterdir()
        if path.suffix.lower() in AUDIO_EXTENSIONS
        and (path.stem.lower() == "vocals" or path.stem.lower().startswith("vocals_")))


def decode_audio(path: Path) -> np.ndarray:
    """The file as mono float32 at SAMPLE_RATE."""
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True, check=True)
    return np.frombuffer(result.stdout, dtype=np.float32)


def decode_and_mix(paths: list[Path]) -> np.ndarray:
    tracks = [decode_audio(path) for path in paths]
    mixed = np.zeros(max(len(track) for track in tracks), dtype=np.float32)
    for track in tracks:
        mixed[:len(track)] += track
    return mixed


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def mel_filterbank() -> np.ndarray:
    """Triangular filters, [MEL_BAND_COUNT, FFT_SIZE // 2 + 1], each with a peak of 1."""
    bin_hz = np.arange(FFT_SIZE // 2 + 1) * SAMPLE_RATE / FFT_SIZE
    edges_hz = _mel_to_hz(np.linspace(_hz_to_mel(MEL_LOWEST_HZ), _hz_to_mel(MEL_HIGHEST_HZ), MEL_BAND_COUNT + 2))
    filters = np.zeros((MEL_BAND_COUNT, len(bin_hz)), dtype=np.float32)
    for band in range(MEL_BAND_COUNT):
        low, centre, high = edges_hz[band], edges_hz[band + 1], edges_hz[band + 2]
        rising = (bin_hz - low) / (centre - low)
        falling = (high - bin_hz) / (high - centre)
        filters[band] = np.maximum(0.0, np.minimum(rising, falling))
    return filters


_FILTERBANK = mel_filterbank()
_WINDOW = np.hanning(FFT_SIZE + 1)[:-1].astype(np.float32)


def log_mel(audio: np.ndarray) -> np.ndarray:
    """Natural-log mel power, float32 [1 + len(audio) // HOP_LENGTH, MEL_BAND_COUNT]."""
    padded = np.pad(audio, FFT_SIZE // 2, mode="constant")
    frame_count = 1 + len(audio) // HOP_LENGTH
    result = np.empty((frame_count, MEL_BAND_COUNT), dtype=np.float32)
    frames_per_chunk = 4096
    for chunk_start in range(0, frame_count, frames_per_chunk):
        chunk_end = min(frame_count, chunk_start + frames_per_chunk)
        sample_indexes = (np.arange(chunk_start, chunk_end)[:, None] * HOP_LENGTH + np.arange(FFT_SIZE)[None, :])
        spectrum = np.fft.rfft(padded[sample_indexes] * _WINDOW, axis=1)
        power = (spectrum.real ** 2 + spectrum.imag ** 2).astype(np.float32)
        result[chunk_start:chunk_end] = np.log(power @ _FILTERBANK.T + LOG_FLOOR)
    return result


def loudness_envelope(mel: np.ndarray) -> np.ndarray:
    """Log of the summed mel power per feature frame."""
    peak = mel.max(axis=1, keepdims=True)
    return (peak[:, 0] + np.log(np.exp(mel - peak).sum(axis=1))).astype(np.float32)
