"""The mouth network: mouth channel weights at 30 fps from the vocal audio (log-mel features at
60 fps), from the phonemes of the charted lyrics, or from both.

Authored lipsync is the lyrics' phonemes timed against the singing, so the chart says which shapes
to make and the audio says exactly when. Either input may be missing: a song with no vocal chart
is done from audio alone, and one with no vocal stem from the chart alone.

It is only table lookups, matrix multiplies and ReLUs so the game can run it later without a
machine learning library. Each output frame sees about two seconds on either side.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn

from . import dataset, features, milo, phonemes

# Features are taken relative to the song's loud level (the 95th percentile of its loudness), so
# the stem's recording level does not matter. They are clipped, then scaled to roughly -2..2.
RELATIVE_FLOOR = -14.0
RELATIVE_CEILING = 4.0
RELATIVE_CENTRE = -6.0
RELATIVE_SCALE = 4.0
LOUDNESS_PERCENTILE = 95

DILATIONS = (1, 2, 4, 8, 16, 1, 2, 4, 8, 16)
INITIAL_OUTPUT_BIAS = -3.0  # the mouth is shut most of the time, so start there

NO_CHART = len(phonemes.PHONEMES) + 1  # phoneme input for a song without a vocal chart
PHONEME_INPUT_COUNT = NO_CHART + 1
DEFAULT_STYLE = dataset.STYLE_ROCK_BAND_3

PREDICT_WINDOW_FRAMES = 1024  # lipsync frames
PREDICT_CONTEXT_FRAMES = 128  # must exceed the 63 frames the dilated blocks reach on each side
PREDICT_BATCH_SIZE = 8


def song_loudness(mel: np.ndarray) -> float:
    return float(np.percentile(features.loudness_envelope(mel.astype(np.float32)), LOUDNESS_PERCENTILE))


def normalise(mel: torch.Tensor, loudness: torch.Tensor | float) -> torch.Tensor:
    relative = torch.clamp(mel - loudness, RELATIVE_FLOOR, RELATIVE_CEILING)
    return (relative - RELATIVE_CENTRE) / RELATIVE_SCALE


class Taps(nn.Module):
    """A 1D convolution over [batch, frames, channels], done as one matrix multiply on the frames
    at the given offsets side by side. (The GPU library's own convolution is 12 times slower on
    this network, and a matrix multiply is all the game will need to run it.)"""

    def __init__(self, input_width: int, output_width: int, offsets: tuple[int, ...], stride: int = 1):
        super().__init__()
        self.offsets = offsets
        self.stride = stride
        self.linear = nn.Linear(input_width * len(offsets), output_width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reach = max(abs(offset) for offset in self.offsets)
        frame_count = x.shape[1]
        padded = functional.pad(x, (0, 0, reach, reach))
        x = torch.cat([padded[:, reach + offset:reach + offset + frame_count] for offset in self.offsets], dim=-1)
        return self.linear(x[:, ::self.stride])


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.first = Taps(width, width, (-dilation, 0, dilation))
        self.second = nn.Linear(width, width)
        # The branch starts switched off, which keeps a deep stack without normalisation layers stable.
        self.gain = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gain * self.second(torch.relu(self.first(torch.relu(x))))


class MouthNet(nn.Module):
    def __init__(self, width: int = 192, output_count: int = len(milo.MOUTH_CHANNELS)):
        super().__init__()
        self.width = width
        self.output_count = output_count
        self.stem = Taps(features.MEL_BAND_COUNT, width, (-2, -1, 0, 1, 2))
        # Halves 60 fps to 30 fps; output frame j is centred on input frame 2j.
        self.downsample = Taps(width, width, (-1, 0, 1), stride=2)
        self.no_audio = nn.Parameter(torch.zeros(width))
        self.phoneme_embedding = nn.Embedding(PHONEME_INPUT_COUNT, width)
        self.style_embedding = nn.Embedding(dataset.STYLE_COUNT, width)
        self.blocks = nn.ModuleList(ResidualBlock(width, dilation) for dilation in DILATIONS)
        self.head = nn.Linear(width, output_count)
        nn.init.constant_(self.head.bias, INITIAL_OUTPUT_BIAS)

    def forward(self, normalised_mel: torch.Tensor, phoneme_ids: torch.Tensor, style: torch.Tensor,
                has_audio: torch.Tensor) -> torch.Tensor:
        """normalised_mel [batch, 2 * frames, mel bands], phoneme_ids [batch, frames] (NO_CHART
        where there is no chart), style [batch], has_audio [batch] bool -> weights 0-1,
        [batch, frames, outputs]."""
        audio = self.downsample(torch.relu(self.stem(normalised_mel)))
        audio = torch.where(has_audio[:, None, None], audio, self.no_audio.expand_as(audio))
        x = audio + self.phoneme_embedding(phoneme_ids) + self.style_embedding(style)[:, None]
        for block in self.blocks:
            x = block(x)
        return torch.sigmoid(self.head(torch.relu(x)))


def save(model: MouthNet, path, extra: dict | None = None) -> None:
    torch.save({"width": model.width, "output_count": model.output_count, "state": model.state_dict(),
                **(extra or {})}, path)


def load(path, device: str = "cpu") -> MouthNet:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = MouthNet(checkpoint["width"], checkpoint["output_count"])
    model.load_state_dict(checkpoint["state"])
    return model.to(device).eval()


@torch.no_grad()
def predict(model: MouthNet, frame_count: int, mel: np.ndarray | None = None, schedule: np.ndarray | None = None,
            style: int = DEFAULT_STYLE, loudness: float | None = None) -> np.ndarray:
    """Mouth weights 0-1 for a whole song, float32 [frame_count, outputs], from the vocal stem's
    log-mel features, the chart's phoneme schedule, or both.

    The song is run in windows of one fixed size, overlapping by more than the network can see.
    """
    device = next(model.parameters()).device
    kept_per_window = PREDICT_WINDOW_FRAMES - 2 * PREDICT_CONTEXT_FRAMES
    window_count = max(1, -(-frame_count // kept_per_window))
    padded_frames = window_count * kept_per_window + 2 * PREDICT_CONTEXT_FRAMES
    starts = range(0, window_count * kept_per_window, kept_per_window)

    padded_mel = np.zeros((2 * padded_frames, features.MEL_BAND_COUNT), dtype=np.float32)
    if mel is not None:
        if loudness is None:
            loudness = song_loudness(mel)
        padded_mel[:] = loudness + RELATIVE_FLOOR
        usable = min(len(mel), 2 * frame_count)
        padded_mel[2 * PREDICT_CONTEXT_FRAMES:2 * PREDICT_CONTEXT_FRAMES + usable] = mel[:usable]
    padded_ids = np.full(padded_frames, NO_CHART if schedule is None else phonemes.SILENCE, dtype=np.int64)
    if schedule is not None:
        usable = min(len(schedule), frame_count)
        padded_ids[PREDICT_CONTEXT_FRAMES:PREDICT_CONTEXT_FRAMES + usable] = schedule[:usable]

    mel_windows = torch.from_numpy(np.stack([padded_mel[2 * start:2 * (start + PREDICT_WINDOW_FRAMES)] for start in starts]))
    id_windows = torch.from_numpy(np.stack([padded_ids[start:start + PREDICT_WINDOW_FRAMES] for start in starts]))
    outputs = []
    for first in range(0, window_count, PREDICT_BATCH_SIZE):
        mel_batch = mel_windows[first:first + PREDICT_BATCH_SIZE].to(device)
        id_batch = id_windows[first:first + PREDICT_BATCH_SIZE].to(device)
        batch_size = len(mel_batch)
        result = model(normalise(mel_batch, loudness or 0.0), id_batch,
                       torch.full((batch_size,), style, dtype=torch.long, device=device),
                       torch.full((batch_size,), mel is not None, dtype=torch.bool, device=device))
        outputs.append(result[:, PREDICT_CONTEXT_FRAMES:-PREDICT_CONTEXT_FRAMES].cpu().numpy())
    return np.concatenate(outputs).reshape(-1, model.output_count)[:frame_count]
