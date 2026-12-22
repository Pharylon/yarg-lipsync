"""Trains the audio-to-mouth network on the cached reference songs."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import dataset, evaluate, milo, model, splits

MODEL_ROOT = dataset.CACHE_ROOT / "models"
MOUTH_CHANNEL_COUNT = len(milo.MOUTH_CHANNELS)


@dataclass
class TrainingSong:
    id: str
    mel: np.ndarray  # float16 [feature frames, mel bands]
    mouth: np.ndarray  # uint8 [lipsync frames, mouth channels], moved to line up with the audio
    schedule: np.ndarray  # int8 [lipsync frames], the chart's phoneme on each frame
    loudness: float
    style: int


@dataclass
class Settings:
    name: str = "mouth"
    width: int = 192
    steps: int = 30000
    batch_size: int = 32
    clip_frames: int = 600  # lipsync frames per training clip, 20 seconds
    learning_rate: float = 2e-3
    openness_loss_weight: float = 0.5
    motion_loss_weight: float = 1.0
    gain_jitter: float = 1.0  # natural-log units the assumed song loudness is moved by, either way
    chart_only_share: float = 0.2  # of training clips given without audio
    audio_only_share: float = 0.15  # of training clips given without the chart
    validate_every: int = 1000
    seed: int = 1


def aligned_mouth(targets: np.ndarray, lag: int, frame_count: int) -> np.ndarray:
    """The authored mouth channels moved earlier by lag frames, so they sit on the audio, and cut
    or zero padded to frame_count."""
    mouth = targets[:, :MOUTH_CHANNEL_COUNT]
    aligned = np.zeros((frame_count, MOUTH_CHANNEL_COUNT), dtype=np.uint8)
    source_start = max(0, lag)
    target_start = max(0, -lag)
    length = min(len(mouth) - source_start, frame_count - target_start)
    if length > 0:
        aligned[target_start:target_start + length] = mouth[source_start:source_start + length]
    return aligned


def load_song(entry: dict) -> TrainingSong:
    cache = dataset.SONG_CACHE / entry["id"]
    mel = np.load(cache / "mel.npy")
    frame_count = (len(mel) + 1) // dataset.FEATURES_PER_LIPSYNC_FRAME
    mouth = aligned_mouth(np.load(cache / "targets.npy"), entry["mouth_lag"], frame_count)
    schedule = np.zeros(frame_count, dtype=np.int8)
    if (cache / "schedule.npy").exists():
        cached = np.load(cache / "schedule.npy")
        schedule[:min(frame_count, len(cached))] = cached[:frame_count]
    return TrainingSong(entry["id"], mel, mouth, schedule, entry["loudness"], entry["style"])


def load_songs(split_name: str) -> list[TrainingSong]:
    entry_by_id = {entry["id"]: entry for entry in dataset.load_index()}
    return [load_song(entry_by_id[song["id"]]) for song in splits.load_split()[split_name]]


@dataclass
class Batch:
    mel: torch.Tensor  # normalised, [batch, 2 * clip frames, mel bands]
    phoneme_ids: torch.Tensor  # [batch, clip frames]
    style: torch.Tensor  # [batch]
    has_audio: torch.Tensor  # [batch]
    mouth: torch.Tensor  # 0-1, [batch, clip frames, mouth channels]


def sample_batch(songs: list[TrainingSong], weights: np.ndarray, settings: Settings,
                 random: np.random.Generator, device: str) -> Batch:
    feature_frames = settings.clip_frames * dataset.FEATURES_PER_LIPSYNC_FRAME
    mel = np.empty((settings.batch_size, feature_frames, songs[0].mel.shape[1]), dtype=np.float32)
    mouth = np.empty((settings.batch_size, settings.clip_frames, MOUTH_CHANNEL_COUNT), dtype=np.uint8)
    phoneme_ids = np.empty((settings.batch_size, settings.clip_frames), dtype=np.int64)
    loudness = np.empty((settings.batch_size, 1, 1), dtype=np.float32)
    style = np.empty(settings.batch_size, dtype=np.int64)
    has_audio = np.ones(settings.batch_size, dtype=bool)
    for row, song_index in enumerate(random.choice(len(songs), size=settings.batch_size, p=weights)):
        song = songs[song_index]
        start = int(random.integers(0, len(song.mouth) - settings.clip_frames))
        feature_start = start * dataset.FEATURES_PER_LIPSYNC_FRAME
        mel[row] = song.mel[feature_start:feature_start + feature_frames]
        mouth[row] = song.mouth[start:start + settings.clip_frames]
        phoneme_ids[row] = song.schedule[start:start + settings.clip_frames]
        loudness[row] = song.loudness + random.uniform(-settings.gain_jitter, settings.gain_jitter)
        style[row] = song.style
        chance = random.random()
        if chance < settings.chart_only_share:
            has_audio[row] = False
        elif chance < settings.chart_only_share + settings.audio_only_share:
            phoneme_ids[row] = model.NO_CHART
    return Batch(model.normalise(torch.from_numpy(mel).to(device), torch.from_numpy(loudness).to(device)),
                 torch.from_numpy(phoneme_ids).to(device), torch.from_numpy(style).to(device),
                 torch.from_numpy(has_audio).to(device), torch.from_numpy(mouth).to(device).float() / 255.0)


def loss_terms(predicted: torch.Tensor, authored: torch.Tensor, settings: Settings) -> dict[str, torch.Tensor]:
    lo = milo.MOUTH_LO_INDEXES
    weight_error = (predicted - authored).abs().mean()
    openness_error = (predicted[..., lo].sum(-1) - authored[..., lo].sum(-1)).abs().mean()
    motion_error = ((predicted[:, 1:] - predicted[:, :-1]) - (authored[:, 1:] - authored[:, :-1])).abs().mean()
    return {"weights": weight_error,
            "openness": settings.openness_loss_weight * openness_error,
            "motion": settings.motion_loss_weight * motion_error}


INPUT_MODES = ("chart and audio", "chart only", "audio only")


def predict_song(network: model.MouthNet, song: TrainingSong, mode: str, style: int | None = None) -> np.ndarray:
    return model.predict(network, len(song.mouth),
                         mel=None if mode == "chart only" else song.mel,
                         schedule=None if mode == "audio only" else song.schedule,
                         style=song.style if style is None else style, loudness=song.loudness)


def validate(network: model.MouthNet, songs: list[TrainingSong]) -> dict[str, evaluate.Scores]:
    """Scores per input mode, each song rendered in its own authored style."""
    network.eval()
    scores = {mode: evaluate.average([evaluate.score_song(predict_song(network, song, mode),
                                                          song.mouth.astype(np.float32) / 255.0) for song in songs])
              for mode in INPUT_MODES}
    network.train()
    return scores


def train(settings: Settings) -> Path:
    torch.manual_seed(settings.seed)
    random = np.random.default_rng(settings.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output = MODEL_ROOT / settings.name
    output.mkdir(parents=True, exist_ok=True)
    (output / "settings.json").write_text(json.dumps(asdict(settings), indent=1))
    log = (output / "log.txt").open("a")

    def report(text: str) -> None:
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()

    training_songs = [song for song in load_songs("train") if len(song.mouth) > settings.clip_frames + 1]
    validation_songs = load_songs("validation")
    lengths = np.array([len(song.mouth) for song in training_songs], dtype=np.float64)
    report(f"{len(training_songs)} training songs ({lengths.sum() / 30 / 3600:.1f} h), "
           f"{len(validation_songs)} validation songs, on {device}")

    network = model.MouthNet(settings.width).to(device)
    report(f"{sum(parameter.numel() for parameter in network.parameters()):,} parameters")
    optimiser = torch.optim.AdamW(network.parameters(), lr=settings.learning_rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=settings.learning_rate,
                                                   total_steps=settings.steps, pct_start=0.05)
    best_error = float("inf")
    started = time.time()
    running: dict[str, float] = {}
    for step in range(1, settings.steps + 1):
        batch = sample_batch(training_songs, lengths / lengths.sum(), settings, random, device)
        predicted = network(batch.mel, batch.phoneme_ids, batch.style, batch.has_audio)
        terms = loss_terms(predicted, batch.mouth, settings)
        optimiser.zero_grad(set_to_none=True)
        sum(terms.values()).backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        for name, value in terms.items():
            running[name] = running.get(name, 0.0) + float(value.detach())

        if step % settings.validate_every == 0 or step == settings.steps:
            scores = validate(network, validation_songs)
            losses = " ".join(f"{name} {value / settings.validate_every:.4f}" for name, value in running.items())
            running = {}
            report(f"step {step} ({time.time() - started:.0f} s) train: {losses}")
            for mode, mode_scores in scores.items():
                report(f"    {mode:<15} error {mode_scores.error:.4f} singing {mode_scores.error_while_singing:.4f} "
                       f"openness r {mode_scores.openness_correlation:.3f} open f1 {mode_scores.open_f1:.3f} "
                       f"viseme {mode_scores.viseme_agreement:.3f} overlap {mode_scores.viseme_overlap:.3f} "
                       f"shift {mode_scores.shift:.2f}")
            model.save(network, output / "last.pt", {"settings": asdict(settings), "step": step})
            mean_error = float(np.mean([mode_scores.error for mode_scores in scores.values()]))
            if mean_error < best_error:
                best_error = mean_error
                model.save(network, output / "best.pt", {
                    "settings": asdict(settings), "step": step,
                    "validation": {mode: asdict(mode_scores) for mode, mode_scores in scores.items()}})
    log.close()
    return output / "best.pt"
