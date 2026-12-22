"""Command line entry point: python -m yarg_lipsync.cli <command>."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

DEFAULT_SONGS = Path.home() / "songs" / "all_songs"
DEFAULT_MODEL = "mouth-v2"


def _build(arguments: argparse.Namespace) -> None:
    # One maths thread per worker process; otherwise every worker starts a thread per core.
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from . import dataset
    started = time.time()
    entries = dataset.build(arguments.songs, arguments.workers)
    failed = [entry for entry in entries if "error" in entry]
    print(f"{len(entries)} songs cached in {time.time() - started:.0f} s, {len(failed)} failed")
    for entry in failed:
        print(entry["folder"])
        print(entry["error"])


def _split(arguments: argparse.Namespace) -> None:
    from . import dataset, splits
    split = splits.write_split(dataset.load_index())
    print({name: len(songs) for name, songs in split.items()})


def _train(arguments: argparse.Namespace) -> None:
    from . import train
    settings = train.Settings(name=arguments.name, width=arguments.width, steps=arguments.steps,
                              validate_every=arguments.validate_every)
    print("best checkpoint:", train.train(settings))


def _evaluate(arguments: argparse.Namespace) -> None:
    import json
    import numpy as np
    from . import baselines, evaluate, model, train
    songs = train.load_songs(arguments.split)
    if baselines.LOUDNESS_CURVE_PATH.exists():
        curve = json.loads(baselines.LOUDNESS_CURVE_PATH.read_text())
    else:
        curve = baselines.fit_loudness_curve(train.load_songs("train")[::8])
    networks = {name: model.load(train.MODEL_ROOT / name / "best.pt", arguments.device) for name in arguments.models}
    scores: dict[str, list] = {}
    for song in songs:
        authored = song.mouth.astype(np.float32) / 255.0
        yarg = baselines.load_yarg_dump(song.id)
        candidates = {"yarg generator": yarg,
                      "loudness only": baselines.loudness_only(song.mel, song.loudness, curve),
                      "yarg shapes, loudness": baselines.hybrid(yarg, song.mel, song.loudness, curve)}
        for name, network in networks.items():
            for mode in train.INPUT_MODES:
                candidates[f"{name}, {mode}"] = train.predict_song(network, song, mode)
        for name, candidate in candidates.items():
            scores.setdefault(name, []).append(evaluate.score_song(candidate, authored))
    print(f"{len(songs)} {arguments.split} songs")
    print(evaluate.format_table({name: evaluate.average(values) for name, values in scores.items()}))


def _evaluate_rules(arguments: argparse.Namespace) -> None:
    import json
    import numpy as np
    from . import baselines, chart, dataset, evaluate, milo, model, rules, splits, train
    entry_by_id = {entry["id"]: entry for entry in dataset.load_index()}
    entries = [entry_by_id[song["id"]] for name in arguments.splits for song in splits.load_split()[name]]
    entries = [entry for entry in entries
               if entry.get("style") == dataset.STYLE_ROCK_BAND_1 and 0 in entry.get("chart_parts", [])]
    network = model.load(train.MODEL_ROOT / arguments.model / "best.pt", arguments.device) if arguments.model else None
    scores: dict[str, list] = {}
    for entry in entries:
        cache = dataset.SONG_CACHE / entry["id"]
        # The files as they are, not moved onto the audio: the rules are timed to the chart.
        authored = np.load(cache / "targets.npy")[:, :len(milo.MOUTH_CHANNELS)].astype(np.float32) / 255.0
        notes = [chart.VocalNote(**note) for note in json.loads((cache / "notes.json").read_text())["0"]]
        candidates = {"rules": rules.mouth_for_notes(notes, len(authored))}
        if network is not None:
            song = train.load_song(entry)
            for mode in ("chart only", "chart and audio"):
                candidates[f"{arguments.model}, {mode}"] = train.predict_song(network, song, mode)
        if (baselines.YARG_DUMP_ROOT / f"{entry['id']}.u8").exists():
            candidates["yarg generator"] = baselines.load_yarg_dump(entry["id"])
        for name, candidate in candidates.items():
            scores.setdefault(name, []).append(evaluate.score_song(candidate, authored))
    print(f"{len(entries)} Rock Band 1 era songs of {', '.join(arguments.splits)}")
    print(evaluate.format_table({name: evaluate.average(values) for name, values in scores.items()}))


def _plot(arguments: argparse.Namespace) -> None:
    import json
    import numpy as np
    from . import baselines, chart, dataset, model, plot, train
    wanted = arguments.song.lower()
    matches = [entry for entry in dataset.load_index()
               if "error" not in entry and wanted in f"{entry['artist']} - {entry['name']}".lower()]
    if not matches:
        raise SystemExit(f"no cached song matches {arguments.song!r}")
    entry = matches[0]
    song = train.load_song(entry)
    notes = [chart.VocalNote(**note) for note in
             json.loads((dataset.SONG_CACHE / entry["id"] / "notes.json").read_text()).get("0", [])]
    network = model.load(train.MODEL_ROOT / arguments.model / "best.pt", arguments.device)
    curves = {"authored": song.mouth.astype(np.float32) / 255.0,
              arguments.model: train.predict_song(network, song, arguments.mode)}
    if arguments.yarg and (baselines.YARG_DUMP_ROOT / f"{entry['id']}.u8").exists():
        curves["YARG's generator"] = baselines.load_yarg_dump(entry["id"])
    title = f"{entry['artist']} - {entry['name']} ({entry['collection']}), {arguments.mode}"
    plot.plot_window(curves, notes, arguments.start, arguments.end, title, arguments.output)
    print(arguments.output)


STYLES = {"rb1": 0, "rb2": 1, "rb3": 2}  # dataset.STYLE_ROCK_BAND_1, _2, _3


def _generate(arguments: argparse.Namespace) -> None:
    import collections
    from . import generate
    network = None
    if not arguments.rules:
        from . import model, train
        network = model.load(train.MODEL_ROOT / arguments.model / "best.pt", arguments.device)
    outcomes: collections.Counter[str] = collections.Counter()
    for ini_path in sorted(arguments.folder.rglob("song.ini")):
        outcome = generate.generate_for_song(network, ini_path.parent, arguments.force, arguments.dry_run,
                                             STYLES[arguments.style])
        outcomes[outcome] += 1
        if outcome in ("written", "would write"):
            print(f"{outcome}: {ini_path.parent}", flush=True)
    for outcome, count in outcomes.most_common():
        print(f"{count:6d}  {outcome}")


def _clean(arguments: argparse.Namespace) -> None:
    from . import generate
    removed = generate.clean(arguments.folder, arguments.dry_run)
    for path in removed:
        print(path)
    print(f"{len(removed)} generated files {'found' if arguments.dry_run else 'removed'}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="yarg-lipsync")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="cache features and authored lipsync of every reference song")
    build.add_argument("--songs", type=Path, default=DEFAULT_SONGS)
    build.add_argument("--workers", type=int, default=10)
    build.set_defaults(run=_build)

    split = commands.add_parser("split", help="write the train / validation / test split from the cache index")
    split.set_defaults(run=_split)

    train = commands.add_parser("train", help="train the mouth network")
    train.add_argument("--name", default="mouth")
    train.add_argument("--width", type=int, default=192)
    train.add_argument("--steps", type=int, default=30000)
    train.add_argument("--validate-every", type=int, default=1000)
    train.set_defaults(run=_train)

    evaluate = commands.add_parser("evaluate", help="score the baselines and trained models against authored lipsync")
    evaluate.add_argument("models", nargs="*", help="names of trained models")
    evaluate.add_argument("--split", default="test")
    evaluate.add_argument("--device", default="cpu")
    evaluate.set_defaults(run=_evaluate)

    evaluate_rules = commands.add_parser(
        "evaluate-rules", help="score the rules (generate --rules) against the Rock Band 1 era reference songs")
    evaluate_rules.add_argument("--splits", nargs="+", default=["validation", "test"])
    evaluate_rules.add_argument("--model", default=None, help="also score this trained model on the same songs")
    evaluate_rules.add_argument("--device", default="cpu")
    evaluate_rules.set_defaults(run=_evaluate_rules)

    plot = commands.add_parser("plot", help="draw authored and generated curves of a reference song")
    plot.add_argument("song", help="text in 'artist - title'")
    plot.add_argument("--start", type=float, default=30.0, help="seconds")
    plot.add_argument("--end", type=float, default=40.0)
    plot.add_argument("--model", default=DEFAULT_MODEL)
    plot.add_argument("--mode", default="chart and audio", choices=["chart and audio", "chart only", "audio only"])
    plot.add_argument("--yarg", action="store_true", help="also draw YARG's own generator, where it was dumped")
    plot.add_argument("--device", default="cpu")
    plot.add_argument("--output", type=Path, default=Path("lipsync-plot.png"))
    plot.set_defaults(run=_plot)

    generate = commands.add_parser("generate", help="write a lipsync milo beside songs that have none")
    generate.add_argument("folder", type=Path)
    generate.add_argument("--model", default=DEFAULT_MODEL)
    generate.add_argument("--device", default="cpu")
    generate.add_argument("--style", default="rb3", choices=sorted(STYLES),
                          help="which Rock Band era's look to imitate: rb1 is crisp with wide openings, "
                               "rb3 blends smoothly and opens less, rb2 is in between")
    generate.add_argument("--rules", action="store_true",
                          help="no network and no audio: Rock Band 1's look by fixed rules from the vocal chart")
    generate.add_argument("--force", action="store_true", help="regenerate files this tool wrote before")
    generate.add_argument("--dry-run", action="store_true")
    generate.set_defaults(run=_generate)

    clean = commands.add_parser("clean", help="remove the lipsync milos this tool generated")
    clean.add_argument("folder", type=Path)
    clean.add_argument("--dry-run", action="store_true")
    clean.set_defaults(run=_clean)

    arguments = parser.parse_args()
    arguments.run(arguments)


if __name__ == "__main__":
    main()
