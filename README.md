# yarg-lipsync

Makes Rock Band style lipsync for songs that have none, so the singer in YARG mouths the words. It writes one file,
`generated-lipsync.milo_xbox`, into a song's folder, and YARG plays it the way it plays a song's own milo. A song that
already has lipsync is never touched.

[![The same 15 seconds of a song twice: YARG's own lipsync on the left, this project's on the right](docs/lipsync-comparison.webp)](docs/lipsync-comparison.mp4)

*Left: what YARG does for a song with no lipsync. Right: the same song with a file from lipsync-builder.
Click it for the video with sound.*

There are two programs here:

- **lipsync-builder** (`builder/`): a standalone program for players. Download it from this repository's releases.
- **The Python tool** (`yarg_lipsync/`): what the builder's network was trained and scored with.

## lipsync-builder

One self-contained file for Windows, Linux or macOS: no Python, no .NET install, no audio, no GPU. It reads a song's
`notes.mid` and writes the lipsync in the Rock Band 3 look, for one song folder or for every song under a folder.
`builder/README.txt` is its user guide and ships with it.

```bash
lipsync-builder "Songs/Some Artist - Some Song"     # one song
lipsync-builder "Songs"                             # every song under the folder
lipsync-builder "Songs" --dry-run | --force | --clean | --verbose
```

Building it needs the .NET 10 SDK:

```bash
builder/publish.sh                                   # builder/dist/: one package per system, about 20 MB each
.venv/bin/python builder/export-resources.py         # after retraining: weights, dictionary and milo header again
.venv/bin/python builder/check-against-python.py 100 # the builder against the Python tool, value by value
```

It is a port of the chart-only path of the Python tool (`chart.py`, `phonemes.py`, `model.py`, `generate.py`,
`milo.py`) and must stay in step with it: the network only works on the phoneme layout it was trained with. The check
compares every mouth weight; on 100 songs 13 of 20.7 million differed, each by 1 of 255. The face track is the same
rules with another random generator, so it differs from the Python tool's song by song.

Only the Linux package has been run. The Windows and macOS packages are built from the same code but untested.

## The Python tool

```bash
python3 -m venv .venv && .venv/bin/pip install -e .          # numpy, scipy, mido, matplotlib, torch; ffmpeg on the PATH
.venv/bin/python -m yarg_lipsync.cli generate <songs folder> --dry-run    # what it would write
.venv/bin/python -m yarg_lipsync.cli generate <songs folder>              # write them (add --device cuda to go faster)
.venv/bin/python -m yarg_lipsync.cli generate <folder> --style rb1 --force   # redo in another look
.venv/bin/python -m yarg_lipsync.cli generate <folder> --rules --force       # Rock Band 1's look by rules: no network, no audio
.venv/bin/python -m yarg_lipsync.cli clean <songs folder>                 # remove every file the tool wrote
```

`generate` needs a trained network in `~/.cache/yarg-lipsync/models/` (see "Rebuilding the model"), except with
`--rules`.

- A song is skipped when its folder already has a `.milo`, `.milo_xbox` or `.voc` the tool did not write.
- A song needs a vocal chart (`PART VOCALS` or `HARM1` in `notes.mid`), a `vocals.ogg`, or both. The chart matters
  most: with it the result is nearly as good without the vocal stem, so songs with one mixed audio file work too.
- `--style`: `rb3` (default) blends smoothly and opens the mouth less, `rb1` is crisp with wide openings, `rb2` is in
  between. These are the three looks Rock Band's own files have.
- `--rules` uses no network: it needs only the vocal chart and takes about 10 ms a song. It makes Rock Band 1's look
  (see below); `--style`, `--model` and `--device` do nothing with it.
- YARG reads the song folder when the song starts, so no rescan is needed after generating.

## How it works

Rock Band's lipsync is made from the lyrics: each syllable's consonant shape sits on the note start, its vowel shape
is held for the note, and diphthongs glide to a second shape at the note end. So the tool looks the lyrics up in the
CMU Pronouncing Dictionary (`data/cmudict.txt`), lays the phonemes out on the vocal notes (`phonemes.py`), and a
network (`model.py`) turns that, plus the vocal stem when there is one, into the 30 mouth channels at 30 fps. Brows and
blinks are drawn at random per phrase (`face.py`). `milo.py` reads and writes the milo container.

## The rules

Rock Band 1 era lipsync (Rock Band 1, its DLC, The Beatles: Rock Band) is a strict rule system on the charted notes,
with no lead and every shape at one level (140 of 255). `rules.py` reproduces it from the lyrics alone:

- Each phoneme has one shape (the two tables in `rules.py`); G, HH, K and NG have none.
- Everything moves in steps 30 ms apart, each landing on the nearest 30 fps frame.
- A consonant before the vowel is a bump that peaks on the note start (two steps up, two down); the vowel comes in as
  it goes. Two consonants share the bump. The first consonant after the vowel peaks on the note end; later ones are
  not shown.
- A vowel next to silence fades over four steps centred on the note's edge.
- AY, EY and OY glide to If, and AW and OW to Wet, on the curve `2 ** (10 * (progress - 1))`, arriving two steps
  before the note ends.
- When the next note starts within three steps (90 ms), the fades take three steps and the bumps are cut short.

The authored files hold If for a word their dictionary lacks; `rules.py` sounds the word out from its spelling instead.
This is the candidate for generating lipsync inside YARG, since it needs no weights: the port is `phonemes.py` and
`rules.py`, about 350 lines, plus CMUdict, which YARG already ships.

## Rebuilding the model

The network learns from a library of songs that have their own lipsync: song folders with a milo, a `notes.mid` and a
`vocals.ogg`.

```bash
.venv/bin/python -m yarg_lipsync.cli build --songs <library>   # cache features and lipsync curves in ~/.cache/yarg-lipsync
.venv/bin/python -m yarg_lipsync.cli split       # train / validation / test by artist
.venv/bin/python -m yarg_lipsync.cli train --name mouth-v2     # ~28 min on a Radeon RX 6800 XT
.venv/bin/python -m yarg_lipsync.cli evaluate mouth-v2         # scores on the held-out songs, with the baselines
.venv/bin/python -m yarg_lipsync.cli plot "enter sandman" --start 74 --end 82 --yarg --output plot.png
```

`evaluate` also scores YARG's own generator, from dumps made by `tools/DumpYargLipsync`, a console project that links
YARG.Core from a YARG checkout (set `YARG_REPO` to it). The same tool has `--milo <file> <out.tsv>`, which reads a
milo with YARG's reader to check a written file.

## Scores (98 held-out songs)

| | weight error | openness correlation | strongest shape matches authored |
|---|---|---|---|
| YARG's generator | 0.031 | 0.80 | 30% |
| this tool, chart and vocal stem | 0.017 | 0.91 | 60% |
| this tool, chart only | 0.017 | 0.91 | 59% |
| this tool, vocal stem only | 0.024 | 0.89 | 34% |

On the 21 held-out Rock Band 1 era songs (`evaluate-rules --model mouth-v2`):

| | weight error | openness correlation | strongest shape matches authored |
|---|---|---|---|
| YARG's generator | 0.024 | 0.71 | 37% |
| network, chart only | 0.005 | 0.97 | 86% |
| network, chart and vocal stem | 0.005 | 0.98 | 86% |
| rules (`--rules`) | 0.002 | 0.98 | 92% |

With the rules, 80% of the sung frames come out identical to the authored file, weight for weight. Most of the rest
is a step landing one frame off where notes run together, and words the authored files did not know.

## Licences

`data/cmudict.txt` is the CMU Pronouncing Dictionary; its notice is in `data/cmudict-LICENSE.txt`. The builder's
packages carry it and the .NET runtime's notice in `LICENSES.txt`.
