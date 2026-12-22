



# yarg-lipsync

Makes Rock Band style lipsync for songs that have none, so the singer in YARG mouths the words. It writes one file,
`generated-lipsync.milo_xbox`, into a song's folder, and YARG plays it the way it plays a song's own milo. A song that
already has lipsync is never touched.

[![The same 15 seconds of a song twice: YARG's own lipsync on the left, this project's on the right](docs/lipsync-comparison.webp)](https://github.com/user-attachments/assets/a262b68e-4848-48e4-a713-93956c047bfb)

*Left: what YARG does for a song with no lipsync. Right: the same song with a file from lipsync-builder.
Click it for the video with sound.*

## Run It

1. Download it form the Releases and unzip
2. Run the program.


```bash
lipsync-builder "Songs/Some Artist - Some Song"     # one song
lipsync-builder "Songs"                             # every song under the folder
lipsync-builder "Songs" --dry-run | --force | --clean | --verbose #dry-run says what it would write, force outputs even if there's already a file there. Clean deletes generated files
```

If you choose a folder, it'll serach that folder and all folders, looking for any songs without lipsyncs, and generate them.


## How it works

This program contains a small neural net trained on existing songs that have lipsync data, and can copy Rock Band's lip models pretty closely. It only uses the lyrics, it does not use the audio stream at all to generate it. 

Rock Band's lipsync is made from the lyrics: each syllable's consonant shape sits on the note start, its vowel shape
is held for the note, and diphthongs glide to a second shape at the note end. So the tool looks the lyrics up in the
CMU Pronouncing Dictionary (`data/cmudict.txt`), lays the phonemes out on the vocal notes (`phonemes.py`), and a
network (`model.py`) turns that, plus the vocal stem when there is one, into the 30 mouth channels at 30 fps. Brows and
blinks are drawn at random per phrase (`face.py`). `milo.py` reads and writes the milo container.


## Rebuilding the model

If you really want to, the original Python code is here too. You could rebuild the model if you're super ambitious.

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
