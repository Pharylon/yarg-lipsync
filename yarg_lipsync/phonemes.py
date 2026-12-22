"""Turns a vocal part's lyrics into phonemes laid out in time.

Authored Rock Band lipsync is made from the phonemes of the lyrics, so this is the information a
generator needs from the chart: for every lipsync frame, which phoneme the singer is on. The
layout here is a plain guess from the notes (consonants around the note start and end, the vowel
across the note); the network moves it onto the audio.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from .chart import VocalNote

DICTIONARY_PATH = Path(__file__).resolve().parents[1] / "data" / "cmudict.txt"

VOWELS = ["AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"]
CONSONANTS = ["B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH", "T",
              "TH", "V", "W", "Y", "Z", "ZH"]
PHONEMES = VOWELS + CONSONANTS
SILENCE = 0  # frame value when nothing is sung; phoneme p is stored as PHONEMES.index(p) + 1
PHONEME_ID = {phoneme: index + 1 for index, phoneme in enumerate(PHONEMES)}
VOWEL_IDS = {PHONEME_ID[vowel] for vowel in VOWELS}

# Lyric markers: + continues the previous syllable over a pitch change, - joins to the next
# syllable, = joins with a written hyphen, the rest mark unpitched or hidden syllables.
SLIDE_MARKER = "+"
JOIN_MARKERS = "-="
STRIPPED_MARKERS = "#^*$%"
SPACE_MARKERS = "_§"

# Frames, at 30 fps, measured on authored lipsync once it is moved onto the audio.
ONSET_CONSONANT_FRAMES = 3
CODA_CONSONANT_FRAMES = 3
VOWEL_START_OFFSET = 1  # the vowel starts this many frames after the note does
SHORTEST_VOWEL_FRAMES = 2

_LETTER_GROUP_SOUNDS = [  # longest first; a crude spelling-to-sound table for words not in the dictionary
    ("tion", ["SH", "AH", "N"]), ("ough", ["AO"]), ("igh", ["AY"]), ("tch", ["CH"]), ("sch", ["SH"]),
    ("ch", ["CH"]), ("sh", ["SH"]), ("th", ["TH"]), ("ph", ["F"]), ("wh", ["W"]), ("ck", ["K"]), ("ng", ["NG"]),
    ("qu", ["K", "W"]), ("gh", []), ("kn", ["N"]), ("wr", ["R"]), ("ee", ["IY"]), ("ea", ["IY"]),
    ("oo", ["UW"]), ("ou", ["AW"]), ("ow", ["OW"]), ("oi", ["OY"]), ("oy", ["OY"]), ("ai", ["EY"]),
    ("ay", ["EY"]), ("au", ["AO"]), ("aw", ["AO"]), ("ie", ["IY"]), ("ei", ["EY"]), ("oa", ["OW"]),
    ("ue", ["UW"]), ("ar", ["AA", "R"]), ("er", ["ER"]), ("ir", ["ER"]), ("ur", ["ER"]), ("or", ["AO", "R"]),
    ("a", ["AE"]), ("b", ["B"]), ("c", ["K"]), ("d", ["D"]), ("e", ["EH"]), ("f", ["F"]), ("g", ["G"]),
    ("h", ["HH"]), ("i", ["IH"]), ("j", ["JH"]), ("k", ["K"]), ("l", ["L"]), ("m", ["M"]), ("n", ["N"]),
    ("o", ["AA"]), ("p", ["P"]), ("q", ["K"]), ("r", ["R"]), ("s", ["S"]), ("t", ["T"]), ("u", ["AH"]),
    ("v", ["V"]), ("w", ["W"]), ("x", ["K", "S"]), ("y", ["IY"]), ("z", ["Z"]),
]
_CONSONANT_LETTER_GROUPS = re.compile(r"tch|sch|ch|sh|th|ph|wh|ck|ng|qu|gh|kn|wr|[bcdfghjklmnpqrstvwxz]")
_VOWEL_LETTERS = "aeiouy"


@dataclass
class Syllable:
    """One sung syllable: its text, when it sounds, and the phonemes given to it."""
    text: str
    start: float
    end: float
    joins_next: bool
    onset: list[str] = field(default_factory=list)
    vowels: list[str] = field(default_factory=list)
    coda: list[str] = field(default_factory=list)


@lru_cache(maxsize=1)
def dictionary() -> dict[str, list[str]]:
    """CMUdict: lower-case word to phonemes without stress marks, first pronunciation only."""
    words: dict[str, list[str]] = {}
    for line in DICTIONARY_PATH.read_text(encoding="latin1").splitlines():
        if not line or line.startswith(";;;"):
            continue
        word, _, pronunciation = line.partition(" ")
        if "(" in word:
            continue
        words[word.lower()] = [phoneme.rstrip("012") for phoneme in pronunciation.split()]
    return words


def spell_out(word: str) -> list[str]:
    """Phonemes guessed from spelling, for words the dictionary lacks."""
    letters = re.sub(r"[^a-z]", "", word)
    if len(letters) > 2 and letters.endswith("e") and letters[-2] not in _VOWEL_LETTERS:
        letters = letters[:-1]
    sounds: list[str] = []
    position = 0
    while position < len(letters):
        for group, group_sounds in _LETTER_GROUP_SOUNDS:
            if letters.startswith(group, position):
                if not (sounds and group_sounds and sounds[-1] == group_sounds[0]):
                    sounds.extend(group_sounds)
                else:
                    sounds.extend(group_sounds[1:])
                position += len(group)
                break
        else:
            position += 1
    return sounds


def word_phonemes(word: str) -> tuple[list[str], bool]:
    """(phonemes, whether the dictionary knew the word)."""
    cleaned = re.sub(r"[^a-z']", "", word.lower()).strip("'")
    words = dictionary()
    for candidate in (cleaned, cleaned.replace("'", ""), cleaned + "g" if cleaned.endswith("in") else cleaned,
                      re.sub(r"in'?$", "ing", cleaned), cleaned.rstrip("s")):
        if candidate in words:
            return list(words[candidate]), True
    return spell_out(cleaned), False


def collect_syllables(notes: list[VocalNote]) -> list[Syllable]:
    """Sung syllables in order; slide notes lengthen the syllable before them."""
    syllables: list[Syllable] = []
    for note in notes:
        text = note.lyric.strip()
        for marker in STRIPPED_MARKERS:
            text = text.replace(marker, "")
        if text.startswith(SLIDE_MARKER) or not text:
            if syllables:
                syllables[-1].end = max(syllables[-1].end, note.end)
            continue
        joins_next = text[-1] in JOIN_MARKERS
        # A written hyphen ("rock=n=roll") separates dictionary words even though it joins on screen.
        ends_word = text.endswith("=")
        text = text.rstrip(JOIN_MARKERS)
        for marker in SPACE_MARKERS:
            text = text.replace(marker, " ")
        syllables.append(Syllable(text, note.start, note.end, joins_next and not ends_word))
    return syllables


def _leading_consonant_sounds(text: str) -> int:
    letters = re.sub(r"[^a-z]", "", text.lower())
    count = 0
    position = 0
    while position < len(letters):
        match = _CONSONANT_LETTER_GROUPS.match(letters, position)
        if not match or (letters[position] == "y" and position > 0):
            break
        count += 2 if match.group() in ("qu", "x") else 0 if match.group() == "gh" else 1
        position = match.end()
    return count


def assign_word(syllables: list[Syllable], phonemes: list[str]) -> None:
    """Shares a word's phonemes among its syllables: one vowel sound each where the counts
    agree, consonants between two vowels split by how the next syllable is spelled."""
    vowel_positions = [index for index, phoneme in enumerate(phonemes) if phoneme in VOWELS]
    if not vowel_positions:
        syllables[0].onset = list(phonemes)
        return
    # Which syllable each vowel sound belongs to.
    if len(vowel_positions) >= len(syllables):
        owner = [min(len(syllables) - 1, index * len(syllables) // len(vowel_positions))
                 for index in range(len(vowel_positions))]
    else:
        owner = list(range(len(vowel_positions)))

    syllables[owner[0]].onset = phonemes[:vowel_positions[0]]
    for index, position in enumerate(vowel_positions):
        syllable = syllables[owner[index]]
        syllable.vowels.append(phonemes[position])
        following = phonemes[position + 1:vowel_positions[index + 1]] if index + 1 < len(vowel_positions) \
            else phonemes[position + 1:]
        if index + 1 == len(vowel_positions):
            syllable.coda.extend(following)
        elif owner[index + 1] != owner[index]:
            next_syllable = syllables[owner[index + 1]]
            onset_count = min(len(following), _leading_consonant_sounds(next_syllable.text))
            syllable.coda.extend(following[:len(following) - onset_count])
            next_syllable.onset = following[len(following) - onset_count:]
        # Consonants between two vowel sounds sung on one syllable are left out.
    # Syllables the dictionary gave no vowel (a word sung with more syllables than it has) repeat
    # the last vowel sound.
    last_vowels = syllables[owner[-1]].vowels[-1:]
    for syllable in syllables[owner[-1] + 1:]:
        syllable.vowels = list(last_vowels)
    if len(syllables) > owner[-1] + 1:
        syllables[-1].coda = syllables[owner[-1]].coda
        syllables[owner[-1]].coda = []


def syllables_with_phonemes(notes: list[VocalNote]) -> tuple[list[Syllable], int, int]:
    """(syllables, word count, how many of those words the dictionary knew)."""
    syllables = collect_syllables(notes)
    word_count = known_count = 0
    start = 0
    while start < len(syllables):
        end = start
        while syllables[end].joins_next and end + 1 < len(syllables):
            end += 1
        word = syllables[start:end + 1]
        phonemes, known = word_phonemes("".join(syllable.text for syllable in word))
        assign_word(word, phonemes)
        word_count += 1
        known_count += known
        start = end + 1
    return syllables, word_count, known_count


def schedule(syllables: list[Syllable], frame_count: int, frames_per_second: float) -> np.ndarray:
    """The phoneme id on each frame (SILENCE where nothing is sung), int8 [frame_count].

    Later syllables are written over earlier ones, so a consonant that starts the next syllable
    cuts the tail of the one before.
    """
    frames = np.zeros(frame_count, dtype=np.int8)

    def fill(first: int, last: int, phoneme: str) -> None:
        frames[max(0, first):max(0, min(frame_count, last))] = PHONEME_ID[phoneme]

    for syllable in syllables:
        note_start = int(round(syllable.start * frames_per_second))
        note_end = max(int(round(syllable.end * frames_per_second)), note_start + SHORTEST_VOWEL_FRAMES)
        vowel_start = note_start + (VOWEL_START_OFFSET if syllable.onset else 0)
        onset_start = vowel_start - ONSET_CONSONANT_FRAMES * len(syllable.onset)
        for index, phoneme in enumerate(syllable.onset):
            fill(onset_start + index * ONSET_CONSONANT_FRAMES, onset_start + (index + 1) * ONSET_CONSONANT_FRAMES, phoneme)
        vowel_end = max(note_end, vowel_start + SHORTEST_VOWEL_FRAMES)
        if syllable.vowels:
            edges = np.linspace(vowel_start, vowel_end, len(syllable.vowels) + 1).round().astype(int)
            for index, phoneme in enumerate(syllable.vowels):
                fill(edges[index], edges[index + 1], phoneme)
        else:
            vowel_end = vowel_start
        for index, phoneme in enumerate(syllable.coda):
            fill(vowel_end + index * CODA_CONSONANT_FRAMES, vowel_end + (index + 1) * CODA_CONSONANT_FRAMES, phoneme)
    return frames
