namespace LipsyncBuilder;

/// <summary>
/// Lays the phonemes of the lyrics out in time: which sound the singer is on in every lipsync frame. It is a plain
/// guess from the notes (consonants around the note's start and end, the vowel across the note); the network turns
/// it into mouth shapes. The layout must stay exactly as the network was trained with.
/// </summary>
internal static class PhonemeSchedule
{
    // Lyric markers: + continues the previous syllable over a pitch change, - joins to the next syllable, = joins
    // with a written hyphen, the rest mark unpitched or hidden syllables
    private const char SLIDE_MARKER = '+';
    private const string JOIN_MARKERS = "-=";
    private const string STRIPPED_MARKERS = "#^*$%";
    private const string SPACE_MARKERS = "_§";

    // In lipsync frames, as measured on Rock Band's own lipsync
    private const int ONSET_CONSONANT_FRAMES = 3;
    private const int CODA_CONSONANT_FRAMES = 3;
    private const int VOWEL_START_AFTER_NOTE_START = 1;
    private const int SHORTEST_VOWEL_FRAMES = 2;

    private static readonly string[] _consonantLetterGroups =
    {
        "tch", "sch", "ch", "sh", "th", "ph", "wh", "ck", "ng", "qu", "gh", "kn", "wr"
    };

    private const string SINGLE_CONSONANT_LETTERS = "bcdfghjklmnpqrstvwxz";

    private sealed class Syllable
    {
        public string Text = string.Empty;
        public double StartSeconds;
        public double EndSeconds;
        public bool JoinsNextSyllable;
        public List<byte> Onset = new();
        public List<byte> Vowels = new();
        public List<byte> Coda = new();
    }

    /// <returns>The phoneme on each frame, <see cref="Phonemes.SILENCE"/> where nothing is sung.</returns>
    public static byte[] Build(IReadOnlyList<VocalNote> notes, int frameCount, double framesPerSecond)
    {
        var syllables = CollectSyllables(notes);
        GivePhonemesToSyllables(syllables);
        return LayOutInFrames(syllables, frameCount, framesPerSecond);
    }

    private static List<Syllable> CollectSyllables(IReadOnlyList<VocalNote> notes)
    {
        var syllables = new List<Syllable>();
        foreach (var note in notes)
        {
            string text = note.Lyric.Trim();
            foreach (char marker in STRIPPED_MARKERS)
            {
                text = text.Replace(marker.ToString(), string.Empty);
            }

            if (text.Length == 0 || text[0] == SLIDE_MARKER)
            {
                if (syllables.Count > 0)
                {
                    syllables[^1].EndSeconds = Math.Max(syllables[^1].EndSeconds, note.EndSeconds);
                }

                continue;
            }

            bool joinsNextSyllable = JOIN_MARKERS.Contains(text[^1]);
            // A written hyphen ("rock=n=roll") separates dictionary words even though it joins on screen
            bool endsWord = text[^1] == '=';
            text = text.TrimEnd(JOIN_MARKERS.ToCharArray());
            foreach (char marker in SPACE_MARKERS)
            {
                text = text.Replace(marker, ' ');
            }

            syllables.Add(new Syllable
            {
                Text = text,
                StartSeconds = note.StartSeconds,
                EndSeconds = note.EndSeconds,
                JoinsNextSyllable = joinsNextSyllable && !endsWord,
            });
        }

        return syllables;
    }

    private static void GivePhonemesToSyllables(List<Syllable> syllables)
    {
        int wordStart = 0;
        while (wordStart < syllables.Count)
        {
            int wordEnd = wordStart;
            while (syllables[wordEnd].JoinsNextSyllable && wordEnd + 1 < syllables.Count)
            {
                wordEnd++;
            }

            var wordSyllables = syllables.GetRange(wordStart, wordEnd - wordStart + 1);
            string word = string.Concat(wordSyllables.Select(syllable => syllable.Text));
            ShareWordPhonemesAmongSyllables(wordSyllables, WordPronouncer.Pronounce(word));
            wordStart = wordEnd + 1;
        }
    }

    // One vowel sound per syllable where the counts agree; consonants between two vowels are split by how the next
    // syllable is spelled
    private static void ShareWordPhonemesAmongSyllables(List<Syllable> syllables, byte[] phonemes)
    {
        var vowelPositions = Enumerable.Range(0, phonemes.Length)
            .Where(position => Phonemes.IsVowel(phonemes[position]))
            .ToArray();
        if (vowelPositions.Length == 0)
        {
            syllables[0].Onset = phonemes.ToList();
            return;
        }

        var syllableOfVowel = vowelPositions.Length >= syllables.Count
            ? Enumerable.Range(0, vowelPositions.Length)
                .Select(index => Math.Min(syllables.Count - 1, index * syllables.Count / vowelPositions.Length))
                .ToArray()
            : Enumerable.Range(0, vowelPositions.Length).ToArray();

        syllables[syllableOfVowel[0]].Onset = phonemes[..vowelPositions[0]].ToList();
        for (int index = 0; index < vowelPositions.Length; index++)
        {
            int position = vowelPositions[index];
            var syllable = syllables[syllableOfVowel[index]];
            syllable.Vowels.Add(phonemes[position]);

            bool isLastVowel = index + 1 == vowelPositions.Length;
            var following = isLastVowel ? phonemes[(position + 1)..] : phonemes[(position + 1)..vowelPositions[index + 1]];
            if (isLastVowel)
            {
                syllable.Coda.AddRange(following);
            }
            else if (syllableOfVowel[index + 1] != syllableOfVowel[index])
            {
                var nextSyllable = syllables[syllableOfVowel[index + 1]];
                int onsetCount = Math.Min(following.Length, CountLeadingConsonantSounds(nextSyllable.Text));
                syllable.Coda.AddRange(following[..^onsetCount]);
                nextSyllable.Onset = following[^onsetCount..].ToList();
            }
            // Consonants between two vowel sounds sung on one syllable are left out
        }

        // A word sung with more syllables than it has vowel sounds repeats its last vowel, and ends on its coda
        int lastSyllableWithVowel = syllableOfVowel[^1];
        var lastVowel = syllables[lastSyllableWithVowel].Vowels.TakeLast(1).ToArray();
        for (int index = lastSyllableWithVowel + 1; index < syllables.Count; index++)
        {
            syllables[index].Vowels = lastVowel.ToList();
        }

        if (syllables.Count > lastSyllableWithVowel + 1)
        {
            syllables[^1].Coda = syllables[lastSyllableWithVowel].Coda;
            syllables[lastSyllableWithVowel].Coda = new List<byte>();
        }
    }

    private static int CountLeadingConsonantSounds(string syllableText)
    {
        string letters = WordPronouncer.KeepLetters(syllableText.ToLowerInvariant());
        int count = 0;
        int position = 0;
        while (position < letters.Length)
        {
            string? group = _consonantLetterGroups.FirstOrDefault(candidate =>
                string.CompareOrdinal(letters, position, candidate, 0, candidate.Length) == 0);
            if (group == null && SINGLE_CONSONANT_LETTERS.Contains(letters[position]))
            {
                group = letters[position].ToString();
            }

            if (group == null)
            {
                break;
            }

            count += group is "qu" or "x" ? 2 : group == "gh" ? 0 : 1;
            position += group.Length;
        }

        return count;
    }

    // Later syllables are written over earlier ones, so a consonant that starts the next syllable cuts the tail of
    // the one before
    private static byte[] LayOutInFrames(List<Syllable> syllables, int frameCount, double framesPerSecond)
    {
        var frames = new byte[frameCount];
        foreach (var syllable in syllables)
        {
            int noteStart = (int) Math.Round(syllable.StartSeconds * framesPerSecond);
            int noteEnd = Math.Max((int) Math.Round(syllable.EndSeconds * framesPerSecond),
                noteStart + SHORTEST_VOWEL_FRAMES);
            int vowelStart = noteStart + (syllable.Onset.Count > 0 ? VOWEL_START_AFTER_NOTE_START : 0);
            int onsetStart = vowelStart - ONSET_CONSONANT_FRAMES * syllable.Onset.Count;
            for (int index = 0; index < syllable.Onset.Count; index++)
            {
                Fill(frames, onsetStart + index * ONSET_CONSONANT_FRAMES,
                    onsetStart + (index + 1) * ONSET_CONSONANT_FRAMES, syllable.Onset[index]);
            }

            int vowelEnd = Math.Max(noteEnd, vowelStart + SHORTEST_VOWEL_FRAMES);
            if (syllable.Vowels.Count > 0)
            {
                // Several vowel sounds on one syllable share its length equally
                double framesPerVowel = (double) (vowelEnd - vowelStart) / syllable.Vowels.Count;
                for (int index = 0; index < syllable.Vowels.Count; index++)
                {
                    int first = (int) Math.Round(index * framesPerVowel + vowelStart);
                    int last = index + 1 == syllable.Vowels.Count
                        ? vowelEnd
                        : (int) Math.Round((index + 1) * framesPerVowel + vowelStart);
                    Fill(frames, first, last, syllable.Vowels[index]);
                }
            }
            else
            {
                vowelEnd = vowelStart;
            }

            for (int index = 0; index < syllable.Coda.Count; index++)
            {
                Fill(frames, vowelEnd + index * CODA_CONSONANT_FRAMES, vowelEnd + (index + 1) * CODA_CONSONANT_FRAMES,
                    syllable.Coda[index]);
            }
        }

        return frames;
    }

    private static void Fill(byte[] frames, int first, int frameAfterLast, byte phoneme)
    {
        first = Math.Max(0, first);
        frameAfterLast = Math.Max(0, Math.Min(frames.Length, frameAfterLast));
        for (int frame = first; frame < frameAfterLast; frame++)
        {
            frames[frame] = phoneme;
        }
    }
}
