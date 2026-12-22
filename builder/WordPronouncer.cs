using System.Text;

namespace LipsyncBuilder;

/// <summary>Turns a sung word into phonemes: from the dictionary, else guessed from its spelling.</summary>
internal static class WordPronouncer
{
    private const string VOWEL_LETTERS = "aeiouy";

    // Tried in this order, so the longer groups come before the letters they start with. A crude
    // spelling-to-sound table for words the dictionary lacks.
    private static readonly (string Letters, byte[] Sounds)[] _soundsByLetterGroup =
    {
        ("tion", Phonemes.IdsOf("SH", "AH", "N")), ("ough", Phonemes.IdsOf("AO")), ("igh", Phonemes.IdsOf("AY")),
        ("tch", Phonemes.IdsOf("CH")), ("sch", Phonemes.IdsOf("SH")), ("ch", Phonemes.IdsOf("CH")),
        ("sh", Phonemes.IdsOf("SH")), ("th", Phonemes.IdsOf("TH")), ("ph", Phonemes.IdsOf("F")),
        ("wh", Phonemes.IdsOf("W")), ("ck", Phonemes.IdsOf("K")), ("ng", Phonemes.IdsOf("NG")),
        ("qu", Phonemes.IdsOf("K", "W")), ("gh", Phonemes.IdsOf()), ("kn", Phonemes.IdsOf("N")),
        ("wr", Phonemes.IdsOf("R")), ("ee", Phonemes.IdsOf("IY")), ("ea", Phonemes.IdsOf("IY")),
        ("oo", Phonemes.IdsOf("UW")), ("ou", Phonemes.IdsOf("AW")), ("ow", Phonemes.IdsOf("OW")),
        ("oi", Phonemes.IdsOf("OY")), ("oy", Phonemes.IdsOf("OY")), ("ai", Phonemes.IdsOf("EY")),
        ("ay", Phonemes.IdsOf("EY")), ("au", Phonemes.IdsOf("AO")), ("aw", Phonemes.IdsOf("AO")),
        ("ie", Phonemes.IdsOf("IY")), ("ei", Phonemes.IdsOf("EY")), ("oa", Phonemes.IdsOf("OW")),
        ("ue", Phonemes.IdsOf("UW")), ("ar", Phonemes.IdsOf("AA", "R")), ("er", Phonemes.IdsOf("ER")),
        ("ir", Phonemes.IdsOf("ER")), ("ur", Phonemes.IdsOf("ER")), ("or", Phonemes.IdsOf("AO", "R")),
        ("a", Phonemes.IdsOf("AE")), ("b", Phonemes.IdsOf("B")), ("c", Phonemes.IdsOf("K")),
        ("d", Phonemes.IdsOf("D")), ("e", Phonemes.IdsOf("EH")), ("f", Phonemes.IdsOf("F")),
        ("g", Phonemes.IdsOf("G")), ("h", Phonemes.IdsOf("HH")), ("i", Phonemes.IdsOf("IH")),
        ("j", Phonemes.IdsOf("JH")), ("k", Phonemes.IdsOf("K")), ("l", Phonemes.IdsOf("L")),
        ("m", Phonemes.IdsOf("M")), ("n", Phonemes.IdsOf("N")), ("o", Phonemes.IdsOf("AA")),
        ("p", Phonemes.IdsOf("P")), ("q", Phonemes.IdsOf("K")), ("r", Phonemes.IdsOf("R")),
        ("s", Phonemes.IdsOf("S")), ("t", Phonemes.IdsOf("T")), ("u", Phonemes.IdsOf("AH")),
        ("v", Phonemes.IdsOf("V")), ("w", Phonemes.IdsOf("W")), ("x", Phonemes.IdsOf("K", "S")),
        ("y", Phonemes.IdsOf("IY")), ("z", Phonemes.IdsOf("Z")),
    };

    public static byte[] Pronounce(string word)
    {
        string cleaned = KeepLettersAndApostrophes(word.ToLowerInvariant()).Trim('\'');
        string withoutDroppedG = cleaned.EndsWith("in'", StringComparison.Ordinal) ? cleaned[..^1] + "g" :
            cleaned.EndsWith("in", StringComparison.Ordinal) ? cleaned + "g" : cleaned;
        string[] spellingsToLookUp =
        {
            cleaned,
            cleaned.Replace("'", string.Empty),
            cleaned.EndsWith("in", StringComparison.Ordinal) ? cleaned + "g" : cleaned,
            withoutDroppedG,
            cleaned.TrimEnd('s'),
        };

        foreach (string spelling in spellingsToLookUp)
        {
            if (Phonemes.TryFindInDictionary(spelling, out var phonemes))
            {
                return phonemes;
            }
        }

        return GuessFromSpelling(cleaned);
    }

    public static string KeepLetters(string lowerCaseText)
    {
        var letters = new StringBuilder(lowerCaseText.Length);
        foreach (char character in lowerCaseText)
        {
            if (character is >= 'a' and <= 'z')
            {
                letters.Append(character);
            }
        }

        return letters.ToString();
    }

    private static string KeepLettersAndApostrophes(string lowerCaseText)
    {
        var kept = new StringBuilder(lowerCaseText.Length);
        foreach (char character in lowerCaseText)
        {
            if (character is >= 'a' and <= 'z' or '\'')
            {
                kept.Append(character);
            }
        }

        return kept.ToString();
    }

    private static byte[] GuessFromSpelling(string cleanedWord)
    {
        string letters = KeepLetters(cleanedWord);
        bool endsInSilentE = letters.Length > 2 && letters[^1] == 'e' && !VOWEL_LETTERS.Contains(letters[^2]);
        if (endsInSilentE)
        {
            letters = letters[..^1];
        }

        var sounds = new List<byte>();
        int position = 0;
        while (position < letters.Length)
        {
            bool foundGroup = false;
            foreach (var (groupLetters, groupSounds) in _soundsByLetterGroup)
            {
                if (string.CompareOrdinal(letters, position, groupLetters, 0, groupLetters.Length) != 0)
                {
                    continue;
                }

                // A doubled sound ("ll", "ss") is said once
                bool repeatsLastSound = sounds.Count > 0 && groupSounds.Length > 0 && sounds[^1] == groupSounds[0];
                sounds.AddRange(repeatsLastSound ? groupSounds.Skip(1) : groupSounds);
                position += groupLetters.Length;
                foundGroup = true;
                break;
            }

            if (!foundGroup)
            {
                position++;
            }
        }

        return sounds.ToArray();
    }
}
