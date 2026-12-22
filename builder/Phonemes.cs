using System.IO.Compression;
using System.Text;

namespace LipsyncBuilder;

/// <summary>
/// The 39 sounds of the CMU Pronouncing Dictionary, numbered as the network knows them, and the dictionary itself.
/// </summary>
internal static class Phonemes
{
    public const byte SILENCE = 0;

    private static readonly string[] _vowels =
    {
        "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"
    };

    private static readonly string[] _consonants =
    {
        "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH", "T", "TH", "V",
        "W", "Y", "Z", "ZH"
    };

    private static readonly Dictionary<string, byte> _idByName = _vowels.Concat(_consonants)
        .Select((name, index) => (name, id: (byte) (index + 1)))
        .ToDictionary(phoneme => phoneme.name, phoneme => phoneme.id);

    private static readonly Lazy<Dictionary<string, byte[]>> _pronunciationByWord = new(LoadDictionary);

    /// <summary>The network has one input row per phoneme, one for silence and one for "no chart".</summary>
    public static int NetworkInputCount => _idByName.Count + 2;

    public static byte IdOf(string name)
    {
        return _idByName[name];
    }

    public static byte[] IdsOf(params string[] names)
    {
        return names.Select(IdOf).ToArray();
    }

    public static bool IsVowel(byte id)
    {
        return id >= 1 && id <= _vowels.Length;
    }

    public static bool TryFindInDictionary(string lowerCaseWord, out byte[] phonemes)
    {
        return _pronunciationByWord.Value.TryGetValue(lowerCaseWord, out phonemes!);
    }

    private static Dictionary<string, byte[]> LoadDictionary()
    {
        var pronunciationByWord = new Dictionary<string, byte[]>(140000);
        using var compressed = EmbeddedFiles.Open("pronunciations.txt.gz");
        using var text = new StreamReader(new GZipStream(compressed, CompressionMode.Decompress), Encoding.Latin1);
        while (text.ReadLine() is { } line)
        {
            var parts = line.Split(' ');
            var phonemes = new byte[parts.Length - 1];
            for (int index = 1; index < parts.Length; index++)
            {
                phonemes[index - 1] = _idByName[parts[index]];
            }

            pronunciationByWord[parts[0]] = phonemes;
        }

        return pronunciationByWord;
    }
}
