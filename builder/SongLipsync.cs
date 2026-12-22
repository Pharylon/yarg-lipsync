namespace LipsyncBuilder;

internal enum SongResult
{
    Written,
    WouldWrite,
    AlreadyGenerated,
    HasOwnLipsync,
    NoVocalChart,
    NoMidiChart,
}

/// <summary>Makes the lipsync file for one song folder, from the lyrics and vocal notes in its notes.mid.</summary>
internal sealed class SongLipsync
{
    public const string GENERATED_FILE_NAME = "generated-lipsync.milo_xbox";

    private const string MIDI_FILE_NAME = "notes.mid";

    // Rock Band's lipsync from Rock Band 2 onwards runs this many frames ahead of the singing; the network gives
    // curves that sit on the singing, so they are moved ahead
    private const int LEAD_FRAMES = 3;

    private const float SMALLEST_WEIGHT_KEPT = 0.02f;

    // Lipsync kept after the last sung note
    private const double TAIL_SECONDS = 2.0;

    private static readonly string[] _lipsyncFileEndings = { ".milo_xbox", ".milo_ps3", ".milo_wii", ".milo", ".voc" };

    private static readonly string[] _visemes =
    {
        "Bump", "Cage", "Church", "Earth", "Eat", "Fave", "If", "New", "Oat", "Ox", "Roar", "Size", "Though", "Told",
        "Wet"
    };

    // The network's outputs in order: each mouth shape's "hi" then "lo" channel
    private static readonly string[] _mouthChannelNames = _visemes
        .SelectMany(viseme => new[] { $"{viseme}_hi", $"{viseme}_lo" })
        .ToArray();

    private static readonly int[] _mouthLowChannels = Enumerable.Range(0, _mouthChannelNames.Length)
        .Where(channel => _mouthChannelNames[channel].EndsWith("_lo", StringComparison.Ordinal))
        .ToArray();

    private readonly MouthNetwork _network;

    public SongLipsync(MouthNetwork network)
    {
        _network = network;
    }

    public static bool IsSongFolder(IEnumerable<string> fileNamesInFolder)
    {
        return fileNamesInFolder.Any(name =>
            name.Equals(MIDI_FILE_NAME, StringComparison.OrdinalIgnoreCase) ||
            name.Equals("song.ini", StringComparison.OrdinalIgnoreCase) ||
            name.Equals("notes.chart", StringComparison.OrdinalIgnoreCase));
    }

    public SongResult GenerateForFolder(string songFolder, bool overwriteGenerated, bool onlyReport)
    {
        var filePaths = Directory.GetFiles(songFolder);
        if (filePaths.Any(IsLipsyncFromElsewhere))
        {
            return SongResult.HasOwnLipsync;
        }

        string generatedPath = filePaths.FirstOrDefault(IsGeneratedFile) ?? Path.Combine(songFolder, GENERATED_FILE_NAME);
        if (File.Exists(generatedPath) && !overwriteGenerated)
        {
            return SongResult.AlreadyGenerated;
        }

        string? midiPath = filePaths.FirstOrDefault(path =>
            Path.GetFileName(path).Equals(MIDI_FILE_NAME, StringComparison.OrdinalIgnoreCase));
        if (midiPath == null)
        {
            return SongResult.NoMidiChart;
        }

        var notes = VocalChart.ReadLeadVocalNotes(midiPath);
        if (notes == null || notes.Length == 0)
        {
            return SongResult.NoVocalChart;
        }

        if (onlyReport)
        {
            return SongResult.WouldWrite;
        }

        WriteWholeFile(generatedPath, BuildMilo(notes));
        return SongResult.Written;
    }

    public static bool IsGeneratedFile(string path)
    {
        return Path.GetFileName(path).Equals(GENERATED_FILE_NAME, StringComparison.OrdinalIgnoreCase);
    }

    private static bool IsLipsyncFromElsewhere(string path)
    {
        return !IsGeneratedFile(path) &&
            _lipsyncFileEndings.Any(ending => path.EndsWith(ending, StringComparison.OrdinalIgnoreCase));
    }

    private byte[] BuildMilo(VocalNote[] notes)
    {
        int frameCount = (int) ((notes[^1].EndSeconds + TAIL_SECONDS) * LipsyncMilo.FRAMES_PER_SECOND);
        var phonemeByFrame = PhonemeSchedule.Build(notes, frameCount, LipsyncMilo.FRAMES_PER_SECOND);
        var mouthWeights = _network.PredictMouthWeights(phonemeByFrame);
        MoveAheadAndDropFaintWeights(mouthWeights, frameCount);
        var faceWeights = FaceTrack.Build(mouthWeights, MouthNetwork.OUTPUT_COUNT, _mouthLowChannels);

        var mouthBytes = Enumerable.Range(0, MouthNetwork.OUTPUT_COUNT)
            .Select(channel => Enumerable.Range(0, frameCount)
                .Select(frame => LipsyncMilo.ToByteWeight(mouthWeights[frame * MouthNetwork.OUTPUT_COUNT + channel]))
                .ToArray());
        var faceBytes = faceWeights.Select(channel => channel.Select(LipsyncMilo.ToByteWeight).ToArray());
        return LipsyncMilo.Build(_mouthChannelNames.Concat(FaceTrack.ChannelNames).ToArray(),
            mouthBytes.Concat(faceBytes).ToArray());
    }

    private static void MoveAheadAndDropFaintWeights(float[] mouthWeights, int frameCount)
    {
        int keptValueCount = Math.Max(0, frameCount - LEAD_FRAMES) * MouthNetwork.OUTPUT_COUNT;
        Array.Copy(mouthWeights, LEAD_FRAMES * MouthNetwork.OUTPUT_COUNT, mouthWeights, 0, keptValueCount);
        Array.Clear(mouthWeights, keptValueCount, mouthWeights.Length - keptValueCount);
        for (int index = 0; index < mouthWeights.Length; index++)
        {
            if (mouthWeights[index] < SMALLEST_WEIGHT_KEPT)
            {
                mouthWeights[index] = 0f;
            }
        }
    }

    // Written under another name first, so that stopping the program never leaves half a file for the game to read
    private static void WriteWholeFile(string path, byte[] contents)
    {
        string unfinishedPath = path + ".writing";
        File.WriteAllBytes(unfinishedPath, contents);
        File.Move(unfinishedPath, path, overwrite: true);
    }
}
