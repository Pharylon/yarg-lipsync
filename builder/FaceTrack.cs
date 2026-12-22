namespace LipsyncBuilder;

/// <summary>
/// Brows and eyelids to go with generated mouth curves. Rock Band's own faces are not tied to single words: the
/// brows hold a pose for a sung phrase and ease between poses, and the eyes blink every few seconds and close for
/// some phrases. The poses are a matter of taste, so they are drawn at random, with levels and timings measured from
/// Rock Band songs. The same mouth curves always give the same face.
/// </summary>
internal static class FaceTrack
{
    public static readonly string[] ChannelNames =
    {
        "Blink", "Brow_aggressive", "Brow_down", "Brow_dramatic", "Brow_openmouthed", "Brow_pouty", "Brow_up",
        "Squint", "Wide_eyed"
    };

    private const int BLINK = 0;
    private const int BROW_AGGRESSIVE = 1;
    private const int BROW_DOWN = 2;
    private const int BROW_DRAMATIC = 3;
    private const int BROW_POUTY = 5;
    private const int BROW_UP = 6;

    // Summed "lo" weights above which the mouth counts as singing
    private const float SINGING_OPENNESS = 0.08f;

    // All in lipsync frames (30 per second)
    private const int LONGEST_GAP_INSIDE_PHRASE = 15;
    private const int SHORTEST_PHRASE = 6;
    private const int LONGEST_GAP_INSIDE_SECTION = 60;
    private const int BROW_EASE_FRAMES = 13;
    private const int EYELID_EASE_FRAMES = 5;
    private const int SHORTEST_BLINK_INTERVAL = 45;
    private const int LONGEST_BLINK_INTERVAL = 150;
    private const int SHORTEST_EYES_CLOSED_PHRASE = 30;

    // Which rows of the mouth weights seed the random choices
    private const int SEED_FRAME_INTERVAL = 30;

    private const float EYES_CLOSED_LEVEL = 1f;
    private const double EYES_CLOSED_CHANCE = 0.1;
    private const double POUTY_GAP_CHANCE = 0.5;
    private const double LOWEST_POUTY_GAP_LEVEL = 0.5;
    private const double HIGHEST_POUTY_GAP_LEVEL = 0.9;

    private static readonly float[] _blinkShape = { 0.45f, 1f, 1f, 0.6f, 0.25f };

    private readonly record struct BrowPose(int Channel, double LowestPeak, double HighestPeak);

    private readonly record struct Mood(double Chance, BrowPose[] Poses);

    // What the brows do while a phrase is sung, by the mood drawn for its section
    private static readonly Mood[] _moods =
    {
        new(0.35, new[] { new BrowPose(BROW_DOWN, 0.6, 0.9), new BrowPose(BROW_AGGRESSIVE, 0.5, 0.9) }),
        new(0.35, new[] { new BrowPose(BROW_DOWN, 0.6, 0.9), new BrowPose(BROW_DRAMATIC, 0.5, 0.9) }),
        new(0.2, new[] { new BrowPose(BROW_POUTY, 0.4, 0.8), new BrowPose(BROW_DOWN, 0.2, 0.4) }),
        new(0.1, new[] { new BrowPose(BROW_UP, 0.3, 0.6), new BrowPose(BROW_DRAMATIC, 0.2, 0.4) }),
    };

    private readonly record struct FrameSpan(int Start, int End);

    /// <param name="mouthWeights">Weights 0-1, <paramref name="mouthChannelCount"/> per frame.</param>
    /// <param name="mouthLowChannels">The channels whose sum says how far the mouth is open.</param>
    /// <returns>Weights 0-1 per frame for each of <see cref="ChannelNames"/>, indexed [channel][frame].</returns>
    public static float[][] Build(float[] mouthWeights, int mouthChannelCount, int[] mouthLowChannels)
    {
        int frameCount = mouthWeights.Length / mouthChannelCount;
        var face = ChannelNames.Select(_ => new float[frameCount]).ToArray();
        var phrases = FindSungPhrases(mouthWeights, mouthChannelCount, mouthLowChannels, frameCount);
        if (phrases.Count == 0)
        {
            return face;
        }

        var random = new SeededRandom(SeedFromMouthWeights(mouthWeights, mouthChannelCount, frameCount));
        var eyelids = new float[frameCount];
        PoseBrowsAndCloseEyesByPhrase(phrases, random, face, eyelids);
        for (int channel = 0; channel < face.Length; channel++)
        {
            face[channel] = EaseSteps(face[channel], BROW_EASE_FRAMES);
        }

        eyelids = EaseSteps(eyelids, EYELID_EASE_FRAMES);
        AddBlinks(eyelids, random);
        face[BLINK] = eyelids;
        return face;
    }

    private static List<FrameSpan> FindSungPhrases(float[] mouthWeights, int mouthChannelCount,
        int[] mouthLowChannels, int frameCount)
    {
        var singingRuns = new List<FrameSpan>();
        int runStart = -1;
        for (int frame = 0; frame <= frameCount; frame++)
        {
            bool isSinging = false;
            if (frame < frameCount)
            {
                float openness = 0f;
                foreach (int channel in mouthLowChannels)
                {
                    openness += mouthWeights[frame * mouthChannelCount + channel];
                }

                isSinging = openness > SINGING_OPENNESS;
            }

            if (isSinging && runStart < 0)
            {
                runStart = frame;
            }
            else if (!isSinging && runStart >= 0)
            {
                singingRuns.Add(new FrameSpan(runStart, frame));
                runStart = -1;
            }
        }

        return MergeAcrossShortGaps(singingRuns, LONGEST_GAP_INSIDE_PHRASE)
            .Where(phrase => phrase.End - phrase.Start >= SHORTEST_PHRASE)
            .ToList();
    }

    private static List<FrameSpan> MergeAcrossShortGaps(List<FrameSpan> spans, int longestGap)
    {
        var merged = new List<FrameSpan>();
        foreach (var span in spans)
        {
            if (merged.Count > 0 && span.Start - merged[^1].End <= longestGap)
            {
                merged[^1] = new FrameSpan(merged[^1].Start, span.End);
            }
            else
            {
                merged.Add(span);
            }
        }

        return merged;
    }

    private static uint SeedFromMouthWeights(float[] mouthWeights, int mouthChannelCount, int frameCount)
    {
        var seedBytes = new List<byte>();
        for (int frame = 0; frame < frameCount; frame += SEED_FRAME_INTERVAL)
        {
            for (int channel = 0; channel < mouthChannelCount; channel++)
            {
                seedBytes.Add(LipsyncMilo.ToByteWeight(mouthWeights[frame * mouthChannelCount + channel]));
            }
        }

        return Crc32.Compute(seedBytes.ToArray());
    }

    private static void PoseBrowsAndCloseEyesByPhrase(List<FrameSpan> phrases, SeededRandom random, float[][] brows,
        float[] eyelids)
    {
        bool eyesWereClosedInLastPhrase = false;
        foreach (var section in MergeAcrossShortGaps(phrases, LONGEST_GAP_INSIDE_SECTION))
        {
            var mood = _moods[random.ChooseByChance(_moods.Select(candidate => candidate.Chance).ToArray())];
            var sectionPhrases = phrases
                .Where(phrase => phrase.Start >= section.Start && phrase.Start < section.End)
                .ToArray();
            for (int phraseIndex = 0; phraseIndex < sectionPhrases.Length; phraseIndex++)
            {
                var phrase = sectionPhrases[phraseIndex];
                foreach (var pose in mood.Poses)
                {
                    float level = (float) random.Between(pose.LowestPeak, pose.HighestPeak);
                    Array.Fill(brows[pose.Channel], level, phrase.Start, phrase.End - phrase.Start);
                }

                bool closesEyes = phrase.End - phrase.Start >= SHORTEST_EYES_CLOSED_PHRASE &&
                    !eyesWereClosedInLastPhrase && random.NextUnit() < EYES_CLOSED_CHANCE;
                if (closesEyes)
                {
                    Array.Fill(eyelids, EYES_CLOSED_LEVEL, phrase.Start, phrase.End - phrase.Start);
                }

                eyesWereClosedInLastPhrase = closesEyes;

                bool hasNextPhrase = phraseIndex + 1 < sectionPhrases.Length;
                if (hasNextPhrase && random.NextUnit() < POUTY_GAP_CHANCE)
                {
                    float level = (float) random.Between(LOWEST_POUTY_GAP_LEVEL, HIGHEST_POUTY_GAP_LEVEL);
                    int gapEnd = sectionPhrases[phraseIndex + 1].Start;
                    Array.Fill(brows[BROW_POUTY], level, phrase.End, gapEnd - phrase.End);
                }
            }
        }
    }

    // Turns the steps of a stepped curve into smooth ramps: a moving average weighted by a Hann window
    private static float[] EaseSteps(float[] steps, int easeFrames)
    {
        var window = new double[easeFrames];
        double windowSum = 0;
        for (int index = 0; index < easeFrames; index++)
        {
            window[index] = 0.5 - 0.5 * Math.Cos(2 * Math.PI * (index + 1) / (easeFrames + 1));
            windowSum += window[index];
        }

        int halfWindow = (easeFrames - 1) / 2;
        var eased = new float[steps.Length];
        for (int frame = 0; frame < steps.Length; frame++)
        {
            double sum = 0;
            for (int index = 0; index < easeFrames; index++)
            {
                int sourceFrame = frame + index - halfWindow;
                if (sourceFrame >= 0 && sourceFrame < steps.Length)
                {
                    sum += steps[sourceFrame] * window[index];
                }
            }

            eased[frame] = (float) (sum / windowSum);
        }

        return eased;
    }

    private static void AddBlinks(float[] eyelids, SeededRandom random)
    {
        // Eyes already more than half shut are not blinked
        const float HIGHEST_EYELID_LEVEL_TO_BLINK_FROM = 0.5f;

        int frame = random.Between(SHORTEST_BLINK_INTERVAL, LONGEST_BLINK_INTERVAL);
        while (frame + _blinkShape.Length < eyelids.Length)
        {
            if (eyelids[frame] < HIGHEST_EYELID_LEVEL_TO_BLINK_FROM)
            {
                for (int index = 0; index < _blinkShape.Length; index++)
                {
                    eyelids[frame + index] = Math.Max(eyelids[frame + index], _blinkShape[index]);
                }
            }

            frame += random.Between(SHORTEST_BLINK_INTERVAL, LONGEST_BLINK_INTERVAL);
        }
    }
}

/// <summary>A small fixed random generator (SplitMix64), so that a song's face never changes between versions.</summary>
internal sealed class SeededRandom
{
    private ulong _state;

    public SeededRandom(uint seed)
    {
        _state = seed;
    }

    private ulong NextBits()
    {
        _state += 0x9E3779B97F4A7C15UL;
        ulong bits = _state;
        bits = (bits ^ (bits >> 30)) * 0xBF58476D1CE4E5B9UL;
        bits = (bits ^ (bits >> 27)) * 0x94D049BB133111EBUL;
        return bits ^ (bits >> 31);
    }

    /// <returns>A number from 0 up to, not including, 1.</returns>
    public double NextUnit()
    {
        // The top 53 bits fill a double's precision exactly
        return (NextBits() >> 11) * (1.0 / (1UL << 53));
    }

    public double Between(double lowest, double highest)
    {
        return lowest + (highest - lowest) * NextUnit();
    }

    /// <returns>A whole number from lowest up to, not including, highestExclusive.</returns>
    public int Between(int lowest, int highestExclusive)
    {
        return lowest + (int) (NextUnit() * (highestExclusive - lowest));
    }

    /// <returns>The index drawn, each with its own chance; the chances add up to 1.</returns>
    public int ChooseByChance(double[] chances)
    {
        double drawn = NextUnit();
        double chanceSoFar = 0;
        for (int index = 0; index < chances.Length; index++)
        {
            chanceSoFar += chances[index];
            if (drawn < chanceSoFar)
            {
                return index;
            }
        }

        return chances.Length - 1;
    }
}

internal static class Crc32
{
    private static readonly uint[] _table = BuildTable();

    public static uint Compute(ReadOnlySpan<byte> data)
    {
        uint crc = 0xFFFFFFFFu;
        foreach (byte value in data)
        {
            crc = _table[(crc ^ value) & 0xFF] ^ (crc >> 8);
        }

        return ~crc;
    }

    private static uint[] BuildTable()
    {
        const uint REVERSED_POLYNOMIAL = 0xEDB88320u;

        var table = new uint[256];
        for (uint index = 0; index < table.Length; index++)
        {
            uint entry = index;
            for (int bit = 0; bit < 8; bit++)
            {
                entry = (entry & 1) != 0 ? REVERSED_POLYNOMIAL ^ (entry >> 1) : entry >> 1;
            }

            table[index] = entry;
        }

        return table;
    }
}
