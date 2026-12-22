using System.Buffers.Binary;
using System.Text;

namespace LipsyncBuilder;

/// <summary>
/// Writes a Rock Band 3 milo file that holds nothing but one lipsync, "song.lipsync". A lipsync is a list of channel
/// names and, for each frame at 30 per second, the weights (0-255) that changed in that frame.
/// </summary>
internal static class LipsyncMilo
{
    public const int FRAMES_PER_SECOND = 30;

    private const uint UNCOMPRESSED_MAGIC = 0xCABEDEAF;
    private const int CONTAINER_DATA_OFFSET = 2064;

    // Ends every file inside a milo, so it must not turn up inside the lipsync data
    private static readonly byte[] _barrier = { 0xAD, 0xDE, 0xAD, 0xDE };

    private static readonly byte[] _lipsyncHeader =
    {
        0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0
    };

    private static readonly byte[] _lipsyncTrailer = new byte[4];

    public static byte ToByteWeight(float weight)
    {
        return (byte) Math.Clamp(MathF.Round(weight * 255f), 0f, 255f);
    }

    /// <param name="weightsByChannel">One row of 0-255 weights per channel, all the same length.</param>
    public static byte[] Build(string[] channelNames, byte[][] weightsByChannel)
    {
        var lipsync = EncodeLipsync(channelNames, weightsByChannel);
        if (lipsync.AsSpan().IndexOf(_barrier) >= 0)
        {
            throw new InvalidDataException("The lipsync data happens to contain the bytes that end a milo entry");
        }

        var directory = EmbeddedFiles.ReadAllBytes("lipsync-directory.bin");
        int bodyLength = directory.Length + lipsync.Length + _barrier.Length;
        var file = new byte[CONTAINER_DATA_OFFSET + bodyLength];
        BinaryPrimitives.WriteUInt32LittleEndian(file.AsSpan(0), UNCOMPRESSED_MAGIC);
        BinaryPrimitives.WriteUInt32LittleEndian(file.AsSpan(4), CONTAINER_DATA_OFFSET);
        BinaryPrimitives.WriteUInt32LittleEndian(file.AsSpan(8), 1);
        BinaryPrimitives.WriteUInt32LittleEndian(file.AsSpan(12), (uint) bodyLength);
        BinaryPrimitives.WriteUInt32LittleEndian(file.AsSpan(16), (uint) bodyLength);
        directory.CopyTo(file, CONTAINER_DATA_OFFSET);
        lipsync.CopyTo(file, CONTAINER_DATA_OFFSET + directory.Length);
        _barrier.CopyTo(file, CONTAINER_DATA_OFFSET + directory.Length + lipsync.Length);
        return file;
    }

    // Only the channels that are ever non-zero are stored
    private static byte[] EncodeLipsync(string[] channelNames, byte[][] weightsByChannel)
    {
        var usedChannels = Enumerable.Range(0, channelNames.Length)
            .Where(channel => weightsByChannel[channel].Any(weight => weight != 0))
            .ToArray();
        int frameCount = weightsByChannel[0].Length;

        var frames = new MemoryStream();
        var previousWeights = new byte[usedChannels.Length];
        var changes = new List<byte>();
        for (int frame = 0; frame < frameCount; frame++)
        {
            changes.Clear();
            for (int storedIndex = 0; storedIndex < usedChannels.Length; storedIndex++)
            {
                byte weight = weightsByChannel[usedChannels[storedIndex]][frame];
                if (weight != previousWeights[storedIndex])
                {
                    changes.Add((byte) storedIndex);
                    changes.Add(weight);
                    previousWeights[storedIndex] = weight;
                }
            }

            frames.WriteByte((byte) (changes.Count / 2));
            frames.Write(changes.ToArray());
        }

        var lipsync = new MemoryStream();
        lipsync.Write(_lipsyncHeader);
        WriteBigEndian(lipsync, usedChannels.Length);
        foreach (int channel in usedChannels)
        {
            var name = Encoding.Latin1.GetBytes(channelNames[channel]);
            WriteBigEndian(lipsync, name.Length);
            lipsync.Write(name);
        }

        WriteBigEndian(lipsync, frameCount);
        WriteBigEndian(lipsync, (int) frames.Length);
        frames.WriteTo(lipsync);
        lipsync.Write(_lipsyncTrailer);
        return lipsync.ToArray();
    }

    private static void WriteBigEndian(Stream stream, int value)
    {
        Span<byte> bytes = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(bytes, value);
        stream.Write(bytes);
    }
}
