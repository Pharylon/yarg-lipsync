// Dumps what YARG's own lipsync generator makes for a list of songs, as 30 fps weight rows.
//
//   DumpYargLipsync <cmudict.txt> <list.tsv> <output folder>
//
// list.tsv has one "<id>\t<path to notes.mid>" per line. Each song becomes <id>.u8: one row per
// frame, one 0-255 byte per LipsyncType in enum order. channels.txt lists those enum names.
//
//   DumpYargLipsync --milo <file.milo_xbox> <output.tsv>
//
// Reads a milo the way the game does and writes one "<part>\t<viseme>\t<frame>\t<value>" line per
// weight change, to check that a generated milo loads in YARG exactly as written.

using Melanchall.DryWetMidi.Core;
using YARG.Core.Chart;
using YARG.Core.IO;

const int FramesPerSecond = 30;

if (args.Length != 3)
{
    Console.Error.WriteLine("usage: DumpYargLipsync <cmudict.txt> <list.tsv> <output folder>");
    Console.Error.WriteLine("       DumpYargLipsync --milo <file.milo_xbox> <output.tsv>");
    return 1;
}

if (args[0] == "--milo")
{
    DumpMiloAsTheGameReadsIt(args[1], args[2]);
    return 0;
}

LipsyncGenerator.Initialize(File.ReadAllText(args[0]));
var channelNames = Enum.GetNames<LipsyncEvent.LipsyncType>();
Directory.CreateDirectory(args[2]);
File.WriteAllLines(Path.Combine(args[2], "channels.txt"), channelNames);

int failedSongCount = 0;
foreach (var line in File.ReadLines(args[1]))
{
    var columns = line.Split('\t');
    try
    {
        var chart = SongChart.FromMidi(ParseSettings.Default_Midi, MidiFile.Read(columns[1]));
        var events = chart.Vocals.IsEmpty
            ? LipsyncGenerator.GenerateFromLyrics(chart.Lyrics)
            : LipsyncGenerator.GenerateFromVocalsPart(chart.Vocals.Parts[0], chart.Vocals.Parts);
        File.WriteAllBytes(Path.Combine(args[2], columns[0] + ".u8"), Rasterize(events, channelNames.Length));
    }
    catch (Exception exception)
    {
        failedSongCount++;
        Console.Error.WriteLine($"{columns[1]}: {exception.Message}");
    }
}

return failedSongCount == 0 ? 0 : 2;

static void DumpMiloAsTheGameReadsIt(string miloPath, string outputPath)
{
    using var miloData = FixedArray.LoadFile(miloPath);
    using var lipsync = new MiloLipsync(miloData);
    var partData = lipsync.GetLipsyncData();
    using var output = new StreamWriter(outputPath);
    for (int part = 0; part < partData.Length; part++)
    {
        foreach (var viseme in partData[part] ?? new List<MiloLipsync.VisemeData>())
        {
            output.WriteLine($"{part}\t{viseme.Viseme}\t{(int) Math.Round(viseme.StartTime * FramesPerSecond)}\t{viseme.Value}");
        }
    }
}

// The game applies every event whose time has passed and keeps each weight until the next one.
static byte[] Rasterize(List<LipsyncEvent> events, int channelCount)
{
    int frameCount = events.Count == 0 ? 0 : (int) Math.Ceiling(events[^1].Time * FramesPerSecond) + 1;
    var rows = new byte[frameCount * channelCount];
    var current = new byte[channelCount];
    int nextEvent = 0;
    for (int frame = 0; frame < frameCount; frame++)
    {
        double frameTime = (double) frame / FramesPerSecond;
        while (nextEvent < events.Count && events[nextEvent].Time <= frameTime)
        {
            var lipsyncEvent = events[nextEvent++];
            current[(int) lipsyncEvent.Type] = (byte) Math.Clamp(MathF.Round(lipsyncEvent.Value * 255f), 0f, 255f);
        }
        current.CopyTo(rows, frame * channelCount);
    }
    return rows;
}
