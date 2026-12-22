using System.Text;

namespace LipsyncBuilder;

internal readonly record struct VocalNote(double StartSeconds, double EndSeconds, int Pitch, string Lyric);

/// <summary>
/// Reads the sung notes and their lyrics from a Rock Band notes.mid. It reads the file the way the tool that made
/// the network's training data did, so that the network gets the input it learned from.
/// </summary>
internal static class VocalChart
{
    private const int LOWEST_SUNG_PITCH = 36;
    private const int HIGHEST_SUNG_PITCH = 84;
    private const int DEFAULT_MICROSECONDS_PER_BEAT = 500000;

    private const int LEAD_VOCALS_PART = 0;
    private const int FIRST_HARMONY_PART = 1;

    private const byte META_TEXT = 0x01;
    private const byte META_TRACK_NAME = 0x03;
    private const byte META_LYRIC = 0x05;
    private const byte META_TEMPO = 0x51;

    private static readonly Dictionary<string, int> _partByTrackName = new()
    {
        ["PART VOCALS"] = LEAD_VOCALS_PART,
        ["HARM1"] = FIRST_HARMONY_PART,
        ["PART HARM1"] = FIRST_HARMONY_PART,
    };

    private enum EventKind
    {
        NoteOn,
        NoteOff,
        Text,
        Tempo,
    }

    private readonly record struct TrackEvent(long Tick, EventKind Kind, int Number, string Text);

    private sealed class Track
    {
        public string Name = string.Empty;
        public readonly List<TrackEvent> Events = new();
    }

    /// <returns>The notes of PART VOCALS, else of HARM1; null when the chart has no sung notes.</returns>
    public static VocalNote[]? ReadLeadVocalNotes(string midiPath)
    {
        var tracks = ReadTracks(File.ReadAllBytes(midiPath), out int ticksPerBeat);
        if (tracks.Count == 0)
        {
            return null;
        }

        var tempoMap = new TempoMap(tracks[0].Events, ticksPerBeat);
        var notesByPart = new Dictionary<int, VocalNote[]>();
        foreach (var track in tracks)
        {
            if (!_partByTrackName.TryGetValue(track.Name.Trim(), out int part))
            {
                continue;
            }

            var notes = ReadSungNotes(track, tempoMap);
            if (notes.Length > 0)
            {
                notesByPart[part] = notes;
            }
        }

        return notesByPart.GetValueOrDefault(LEAD_VOCALS_PART) ?? notesByPart.GetValueOrDefault(FIRST_HARMONY_PART);
    }

    private static VocalNote[] ReadSungNotes(Track track, TempoMap tempoMap)
    {
        var lyricByTick = new Dictionary<long, string>();
        var startTickByOpenPitch = new Dictionary<int, long>();
        var rawNotes = new List<(long StartTick, long EndTick, int Pitch)>();
        foreach (var trackEvent in track.Events)
        {
            switch (trackEvent.Kind)
            {
                case EventKind.Text:
                    // Text in square brackets is an animation or section marker, not a lyric
                    if (!trackEvent.Text.StartsWith('['))
                    {
                        lyricByTick[trackEvent.Tick] = trackEvent.Text;
                    }

                    break;
                case EventKind.NoteOn when IsSungPitch(trackEvent.Number):
                    startTickByOpenPitch[trackEvent.Number] = trackEvent.Tick;
                    break;
                case EventKind.NoteOff when IsSungPitch(trackEvent.Number):
                    if (startTickByOpenPitch.Remove(trackEvent.Number, out long startTick))
                    {
                        rawNotes.Add((startTick, trackEvent.Tick, trackEvent.Number));
                    }

                    break;
            }
        }

        rawNotes.Sort();
        return rawNotes
            .Select(note => new VocalNote(tempoMap.SecondsAt(note.StartTick), tempoMap.SecondsAt(note.EndTick),
                note.Pitch, lyricByTick.GetValueOrDefault(note.StartTick, string.Empty)))
            .ToArray();
    }

    private static bool IsSungPitch(int pitch)
    {
        return pitch >= LOWEST_SUNG_PITCH && pitch <= HIGHEST_SUNG_PITCH;
    }

    private sealed class TempoMap
    {
        private readonly int _ticksPerBeat;
        private readonly long[] _changeTicks;
        private readonly double[] _microsecondsPerBeat;
        private readonly double[] _secondsAtChange;

        public TempoMap(List<TrackEvent> tempoTrackEvents, int ticksPerBeat)
        {
            _ticksPerBeat = ticksPerBeat;
            var tempoByTick = new SortedDictionary<long, int> { [0] = DEFAULT_MICROSECONDS_PER_BEAT };
            foreach (var trackEvent in tempoTrackEvents.Where(trackEvent => trackEvent.Kind == EventKind.Tempo))
            {
                tempoByTick[trackEvent.Tick] = trackEvent.Number;
            }

            _changeTicks = tempoByTick.Keys.ToArray();
            _microsecondsPerBeat = tempoByTick.Values.Select(tempo => (double) tempo).ToArray();
            _secondsAtChange = new double[_changeTicks.Length];
            for (int index = 1; index < _changeTicks.Length; index++)
            {
                _secondsAtChange[index] = _secondsAtChange[index - 1] +
                    (_changeTicks[index] - _changeTicks[index - 1]) * _microsecondsPerBeat[index - 1] /
                    _ticksPerBeat / 1e6;
            }
        }

        public double SecondsAt(long tick)
        {
            int segment = Array.BinarySearch(_changeTicks, tick);
            if (segment < 0)
            {
                // The complement is the first change after the tick
                segment = ~segment - 1;
            }

            return _secondsAtChange[segment] +
                (tick - _changeTicks[segment]) * _microsecondsPerBeat[segment] / _ticksPerBeat / 1e6;
        }
    }

    private static List<Track> ReadTracks(byte[] file, out int ticksPerBeat)
    {
        var reader = new ByteReader(file);
        if (reader.ReadAscii(4) != "MThd")
        {
            throw new InvalidDataException("notes.mid is not a MIDI file");
        }

        int headerLength = reader.ReadInt32();
        int headerEnd = reader.Position + headerLength;
        reader.ReadUInt16();
        reader.ReadUInt16();
        ticksPerBeat = reader.ReadUInt16();
        if ((ticksPerBeat & 0x8000) != 0)
        {
            throw new InvalidDataException("notes.mid is timed in frames, not beats");
        }

        reader.Position = headerEnd;
        var tracks = new List<Track>();
        while (reader.Remaining >= 8)
        {
            string chunkName = reader.ReadAscii(4);
            int chunkLength = reader.ReadInt32();
            int chunkEnd = Math.Min(reader.Position + chunkLength, file.Length);
            if (chunkName == "MTrk")
            {
                tracks.Add(ReadTrack(reader, chunkEnd));
            }

            reader.Position = chunkEnd;
        }

        return tracks;
    }

    private static Track ReadTrack(ByteReader reader, int trackEnd)
    {
        var track = new Track();
        bool hasName = false;
        long tick = 0;
        int runningStatus = 0;
        while (reader.Position < trackEnd)
        {
            tick += reader.ReadVariableLength();
            int status = reader.PeekByte();
            if (status < 0x80)
            {
                if (runningStatus == 0)
                {
                    throw new InvalidDataException("notes.mid has a damaged track");
                }

                status = runningStatus;
            }
            else
            {
                reader.Position++;
                if (status < 0xF0)
                {
                    runningStatus = status;
                }
            }

            if (status == 0xFF)
            {
                byte metaType = reader.ReadByte();
                var data = reader.ReadBytes(reader.ReadVariableLength());
                switch (metaType)
                {
                    case META_TRACK_NAME when !hasName:
                        track.Name = Encoding.Latin1.GetString(data);
                        hasName = true;
                        break;
                    case META_TEXT or META_LYRIC:
                        track.Events.Add(new TrackEvent(tick, EventKind.Text, 0, Encoding.Latin1.GetString(data)));
                        break;
                    case META_TEMPO when data.Length == 3:
                        track.Events.Add(new TrackEvent(tick, EventKind.Tempo,
                            (data[0] << 16) | (data[1] << 8) | data[2], string.Empty));
                        break;
                }
            }
            else if (status is 0xF0 or 0xF7)
            {
                int systemExclusiveLength = reader.ReadVariableLength();
                reader.Position += systemExclusiveLength;
            }
            else if (status >= 0xF0)
            {
                reader.Position += status switch
                {
                    0xF1 or 0xF3 => 1,
                    0xF2         => 2,
                    _            => 0,
                };
            }
            else
            {
                int messageType = status & 0xF0;
                int firstData = Math.Min((int) reader.ReadByte(), 127);
                int secondData = messageType is 0xC0 or 0xD0 ? 0 : Math.Min((int) reader.ReadByte(), 127);
                if (messageType == 0x90 && secondData > 0)
                {
                    track.Events.Add(new TrackEvent(tick, EventKind.NoteOn, firstData, string.Empty));
                }
                else if (messageType is 0x80 or 0x90)
                {
                    track.Events.Add(new TrackEvent(tick, EventKind.NoteOff, firstData, string.Empty));
                }
            }
        }

        return track;
    }

    private sealed class ByteReader
    {
        private readonly byte[] _data;

        public int Position;

        public ByteReader(byte[] data)
        {
            _data = data;
        }

        public int Remaining => _data.Length - Position;

        public byte PeekByte()
        {
            RequireBytes(1);
            return _data[Position];
        }

        public byte ReadByte()
        {
            RequireBytes(1);
            return _data[Position++];
        }

        public int ReadUInt16()
        {
            RequireBytes(2);
            int value = (_data[Position] << 8) | _data[Position + 1];
            Position += 2;
            return value;
        }

        public int ReadInt32()
        {
            RequireBytes(4);
            int value = (_data[Position] << 24) | (_data[Position + 1] << 16) | (_data[Position + 2] << 8) |
                _data[Position + 3];
            Position += 4;
            if (value < 0)
            {
                throw new InvalidDataException("notes.mid is damaged");
            }

            return value;
        }

        public int ReadVariableLength()
        {
            int value = 0;
            for (int byteIndex = 0; byteIndex < 4; byteIndex++)
            {
                byte next = ReadByte();
                value = (value << 7) | (next & 0x7F);
                if ((next & 0x80) == 0)
                {
                    break;
                }
            }

            return value;
        }

        public string ReadAscii(int length)
        {
            return Encoding.ASCII.GetString(ReadBytes(length));
        }

        public byte[] ReadBytes(int length)
        {
            RequireBytes(length);
            var bytes = _data.AsSpan(Position, length).ToArray();
            Position += length;
            return bytes;
        }

        private void RequireBytes(int count)
        {
            if (count < 0 || Position < 0 || Position + count > _data.Length)
            {
                throw new InvalidDataException("notes.mid ends in the middle of its data");
            }
        }
    }
}
