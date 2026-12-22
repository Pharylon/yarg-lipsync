using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;

namespace LipsyncBuilder;

internal static class Program
{
    private const int EXIT_OK = 0;
    private const int EXIT_SOME_SONGS_FAILED = 1;
    private const int EXIT_BAD_ARGUMENTS = 2;

    private const string USAGE = """
        Makes lipsync for songs that have none, in the style of Rock Band 3, from the lyrics and vocal
        notes in each song's notes.mid. It writes a file named generated-lipsync.milo_xbox into the
        song's folder, which YARG reads when the song starts.

        Usage:
          lipsync-builder <song folder or folder of songs> [more folders...] [options]

        Give it one song's folder to do that song, or any folder above your songs to do every song
        under it. Songs that already have lipsync (a .milo_xbox, .milo or .voc file) are left alone.

        Options:
          --force      Make the files this program wrote earlier again.
          --dry-run    Only say what would be written.
          --clean      Delete the files this program wrote under the folders, and do nothing else.
          --verbose    List every song, not only the ones written.
          --help       Show this text.
          --version    Show the version.
        """;

    private sealed class Options
    {
        public readonly List<string> Paths = new();
        public bool OverwriteGenerated;
        public bool OnlyReport;
        public bool DeleteGenerated;
        public bool ListEverySong;
    }

    public static int Main(string[] arguments)
    {
        int exitCode = Run(arguments);
        WaitForKeyIfTheWindowWouldClose();
        return exitCode;
    }

    private static int Run(string[] arguments)
    {
        if (arguments.Length == 0 || arguments.Contains("--help") || arguments.Contains("-h"))
        {
            Console.WriteLine(USAGE);
            return arguments.Length == 0 ? EXIT_BAD_ARGUMENTS : EXIT_OK;
        }

        if (arguments.Contains("--version"))
        {
            Console.WriteLine($"lipsync-builder {Assembly.GetExecutingAssembly().GetName().Version?.ToString(3)}");
            return EXIT_OK;
        }

        if (!TryReadOptions(arguments, out var options, out string problem))
        {
            Console.Error.WriteLine(problem);
            Console.Error.WriteLine("Run it with --help to see how it is used.");
            return EXIT_BAD_ARGUMENTS;
        }

        return options.DeleteGenerated ? DeleteGeneratedFiles(options) : GenerateForSongs(options);
    }

    private static bool TryReadOptions(string[] arguments, out Options options, out string problem)
    {
        options = new Options();
        problem = string.Empty;
        foreach (string argument in arguments)
        {
            switch (argument)
            {
                case "--force":
                    options.OverwriteGenerated = true;
                    break;
                case "--dry-run":
                    options.OnlyReport = true;
                    break;
                case "--clean":
                    options.DeleteGenerated = true;
                    break;
                case "--verbose":
                    options.ListEverySong = true;
                    break;
                default:
                    if (argument.StartsWith("--", StringComparison.Ordinal))
                    {
                        problem = $"Unknown option {argument}";
                        return false;
                    }

                    if (!TryFindFolder(argument, out string folder))
                    {
                        problem = $"There is no folder or file at {argument}";
                        return false;
                    }

                    options.Paths.Add(folder);
                    break;
            }
        }

        if (options.Paths.Count == 0)
        {
            problem = "Give it a song folder, or a folder that holds songs.";
            return false;
        }

        return true;
    }

    // A file inside a song folder (its notes.mid or song.ini, say) stands for that folder
    private static bool TryFindFolder(string path, out string folder)
    {
        folder = Path.GetFullPath(path);
        if (Directory.Exists(folder))
        {
            return true;
        }

        if (File.Exists(folder))
        {
            folder = Path.GetDirectoryName(folder)!;
            return true;
        }

        return false;
    }

    private static int GenerateForSongs(Options options)
    {
        var songFolders = options.Paths.SelectMany(FindSongFolders).Distinct().ToArray();
        if (songFolders.Length == 0)
        {
            Console.WriteLine("No songs found: no folder there holds a notes.mid, notes.chart or song.ini.");
            return EXIT_OK;
        }

        var stopwatch = Stopwatch.StartNew();
        var generator = new SongLipsync(MouthNetwork.LoadBuiltIn());
        var countByResult = new SortedDictionary<SongResult, int>();
        var failures = new List<string>();
        for (int songIndex = 0; songIndex < songFolders.Length; songIndex++)
        {
            string songFolder = songFolders[songIndex];
            string songName = DescribeSongFolder(songFolder, options.Paths);
            try
            {
                var result = generator.GenerateForFolder(songFolder, options.OverwriteGenerated, options.OnlyReport);
                countByResult[result] = countByResult.GetValueOrDefault(result) + 1;
                if (options.ListEverySong || result is SongResult.Written or SongResult.WouldWrite)
                {
                    Console.WriteLine($"[{songIndex + 1}/{songFolders.Length}] {DescribeResult(result)}: {songName}");
                }
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException
                                                  or InvalidDataException)
            {
                failures.Add($"{songName}: {exception.Message}");
                Console.WriteLine($"[{songIndex + 1}/{songFolders.Length}] failed: {songName}: {exception.Message}");
            }
        }

        PrintSummary(songFolders.Length, countByResult, failures, stopwatch.Elapsed);
        return failures.Count == 0 ? EXIT_OK : EXIT_SOME_SONGS_FAILED;
    }

    private static IEnumerable<string> FindSongFolders(string root)
    {
        var everyFolder = new EnumerationOptions { RecurseSubdirectories = true, IgnoreInaccessible = true };
        return Directory.EnumerateDirectories(root, "*", everyFolder)
            .Prepend(root)
            .Where(folder => SongLipsync.IsSongFolder(EnumerateFileNames(folder)))
            .OrderBy(folder => folder, StringComparer.OrdinalIgnoreCase);
    }

    private static IEnumerable<string> EnumerateFileNames(string folder)
    {
        try
        {
            return Directory.EnumerateFiles(folder).Select(Path.GetFileName).ToArray()!;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            return Array.Empty<string>();
        }
    }

    private static string DescribeSongFolder(string songFolder, List<string> roots)
    {
        string? root = roots.FirstOrDefault(root => songFolder.StartsWith(root, StringComparison.Ordinal));
        string relative = root == null ? songFolder : Path.GetRelativePath(root, songFolder);
        return relative == "." ? Path.GetFileName(songFolder.TrimEnd(Path.DirectorySeparatorChar)) : relative;
    }

    private static string DescribeResult(SongResult result)
    {
        return result switch
        {
            SongResult.Written          => "written",
            SongResult.WouldWrite       => "would write",
            SongResult.AlreadyGenerated => "already made (--force makes it again)",
            SongResult.HasOwnLipsync    => "has its own lipsync",
            SongResult.NoVocalChart     => "no vocal chart",
            SongResult.NoMidiChart      => "no notes.mid",
            _                           => result.ToString(),
        };
    }

    private static void PrintSummary(int songCount, SortedDictionary<SongResult, int> countByResult,
        List<string> failures, TimeSpan elapsed)
    {
        Console.WriteLine();
        Console.WriteLine($"{songCount} song{(songCount == 1 ? string.Empty : "s")} in {elapsed.TotalSeconds:0.0} s:");
        foreach (var (result, count) in countByResult)
        {
            Console.WriteLine($"  {count,6}  {DescribeResult(result)}");
        }

        if (failures.Count > 0)
        {
            Console.WriteLine($"  {failures.Count,6}  failed:");
            foreach (string failure in failures)
            {
                Console.WriteLine($"          {failure}");
            }
        }
    }

    private static int DeleteGeneratedFiles(Options options)
    {
        var everyFolder = new EnumerationOptions { RecurseSubdirectories = true, IgnoreInaccessible = true };
        var generatedFiles = options.Paths
            .SelectMany(root => Directory.EnumerateFiles(root, "*", everyFolder))
            .Where(SongLipsync.IsGeneratedFile)
            .Distinct()
            .OrderBy(path => path, StringComparer.OrdinalIgnoreCase)
            .ToArray();
        foreach (string path in generatedFiles)
        {
            if (!options.OnlyReport)
            {
                File.Delete(path);
            }

            if (options.ListEverySong)
            {
                Console.WriteLine(path);
            }
        }

        Console.WriteLine($"{(options.OnlyReport ? "Would delete" : "Deleted")} {generatedFiles.Length} generated " +
            $"lipsync file{(generatedFiles.Length == 1 ? string.Empty : "s")}.");
        return EXIT_OK;
    }

    // Dropping a folder on the program in Windows opens a window that closes the moment it is done
    private static void WaitForKeyIfTheWindowWouldClose()
    {
        if (!OperatingSystem.IsWindows() || Console.IsInputRedirected || Console.IsOutputRedirected)
        {
            return;
        }

        bool isOnlyProgramInItsConsole;
        try
        {
            isOnlyProgramInItsConsole = GetConsoleProcessList(new uint[2], 2) == 1;
        }
        catch (Exception exception) when (exception is DllNotFoundException or EntryPointNotFoundException)
        {
            return;
        }

        if (isOnlyProgramInItsConsole)
        {
            Console.WriteLine();
            Console.WriteLine("Press any key to close this window.");
            Console.ReadKey(intercept: true);
        }
    }

    [DllImport("kernel32.dll")]
    private static extern uint GetConsoleProcessList(uint[] processList, uint processCount);
}
