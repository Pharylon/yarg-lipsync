using System.Reflection;

namespace LipsyncBuilder;

internal static class EmbeddedFiles
{
    public static Stream Open(string name)
    {
        return Assembly.GetExecutingAssembly().GetManifestResourceStream(name)
            ?? throw new InvalidOperationException($"The program is missing its built-in file {name}");
    }

    public static byte[] ReadAllBytes(string name)
    {
        using var stream = Open(name);
        using var buffer = new MemoryStream();
        stream.CopyTo(buffer);
        return buffer.ToArray();
    }
}
