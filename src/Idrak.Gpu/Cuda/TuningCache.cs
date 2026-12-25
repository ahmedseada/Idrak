// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Security.Cryptography;
using System.Text;

namespace Idrak.Gpu.Cuda;

/// <summary>
/// What a cache file of measured choices belongs to: the CUDA device (name, compute capability, SM count, memory), the driver
/// (the CUDA version it supports and its own release) and the library build with its kernels. A file whose identity
/// differs in any part is ignored and rewritten, so a driver update or new kernels are measured again.
/// </summary>
internal sealed record TuningIdentity(string Device, string Driver, string Library);

/// <summary>
/// Measured choices kept per CUDA device in the library's cache folder (<see cref="ComputeResources.CacheFolder"/>:
/// <c>IDRAK_CACHE</c> or <c>~/.cache/idrak</c>, under <c>tuning/cuda/</c>), so they are not measured again at every start. <c>IDRAK_TUNING_CACHE=0</c> turns it off;
/// <c>IDRAK_TUNING_CACHE=&lt;folder&gt;</c> uses that folder. One text file per CUDA device:
/// <code>
/// idrak-tuning 2
/// device: NVIDIA ... ; compute X.Y; N SMs; M MiB
/// driver: CUDA ... ; ...
/// library: 0.1.7+...; kernels 1a2b...
/// GemvSplits 0 1 2048 1024 0 0 0 = 16
/// open ProductRoute 6001 512 2048 2048 224 0 0 = 36,20,0 passes 0.85 1 0
/// </code>
/// An "open" line is a tie a process left open (<see cref="OpenTie"/>: its lanes, how it was re-timed, a use's ms, the
/// processes that re-opened it since, those that carried it unasked); its choice's own line holds the head to head's winner, which an older build reads,
/// skipping the open line (no operation is named "open"), so the format's version stays.
/// Pure functions (text in, text out) apart from <see cref="Load"/> and <see cref="Save"/>, so tests check them without a CUDA device.
/// </summary>
internal static class TuningCache
{
    /// <summary>
    /// The file format; a file of another version is ignored and rewritten. 2: choices measured with the warm-up, the
    /// ratios per round and the fused kernels timed whole (those of version 1 could be the plain kernel's, or noise).
    /// 3: candidates timed in pairs with the formula's choice (a drifting clock moved version 2's choices toward the
    /// candidates timed furthest from it), and decoding-sized products timed with a cold L2 cache, as decoding reads them.
    /// </summary>
    internal const int FormatVersion = 5;

    private const string Magic = "idrak-tuning";

    private static readonly Lock FileLock = new();

    /// <summary>
    /// The folder for <paramref name="kind"/>'s cache files ("cuda", or "hip" for HipBackend.Tuning.cs), or null when the
    /// cache is off (<c>IDRAK_TUNING_CACHE=0</c>); tests pass the <paramref name="environment"/> it reads (then its
    /// IDRAK_CACHE, when given, stands for the cache folder). A folder the setting names is used as it is for every kind:
    /// each device's file name and identity keep them apart.
    /// </summary>
    internal static string? Folder(Func<string, string?>? environment = null, string kind = "cuda")
    {
        string? setting = (environment ?? Environment.GetEnvironmentVariable)("IDRAK_TUNING_CACHE");
        if (Idrak.Abstraction.Devices.TuningFiles.IsOff(setting))
        {
            return null;
        }

        if (setting is { Length: > 0 } && setting is not "1" && !string.Equals(setting, "true", StringComparison.OrdinalIgnoreCase))
        {
            return setting;
        }

        string root = environment?.Invoke("IDRAK_CACHE") is { Length: > 0 } cache ? cache : ComputeResources.CacheFolder;
        return Path.Combine(root, "tuning", kind);
    }

    /// <summary>A file name for the device: its identity with every character a file system may reject replaced.</summary>
    internal static string FileName(string device)
    {
        var name = new StringBuilder(device.Length);
        foreach (char ch in device)
        {
            name.Append(char.IsAsciiLetterOrDigit(ch) || ch is '.' or '-' ? ch : '_');
        }

        string text = name.ToString().Trim('_');
        while (text.Contains("__", StringComparison.Ordinal))
        {
            text = text.Replace("__", "_", StringComparison.Ordinal);
        }

        return (text.Length > 120 ? text[..120] : text) + ".txt";
    }

    /// <summary>
    /// Text of a cache file: the header, then one line per choice in a stable order, then one per tie left open
    /// (<paramref name="open"/>, in its order).
    /// </summary>
    internal static string Serialize(TuningIdentity identity, IEnumerable<KeyValuePair<TuneKey, int>> entries, IReadOnlyList<(TuneKey Key, OpenTie Tie)>? open = null)
    {
        var text = new StringBuilder();
        text.Append(Magic).Append(' ').Append(FormatVersion.ToString(CultureInfo.InvariantCulture)).Append('\n');
        text.Append("device: ").Append(OneLine(identity.Device)).Append('\n');
        text.Append("driver: ").Append(OneLine(identity.Driver)).Append('\n');
        text.Append("library: ").Append(OneLine(identity.Library)).Append('\n');
        foreach (var (key, value) in entries.OrderBy(e => e.Key.Op).ThenBy(e => e.Key.Variant).ThenBy(e => e.Key.A).ThenBy(e => e.Key.B)
                     .ThenBy(e => e.Key.C).ThenBy(e => e.Key.D).ThenBy(e => e.Key.E).ThenBy(e => e.Key.F))
        {
            text.Append(CultureInfo.InvariantCulture, $"{key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} = {value}\n");
        }

        foreach (var (key, tie) in open ?? [])
        {
            text.Append(CultureInfo.InvariantCulture, $"{OpenTies.Word} {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} = {OpenTies.Text(tie)}\n");
        }

        return text.ToString();
    }

    /// <summary>
    /// The choices in <paramref name="text"/>, or null when it is not a cache file of this format for
    /// <paramref name="expected"/> (another CUDA device, driver, library build or format version). Lines that do not parse (an
    /// operation this build does not know) are skipped. <paramref name="open"/>, where given, receives the ties left open
    /// (their "open" lines; null skips them, as an older build does).
    /// </summary>
    internal static Dictionary<TuneKey, int>? Parse(string text, TuningIdentity expected, List<(TuneKey Key, OpenTie Tie)>? open = null)
    {
        var lines = text.Split('\n');
        if (lines.Length < 4 || lines[0].TrimEnd('\r') != $"{Magic} {FormatVersion.ToString(CultureInfo.InvariantCulture)}"
            || lines[1].TrimEnd('\r') != "device: " + OneLine(expected.Device)
            || lines[2].TrimEnd('\r') != "driver: " + OneLine(expected.Driver)
            || lines[3].TrimEnd('\r') != "library: " + OneLine(expected.Library))
        {
            return null;
        }

        var entries = new Dictionary<TuneKey, int>();
        for (int i = 4; i < lines.Length; i++)
        {
            var parts = lines[i].Trim().Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (open is not null && parts.Length is 14 or 15 && parts[0] == OpenTies.Word && parts[9] == "=" && ParseKey(parts.AsSpan(1, 8), out var openKey)
                && OpenTies.TryParse(parts.AsSpan(10), out var tie))
            {
                open.RemoveAll(entry => entry.Key == openKey);
                open.Add((openKey, tie));
                continue;
            }

            if (parts.Length != 10 || parts[8] != "=" || !Enum.TryParse(parts[0], ignoreCase: false, out TuneOp op) || !Enum.IsDefined(op))
            {
                continue;
            }

            var numbers = new int[8];
            bool valid = true;
            for (int j = 1; j < 10 && valid; j++)
            {
                if (j == 8)
                {
                    continue;
                }

                valid = int.TryParse(parts[j], NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out numbers[j < 8 ? j - 1 : 7]);
            }

            if (valid)
            {
                entries[new TuneKey(op, numbers[0], numbers[1], numbers[2], numbers[3], numbers[4], numbers[5], numbers[6])] = numbers[7];
            }
        }

        // An open tie stands only beside its choice's line (the winner it re-opens with).
        open?.RemoveAll(entry => !entries.ContainsKey(entry.Key));
        return entries;
    }

    // A key's operation and seven numbers (an open line's, after its word); false where one does not parse.
    private static bool ParseKey(ReadOnlySpan<string> parts, out TuneKey key)
    {
        key = default;
        if (parts.Length != 8 || !Enum.TryParse(parts[0], ignoreCase: false, out TuneOp op) || !Enum.IsDefined(op))
        {
            return false;
        }

        Span<int> n = stackalloc int[7];
        for (int i = 0; i < 7; i++)
        {
            if (!int.TryParse(parts[i + 1], NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out n[i]))
            {
                return false;
            }
        }

        key = new TuneKey(op, n[0], n[1], n[2], n[3], n[4], n[5], n[6]);
        return true;
    }

    /// <summary>
    /// The choices kept in <paramref name="path"/> for <paramref name="identity"/>; empty when there are none or the file is
    /// another identity's. <paramref name="open"/>, where given, receives the ties left open there.
    /// </summary>
    internal static Dictionary<TuneKey, int> Load(string path, TuningIdentity identity, List<(TuneKey Key, OpenTie Tie)>? open = null)
    {
        try
        {
            lock (FileLock)
            {
                return File.Exists(path) ? Parse(File.ReadAllText(path), identity, open) ?? [] : [];
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return [];
        }
    }

    /// <summary>
    /// Writes <paramref name="entries"/> to <paramref name="path"/>, keeping the choices another process wrote there for
    /// the same identity (ours win) and replacing a file of another identity. Read, merged and written under the file's
    /// lock across processes (<see cref="Idrak.Abstraction.Devices.TuningFiles.Lock"/>), so two processes saving at once
    /// both keep their choices; written to a temporary file first and moved into place, so a reader never sees half a
    /// file. False when it could not be written (a read-only folder, or the lock held too long: the choices are then
    /// measured again next time). <paramref name="entries"/> is enumerated once, inside the lock (a table's own entries as
    /// it filters them, no copy). <paramref name="open"/>: the ties this process leaves open (its own and those it carries
    /// from the file unasked); a tie the file holds open stays where this process neither holds it open nor has its choice
    /// among <paramref name="entries"/> (decided here, or dropped), so another process's open ties are kept.
    /// <paramref name="closed"/>: ties this process dropped unasked (OpenTies.Carryings), their open lines gone, their
    /// winners kept.
    /// </summary>
    internal static bool Save(string path, TuningIdentity identity, IEnumerable<KeyValuePair<TuneKey, int>> entries, IReadOnlyList<(TuneKey Key, OpenTie Tie)>? open = null,
        IReadOnlyList<TuneKey>? closed = null)
    {
        try
        {
            lock (FileLock)
            {
                using var held = Idrak.Abstraction.Devices.TuningFiles.Lock(path);
                var kept = new List<(TuneKey Key, OpenTie Tie)>();
                var merged = File.Exists(path) ? Parse(File.ReadAllText(path), identity, kept) ?? [] : [];
                foreach (var (key, value) in entries)
                {
                    merged[key] = value;
                    if (kept.Count > 0)
                    {
                        kept.RemoveAll(entry => entry.Key == key);              // this process speaks for the choice
                    }
                }

                foreach (var key in closed ?? [])
                {
                    kept.RemoveAll(entry => entry.Key == key);
                }

                foreach (var (key, tie) in open ?? [])
                {
                    kept.RemoveAll(entry => entry.Key == key);
                    if (merged.ContainsKey(key))
                    {
                        kept.Add((key, tie));
                    }
                }

                Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                string temporary = $"{path}.{Environment.ProcessId}.tmp";
                File.WriteAllText(temporary, Serialize(identity, merged, kept));
                File.Move(temporary, path, overwrite: true);
                return true;
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    /// <summary>
    /// The driver's own release where the system shows it (Linux: /proc/driver/nvidia/version; Windows: the version of
    /// nvcuda.dll), else empty. The CUDA version from cuDriverGetVersion is part of the identity as well. Read once a process:
    /// every module a device loads keys its kept code by it (CudaKernelCache), and Windows reads a file's version one
    /// caller at a time.
    /// </summary>
    internal static string DriverRelease() => s_driverRelease.Value;

    private static readonly Lazy<string> s_driverRelease = new(ReadDriverRelease);

    private static string ReadDriverRelease()
    {
        try
        {
            if (OperatingSystem.IsLinux() && File.Exists("/proc/driver/nvidia/version"))
            {
                // "NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.82.07  Fri Aug ..."
                string line = File.ReadLines("/proc/driver/nvidia/version").FirstOrDefault() ?? "";
                int at = line.IndexOf("Kernel Module", StringComparison.Ordinal);
                var words = (at >= 0 ? line[(at + "Kernel Module".Length)..] : line).Split(' ', StringSplitOptions.RemoveEmptyEntries);
                return words.Length > 0 ? words[0] : "";
            }

            if (OperatingSystem.IsWindows())
            {
                string dll = Path.Combine(Environment.SystemDirectory, "nvcuda.dll");
                return File.Exists(dll) ? System.Diagnostics.FileVersionInfo.GetVersionInfo(dll).FileVersion ?? "" : "";
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidOperationException)
        {
        }

        return "";
    }

    /// <summary>
    /// The library build: its version without a development build's time stamp (the commit stays when the build records
    /// it), a hash of the generated kernels, so a build with changed kernels measures again, and, with
    /// <paramref name="generators"/>, the digest of the code that generates the kernels made per type at their first use
    /// (<see cref="GeneratorDigest"/>: the described and generation modules, which the first hash does not hold), so an
    /// uncommitted build whose generators changed reads no choices measured with other kernels either.
    /// </summary>
    internal static string LibraryBuild(string kernels, params Type[] generators)
    {
        string version = typeof(TuningCache).Assembly
            .GetCustomAttributes(typeof(System.Reflection.AssemblyInformationalVersionAttribute), false)
            .OfType<System.Reflection.AssemblyInformationalVersionAttribute>().FirstOrDefault()?.InformationalVersion ?? "";
        int dev = version.IndexOf("-dev.", StringComparison.Ordinal);
        if (dev >= 0)
        {
            int end = version.IndexOf('+', dev);
            version = version[..dev] + (end >= 0 ? version[end..] : "");
        }

        string hash = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(kernels)))[..16];
        return generators.Length == 0 ? $"{version}; kernels {hash}" : $"{version}; kernels {hash}; generators {GeneratorDigest(generators)}";
    }

    /// <summary>
    /// The fingerprint of the kernel generators <paramref name="roots"/> (Idrak.Abstraction's CpuCode: the IL of their
    /// methods and of every method they reach in their namespaces, each token written as what it names and the compiler's
    /// numbering left out, 16 hex digits): it changes where the generators' code changes, and nowhere else (the same for
    /// every run of a build and for a rebuild of the same source; a development build's time stamp, which moves the
    /// assembly's version id at every build, is not in it). Made once a build: kept in the CPU's choices file for the
    /// modules' builds.
    /// </summary>
    internal static string GeneratorDigest(params Type[] roots) => Idrak.Abstraction.Devices.Cpu.CpuCode.Of(roots);

    private static string OneLine(string text) => text.Replace('\n', ' ').Replace('\r', ' ').Trim();
}
