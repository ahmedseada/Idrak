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
/// </code>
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

    /// <summary>Text of a cache file: the header, then one line per choice in a stable order.</summary>
    internal static string Serialize(TuningIdentity identity, IEnumerable<KeyValuePair<TuneKey, int>> entries)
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

        return text.ToString();
    }

    /// <summary>
    /// The choices in <paramref name="text"/>, or null when it is not a cache file of this format for
    /// <paramref name="expected"/> (another CUDA device, driver, library build or format version). Lines that do not parse (an
    /// operation this build does not know) are skipped.
    /// </summary>
    internal static Dictionary<TuneKey, int>? Parse(string text, TuningIdentity expected)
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

        return entries;
    }

    /// <summary>The choices kept in <paramref name="path"/> for <paramref name="identity"/>; empty when there are none or the file is another identity's.</summary>
    internal static Dictionary<TuneKey, int> Load(string path, TuningIdentity identity)
    {
        try
        {
            lock (FileLock)
            {
                return File.Exists(path) ? Parse(File.ReadAllText(path), identity) ?? [] : [];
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
    /// it filters them, no copy).
    /// </summary>
    internal static bool Save(string path, TuningIdentity identity, IEnumerable<KeyValuePair<TuneKey, int>> entries)
    {
        try
        {
            lock (FileLock)
            {
                using var held = Idrak.Abstraction.Devices.TuningFiles.Lock(path);
                var merged = File.Exists(path) ? Parse(File.ReadAllText(path), identity) ?? [] : [];
                foreach (var (key, value) in entries)
                {
                    merged[key] = value;
                }

                Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                string temporary = $"{path}.{Environment.ProcessId}.tmp";
                File.WriteAllText(temporary, Serialize(identity, merged));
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
    /// nvcuda.dll), else empty. The CUDA version from cuDriverGetVersion is part of the identity as well.
    /// </summary>
    internal static string DriverRelease()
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
    /// it), and a hash of the generated kernels, so a build with changed kernels measures again.
    /// </summary>
    internal static string LibraryBuild(string kernels)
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
        return $"{version}; kernels {hash}";
    }

    private static string OneLine(string text) => text.Replace('\n', ' ').Replace('\r', ' ').Trim();
}
