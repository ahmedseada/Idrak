// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Abstraction.Cluster;

namespace Idrak.Cli.Commands.Measure;

/// <summary>
/// <c>idrak tuning show</c>: the kernel choices the backends measured on this machine and keep in their tuning caches
/// (the CPU's widths and described-lane variants per shape, the CUDA and Vulkan kernel and runtime choices), per device,
/// and what a cluster keeps beside them (plan 23, phase C8: the calibrated link profiles and the measured chunk and bucket
/// sizes); <c>--reset</c> deletes them so they are measured again on next use.
/// </summary>
internal sealed class TuningShowCommand : Command
{
    private static readonly string[] Backends = ["cpu", "cuda", "vulkan", "cluster"];

    public override string Name => "tuning show";

    public override string Summary => "The kernel choices measured on this machine (the tuning caches); --reset clears them";

    public override string Usage =>
        "[options]\n\n" +
        "Reads the tuning caches the backends write as they measure their choices: the CPU's measured choices\n" +
        "(tuning/cpu/choices-*.txt, one file per processor, threads and instruction sets: each operation's width and the\n" +
        "described lane's variant per shape), the CUDA kernel choices (tuning/cuda/*.txt, one file per GPU, a section per\n" +
        "driver and build, the most recently used first) and the Vulkan runtime and kernel choices (vulkan/tuning.tsv), and\n" +
        "a cluster's: the link profiles idrak cluster calibrate fitted (cluster/link-*.txt) and the chunk and bucket sizes the\n" +
        "collectives measured (cluster/tuning.txt), all under the cache folder unless the variables below move them. Each\n" +
        "choice is shown with what it was measured on.\n\n" +
        "Options:\n" +
        "      --backend NAME  only cpu, cuda, vulkan or cluster\n" +
        "      --reset         delete the caches (or the --backend one): choices are measured again on next use\n\n" +
        "Examples:\n" +
        "  idrak tuning show\n" +
        "  idrak tuning show --backend vulkan -j\n" +
        "  idrak tuning show --reset --backend cuda\n" +
        "  idrak tuning show --backend cluster";

    public override IReadOnlyCollection<string> ValueOptions => ["--backend"];

    public override IReadOnlyCollection<string> Flags => ["--reset"];

    public override int Run(CommandContext context)
    {
        if (context.Positional.Count > 0)
        {
            throw new UsageException($"tuning show takes no arguments, not '{context.Positional[0]}'.");
        }

        string? only = context.Option("--backend")?.ToLowerInvariant();
        if (only is not null && !Backends.Contains(only))
        {
            throw new UsageException($"--backend takes cpu, cuda, vulkan or cluster, not '{only}'.");
        }

        var caches = Caches(context.CacheFolder).Where(c => only is null || c.Backend == only).ToList();
        var json = new JsonArray();
        if (context.Flag("--reset"))
        {
            foreach (var cache in caches)
            {
                var deleted = new List<string>();
                foreach (string file in cache.Files)
                {
                    File.Delete(file);
                    deleted.Add(file);
                }

                context.Write(cache.Path is null ? $"{cache.Backend}: no cache (turned off)"
                    : deleted.Count == 0 ? $"{cache.Backend}: nothing kept ({cache.Path})"
                    : $"{cache.Backend}: deleted {string.Join(", ", deleted)}");
                json.Add(item: new JsonObject
                {
                    ["backend"] = cache.Backend,
                    ["path"] = cache.Path,
                    ["deleted"] = new JsonArray([.. deleted.Select(d => (JsonNode)d)]),
                });
            }

            context.Write("Choices are measured again on next use.");
            context.WriteJson(new JsonObject { ["reset"] = true, ["caches"] = json });
            return ExitCodes.Ok;
        }

        foreach (var cache in caches)
        {
            var entries = cache.Files.SelectMany(f => cache.Read(f)).ToList();
            context.Write($"{cache.Backend}: {(cache.Path is null ? "cache turned off" : cache.Path)} ({entries.Count} choice{(entries.Count == 1 ? "" : "s")})");
            foreach (var device in entries.GroupBy(e => e.Device))
            {
                context.Write($"  {device.Key}");
                context.Table(["Choice", "Value"], device.Select(e => (IReadOnlyList<string>)[e.Choice, e.Value]));
            }

            json.Add(item: new JsonObject
            {
                ["backend"] = cache.Backend,
                ["path"] = cache.Path,
                ["files"] = new JsonArray([.. cache.Files.Select(f => (JsonNode)f)]),
                ["choices"] = new JsonArray([.. entries.Select(e => (JsonNode)new JsonObject
                {
                    ["device"] = e.Device,
                    ["choice"] = e.Choice,
                    ["value"] = e.Value,
                })]),
            });
        }

        context.WriteJson(new JsonObject { ["caches"] = json });
        return ExitCodes.Ok;
    }

    /// <summary>One kept choice: the device it was measured on, what was chosen and the value.</summary>
    internal sealed record Entry(string Device, string Choice, string Value);

    /// <summary>A backend's tuning cache: its path (null when turned off), its files and how to read one.</summary>
    internal sealed record Cache(string Backend, string? Path, IReadOnlyList<string> Files, Func<string, IEnumerable<Entry>> Read);

    /// <summary>The caches, where the backends look for them (the same variables and defaults, under <paramref name="cacheFolder"/>).</summary>
    internal static IEnumerable<Cache> Caches(string cacheFolder)
    {
        static bool Off(string? setting) => Idrak.Abstraction.Devices.TuningFiles.IsOff(setting);           // as every backend reads it
        string? tuning = Environment.GetEnvironmentVariable("IDRAK_TUNING_CACHE");

        // The CPU's measured choices: a file per machine (its processor, threads and instruction sets), under the setting's
        // folder where it names one, as the CPU keeps them.
        string? cpu = Off(tuning) ? null
            : tuning is { Length: > 0 } && tuning.Trim() is not "1" && !tuning.Trim().Equals("on", StringComparison.OrdinalIgnoreCase)
              && !tuning.Trim().Equals("true", StringComparison.OrdinalIgnoreCase) ? System.IO.Path.Combine(System.IO.Path.GetFullPath(tuning.Trim()), "cpu")
            : System.IO.Path.Combine(cacheFolder, "tuning", "cpu");
        yield return new Cache("cpu", cpu, cpu is not null && Directory.Exists(cpu) ? [.. Directory.GetFiles(cpu, "choices-*.txt").Order(StringComparer.Ordinal)] : [], ReadCpu);

        string? cuda = Off(tuning) ? null
            : tuning is { Length: > 0 } && tuning is not "1" && !string.Equals(tuning, "true", StringComparison.OrdinalIgnoreCase) ? tuning
            : System.IO.Path.Combine(cacheFolder, "tuning", "cuda");
        yield return new Cache("cuda", cuda, cuda is not null && Directory.Exists(cuda) ? [.. Directory.GetFiles(cuda, "*.txt").Order(StringComparer.Ordinal)] : [], ReadCuda);

        // Vulkan's file: IDRAK_VULKAN_TUNING_CACHE where set, else following IDRAK_TUNING_CACHE (a folder: vulkan-tuning.tsv in it).
        string? vulkanSetting = Environment.GetEnvironmentVariable("IDRAK_VULKAN_TUNING_CACHE");
        string? vulkan = !string.IsNullOrEmpty(vulkanSetting) ? (Off(vulkanSetting) ? null : vulkanSetting)
            : Off(tuning) ? null
            : cuda is not null && tuning is { Length: > 0 } && tuning is not "1" && !string.Equals(tuning, "true", StringComparison.OrdinalIgnoreCase)
                ? System.IO.Path.Combine(cuda, "vulkan-tuning.tsv")
            : System.IO.Path.Combine(cacheFolder, "vulkan", "tuning.tsv");
        yield return new Cache("vulkan", vulkan, vulkan is not null && File.Exists(vulkan) ? [vulkan] : [], ReadVulkan);

        // A cluster's (plan 23, C8): the calibrated profiles (a file per link, or IDRAK_CLUSTER_PROFILES_FILE) and the
        // measured chunk and bucket sizes (tuning.txt, or IDRAK_CLUSTER_TUNING_FILE).
        string? folder = Off(tuning) ? null : System.IO.Path.Combine(cacheFolder, "cluster");
        string? profiles = Environment.GetEnvironmentVariable("IDRAK_CLUSTER_PROFILES_FILE");
        string? sizes = Environment.GetEnvironmentVariable("IDRAK_CLUSTER_TUNING_FILE");
        var files = new List<string>();
        if (profiles is not null)
        {
            if (profiles.Length > 0 && File.Exists(profiles))
            {
                files.Add(profiles);
            }
        }
        else if (folder is not null && Directory.Exists(folder))
        {
            files.AddRange(Directory.GetFiles(folder, "link-*.txt").Order(StringComparer.Ordinal));
        }

        string? sizesFile = sizes is not null ? (sizes.Length > 0 ? sizes : null) : folder is null ? null : System.IO.Path.Combine(folder, "tuning.txt");
        if (sizesFile is not null && File.Exists(sizesFile))
        {
            files.Add(sizesFile);
        }

        yield return new Cache("cluster", folder ?? profiles ?? sizes, files, ReadCluster);
    }

    // A calibrated profiles' file (its links' fitted figures) or the measured sizes' file (each chunk and bucket chosen).
    private static IEnumerable<Entry> ReadCluster(string path)
    {
        string text = File.ReadAllText(path);
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        foreach (var link in ClusterCache.ParseProfiles(text))
        {
            yield return new Entry("calibrated links", link.Link, string.Create(inv,
                $"{link.BandwidthBytesPerSecond / (1 << 20):F1} MiB/s, latency {link.Latency.TotalMicroseconds:F1} us, residual {link.Residual * 1e6:F1} us, "
                + $"{link.Samples} transfers, {link.Calibrated:yyyy-MM-dd}{(link.AdapterBytesPerSecond > 0 ? $", one adapter shared at {link.AdapterBytesPerSecond / (1 << 20):F1} MiB/s" : "")}"));
        }

        foreach (var size in ClusterCache.ParseTuning(text))
        {
            yield return new Entry($"measured {size.Kind} sizes", size.Key, string.Create(inv, $"{size.Value} B ({size.Measured:yyyy-MM-dd}: {size.Detail})"));
        }
    }

    // The format's line, the machine's identity (the processor, threads, architecture, runtime and instruction sets), then
    // "key<TAB>value" per choice ("lanes Op 2^a x2^b paths" a width, "described ..." the described lane's variant; a key's
    // last word what its candidates were, "c", CpuCode's fingerprint of their code and their names), and after the value
    // the time it was measured.
    private static IEnumerable<Entry> ReadCpu(string path)
    {
        var lines = File.ReadAllLines(path);
        if (lines.Length < 2 || !lines[0].StartsWith("idrak-cpu-choices ", StringComparison.Ordinal))
        {
            yield break;
        }

        foreach (string line in lines.Skip(2))
        {
            int tab = line.IndexOf('\t', StringComparison.Ordinal);
            if (tab > 0)
            {
                int end = line.IndexOf('\t', tab + 1);
                yield return new Entry(lines[1], line[..tab], end < 0 ? line[(tab + 1)..] : line[(tab + 1)..end]);
            }
        }
    }

    // One section per identity, the most recently used first: a header (format, "device: …", "driver: …", "library: …"),
    // then "Op variant a b c d e f = value" per choice (a file of the older format: one section).
    private static IEnumerable<Entry> ReadCuda(string path)
    {
        var lines = File.ReadAllLines(path);
        string device = "?";
        for (int i = 0; i < lines.Length; i++)
        {
            if (lines[i].StartsWith("idrak-tuning ", StringComparison.Ordinal) && i + 3 < lines.Length && lines[i + 1].StartsWith("device: ", StringComparison.Ordinal)
                && lines[i + 2].StartsWith("driver: ", StringComparison.Ordinal) && lines[i + 3].StartsWith("library: ", StringComparison.Ordinal))
            {
                device = $"{lines[i + 1]["device: ".Length..]} (driver {lines[i + 2]["driver: ".Length..]}; library {lines[i + 3]["library: ".Length..]}; {lines[i]})";
                i += 3;
                continue;
            }

            int equals = lines[i].LastIndexOf(" = ", StringComparison.Ordinal);
            if (equals > 0)
            {
                yield return new Entry(device, lines[i][..equals].Trim(), lines[i][(equals + 3)..].Trim());
            }
        }
    }

    // "key<TAB>value<TAB>device name": runtime choices keyed "device/driver/version/[power/]name", kernel choices
    // "kernels/device/driver/version/[power/][g<generators' fingerprint>/]width/reductions/[matrix shape/]version/op variant a b c d e f".
    private static IEnumerable<Entry> ReadVulkan(string path)
    {
        foreach (string line in File.ReadLines(path))
        {
            var fields = line.Split('\t');
            if (fields.Length < 2)
            {
                continue;
            }

            string device = fields.Length > 2 && fields[2].Length > 0 ? fields[2] : "?";
            var parts = fields[0].Split('/');
            bool kernel = parts[0] == "kernels";
            // The device, driver and version, then the power source ("ac" or "battery") in files written since it was added.
            int skip = kernel ? 4 : 3;
            string power = parts.Length > skip && parts[skip] is "ac" or "battery" ? parts[skip++] : "";
            string choice = parts.Length > skip ? string.Join('/', parts.Skip(skip)) : fields[0];
            yield return new Entry(power.Length > 0 ? $"{device} (power: {power})" : device, (kernel ? "kernel " : "runtime ") + choice, fields[1]);
        }
    }
}
