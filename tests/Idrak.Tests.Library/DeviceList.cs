// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Diagnostics;
using Idrak.Gpu.Vulkan;

// --list-devices: every device of the kinds the runner walks (the CPU, each CUDA, Vulkan and HIP device, the test kinds),
// as DeviceListing describes them, whether a plain test run includes it, each kind that found none with why, and how to
// run the tests on one of them.
internal abstract partial class Tests
{
    /// <summary>The devices a plain run tests: every listed device of <paramref name="kinds"/>, in their order (the CPU first).</summary>
    internal static List<Device> ListedDevices(IEnumerable<IDeviceKind> kinds) => [.. kinds.SelectMany(k => k.Devices).Where(d => d.Found.Listed)];

    internal static int ListDevices(IReadOnlyList<IDeviceKind> kinds)
    {
        var rows = new List<(string Device, string Kind, string Name, string Tested, string Note)>();
        foreach (var d in DeviceListing.All(kinds))
        {
            rows.Add((d.Device, d.Backend, d.Error is null ? d.Name : $"cannot start: {d.Error}", d.Listed ? "yes" : "by name", d.IsDefault ? "default device" : d.Note ?? ""));
        }

        foreach (var b in DeviceListing.Backends(kinds).Where(b => b.Count == 0))
        {
            rows.Add(($"{b.Kind}:-", b.Display, $"none found: {b.UnavailableReason}", "-", ""));
        }

        string[] header = ["Device", "Backend", "Name", "In a plain run", "Note"];
        int[] widths =
        [
            Math.Max(header[0].Length, rows.Max(r => r.Device.Length)),
            Math.Max(header[1].Length, rows.Max(r => r.Kind.Length)),
            Math.Max(header[2].Length, rows.Max(r => r.Name.Length)),
            header[3].Length,
            Math.Max(header[4].Length, rows.Max(r => r.Note.Length)),
        ];
        string Line(string a, string b, string c, string d, string e) =>
            $"| {a.PadRight(widths[0])} | {b.PadRight(widths[1])} | {c.PadRight(widths[2])} | {d.PadRight(widths[3])} | {e.PadRight(widths[4])} |";
        string rule = "|" + string.Join("|", widths.Select(w => new string('-', w + 2))) + "|";

        Console.WriteLine(Line(header[0], header[1], header[2], header[3], header[4]));
        Console.WriteLine(rule);
        foreach (var r in rows)
        {
            Console.WriteLine(Line(r.Device, r.Kind, r.Name, r.Tested, r.Note));
        }

        // The example: a Vulkan device in plain runs (the newest backend), else any CUDA, Vulkan or HIP device, else the CPU.
        var runnable = rows.Where(r => !r.Device.EndsWith(":-", StringComparison.Ordinal) && !r.Name.StartsWith("cannot", StringComparison.Ordinal)).ToList();
        string example = runnable.FirstOrDefault(r => r.Device.StartsWith("vulkan", StringComparison.Ordinal) && r.Tested == "yes").Device
                         ?? runnable.FirstOrDefault(r => r.Device.StartsWith("vulkan", StringComparison.Ordinal) || r.Device.StartsWith("cuda", StringComparison.Ordinal)).Device
                         ?? "cpu";
        bool windows = OperatingSystem.IsWindows();
        if (VulkanBackend.DeviceCount > 1)
        {
            // The loader's order changes between processes (laptops with two cards); the numbering does not.
            Console.WriteLine();
            Console.WriteLine("Vulkan devices are numbered by what they report: discrete GPUs, then integrated, virtual, CPU and other,");
            Console.WriteLine("each kind by deviceUUID, so vulkan:N names the same GPU in every run (not the loader's order).");
        }

        Console.WriteLine();
        Console.WriteLine("A plain run tests every device marked \"yes\":");
        Console.WriteLine("  dotnet run -c Release --project tests/Idrak.Tests");
        Console.WriteLine($"Only some devices (any of the names above, comma-separated), e.g. {example}:");
        Console.WriteLine(windows
            ? $"  $env:IDRAK_DEVICES=\"{example}\"; dotnet run -c Release --project tests/Idrak.Tests; Remove-Item Env:IDRAK_DEVICES"
            : $"  IDRAK_DEVICES={example} dotnet run -c Release --project tests/Idrak.Tests");
        if (example != "cpu")                                                    // two devices only when there is a second one
        {
            Console.WriteLine(windows
                ? $"  $env:IDRAK_DEVICES=\"cpu,{example}\"; dotnet run -c Release --project tests/Idrak.Tests; Remove-Item Env:IDRAK_DEVICES"
                : $"  IDRAK_DEVICES=cpu,{example} dotnet run -c Release --project tests/Idrak.Tests");
        }

        Console.WriteLine("Only some tests: add IDRAK_FILTER=<text in the test names> the same way.");
        return 0;
    }

    // The device's name; starting its backend can fail on a broken driver, which the listing reports instead.
    internal static string Describe(Device device)
    {
        try
        {
            return device.Name;
        }
        catch (Exception e)
        {
            return $"cannot start: {e.Message}";
        }
    }
}
