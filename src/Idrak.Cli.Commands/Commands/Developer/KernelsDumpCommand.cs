// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Cuda;
using Idrak.Gpu.Hip;
using Idrak.Gpu.Vulkan;

namespace Idrak.Cli.Commands.Developer;

/// <summary>
/// <c>idrak kernels dump [ptx|spirv|gcn]</c>: writes the kernels the CUDA, Vulkan and HIP backends generate, for debugging: the CUDA
/// PTX (what the test runner's <c>--dump-ptx</c> writes), the Vulkan SPIR-V modules with their contracts (its
/// <c>--dump-spirv</c>) and HIP's GCN kernels (plan 35), each as written (virtual registers) and as Idrak's assembler
/// prints it for a target (physical registers, waits and wait states: text LLVM's llvm-mc reads). No device is needed: the
/// kernels are generated, not read from a device.
/// </summary>
internal sealed class KernelsDumpCommand : Command
{
    /// <summary>The kinds of kernels, in the order they are written.</summary>
    public static readonly string[] Kinds = ["ptx", "spirv", "gcn"];

    public override string Name => "kernels dump";

    public override string Summary => "Writes the generated GPU kernels (PTX, SPIR-V, GCN) for debugging";

    public override string Usage =>
        "[ptx|spirv|gcn] [-o DIR] [--target TARGET]\n\n" +
        "Writes the generated kernels to DIR (default ./kernels); without a kind, all three:\n" +
        "  ptx     the CUDA kernels: idrak.ptx (the default kernel shapes)\n" +
        "  spirv   the Vulkan kernels: spirv/NAME.spv and spirv/kernels.txt (bindings, push constants); the\n" +
        "          cooperative-matrix lanes in a common shape (a device builds them in the shape it reports)\n" +
        "  gcn     HIP's kernels: gcn/virtual/NAME.s as written (virtual registers) and gcn/TARGET/NAME.s as Idrak's\n" +
        "          assembler prints them for TARGET (physical registers, waits and wait states; llvm-mc reads it)\n\n" +
        "Options:\n" +
        "  -o, --out DIR       the folder to write to (default ./kernels)\n" +
        "  --target TARGET     gcn: the GCN target to print for, as a device reports it (default: hip:0's, else the\n" +
        "                      first processor a family handles)\n\n" +
        "Examples:\n" +
        "  idrak kernels dump\n" +
        "  idrak kernels dump spirv -o /tmp/spv && spirv-val /tmp/spv/spirv/add.spv\n" +
        "  idrak kernels dump gcn -o test-output/kernels";

    public override IReadOnlyCollection<string> ValueOptions => ["--out", "--target"];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = new Dictionary<string, string> { ["-o"] = "--out" };

    public override int Run(CommandContext context)
    {
        if (context.Positional.Count > 1)
        {
            throw new UsageException($"Unexpected argument '{context.Positional[1]}'; give one kind (ptx, spirv or gcn) or none for all.");
        }

        string[] kinds = context.Positional.Count == 0 ? Kinds : [context.Positional[0].ToLowerInvariant()];
        if (!Kinds.Contains(kinds[0]))
        {
            throw new UsageException($"Unknown kind '{context.Positional[0]}'; choose ptx, spirv or gcn.");
        }

        GcnIsaVersion? target = null;
        if (context.Option("--target") is { } named)
        {
            target = GcnIsaVersion.TryParse(named, out var parsed) && GcnTargets.TryFor(parsed, out _) ? parsed
                : throw new UsageException($"--target {named}: not a GCN target a family handles (families: {string.Join(", ", GcnTargets.All.Select(f => f.Family))}).");
        }

        string folder = Path.GetFullPath(context.Option("--out") ?? "kernels");
        Directory.CreateDirectory(folder);
        var files = new List<(string Kind, string Path, long Bytes)>();
        foreach (string kind in kinds)
        {
            int before = files.Count;
            switch (kind)
            {
                case "ptx":
                    files.Add((kind, WriteText(Path.Combine(folder, "idrak.ptx"), PtxKernels.Source), 0));
                    break;
                case "gcn":
                    files.AddRange(DumpGcn(Path.Combine(folder, "gcn"), target ?? GcnKernels.DefaultTarget()).Select(p => (kind, p, 0L)));
                    break;
                default:
                    files.AddRange(DumpSpirv(Path.Combine(folder, "spirv")).Select(p => (kind, p, 0L)));
                    break;
            }

            for (int i = before; i < files.Count; i++)
            {
                files[i] = files[i] with { Bytes = new FileInfo(files[i].Path).Length };
            }

            var mine = files.Skip(before).ToList();
            string where = kind == "gcn" ? Path.Combine(folder, "gcn") : Path.GetDirectoryName(mine[0].Path)!;
            context.Write(string.Create(CultureInfo.InvariantCulture, $"{kind,-6} {mine.Count,4} files  {mine.Sum(f => f.Bytes),12:N0} bytes  {where}"));
        }

        foreach (var file in files)
        {
            context.Detail(string.Create(CultureInfo.InvariantCulture, $"  {Path.GetRelativePath(folder, file.Path)}  {file.Bytes:N0} bytes"));
        }

        context.WriteJson(new JsonObject
        {
            ["folder"] = folder,
            ["files"] = new JsonArray([.. files.Select(f => (JsonNode)new JsonObject { ["kind"] = f.Kind, ["path"] = f.Path, ["bytes"] = f.Bytes })]),
        });
        return ExitCodes.Ok;
    }

    // HIP's kernels: each as written (virtual registers, the same for every target) and as printed for the target.
    private static IEnumerable<string> DumpGcn(string folder, GcnIsaVersion target)
    {
        string written = Path.Combine(folder, "virtual"), printed = Path.Combine(folder, target.Processor);
        Directory.CreateDirectory(written);
        Directory.CreateDirectory(printed);
        var paths = new List<string>();
        foreach (var (name, text, physical) in GcnKernels.Dump(target))
        {
            paths.Add(WriteText(Path.Combine(written, name + ".s"), text));
            paths.Add(WriteText(Path.Combine(printed, name + ".s"), $"; {name} for {target}, printed by Idrak's GCN assembler\n{physical}"));
        }

        return paths;
    }

    // The test runner's --dump-spirv: every kernel at its default width, the float32 product on cooperative_matrix2 at 64
    // invocations and the float16 key/value cache's kernels.
    private static IEnumerable<string> DumpSpirv(string folder)
    {
        Directory.CreateDirectory(folder);
        var lines = new List<string>();
        var paths = new List<string>();
        foreach (var spec in VulkanKernels.All.OrderBy(spec => spec.Name, StringComparer.Ordinal))
        {
            var kernel = spec.Built(VulkanKernels.MaxWidth, 0);
            paths.Add(WriteWords(Path.Combine(folder, spec.Name + ".spv"), kernel.Words));
            lines.Add(kernel.ToString());
        }

        var coop = VulkanKernels.Coop(new VulkanKernels.CoopSpec(64));
        paths.Add(WriteWords(Path.Combine(folder, coop.Name + ".spv"), coop.Words));
        lines.Add(coop.ToString());

        // The float16 key/value cache's kernels, each form at the widest width, and its cooperative lane in the common
        // 16 × 16 × 16 shape at each head-size class, the float32 cache's cooperative_matrix2 prompt lane at 64
        // invocations, and the float16 cache's cooperative_matrix2 lane at 128.
        for (int form = 0; form < VulkanKernels.HalfForms; form++)
        {
            var half = VulkanKernels.Half((VulkanKernels.HalfForm)form, VulkanKernels.MaxWidth);
            paths.Add(WriteWords(Path.Combine(folder, half.Name + ".spv"), half.Words));
            lines.Add(half.ToString());
        }

        foreach (int dim in VulkanKernels.HalfCoopDims)
        {
            var half = VulkanKernels.HalfCoop(new VulkanKernels.CoopShape(16, 16, 16), dim, 128);
            paths.Add(WriteWords(Path.Combine(folder, half.Name + ".spv"), half.Words));
            lines.Add(half.ToString());
        }

        foreach (int dim in VulkanKernels.FloatCoopDims)
        {
            var half = VulkanKernels.FloatCoop(dim, 64);
            paths.Add(WriteWords(Path.Combine(folder, half.Name + ".spv"), half.Words));
            lines.Add(half.ToString());
        }

        foreach (int dim in VulkanKernels.HalfCoopDims)
        {
            var half = VulkanKernels.HalfCoop2(dim, 128);
            paths.Add(WriteWords(Path.Combine(folder, half.Name + ".spv"), half.Words));
            lines.Add(half.ToString());
        }

        // Kernels a backend holds as its own objects (made from their generators, never looked up by name), at a width of
        // 256 (the heads' team lane: four teams of 32).
        foreach (var held in new[] { VulkanKernels.NormRopeHeadsTeams(256, 32), VulkanKernels.ConvertValues(256), VulkanKernels.StridedCopy(256) })
        {
            paths.Add(WriteWords(Path.Combine(folder, held.Name + ".spv"), held.Words));
            lines.Add(held.ToString());
        }

        string contracts = Path.Combine(folder, "kernels.txt");
        File.WriteAllLines(contracts, lines);
        paths.Add(contracts);
        return paths;
    }

    private static string WriteWords(string path, uint[] words)
    {
        var bytes = new byte[words.Length * 4];
        Buffer.BlockCopy(words, 0, bytes, 0, bytes.Length);                  // little-endian words, as spirv-val reads them
        File.WriteAllBytes(path, bytes);
        return path;
    }

    private static string WriteText(string path, string text)
    {
        File.WriteAllText(path, text);
        return path;
    }
}
