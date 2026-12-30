// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Idrak.Gpu.Abstractions;

namespace Idrak.Gpu.Hip;

/// <summary>How the stored types' kernels are chosen; null leaves a choice to the type, the shape and the device.</summary>
internal sealed record GcnStoredSettings
{
    /// <summary>Values decoded at a time, at most (a power of two).</summary>
    public int? Lanes { get; init; }

    /// <summary>The sum's length a tiled product decodes into local memory at a time (a power of two, 16 to 128).</summary>
    public int? Depth { get; init; }

    /// <summary>The most rows a product decodes for as it multiplies; more go through tiles.</summary>
    public int? FewRows { get; init; }

    /// <summary>Whether words are read from and written to any byte; off, every access keeps the alignment the type's blocks give it.</summary>
    public bool Unaligned { get; init; } = true;

    /// <summary>The operations of the longest encoder a cache is written with straight; a longer one is written as loops.</summary>
    public int? Straight { get; init; }
}

/// <summary>The addresses and sizes of a stored matrix: n rows of k values.</summary>
internal readonly record struct GcnStoredMatrix(ElementType Type, ulong Weight, ulong Scales, ulong Zeros, int Rows, int Values, StoredScales Layout);

/// <summary>
/// The kernels over stored types on one device: for each operation it picks how many values are decoded at a time, writes
/// the kernel around the type's program (<see cref="GcnKernels"/>'s stored kernels) and launches it. A kernel is made
/// once for a program's <see cref="BlockProgram.Signature"/> and its shape choices, whatever the type's name, and kept with
/// the host. The values at a time follow from the program (the instructions a value costs), from what the row's length,
/// the scales and the sum's order allow, and from the device's registers: a program too long for them is written again
/// for half as many.
/// </summary>
internal sealed class GcnStoredKernels(IGcnStoredHost host, GcnStoredSettings settings)
{
    // Instructions a decoding step costs beside its values (the loop, the addresses), in the choice of the lanes.
    private const int StepCost = 12;

    // How much more than the best a value may cost before more lanes are taken for it.
    private const double NearlyBest = 1.1;

    // A first-level cache's line on every family, and what reading a byte of one costs beside a lane's instructions: devices
    // of every size do 10 to 25 of them in the time their memory gives a byte.
    private const int LineBytes = 64;
    private const double ByteCost = 16;

    // A product's choice (ProductLanes) for a walk that reads each block of the type once: this and its lanes.
    private const int OnceChoice = 256;

    /// <summary>The rows a few-row block may take.</summary>
    internal const int MostFewRows = GcnKernels.GemvRows;

    // Values of an encoder's block above which its inputs are read again rather than held (a quarter and more of the registers).
    private const int MostHeldValues = 96;

    // The fewest threads of a block that writes with values in local memory: 4 have 16 KB each of a block's 64.
    private const int FewestThreads = 4;

    // An encoder is written as loops where they come to its operations divided by this at most. Straight code is fetched from
    // memory a line at a time, once a wave; loops run half as many instructions again where their bodies are short (counting
    // passes, putting values into local memory and taking them out), and a tenth more where they are long.
    private const int LoopsWorth = 3;

    // The operations below which an encoder's loops are not looked for: its code is a few lines whatever is saved.
    private const int LeastLooped = 512;

    // The bytes a lane's 32-bit offsets reach.
    private const long MostReach = uint.MaxValue;

    private enum Use : byte
    {
        Rows,
        ExpertRows,
        Tiles,
        ExpertTiles,
        Transposed,
        Expand,
        Gather,
        Rowwise,
        Attention,
    }

    // What a kernel of one type depends on: the most lanes the shape allows and the kernel's own choices.
    // (`Exact`: that step, a device timing it against others; `Whole`: WholeBlocks of its rows).
    private readonly record struct Shape(Use Use, int MostLanes, int A = 0, int B = 0, bool Scales = false, bool Zeros = false, bool ColumnScales = false, Step? Exact = null, int Whole = -1);

    // The values a kernel decodes at a time, and whether its walk along the rows reads a block's bytes once for all its steps
    // (GcnKernels.ReadOnce) rather than at each of them.
    private readonly record struct Step(int Lanes, bool Once)
    {
        public static Step Of(int choice) => new(choice & ~OnceChoice, (choice & OnceChoice) != 0);

        public int Choice => Lanes | (Once ? OnceChoice : 0);
    }

    /// <summary>A kernel ready to launch: its lanes, the values its program's block holds, its tables' addresses and a block's threads.</summary>
    internal sealed record Ready(object Kernel, int Lanes, int BlockValues, ulong Tables, ulong MoreTables = 0, int Threads = GcnKernels.StoredWave);

    private sealed class Chosen
    {
        // Null: no kernel of the shape fits the device's registers.
        public ConcurrentDictionary<Shape, Ready?> ByShape { get; } = new();

        public BlockProgram?[] Programs { get; } = new BlockProgram?[31];

        /// <summary>What names the type's decoding: its programs' signatures and the settings.</summary>
        public string? Decoding { get; set; }

        /// <summary>Whether every operation over the type has a kernel that fits (null: not asked yet).</summary>
        public bool? Supported { get; set; }

        /// <summary>What writes the type's values into a cache: for rows of whole blocks, and for others.</summary>
        public Writer?[] Writers { get; } = new Writer?[2];

        // The lanes a device times for a product, by the rows a block takes (0: tiles), the most lanes and the whole blocks.
        public ConcurrentDictionary<(int Rows, int Most, int Whole), (int[] Candidates, int Default)> Lanes { get; } = new();
    }

    // The kernel of an encoder (null: none fits). A type's encoder is another program once its writing is searched harder or by
    // another method (BlockWriters), with a kernel of its own.
    private sealed record Writer(BlockProgram Encoder, Ready? Ready);

    private readonly ConditionalWeakTable<ElementType, Chosen> _types = new();
    private readonly Dictionary<string, object?> _kernels = new(StringComparer.Ordinal);
    private readonly Dictionary<string, char> _refused = new(StringComparer.Ordinal);
    private readonly Dictionary<string, ulong> _tables = new(StringComparer.Ordinal);
    private readonly Lock _gate = new();

    /// <summary>Kernels written and loaded so far.</summary>
    internal int KernelCount
    {
        get
        {
            lock (_gate)
            {
                return _kernels.Count;
            }
        }
    }

    // The largest power of two that divides every one of the lengths (0: no bound).
    private static int Divides(params ReadOnlySpan<int> lengths)
    {
        int bits = 1 << 30;
        foreach (int length in lengths)
        {
            bits |= length;
        }

        return bits & -bits;
    }

    // The most values a step may take: whole steps in a row, and one scale a step.
    private static int MostLanes(in GcnStoredMatrix w, int most, int slice = 0) =>
        Math.Min(most, Divides(w.Values, slice, HasColumnScales(w) ? w.Layout.BlockColumns : 0));

    private static bool HasColumnScales(in GcnStoredMatrix w) => w.Scales != 0 && w.Layout.BlockColumns < w.Values;

    // The lanes (a bit for each power of two) whose program takes rows of `values` in whole blocks. A widened decoder always
    // does where the lanes divide the row; a type's own lane decoder may join more of the type's blocks than a row ends on
    // (its plain decoder widened is taken there).
    private int WholeBlocks(ElementType type, int values)
    {
        if (type.LaneDecoder is null)
        {
            return -1;
        }

        var chosen = _types.GetOrCreateValue(type);
        int whole = 0;
        for (int lanes = 1; lanes <= GcnKernels.StoredWave; lanes *= 2)
        {
            whole |= ProgramOf(type, chosen, lanes) is { } program && values % program.BlockValues == 0 ? lanes : 0;
        }

        return whole;
    }

    // The type's program decoding `lanes` values at a time (a divisor of the row) whose blocks a row is whole ones of
    // (`whole`: WholeBlocks), or null.
    private BlockProgram? ProgramOf(ElementType type, Chosen chosen, int lanes, int whole) =>
        (whole & lanes) != 0 ? ProgramOf(type, chosen, lanes) : type.Decoder is { } plain && plain.CanWiden(lanes) ? plain.Widen(lanes) : null;

    private BlockProgram? ProgramOf(ElementType type, Chosen chosen, int lanes)
    {
        ref var program = ref chosen.Programs[BitOperations.Log2((uint)lanes)];
        program ??= type.DecoderFor(lanes);
        return program is { } made && made.Lanes == lanes ? made : null;
    }

    // Whether the use walks along the stored rows, a lane a row: its lanes read their blocks' bytes straight from memory.
    private static bool Walks(Use use) => use is Use.Rows or Use.ExpertRows or Use.Expand or Use.Attention;

    // The times a use's kernel writes the program for one place in the block: 0 where each lane decodes at a place of its own.
    private int Copies(Use use, int lanes) => use switch
    {
        Use.Tiles or Use.ExpertTiles => GcnKernels.TileSteps(TileDepth(), lanes),
        Use.Transposed => GcnKernels.TransposedSteps(TileDepth(), lanes),
        _ => Walks(use) ? 1 : 0,
    };

    // The instructions of a step: those written for each place in the block, on average; or the program's, and where it finds
    // the block of each value from the place, one more for each address it reads from (the lane's offset is added to it).
    private static double StepsOf(BlockProgram program, int copies)
    {
        if (GcnKernels.WrittenOut(program, copies) is { } places)
        {
            return places.Average(p => p.Instructions.Length);
        }

        int instructions = program.Instructions.Length;
        if (program.JoinedBlocks > 1 && program.BlockValues > program.Lanes)
        {
            var addresses = new HashSet<int>();
            foreach (var x in program.Instructions)
            {
                instructions += x.Op == BlockOp.Load && program.Instructions[x.A].Op != BlockOp.Constant && addresses.Add(x.A) ? 1 : 0;
            }
        }

        return instructions;
    }

    // The bytes of cache lines a walk reads for a value, a line counted again at every step that reads it: a wave's lanes are
    // each in a row of their own, and their lines leave the first level before the next step.
    private static double LinesOf(BlockProgram program, bool once)
    {
        // Blocks start at the multiples of their bytes: the lines of a run of them, over each part of a line it may start at.
        int apart = Math.Min(LineBytes, program.BlockBytes & -program.BlockBytes);
        double Lines(int first, int bytes, int apart)
        {
            int lines = 0, starts = LineBytes / apart;
            for (int s = 0; s < starts; s++)
            {
                int at = (first + s * apart) % LineBytes;
                lines += (at + bytes - 1) / LineBytes + 1;
            }

            return (double)lines / starts;
        }

        if (once || program.BlockValues == program.Lanes)
        {
            return LineBytes * Lines(0, program.BlockBytes, apart) / program.BlockValues;
        }

        // The lines of a step's loads, those at one address of the program's together: a constant one, or one that follows
        // from the place in the block (a register, which may be any).
        double Read(BlockProgram step, bool constant)
        {
            var loads = new List<(int Address, int First, int End)>();
            foreach (var x in step.Instructions)
            {
                if (x.Op == BlockOp.Load && step.Instructions[x.A].Op == BlockOp.Constant == constant)
                {
                    int at = step.Instructions[x.B].Value + (constant ? step.Instructions[x.A].Value : 0);
                    loads.Add((constant ? 0 : x.A, at, at + x.Value));
                }
            }

            double lines = 0;
            foreach (var address in loads.GroupBy(l => l.Address))
            {
                // Loads less than a line apart are one run.
                var (first, end) = (int.MinValue, int.MinValue);
                foreach (var (_, start, last) in address.OrderBy(l => l.First))
                {
                    if (first != int.MinValue && start >= end + LineBytes)
                    {
                        lines += Lines(first, end - first, constant ? apart : 1);
                        first = int.MinValue;
                    }

                    (first, end) = first == int.MinValue ? (start, last) : (first, Math.Max(end, last));
                }

                lines += Lines(Math.Max(0, first), end - first, constant ? apart : 1);
            }

            return LineBytes * lines;
        }

        return GcnKernels.WrittenOut(program, 1) is { } places
            ? places.Average(p => Read(p, constant: true)) / program.Lanes
            : Read(program, constant: false) / program.Lanes + Read(program, constant: true) / program.BlockValues;
    }

    // What a value costs a kernel of the use, in a lane's instructions.
    private double CostOf(BlockProgram program, Use use, bool once, double perValue)
    {
        double steps = once ? GcnKernels.ReadOnce(program)!.Average(p => p.Instructions.Length) : StepsOf(program, Copies(use, program.Lanes));
        return (steps + StepCost) / program.Lanes + perValue + (Walks(use) ? ByteCost * LinesOf(program, once) : 0);
    }

    // Steps to try, the best first: the fewest lanes whose values cost nearly the least, then half as many each time. A walk
    // that reads each block once does so at the most lanes alone: what it writes and reads hardly follows from them.
    private List<Step> StepsFor(ElementType type, Chosen chosen, Use use, int most, double perValue, int whole, Step? exact = null)
    {
        most = Math.Min(most, settings.Lanes is { } forced ? 1 << BitOperations.Log2((uint)Math.Max(1, forced)) : int.MaxValue);
        var costs = new List<(Step Step, double Cost)>();
        BlockProgram? widest = null;
        for (int lanes = 1; lanes <= most; lanes *= 2)
        {
            if (ProgramOf(type, chosen, lanes, whole) is { } program)
            {
                costs.Add((new(lanes, false), CostOf(program, use, once: false, perValue)));
                widest = program;
            }
        }

        if (Walks(use) && GcnKernels.ReadOnce(widest!) is not null)
        {
            costs.Add((new(widest!.Lanes, true), CostOf(widest, use, once: true, perValue)));
        }

        // The step asked for (else the most lanes), the cheaper of the most lanes' where a setting gives them, or the best.
        double least = costs.Where(c => settings.Lanes is null || c.Step.Lanes == widest!.Lanes).Min(c => c.Cost);
        int first = exact is { } asked ? costs.FindIndex(c => c.Step == asked)
            : settings.Lanes is not null ? costs.FindIndex(c => c.Step.Lanes == widest!.Lanes && c.Cost <= least)
            : costs.FindIndex(c => c.Cost <= NearlyBest * least);
        return [.. costs.Take(first < 0 ? costs.Count : first + 1).Reverse().Select(c => c.Step)];
    }

    private bool Known(ElementType type, in Shape shape, out Ready? ready) => _types.GetOrCreateValue(type).ByShape.TryGetValue(shape, out ready);

    // The kernel of a type for a shape, written with the first lanes whose registers fit; null when not even one value at
    // a time does (the host's fallback takes the operation, and says so).
    private Ready? Pick(ElementType type, Shape shape, double perValue, Func<GcnKernels.StoredForm, string, IEnumerable<(string Key, Func<GcnKernelSource> Write)>> forms,
        IReadOnlyList<BlockTable>? more = null)
    {
        lock (_gate)
        {
            var chosen = _types.GetOrCreateValue(type);
            if (chosen.ByShape.TryGetValue(shape, out var ready))
            {
                return ready;
            }

            // What an earlier start picked: its step and which of the step's forms.
            string asked = Text($"pick|{Decoding(type, chosen)}|{shape.Use}|{shape.MostLanes}|{shape.A}|{shape.B}|{shape.Scales}|{shape.Zeros}|{shape.ColumnScales}|{shape.Exact?.Choice}|{shape.Whole}");
            if (host.Recall(asked) is { } answer)
            {
                if (answer == NoKernel)
                {
                    return chosen.ByShape[shape] = null;
                }

                if (Numbers(answer) is [var choice, var picked] && FormOf(Step.Of(choice)) is { } again)
                {
                    var (key, write) = forms(again, FormKey(again)).ElementAtOrDefault(picked);
                    if (key is not null && Kernel(key, write, out _) is { } same)
                    {
                        return chosen.ByShape[shape] = ReadyOf(same, again);
                    }
                }
            }

            foreach (var step in StepsFor(type, chosen, shape.Use, shape.MostLanes, perValue, shape.Whole, shape.Exact))
            {
                var form = FormOf(step)!;
                int which = 0;
                foreach (var (key, write) in forms(form, FormKey(form)))
                {
                    if (Kernel(key, write, out char exhausted) is { } kernel)
                    {
                        host.Remember(asked, Text($"{step.Choice} {which}"));
                        return chosen.ByShape[shape] = ReadyOf(kernel, form);
                    }

                    if (exhausted is 'v' or 'c')
                    {
                        break;                                                  // fewer lanes; the other forms save scalar registers
                    }

                    which++;
                }
            }

            host.Remember(asked, NoKernel);
            return chosen.ByShape[shape] = null;

            GcnKernels.StoredForm? FormOf(Step step) => Within(step, shape.MostLanes) && ProgramOf(type, chosen, step.Lanes, shape.Whole) is { } program
                ? new(program, settings.Unaligned, shape.Scales, shape.Zeros, shape.ColumnScales, step.Once) : null;

            Ready ReadyOf(object kernel, GcnKernels.StoredForm form) =>
                new(kernel, form.Program.Lanes, form.Program.BlockValues, Tables(form.Program.Tables), more is null ? 0 : Tables(more));
        }
    }

    // Whether a kept step is one the shape allows: a program is never widened past it.
    private static bool Within(Step step, int most) => BitOperations.IsPow2(step.Lanes) && step.Lanes <= most;

    // An answer kept for a shape no kernel of which fits.
    private const string NoKernel = "none";

    // The numbers of a kept answer; none when it is something else.
    private static int[] Numbers(string answer)
    {
        string[] parts = answer.Split(' ');
        var numbers = new int[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if (!int.TryParse(parts[i], NumberStyles.None, CultureInfo.InvariantCulture, out numbers[i]))
            {
                return [];
            }
        }

        return numbers;
    }

    // What every kept answer about the type's decoding follows from, beside the shape: its programs, never its name, and the
    // settings and local memory the kernels are chosen by.
    private string Decoding(ElementType type, Chosen chosen) =>
        chosen.Decoding ??= Text($"{type.Decoder!.Signature}|{type.LaneDecoder?.Signature}|{settings.Lanes}|{settings.Depth}|{settings.FewRows}|{settings.Unaligned}|{host.LocalMemory}");

    // The kernel kept under `key`, written and loaded once; null (and what ran out) when it does not fit.
    private object? Kernel(string key, Func<GcnKernelSource> write, out char exhausted)
    {
        if (_refused.TryGetValue(key, out exhausted))
        {
            return null;
        }

        if (_kernels.TryGetValue(key, out object? kernel))
        {
            return kernel;
        }

        // An earlier start's: its code object by the key, without the text, or what it ran out of.
        const string Refused = "refused ";
        string asked = Text($"kernel|{key}|{settings.Unaligned}|{host.LocalMemory}");
        string? answer = host.Recall(asked);
        if (answer is not null && answer.StartsWith(Refused, StringComparison.Ordinal) && answer.Length == Refused.Length + 1)
        {
            _refused[key] = exhausted = answer[^1];
            return null;
        }

        kernel = answer is null ? null : host.LoadKept(answer);
        if (kernel is null)
        {
            kernel = host.Load(write(), out exhausted, out string? kept);
            if (kernel is null)
            {
                _refused[key] = exhausted;
                host.Remember(asked, Refused + exhausted);
                return null;
            }

            if (kept is not null)
            {
                host.Remember(asked, kept);
            }
        }

        _kernels[key] = kernel;
        return kernel;
    }

    // The address of a program's tables, one after another; equal ones are kept once.
    private ulong Tables(IReadOnlyList<BlockTable> tables)
    {
        if (tables.Count == 0)
        {
            return 0;
        }

        int[] words = GcnBlockEmitter.TableWords(tables);
        string key = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(words.AsSpan())));
        if (!_tables.TryGetValue(key, out ulong address))
        {
            _tables[key] = address = host.Keep(words);
        }

        return address;
    }

    private static string Text(FormattableString text) => text.ToString(CultureInfo.InvariantCulture);

    private static string FormKey(GcnKernels.StoredForm form) =>
        Text($"{form.Program.Signature}|{(form.Scales ? "s" : "")}{(form.Zeros ? "z" : "")}{(form.ColumnScales ? "c" : "")}{(form.WholeBlocks ? "o" : "")}");

    private Shape ShapeOf(Use use, in GcnStoredMatrix w, int lanes, int a = 0, int b = 0) =>
        new(use, lanes, a, b, w.Scales != 0, w.Zeros != 0, HasColumnScales(w), Whole: WholeBlocks(w.Type, w.Values));

    // Whether the kernels' 32-bit offsets reach a wave's part of the matrix, and its scales.
    private static bool Reaches(in GcnStoredMatrix w, long rows)
    {
        long scales = w.Layout.HasScales && w.Rows > 0 ? (long)((w.Rows - 1) / w.Layout.BlockRows + 1) * w.Layout.ScaleColumns : 0;
        return w.Values > 0 && w.Values < 1 << 30 && rows * w.Type.ByteCount(w.Values) <= MostReach && 4 * scales <= MostReach;
    }

    private static ulong U(long value) => (uint)value;

    private static int Blocks(long items, int per) => checked((int)((items + per - 1) / per));

    private bool Fits(long blocksX, long blocksY) => blocksX <= host.MostBlocks.X && blocksY <= host.MostBlocks.Y;

    // ---- What a type may ask for -------------------------------------------------------------------------------------

    /// <summary>
    /// Whether every operation over the type has a kernel that fits the device's registers (and a branch's reach), if need be one
    /// value at a time (and for an encoder, its values read again as they are used): asked before values of the type are kept as
    /// stored. Worked out once a type, by writing the kernels that hold the most (the most rows a block, scales and zero points
    /// that change along a row) and assembling them, the shortest first and by itself; nothing is loaded. The answer is kept
    /// for later starts.
    /// </summary>
    internal bool Supports(ElementType type)
    {
        if (type.Decoder is null)
        {
            return false;
        }

        var chosen = _types.GetOrCreateValue(type);
        lock (chosen)
        {
            if (chosen.Supported is { } known)
            {
                return known;
            }

            _ = type.DecoderFor(1);                                             // a type whose programs do not describe its blocks is refused here
            string asked = Text($"supports|{Decoding(type, chosen)}|{type.Encoder?.Signature}|{settings.Straight}");
            if (host.Recall(asked) is { } answer and ("yes" or "no"))
            {
                chosen.Supported = answer == "yes";
                return answer == "yes";
            }

            bool fits = Forms(type).First().Any(write => host.Fits(write())) && Forms(type).Skip(1).AsParallel().All(forms => forms.Any(write => host.Fits(write())));
            host.Remember(asked, fits ? "yes" : "no");
            chosen.Supported = fits;
            return fits;
        }
    }

    // The kernel of each operation over the type that holds the least, or several, the last holding less than those before it.
    private IEnumerable<IEnumerable<Func<GcnKernelSource>>> Forms(ElementType type)
    {
        var one = type.DecoderFor(1)!;
        var form = new GcnKernels.StoredForm(one, settings.Unaligned, Scales: true, Zeros: true, ColumnScales: true);
        int depth = TileDepth();
        yield return [() => GcnKernels.StoredExpand(form)];
        yield return [() => GcnKernels.StoredRowsProduct(form, MostFewRows, slices: 4, inputs: 1, experts: false)];
        yield return [() => GcnKernels.StoredRowsProduct(form, MostFewRows, slices: 1, inputs: 1, experts: true)];
        yield return [() => GcnKernels.StoredTiles(form, depth, GcnKernels.StoredTile.Product)];
        yield return [() => GcnKernels.StoredTiles(form, depth, GcnKernels.StoredTile.Experts)];
        yield return [() => GcnKernels.StoredTiles(form, depth, GcnKernels.StoredTile.Transposed)];
        yield return [() => GcnKernels.StoredGather(form, indexed: true, ragged: true)];
        if (type.Encoder is { } encoder)
        {
            yield return Writes(new(WholeBytes(encoder), Ragged: true, settings.Unaligned)).Where(w => w.Held != GcnKernels.StoredHeld.All).Select(w => w.Write);
            yield return [() => GcnKernels.StoredAttentionRows(new(one, one, settings.Unaligned))];
        }
    }

    // The kernels that may write a block of the encoder: as loops where that is much shorter, then straight, the ones that hold
    // the most in registers first.
    private IEnumerable<(GcnKernels.StoredHeld Held, int Threads, Func<GcnKernelSource> Write)> Writes(GcnKernels.StoredWriteForm form)
    {
        if (LoopThreads(form, out var plan) is > 0 and var looped)
        {
            yield return (GcnKernels.StoredHeld.Loops, looped, () => GcnKernels.StoredWriteLoops(form, plan ?? GcnKernels.LoopsOf(form.Encoder)!, looped));
        }

        if (form.Encoder.BlockValues <= MostHeldValues)
        {
            yield return (GcnKernels.StoredHeld.All, GcnKernels.StoredWave, () => GcnKernels.StoredWrite(form, GcnKernels.StoredHeld.All));
        }

        yield return (GcnKernels.StoredHeld.Again, GcnKernels.StoredWave, () => GcnKernels.StoredWrite(form, GcnKernels.StoredHeld.Again));
        for (int threads = GcnKernels.StoredWave; threads >= FewestThreads; threads /= 4)
        {
            int block = threads;
            yield return (GcnKernels.StoredHeld.Local, block, () => GcnKernels.StoredWrite(form, GcnKernels.StoredHeld.Local, block, host.LocalMemory));
        }
    }

    // The threads of a block that writes the encoder as loops, as many as local memory holds the values of; 0: it is written
    // straight. `plan`: the loops, when they had to be looked for.
    private int LoopThreads(GcnKernels.StoredWriteForm form, out GcnLoopPlan? plan)
    {
        plan = null;
        var encoder = form.Encoder;
        int steps = encoder.Instructions.Length;
        if (encoder.JoinedBlocks > 1 || (settings.Straight is { } most ? steps <= most : steps < LeastLooped))
        {
            return 0;
        }

        string asked = Text($"loops|{encoder.Signature}|{settings.Straight}|{host.LocalMemory}");
        if (host.Recall(asked) is { } answer && Numbers(answer) is [var kept] && (kept == 0 || (BitOperations.IsPow2(kept) && kept is >= FewestThreads and <= GcnKernels.StoredWave)))
        {
            return kept;
        }

        plan = GcnKernels.LoopsOf(encoder);
        int threads = plan is null || (settings.Straight is null && LoopsWorth * plan.Written > steps) ? 0 : plan.Threads(host.LocalMemory, GcnKernels.StoredWave);
        threads = threads < FewestThreads ? 0 : threads;
        host.Remember(asked, Text($"{threads}"));
        return threads;
    }

    // ---- Products ----------------------------------------------------------------------------------------------------

    /// <summary>The rows up to which a product decodes as it multiplies, where the sum's order leaves the choice.</summary>
    internal int FewRows => settings.FewRows ?? 2 * MostFewRows;

    /// <summary>
    /// What a device times against each other for a product of this shape (<see cref="Product"/>'s <c>choice</c>): the choice made
    /// without timing, up to two steps of twice as many lanes or half as many where the shape allows them, and for few rows the
    /// walk that reads each block of the type once. <see cref="LanesOf(int)"/> gives a choice's lanes.
    /// </summary>
    internal (int[] Candidates, int Default) ProductLanes(in GcnStoredMatrix w, int m, bool sliced)
    {
        var chosen = _types.GetOrCreateValue(w.Type);
        bool few = sliced || m <= FewRows;
        int rows = few ? RowsOf(m) : 0, most = few ? RowLanes(w, sliced) : MostLanes(w, TileDepth() / 4), whole = WholeBlocks(w.Type, w.Values);
        return chosen.Lanes.TryGetValue((rows, most, whole), out var known) ? known : FindLanes(w.Type, chosen, few, rows, most, whole);
    }

    // The same, worked out: apart from ProductLanes, which every product asks, for what its lambda holds is made at the
    // method's first line.
    private (int[] Candidates, int Default) FindLanes(ElementType type, Chosen chosen, bool few, int rows, int most, int whole)
    {
        lock (_gate)
        {
            string asked = Text($"lanes|{Decoding(type, chosen)}|{rows}|{most}|{whole}");
            if (host.Recall(asked) is { } answer && Numbers(answer) is { Length: > 1 } kept && kept.All(choice => Within(Step.Of(choice), most)))
            {
                return chosen.Lanes[(rows, most, whole)] = (kept[1..], kept[0]);
            }

            var use = few ? Use.Rows : Use.Tiles;
            var usual = StepsFor(type, chosen, use, most, rows, whole)[0];
            var candidates = new List<int>();
            BlockProgram? widest = null;
            for (int lanes = Math.Max(1, usual.Lanes / 4); lanes <= Math.Min(most, 4 * usual.Lanes) && settings.Lanes is null; lanes *= 2)
            {
                if (ProgramOf(type, chosen, lanes, whole) is { } program)
                {
                    candidates.Add(new Step(lanes, false).Choice);
                    widest = program;
                }
            }

            if (few && widest is not null && GcnKernels.ReadOnce(widest) is not null)
            {
                candidates.Add(new Step(widest.Lanes, true).Choice);
            }

            int[] timed = candidates.Count == 0 ? [usual.Choice] : [.. candidates];
            host.Remember(asked, Text($"{usual.Choice} {string.Join(' ', timed)}"));
            return chosen.Lanes[(rows, most, whole)] = (timed, usual.Choice);
        }
    }

    /// <summary>The values a choice of <see cref="ProductLanes"/> decodes at a time.</summary>
    internal static int LanesOf(int choice) => Step.Of(choice).Lanes;

    // The rows a few-row block takes for m rows.
    private static int RowsOf(int m) => Math.Min(MostFewRows, (int)BitOperations.RoundUpToPowerOf2((uint)m));

    private static int Slice(int k) => (int)(((long)k + 15) / 16 * 4);

    private static int RowLanes(in GcnStoredMatrix w, bool sliced) => MostLanes(w, GcnKernels.StoredWave, sliced ? Slice(w.Values) : 0);

    // The depth of a tile: what the setting says, or the most of 32 and 64 whose LDS leaves room for a second block.
    private int TileDepth()
    {
        int depth = settings.Depth is { } forced ? (int)BitOperations.RoundUpToPowerOf2((uint)Math.Clamp(forced, 16, 128))
            : GcnKernels.StoredTileLdsBytes(64) <= host.LocalMemory / 2 ? 64 : 32;
        while (depth > 16 && GcnKernels.StoredTileLdsBytes(depth) > host.LocalMemory)
        {
            depth /= 2;
        }

        return depth;
    }

    /// <summary>
    /// y [m, rows] = x [m, values] · W: false when it does not fit the kernels' offsets or the device's grid.
    /// <paramref name="sliced"/>: the sums in the order of the few-row float32 product (gemv_nn_f32), else in one chain
    /// (matmul_f32). <paramref name="choice"/>: how its values are decoded, one of <see cref="ProductLanes"/> (0: its default).
    /// </summary>
    public bool Product(ulong x, in GcnStoredMatrix w, ulong y, int m, bool sliced, int choice = 0)
    {
        int n = w.Rows, k = w.Values, columns = Blocks(n, GcnKernels.StoredWave);
        if (!Reaches(w, GcnKernels.StoredWave))
        {
            return false;
        }

        bool few = sliced || m <= FewRows;
        int rows = few ? RowsOf(m) : GcnKernels.StoredWave, blocksY = Blocks(m, rows);
        if (!Fits(columns, blocksY))
        {
            return false;
        }

        int most = few ? RowLanes(w, sliced) : MostLanes(w, TileDepth() / 4);
        Step? exact = null;
        if (choice > 0)
        {
            most = Math.Min(LanesOf(choice), most);
            exact = Step.Of(choice) with { Lanes = most };
        }

        if ((few ? RowsKernel(w, most, rows, sliced ? 4 : 1, experts: false, exact) : TilesKernel(w, most, GcnKernels.StoredTile.Product, exact)) is not { } ready)
        {
            return false;
        }

        host.Launch(ready.Kernel, columns, blocksY, [x, w.Weight, w.Scales, w.Zeros, ready.Tables, y, U(m), U(n), U(k), RowBytes(w), ScaleRows(w), ScaleColumns(w), ScaleBlock(w)],
            host.Named ? Text($"stored_{(few ? "rows" : "tiles")} {m}x{n}x{k}") : "", 2.0 * m * n * k);
        return true;
    }

    /// <summary>dx [m, values] += g [m, rows] · Wᵀ (false as <see cref="Product"/>).</summary>
    public bool ProductTransposed(ulong g, in GcnStoredMatrix w, ulong dx, int m)
    {
        int n = w.Rows, k = w.Values, columns = Blocks(k, GcnKernels.StoredWave), blocksY = Blocks(m, GcnKernels.StoredWave), depth = TileDepth();
        if (!Reaches(w, depth) || !Fits(columns, blocksY))
        {
            return false;
        }

        if (TilesKernel(w, MostLanes(w, depth / 4), GcnKernels.StoredTile.Transposed) is not { } ready)
        {
            return false;
        }

        host.Launch(ready.Kernel, columns, blocksY, [g, w.Weight, w.Scales, w.Zeros, ready.Tables, dx, U(m), U(n), U(k), RowBytes(w), ScaleRows(w), ScaleColumns(w), ScaleBlock(w)],
            host.Named ? Text($"stored_tiles_t {m}x{k}x{n}") : "", 2.0 * m * n * k);
        return true;
    }

    // The kernels' rowbytes, scalerows, scalecols and scaleblock.
    private static ulong RowBytes(in GcnStoredMatrix w) => U(w.Type.ByteCount(w.Values));

    private static ulong ScaleRows(in GcnStoredMatrix w) => U(Math.Max(1, w.Layout.BlockRows));

    private static ulong ScaleColumns(in GcnStoredMatrix w) => U(Math.Max(1, w.Layout.ScaleColumns));

    private static ulong ScaleBlock(in GcnStoredMatrix w) => U(Math.Max(1, w.Layout.BlockColumns));

    private Ready? RowsKernel(in GcnStoredMatrix w, int most, int rows, int slices, bool experts, Step? exact = null)
    {
        var shape = ShapeOf(experts ? Use.ExpertRows : Use.Rows, w, most, rows, slices) with { Exact = exact };
        return Known(w.Type, shape, out var ready) ? ready : MakeRows(w.Type, shape, rows, slices, experts);
    }

    private Ready? MakeRows(ElementType type, Shape shape, int rows, int slices, bool experts)
    {
        return Pick(type, shape, rows, (form, key) => Inputs(form.Program.Lanes, rows).Select(inputs =>
            (Text($"rows|{key}|{rows}|{slices}|{inputs}|{experts}"), (Func<GcnKernelSource>)(() => GcnKernels.StoredRowsProduct(form, rows, slices, inputs, experts)))));

        // Values of x a row reads at a time: two parts of 32 registers at most are held, fewer when they do not fit.
        static IEnumerable<int> Inputs(int lanes, int rows)
        {
            for (int inputs = Math.Min(Math.Min(lanes, 16), Math.Max(1, 32 / rows)); inputs >= 1; inputs /= 2)
            {
                yield return inputs;
            }
        }
    }

    private Ready? TilesKernel(in GcnStoredMatrix w, int most, GcnKernels.StoredTile kind, Step? exact = null)
    {
        int depth = TileDepth();
        var shape = ShapeOf(kind switch { GcnKernels.StoredTile.Product => Use.Tiles, GcnKernels.StoredTile.Experts => Use.ExpertTiles, _ => Use.Transposed }, w, most, depth) with { Exact = exact };
        return Known(w.Type, shape, out var ready) ? ready : MakeTiles(w.Type, shape, depth, kind);
    }

    private Ready? MakeTiles(ElementType type, Shape shape, int depth, GcnKernels.StoredTile kind) => Pick(type, shape, 0, (form, key) =>
        [(Text($"tiles|{key}|{depth}|{kind}"), () => GcnKernels.StoredTiles(form, depth, kind))]);

    /// <summary>
    /// Each expert's rows of y [rows, n] = x · its matrix + its bias, the experts' rows read on the device from
    /// <paramref name="offsets"/>: experts of few rows on the few-row kernel, the others on the tiled one, each launch taking up to
    /// <see cref="GcnKernels.ExpertsPerLaunch"/> experts. <paramref name="like"/> gives what the experts share (type, sizes, layout; its
    /// scales and zeros say whether they have them). <paramref name="from"/> is the place of the first of them among the
    /// <paramref name="all"/> experts the offsets count (0: these are all).
    /// </summary>
    public bool Experts(ulong x, ulong offsets, in GcnStoredMatrix like, ReadOnlySpan<(ulong Weight, ulong Scales, ulong Zeros, ulong Bias)> experts, ulong y, int rows,
        int from = 0, int all = 0)
    {
        int n = like.Rows, k = like.Values, columns = Blocks(n, GcnKernels.StoredWave), few = FewRows;
        int tile = RowsOf(rows);

        // A launch's tiles: the rows', and a part of one more an expert.
        int Tiles(int per, int count, int least) => (int)Math.Min(rows, (long)rows / per + Math.Min(count, rows / Math.Max(1, least)));
        if (!Reaches(like, GcnKernels.StoredWave) || !Fits(columns, Tiles(tile, GcnKernels.ExpertsPerLaunch, 1)))
        {
            return false;
        }

        var byRows = few > 0 ? RowsKernel(like, RowLanes(like, sliced: false), tile, 1, experts: true) : null;
        var byTiles = rows > few ? TilesKernel(like, MostLanes(like, TileDepth() / 4), GcnKernels.StoredTile.Experts) : null;
        if ((few > 0 && byRows is null) || (rows > few && byTiles is null))
        {
            return false;
        }

        Span<ulong> values = stackalloc ulong[14 + 4 * GcnKernels.ExpertsPerLaunch];
        for (int first = 0; first < experts.Length; first += GcnKernels.ExpertsPerLaunch)
        {
            int count = Math.Min(GcnKernels.ExpertsPerLaunch, experts.Length - first);
            values.Clear();
            for (int e = 0; e < count; e++)
            {
                var (weight, scales, zeros, bias) = experts[first + e];
                (values[14 + 4 * e], values[15 + 4 * e], values[16 + 4 * e], values[17 + 4 * e]) = (weight, scales, zeros, bias);
            }

            foreach (var (ready, per, least, most) in (ReadOnlySpan<(Ready?, int, int, int)>)[(byRows, tile, 1, few), (byTiles, GcnKernels.StoredWave, few + 1, int.MaxValue)])
            {
                if (ready is null)
                {
                    continue;
                }

                ReadOnlySpan<ulong> head = [x, offsets, ready.Tables, y, U(k), U(n), U(from + first), U(count), U(least), U(most), RowBytes(like), ScaleRows(like), ScaleColumns(like), ScaleBlock(like)];
                head.CopyTo(values);
                host.Launch(ready.Kernel, columns, Tiles(per, count, least), values, host.Named ? Text($"stored_experts_{(per == tile ? "rows" : "tiles")} {rows}x{n}x{k} ({count} experts)") : "",
                    2.0 * rows * n * k * count / Math.Max(all, experts.Length));
            }
        }

        return true;
    }

    // ---- Expanding ---------------------------------------------------------------------------------------------------

    /// <summary>output [values, rows] = the matrix as floats.</summary>
    public bool Expand(in GcnStoredMatrix w, ulong output)
    {
        int n = w.Rows, k = w.Values, columns = Blocks(n, GcnKernels.StoredWave);
        if (!Reaches(w, GcnKernels.StoredWave))
        {
            return false;
        }

        // A block's part of k: whole blocks of the program, enough of them for a wave to be worth starting.
        var shape = ShapeOf(Use.Expand, w, MostLanes(w, GcnKernels.StoredWave));
        if ((Known(w.Type, shape, out var known) ? known : MakeExpand(w.Type, shape)) is not { } ready)
        {
            return false;
        }

        int unit = ready.BlockValues;
        int piece = unit * Math.Max(1, 4 * GcnKernels.StoredWave / unit), blocksY = Blocks(k, piece);
        if (!Fits(columns, blocksY))
        {
            return false;
        }

        host.Launch(ready.Kernel, columns, blocksY, [w.Weight, w.Scales, w.Zeros, ready.Tables, output, U(n), U(k), U(piece), RowBytes(w), ScaleRows(w), ScaleColumns(w), ScaleBlock(w)],
            host.Named ? Text($"stored_expand {n}x{k}") : "", 0);
        return true;
    }

    private Ready? MakeExpand(ElementType type, Shape shape) => Pick(type, shape, 1, (form, key) => [(Text($"expand|{key}"), () => GcnKernels.StoredExpand(form))]);

    /// <summary>y [count, values] = rows indices[i] of the matrix as floats.</summary>
    public bool Gather(in GcnStoredMatrix w, ulong indices, ulong y, int count) =>
        Reaches(w, w.Rows) && RowsAsFloats(w, indices, y, count, w.Values, w.Values, w.Type.ByteCount(w.Values), Use.Gather);

    /// <summary>y [rows, dim] = a cache's rows as floats, each on whole words and whole blocks.</summary>
    public bool ExpandRows(ElementType type, ulong cache, ulong y, int rows, int dim)
    {
        int padded = type.RowValues(dim);
        long rowBytes = 4L * type.RowWords(dim);
        var w = new GcnStoredMatrix(type, cache, 0, 0, rows, padded, default);
        return rows * rowBytes <= MostReach && RowsAsFloats(w, 0, y, rows, dim, padded, rowBytes, Use.Rowwise);
    }

    // `count` rows of `dim` floats: a lane takes one step of a row (a row's last step may end past dim).
    private bool RowsAsFloats(in GcnStoredMatrix w, ulong indices, ulong y, int count, int dim, int padded, long rowBytes, Use use)
    {
        if (4L * count * dim > MostReach || dim >= 1 << 30)
        {
            return false;
        }

        int most = MostLanes(w with { Values = padded }, GcnKernels.StoredWave);

        // Whether a step ends past dim depends on the lanes: the kernel is written for the lanes it gets.
        var shape = ShapeOf(use, w, most, Divides(dim));
        if ((Known(w.Type, shape, out var known) ? known : MakeGather(w.Type, shape, indices != 0, dim)) is not { } ready)
        {
            return false;
        }

        int chunks = (int)(((long)dim + ready.Lanes - 1) / ready.Lanes);
        long total = (long)count * chunks;
        if (total > 1L << 30 || !Fits(Blocks(total, GcnKernels.StoredWave), 1))
        {
            return false;
        }

        host.Launch(ready.Kernel, Blocks(total, GcnKernels.StoredWave), 1,
            [w.Weight, w.Scales, w.Zeros, ready.Tables, indices, y, U(w.Rows), U(dim), U(chunks), U(total), U(rowBytes), ScaleRows(w), ScaleColumns(w), ScaleBlock(w)],
            host.Named ? Text($"stored_gather {count}x{dim}") : "", 0);
        return true;
    }

    private Ready? MakeGather(ElementType type, Shape shape, bool indexed, int dim) => Pick(type, shape, 0, (form, key) =>
    {
        bool ragged = dim % form.Program.Lanes != 0;
        return [(Text($"gather|{key}|{indexed}|{ragged}"), () => GcnKernels.StoredGather(form, indexed, ragged))];
    });

    // ---- A key/value cache -------------------------------------------------------------------------------------------

    /// <summary>
    /// source [heads · steps, dim] stored with the type's encoder at positions position[0] + step of cache [heads,
    /// capacity, words]: false when the type has no encoder or the sizes do not fit.
    /// </summary>
    public bool Write(ElementType type, ulong source, ulong cache, ulong position, int heads, int steps, int capacity, int dim)
    {
        if (type.Encoder is not { } encoder)
        {
            return false;
        }

        int padded = type.RowValues(dim), words = type.RowWords(dim), bytes = (int)type.ByteCount(padded);
        var program = WholeBytes(encoder);
        int chunks = Blocks(padded, program.BlockValues);
        long total = (long)heads * steps * chunks;
        if (4L * heads * capacity * words > MostReach || 4L * heads * steps * dim > MostReach || total > 1L << 30)
        {
            return false;
        }

        // A row's last block may hold values past it; blocks joined to a word, whole blocks and part of the last word too.
        bool ragged = dim % program.BlockValues != 0 || (program.JoinedBlocks > 1 && (words != chunks * program.Lanes || bytes % 4 != 0));
        if (WriteKernel(type, encoder, program, ragged) is not { } ready || !Fits(Blocks(total, ready.Threads), 1))
        {
            return false;
        }

        ulong last = bytes % 4 == 0 ? uint.MaxValue : (1u << (8 * (bytes % 4))) - 1;
        host.Launch(ready.Kernel, Blocks(total, ready.Threads), 1,
            [source, cache, position, ready.Tables, U(steps), U(capacity), U(dim), U(words), U(chunks), U(total), last], host.Named ? Text($"stored_kv_write {heads * steps}x{dim}") : "", 0);
        return true;
    }

    // An encoder a lane writes a block of: blocks of less than a word joined until they end on one. A larger block goes alone,
    // its last bytes by themselves where it ends within a word.
    private static BlockProgram WholeBytes(BlockProgram encoder) => encoder.BlockBytes < 4 ? encoder.Join(4 / Divides(4, encoder.BlockBytes)) : encoder;

    private Ready? WriteKernel(ElementType type, BlockProgram encoder, BlockProgram program, bool ragged)
    {
        ref var writer = ref _types.GetOrCreateValue(type).Writers[ragged ? 1 : 0];
        return Volatile.Read(ref writer) is { } known && ReferenceEquals(known.Encoder, encoder) ? known.Ready
            : MakeWriter(ref writer, encoder, new(program, ragged, settings.Unaligned));
    }

    // Apart from WriteKernel, which every step's writes ask, for its lambdas.
    private Ready? MakeWriter(ref Writer? writer, BlockProgram encoder, GcnKernels.StoredWriteForm form)
    {
        lock (_gate)
        {
            var program = form.Encoder;
            Ready? ready = null;
            foreach (var (held, threads, write) in Writes(form))
            {
                if (Kernel(Text($"write|{program.Signature}|{program.JoinedBlocks}|{form.Ragged}|{held}|{threads}"), write, out _) is { } kernel)
                {
                    ready = new(kernel, program.Lanes, program.BlockValues, Tables(program.Tables), Threads: threads);
                    break;
                }
            }

            Volatile.Write(ref writer, new Writer(encoder, ready));
            return ready;
        }
    }

    /// <summary>
    /// The kernel attending over a cache of the type's blocks for heads of <paramref name="dim"/> values: a query row a block
    /// (<paramref name="rows"/> 1) or a tile of them; null when it does not fit. Its launch is the float32 cache's, the tables'
    /// addresses added.
    /// </summary>
    internal Ready? AttentionKernel(ElementType type, int dim, int rows)
    {
        int padded = type.RowValues(dim);
        var shape = new Shape(Use.Attention, Math.Min(GcnKernels.StoredWave, Divides(padded)), rows, Whole: WholeBlocks(type, padded));
        return Known(type, shape, out var ready) ? ready : MakeAttention(type, shape, rows);
    }

    private Ready? MakeAttention(ElementType type, Shape shape, int rows)
    {
        var one = type.Decoder!;
        return Pick(type, shape, rows, (form, key) =>
        {
            var stored = new GcnKernels.StoredAttention(form.Program, one, settings.Unaligned, form.WholeBlocks);
            return [(Text($"attention|{key}|{one.Signature}|{rows}"), () => rows == 1 ? GcnKernels.StoredAttentionRows(stored) : GcnKernels.StoredAttentionTiled(rows, stored))];
        }, one.Tables);
    }
}
