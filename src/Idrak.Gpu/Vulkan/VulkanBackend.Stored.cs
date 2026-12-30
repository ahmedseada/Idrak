// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Idrak.Abstraction.Operations;

namespace Idrak.Gpu.Vulkan;

// Values kept as stored, of any element type with a decoder (BackendCapabilities.StoresDecodedFormats): every operation of
// Backend.Stored.cs in SPIR-V made at run time from the type's block programs (VulkanKernels.Stored.cs), never from its
// name. Kernels are kept by the program's signature and their shape choices, with this backend, and released with it.
//
// A product decodes in the kernel that multiplies: an invocation an output for few rows of x, a tile at a time in workgroup
// memory for many. Its sums are the float32 product's bits: the float32 kernels add every term in turn along k, one fused
// multiply-add each, and so do these; where the float32 product of the shape runs on cooperative matrices (whose order the
// hardware defines), the weights are expanded a bounded panel of outputs at a time (PanelBytes) and handed to that very
// kernel. A gradient of few rows alone may add its sums in parts (StoredWay.Split), equal to rounding: it adds along the
// weight's rows, so one order leaves an invocation either few values of a block to decode or the device idle; one order is
// asked for with StoredParts. Which kernel serves a shape is measured on the device (VulkanTuneOp.Stored) as the float32 products' is.
//
// The values must be the CPU's, subnormals included. A device that reports it keeps them (shaderDenormPreserveFloat32,
// shaderRoundingModeRTEFloat32) is told to in each kernel; another is asked once, by a kernel whose results are compared
// with the CPU's bit for bit. One that flushes them gets kernels whose operations keep them where they could meet one
// (KernelBuilder.Subnormals.cs), asked the same way; a device that fails that too does not claim the formats (a load then
// expands the weights), and a call that comes anyway takes the host fallback.
internal sealed partial class VulkanBackend
{
    /// <summary>
    /// The largest lookup table a kernel over stored values keeps inside itself, in entries; a larger one is a storage it binds.
    /// IDRAK_VULKAN_STORED_TABLE sets it for a process (0: every table a storage). By default both are measured
    /// (<see cref="StoredChoice.Inside"/>, <see cref="VulkanTuneOp.StoredTables"/>), and a product's tiles, which decode a value
    /// once for many outputs, bind their tables.
    /// </summary>
    internal static int? StoredTableEntries { get; set; } = IntSetting("IDRAK_VULKAN_STORED_TABLE");

    /// <summary>
    /// The float32 bytes of a stored weight expanded at a time where a product takes its weights in panels, at most (a panel is
    /// at least one block of outputs). IDRAK_VULKAN_STORED_PANEL_BYTES sets it for a process; the default is 1/256 of the storage heap.
    /// </summary>
    internal static long? StoredPanelBytes { get; set; } = BytesSetting("IDRAK_VULKAN_STORED_PANEL_BYTES");

    /// <summary>
    /// The most parts a product of few rows with stored weights, or a gradient through them, adds each of its sums in
    /// (<see cref="StoredWay.Split"/>): the result is then the float32 product's to rounding, a product's the same bits for any
    /// number above 1. IDRAK_VULKAN_STORED_PARTS sets it for a process (1: never split, the float32
    /// product's order and bits); by default the number is measured, not splitting among the choices.
    /// </summary>
    internal static int? StoredParts { get; set; } = IntSetting("IDRAK_VULKAN_STORED_PARTS");

    /// <summary>Tests and benchmarks only: how stored products run, instead of the measured or formula's choice, where the shape takes it.</summary>
    internal static StoredChoice? StoredProduct { get; set; }

    /// <summary>Tests and benchmarks only: the values an invocation of an expansion, a lookup, an expert's product or an attention decodes at a time, at most, instead of the measured number.</summary>
    internal static int? StoredLanes { get; set; }

    /// <summary>The passes' size of the experts' product by address, as times the program's lanes (a power of two, where rows are whole passes), instead of the measured one (tests, benchmarks). Results never depend on it.</summary>
    internal static int? StoredSteps { get; set; }

    // Tables of at most this many entries may stay in the kernel (StoredChoice.Inside): one driver reads them there about three
    // times as fast as a storage, another as much slower, so a product measures it. Larger ones, slower inside on both, take
    // the drivers seconds to compile; they are storages, read through the caches like the weights.
    private const int MostInside = 256;

    // The values an invocation decodes at a time until measured (Reading), at most (fewer where a type's program gives fewer):
    // of an attention's keys, of an operation that writes a row's values where they lie, whose invocations then write nearly
    // consecutive addresses, and of one that writes them a column apart or adds them, where decoding decides.
    private const int KeyLanes = 16, RowLanes = 4, ColumnLanes = 32;

    // The bindings of the stored kernels, at most (an expert's: x, offsets, weight, tables, scales, zeros, bias, y).
    private const uint StoredBindings = 8;

    private static int? IntSetting(string name) =>
        int.TryParse(Environment.GetEnvironmentVariable(name), NumberStyles.Integer, CultureInfo.InvariantCulture, out int value) && value >= 0 ? value : null;

    /// <summary>How a stored product runs.</summary>
    internal enum StoredWay : byte
    {
        /// <summary>An invocation an output, decoding as it adds.</summary>
        Direct,

        /// <summary>Tiles of x and the weights staged in workgroup memory.</summary>
        Tile,

        /// <summary>The weights expanded a bounded panel of outputs at a time for the float32 product.</summary>
        Panels,

        /// <summary>A product or a transposed one (a gradient) of few rows whose sums the invocations of a workgroup add in parts: the float32 product's to rounding, in an order of its own.</summary>
        Split,
    }

    /// <summary>
    /// A choice of a stored product: how, at which width, the rows of x an invocation takes (Direct), the terms staged a step
    /// (Tile) or the parts of a sum (Split), the values decoded at a time, whether the kernel holds the type's small tables
    /// itself (Direct, Split), and the outputs an invocation of a product in parts adds side by side.
    /// </summary>
    internal readonly record struct StoredChoice(StoredWay Way, int Width, int Rows = 1, int Depth = 0, int Lanes = 1, bool Inside = false, int Columns = 1)
    {
        // The choice as the tuning keeps it: bits 0 to 1 how, 2 to 5 log2 of the rows, 6 to 9 of the depth, 10 to 13 of the
        // lanes, 14 whether the tables are inside, 15 to 17 of the columns.
        public int Encoded => WithWidth(Width, (int)Way | Log(Rows) << 2 | Log(Depth) << 6 | Log(Lanes) << 10 | (Inside ? 1 << 14 : 0) | Log(Columns) << 15);

        public static StoredChoice Of(int encoded) =>
            new((StoredWay)(encoded & 3), WidthOf(encoded), 1 << (encoded >> 2 & 15), 1 << (encoded >> 6 & 15), 1 << (encoded >> 10 & 15), (encoded & 1 << 14) != 0,
                1 << (encoded >> 15 & 7));

        private static int Log(int value) => System.Numerics.BitOperations.Log2((uint)Math.Max(1, value));
    }

    // A kernel over stored values as this backend runs it: its tables' storage where it binds one.
    private sealed record StoredProgram(VulkanKernel Kernel, Storage? Tables);

    private readonly ConcurrentDictionary<(string Signature, VulkanKernels.StoredSpec Spec), StoredProgram> _storedKernels = new();
    private readonly Dictionary<string, Storage> _storedTables = new(StringComparer.Ordinal);
    private readonly ConditionalWeakTable<ElementType, StoredFormat> _storedFormats = [];

    // What the device said of its floats (StartStored).
    private bool _storesDecoded, _declareFloats, _flushes;

    // An element type as this backend reads it: its programs by the lanes asked for, and the number its measured choices go by.
    private sealed class StoredFormat
    {
        /// <summary>The most values a program gives at a time.</summary>
        public const int MaxLanes = 64;

        /// <summary>The numbers of values a program may give at a time: powers of two, this many of them from 1 on.</summary>
        public static readonly int LanePowers = System.Numerics.BitOperations.Log2(MaxLanes) + 1;

        private readonly BlockProgram?[] _programs = new BlockProgram?[LanePowers];

        public StoredFormat(ElementType type)
        {
            for (int i = 0; i < _programs.Length; i++)
            {
                _programs[i] = type.DecoderFor(1 << i);
            }

            Id = _programs[0] is { } plain ? StableId(plain.Signature) : 0;
            SmallTables = HasSmall(_programs[0]);
            (UnitValues, UnitBytes) = (type.RowValues(1), checked((int)type.ByteCount(type.RowValues(1))));
        }

        public bool Decodes => _programs[0] is not null;

        public int Id { get; }

        /// <summary>Whether the type has a table a kernel could hold (<see cref="MostInside"/>).</summary>
        public bool SmallTables { get; }

        /// <summary>The same of any program: the one that writes the type is asked for only where the type is written.</summary>
        public static bool HasSmall(BlockProgram? program)
        {
            for (int i = 0; i < program?.Tables.Count; i++)
            {
                if (program.Tables[i].Words.Length <= MostInside)
                {
                    return true;
                }
            }

            return false;
        }

        // The fewest values in whole blocks on whole bytes, and their bytes.
        public int UnitValues { get; }

        public int UnitBytes { get; }

        /// <summary>The program giving the most values at a time, at most <paramref name="lanes"/>, over rows of <paramref name="row"/> values; null when they are not whole blocks.</summary>
        public BlockProgram? Program(int lanes, long row)
        {
            for (int i = System.Numerics.BitOperations.Log2((uint)Math.Clamp(lanes, 1, MaxLanes)); i >= 0; i--)
            {
                if (_programs[i] is { } program && program.Lanes <= lanes && row % program.BlockValues == 0)
                {
                    return program;
                }
            }

            return null;
        }
    }

    // The type as this backend reads it, or null where its values are not read here (no decoder, or a device that does not
    // keep the CPU's bits: the host fallback).
    private StoredFormat? FormatOf(ElementType type) =>
        _storesDecoded && !KernelsOff && _storedFormats.GetValue(type, static t => new StoredFormat(t)) is { Decodes: true } format ? format : null;

    // Decides whether the device reads stored formats (once, as the backend starts).
    private void StartStored()
    {
        _declareFloats = Facts.DenormPreserve && Facts.RoundNearest;
        if (KernelsOff || _physical.Properties.MaxPerStageDescriptorStorageBuffers < StoredBindings)
        {
            return;
        }

        if (_declareFloats)
        {
            _storesDecoded = true;
            return;
        }

        const string Key = "stored-floats";                                 // asked once per device and driver
        string? known = CachedChoices().GetValueOrDefault(Key);
        if (known is not ("kept" or "flushed" or "other"))
        {
            known = KeepsFloats(flushes: false) ? "kept" : KeepsFloats(flushes: true) ? "flushed" : "other";
            ReleaseMeasured();
            CacheChoices(new Dictionary<string, string> { [Key] = known });
        }

        (_storesDecoded, _flushes) = (known != "other", known == "flushed");
    }

    // Whether products, sums, differences and comparisons give the CPU's bits on this device, subnormals kept, as the device
    // does them or (`flushes`) as KernelBuilder.Subnormals.cs does: a kernel over pairs whose values or results are subnormal,
    // tied between two floats or ordinary, its results compared bit for bit.
    internal bool KeepsFloats(bool flushes)
    {
        const int Count = 256;
        var random = new Random(1);
        var pairs = new float[2 * Count];
        for (int i = 0; i < Count; i++)
        {
            int exponent = (i % 4) switch { 0 => random.Next(0, 3), 1 => random.Next(1, 60), 2 => random.Next(100, 150), _ => 127 };
            pairs[2 * i] = BitConverter.Int32BitsToSingle(random.Next(2) << 31 | exponent << 23 | random.Next(1 << 23));
            pairs[2 * i + 1] = i % 8 == 3 ? pairs[2 * i] * 5.9604645e-8f                  // half a unit in the last place, or near it
                : BitConverter.Int32BitsToSingle(random.Next(2) << 31 | (i % 4 == 0 ? random.Next(0, 3) : random.Next(60, 130)) << 23 | random.Next(1 << 23));
        }

        var k = new KernelBuilder("float_probe", VulkanKernels.MinWidth);
        if (_declareFloats)
        {
            k.KeepFloats();
        }

        var (x, y) = (k.Buffer("x"), k.Buffer("y"));
        k.For(k.GlobalX, k.Int(Count), i =>
        {
            var (a, b) = (x[2 * i], x[2 * i + 1]);
            y[4 * i] = flushes ? k.MulKept(a, b) : k.MulRounded(a, b);
            y[4 * i + 1] = flushes ? k.AddKept(a, b) : k.AddRounded(a, b);
            y[4 * i + 2] = flushes ? k.SubKept(a, b) : k.SubRounded(a, b);
            y[4 * i + 3] = k.Select(flushes ? k.LessKept(a, b) : a < b, k.Float(1f), k.Float(0f));
        }, k.GridStrideX);
        var built = k.Build();
        var kernel = new VulkanKernel(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes);
        var (input, output) = (Allocate(2 * Count, zeroed: false), Allocate(4 * Count, zeroed: false));
        try
        {
            Upload(pairs, input);
            Dispatch(kernel, Count / VulkanKernels.MinWidth, 1, 1, [input, output], default);
            var results = new float[4 * Count];
            Download(output, results);
            for (int i = 0; i < Count; i++)
            {
                var (a, b) = (pairs[2 * i], pairs[2 * i + 1]);
                float product = a * b, sum = a + b, difference = a - b;
                if (!Same(results[4 * i], product) || !Same(results[4 * i + 1], sum) || !Same(results[4 * i + 2], difference) || !Same(results[4 * i + 3], a < b ? 1f : 0f))
                {
                    return false;
                }
            }

            return true;
        }
        catch (KernelUnavailableException)
        {
            return false;
        }
        finally
        {
            input.Release();
            output.Release();
        }

        static bool Same(float a, float b) => BitConverter.SingleToInt32Bits(a) == BitConverter.SingleToInt32Bits(b);
    }

    // ------------------------------------------------------------------ kernels

    // The largest table kept in a kernel: as set, else (`inside`) the small ones, else none.
    private static int TableEntries(bool inside = false) => StoredTableEntries ?? (inside ? MostInside : 0);

    private VulkanKernels.StoredSpec Spec(VulkanKernels.StoredForm form, int width, int rows = 1, int depth = 0, VulkanKernels.StoredScaleForm scales = default, bool zeros = false,
        bool inside = false, int steps = 1) => new(form, width, rows, depth, scales, zeros, TableEntries(inside), _declareFloats, _flushes, Steps: steps);

    // The kernel of `spec` for a program, made on first use.
    private StoredProgram StoredKernelOf(VulkanKernels.StoredSpec spec, BlockProgram program)
    {
        var key = (program.Signature, spec);
        if (_storedKernels.TryGetValue(key, out var known))
        {
            return known;
        }

        long began = Stopwatch.GetTimestamp();
        var (kernel, tables) = VulkanKernels.Stored(spec, program);
        t_building += Stopwatch.GetTimestamp() - began;
        return _storedKernels.GetOrAdd(key, new StoredProgram(new VulkanKernel(kernel.Words, kernel.Bindings, kernel.PushBytes, kernel.Name, kernel.Writes), TablesOf(tables)));
    }

    // The storage holding these tables (null: none), kept by its contents: programs of one type share it.
    private Storage? TablesOf(int[] words)
    {
        if (words.Length == 0)
        {
            return null;
        }

        string key = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(words.AsSpan())));
        lock (_storedTables)
        {
            if (!_storedTables.TryGetValue(key, out var storage))
            {
                storage = AllocateKept(words.Length);
                Upload(MemoryMarshal.Cast<int, float>(words), storage);
                _storedTables[key] = storage;
            }

            return storage;
        }
    }

    // How the scales of a weight apply to a program's lanes.
    private static VulkanKernels.StoredScaleForm ScaleForm(Storage? scales, StoredScales layout, int lanes) =>
        scales is null ? VulkanKernels.StoredScaleForm.None
        : layout.ScaleColumns == 1 ? VulkanKernels.StoredScaleForm.Row
        : layout.BlockColumns % lanes == 0 ? VulkanKernels.StoredScaleForm.Lanes
        : VulkanKernels.StoredScaleForm.Value;

    // The rows of a stored weight bound by one dispatch: `Count` rows from `First`, the binding starting at byte `Offset`, the
    // first of them `Skip` bytes into it.
    private readonly record struct StoredWindow(int First, int Count, long Offset, uint Skip);

    // The window of rows from `first`: all of them where the weight fits one binding, else the most that fit from an aligned
    // start; none (Count 0) where not even one does.
    private StoredWindow WindowFrom(int first, int rows, long rowBytes, long bytes)
    {
        if (first == 0 && bytes <= MaxStorageBytes)
        {
            return new(0, rows, 0, 0);
        }

        long begin = first * rowBytes, offset = begin / StorageAlignment * StorageAlignment, skip = begin - offset;
        return new(first, (int)Math.Clamp((MaxStorageBytes - skip) / rowBytes, 0, rows - first), offset, (uint)skip);
    }

    // Whether every row of a weight can be bound (its rows windowed where it is larger than a binding).
    private bool FitRows(Storage weight, Storage? scales, Storage? zeros, long rowBytes) =>
        !KernelsOff && rowBytes <= int.MaxValue && (BlockBytes(weight.Length) <= MaxStorageBytes || rowBytes + StorageAlignment <= MaxStorageBytes)
        && (scales is null || Fit(scales)) && (zeros is null || Fit(zeros));

    // Dispatches a stored kernel over `before`, the weight's window with its tables, scales and zeros, then `after`.
    private void RunStored(StoredProgram program, uint groupsX, uint groupsY, ReadOnlySpan<Storage> before, Storage weight, Storage? scales, Storage? zeros,
        ReadOnlySpan<Storage> after, ReadOnlySpan<byte> push, long offset)
    {
        var bindings = new StoredBinding();
        Span<Storage> storages = bindings;
        Span<long> windows = stackalloc long[(int)StoredBindings];
        windows.Clear();
        int count = 0;
        foreach (var s in before)
        {
            storages[count++] = s;
        }

        windows[count] = offset;
        storages[count++] = weight;
        foreach (var s in (ReadOnlySpan<Storage?>)[program.Tables, scales, zeros])
        {
            if (s is not null)
            {
                storages[count++] = s;
            }
        }

        foreach (var s in after)
        {
            storages[count++] = s;
        }

        // The first window of a weight larger than a binding starts at 0 too.
        bool windowed = offset != 0 || BlockBytes(weight.Length) > MaxStorageBytes;
        Dispatch(program.Kernel, groupsX, groupsY, 1, storages[..count], push, windowed ? windows[..count] : default);
    }

    [InlineArray((int)StoredBindings)]
    private struct StoredBinding
    {
        private Storage _first;
    }

    // The push constants of a weight's rows: their bytes, what the window skips, and the scales' layout where there are scales.
    private static Push Rows(Push push, long rowBytes, uint skip, Storage? scales, StoredScales layout)
    {
        push = push.U((uint)rowBytes).U(skip);
        return scales is null ? push : push.I(layout.BlockRows).I(layout.BlockColumns).I(layout.ScaleColumns);
    }

    private static uint Groups(long items, long each, uint most) => (uint)Math.Clamp((items + each - 1) / each, 1, most);

    // ------------------------------------------------------------------ products

    public override void StoredMatMulKernel(Storage x, Storage weight, Storage? scales, Storage? zeros, Storage y, int m, int n, int k, StoredScales layout)
    {
        if (FormatOf(weight.ElementType) is not { } format || format.Program(1, k) is null || !Fit(x, y) || !FitRows(weight, scales, zeros, weight.ElementType.ByteCount(k)))
        {
            base.StoredMatMulKernel(x, weight, scales, zeros, y, m, n, k, layout);
            return;
        }

        StoredProductOf(new(format, false, m, n, k, scales is null ? null : layout), x, weight, scales, zeros, y);
    }

    public override void StoredMatMulTransposedKernel(Storage g, Storage weight, Storage? scales, Storage? zeros, Storage dx, int m, int n, int k, StoredScales layout)
    {
        if (FormatOf(weight.ElementType) is not { } format || format.Program(1, k) is null || !Fit(g, dx) || !FitRows(weight, scales, zeros, weight.ElementType.ByteCount(k)))
        {
            base.StoredMatMulTransposedKernel(g, weight, scales, zeros, dx, m, n, k, layout);
            return;
        }

        StoredProductOf(new(format, true, m, n, k, scales is null ? null : layout), g, weight, scales, zeros, dx);
    }

    // A stored product's shape: x [M, K] · W into [M, N], or (Transposed) g [M, N] · Wᵀ added to [M, K].
    private readonly record struct StoredShape(StoredFormat Format, bool Transposed, int M, int N, int K, StoredScales? Layout)
    {
        public int Outputs => Transposed ? K : N;

        public int Terms => Transposed ? N : K;
    }

    // Runs a stored product with the forced, stored, measured or formula's choice.
    private void StoredProductOf(in StoredShape shape, Storage x, Storage weight, Storage? scales, Storage? zeros, Storage y)
    {
        if (shape.M <= 0 || shape.N <= 0 || shape.K <= 0)
        {
            return;
        }

        bool sums = Sums(shape);
        int product = sums && StoredProduct is null ? 0 : FloatChoice(shape, x, weight, scales, zeros);      // only panels run it
        bool ordered = sums || MatOrdered(product);
        StoredChoice choice;
        if (StoredProduct is { } forced && (ordered || forced.Way == StoredWay.Panels) && StoredValid(forced, shape))
        {
            choice = forced;
        }
        else if (!ordered && !Splits(shape))
        {
            choice = new(StoredWay.Panels, Width);                          // the hardware's order: only that kernel gives its bits
        }
        else
        {
            var layout = shape.Layout ?? default;
            var key = new VulkanTuneKey(VulkanTuneOp.Stored, shape.Format.Id, TuneSizes.Class(shape.M), shape.N, shape.K,
                (shape.Transposed ? StoredTransposed : 0) | (scales is null ? 0 : 2) | (zeros is null ? 0 : 4) | (TablesMeasured(shape) ? 8 : 0) | (StoredParts is null ? 0 : 32) | (ordered ? 0 : 64), layout.BlockColumns, layout.ScaleColumns == 1 ? 1 : 0);
            choice = StoredFormula(shape, ordered);
            if (TryTuned(key, out int known) && StoredValid(StoredChoice.Of(known), shape) && (ordered || StoredChoice.Of(known).Way is StoredWay.Split or StoredWay.Panels)
                && (shape.Transposed || StoredChoice.Of(known).Way == StoredWay.Split == sums))
            {
                choice = StoredChoice.Of(known);
            }
            else if (CanTune)
            {
                choice = MeasureStored(key, shape, choice, ordered, product, x, weight, scales, zeros, y);
            }
        }

        RunStoredProduct(choice, shape, product, x, weight, scales, zeros, y);
    }

    // The flag of a transposed product's key.
    private const int StoredTransposed = 16;

    // Measures a stored product's candidates on a scratch output, apart from the operation so its usual calls make no closure.
    private StoredChoice MeasureStored(VulkanTuneKey key, StoredShape shape, StoredChoice fallback, bool ordered, int product, Storage x, Storage weight, Storage? scales, Storage? zeros, Storage y)
    {
        int[] candidates = [.. StoredCandidates(shape, ordered).Select(c => c.Encoded).Distinct()];
        return StoredChoice.Of(TuneWithScratch(key, candidates, fallback.Encoded, [y], 1,
            (c, s) => RunStoredProduct(StoredChoice.Of(c), shape, product, x, weight, scales, zeros, s[0])));
    }

    // Whether a product's sums are added in parts, unless one order is asked for (StoredParts): a gradient's may be, of rows
    // that fill less than two tiles; a product's of few rows always are, so its bits never depend on what was measured.
    private bool Splits(in StoredShape shape) =>
        StoredParts is not <= 1 && shape.M < (shape.Transposed ? 2 * VulkanKernels.MatPer * VulkanKernels.MatSide(Width) : FewRows);

    private bool Sums(in StoredShape shape) => !shape.Transposed && Splits(shape);

    // The rows of x from which on a product adds in tiles, each output in one chain.
    private const int FewRows = 16;

    // The outputs from which on a product of few rows is worth its largest candidate's kernel.
    private const int ManyOutputs = 4096;

    // The values of a unit of a product in parts, the same for every choice (VulkanKernels.StoredSums): about 32 of a row of k.
    private static int SumUnit(StoredFormat format, int k)
    {
        const int Values = 32;
        var program = format.Program(Values, k)!;
        int steps = Values / program.Lanes;
        while (!VulkanKernels.StepsFit(program, steps, k))
        {
            steps /= 2;
        }

        return steps * program.Lanes;
    }

    // The program of a product whose outputs `parts` invocations share, giving `lanes` values at a time at most, and how often
    // a pass takes it (0: rows of k are no whole passes).
    private static (BlockProgram Program, int Steps) SumPass(StoredFormat format, int k, int parts, int lanes)
    {
        int taken = VulkanKernels.StoredSumCount / parts * SumUnit(format, k);
        for (; ; lanes /= 2)
        {
            var program = format.Program(lanes, k)!;
            if (taken % program.Lanes == 0 && VulkanKernels.StepsFit(program, taken / program.Lanes, k) && k % taken == 0)
            {
                return (program, taken / program.Lanes);
            }

            if (lanes <= 1)
            {
                return (program, 0);
            }
        }
    }

    // A product of few rows whose outputs `parts` invocations share, each taking `columns` of them (fewer for several rows: an
    // invocation holds sums for every row and output) and `lanes` values at a time at most: no more than share a scale, where
    // several do, or one output where few do, whose scales are most of the kernel.
    private static StoredChoice SumsOf(in StoredShape shape, int width, int parts, int columns, int lanes = StoredFormat.MaxLanes, bool inside = false)
    {
        int rows = StoredRowsFor(shape.M);
        if (shape.Layout is { ScaleColumns: > 1, BlockColumns: var share })
        {
            (lanes, columns) = (share & -share) is >= 8 and var together ? (Math.Min(lanes, together), columns) : (lanes, 1);
        }

        return new(StoredWay.Split, width, rows, parts, SumPass(shape.Format, shape.K, parts, lanes).Program.Lanes, inside, Math.Max(1, Math.Min(columns, 8 / rows)));
    }

    // A gradient of m rows in `parts` parts at most, its invocations each holding `sums` sums at most (as many as the type's
    // program gives values at a time, for each row).
    private StoredChoice SplitOf(in StoredShape shape, int parts, int sums, bool inside = false)
    {
        int rows = StoredRowsFor(shape.M);
        return new(StoredWay.Split, Width, rows, LargestPowerOfTwo(Math.Min(Math.Min(parts, Width), Math.Min(shape.N, StoredParts ?? int.MaxValue))),
            shape.Format.Program(Math.Max(1, sums / rows), shape.K)!.Lanes, inside);
    }

    // Formula: few rows in parts; else an invocation an output while the rows of x fill less than half a tile, then tiles, at the
    // device's width. A gradient's sums in parts: more of them for one row, which has fewer invocations. Beside a float32 kernel
    // of another order (not `ordered`): its panels, or parts.
    private StoredChoice StoredFormula(in StoredShape shape, bool ordered)
    {
        if (Sums(shape))
        {
            return SumPass(shape.Format, shape.K, 8, StoredFormat.MaxLanes).Steps > 0 ? SumsOf(shape, Width, 8, 4) : SumsOf(shape, Width, VulkanKernels.StoredSumCount, 4);
        }

        if (!ordered)
        {
            return new(StoredWay.Panels, Width);
        }

        int edge = VulkanKernels.MatPer * VulkanKernels.MatSide(Width);
        if (shape.M >= edge / 2)
        {
            foreach (int depth in StoredDepths(Width))
            {
                var tile = new StoredChoice(StoredWay.Tile, Width, 1, depth);
                if (StoredValid(tile, shape))
                {
                    return tile;
                }
            }
        }

        return Splits(shape) && SplitOf(shape, shape.M == 1 ? Width / 2 : Width / 8, 32) is var split && StoredValid(split, shape) ? split
            : new(StoredWay.Direct, Width, StoredRowsFor(shape.M), 0, shape.Transposed ? 1 : 64);
    }

    // Rows of x an invocation takes: the most of 1, 2, 4 and 8 that m fills.
    private static int StoredRowsFor(int m) => Math.Min(8, LargestPowerOfTwo(m));

    // The terms a tile may stage a step at a width, most first: those whose two operands fit the device's workgroup memory.
    private IEnumerable<int> StoredDepths(int width)
    {
        for (int depth = 64; depth >= 16; depth /= 2)
        {
            if (VulkanKernels.StoredTileBytes(width, depth) <= Limits.SharedBytes)
            {
                yield return depth;
            }
        }
    }

    // What a shape's measurement tries (only what goes beside a float32 kernel of another order unless `ordered`).
    private IEnumerable<StoredChoice> StoredCandidates(StoredShape shape, bool ordered)
    {
        var all = new List<StoredChoice>();
        int edge = VulkanKernels.MatPer * VulkanKernels.MatSide(Width);
        bool splits = Splits(shape);
        if (Sums(shape))
        {
            // Many invocations an output keep the device busy where outputs are few, outputs side by side share x's values where
            // they are many. All add in one order, and nothing else is tried beside them. Few candidates: each is a kernel the
            // driver builds first, and the type's small tables are tried inside the kernel in the first of a width alone.
            foreach (int width in CandidateWidths.Where(w => w <= Width).OrderByDescending(w => w).Take(2))
            {
                all.Add(SumsOf(shape, width, 8, 4));
                if (TablesMeasured(shape))
                {
                    all.Add(SumsOf(shape, width, 8, 4, inside: true));
                }

                all.Add(SumsOf(shape, width, 16, 8, 32));
            }

            // Half the invocations with twice the sums: the largest kernel to build, which many outputs alone repay.
            if (shape.N >= ManyOutputs)
            {
                all.Add(SumsOf(shape, Width, 8, 8, 32));
            }

            var few = shape;
            return all.Where(c => StoredValid(c, few));
        }

        if (splits)
        {
            // Values decoded together share a block's work, parts keep the device busy; the sums an invocation holds are its registers.
            foreach (int sums in (ReadOnlySpan<int>)[32, 64, 16])
            {
                for (int parts = Width / 2; parts >= 8; parts /= 4)
                {
                    all.Add(SplitOf(shape, parts, sums));
                    if (TablesMeasured(shape))
                    {
                        all.Add(SplitOf(shape, parts, sums, inside: true));
                    }
                }
            }
        }

        if (!ordered)
        {
            all.Add(new(StoredWay.Panels, Width));
            var any = shape;
            return all.Where(c => StoredValid(c, any));
        }

        if (shape.M < 2 * edge)
        {
            // In one order, a transposed product adds along n, one invocation a run of values, so few together keep more of the
            // device busy.
            foreach (int lanes in splits ? (ReadOnlySpan<int>)[1] : shape.Transposed ? [1, 2, 4, 16, 64] : [64, 32])
            {
                all.Add(new(StoredWay.Direct, Width, StoredRowsFor(shape.M), 0, lanes));
                if (TablesMeasured(shape))
                {
                    all.Add(new(StoredWay.Direct, Width, StoredRowsFor(shape.M), 0, lanes, Inside: true));
                }
            }
        }

        if (shape.M >= 4)
        {
            // The device's own width first: the tuning's budget may end before the last candidate is tried.
            foreach (int width in CandidateWidths.OrderBy(w => w != Width))
            {
                all.AddRange(StoredDepths(width).Take(2).Select(depth => new StoredChoice(StoredWay.Tile, width, 1, depth)));
            }
        }

        all.Add(new(StoredWay.Panels, Width));
        var kept = shape;
        return all.Where(c => StoredValid(c, kept));
    }

    // Whether a shape's measurement tries the type's small tables inside the kernel too: which is faster, by several times for
    // few rows, is the device's (a table inside may be the invocation's own memory, or constants read as fast as registers).
    private static bool TablesMeasured(in StoredShape shape) => StoredTableEntries is null && shape.Format.SmallTables;

    // Whether a choice (a stored one too) can run here.
    private bool StoredValid(StoredChoice choice, in StoredShape shape)
    {
        if (Array.IndexOf(CandidateWidths, choice.Width) < 0)
        {
            return false;
        }

        switch (choice.Way)
        {
            case StoredWay.Direct:
                return choice.Rows is >= 1 and <= 8 && choice.Lanes >= 1;
            case StoredWay.Tile:
                int edge = VulkanKernels.MatPer * VulkanKernels.MatSide(choice.Width);
                return choice.Depth is 16 or 32 or 64 && VulkanKernels.StoredTileBytes(choice.Width, choice.Depth) <= Limits.SharedBytes && MatFits(edge, shape.M, shape.Outputs);
            case StoredWay.Panels:
                return PanelsFit(shape);
            case StoredWay.Split:
                return choice.Rows is >= 1 and <= 8 && choice.Depth > 1 && (shape.Transposed ? choice.Depth <= Math.Min(choice.Width, StoredParts ?? int.MaxValue)
                    : choice.Depth <= VulkanKernels.StoredSumCount && SumPass(shape.Format, shape.K, choice.Depth, choice.Lanes).Steps > 0);
            default:
                return false;
        }
    }

    private void RunStoredProduct(StoredChoice choice, in StoredShape shape, int product, Storage x, Storage weight, Storage? scales, Storage? zeros, Storage y)
    {
        if (choice.Way == StoredWay.Panels)
        {
            RunPanels(shape, product, x, weight, scales, zeros, y);
            return;
        }

        var (format, transposed, m, n, k, _) = shape;
        var layout = shape.Layout ?? default;
        bool tile = choice.Way == StoredWay.Tile, split = choice.Way == StoredWay.Split;
        int side = VulkanKernels.MatSide(choice.Width), edge = VulkanKernels.MatPer * side;
        // A tile's values fall on every invocation; a transposed product keeps its lanes' sums in registers, for each row.
        int lanes = tile ? Math.Max(1, choice.Depth * edge / (side * side)) : transposed ? Math.Min(choice.Lanes, Math.Max(1, 64 / choice.Rows)) : choice.Lanes;
        bool sums = split && !transposed;
        var (program, steps) = sums ? SumPass(format, k, choice.Depth, choice.Lanes) : (format.Program(lanes, k)!, 1);
        var form = split ? transposed ? VulkanKernels.StoredForm.TransposedSplit : VulkanKernels.StoredForm.Split : (tile, transposed) switch
        {
            (false, false) => VulkanKernels.StoredForm.Direct,
            (false, true) => VulkanKernels.StoredForm.TransposedDirect,
            (true, false) => VulkanKernels.StoredForm.Tile,
            _ => VulkanKernels.StoredForm.TransposedTile,
        };
        // The sums (a product's outputs, each with an invocation's sums of it) of every invocation the parts of a split product
        // meet by: as many at a time as workgroup memory holds.
        int each = sums ? VulkanKernels.StoredSumCount / choice.Depth : 1;
        int staged = split ? LargestPowerOfTwo(Math.Min(Math.Min(transposed ? program.Lanes : choice.Columns, choice.Depth), (int)(Limits.SharedBytes / sizeof(float) / choice.Width / each))) : 0;
        var kernel = StoredKernelOf(Spec(form, choice.Width, tile ? 1 : choice.Rows, tile || split ? choice.Depth : 0, ScaleForm(scales, layout, program.Lanes), zeros is not null, choice.Inside)
            with { Staged = staged, Steps = steps, Columns = sums ? choice.Columns : 1 }, program);
        long rowBytes = weight.ElementType.ByteCount(k), bytes = BlockBytes(weight.Length);
        Span<byte> b = stackalloc byte[40];
        for (int first = 0; first < n;)
        {
            // Transposed, the sums over each window's rows are added to dx in turn.
            var window = WindowFrom(first, n, rowBytes, bytes);
            long columns = transposed ? k : window.Count;
            var push = Rows(new Push(b).I(m).I(n).I(k).I(window.First).I(window.Count), rowBytes, window.Skip, scales, layout).Bytes;
            uint gx = tile ? Groups(columns, edge, Limits.MaxGroupsX) : sums ? Groups(columns, (long)choice.Width / choice.Depth * choice.Columns, Limits.MaxGroupsX) : split ? Groups(k / program.Lanes, choice.Width / choice.Depth, Limits.MaxGroupsX) : Groups(transposed ? k / program.Lanes : columns, choice.Width, Limits.MaxGroupsX);
            RunStored(kernel, gx, Groups(m, tile ? edge : choice.Rows, Limits.MaxGroupsY), [x], weight, scales, zeros, [y], push, window.Offset);
            first += window.Count;
        }
    }

    // ------------------------------------------------------------------ panels

    // The fewest outputs of a panel: whole blocks of the float32 kernels, and of the type along k (of its longest program, so an
    // expansion of the panel may be measured with any).
    private static long PanelUnit(in StoredShape shape) =>
        shape.Transposed ? Lcm(VulkanKernels.CoopBlock, shape.Format.Program(StoredFormat.MaxLanes, shape.K)!.BlockValues) : VulkanKernels.CoopBlock;

    // The outputs of a panel: whole units, at least one, within the panels' bytes, the panel and its part of y each in one binding.
    private int PanelOutputs(in StoredShape shape)
    {
        long unit = PanelUnit(shape), across = Math.Max(shape.Terms, shape.M) * (long)sizeof(float);
        long bytes = Math.Min(StoredPanelBytes ?? StorageHeapBytes / 256, MaxStorageBytes / across * shape.Terms * sizeof(float));
        long most = Math.Max(1, bytes / (shape.Terms * (long)sizeof(float)) / unit) * unit;
        return (int)Math.Min(most, shape.Outputs);
    }

    // Whether the smallest panel and its part of y can be bound.
    private bool PanelsFit(in StoredShape shape) =>
        Math.Min(PanelUnit(shape), shape.Outputs) * Math.Max(shape.Terms, shape.M) * sizeof(float) <= MaxStorageBytes;

    // The product over the weights expanded a panel of outputs at a time, each panel handed to the float32 kernel `product`.
    private void RunPanels(in StoredShape shape, int product, Storage x, Storage weight, Storage? scales, Storage? zeros, Storage y)
    {
        var (_, transposed, m, _, _, _) = shape;
        int outputs = shape.Outputs, terms = shape.Terms, most = PanelOutputs(shape);
        bool whole = most == outputs && !transposed;                        // one panel: the product writes y itself
        var panel = Allocate(checked(most * terms), zeroed: false);
        var part = whole ? y : Allocate(checked(m * most), zeroed: false);
        try
        {
            Span<byte> b = stackalloc byte[28];
            for (int first = 0; first < outputs; first += most)
            {
                int count = Math.Min(most, outputs - first);
                ExpandPanel(shape, weight, scales, zeros, panel, first, count, transpose: false);
                RunMatMul(product, x, panel, part, 1, m, count, new Push(b).I(1).I(m).I(count).I(terms).B(false).B(!transposed).F(0f).Bytes);
                if (!whole)
                {
                    Grid(transposed ? "columns_add" : "columns_put", (long)m * count, [part, y], new Push(b).I(m).I(count).I(first).I(outputs).Bytes);
                }
            }
        }
        finally
        {
            panel.Release();                                                // reused in queue order (Return)
            if (!whole)
            {
                part.Release();
            }
        }
    }

    // `count` outputs of the weights from `first` widened to float32 as they lie: rows of W ([count, k]), or for a transposed
    // product columns of every row ([n, count]); with `transpose` the other way round, as the float32 weights [k, n] lie.
    private void ExpandPanel(in StoredShape shape, Storage weight, Storage? scales, Storage? zeros, Storage panel, int first, int count, bool transpose)
    {
        var (firstRow, rows, from, values) = shape.Transposed ? (0, shape.N, first, count) : (first, count, 0, shape.K);
        ExpandRows(shape.Format, weight, scales, zeros, panel, firstRow, rows, from, values, shape.K, transpose, shape.Layout ?? default);
    }

    // ------------------------------------------------------------------ how a type is decoded

    // How a kernel decodes its type: the values an invocation takes at a time (few: neighbours write consecutive addresses;
    // many: a block's scale is decoded for fewer of them), whether small tables are inside it, and how many times those values
    // it takes in one pass over its row (the experts' product by address; a power of two).
    private readonly record struct Reading(int Lanes, bool Inside, int Steps = 1)
    {
        public int Code => Lanes | (Inside ? 1 << 8 : 0) | System.Numerics.BitOperations.Log2((uint)Steps) << 9;

        public static Reading Of(int code) => new(code & 0xFF, (code & (1 << 8)) != 0, 1 << (code >> 9));
    }

    // The most values a pass of the experts' product takes: what the other products of few rows hold under way at a time.
    private const int ExpertPassValues = 256;

    private static VulkanTuneKey ReadingKey(StoredFormat format, VulkanKernels.StoredForm form, bool scaled, int rows, int length, int outputs = 0) =>
        new(VulkanTuneOp.StoredReading, format.Id, (int)form, (scaled ? 1 : 0) | (StoredTableEntries is null ? 0 : 2), TuneSizes.Class(rows), TuneSizes.Class(length), outputs);

    // How to decode rows of `row` values: as known for the key, else `lanes` values at a time with the tables bound, to be
    // measured (`measure`) where the device can now and there is more than one way.
    private Reading ReadingOf(VulkanTuneKey key, StoredFormat format, long row, int lanes, out bool measure)
    {
        measure = false;
        if (StoredLanes is null && StoredSteps is null && TryTuned(key, out int code) && Reads(Reading.Of(code), format, row))
        {
            return Reading.Of(code);
        }

        measure = StoredLanes is null && StoredSteps is null && CanTune && TunesOp(key.Op) && (format.Program(StoredFormat.MaxLanes, row)!.Lanes > 2 || format.SmallTables && StoredTableEntries is null);
        var program = format.Program(StoredLanes ?? lanes, row)!;
        return new Reading(program.Lanes, false, StoredSteps is { } steps && VulkanKernels.StepsFit(program, steps, row) ? steps : 1);
    }

    private static bool Reads(Reading reading, StoredFormat format, long row) =>
        reading.Lanes > 0 && format.Program(reading.Lanes, row) is { } program && program.Lanes == reading.Lanes && (!reading.Inside || format.SmallTables && StoredTableEntries is null)
        && VulkanKernels.StepsFit(program, reading.Steps, row);

    // Measures an operation at each number of values a program of the type gives (one only where there is no other: it decodes a
    // block's scale for every value, and was never the fastest), the nearest to the formula's first, as many as the tuning's
    // budget lasts, its small tables bound and inside. It writes its output whole and reads none of it, so it
    // is run where it writes. `values`: the most of a row a pass may take, several times the program's own at the formula's
    // number of them (0: never several). `settled`: as Tune's.
    private Reading MeasureReading(VulkanTuneKey key, StoredFormat format, long row, Reading formula, Action<Reading> run, int values = 0, bool settled = true)
    {
        int fewest = format.Program(StoredFormat.MaxLanes, row)!.Lanes == 1 ? 0 : 1;
        int[] candidates = [.. Enumerable.Range(fewest, StoredFormat.LanePowers - fewest).Select(i => 1 << i)
            .OrderBy(lanes => Math.Abs(System.Numerics.BitOperations.Log2((uint)lanes) - System.Numerics.BitOperations.Log2((uint)formula.Lanes)))
            .SelectMany(lanes => PowersOfTwo(lanes == formula.Lanes ? values / lanes : 1).SelectMany(steps => new[] { new Reading(lanes, false, steps), new Reading(lanes, true, steps) }))
            .Where(reading => Reads(reading, format, row)).Select(reading => reading.Code)];
        return Reading.Of(Tune(key, candidates, formula.Code, code => run(Reading.Of(code)), settled));
    }

    // The key of a choice of where a kernel keeps its type's small tables: the type, the form, whether scaled, and the sizes.
    private static VulkanTuneKey TablesKey(StoredFormat format, VulkanKernels.StoredForm form, bool scaled, int rows, int length) =>
        new(VulkanTuneOp.StoredTables, format.Id, (int)form, scaled ? 1 : 0, TuneSizes.Class(rows), TuneSizes.Class(length));

    // The choice known for a key: false while there is none (`known` false).
    private bool TablesInside(VulkanTuneKey key, out bool known)
    {
        known = TryTuned(key, out int inside);
        return known && inside == 1;
    }

    // Measures an operation with the tables bound and inside its kernel. It writes its output whole and reads none of it, so it
    // is run where it writes.
    private bool MeasureTables(VulkanTuneKey key, Action<bool> run) => Tune(key, [0, 1], 0, c => run(c == 1)) == 1;

    // ------------------------------------------------------------------ expansions

    // Rows firstRow … + rows of W, their values from … + values (whole blocks) of k, widened into w [rows, values], or with
    // `transpose` w [values, rows].
    private void ExpandRows(StoredFormat format, Storage weight, Storage? scales, Storage? zeros, Storage w, int firstRow, int rows, int from, int values, int k,
        bool transpose, StoredScales layout)
    {
        long row = Gcd(Gcd(k, values), from == 0 ? k : from);
        var key = ReadingKey(format, transpose ? VulkanKernels.StoredForm.ExpandTransposed : VulkanKernels.StoredForm.Expand, scales is not null, rows, values);
        var reading = ReadingOf(key, format, row, transpose ? ColumnLanes : RowLanes, out bool measure);
        if (measure)
        {
            reading = MeasureExpand(key, reading, row, format, weight, scales, zeros, w, firstRow, rows, from, values, k, transpose, layout);
        }

        RunExpand(reading, row, format, weight, scales, zeros, w, firstRow, rows, from, values, k, transpose, layout);
    }

    private Reading MeasureExpand(VulkanTuneKey key, Reading formula, long row, StoredFormat format, Storage weight, Storage? scales, Storage? zeros, Storage w, int firstRow, int rows,
        int from, int values, int k, bool transpose, StoredScales layout) =>
        MeasureReading(key, format, row, formula, reading => RunExpand(reading, row, format, weight, scales, zeros, w, firstRow, rows, from, values, k, transpose, layout));

    private void RunExpand(Reading reading, long row, StoredFormat format, Storage weight, Storage? scales, Storage? zeros, Storage w, int firstRow, int rows, int from, int values, int k,
        bool transpose, StoredScales layout)
    {
        var program = format.Program(reading.Lanes, row)!;
        var kernel = StoredKernelOf(Spec(transpose ? VulkanKernels.StoredForm.ExpandTransposed : VulkanKernels.StoredForm.Expand, Width,
            scales: ScaleForm(scales, layout, program.Lanes), zeros: zeros is not null, inside: reading.Inside), program);
        long rowBytes = weight.ElementType.ByteCount(k), bytes = BlockBytes(weight.Length);
        Span<byte> b = stackalloc byte[44];
        for (int done = 0; done < rows;)
        {
            var window = WindowFrom(firstRow + done, firstRow + rows, rowBytes, bytes);
            var push = Rows(new Push(b).I(rows).I(values).I(from).I(window.First).I(window.Count).I(done), rowBytes, window.Skip, scales, layout).Bytes;
            RunStored(kernel, GridGroups((long)window.Count * (values / program.Lanes)), 1, [], weight, scales, zeros, [w], push, window.Offset);
            done += window.Count;
        }
    }

    public override void ExpandStoredKernel(Storage weight, Storage? scales, Storage? zeros, Storage w, int n, int k, StoredScales layout)
    {
        if (FormatOf(weight.ElementType) is not { } format || format.Program(1, k) is null || !Fit(w) || !FitRows(weight, scales, zeros, weight.ElementType.ByteCount(k)))
        {
            base.ExpandStoredKernel(weight, scales, zeros, w, n, k, layout);
            return;
        }

        if (n > 0 && k > 0)
        {
            ExpandRows(format, weight, scales, zeros, w, 0, n, 0, k, k, transpose: true, layout);
        }
    }

    // ------------------------------------------------------------------ the float32 product's choice

    // The kernel the float32 product of this shape runs (its measured or formula's choice, in the precision asked for): what
    // decides the order of the sums, so a stored product and the float32 one give the same bits. A shape no float32 product
    // has measured yet is measured here on a panel of the weights and kept as the float32 product's choice, which then runs
    // the same kernel; a length of x of a class already known takes its choice (TuneSizes).
    private int FloatChoice(in StoredShape shape, Storage x, Storage weight, Storage? scales, Storage? zeros)
    {
        int m = shape.M, outputs = shape.Outputs, terms = shape.Terms, variant = shape.Transposed ? 1 : 0;
        if ((long)terms * outputs * sizeof(float) > MaxStorageBytes)
        {
            return MatFormula(m, outputs, terms);                           // float32 weights no kernel here can bind: their product is the CPU's, in the same order
        }

        if (MatMulKernel is int forced)
        {
            return MatValid(WithWidth(Width, forced), m, outputs) ? WithWidth(Width, forced) : MatFormula(m, outputs, terms);
        }

        VulkanTuneKey key = new(VulkanTuneOp.MatMul, variant, 1, m, outputs, terms), mixedKey = key with { Op = VulkanTuneOp.MixedMatMul };
        int mixed = WithWidth(Width, MatMixed), chosen = Known(key, m, outputs), reduced = 0;
        bool mixable = MatValid(mixed, m, outputs);
        if (mixable)
        {
            reduced = TryTuned(mixedKey, out int decided) && decided is 0 or 1 ? decided : -1;
        }
        else if (MixedPrecision.Current != MatMulPrecision.Float32 && MixedKernel(null) is null)
        {
            ReducedPrecision.InFloat32(this, Ops.BatchedMatMul, (long)m * terms + (long)terms * outputs);
        }

        if ((chosen < 0 || reduced < 0) && CanTune)
        {
            MeasureFloat(shape, key, mixedKey, x, weight, scales, zeros, ref chosen, ref reduced);
        }

        return reduced == 1 ? mixed : chosen < 0 ? MatFormula(m, outputs, terms) : chosen;
    }

    // The choice known for a float32 product, or its class's (kept for the shape too, so the float32 product follows), or -1.
    private int Known(VulkanTuneKey key, int m, int outputs)
    {
        if (TryTuned(key, out int chosen) && MatMay(chosen, m, outputs))
        {
            return chosen;
        }

        bool asked = !Replayed;
        var kin = key with { B = TuneSizes.Class(m) };
        if (kin == key || !TryTuned(kin, out chosen) || !MatMay(chosen, m, outputs))
        {
            return -1;
        }

        // Kept only once the class's is: what it runs while it is being measured is no choice yet, and a recompute makes none.
        return asked && !Open(kin) ? Keep(key, chosen, [chosen]) : chosen;
    }

    // Measures the float32 product (and its reduced-precision kernel) over a panel of the weights laid out as it reads them.
    private void MeasureFloat(in StoredShape shape, VulkanTuneKey key, VulkanTuneKey mixedKey, Storage x, Storage weight, Storage? scales, Storage? zeros, ref int chosen, ref int reduced)
    {
        int m = shape.M, terms = shape.Terms, count = PanelOutputs(shape);
        var panel = Allocate(checked(count * terms), zeroed: false);
        var part = Allocate(checked(m * count), zeroed: true);
        try
        {
            // The float32 weights are [k, n]: b as it is for the product, bᵀ for the transposed one.
            ExpandPanel(shape, weight, scales, zeros, panel, 0, count, transpose: true);
            Span<byte> b = stackalloc byte[28];
            var push = new Push(b).I(1).I(m).I(count).I(terms).B(false).B(shape.Transposed).F(0f).Bytes;
            if (chosen < 0)
            {
                chosen = MeasureMatMul(key, MatFormula(m, count, terms), x, panel, part, 1, m, count, terms, push);
            }

            if (reduced < 0)
            {
                reduced = MeasureMixedMatMul(mixedKey, chosen, WithWidth(Width, MatMixed), x, panel, part, 1, m, count, push);
            }
        }
        finally
        {
            panel.Release();
            part.Release();
        }
    }

    // ------------------------------------------------------------------ lookups and experts

    public override void StoredGatherKernel(Storage weight, Storage? scales, Storage? zeros, Storage indices, Storage y, int count, int dim, int vocabulary, StoredScales layout)
    {
        if (FormatOf(weight.ElementType) is not { } format || format.Program(1, dim) is null || !Fit(indices, y) || !FitRows(weight, scales, zeros, weight.ElementType.ByteCount(dim)))
        {
            base.StoredGatherKernel(weight, scales, zeros, indices, y, count, dim, vocabulary, layout);
            return;
        }

        if (count <= 0 || dim <= 0)
        {
            return;
        }

        var key = ReadingKey(format, VulkanKernels.StoredForm.Gather, scales is not null, count, dim);
        var reading = ReadingOf(key, format, dim, RowLanes, out bool measure);
        if (measure)
        {
            reading = MeasureGather(key, reading, format, weight, scales, zeros, indices, y, count, dim, vocabulary, layout);
        }

        RunGather(reading, format, weight, scales, zeros, indices, y, count, dim, vocabulary, layout);
    }

    private Reading MeasureGather(VulkanTuneKey key, Reading formula, StoredFormat format, Storage weight, Storage? scales, Storage? zeros, Storage indices, Storage y, int count, int dim,
        int vocabulary, StoredScales layout) =>
        MeasureReading(key, format, dim, formula, reading => RunGather(reading, format, weight, scales, zeros, indices, y, count, dim, vocabulary, layout));

    private void RunGather(Reading reading, StoredFormat format, Storage weight, Storage? scales, Storage? zeros, Storage indices, Storage y, int count, int dim, int vocabulary,
        StoredScales layout)
    {
        var program = format.Program(reading.Lanes, dim)!;
        var kernel = StoredKernelOf(Spec(VulkanKernels.StoredForm.Gather, Width, scales: ScaleForm(scales, layout, program.Lanes), zeros: zeros is not null, inside: reading.Inside), program);
        long rowBytes = weight.ElementType.ByteCount(dim), bytes = BlockBytes(weight.Length);
        Span<byte> b = stackalloc byte[40];
        for (int first = 0; first < vocabulary;)
        {
            // Each window's dispatch writes the outputs whose row it holds.
            var window = WindowFrom(first, vocabulary, rowBytes, bytes);
            var push = Rows(new Push(b).I(count).I(dim).I(vocabulary).I(window.First).I(window.Count), rowBytes, window.Skip, scales, layout).Bytes;
            RunStored(kernel, GridGroups((long)count * (dim / program.Lanes)), 1, [], weight, scales, zeros, [indices, y], push, window.Offset);
            first += window.Count;
        }
    }

    public override void ExpertStoredMatMulKernel(Storage x, Storage offsets, ReadOnlySpan<(Storage Weight, Storage? Scales, Storage? Zeros, Storage? Bias)> experts, Storage y,
        int rows, int k, int n, StoredScales layout)
    {
        bool fit = Fit(x, offsets, y);
        foreach (var (weight, scales, zeros, bias) in experts)
        {
            fit = fit && Fit(weight) && (scales is null || Fit(scales)) && (zeros is null || Fit(zeros)) && (bias is null || Fit(bias)) && FormatOf(weight.ElementType)?.Program(1, k) is not null;
        }

        if (!fit)
        {
            base.ExpertStoredMatMulKernel(x, offsets, experts, y, rows, k, n, layout);
            return;
        }

        // The experts' choice by the first's type: a mixture's experts are of one.
        if (experts.Length == 0)
        {
            return;
        }

        var format = FormatOf(experts[0].Weight.ElementType)!;
        var key = ReadingKey(format, VulkanKernels.StoredForm.Expert, experts[0].Scales is not null, rows, k, n);
        var reading = ReadingOf(key, format, k, ColumnLanes, out bool measure);
        if (measure)
        {
            reading = MeasureExperts(key, reading, format, x, offsets, experts.ToArray(), y, rows, k, n, layout);
        }

        RunExperts(reading, x, offsets, experts, y, rows, k, n, layout);
    }

    private Reading MeasureExperts(VulkanTuneKey key, Reading formula, StoredFormat format, Storage x, Storage offsets, (Storage Weight, Storage? Scales, Storage? Zeros, Storage? Bias)[] experts,
        Storage y, int rows, int k, int n, StoredScales layout) =>
        MeasureReading(key, format, k, formula, reading => RunExperts(reading, x, offsets, experts, y, rows, k, n, layout), Addresses ? ExpertPassValues : 0);

    // One dispatch over all the experts whose weights are stored alike, read by address, where the device has addresses.
    private void RunExpertsByAddress(Reading reading, Storage x, Storage offsets, ReadOnlySpan<(Storage Weight, Storage? Scales, Storage? Zeros, Storage? Bias)> experts, Storage y,
        int rows, int k, int n, StoredScales layout)
    {
        int together = ExpertRowsTogether(rows, experts.Length);
        Span<byte> b = stackalloc byte[28];
        var storages = ArrayPool<Storage?>.Shared.Rent(VulkanKernels.ExpertAddresses * experts.Length);
        try
        {
            for (int first = 0; first < experts.Length;)
            {
                var alike = experts[first];
                int count = 0;
                while (first + count < experts.Length && experts[first + count] is var (weight, scales, zeros, bias) && ReferenceEquals(weight.ElementType, alike.Weight.ElementType)
                    && scales is null == alike.Scales is null && zeros is null == alike.Zeros is null)
                {
                    (storages[4 * count], storages[4 * count + 1], storages[4 * count + 2], storages[4 * count + 3]) = (weight, scales, zeros, bias);
                    count++;
                }

                var program = FormatOf(alike.Weight.ElementType)!.Program(reading.Lanes, k)!;
                var kernel = StoredKernelOf(Spec(VulkanKernels.StoredForm.Experts, Width, together, scales: ScaleForm(alike.Scales, layout, program.Lanes), zeros: alike.Zeros is not null,
                    inside: reading.Inside, steps: reading.Steps), program);
                var push = Rows(new Push(b).I(k).I(n), alike.Weight.ElementType.ByteCount(k), 0, alike.Scales, layout).Bytes;
                DispatchExperts(kernel.Kernel, x, offsets, kernel.Tables, y, storages.AsSpan(0, 4 * count), first, rows, n, together, push);
                first += count;
            }
        }
        finally
        {
            ArrayPool<Storage?>.Shared.Return(storages, clearArray: true);
        }
    }

    private void RunExperts(Reading reading, Storage x, Storage offsets, ReadOnlySpan<(Storage Weight, Storage? Scales, Storage? Zeros, Storage? Bias)> experts, Storage y, int rows, int k, int n,
        StoredScales layout)
    {
        if (Addresses)
        {
            RunExpertsByAddress(reading, x, offsets, experts, y, rows, k, n, layout);
            return;
        }

        var dispatches = ExpertSizes(offsets, experts.Length);
        Span<byte> b = stackalloc byte[36];
        var bindings = new StoredBinding();
        Span<Storage> storages = bindings;
        for (int e = 0; e < experts.Length; e++)
        {
            var (weight, scales, zeros, bias) = experts[e];
            var program = FormatOf(weight.ElementType)!.Program(reading.Lanes, k)!;
            var kernel = StoredKernelOf(Spec(VulkanKernels.StoredForm.Expert, Width, scales: ScaleForm(scales, layout, program.Lanes), zeros: zeros is not null, inside: reading.Inside), program);
            int count = 0;
            foreach (var s in (ReadOnlySpan<Storage?>)[x, offsets, weight, kernel.Tables, scales, zeros, bias ?? x, y])      // an absent bias binds x, never read
            {
                if (s is not null)
                {
                    storages[count++] = s;
                }
            }

            var push = Rows(new Push(b).I(e).I(k).I(n).B(bias is not null), weight.ElementType.ByteCount(k), 0, scales, layout).Bytes;
            DispatchIndirect(kernel.Kernel, dispatches, 12L * e, storages[..count], push);
        }
    }

    // ------------------------------------------------------------------ key/value caches

    public override void KeyValueWriteStoredKernel(Storage source, Storage cache, Storage position, int heads, int steps, int capacity, int dim, ElementType type)
    {
        if (type.Encoder is not { } encoder || FormatOf(type) is not { } format || !Fit(source, cache, position) || type.RowValues(dim) % encoder.BlockValues != 0)
        {
            base.KeyValueWriteStoredKernel(source, cache, position, heads, steps, capacity, dim, type);
            return;
        }

        if (heads <= 0 || steps <= 0 || dim <= 0)
        {
            return;
        }

        bool inside = false;
        if (StoredTableEntries is null && StoredFormat.HasSmall(encoder))
        {
            var key = TablesKey(format, VulkanKernels.StoredForm.CacheWrite, false, heads * steps, dim);
            inside = TablesInside(key, out bool known);
            if (!known && CanTune && ReadyWithin(CacheWriteOf(true, encoder).Kernel, wait: false) & ReadyWithin(CacheWriteOf(false, encoder).Kernel))   // both begun at once
            {
                inside = MeasureCacheWrite(key, encoder, source, cache, position, heads, steps, capacity, dim, type);
            }
        }

        if (!ReadyWithin(CacheWriteOf(inside, encoder).Kernel))
        {
            base.KeyValueWriteStoredKernel(source, cache, position, heads, steps, capacity, dim, type);   // the same bytes, by the CPU, until the driver has built it
            return;
        }

        RunCacheWrite(inside, encoder, source, cache, position, heads, steps, capacity, dim, type);
    }

    private StoredProgram CacheWriteOf(bool inside, BlockProgram encoder) => StoredKernelOf(Spec(VulkanKernels.StoredForm.CacheWrite, Width, inside: inside), encoder);

    private bool MeasureCacheWrite(VulkanTuneKey key, BlockProgram encoder, Storage source, Storage cache, Storage position, int heads, int steps, int capacity, int dim, ElementType type) =>
        MeasureTables(key, inside => RunCacheWrite(inside, encoder, source, cache, position, heads, steps, capacity, dim, type));

    private void RunCacheWrite(bool inside, BlockProgram encoder, Storage source, Storage cache, Storage position, int heads, int steps, int capacity, int dim, ElementType type)
    {
        int group = VulkanKernels.StoredWriteBlocks(encoder.BlockBytes), blocks = type.RowValues(dim) / encoder.BlockValues, groups = blocks / group, rest = blocks % group;
        var kernel = CacheWriteOf(inside, encoder);
        Span<byte> b = stackalloc byte[28];
        var push = new Push(b).I(heads).I(steps).I(capacity).I(dim).I(type.RowWords(dim)).I(groups).I(rest).Bytes;
        uint count = GridGroups((long)heads * steps * (groups + (rest > 0 ? 1 : 0)));
        Dispatch(kernel.Kernel, count, 1, 1, kernel.Tables is { } tables ? [source, tables, cache, position] : [source, cache, position], push);
    }

    public override void KeyValueExpandStoredKernel(Storage cache, Storage y, int rows, int dim, ElementType type)
    {
        int values = type.RowValues(Math.Max(1, dim));
        if (FormatOf(type) is not { } format || format.Program(1, values) is null || !Fit(cache, y))
        {
            base.KeyValueExpandStoredKernel(cache, y, rows, dim, type);
            return;
        }

        if (rows <= 0 || dim <= 0)
        {
            return;
        }

        var key = ReadingKey(format, VulkanKernels.StoredForm.CacheExpand, false, rows, dim);
        var reading = ReadingOf(key, format, values, RowLanes, out bool measure);
        if (measure)
        {
            reading = MeasureCacheExpand(key, reading, format, cache, y, rows, dim, type);
        }

        RunCacheExpand(reading, format, cache, y, rows, dim, type);
    }

    private Reading MeasureCacheExpand(VulkanTuneKey key, Reading formula, StoredFormat format, Storage cache, Storage y, int rows, int dim, ElementType type) =>
        MeasureReading(key, format, type.RowValues(dim), formula, reading => RunCacheExpand(reading, format, cache, y, rows, dim, type));

    private void RunCacheExpand(Reading reading, StoredFormat format, Storage cache, Storage y, int rows, int dim, ElementType type)
    {
        var program = format.Program(reading.Lanes, type.RowValues(dim))!;
        var kernel = StoredKernelOf(Spec(VulkanKernels.StoredForm.CacheExpand, Width, inside: reading.Inside), program);
        Span<byte> b = stackalloc byte[16];
        var push = Rows(new Push(b).I(rows).I(dim), 4L * type.RowWords(dim), 0, null, default).Bytes;
        RunStored(kernel, GridGroups((long)rows * ((dim + program.Lanes - 1) / program.Lanes)), 1, [], cache, null, null, [y], push, 0);
    }

    public override void AttentionStoredKernel(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead,
        int steps, int capacity, int dim, float scale, bool tiled, ElementType type, AttentionVariant variant = default)
    {
        if (dim <= 0 || dim > VulkanKernels.AttentionMaxDim || steps <= 0 || !Fit(q, keys, values, position, y)
            || FormatOf(type) is not { } format || CacheOf(format, type.RowValues(dim), new Reading(KeyLanes, false)) is null)
        {
            base.AttentionStoredKernel(q, keys, values, position, y, heads, rowsPerHead, steps, capacity, dim, scale, tiled, type, variant);
            return;
        }

        if (heads <= 0 || rowsPerHead <= 0)
        {
            return;
        }

        long row = type.RowValues(dim);
        var key = new VulkanTuneKey(VulkanTuneOp.StoredReading, format.Id, (tiled ? TiledAttentionForm : AttentionForm) + (StoredTableEntries is null ? 0 : 64),
            TuneSizes.Class(heads * rowsPerHead), TuneSizes.Class(steps), TuneSizes.Class(capacity), dim, variant.Window > 0 && variant.Window < capacity ? variant.Window : 0);
        var reading = ReadingOf(key, format, row, KeyLanes, out bool measure);
        if (measure)
        {
            reading = MeasureAttention(key, reading, format, q, keys, values, y, heads, rowsPerHead, steps, capacity, dim, scale, tiled, type, variant);
        }

        AttendStored(reading, format, q, keys, values, position, y, heads, rowsPerHead, steps, capacity, dim, scale, tiled, type, variant);
    }

    // The attention kernels' numbers beside the forms' (StoredReading).
    private const int AttentionForm = 32, TiledAttentionForm = 33;

    // How to decode the keys, measured over a nearly full cache, as attention's other choices are; those (its splits, the tiled
    // kernel), the same whichever way it decodes, are settled first, outside the timing.
    private Reading MeasureAttention(VulkanTuneKey key, Reading formula, StoredFormat format, Storage q, Storage keys, Storage values, Storage y, int heads, int rowsPerHead,
        int steps, int capacity, int dim, float scale, bool tiled, ElementType type, AttentionVariant variant)
    {
        var full = Allocate(1, zeroed: false);
        try
        {
            Fill(full, 1, Math.Max(0, capacity - steps));
            void Run(Reading reading) => AttendStored(reading, format, q, keys, values, full, y, heads, rowsPerHead, steps, capacity, dim, scale, tiled, type, variant);
            bool settled = Settle(key, () => Run(formula));
            return MeasureReading(key, format, type.RowValues(dim), formula, Run, settled: settled);
        }
        finally
        {
            full.Release();
        }
    }

    private void AttendStored(Reading reading, StoredFormat format, Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead,
        int steps, int capacity, int dim, float scale, bool tiled, ElementType type, AttentionVariant variant)
    {
        var cache = CacheOf(format, type.RowValues(dim), reading)!;
        Span<Storage> storages = cache.Tables is { } tables ? [q, keys, values, tables, position, y] : [q, keys, values, position, y];
        int variantId = format.Id & ~7;                                    // Attend's formats: the type's number, plus 3 with a window
        if (!tiled)
        {
            Attend(cache.Decode, variantId, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return;
        }

        bool windowed = variant.Window > 0 && variant.Window < capacity;
        int fallback = rowsPerHead >= VulkanKernels.TiledAttentionRows(Width) ? WithWidth(Width, TiledKernel) : WithWidth(Width, TiledDecode), choice = fallback;
        if (TiledAttentionKernel is bool forced)
        {
            choice = WithWidth(Width, forced ? TiledKernel : TiledDecode);
        }
        else
        {
            var key = new VulkanTuneKey(VulkanTuneOp.StoredAttention, variantId, TuneSizes.Class(heads * rowsPerHead), TuneSizes.Class(rowsPerHead), TuneSizes.Class(steps),
                TuneSizes.Class(capacity), dim, windowed ? variant.Window : 0);
            if (TryTuned(key, out int known) && RowsChoiceValid(known))
            {
                choice = known;
            }
            else if (CanTune)
            {
                choice = TuneStoredAttention(key, cache, variantId, storages.ToArray(), fallback, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            }
        }

        RunStoredAttention(choice, cache, variantId, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
    }

    // Measures the tiled kernel at each candidate width and the decoding kernel over a nearly full cache, as TuneRowsAttention
    // does; the decoding kernel's own choice (its splits) is settled first, outside the timing.
    private int TuneStoredAttention(VulkanTuneKey key, StoredCacheKernels cache, int variantId, Storage[] storages, int fallback, int heads, int rowsPerHead, int steps,
        int capacity, int dim, float scale, AttentionVariant variant)
    {
        if (!TunesOp(key.Op))
        {
            return fallback;                                                   // IDRAK_VULKAN_TUNE_OPS leaves this one out
        }

        int[] candidates = [.. CandidateWidths.Select(w => WithWidth(w, TiledKernel)), WithWidth(Width, TiledDecode)];
        var lengths = new int[storages.Length];
        (lengths[^2], lengths[^1]) = (1, storages[^1].Length);
        int chosen = fallback;
        WithScratch(lengths, scratch =>
        {
            Fill(scratch[^2], 1, Math.Max(0, capacity - steps));
            var bound = new Storage[storages.Length];
            for (int i = 0; i < bound.Length; i++)
            {
                bound[i] = scratch[i] ?? storages[i];
            }

            void Run(int c) => RunStoredAttention(c, cache, variantId, bound, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            bool settled = Settle(key, WithWidth(Width, TiledDecode), fallback, Run);
            chosen = Tune(key, candidates, fallback, Run, settled);
        });
        return chosen;
    }

    // Attention over many rows of a stored cache with `choice`: the decoding kernel, or the tiled one at its width.
    private void RunStoredAttention(int choice, StoredCacheKernels cache, int variantId, Span<Storage> storages, int heads, int rowsPerHead, int steps, int capacity, int dim,
        float scale, AttentionVariant variant)
    {
        if ((choice & Rest) == TiledDecode)
        {
            Attend(cache.Decode, variantId, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return;
        }

        int width = WidthOf(choice), rowsPerBlock = VulkanKernels.TiledAttentionRows(width);
        long blocks = (long)heads * ((rowsPerHead + rowsPerBlock - 1) / rowsPerBlock);
        Span<byte> b = stackalloc byte[32];
        var push = new Push(b).I(heads).I(rowsPerHead).I(steps).I(capacity).I(dim).F(scale).I(variant.Window).F(variant.Softcap).Bytes;
        RunAt(cache.Tiled, width, RowGroups(blocks), 1, 1, storages, push);
    }

    // A type's attention kernels, by the names Attend and RunAt take (GeneratedAt builds them at a width), and the storage of
    // the tables they bind (null: none).
    private sealed record StoredCacheKernels(string Decode, string Tiled, Storage? Tables);

    private readonly ConcurrentDictionary<(string Signature, int Lanes, int Inline), StoredCacheKernels> _storedCaches = new();
    private readonly ConcurrentDictionary<string, (VulkanKernels.StoredCache Cache, bool Tiled)> _generated = new(StringComparer.Ordinal);
    private readonly ConcurrentDictionary<(string Name, int Width, int Butterfly), VulkanKernel> _generatedKernels = new();

    // The attention kernels over a cache whose rows hold `values` values of a type, decoding as `reading` says, or null when
    // they are not whole blocks.
    private StoredCacheKernels? CacheOf(StoredFormat format, int values, Reading reading)
    {
        if (format.Program(reading.Lanes, values) is not { } lanes || format.Program(1, values) is not { } single)
        {
            return null;
        }

        int inline = TableEntries(reading.Inside);
        var key = (lanes.Signature, lanes.Lanes, inline);
        if (_storedCaches.TryGetValue(key, out var known))
        {
            return known;
        }

        var cache = new VulkanKernels.StoredCache(lanes, single, format.UnitValues, format.UnitBytes, inline, _declareFloats, _flushes);
        string name = $"stored_attention_{lanes.Signature}_{format.UnitValues}_{lanes.Lanes}_{inline}";
        var kernels = new StoredCacheKernels(name, name + "_tiled", TablesOf(cache.Tables()));
        _generated[kernels.Decode] = (cache, false);
        _generated[kernels.Tiled] = (cache, true);
        return _storedCaches.GetOrAdd(key, kernels);
    }

    // A kernel made for a type (CacheOf) at a width and butterfly, kept with this backend; null when `name` is none of them.
    private VulkanKernel? GeneratedAt(string name, int width, int butterfly)
    {
        if (!name.StartsWith("stored_", StringComparison.Ordinal) || !_generated.TryGetValue(name, out var made))
        {
            return null;
        }

        return _generatedKernels.GetOrAdd((name, width, butterfly), static (key, from) =>
        {
            var k = VulkanKernels.StoredAttention(key.Name, from.Cache, from.Tiled, key.Width, key.Butterfly);
            return new VulkanKernel(k.Words, k.Bindings, k.PushBytes, k.Name, k.Writes);
        }, made);
    }
}
