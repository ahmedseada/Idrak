// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Idrak.Gpu.Abstractions;
using Idrak.Gpu.Cuda;

namespace Idrak.Gpu.Hip;

// Weights and key/value caches kept as stored, of any element type that describes its blocks (ElementType.Decoder, and
// Encoder where values are written): every operation of Backend.Stored.cs on GCN kernels Idrak writes at run time around
// the type's program (GcnStoredKernels, GcnKernels.Stored.cs, .StoredAttention.cs) and loads as it loads a plug-in's
// (HipBackend.Plugins.cs: assembled by Idrak's assembler for the device's target, kept in the kernel cache, unloaded with
// the backend). A type without a description and one whose program does not fit the device's registers even one value at a
// time are refused before anything is kept as stored (SupportsStoredType), so a load makes them float32; sizes past the
// kernels' 32-bit offsets take the host fallback, as every other operation does, and so does everything while
// IDRAK_HIP_KERNELS turns the library's kernels off. An app's kernel for a type (Kernels.RegisterFor) is chosen before any
// of these is called.
//
// The product sums in the order the float32 product takes for the same sizes (FewRowOrder), so weights kept as stored
// give the bits their expansion would. How many values are decoded at a time is measured on the device for each shape
// (HipBackend.Tuning.cs), from the choice made for the program (GcnStoredKernels), unless a setting gives it.
internal sealed unsafe partial class HipBackend : IGcnStoredHost
{
    /// <summary>The setting for the values the stored types' kernels decode at a time, at most (a power of two; unset: by the type, the shape and the device's own timings).</summary>
    internal const string StoredLanesVariable = "IDRAK_HIP_STORED_LANES";

    /// <summary>The setting for the depth of a tiled stored product's tile (16 to 128; unset: by the device's local memory).</summary>
    internal const string StoredDepthVariable = "IDRAK_HIP_STORED_DEPTH";

    /// <summary>The setting for the rows up to which a stored product decodes as it multiplies (0: always through tiles, where the sums' order allows).</summary>
    internal const string StoredRowsVariable = "IDRAK_HIP_STORED_ROWS";

    /// <summary>The setting for the operations of the longest encoder a cache is written with straight, a longer one as loops (0: always loops; unset: loops where they are at most a third as long).</summary>
    internal const string StoredStraightVariable = "IDRAK_HIP_STORED_STRAIGHT";

    /// <summary>The setting that keeps the stored types' kernels to aligned reads and writes (0, false or off), for a device or driver that refuses others.</summary>
    internal const string StoredUnalignedVariable = "IDRAK_HIP_UNALIGNED";

    /// <summary>The settings of the stored types' kernels, each read from the text its variable holds (null or no whole number: unset).</summary>
    internal static GcnStoredSettings StoredSettings(string? lanes, string? depth, string? rows, string? unaligned, string? straight = null)
    {
        static int? Number(string? text, int least) =>
            int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out int value) && value >= least ? value : null;
        return new() { Lanes = Number(lanes, 1), Depth = Number(depth, 1), FewRows = Number(rows, 0), Unaligned = KernelsSettingReason(unaligned) is null, Straight = Number(straight, 0) };
    }

    private GcnStoredKernels? _stored;
    private readonly List<Storage> _storedTables = [];

    // The kernels for a type's blocks, or null: the type does not describe them, or the library's kernels are unavailable.
    private GcnStoredKernels? StoredKernels(ElementType type)
    {
        if (type.Decoder is null || KernelSet is null)
        {
            return null;
        }

        if (Volatile.Read(ref _stored) is { } made)
        {
            return made;
        }

        var kernels = new GcnStoredKernels(this, StoredSettings(Environment.GetEnvironmentVariable(StoredLanesVariable), Environment.GetEnvironmentVariable(StoredDepthVariable),
            Environment.GetEnvironmentVariable(StoredRowsVariable), Environment.GetEnvironmentVariable(StoredUnalignedVariable), Environment.GetEnvironmentVariable(StoredStraightVariable)));
        return Interlocked.CompareExchange(ref _stored, kernels, null) ?? kernels;
    }

    /// <summary>Whether the type describes its blocks and the kernels written from the description fit this device's registers.</summary>
    public override bool SupportsStoredType(ElementType type) => base.SupportsStoredType(type) && StoredKernels(type)?.Supports(type) == true;

    (int X, int Y) IGcnStoredHost.MostBlocks => (DeviceLimits.MaxGridDimX, DeviceLimits.MaxGridDimY);

    int IGcnStoredHost.LocalMemory => DeviceLimits.SharedMemoryPerBlock;

    bool IGcnStoredHost.Named => Profiling;

    ulong IGcnStoredHost.Keep(int[] words)
    {
        var storage = Allocate(words.Length, zeroed: false);
        Upload(MemoryMarshal.Cast<int, float>(words.AsSpan()), storage);
        lock (_storedTables)
        {
            _storedTables.Add(storage);
        }

        return P(storage);
    }

    // What the stored kernels keep between starts, beside their code objects (nothing where those are not kept).
    private HipKeptAnswers Answers
    {
        get
        {
            if (Volatile.Read(ref _answers) is { } made)
            {
                return made;
            }

            string? scope = TargetUnavailable(Name, DeviceLimits.Architecture, out var isa, out _) is null ? HipKeptAnswers.ScopeOf(isa.ToString(), CachedDevice, CachedVersions) : null;
            var answers = new HipKeptAnswers(HipKernelCache.FromEnvironment().Folder, DeviceLimits.Architecture, scope);
            return Interlocked.CompareExchange(ref _answers, answers, null) ?? answers;
        }
    }

    private HipKeptAnswers? _answers;

    string? IGcnStoredHost.Recall(string key) => Answers.Recall(key);

    void IGcnStoredHost.Remember(string key, string answer) => Answers.Remember(key, answer);

    object? IGcnStoredHost.LoadKept(string kept)
    {
        lock (_pluginLock)
        {
            return LoadKeptPlugin(kept, HipKernelCache.FromEnvironment());
        }
    }

    object? IGcnStoredHost.Load(GcnKernelSource kernel, out char exhausted, out string? kept)
    {
        (exhausted, kept) = (default, null);
        try
        {
            lock (_pluginLock)
            {
                return LoadPlugin(new GcnKernel(Encoding.UTF8.GetString(kernel.Text), kernel.Name), HipKernelCache.FromEnvironment(), mayExceedRegisters: true, out kept);
            }
        }
        catch (GcnAllocationException e)
        {
            exhausted = e.File;
            return null;
        }
    }

    bool IGcnStoredHost.Fits(GcnKernelSource kernel)
    {
        if (TargetUnavailable(Name, DeviceLimits.Architecture, out var isa, out _) is not null)
        {
            return false;
        }

        try
        {
            _ = new GcnKernel(Encoding.UTF8.GetString(kernel.Text), kernel.Name).Assemble(isa);
            return true;
        }
        catch (GcnAllocationException)
        {
            return false;
        }
    }

    void IGcnStoredHost.Launch(object kernel, int blocksX, int blocksY, ReadOnlySpan<ulong> values, string what, double flops)
    {
        if (what.Length > 0)
        {
            LabelNextLaunch(what, flops);
        }

        LaunchKernel((GcnFunction)kernel, (uint)blocksX, (uint)blocksY, values);
    }

    private static ulong At(Storage? storage) => storage is null ? 0UL : P(storage);

    private static GcnStoredMatrix Stored(Storage weight, Storage? scales, Storage? zeros, int rows, int values, StoredScales layout) =>
        new(weight.ElementType, P(weight), At(scales), At(zeros), rows, values, scales is null ? default : layout);

    public override void StoredMatMulKernel(Storage x, Storage weight, Storage? scales, Storage? zeros, Storage y, int m, int n, int k, StoredScales layout)
    {
        if (m <= 0 || n <= 0)
        {
            return;
        }

        if ((long)m * k < MostProductElements && (long)m * n < MostProductElements && StoredKernels(weight.ElementType) is { } kernels)
        {
            var matrix = Stored(weight, scales, zeros, n, k, layout);
            bool sliced = FewRowOrder(m, n, k);
            ulong from = P(x), to = P(y);
            if (k > 0 && kernels.Product(from, matrix, to, m, sliced, StoredChoice(kernels, from, matrix, to, m, sliced)))
            {
                return;
            }
        }

        base.StoredMatMulKernel(x, weight, scales, zeros, y, m, n, k, layout);
    }

    // How the values of a product's shape are decoded (GcnStoredKernels.ProductLanes), timed on the device the first time it is
    // met; 0 (the program's own choice) while nothing can be timed. The program's signature names it: a type registered again
    // is another. Once it is known a call makes nothing for it (rule 77).
    private int StoredChoice(GcnStoredKernels kernels, ulong from, in GcnStoredMatrix matrix, ulong to, int m, bool sliced)
    {
        if (!Autotune || t_timing)
        {
            return 0;
        }

        var (candidates, usual) = kernels.ProductLanes(matrix, m, sliced);
        int program = int.Parse(matrix.Type.Decoder!.Signature.AsSpan(0, 7), NumberStyles.HexNumber, CultureInfo.InvariantCulture);
        var key = new TuneKey(TuneOp.HipStoredProduct, program, m, matrix.Rows, matrix.Values, matrix.Scales == 0 ? 0 : matrix.Layout.BlockColumns, matrix.Zeros == 0 ? 0 : 1);
        return TryTuned(key, candidates, usual, out int choice) ? choice : MeasureStored(key, candidates, usual, kernels, from, matrix, to, m, sliced);
    }

    // Each candidate runs the product into the output, which the chosen one writes again. Apart from StoredChoice, as
    // MeasurePacked from PackedChoice: the lambda's object is made only here.
    private int MeasureStored(TuneKey key, int[] candidates, int usual, GcnStoredKernels kernels, ulong from, GcnStoredMatrix matrix, ulong to, int m, bool sliced) =>
        Tune(key, candidates, usual, choice => kernels.Product(from, matrix, to, m, sliced, choice));

    public override void ExpandStoredKernel(Storage weight, Storage? scales, Storage? zeros, Storage w, int n, int k, StoredScales layout)
    {
        if (n > 0 && k > 0 && (StoredKernels(weight.ElementType) is not { } kernels || !kernels.Expand(Stored(weight, scales, zeros, n, k, layout), P(w))))
        {
            base.ExpandStoredKernel(weight, scales, zeros, w, n, k, layout);
        }
    }

    public override void StoredMatMulTransposedKernel(Storage g, Storage weight, Storage? scales, Storage? zeros, Storage dx, int m, int n, int k, StoredScales layout)
    {
        if (m <= 0 || n <= 0 || k <= 0)
        {
            return;
        }

        if ((long)m * k >= MostProductElements || (long)m * n >= MostProductElements || StoredKernels(weight.ElementType) is not { } kernels
            || !kernels.ProductTransposed(P(g), Stored(weight, scales, zeros, n, k, layout), P(dx), m))
        {
            base.StoredMatMulTransposedKernel(g, weight, scales, zeros, dx, m, n, k, layout);
        }
    }

    public override void StoredGatherKernel(Storage weight, Storage? scales, Storage? zeros, Storage indices, Storage y, int count, int dim, int vocabulary, StoredScales layout)
    {
        if (count > 0 && dim > 0 && (vocabulary <= 0 || StoredKernels(weight.ElementType) is not { } kernels
            || !kernels.Gather(Stored(weight, scales, zeros, vocabulary, dim, layout), P(indices), P(y), count)))
        {
            base.StoredGatherKernel(weight, scales, zeros, indices, y, count, dim, vocabulary, layout);
        }
    }

    public override void ExpertStoredMatMulKernel(Storage x, Storage offsets, ReadOnlySpan<(Storage Weight, Storage? Scales, Storage? Zeros, Storage? Bias)> experts, Storage y,
        int rows, int k, int n, StoredScales layout)
    {
        if (rows <= 0 || n <= 0 || experts.IsEmpty)
        {
            return;
        }

        if (k <= 0 || (long)rows * k >= MostProductElements || (long)rows * n >= MostProductElements || !ExpertsByRuns(x, offsets, experts, y, rows, k, n, layout))
        {
            base.ExpertStoredMatMulKernel(x, offsets, experts, y, rows, k, n, layout);     // every expert's rows again, those a launch wrote too
        }
    }

    // The experts of a layer whose addresses go on the stack (32 bytes each); a layer of more takes an array.
    private const int MostExpertsOnStack = 256;

    // A launch's experts are stored alike: one type, scales and zero points in each or in none. Experts that differ take a
    // launch for each run of them that is alike. False where a type has no kernel here.
    private bool ExpertsByRuns(Storage x, Storage offsets, ReadOnlySpan<(Storage Weight, Storage? Scales, Storage? Zeros, Storage? Bias)> experts, Storage y,
        int rows, int k, int n, StoredScales layout)
    {
        foreach (var (weight, _, _, _) in experts)
        {
            if (StoredKernels(weight.ElementType) is null)
            {
                return false;
            }
        }

        Span<(ulong, ulong, ulong, ulong)> addresses = experts.Length <= MostExpertsOnStack
            ? stackalloc (ulong, ulong, ulong, ulong)[experts.Length] : new (ulong, ulong, ulong, ulong)[experts.Length];
        for (int first = 0, end; first < experts.Length; first = end)
        {
            var (like, likeScales, likeZeros, _) = experts[first];
            for (end = first; end < experts.Length; end++)
            {
                var (weight, scales, zeros, bias) = experts[end];
                if (!ReferenceEquals(weight.ElementType, like.ElementType) || scales is null != likeScales is null || zeros is null != likeZeros is null)
                {
                    break;
                }

                addresses[end] = (P(weight), At(scales), At(zeros), At(bias));
            }

            if (!StoredKernels(like.ElementType)!.Experts(P(x), P(offsets), Stored(like, likeScales, likeZeros, n, k, layout), addresses[first..end], P(y), rows,
                    first, experts.Length))
            {
                return false;
            }
        }

        return true;
    }

    public override void KeyValueWriteStoredKernel(Storage source, Storage cache, Storage position, int heads, int steps, int capacity, int dim, ElementType type)
    {
        if (heads > 0 && steps > 0 && dim > 0 && (type.Encoder is null || KernelSet is null || StoredKernels(type) is not { } kernels
            || !kernels.Write(type, P(source), P(cache), P(position), heads, steps, capacity, dim)))
        {
            base.KeyValueWriteStoredKernel(source, cache, position, heads, steps, capacity, dim, type);
        }
    }

    public override void KeyValueExpandStoredKernel(Storage cache, Storage y, int rows, int dim, ElementType type)
    {
        if (rows > 0 && dim > 0 && (StoredKernels(type) is not { } kernels || !kernels.ExpandRows(type, P(cache), P(y), rows, dim)))
        {
            base.KeyValueExpandStoredKernel(cache, y, rows, dim, type);
        }
    }

    // An attention kernel over a type's blocks with its programs' tables.
    private readonly record struct StoredAttentionFunction(GcnFunction Function, ulong KeyTables, ulong ValueTables);

    // The kernel for heads of `dim` values, `rows` query rows a block (1: attention_decode_f32's form), or null: the type
    // does not describe its blocks, a head past the kernels' slots, a block past the device's local memory.
    private StoredAttentionFunction? StoredAttentionKernel(ElementType type, int dim, int rows)
    {
        int most = rows == 1 ? GcnKernels.AttentionMaxDim : GcnKernels.AttentionTiledMaxDim, lds = rows == 1 ? GcnKernels.AttentionLdsBytes : GcnKernels.AttentionTiledLdsBytes(rows);
        return dim >= 1 && dim <= most && lds <= DeviceLimits.SharedMemoryPerBlock && StoredKernels(type)?.AttentionKernel(type, dim, rows) is { } ready
            ? new((GcnFunction)ready.Kernel, ready.Tables, ready.MoreTables)
            : null;
    }

    public override void AttentionStoredKernel(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead,
        int steps, int capacity, int dim, float scale, bool tiled, ElementType type, AttentionVariant variant = default)
    {
        if (tiled && TiledAttention(q, keys, values, position, y, null, heads, rowsPerHead, steps, capacity, dim, scale, variant, type))
        {
            return;
        }

        if (StoredAttentionKernel(type, dim, 1) is not { } function || !CacheAttention(GcnKernels.StoredAttentionKernel, q, keys, values, null, null, position, y, null, heads,
                rowsPerHead, steps, capacity, dim, scale, type.RowWords(dim), variant, stored: function))
        {
            base.AttentionStoredKernel(q, keys, values, position, y, heads, rowsPerHead, steps, capacity, dim, scale, tiled, type, variant);
        }
    }
}
