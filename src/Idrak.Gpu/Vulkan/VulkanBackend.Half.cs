// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;

namespace Idrak.Gpu.Vulkan;

// The float16 key/value cache (IHalfKeyValueBackend): each key and value rounded once to float16 as it is written, two to
// a word of the cache's rows ([heads, capacity, dim / 2] words), and every attention over the cache reading those words as
// stored, each value widened only in a register (staged as the cache's words where a kernel stages): no path makes a
// wider copy of the cache. The kernels (VulkanKernels.Half.cs) are the float32 cache's in their float16 form, the same
// arithmetic in the same order over the widened values, and take the same measured choices under keys of their own:
// - the write (kv_write_h): round to nearest even by integer operations, the CPU's bits on every device; the fused
//   norm/rope pass writes the cache the same way (norm_rope_heads_h, VulkanBackend.Fused.cs);
// - decoding (attention_decode_h): its splits measured per shape and merged by attention_combine, as the float32 cache's;
// - prompts (attention_tiled_h): the tiled kernel at each candidate width against the decoding kernel, measured;
// - everything else (attention_spans_h): image spans from tables, causal ranges from the position with a window, capped
//   scores and a position bias, query heads sharing a cache row; its width measured.
// Every head size the float32 cache's kernels take (even, up to AttentionMaxDim) is held. Nothing needs an optional
// feature (the words are 32-bit; UnpackHalf2x16 is GLSL.std.450's), so the floor (IDRAK_VULKAN_HIDE=plain) holds the cache
// too. Each kernel is kept in a slot of its form, width and reductions (a fixed array made with the backend), built the
// first time it runs: no kernel is looked up by name.
//
// A lane beside them where the device has float16 cooperative matrices (IDRAK_VULKAN_HIDE=coop.f16 or coop hides it):
// the matrix units' attention (VulkanKernels.HalfCoop.cs), a kernel per head-size class in the device's matrix shape,
// measured against the SIMT kernels for decoding (with its own splits, merged by attention_combine) and for prompts. And
// one for the float32 cache's prompts where the device has bfloat16 cooperative matrices (IDRAK_VULKAN_HIDE=coop.bf16 or
// coop hides it): every operand as three exact bfloat16 terms (VulkanKernels.FloatCoop.cs). The SIMT kernels come first
// in every measurement (the default); a lane is taken only where measured faster.
internal sealed partial class VulkanBackend : IHalfKeyValueBackend
{
    // The kernel an attention dispatch runs (Attend, the tiled and row passes): a generated kernel by its name (the
    // float32 cache's), or a float16 cache kernel by its form.
    private readonly record struct AttentionKernel(string? Name, VulkanKernels.HalfForm Form)
    {
        public static implicit operator AttentionKernel(string name) => new(name, default);

        public static AttentionKernel Half(VulkanKernels.HalfForm form) => new(null, form);
    }

    // Widths a kernel is built for (MinWidth to MaxWidth, powers of two), and the float16 cache's kernels: a slot per
    // form, width and reduction (subgroup butterflies or workgroup memory alone).
    private static readonly int WidthClasses = BitOperations.Log2(VulkanKernels.MaxWidth) - BitOperations.Log2(VulkanKernels.MinWidth) + 1;
    private readonly VulkanKernel?[] _halfKernels = new VulkanKernel?[VulkanKernels.HalfForms * WidthClasses * 2];
    private readonly Lock _halfLock = new();

    // Decoding attention's tuning format over a float16 cache (Attend: 23 with a window), the tiled pass's variants (5
    // with a window), the span pass's, and the choice between the SIMT decoding kernel and the cooperative lane (27 with
    // a window).
    private const int HalfDecodeFormat = 20, HalfTiledVariant = 4, HalfSpansVariant = 2, HalfDecodeLaneFormat = 24;

    /// <summary>Tests and benchmarks: the cooperative lane over a float16 cache forced (true; its decoding splits from AttentionSplits), refused (false), or measured (null).</summary>
    internal static bool? HalfCoopLane { get; set; }

    // The cooperative lane's kernels, a slot per head-size class (VulkanKernels.HalfCoopDims), each checked once; and
    // the float16 matrix shape they are built in (chosen once).
    private readonly VulkanKernel?[] _halfCoop = new VulkanKernel?[VulkanKernels.HalfCoopDims.Length];
    private readonly bool[] _halfCoopChecked = new bool[VulkanKernels.HalfCoopDims.Length];
    private VulkanKernels.CoopShape? _halfShape;
    private bool _halfShapeChosen;

    // The float16 matrix shape of the lane: where float16 cooperative matrices are enabled (IDRAK_VULKAN_HIDE=coop.f16 or
    // coop hides them) with subgroups in compute, of the shapes the device reports with float16 operands, float32 sums and
    // subgroup scope that the kernel tiles, the one with the most multiply-adds an operation (ties: the device's order).
    private VulkanKernels.CoopShape? HalfMatrixShape()
    {
        if (_halfShapeChosen)
        {
            return _halfShape;
        }

        VulkanKernels.CoopShape? best = null;
        if (_features.Has(VulkanFeatures.CoopF16 | VulkanFeatures.Float16) && Facts.ComputeSubgroups(VulkanDeviceFacts.SubgroupBasic))
        {
            foreach (var p in _features.Shapes)
            {
                var shape = new VulkanKernels.CoopShape((int)Math.Min(p.MSize, 1024), (int)Math.Min(p.NSize, 1024), (int)Math.Min(p.KSize, 1024));
                if (p.AType == VulkanDriver.ComponentFloat16 && p.BType == VulkanDriver.ComponentFloat16 && p.CType == VulkanDriver.ComponentFloat32
                    && p.ResultType == VulkanDriver.ComponentFloat32 && p.Scope == VulkanDriver.ScopeSubgroup && VulkanKernels.CoopShapeUsable(shape)
                    && (best is not { } b || shape.M * shape.N * shape.K > b.M * b.N * b.K))
                {
                    best = shape;
                }
            }
        }

        _halfShape = best;
        _halfShapeChosen = true;
        return best;
    }

    // A coop lane choice (lane · 128 + splits): 0 the SIMT kernels' own, 128 + s the cooperative lane over s splits.
    private const int CoopChoice = 128;

    /// <summary>Whether the cooperative lane runs here for head size <paramref name="dim"/> (tests).</summary>
    internal bool HalfCoopOffered(int dim) => HalfCoopKernel(dim) is not null;

    // The cooperative lane's kernel for head size `dim` in this device's float16 matrix shape, built and its pipeline made
    // the first time; null without float16 cooperative matrices, past the largest class, where its workgroup memory or
    // width exceeds the device's, or where the driver refuses it (then never a candidate: a path line says which).
    private VulkanKernel? HalfCoopKernel(int dim)
    {
        int cls = VulkanKernels.HalfCoopClass(dim);
        if (cls < 0 || KernelsOff)
        {
            return null;
        }

        lock (_halfLock)
        {
            if (!_halfCoopChecked[cls])
            {
                _halfCoopChecked[cls] = true;
                int d = VulkanKernels.HalfCoopDims[cls];
                _halfCoop[cls] = HalfMatrixShape() is { } shape
                    ? CoopAttention(VulkanKernels.HalfCoopTiles(d), $"attention_coop_h_d{d}", width => VulkanKernels.HalfCoop(shape, d, width))
                    : null;
            }

            return _halfCoop[cls];
        }
    }

    /// <summary>Tests and benchmarks: the float32 cache's cooperative prompt lane forced (true), refused (false), or measured (null).</summary>
    internal static bool? FloatCoopLane { get; set; }

    // The float32 cache's cooperative prompt lane (VulkanKernels.FloatCoop.cs), a slot per head-size class, each checked once.
    private readonly VulkanKernel?[] _floatCoop = new VulkanKernel?[VulkanKernels.FloatCoopDims.Length];
    private readonly bool[] _floatCoopChecked = new bool[VulkanKernels.FloatCoopDims.Length];

    /// <summary>Whether the float32 cache's cooperative prompt lane runs here for head size <paramref name="dim"/> (tests).</summary>
    internal bool FloatCoopOffered(int dim) => FloatCoopKernel(dim) is not null;

    // The float32 cache's cooperative prompt lane for head size `dim` in the device's bfloat16 matrix shape (the float32
    // product's: IDRAK_VULKAN_HIDE=coop.bf16 or coop hides it), built the first time; null as HalfCoopKernel.
    private VulkanKernel? FloatCoopKernel(int dim)
    {
        int cls = VulkanKernels.FloatCoopClass(dim);
        if (cls < 0 || KernelsOff)
        {
            return null;
        }

        lock (_halfLock)
        {
            if (!_floatCoopChecked[cls])
            {
                _floatCoopChecked[cls] = true;
                int d = VulkanKernels.FloatCoopDims[cls];
                _floatCoop[cls] = _matrix is { Emulated: 0 } support
                    ? CoopAttention(VulkanKernels.FloatCoopTiles(d), $"attention_coop_bf16x3_d{d}", width => VulkanKernels.FloatCoop(support.Shape, d, width))
                    : null;
            }

            return _floatCoop[cls];
        }
    }

    // A cooperative attention kernel of `tiles` subgroups' tiles: built at the width that gives each tile a subgroup of the
    // device's default size, its pipeline made; null where the width or workgroup memory exceeds the device's or the
    // driver refuses it (a path line says which).
    private VulkanKernel? CoopAttention(int tiles, string name, Func<int, SpirvKernel> build)
    {
        int width = (int)Math.Max(VulkanKernels.MinWidth, BitOperations.RoundUpToPowerOf2((uint)(tiles * Math.Max(1, Limits.SubgroupSize))));
        if (width > VulkanKernels.MaxWidth || width > Limits.MaxInvocations || width > Limits.MaxSizeX)
        {
            KeepPath($"{name}: not built, a workgroup of {width} exceeds the device's");
            return null;
        }

        var built = build(width);
        if (built.SharedBytes > Limits.SharedBytes)
        {
            KeepPath($"{built.Name}: not built, {built.SharedBytes} bytes of workgroup memory exceed the device's {Limits.SharedBytes}");
            return null;
        }

        // Its subgroups take its tiles one each at the device's default size (the width gives every tile one).
        var kernel = new VulkanKernel(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes) { DefaultSubgroupSize = true };
        try
        {
            using var quiet = DeviceException.Handled();
            _ = PipelineOf(kernel);
        }
        catch (DeviceException e)
        {
            KeepPath($"{built.Name}: refused by the driver ({e.Message})");
            return null;
        }

        return kernel;
    }

    // Runs the float32 cache's cooperative prompt lane (storages: q, keys, values, position, y).
    private void RunFloatCoop(VulkanKernel kernel, Span<Storage> storages, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale,
        AttentionVariant variant)
    {
        int rows = _matrix!.Value.Shape.M * VulkanKernels.FloatCoopTiles(VulkanKernels.FloatCoopDims[VulkanKernels.FloatCoopClass(dim)]);
        long blocks = (long)heads * ((rowsPerHead + rows - 1) / rows);
        Span<byte> b = stackalloc byte[32];
        Dispatch(kernel, RowGroups(blocks), 1, 1, storages,
            new Push(b).I(heads).I(rowsPerHead).I(steps).I(capacity).I(dim).F(scale).I(variant.Window).F(variant.Softcap).Bytes);
    }

    // Runs the cooperative lane over `splits` splits of the keys (a power of two; past one, merged by attention_combine).
    private void RunHalfCoop(VulkanKernel kernel, int splits, Span<Storage> storages, int heads, int rowsPerHead, int steps, int capacity, int dim,
        float scale, AttentionVariant variant)
    {
        int cls = VulkanKernels.HalfCoopClass(dim), rows = HalfMatrixShape()!.Value.M * VulkanKernels.HalfCoopTiles(VulkanKernels.HalfCoopDims[cls]);
        long blocks = (long)heads * ((rowsPerHead + rows - 1) / rows);
        Span<byte> b = stackalloc byte[32];
        var push = new Push(b).I(heads).I(rowsPerHead).I(steps).I(capacity).I(dim).F(scale).I(variant.Window).F(variant.Softcap).Bytes;
        if (splits <= 1)
        {
            Dispatch(kernel, RowGroups(blocks), 1, 1, storages, push);
            return;
        }

        int count = heads * rowsPerHead;
        var y = storages[^1];
        var part = Allocate(count * splits * (dim + 2), zeroed: false);
        try
        {
            storages[^1] = part;
            Dispatch(kernel, RowGroups(blocks), (uint)splits, 1, storages, push);
            Span<byte> c = stackalloc byte[12];
            Grid("attention_combine", (long)count * dim, [part, y], new Push(c).I(count).I(splits).I(dim).Bytes);
        }
        finally
        {
            storages[^1] = y;
            part.Release();                                                    // reused in queue order
        }
    }

    // The cooperative lane's split counts for a decoding shape: powers of two, each split at least a tile of keys, at
    // most what one storage of partial results holds and the device's groups.
    private int[] HalfCoopSplits(int rows, int span, int dim)
    {
        int most = Math.Max(1, Math.Min(span / VulkanKernels.HalfCoopKeys, (int)Math.Min(64, Limits.MaxGroupsY)));
        while (most > 1 && ((long)rows * most * (dim + 2) > int.MaxValue || BlockBytes((int)Math.Min(int.MaxValue, (long)rows * most * (dim + 2))) > MaxStorageBytes))
        {
            most /= 2;
        }

        return [.. PowersOfTwo(most)];
    }

    // The float16 cache's kernel of `form` at `width`, its reductions in subgroups where the device has them and
    // `subgroups` asks: built into its slot the first time.
    private VulkanKernel HalfKernel(VulkanKernels.HalfForm form, int width, bool subgroups)
    {
        bool sub = subgroups && Limits.SubgroupReductions;
        int slot = ((int)form * WidthClasses + BitOperations.Log2((uint)width) - BitOperations.Log2(VulkanKernels.MinWidth)) * 2 + (sub ? 1 : 0);
        if (Volatile.Read(ref _halfKernels[slot]) is { } built)
        {
            return built;
        }

        lock (_halfLock)
        {
            if (_halfKernels[slot] is not { } kept)
            {
                var k = VulkanKernels.Half(form, width, sub ? Math.Min(width, Limits.Butterfly) : 0);
                kept = new VulkanKernel(k.Words, k.Bindings, k.PushBytes, k.Name, k.Writes);
                Volatile.Write(ref _halfKernels[slot], kept);
            }

            return kept;
        }
    }

    // Dispatches the attention kernel `kernel` built for workgroups of `width`, with subgroup reductions or not.
    private void RunAt(AttentionKernel kernel, int width, uint groupsX, uint groupsY, uint groupsZ, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push,
        bool? subgroups = null)
    {
        if (kernel.Name is { } name)
        {
            RunAt(name, width, groupsX, groupsY, groupsZ, storages, push, subgroups);
            return;
        }

        DispatchKernel(HalfKernel(kernel.Form, width, subgroups ?? Limits.SubgroupReductions), groupsX, groupsY, groupsZ, storages, push);
    }

    // A head size the float32 cache's kernels take, even (two values a word), and the kernels on with every float16 kernel
    // bindable here.
    bool IHalfKeyValueBackend.SupportsHalfKeyValues(int dim) =>
        dim > 0 && dim % 2 == 0 && dim <= VulkanKernels.AttentionMaxDim && !KernelsOff && HalfBindable;

    // Whether the device binds as many storages per stage as each float16 kernel declares.
    private bool HalfBindable
    {
        get
        {
            for (int form = 0; form < VulkanKernels.HalfForms; form++)
            {
                if (HalfKernel((VulkanKernels.HalfForm)form, Width, Limits.SubgroupReductions).Bindings > _physical.Properties.MaxPerStageDescriptorStorageBuffers)
                {
                    return false;
                }
            }

            return true;
        }
    }

    void IHalfKeyValueBackend.KeyValueWriteHalf(Storage keys, Storage values, Storage cacheKeys, Storage cacheValues, Storage position, int heads, int steps,
        int capacity, int dim)
    {
        HalfFits(dim, keys, values, cacheKeys, cacheValues, position);
        long n = 2L * heads * steps * (dim / 2);                               // the keys' words, then the values'
        if (n <= 0)
        {
            return;
        }

        Span<byte> b = stackalloc byte[16];
        DispatchKernel(HalfKernel(VulkanKernels.HalfForm.Write, Width, Limits.SubgroupReductions), GridGroups(n), 1, 1, [keys, values, cacheKeys, cacheValues, position],
            new Push(b).I(heads).I(steps).I(capacity).I(dim / 2).Bytes);
    }

    // Decoding over the float16 cache: the SIMT kernel with its own measured splits (Attend, the default), or the
    // cooperative lane over its splits where the device has it, measured per shape over a full cache (the SIMT
    // kernel's choice settled first, outside the timing).
    void IHalfKeyValueBackend.AttentionDecodeHalf(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead, int steps,
        int capacity, int dim, float scale, AttentionVariant variant)
    {
        HalfFits(dim, q, keys, values, position, y);
        Span<Storage> storages = [q, keys, values, position, y];
        int rows = heads * rowsPerHead;
        var coop = HalfCoopLane == false || rows <= 0 ? null : HalfCoopKernel(dim);
        if (coop is null)
        {
            if (HalfCoopLane == true && rows > 0)
            {
                throw new NotSupportedException($"The cooperative lane over a float16 cache of head size {dim} is not offered on {Name}.");
            }

            Attend(AttentionKernel.Half(VulkanKernels.HalfForm.Decode), HalfDecodeFormat, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return;
        }

        bool windowed = variant.Window > 0 && variant.Window < capacity;
        int span = windowed ? variant.Window : capacity;
        int[] splits = HalfCoopSplits(rows, span, dim);
        int choice;
        if (HalfCoopLane == true)
        {
            // As the SIMT kernel's forced splits: at most the shape's largest count.
            choice = CoopChoice + LargestPowerOfTwo(Math.Min(Math.Max(1, AttentionSplits ?? 1), splits[^1]));
        }
        else
        {
            var key = new VulkanTuneKey(VulkanTuneOp.Attention, HalfDecodeLaneFormat + (windowed ? 3 : 0), TuneSizes.Class(rows), TuneSizes.Class(rowsPerHead),
                TuneSizes.Class(steps), TuneSizes.Class(capacity), dim, windowed ? span : 0);
            int[] candidates = [0, .. splits.Select(s => CoopChoice + s)];
            if (!TryTuned(key, out choice) || Array.IndexOf(candidates, choice) < 0)
            {
                choice = 0;
                if (CanTune && AttentionSplits is null)
                {
                    choice = MeasureHalfDecodeLanes(key, candidates, coop, storages.ToArray(), heads, rowsPerHead, steps, capacity, dim, scale, variant);
                }
            }
        }

        RunHalfDecodeLane(choice, coop, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
    }

    // Measures the SIMT kernel (its own choice settled first, untimed) against the cooperative lane's splits over a full
    // cache (the position read from a scratch storage holding capacity - 1), the outputs written to a scratch storage.
    private int MeasureHalfDecodeLanes(VulkanTuneKey key, int[] candidates, VulkanKernel coop, Storage[] storages, int heads, int rowsPerHead, int steps,
        int capacity, int dim, float scale, AttentionVariant variant)
    {
        int chosen = 0;
        WithScratch([0, 0, 0, 1, storages[4].Length], scratch =>
        {
            Fill(scratch[3], 1, capacity - 1);
            Storage[] bound = [storages[0], storages[1], storages[2], scratch[3], scratch[4]];
            RunHalfDecodeLane(0, coop, bound, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            chosen = Tune(key, candidates, 0, c => RunHalfDecodeLane(c, coop, bound, heads, rowsPerHead, steps, capacity, dim, scale, variant));
        });
        return chosen;
    }

    private void RunHalfDecodeLane(int choice, VulkanKernel coop, Span<Storage> storages, int heads, int rowsPerHead, int steps, int capacity, int dim,
        float scale, AttentionVariant variant)
    {
        if (choice < CoopChoice)
        {
            Attend(AttentionKernel.Half(VulkanKernels.HalfForm.Decode), HalfDecodeFormat, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
        }
        else
        {
            RunHalfCoop(coop, choice - CoopChoice, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
        }
    }

    // A prompt over the float16 cache: the tiled kernel against the decoding kernel, measured as the float32 cache's
    // (VulkanBackend.Prompt.cs); false for an output written token-major (not offered here: the caller attends with the
    // decoding pass).
    bool IHalfKeyValueBackend.AttentionTiledHalf(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead, int steps,
        int capacity, int dim, float scale, AttentionVariant variant)
    {
        if (variant.Merged > 0)
        {
            return false;
        }

        HalfFits(dim, q, keys, values, position, y);
        if (steps > 0 && heads * rowsPerHead > 0)
        {
            AttendTiled(half: true, [q, keys, values, position, y], heads, rowsPerHead, steps, capacity, dim, scale, variant);
        }

        return true;
    }

    void IHalfKeyValueBackend.AttentionSpansHalf(Storage q, Storage keys, Storage values, Storage? starts, Storage? ends, Storage? position, Storage? bias,
        Storage y, int heads, int kvHeads, int headsPerTable, int rows, int steps, int capacity, int dim, int biasRows, int biasColumns, float scale,
        AttentionVariant variant)
    {
        HalfFits(dim, q, keys, values, y);
        if ((starts is null) != (ends is null) || starts is null && position is null || kvHeads <= 0 || heads % kvHeads != 0)
        {
            throw new ArgumentException("Attention over a float16 cache takes either both tables of ranges or the position, and query heads in whole groups of the cache's rows.");
        }

        ReadOnlySpan<Storage?> optional = [starts, ends, position, bias];
        foreach (var s in optional)
        {
            if (s is not null)
            {
                HalfFits(dim, s);
            }
        }

        if (heads <= 0 || rows <= 0)
        {
            return;
        }

        // Absent operands are bound to q (not read): flags bit 0 the tables, bit 1 the bias.
        int flags = (starts is null ? 0 : 1) | (bias is null ? 0 : 2);
        Span<Storage> storages = [q, keys, values, starts ?? q, ends ?? q, position ?? q, bias ?? q, y];
        Span<byte> b = stackalloc byte[52];
        var push = new Push(b).I(heads).I(rows).I(capacity).I(dim).I(heads / kvHeads).I(Math.Max(1, headsPerTable)).F(scale).F(variant.Softcap).I(flags)
            .I(Math.Max(1, steps)).I(variant.Window).I(Math.Max(1, biasRows)).I(biasColumns).Bytes;

        // The width (rows per block, keys per tile): the device's own until measured, then the fastest candidate for the shape.
        int width = Width;
        var key = new VulkanTuneKey(VulkanTuneOp.SpanAttention, HalfSpansVariant + (starts is null ? 1 : 0), heads, TuneSizes.Class(rows), TuneSizes.Class(capacity), dim,
            kvHeads, headsPerTable);
        if (TryTuned(key, out int stored) && Array.IndexOf(CandidateWidths, stored) >= 0)
        {
            width = stored;
        }
        else if (CanTune && CandidateWidths.Length > 1)
        {
            width = MeasureHalfSpans(key, storages.ToArray(), push.ToArray(), heads, rows);
        }

        RunHalfSpans(width, storages, push, heads, rows);
    }

    // Measures the candidate widths of the span pass, writing a scratch output; apart from the operation so its usual
    // calls make no closure.
    private int MeasureHalfSpans(VulkanTuneKey key, Storage[] storages, byte[] push, int heads, int rows)
    {
        int width = Width;
        WithScratch([storages[^1].Length], scratch =>
        {
            Storage[] bound = [.. storages[..^1], scratch[0]];
            width = Tune(key, CandidateWidths, Width, w => RunHalfSpans(w, bound, push, heads, rows));
        });
        return width;
    }

    private void RunHalfSpans(int width, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push, int heads, int rows)
    {
        int rowsPerBlock = VulkanKernels.TiledAttentionRows(width);
        long blocks = (long)heads * ((rows + rowsPerBlock - 1) / rowsPerBlock);
        DispatchKernel(HalfKernel(VulkanKernels.HalfForm.Spans, width, Limits.SubgroupReductions), RowGroups(blocks), 1, 1, storages, push);
    }

    // A float16 cache's operation runs on the device only: the head size held and every storage in one binding, else it
    // is refused naming the reason (no host path holds such a cache).
    private void HalfFits(int dim, params ReadOnlySpan<Storage> storages)
    {
        if (dim <= 0 || dim % 2 != 0 || dim > VulkanKernels.AttentionMaxDim)
        {
            throw new NotSupportedException($"A float16 key/value cache of head size {dim} has no kernels on {Name} (even head sizes up to {VulkanKernels.AttentionMaxDim}).");
        }

        if (!Fit(storages))
        {
            throw new NotSupportedException(KernelsOff
                ? $"A float16 key/value cache needs {Name}'s kernels, which IDRAK_VULKAN_KERNELS=0 turned off."
                : $"A float16 key/value cache's storage is larger than {Name} binds ({MaxStorageBytes:N0} bytes); cache float32 there (IDRAK_KV_CACHE_TYPE=float32).");
        }
    }
}
