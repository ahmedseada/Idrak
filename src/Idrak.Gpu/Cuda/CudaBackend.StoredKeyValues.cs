// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Gpu.Cuda;

// The key/value caches of stored rows (KeyValueLayouts.Stored): rows of int8 codes after their float32 scale, of
// bfloat16 and of float16 values, told from the row type's description (PtxKernels.StoredReadOf). Each class of head size
// and way of reading has its module (PtxKernels.SpansStored.cs): the cache's write, rounding each row once as
// KeyValueLayouts.RoundRows does, and the span kernel every attention over such a cache runs (decoding, a prompt, the
// composed paths, image spans), which reads the rows as stored and widens each value in a register only.
internal sealed unsafe partial class CudaBackend : IStoredKeyValueBackend
{
    // A slot per way of reading and class of head size, made up front; each loaded when a head size of it is first used.
    private readonly HalfSpanKernels[,] _stored = MakeStoredSlots();

    private static HalfSpanKernels[,] MakeStoredSlots()
    {
        var slots = new HalfSpanKernels[4, PtxKernels.SpanHalfGenericClasses];
        for (int read = 0; read < 4; read++)
        {
            for (int c = 0; c < PtxKernels.SpanHalfGenericClasses; c++)
            {
                slots[read, c] = new HalfSpanKernels();
            }
        }

        return slots;
    }

    // Why a cache tensor of `bytes` bytes of rows of `row` would not be held here: rows no kernel here reads, a head size
    // their class does not take, a class whose kernel needs more shared memory a block than the device gives, a module
    // that did not load, or a tensor past one storage (int.MaxValue four-byte words; the kernels index it with 32 bits).
    string? IStoredKeyValueBackend.WhyNoStoredKeyValues(IElementType row, int dim, long bytes)
    {
        ArgumentNullException.ThrowIfNull(row);
        var read = PtxKernels.StoredReadOf(row.Description);
        if (read == PtxKernels.StoredRead.None)
        {
            return $"{Name}'s kernels read cache rows of 16-bit floats and of 8-bit codes after their float32 scale, not {row.Name}";
        }

        int d = PtxKernels.SpanStoredDim(dim, read);
        if (d == 0)
        {
            return $"{Name} holds caches of {row.Name} of head sizes up to {PtxKernels.SpanHalfGenericMaxDim} {(read == PtxKernels.StoredRead.Codes8 ? "a multiple of 4" : "even")}, not {dim}";
        }

        if (PtxKernels.SpanStoredShared(d, read) > _limits.SharedPerBlockOptin)
        {
            return $"{Name}'s cache kernel of {row.Name} of head size {dim} takes {PtxKernels.SpanStoredShared(d, read):N0} bytes of shared memory a block, more than the "
                + $"{_limits.SharedPerBlockOptin:N0} the device gives one";
        }

        if (Stored(read, dim) is null)
        {
            return $"{Name}'s cache kernels of {row.Name} of head size {dim} did not load here";
        }

        return bytes > 4L * int.MaxValue ? $"its {bytes:N0} bytes a layer's keys exceed the {4L * int.MaxValue:N0} one storage holds on {Name}" : null;
    }

    void IStoredKeyValueBackend.KeyValueWriteStored(IElementType row, Storage keys, Storage values, Storage cacheKeys, Storage cacheValues, Storage position,
        int heads, int steps, int capacity, int dim)
    {
        using var operation = EnterOperation();
        var read = PtxKernels.StoredReadOf(row.Description);
        var kernels = StoredOf(read, row, dim);
        if (read == PtxKernels.StoredRead.Codes8)
        {
            int rows = 2 * heads * steps;                                   // a warp a row: the keys' rows, then the values'
            Launch1D(kernels.Write, 32 * rows, P(keys), P(values), P(cacheKeys), P(cacheValues), P(position), U(heads), U(steps), U(capacity), U(dim), U(rows));
            return;
        }

        int n = heads * steps * dim;                                        // pairs of keys, then of values
        Launch1D(kernels.Write, n, P(keys), P(values), P(cacheKeys), P(cacheValues), P(position), U(heads), U(steps), U(capacity), U(dim / 2), U(n));
    }

    void IStoredKeyValueBackend.AttentionSpansStored(IElementType row, Storage q, Storage keys, Storage values, Storage? starts, Storage? ends, Storage? position,
        Storage? bias, Storage y, int heads, int kvHeads, int headsPerTable, int rows, int steps, int capacity, int dim, int biasRows, int biasColumns, float scale,
        AttentionVariant variant)
    {
        using var operation = EnterOperation();
        if (heads <= 0 || rows <= 0)
        {
            return;
        }

        var read = PtxKernels.StoredReadOf(row.Description);
        var kernels = StoredOf(read, row, dim);
        int d = PtxKernels.SpanStoredDim(dim, read);
        static ulong Optional(Storage? storage) => storage is null ? 0UL : P(storage);
        MarkRepeatable([P(y)], [P(q), P(keys), P(values), Optional(starts), Optional(ends), Optional(position), Optional(bias)]);
        int blockRows = PtxKernels.SpanHalfGenericRows(d);
        t_sharedBytes = (uint)PtxKernels.SpanStoredShared(d, read);
        Launch(kernels.Attention, (uint)((rows + blockRows - 1) / blockRows), (uint)heads, 1, 128, 1,
            P(q), P(keys), P(values), Optional(starts), Optional(ends), Optional(position), Optional(bias), P(y), U(rows), U(capacity), U(dim), F(scale),
            U(heads / kvHeads), U(Math.Max(1, headsPerTable)), F(variant.Softcap), U(Math.Max(1, steps)), U(variant.Window), U(Math.Max(1, biasRows)),
            U(biasColumns));
    }

    // The stored-row module of `read` for head size `dim`'s class, or the reason there is none.
    private HalfSpanKernels StoredOf(PtxKernels.StoredRead read, IElementType row, int dim) =>
        Stored(read, dim) ?? throw new NotSupportedException($"A key/value cache of {row.Name} of head size {dim} has no kernels on {Name}.");

    // The stored-row module of `read` for head size `dim`'s class (loaded on first use), or null where no class takes the
    // head size or its module cannot run here.
    private HalfSpanKernels? Stored(PtxKernels.StoredRead read, int dim)
    {
        int d = PtxKernels.SpanStoredDim(dim, read);
        if (d == 0)
        {
            return null;
        }

        var slot = _stored[(int)read, PtxKernels.SpanHalfGenericSlot(d)];
        if (!Volatile.Read(ref slot.Loaded))
        {
            lock (slot)
            {
                if (!slot.Loaded)
                {
                    LoadStored(slot, read, d);
                    Volatile.Write(ref slot.Loaded, true);
                }
            }
        }

        return slot is { Attention: not null, Write: not null } ? slot : null;
    }

    // Loads the stored-row module of `read` and class `d` into `slot`: its span kernel and its write. A module whose shared
    // memory the device's reported limits do not hold is left (judged before it is loaded); one the driver refuses is a
    // failure.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private void LoadStored(HalfSpanKernels slot, PtxKernels.StoredRead read, int d)
    {
        int dynamicBytes = PtxKernels.SpanStoredShared(d, read);
        string attention = PtxKernels.SpanStoredName(read, d);
        if (dynamicBytes > _limits.SharedPerBlockOptin)
        {
            KeepPath($"{attention}: not loaded, {SharedReason(attention, 0, dynamicBytes)}");
            return;
        }

        var ((moduleName, _), text) = Ptx(header => PtxKernels.SpanStoredModule(header, d, read), made => made.Source);
        if (LoadModuleText(moduleName, text, out string? reason) is not { } loaded)
        {
            KeepPath($"{moduleName}: not loaded ({reason})");
            KeepFailure($"{moduleName}: {reason}");
            return;
        }

        using var quiet = DeviceException.Handled();
        try
        {
            slot.Attention = loaded.Function(attention, PtxKernels.SpanHalfParameterCount, dynamicBytes, -1);
            slot.Write = loaded.Function(PtxKernels.StoredWriteName(read), PtxKernels.StoredWriteParameterCount, 0, -1);
        }
        catch (CudaException e)
        {
            (slot.Attention, slot.Write) = (null, null);
            KeepPath($"{moduleName}: not loaded ({e.Message})");
            KeepFailure($"{moduleName}: {e.Message}");
        }
    }
}
