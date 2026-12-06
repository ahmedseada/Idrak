// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

// The stored types on Vulkan: each read from its description alone (VulkanTypePlan, VulkanKernels.Described.cs), its
// values decoded in registers from the stored words; x's int8 digits (VulkanKernels.Digits.cs) for the integer lanes.
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>
    /// The reader of <paramref name="description"/> on this backend (its type plan's: VulkanTypePlan.Reader), or null where
    /// the Vulkan kernels do not decode it here: no description, one the reader does not read, one whose float64 or int64
    /// numbers this device does not have (IDRAK_VULKAN_HIDE=float64 / int64 among them: never narrowed), or one this
    /// device's proof refused.
    /// </summary>
    internal VulkanReader? ReaderOf(TypeDescription? description) =>
        description is not null && VulkanTypePlan.Of(description) is { Reader: { } reader } plan && !Kept(plan).Refused && Has(reader.Needs)
        && reader.TableWords.Length * 4 <= Limits.SharedBytes / 2 ? reader : null;

    // What this device keeps of a type, in the type's plan (by the device's ordinal; a separate backend of the device shares it).
    private VulkanTypePlan.OnDevice Kept(VulkanTypePlan plan) =>
        plan.On(_ordinal) ?? throw new InvalidOperationException($"vulkan:{_ordinal} is past the probe's devices.");

    // ------------------------------------------------------------------ x's int8 digits

    // The digit kernels by format (digits 1 to MostTerms, chunk 0, 16 or 32): each slot made the first time its format runs.
    private static readonly VulkanKernel?[,] DigitKernels = new VulkanKernel?[ProductPrecision.MostTerms, 3];
    private static readonly Lock DigitLock = new();

    private static VulkanKernel DigitKernel(XDigitFormat format)
    {
        int at = format.Chunk switch { 0 => 0, 16 => 1, 32 => 2, _ => throw new ArgumentOutOfRangeException(nameof(format), format.Chunk, "A chunk sum covers 16 or 32 values, or none is kept.") };
        if (format.Digits is < 1 or > ProductPrecision.MostTerms)
        {
            throw new ArgumentOutOfRangeException(nameof(format), format.Digits, "1 to ProductPrecision.MostTerms digits.");
        }

        lock (DigitLock)
        {
            if (DigitKernels[format.Digits - 1, at] is not { } kernel)
            {
                var built = VulkanKernels.XDigitsKernel(format);
                kernel = new VulkanKernel(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes) { DefaultSubgroupSize = true };
                DigitKernels[format.Digits - 1, at] = kernel;
            }

            return kernel;
        }
    }

    /// <summary>
    /// x [rows, cols] (float32, cols a whole number of blocks of 32) written in <paramref name="format"/> (XDigitFormat:
    /// int8 digits four to a word, each block's float32 scale, each chunk's sum where the format keeps them): what the
    /// integer lanes read. False where the kernels are off or a storage does not fit one binding.
    /// </summary>
    internal bool XDigits(Storage x, Storage digits, Storage scales, Storage? sums, int rows, int cols, XDigitFormat format)
    {
        ArgumentNullException.ThrowIfNull(format);
        if (rows <= 0 || !XDigitFormat.Takes(cols) || (format.Chunk > 0) != (sums is not null) || x.Length < (long)rows * cols
            || digits.Length < format.DigitWords(rows, cols) || scales.Length < format.ScaleCount(rows, cols) || (sums?.Length ?? 0) < format.SumCount(rows, cols)
            || !Fit(x, digits, scales) || sums is not null && !Fit(sums))
        {
            return false;
        }

        var kernel = DigitKernel(format);
        Span<byte> b = stackalloc byte[8];
        var push = new Push(b).I(rows).I(cols).Bytes;
        uint groups = (uint)Math.Clamp(((long)rows * cols / XDigitFormat.Block + 63) / 64, 1, Limits.MaxGroupsX);
        if (sums is null)
        {
            Dispatch(kernel, groups, 1, 1, [x, digits, scales], push);
        }
        else
        {
            Dispatch(kernel, groups, 1, 1, [x, digits, scales, sums], push);
        }

        return true;
    }

    // ------------------------------------------------------------------ rows of a stored table (the embedding)

    /// <summary>The gather kernels of one type: one for rows whose pattern blocks start on whole words, one for any start.</summary>
    private sealed class GatherKernels(VulkanKernel aligned, VulkanKernel any)
    {
        public VulkanKernel Aligned { get; } = aligned;

        public VulkanKernel Any { get; } = any;
    }

    // Rows of a table stored as its type, decoded in registers: y[i, :] = table[indices[i], :]. False where this device
    // does not read the type (the caller's host path then), never a wider copy of the table.
    private bool DescribedGather(Storage table, Storage indices, Storage y, int count, int dim, int vocabulary)
    {
        var description = table.Description;
        if (count <= 0 || dim <= 0 || vocabulary <= 0 || ReaderOf(description) is not { } reader || dim % reader.PatternValues != 0
            || (long)count * dim > int.MaxValue || !Fit(table, indices, y))
        {
            return false;
        }

        long rowBytes = (long)dim / description!.UnitValues * description.UnitBytes;
        if (rowBytes * vocabulary > table.Length * 4L || rowBytes * vocabulary > uint.MaxValue)
        {
            return false;
        }

        var kernels = Kept(VulkanTypePlan.Of(description)).Form(VulkanForm.Gather, () => new GatherKernels(GatherKernel(reader, aligned: true), GatherKernel(reader, aligned: false)));
        bool aligned = rowBytes % 4 == 0 && reader.PatternBytes % 4 == 0;
        int blocks = dim / reader.PatternValues;
        long items = (long)count * blocks;
        Span<byte> b = stackalloc byte[20];
        var push = new Push(b).I(count).I(blocks).U((uint)rowBytes).I(vocabulary).I((int)items).Bytes;
        Dispatch(aligned ? kernels.Aligned : kernels.Any, (uint)Math.Clamp((items + 63) / 64, 1, Limits.MaxGroupsX), 1, 1, [table, indices, y], push);
        return true;
    }

    // The gather of a reader: an invocation a pattern block of a row, over the grid in strides; the row's index clamped into
    // the table (as the float32 gather does); `aligned`: every pattern block starts on a whole word.
    private static VulkanKernel GatherKernel(VulkanReader reader, bool aligned)
    {
        var k = new KernelBuilder(string.Create(CultureInfo.InvariantCulture, $"described_gather_{reader.Description.KeyNumber:x8}{(aligned ? "" : "_any")}"), 64);
        var table = k.Buffer("table");
        var indices = k.Buffer("indices");
        var y = k.Buffer("y");
        var count = k.PushInt("count");
        var blocks = k.PushInt("blocks");
        var rowBytes = k.PushUInt("row_bytes");
        var vocabulary = k.PushInt("vocabulary");
        var items = k.PushInt("items");
        _ = count;
        var tables = reader.Tables(k, k.LocalX, 64);
        k.For(k.GlobalX, items, item =>
        {
            var i = item / blocks;
            var p = item % blocks;
            var row = k.Clamp(indices.Int(i), k.Int(0), vocabulary - 1);
            var start = row.AsUInt() * rowBytes + p.AsUInt() * k.UInt((uint)reader.PatternBytes);
            var words = aligned
                ? new DescribedWords(k, w => table.UInt(w), (start >> 2).AsInt())
                : new DescribedWords(k, w => table.UInt(w), (start >> 2).AsInt(), (start & 3).AsInt(), ((start + k.UInt((uint)(reader.PatternBytes - 1))) >> 2).AsInt());
            var block = new DescribedBlock(reader, words, tables);
            var first = (i * blocks + p) * reader.PatternValues;
            for (int u = 0; u < reader.PatternValues; u++)
            {
                var value = block.Value(u);
                y[first + u] = value.Kind == ScalarKind.Float ? value : k.Convert(value, ScalarKind.Float);
            }
        }, k.GridStrideX);
        var built = k.Build();
        return new VulkanKernel(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes) { DefaultSubgroupSize = true };
    }
}
