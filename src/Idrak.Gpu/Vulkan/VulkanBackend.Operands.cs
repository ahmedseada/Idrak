// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// Operands kept as their checkpoint stores them, other than a norm's gain (VulkanBackend.Gains.cs): a bias (added, and
// under gelu), a group's scale and shift, a recurrent product's B, a convolution's filters (and its bias). The float32 kernels' generators with the operand read
// through its type's reader in registers (VulkanKernels.Operands.cs), so each output is its float32 values' bits; the
// kernels held in the type's plan (its Operands slot on this device), all made the first time an operation reads the
// type. A bias reads a value at a time (a type of one value a unit) or a row's pattern blocks; a group's scale and shift,
// a product's B and a convolution's filters a value at a time. What the reader does not read here (a float64 value, a type of several values a
// unit where a value is read alone, a row not of whole blocks, two stored operands of different types) stays the host's,
// its operands moved as stored, never widened.
internal sealed partial class VulkanBackend
{
    /// <summary>
    /// One type's stored-operand kernels on a device: the row vector's (added, under gelu), the group's scale and shift by
    /// which is stored (bit 0 the scale, bit 1 the shift; index stored - 1), the product over a stored B, and the
    /// convolutions over stored filters at the device's width (<see cref="Filters"/>); those read a value at a time null
    /// where the type is not read so.
    /// </summary>
    private sealed class StoredOperandKernels(VulkanKernel addRow, VulkanKernel biasGelu, VulkanKernel?[] groupScale, VulkanKernel? matMul, VulkanKernel?[] filters)
    {
        public VulkanKernel AddRow => addRow;

        public VulkanKernel BiasGelu => biasGelu;

        public VulkanKernel? GroupScale(int stored) => groupScale[stored - 1];

        public VulkanKernel? MatMul => matMul;

        /// <summary>
        /// The convolution over stored filters: the forward pass (its bias stored too where <paramref name="bias"/>) or the
        /// input gradient (<paramref name="input"/>), as <paramref name="variant"/> (ConvBlocked, ConvTile, ConvDepthwise).
        /// </summary>
        public VulkanKernel? Filters(bool input, bool bias, int variant) =>
            filters[(input ? 6 : bias ? 3 : 0) + (variant == ConvBlocked ? 0 : variant == ConvTile ? 1 : 2)];
    }

    /// <summary>Whether this device's kernels read an operand of <paramref name="description"/> a value at a time (a bias, a norm's gain and shift, a group's scale and shift, a product's B at any shape; tests).</summary>
    internal bool ReadsOperand(TypeDescription? description) => ReaderOf(description) is { } reader && VulkanKernels.ReadsElements(reader);

    /// <summary>Whether this device's kernels read a bias or a layer norm's gain and shift of <paramref name="description"/> over rows of <paramref name="cols"/> (tests).</summary>
    internal bool ReadsRowOperand(TypeDescription? description, int cols) => ReaderOf(description) is { } reader && VulkanKernels.ReadsRows(reader, cols);

    // The type's stored-operand kernels on this device, made together the first time.
    private StoredOperandKernels StoredOperandsOf(VulkanReader reader) =>
        Kept(VulkanTypePlan.Of(reader.Description)).Form(VulkanForm.Operands, () => MakeStoredOperands(reader));

    private StoredOperandKernels MakeStoredOperands(VulkanReader reader)
    {
        string type = "_" + reader.Description.KeyNumber.ToString("x8", System.Globalization.CultureInfo.InvariantCulture);
        bool elements = VulkanKernels.ReadsElements(reader);
        var groupScale = new VulkanKernel?[3];
        for (int stored = 1; elements && stored <= 3; stored++)
        {
            groupScale[stored - 1] = Made(VulkanKernels.BuiltAt(() => VulkanKernels.GroupScaleShift($"group_scale_shift{type}_{stored}", reader, stored), Width, 0));
        }

        // The convolutions: forward over stored filters (a float32 bias or none), over a stored bias too, and the input
        // gradient; each register-blocked and tiled (their filters' tiles staged as stored: units whose size divides 4 or is
        // a multiple of it) and depthwise.
        var filters = new VulkanKernel?[9];
        for (int at = 0; elements && at < 9; at++)
        {
            bool input = at >= 6;
            int stored = at >= 3 && !input ? 3 : 1, shape = at % 3;
            if (shape != 2 && !VulkanKernels.StagesUnits(reader))
            {
                continue;
            }

            string name = (input ? "conv_backward_input" : "conv_forward") + (shape == 0 ? "" : shape == 1 ? "_tile" : "_depthwise") + type + "_" + stored;
            filters[at] = Made(VulkanKernels.BuiltAt(() => shape == 2
                ? input ? VulkanKernels.ConvDepthwiseInput(name, reader) : VulkanKernels.ConvDepthwise(name, reader, stored)
                : VulkanKernels.StoredConvolution(name, reader, input, blocked: shape == 0, stored), Width, 0));
        }

        return new StoredOperandKernels(
            Made(VulkanKernels.BuiltAt(() => VulkanKernels.AddRowVector("add_row_vector" + type, reader), Width, 0)),
            Made(VulkanKernels.BuiltAt(() => VulkanKernels.BiasGelu("bias_gelu" + type, reader), Width, 0)),
            groupScale,
            elements ? Made(VulkanKernels.BuiltAt(() => VulkanKernels.StoredBatchedMatMul("batched_matmul_stored" + type, reader), Width, 0)) : null,
            filters);

        static VulkanKernel Made(SpirvKernel built) => new(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes);
    }

    // y = x + v a row (or gelu of it) over a bias kept as stored: its type's kernel, an invocation a value or a row's pattern
    // block. False where it does not run here (the host's then).
    private bool StoredRowVector(Storage x, Storage v, Storage y, int rows, int cols, bool gelu)
    {
        long n = (long)rows * cols;
        if (ReaderOf(v.Description) is not { } reader || !VulkanKernels.ReadsRows(reader, cols) || n > int.MaxValue || !Fit(x, v, y))
        {
            return false;
        }

        if (n > 0)
        {
            var kernels = StoredOperandsOf(reader);
            long items = VulkanKernels.ReadsElements(reader) ? n : n / reader.PatternValues;
            Span<byte> b = stackalloc byte[8];
            DispatchKernel(gelu ? kernels.BiasGelu : kernels.AddRow, GridGroups(items), 1, 1, [x, v, y], new Push(b).I((int)n).I(cols).Bytes);
        }

        return true;
    }

    // y (+)= x · scale[g] + shift[g] over a scale, a shift or both kept as stored (`stored`: bit 0 the scale, bit 1 the
    // shift; both of one type), `storages` and `push` the float32 kernel's: its type's kernel, an invocation a value. False
    // where it does not run here.
    private bool StoredGroupScaleShift(int stored, Storage? scale, Storage? shift, int n, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push)
    {
        var description = (stored & 1) != 0 ? scale!.Description : shift!.Description;
        if (stored == 3 && !Equals(scale!.Description, shift!.Description) || ReaderOf(description) is not { } reader || !VulkanKernels.ReadsElements(reader)
            || !Fit(storages))
        {
            return false;
        }

        if (n > 0)
        {
            DispatchKernel(StoredOperandsOf(reader).GroupScale(stored)!, GridGroups(n), 1, 1, storages, push);
        }

        return true;
    }

    // c = a · B (or a · Bᵀ) (+ beta · c) over a B kept as stored (a recurrent layer's weights): its type's kernel, an
    // invocation an output adding its k terms in order (as the float32 product's lanes but the cooperative one). False where
    // it does not run here (a transposed a, a type read only in blocks, indices past an int).
    private bool StoredBatchedMatMul(Storage a, Storage b, Storage c, int batch, int m, int n, int k, bool transA, bool transB, float beta)
    {
        long outputs = (long)batch * m * n;
        if (transA || ReaderOf(b.Description) is not { } reader || !VulkanKernels.ReadsElements(reader) || outputs > int.MaxValue
            || (long)batch * k * Math.Max(m, n) > int.MaxValue || !Fit(a, b, c))
        {
            return false;
        }

        if (outputs > 0)
        {
            Span<byte> bytes = stackalloc byte[24];
            DispatchKernel(StoredOperandsOf(reader).MatMul!, GridGroups(outputs), 1, 1, [a, b, c], new Push(bytes).I(batch).I(m).I(n).I(k).B(transB).F(beta).Bytes);
        }

        return true;
    }
}
