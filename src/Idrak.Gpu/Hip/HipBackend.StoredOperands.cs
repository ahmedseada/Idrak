// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Gpu.Abstractions;

namespace Idrak.Gpu.Hip;

// HIP's operands kept as their checkpoint stores them (plan A3, as CUDA's CudaBackend.StoredOperands.cs): a bias, a norm's
// gain, gamma and beta of a per-element type (GcnKernels.ElementRead: one value a block of 1, 2 or 4 bytes, no scale or
// minimum) run the float32 kernel's own text with that operand read through its type in registers, a kernel of its type's
// own assembled and loaded the first time (each type's at its plan's number, its table buffer, a table type's, uploaded
// once). An operand of a type of blocks, or one whose kernel does not load, goes to the host's, its operand read there
// through its type, never widened; so does one of two operands of different types (a layer norm's gamma and beta).
internal sealed unsafe partial class HipBackend
{
    // Each type's stored operands' kernels and table buffer, at its plan's number.
    private OperandState?[] _operands = [];
    private readonly Lock _operandsGate = new();

    private sealed class OperandState(GcnKernels.ElementRead? read)
    {
        public readonly GcnKernels.ElementRead? Read = read;
        public readonly GcnFunction?[] Kernels = new GcnFunction?[GcnKernels.StoredOperandNames.Length];
        public readonly bool[] Refused = new bool[GcnKernels.StoredOperandNames.Length];
        public readonly Lock Gate = new();
        public Storage? Tables;
    }

    // `plan`'s state, made the first time.
    private OperandState OperandStateOf(HipTypePlan plan)
    {
        var known = Volatile.Read(ref _operands);
        if (plan.Number < known.Length && known[plan.Number] is { } state)
        {
            return state;
        }

        lock (_operandsGate)
        {
            if (plan.Number >= _operands.Length)
            {
                Array.Resize(ref _operands, Math.Max(plan.Number + 1, 2 * _operands.Length));
            }

            return _operands[plan.Number] ??= new OperandState(GcnKernels.ElementRead.Of(plan));
        }
    }

    /// <summary>
    /// The kernel <paramref name="which"/> (GcnKernels.StoredOperandNames) that reads <paramref name="operand"/> through its
    /// stored type, and its type's table buffer (a table type's; else null); null where the device reads it not so: the
    /// device's kernels off, a type of blocks, or the kernel not loaded (the host's then).
    /// </summary>
    private (GcnFunction Function, Storage? Tables)? StoredOperandKernel(Storage operand, int which)
    {
        if (operand.Description is not { } description || KernelSet is null)
        {
            return null;
        }

        var plan = HipTypePlan.Of(description);
        var state = OperandStateOf(plan);
        if (state.Read is not { } read || OperandKernel(state, read, which) is not { } function)
        {
            return null;
        }

        return (function, read.Table ? OperandTables(state, plan) : null);
    }

    // The type's kernel `which`, assembled and loaded the first time; null where it does not (the failure reported once).
    private GcnFunction? OperandKernel(OperandState state, GcnKernels.ElementRead read, int which)
    {
        if (state.Kernels[which] is { } known)
        {
            return known;
        }

        lock (state.Gate)
        {
            if (state.Kernels[which] is not null || state.Refused[which])
            {
                return state.Kernels[which];
            }

            try
            {
                var source = GcnKernels.StoredOperandKernel(read, which);
                var isa = GcnIsaVersion.Parse(DeviceLimits.Architecture);
                return state.Kernels[which] = LoadGcn(target =>
                {
                    using var asm = new GcnAssembler(target, isa);
                    return asm.AssembleKernel(source.Text);
                });
            }
            catch (Exception e) when (e is HipException or GcnSyntaxException or GcnAllocationException or ArgumentException or NotSupportedException or FormatException)
            {
                state.Refused[which] = true;
                string line = string.Create(CultureInfo.InvariantCulture, $"the stored operands' kernel {GcnKernels.StoredOperandNames[which]} of a stored type: {e.Message}");
                ReportKernelsFailed(line);
                KeepKernelFailure(line);
                return null;
            }
        }
    }

    // The type's table buffer, uploaded the first time.
    private Storage OperandTables(OperandState state, HipTypePlan plan)
    {
        if (state.Tables is { } known)
        {
            return known;
        }

        lock (state.Gate)
        {
            if (state.Tables is null)
            {
                var tables = Allocate(Math.Max(1, plan.Tables.Length), zeroed: true);
                if (plan.Tables.Length > 0)
                {
                    Upload(plan.Tables, tables);
                }

                state.Tables = tables;
            }

            return state.Tables;
        }
    }

    // A launch's values with a table buffer put after its pointers (`pointers` of them), where there is one.
    private static ulong[] WithTables(ulong[] values, int pointers, Storage? tables) =>
        tables is null ? values : [.. values.AsSpan(0, pointers), P(tables), .. values.AsSpan(pointers)];
}
