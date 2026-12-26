// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Generation;

namespace Idrak.Gpu.Cuda;

// The fused linear attention of the library's form pairs (rule additive or delta, gate none, per head or per key channel)
// and the short causal convolution with its carry, on CUDA's own kernels (PtxKernels.LinearAttention.cs). A call is one
// launch over every token of its sequences, by one of two forms:
//   - the recurrence (a token at a time), a value column to 8, 16 or 32 lanes of a warp holding its state's rows in
//     registers, its tokens staged in shared memory a few at a time (the next stage read while one runs), a token's sums
//     by butterflies (no barrier between a stage's tokens);
//   - the chunked form, a block a (value-column block, head, sequence) over chunks of 8, 16 or 32 tokens in shared memory,
//     32 value columns a block, or 16 where 32 would leave the device's multiprocessors without a block each (its reported
//     count: rule 81).
// A call's plan (the recurrence's lanes, or the chunk length) is the caller's chunk length where given
// (ComputeResources.LinearAttentionChunk, IDRAK_LINEAR_ATTENTION_CHUNK: 1 the recurrence), else measured per shape
// (TuneOp.LinearAttention: the rule and gate, heads, key and value dims, the tokens' and sequences' classes, the key and
// value heads) among the plans whose kernels the device's reported limits hold, the call's state and output replaced by
// scratch while it is measured; a token alone measures the recurrence's lanes the same way. A shape no kernel here takes
// (a key dim past the kernels' rows, a grid past the device's, an operand kept in a type of its own, sizes past the
// kernels' 32-bit offsets) runs as the base class has it.
internal sealed unsafe partial class CudaBackend
{
    // The chunked kernel's capacities and value columns a block, and its row-slot classes (powers of two up to
    // PtxKernels.LinearRowSlotsMost).
    private static readonly int[] LinearCapacities = [8, 16, 32];
    private static readonly int[] LinearColumnChoices = [32, 16];
    private static readonly int LinearSlotClasses = BitOperations.Log2(PtxKernels.LinearRowSlotsMost) + 1;

    // The recurrent kernel's lanes a value column, and its row classes (powers of two up to PtxKernels.RecurrentRowsMost).
    private static readonly int[] RecurrentLanes = [8, 16, 32];
    private static readonly int RecurrentRowClasses = BitOperations.Log2(PtxKernels.RecurrentRowsMost) + 1;

    // A plan's value: a chunk length of the chunked kernel, or RecurrentPlan + the recurrence's lanes (never negative: the
    // tuner's codes are).
    private const int RecurrentPlan = 100;

    // The kernels, each made the first time it is asked (null where its shared memory passes the device's or its module
    // did not load: the made flags say it was tried); the convolution's module's kernels by activation.
    private readonly CudaFunction?[] _linearKernels = new CudaFunction?[2 * 3 * 3 * 6 * 2];
    private readonly bool[] _linearMade = new bool[2 * 3 * 3 * 6 * 2];
    private readonly CudaFunction?[] _recurrentKernels = new CudaFunction?[2 * 3 * 3 * 5];
    private readonly bool[] _recurrentMade = new bool[2 * 3 * 3 * 5];
    private CudaFunction?[]? _causalConv;
    private readonly Lock _linearLock = new();

    /// <inheritdoc />
    public override bool LinearAttentionKernel(Storage q, Storage k, Storage v, Storage? gate, Storage? beta, Storage state, Storage y, in LinearAttentionShape shape,
        int sequences, int tokens, int chunk, int[]? starts)
    {
        if (LinearFormOf(shape) is not (bool delta, int gateKind) || gateKind > 0 && gate is null)
        {
            return false;
        }

        shape.Check();
        if (sequences <= 0 || tokens <= 0)
        {
            return true;
        }

        var call = new LinearCall(delta, gateKind, LinearColumnsFor(shape, sequences), shape, sequences, tokens);
        Span<int> offered = stackalloc int[RecurrentLanes.Length + LinearCapacities.Length];
        int count = LinearTakes(call, q, k, v, gate, beta, state, y) ? LinearPlans(call, offered) : 0;
        if (count == 0)
        {
            return base.LinearAttentionKernel(q, k, v, gate, beta, state, y, shape, sequences, tokens, chunk, starts);
        }

        using var operation = EnterOperation();
        var startStorage = UploadStarts(starts, sequences);
        try
        {
            var operands = new LinearOperands(q, k, v, gate, beta, startStorage, LinearFlags(shape, beta, starts));
            int plan = LinearPlanOf(call, offered[..count], chunk, operands, state, y);
            RunLinearPlan(call, plan, operands, state, y);
        }
        finally
        {
            startStorage?.Release();
        }

        return true;
    }

    /// <summary>
    /// The plans CUDA offers a linear attention of the shape (RecurrentPlan + lanes for the recurrence, a chunk length for
    /// the chunked form), in the order measured; empty where its kernels do not take it (the tests prove each).
    /// </summary>
    internal int[] LinearPlansForTests(in LinearAttentionShape shape, int sequences, int tokens)
    {
        if (LinearFormOf(shape) is not (bool delta, int gateKind))
        {
            return [];
        }

        var call = new LinearCall(delta, gateKind, LinearColumnsFor(shape, sequences), shape, sequences, tokens);
        Span<int> offered = stackalloc int[RecurrentLanes.Length + LinearCapacities.Length];
        return [.. offered[..LinearPlans(call, offered)]];
    }

    /// <summary>A linear attention at the given plan (one of <see cref="LinearPlansForTests"/>), whatever the tuner would choose: false where the kernels do not take the call.</summary>
    internal bool LinearAttentionPlannedForTests(int plan, Storage q, Storage k, Storage v, Storage? gate, Storage? beta, Storage state, Storage y, in LinearAttentionShape shape,
        int sequences, int tokens, int[]? starts)
    {
        if (LinearFormOf(shape) is not (bool delta, int gateKind) || sequences <= 0 || tokens <= 0)
        {
            return false;
        }

        var call = new LinearCall(delta, gateKind, LinearColumnsFor(shape, sequences), shape, sequences, tokens);
        Span<int> offered = stackalloc int[RecurrentLanes.Length + LinearCapacities.Length];
        if (!LinearTakes(call, q, k, v, gate, beta, state, y) || !offered[..LinearPlans(call, offered)].Contains(plan))
        {
            return false;
        }

        using var operation = EnterOperation();
        var startStorage = UploadStarts(starts, sequences);
        try
        {
            RunLinearPlan(call, plan, new LinearOperands(q, k, v, gate, beta, startStorage, LinearFlags(shape, beta, starts)), state, y);
        }
        finally
        {
            startStorage?.Release();
        }

        return true;
    }

    // The rule (delta or additive) and the gate's kind (0 none, 1 per head, 2 per key channel) of a library form pair, or
    // null for another pair.
    private static (bool Delta, int GateKind)? LinearFormOf(in LinearAttentionShape shape)
    {
        bool delta = shape.Rule.Equals(LinearAttentionRules.Delta.Name, StringComparison.OrdinalIgnoreCase);
        if (!delta && !shape.Rule.Equals(LinearAttentionRules.Additive.Name, StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        int gateKind = shape.Gate.Equals(LinearAttentionGates.None.Name, StringComparison.OrdinalIgnoreCase) ? 0
            : shape.Gate.Equals(LinearAttentionGates.PerHead.Name, StringComparison.OrdinalIgnoreCase) ? 1
            : shape.Gate.Equals(LinearAttentionGates.PerKeyChannel.Name, StringComparison.OrdinalIgnoreCase) ? 2 : -1;
        return gateKind < 0 ? null : (delta, gateKind);
    }

    // A call's form, the chunked kernel's value columns a block, its shape and sizes.
    private readonly record struct LinearCall(bool Delta, int GateKind, int Columns, LinearAttentionShape Shape, int Sequences, int Tokens);

    // The operands a call reads besides its state and output, and its flags (1 L2 norm, 2 β given, 4 starts given).
    private readonly record struct LinearOperands(Storage Q, Storage K, Storage V, Storage? Gate, Storage? Beta, Storage? Starts, int Flags);

    private static int LinearFlags(in LinearAttentionShape shape, Storage? beta, int[]? starts) =>
        (shape.QueryKeyNorm == LinearQueryKeyNorm.L2 ? 1 : 0) | (beta is not null ? 2 : 0) | (starts is not null ? 4 : 0)
        | (shape.KeySharing == LinearHeadSharing.Tiled ? 8 : 0);

    // The sequences' starts on the device (the caller releases them), or null without starts.
    private Storage? UploadStarts(int[]? starts, int sequences)
    {
        if (starts is null)
        {
            return null;
        }

        var storage = Allocate(sequences, zeroed: false);
        Upload(MemoryMarshal.Cast<int, float>(starts.AsSpan(0, sequences)), storage);
        return storage;
    }

    // Whether the kernels may take the call's operands: float32 storages (no type of their own), sizes within the kernels'
    // 32-bit offsets, a grid within the device's, and the gate the form reads.
    private bool LinearTakes(in LinearCall call, Storage q, Storage k, Storage v, Storage? gate, Storage? beta, Storage state, Storage y)
    {
        var shape = call.Shape;
        long rows = (long)call.Sequences * call.Tokens;
        long gateValues = call.GateKind == 2 ? rows * shape.Heads * shape.KeyDim : rows * shape.Heads;
        long most = Math.Max(Math.Max(rows * shape.KeyHeads * shape.KeyDim, rows * shape.ValueHeads * shape.ValueDim),
            Math.Max((long)call.Sequences * shape.Heads * shape.KeyDim * shape.ValueDim, Math.Max(rows * shape.Heads * shape.ValueDim, gateValues)));
        return most <= int.MaxValue && (call.GateKind == 0 || gate is not null) && shape.Heads <= _limits.MaxGridY && call.Sequences <= _limits.MaxGridZ
               && !q.Typed && !k.Typed && !v.Typed && !state.Typed && !y.Typed && gate is not { Typed: true } && beta is not { Typed: true };
    }

    // The plans the device's kernels offer the call, written into `offered`: the recurrence at each lane count whose rows
    // fit, then the chunked form at each capacity whose shared memory fits (a prompt of a token: the recurrence alone).
    private int LinearPlans(in LinearCall call, Span<int> offered)
    {
        int count = 0;
        foreach (int lanes in RecurrentLanes)
        {
            if (RecurrentRows(call.Shape.KeyDim, lanes) is var rows and > 0 && RecurrentKernel(call.Delta, call.GateKind, lanes, rows) is not null)
            {
                offered[count++] = RecurrentPlan + lanes;
            }
        }

        int slots = LinearRowSlots(call.Shape.KeyDim, call.Columns);
        if (call.Tokens > 1 && slots > 0)
        {
            foreach (int capacity in LinearCapacities)
            {
                if (LinearKernel(call.Delta, call.GateKind, capacity, slots, call.Columns) is not null)
                {
                    offered[count++] = capacity;
                    if (capacity >= call.Tokens)
                    {
                        break;                                             // a larger capacity runs the same single chunk
                    }
                }
            }
        }

        return count;
    }

    // The call's plan: the caller's chunk length where given (1: the recurrence at its measured lanes; another: the chunked
    // form, or the recurrence where no chunked kernel takes the shape), else the measured plan among all offered (the
    // recurrence alone for a token).
    private int LinearPlanOf(in LinearCall call, ReadOnlySpan<int> offered, int chunk, LinearOperands operands, Storage state, Storage y)
    {
        int recurrent = 0;
        while (recurrent < offered.Length && offered[recurrent] > RecurrentPlan)
        {
            recurrent++;
        }

        if (chunk > 1 && call.Tokens > 1 && recurrent < offered.Length || chunk == 1 && recurrent == 0)
        {
            return chunk;                                                  // RunLinearPlan takes the capacity at or past it
        }

        var candidates = (call.Tokens <= 1 || chunk == 1 || recurrent == offered.Length) && recurrent > 0 ? offered[..recurrent] : offered;
        if (candidates.Length == 1)
        {
            return candidates[0];
        }

        var shape = call.Shape;
        var key = new TuneKey(TuneOp.LinearAttention, (call.Delta ? 3 : 0) + call.GateKind, shape.Heads, shape.KeyDim, shape.ValueDim, TuneSizes.Class(call.Tokens),
            TuneSizes.Class(call.Sequences), shape.KeyHeads * 1024 + shape.ValueHeads);
        if (TryTuned(key, candidates, candidates[0], out int known))
        {
            return known;
        }

        using var from = MeasuredFrom();
        var scratchState = Allocate(state.Length, zeroed: true);
        var scratchY = Allocate(y.Length, zeroed: false);
        try
        {
            var measured = call;
            return Tune(key, candidates, 0, plan => RunLinearPlan(measured, plan, operands, scratchState, scratchY), cold: true);
        }
        finally
        {
            scratchState.Release();
            scratchY.Release();
        }
    }

    // One launch of the plan (a chunked plan by the smallest capacity at or past its length that fits, else the largest).
    private void RunLinearPlan(in LinearCall call, int plan, in LinearOperands o, Storage state, Storage y)
    {
        var shape = call.Shape;
        CudaFunction? kernel = null;
        uint blocks, threads, shared = 0;
        int length = 1;
        if (plan > RecurrentPlan)
        {
            int lanes = plan - RecurrentPlan, columns = PtxKernels.RecurrentThreads / lanes, rows = RecurrentRows(shape.KeyDim, lanes);
            kernel = RecurrentKernel(call.Delta, call.GateKind, lanes, rows);
            (blocks, threads) = ((uint)((shape.ValueDim + columns - 1) / columns), PtxKernels.RecurrentThreads);
            shared = (uint)PtxKernels.LinearRecurrentShared(call.GateKind, lanes, rows);
        }
        else
        {
            int slots = LinearRowSlots(shape.KeyDim, call.Columns), capacity = 0;
            foreach (int c in LinearCapacities)
            {
                if (LinearKernel(call.Delta, call.GateKind, c, slots, call.Columns) is { } made)
                {
                    (kernel, capacity) = (made, c);
                    if (c >= plan)
                    {
                        break;
                    }
                }
            }

            length = Math.Clamp(plan, 1, Math.Max(1, capacity));
            (blocks, threads) = ((uint)((shape.ValueDim + call.Columns - 1) / call.Columns), PtxKernels.LinearThreads);
            shared = (uint)PtxKernels.LinearAttentionShared(call.GateKind, capacity, slots, call.Columns);
        }

        Launch(new LaunchSettings(Shared: shared), kernel!, blocks, (uint)shape.Heads, (uint)call.Sequences, threads, 1,
            P(o.Q), P(o.K), P(o.V), o.Gate is null ? 0UL : P(o.Gate), o.Beta is null ? 0UL : P(o.Beta), P(state), P(y), o.Starts is null ? 0UL : P(o.Starts),
            U(shape.Heads), U(shape.KeyHeads), U(shape.ValueHeads), U(shape.KeyDim), U(shape.ValueDim), U(call.Tokens), U(length), U(o.Flags),
            F(shape.NormEps), F(shape.Scale));
    }

    /// <inheritdoc />
    public override void CausalConvKernel(Storage x, Storage weight, Storage? bias, Storage carry, Storage y, int sequences, int tokens, int channels, int width,
        ConvActivation activation, int[]? starts)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        int keep = width - 1;
        long outputs = (long)sequences * tokens * channels, carries = (long)sequences * keep * channels;
        if (outputs + carries > int.MaxValue || (long)channels * width > int.MaxValue || sequences > _limits.MaxGridZ || (int)activation < 0 || x.Typed || weight.Typed
            || bias is { Typed: true }
            || carry.Typed || y.Typed || CausalConvKernels() is not { } kernels || (int)activation >= kernels.Length || kernels[(int)activation] is not { } kernel)
        {
            base.CausalConvKernel(x, weight, bias, carry, y, sequences, tokens, channels, width, activation, starts);
            return;
        }

        if (outputs + carries == 0)
        {
            return;
        }

        using var operation = EnterOperation();
        var next = carries > 0 ? Allocate((int)carries, zeroed: false) : null;
        var startStorage = UploadStarts(starts, sequences);
        try
        {
            int flags = (bias is not null ? 1 : 0) | (starts is not null ? 2 : 0);
            uint blocks = (uint)((channels + PtxKernels.CausalConvThreads - 1) / PtxKernels.CausalConvThreads), rows = (uint)Math.Min(tokens + keep, _limits.MaxGridY);
            Launch(default, kernel, blocks, rows, (uint)sequences, PtxKernels.CausalConvThreads, 1, P(x), P(weight), bias is null ? 0UL : P(bias), P(carry), P(y),
                next is null ? 0UL : P(next), startStorage is null ? 0UL : P(startStorage), U(sequences), U(tokens), U(channels), U(width), U(flags));
            if (next is not null)
            {
                Copy(next, carry, (int)carries);                               // the carry, after its last read
            }
        }
        finally
        {
            next?.Release();
            startStorage?.Release();
        }
    }

    // The chunked kernel's value columns a block: 32, or 16 where a block of 32 a head and sequence would leave the device's
    // multiprocessors (its reported count) without one each.
    private int LinearColumnsFor(in LinearAttentionShape shape, int sequences)
    {
        long blocks32 = (long)(shape.ValueDim + 31) / 32 * shape.Heads * sequences;
        return blocks32 >= _multiprocessors || LinearRowSlots(shape.KeyDim, 16) == 0 ? 32 : 16;
    }

    // The chunked kernel's row slots (a power of two) for a key dim at `columns` value columns a block, or 0 past the most.
    private static int LinearRowSlots(int keyDim, int columns)
    {
        int groups = PtxKernels.LinearThreads / columns, need = (keyDim + groups - 1) / groups;
        int slots = (int)BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, need));
        return slots <= PtxKernels.LinearRowSlotsMost ? slots : 0;
    }

    // The recurrent kernel's rows a lane (a power of two) for a key dim at `lanes` lanes a column, or 0 past the most.
    private static int RecurrentRows(int keyDim, int lanes)
    {
        int rows = (int)BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, (keyDim + lanes - 1) / lanes));
        return rows <= PtxKernels.RecurrentRowsMost ? rows : 0;
    }

    // The chunked kernel of (rule, gate kind, capacity, row slots, columns), made the first time; null where it does not fit
    // the device's reported limits or its module did not load.
    private CudaFunction? LinearKernel(bool delta, int gateKind, int capacity, int slots, int columns)
    {
        int slot = (((((delta ? 1 : 0) * 3 + gateKind) * LinearCapacities.Length + Array.IndexOf(LinearCapacities, capacity)) * LinearSlotClasses
                     + BitOperations.Log2((uint)slots)) * LinearColumnChoices.Length) + Array.IndexOf(LinearColumnChoices, columns);
        return KernelOnce(_linearKernels, _linearMade, slot, () => MakeLinearKernel(delta, gateKind, capacity, slots, columns));
    }

    // The recurrent kernel of (rule, gate kind, lanes, rows), made the first time; null where its stage's shared memory
    // passes the device's reported limit or its module did not load.
    private CudaFunction? RecurrentKernel(bool delta, int gateKind, int lanes, int rows)
    {
        int slot = (((delta ? 1 : 0) * 3 + gateKind) * RecurrentLanes.Length + Array.IndexOf(RecurrentLanes, lanes)) * RecurrentRowClasses + BitOperations.Log2((uint)rows);
        return KernelOnce(_recurrentKernels, _recurrentMade, slot, () =>
        {
            string name = PtxKernels.LinearRecurrentName(delta, gateKind, lanes, rows);
            int bytes = PtxKernels.LinearRecurrentShared(gateKind, lanes, rows);
            if (bytes > _limits.SharedPerBlockOptin)
            {
                KeepPath($"{name}: not made, {SharedReason(name, 0, bytes)}");
                return null;
            }

            bool approximate = ComputeResources.LinearAttentionApproximateNorm;
            return LoadLinearModule(name, Ptx(header => PtxKernels.LinearRecurrentModule(header, delta, gateKind, lanes, rows, approximate).Source), bytes);
        });
    }

    // A kernel of a table, made once under the lock (its flag set after it, null or not).
    private CudaFunction? KernelOnce(CudaFunction?[] kernels, bool[] made, int slot, Func<CudaFunction?> make)
    {
        if (Volatile.Read(ref made[slot]))
        {
            return kernels[slot];
        }

        lock (_linearLock)
        {
            if (!made[slot])
            {
                kernels[slot] = make();
                Volatile.Write(ref made[slot], true);
            }

            return kernels[slot];
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private CudaFunction? MakeLinearKernel(bool delta, int gateKind, int capacity, int slots, int columns)
    {
        string name = PtxKernels.LinearAttentionName(delta, gateKind, capacity, slots, columns);
        int bytes = PtxKernels.LinearAttentionShared(gateKind, capacity, slots, columns);
        if (bytes > _limits.SharedPerBlockOptin)
        {
            KeepPath($"{name}: not made, {SharedReason(name, 0, bytes)}");
            return null;
        }

        return LoadLinearModule(name, Ptx(header => PtxKernels.LinearAttentionModule(header, delta, gateKind, capacity, slots, columns).Source), bytes);
    }

    // A linear-attention module's kernel (its dynamic shared memory declared), or null where it did not load (its reason kept).
    private CudaFunction? LoadLinearModule(string name, PtxText text, int sharedBytes)
    {
        if (LoadModuleText(name, text, out string? reason) is not { } loaded)
        {
            KeepPath($"{name}: not loaded ({reason})");
            KeepFailure($"{name}: {reason}");
            return null;
        }

        using var quiet = DeviceException.Handled();
        try
        {
            return loaded.Function(name, PtxKernels.LinearAttentionParameterCount, sharedBytes, -1);
        }
        catch (CudaException e)
        {
            KeepPath($"{name}: not loaded ({e.Message})");
            KeepFailure($"{name}: {e.Message}");
            return null;
        }
    }

    // The causal convolution's kernels by activation (its module loaded the first time), or null where it did not load.
    private CudaFunction?[]? CausalConvKernels()
    {
        if (Volatile.Read(ref _causalConv) is { } made)
        {
            return made;
        }

        lock (_linearLock)
        {
            if (_causalConv is null)
            {
                var activations = Enum.GetValues<ConvActivation>();
                var kernels = new CudaFunction?[activations.Max(a => (int)a) + 1];
                var text = Ptx(header => PtxKernels.CausalConvModule(header).Source);
                if (LoadModuleText("causal conv", text, out string? reason) is { } loaded)
                {
                    using var quiet = DeviceException.Handled();
                    try
                    {
                        foreach (var activation in activations)
                        {
                            kernels[(int)activation] = loaded.Function(PtxKernels.CausalConvName(activation), PtxKernels.CausalConvParameterCount, 0, -1);
                        }
                    }
                    catch (CudaException e)
                    {
                        Array.Clear(kernels);
                        KeepFailure($"causal conv: {e.Message}");
                    }
                }
                else
                {
                    KeepFailure($"causal conv: {reason}");
                }

                Volatile.Write(ref _causalConv, kernels);
            }

            return _causalConv;
        }
    }
}
