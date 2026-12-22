// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Numerics;
using Idrak.Abstraction.Operations;

namespace Idrak.Gpu.Vulkan;

// The operations that run as generated SPIR-V kernels (VulkanKernels), each passing its storages and push constants in
// the order its kernel declares them. A case a kernel does not cover (a storage larger than the device binds, except
// where an operation binds it in windows: VulkanBackend.LargeStorage.cs; a head size beyond the attention kernels, more
// workgroups than the device takes, a permutation of more than six dimensions) goes to the host fallback, as every
// operation without a kernel does.
internal sealed partial class VulkanBackend : IKernelAvailability
{
    // The kernel `spec` built for this device: its width, and reductions finished in subgroups where the device reports
    // subgroup shuffles for compute shaders (one VulkanKernel a width for the process: devices of one width share it).
    private VulkanKernel Kernel(VulkanKernelSpec spec) => KernelAt(spec, Width, Limits.SubgroupReductions);

    // The kernel `spec` built for workgroups of `width`, its reductions finished in subgroups or not (the tuned operations
    // try narrower widths than the device's, and both reductions: the same bits, measured for speed).
    private VulkanKernel KernelAt(VulkanKernelSpec spec, int width, bool subgroups) =>
        spec.KernelAt(width, subgroups && Limits.SubgroupReductions ? Math.Min(width, Limits.Butterfly) : 0);

    // Workgroup widths a tuned operation tries: the device's, half and twice it, within MinWidth (and whole subgroups),
    // MaxWidth and the device's limits.
    private int[] CandidateWidths => _candidateWidths ??= [.. new[] { Width, Width / 2, Width * 2 }.Where(CandidateWidth)];

    private int[]? _candidateWidths;

    // Whether `width` is one of CandidateWidths (a stored width is checked so: computed, nothing searched for).
    private bool CandidateWidth(int width) => width == Width
        || (width == Width / 2 || width == Width * 2) && width >= Math.Max(VulkanKernels.MinWidth, Limits.SubgroupSize) && width <= VulkanKernels.MaxWidth
            && width <= Limits.MaxInvocations && width <= Limits.MaxSizeX && VulkanKernels.SharedBytesBound(width) <= Limits.SharedBytes;

    // A tuned choice carries its workgroup width as log2 in bits 24 and up, Plain (bit 23) for reductions through
    // workgroup memory alone where the device has subgroup arithmetic, and the operation's own part in bits 0 to 22.
    private static int WithWidth(int width, int rest) => (BitOperations.Log2((uint)width) << 24) | rest;

    private static int WidthOf(int choice) => 1 << ((choice >> 24) & 31);

    private const int Plain = 1 << 23, Rest = Plain - 1;

    // Whether a choice uses subgroup reductions: where the device has them, unless Plain.
    private bool SubgroupsOf(int choice) => Limits.SubgroupReductions && (choice & Plain) == 0;

    // The reduction variants a tuned kernel with reductions tries: subgroups (where reported) and plain.
    private int[] ReductionFlags => Limits.SubgroupReductions ? [0, Plain] : [0];

    // IDRAK_VULKAN_KERNELS=0 runs every operation through the host fallback (to compare or to isolate a kernel).
    private static readonly bool KernelsOff = Environment.GetEnvironmentVariable("IDRAK_VULKAN_KERNELS") is "0" or "false";

    // Why the kernels are off as a whole, for listings, diagnostics and the host-fallback event.
    string? IKernelAvailability.KernelsUnavailable() => KernelsOff ? "turned off by IDRAK_VULKAN_KERNELS=0" : null;

    /// <summary>Whether the kernels are on and every storage fits in one binding (maxStorageBufferRange).</summary>
    // Whether an operand holds values kept as stored in a type of their own (not float32's words): the rows kernels here
    // read float32 words, so a norm's gain so kept is read by the host's norm through its type (never a wider copy made).
    private static bool StoredOperand(Storage? s) => s is { Typed: true } && s.Type.Native != NativeKind.Float32;

    private bool Fit(params ReadOnlySpan<Storage> storages)
    {
        if (KernelsOff)
        {
            return false;
        }

        foreach (var s in storages)
        {
            if (BlockBytes(s.Length) > MaxStorageBytes)
            {
                return false;
            }
        }

        return true;
    }

    // Groups of an element-wise (grid-stride) dispatch over n elements: one per `Width` elements, at most what the device
    // takes (the kernels loop over the rest).
    private uint GridGroups(long n) => (uint)Math.Clamp((n + Width - 1) / Width, 1, Limits.MaxGroupsX);

    // Groups of a row kernel: one per row, at most what the device takes.
    private uint RowGroups(long rows) => (uint)Math.Clamp(rows, 1, Limits.MaxGroupsX);

    // Push constants as 4-byte words, on the stack.
    private ref struct Push
    {
        private readonly Span<byte> _bytes;
        private int _length;

        public Push(Span<byte> bytes) => _bytes = bytes;

        public ReadOnlySpan<byte> Bytes => _bytes[.._length];

        public Push I(int value)
        {
            BinaryPrimitives.WriteInt32LittleEndian(_bytes[_length..], value);
            _length += 4;
            return this;
        }

        public Push U(uint value)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(_bytes[_length..], value);
            _length += 4;
            return this;
        }

        public Push F(float value)
        {
            BinaryPrimitives.WriteSingleLittleEndian(_bytes[_length..], value);
            _length += 4;
            return this;
        }

        public Push B(bool value) => I(value ? 1 : 0);
    }


    // Dispatches a generated kernel.
    private void Run(VulkanKernelSpec kernel, uint groupsX, uint groupsY, uint groupsZ, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push) =>
        DispatchKernel(Kernel(kernel), groupsX, groupsY, groupsZ, storages, push);

    // Dispatches a generated kernel built for workgroups of `width`, with subgroup reductions or not.
    private void RunAt(VulkanKernelSpec kernel, int width, uint groupsX, uint groupsY, uint groupsZ, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push,
        bool? subgroups = null)
    {
        bool sub = subgroups ?? Limits.SubgroupReductions;
        DispatchKernel(width == Width && sub == Limits.SubgroupReductions ? Kernel(kernel) : KernelAt(kernel, width, sub), groupsX, groupsY, groupsZ, storages, push);
    }

    // Dispatches an element-wise kernel over n elements.
    private void Grid(VulkanKernelSpec kernel, long n, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push)
    {
        if (n > 0)
        {
            Run(kernel, GridGroups(n), 1, 1, storages, push);
        }
    }

    // Dispatches a row kernel (`kernels`: it and its narrow twin, VulkanKernels.Row(RowsSoftmax) ...): a workgroup per row,
    // or its narrow twin (an invocation per row). Which is faster is measured once per class of the shape (VulkanTuneOp.Rows:
    // TuneSizes' classes of the rows and the columns, so a batch of another size reads its class's choice instead of
    // measuring again), a class none measured taking the nearest measured one's (TryLent); before that, and with
    // IDRAK_AUTOTUNE=0, rows of at most a quarter of the workgroup width go narrow (a workgroup per row would leave three
    // quarters of it idle).
    private void Rows((VulkanKernelSpec Wide, VulkanKernelSpec Narrow) kernels, int rows, int cols, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push)
    {
        if (rows <= 0)
        {
            return;
        }

        var (kernel, narrowName) = kernels;
        int id = kernel.StableId;
        int fallback = cols <= Width / 4 ? RowsNarrow : 0;
        var key = RowsKey(id, rows, cols);
        if (!(TryTuned(key, out int choice) || TryLentKnown(key, out choice)) || (choice & Plain) != 0 && !Limits.SubgroupReductions)
        {
            choice = fallback;
            if (CanTune)
            {
                // A class none measured: the nearest measured class's choice within ComputeResources.TuningNeighbourOctaves.
                choice = TryLent(key, [RowsNarrow, .. ReductionFlags], out int lent) && ((lent & Plain) == 0 || Limits.SubgroupReductions) ? lent
                    : MeasureRows(key, kernel, narrowName, fallback, rows, cols, storages, push);
            }
        }

        RunRows(kernel, narrowName, choice, rows, storages, push);
    }

    // A row kernel's choice key: its kernel and the classes of its rows and columns (TuneSizes.Class).
    internal static VulkanTuneKey RowsKey(int kernel, int rows, int cols) => new(VulkanTuneOp.Rows, kernel, TuneSizes.Class(rows), TuneSizes.Class(cols), 0);

    // Measures a row kernel's candidates: an invocation per row, a workgroup per row (with subgroup reductions where
    // reported, and through workgroup memory alone). Kept apart from Rows so its usual calls make no closure.
    // The clearly slower candidates are left out on parts of each row's columns (VulkanParts), as the kernels' push layout
    // describes them (VulkanKernel.RowLengthWord: the row length a part sets lower, RowShareWords: the words lowered in
    // proportion), the two twins' alike and the length word holding `cols`; so no measurement dispatch's length is set by
    // the row's (an invocation a row takes its whole length). Every row kernel declares its layout (a test checks it); a
    // kernel that did not would run every candidate whole.
    private int MeasureRows(VulkanTuneKey key, VulkanKernelSpec kernel, VulkanKernelSpec narrowName, int fallback, int rows, int cols, ReadOnlySpan<Storage> storages,
        ReadOnlySpan<byte> push)
    {
        var saved = storages.ToArray();
        var pushed = push.ToArray();
        var (wide, narrow) = (Kernel(kernel), Kernel(narrowName));
        int at = wide.RowLengthWord;
        bool columns = at >= 0 && at == narrow.RowLengthWord && wide.RowShareWords == narrow.RowShareWords && 4 * at + 4 <= pushed.Length
                       && BinaryPrimitives.ReadInt32LittleEndian(pushed.AsSpan(4 * at)) == cols;
        return TuneWithScratch(key, [RowsNarrow, .. ReductionFlags], fallback == RowsNarrow ? 0 : 1, saved,          // RowsNarrow at 0, 0 at 1
            wide.Writes | narrow.Writes,
            (candidate, bound) => RunRows(kernel, narrowName, candidate, rows, bound, pushed),
            partsOf: !columns ? null : bound => new VulkanParts(cols, "columns", static (_, _) => true,
                (candidate, part) => RunRows(kernel, narrowName, candidate, rows, bound, ColumnPart(pushed, wide, cols, part))));
    }

    // A row kernel's push constants for a part of `part` of each row's `cols` columns: its row length set to it, each word
    // that shares in it lowered in proportion (VulkanKernel.RowLengthWord, RowShareWords).
    private static byte[] ColumnPart(byte[] push, VulkanKernel kernel, int cols, int part)
    {
        var made = (byte[])push.Clone();
        BinaryPrimitives.WriteInt32LittleEndian(made.AsSpan(4 * kernel.RowLengthWord), part);
        for (uint words = kernel.RowShareWords; words != 0; words &= words - 1)
        {
            int at = 4 * BitOperations.TrailingZeroCount(words);
            if (at + 4 <= made.Length)
            {
                BinaryPrimitives.WriteInt32LittleEndian(made.AsSpan(at), (int)((long)BinaryPrimitives.ReadInt32LittleEndian(made.AsSpan(at)) * part / cols));
            }
        }

        return made;
    }

    private const int RowsNarrow = 1;

    private void RunRows(VulkanKernelSpec kernel, VulkanKernelSpec narrowName, int choice, int rows, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push)
    {
        if (choice == RowsNarrow)
        {
            Run(narrowName, GridGroups(rows), 1, 1, storages, push);
        }
        else
        {
            RunAt(kernel, Width, RowGroups(rows), 1, 1, storages, push, SubgroupsOf(choice));
        }
    }

    // A number for a kernel name that is the same in every process (FNV-1a: VulkanKernelSpec.StableIdOf).
    private static int StableId(string name) => VulkanKernelSpec.StableIdOf(name);

    // Tune with the storages a candidate writes (bit i of `writes`: storage i) replaced by scratch storages of their
    // lengths, so measuring leaves the caller's storages as they were (an in-place kernel reads its input and writes the
    // scratch). `rotated` (bit i: storage i, read only): a decoding-sized choice's weights, timed replayed over copies of
    // them rotated past the L2 (VulkanReplay), as a step reads them; `replayOf`, where the weights are not among
    // `storages` (a mixture's experts' weights), makes that replay from the bound storages (the scratch in place of the
    // written ones). `inPass`: a choice its caller asks once a use (a stored product's lane at its dispatch), a tie of its
    // cold timing re-timed inside the real pass (Tune's inPass). `partsOf`: how the candidates run on a part of the
    // operation's rows, over the bound storages (VulkanParts: the clearly slower ones are left out on parts).
    private int TuneWithScratch(VulkanTuneKey key, ReadOnlySpan<int> candidates, int formula, Storage[] storages, ulong writes,
        Action<int, Storage[]> run, ulong rotated = 0, bool inPass = false, Func<Storage[], VulkanReplay>? replayOf = null,
        Func<Storage[], VulkanParts>? partsOf = null)
    {
        int[] candidateList = candidates.ToArray();
        int chosen = candidateList.Length > 0 ? candidateList[Math.Max(formula, 0)] : 0;   // the formula's (at `formula`; −1: the first)
        var lengths = new int[storages.Length];
        for (int i = 0; i < storages.Length; i++)
        {
            lengths[i] = (writes & (1UL << i)) != 0 ? storages[i].Length : 0;
        }

        WithScratch(lengths, scratch =>
        {
            var bound = new Storage[storages.Length];
            for (int i = 0; i < storages.Length; i++)
            {
                bound[i] = (writes & (1UL << i)) != 0 ? scratch[i] : storages[i];
            }

            VulkanReplay? replay = replayOf?.Invoke(bound);
            rotated &= ~writes;
            if (replay is null && rotated != 0)
            {
                var at = Enumerable.Range(0, storages.Length).Where(i => (rotated & (1UL << i)) != 0).ToArray();
                replay = new VulkanReplay([.. at.Select(i => bound[i])], (c, operands) =>
                {
                    var on = (Storage[])bound.Clone();
                    for (int j = 0; j < at.Length; j++)
                    {
                        on[at[j]] = operands[j];
                    }

                    run(c, on);
                });
            }

            // Weights rotated for a replay: a decoding step's product, whose tie (where no replay could be made) is re-timed by
            // its uses' segments, never over whole prompt passes.
            chosen = Tune(key, candidateList, formula, c => run(c, bound), replay, inPass, partsOf?.Invoke(bound), stepSized: rotated != 0);
        });
        return chosen;
    }

    // ------------------------------------------------------------------ element-wise

    public override void FillKernel(Storage y, int n, float value)
    {
        if (!Fit(y))
        {
            base.FillKernel(y, n, value);
            return;
        }

        Span<byte> b = stackalloc byte[8];
        Grid(VulkanKernels.FillKernel, n, [y], new Push(b).I(n).F(value).Bytes);
    }

    public override void Copy(Storage x, Storage y, int n)
    {
        // n values: a typed storage's stored bytes, copied as words where they fill whole words; a conversion between
        // types on the device where its kernel takes both types (VulkanBackend.Convert.cs); any other conversion, or bytes
        // ending inside a word, the host's.
        long bytes = CopiedBytes(x, y, n);
        if (bytes < 0 && ConvertCopy(x, y, n))
        {
            return;
        }

        if (bytes < 0 || bytes % sizeof(float) != 0 || !Fit(x, y))
        {
            base.Copy(x, y, n);
            return;
        }

        int words = checked((int)(bytes / sizeof(float)));
        Span<byte> b = stackalloc byte[4];
        Grid(VulkanKernels.CopyKernel, words, [x, y], new Push(b).I(words).Bytes);
    }

    public override void UnaryKernel(UnaryOp op, Storage x, Storage y, int n)
    {
        if (!Fit(x, y))
        {
            base.UnaryKernel(op, x, y, n);
            return;
        }

        Span<byte> b = stackalloc byte[4];
        Grid(VulkanKernels.UnaryKernels[(int)op], n, [x, y], new Push(b).I(n).Bytes);
    }

    public override void UnaryBackwardKernel(UnaryOp op, Storage x, Storage y, Storage dy, Storage dx, int n)
    {
        if (!Fit(x, y, dy, dx))
        {
            base.UnaryBackwardKernel(op, x, y, dy, dx, n);
            return;
        }

        Span<byte> b = stackalloc byte[4];
        Grid(VulkanKernels.UnaryBackwardKernels[(int)op], n, [x, y, dy, dx], new Push(b).I(n).Bytes);
    }

    public override void BinaryKernel(BinaryOp op, Storage a, Storage b, Storage c, int n)
    {
        if (!Fit(a, b, c))
        {
            base.BinaryKernel(op, a, b, c, n);
            return;
        }

        Span<byte> p = stackalloc byte[4];
        Grid(VulkanKernels.BinaryKernels[(int)op], n, [a, b, c], new Push(p).I(n).Bytes);
    }

    public override void AffineKernel(Storage x, Storage y, int n, float alpha, float beta)
    {
        if (!Fit(x, y))
        {
            base.AffineKernel(x, y, n, alpha, beta);
            return;
        }

        Span<byte> b = stackalloc byte[12];
        Grid(VulkanKernels.AffineKernel, n, [x, y], new Push(b).I(n).F(alpha).F(beta).Bytes);
    }

    public override void AxpyKernel(Storage x, Storage y, int n, float alpha)
    {
        if (!Fit(x, y))
        {
            base.AxpyKernel(x, y, n, alpha);
            return;
        }

        Span<byte> b = stackalloc byte[8];
        Grid(VulkanKernels.AxpyKernel, n, [x, y], new Push(b).I(n).F(alpha).Bytes);
    }

    public override void MulAddKernel(Storage a, Storage b, Storage c, int n)
    {
        if (!Fit(a, b, c))
        {
            base.MulAddKernel(a, b, c, n);
            return;
        }

        Span<byte> p = stackalloc byte[4];
        Grid(VulkanKernels.MulAddKernel, n, [a, b, c], new Push(p).I(n).Bytes);
    }

    [ReadsStored(nameof(v))]
    public override void AddRowVectorKernel(Storage a, Storage v, Storage c, int rows, int cols)
    {
        if (StoredOperand(v) ? !StoredRowVector(a, v, c, rows, cols, gelu: false) : !Fit(a, v, c))
        {
            base.AddRowVectorKernel(a, v, c, rows, cols);
            return;
        }

        if (StoredOperand(v))
        {
            return;                                                         // a bias kept as stored, read through its type
        }

        Span<byte> b = stackalloc byte[8];
        Grid(VulkanKernels.AddRowVectorKernel, (long)rows * cols, [a, v, c], new Push(b).I(rows * cols).I(cols).Bytes);
    }

    public override void SumRowsKernel(Storage x, Storage y, int rows, int cols)
    {
        if (!Fit(x, y))
        {
            base.SumRowsKernel(x, y, rows, cols);
            return;
        }

        Span<byte> b = stackalloc byte[8];
        Grid(VulkanKernels.SumRowsKernel, cols, [x, y], new Push(b).I(rows).I(cols).Bytes);
    }

    public override void SumKernel(Storage x, Storage result, int n, float scale)
    {
        if (!Fit(x, result))
        {
            base.SumKernel(x, result, n, scale);
            return;
        }

        int groups = SumGroups(n);
        if (groups == 1)
        {
            Span<byte> b = stackalloc byte[8];
            Run(VulkanKernels.SumKernel, 1, 1, 1, [x, result], new Push(b).I(n).F(scale).Bytes);
            return;
        }

        var part = _sumPartials.Get(this, MostSumGroups);
        Span<byte> first = stackalloc byte[4];
        Run(VulkanKernels.SumPartialsKernel, (uint)groups, 1, 1, [x, part], new Push(first).I(n).Bytes);
        FinishSum(part, result, groups, scale, accumulate: false);
    }

    public override void SumSquaresKernel(Storage x, Storage total, int n)
    {
        if (!Fit(x, total))
        {
            base.SumSquaresKernel(x, total, n);
            return;
        }

        int groups = SumGroups(n);
        if (groups == 1)
        {
            Span<byte> b = stackalloc byte[4];
            Run(VulkanKernels.SumSquaresKernel, 1, 1, 1, [x, total], new Push(b).I(n).Bytes);
            return;
        }

        var part = _sumPartials.Get(this, MostSumGroups);
        Span<byte> first = stackalloc byte[8];
        Run(VulkanKernels.SumSquaresPartialsKernel, (uint)groups, 1, 1, [x, part], new Push(first).I(n).I(0).Bytes);
        FinishSum(part, total, groups, 1f, accumulate: true);
    }

    // The most groups a whole sum's first pass takes (as CUDA's SumBlocks and HIP's): any device filled, the grid stride
    // covering the rest. A fixed number, so a sum's order depends on n and the width alone (rule 86).
    private const int MostSumGroups = 1024;

    // Groups of a whole sum's first pass: one per width of elements (one load per invocation), at most MostSumGroups; a
    // sum of at most a width of elements takes one group and no second pass (the single-group kernels, rule 82).
    private int SumGroups(int n) => (int)Math.Min(Math.Max(1L, ((long)n + Width - 1) / Width), Math.Min(MostSumGroups, Limits.MaxGroupsX));

    // The second pass: one workgroup adds the groups' partial sums in order.
    private void FinishSum(Storage part, Storage output, int groups, float scale, bool accumulate)
    {
        Span<byte> b = stackalloc byte[12];
        Run(VulkanKernels.SumPartialsFinishKernel, 1, 1, 1, [part, output], new Push(b).I(groups).F(scale).I(accumulate ? 1 : 0).Bytes);
    }

    // The partial sums of whole sums (SumKernel, SumSquaresKernel), kept between calls and reused in queue order.
    private readonly KeptScratch _sumPartials = new();

    public override void AxpyAtKernel(Storage x, Storage y, int offset, float alpha)
    {
        if (!Fit(x, y))
        {
            base.AxpyAtKernel(x, y, offset, alpha);
            return;
        }

        Span<byte> b = stackalloc byte[8];
        Run(VulkanKernels.AxpyAtKernel, 1, 1, 1, [x, y], new Push(b).I(offset).F(alpha).Bytes);
    }

    public override void AddBroadcastScalarKernel(Storage s, Storage y, int n, float scale)
    {
        if (!Fit(s, y))
        {
            base.AddBroadcastScalarKernel(s, y, n, scale);
            return;
        }

        Span<byte> b = stackalloc byte[8];
        Grid(VulkanKernels.AddBroadcastScalarKernel, n, [s, y], new Push(b).I(n).F(scale).Bytes);
    }

    public override void InvSqrtKernel(Storage x, Storage y, int n, float eps)
    {
        if (!Fit(x, y))
        {
            base.InvSqrtKernel(x, y, n, eps);
            return;
        }

        Span<byte> b = stackalloc byte[8];
        Grid(VulkanKernels.InvSqrtKernel, n, [x, y], new Push(b).I(n).F(eps).Bytes);
    }

    [ReadsStored(nameof(bias))]
    public override void BiasGeluKernel(Storage x, Storage bias, Storage y, int n, int cols)
    {
        if (StoredOperand(bias) ? !StoredRowVector(x, bias, y, n / Math.Max(1, cols), cols, gelu: true) : !Fit(x, bias, y))
        {
            base.BiasGeluKernel(x, bias, y, n, cols);
            return;
        }

        if (StoredOperand(bias))
        {
            return;                                                         // a bias kept as stored, read through its type
        }

        Span<byte> b = stackalloc byte[8];
        Grid(VulkanKernels.BiasGeluKernel, n, [x, bias, y], new Push(b).I(n).I(cols).Bytes);
    }

    public override void GatedActivationKernel(Storage gate, Storage up, Storage y, int n, int kind)
    {
        if (!Fit(gate, up, y))
        {
            base.GatedActivationKernel(gate, up, y, n, kind);
            return;
        }

        Span<byte> b = stackalloc byte[8];
        Grid(VulkanKernels.GatedActivationKernel, n, [gate, up, y], new Push(b).I(n).I(kind).Bytes);
    }

    public override void GatedActivationBackwardKernel(Storage gate, Storage up, Storage dy, Storage dgate, Storage dup, int n, int kind, int flags)
    {
        if (!Fit(gate, up, dy, dgate, dup))
        {
            base.GatedActivationBackwardKernel(gate, up, dy, dgate, dup, n, kind, flags);
            return;
        }

        Span<byte> b = stackalloc byte[12];
        Grid(VulkanKernels.GatedActivationBackwardKernel, n, [gate, up, dy, dgate, dup], new Push(b).I(n).I(kind).I(flags).Bytes);
    }

    public override void SgdStepKernel(Storage p, Storage g, Storage? v, int n, float lr, float momentum)
    {
        if (v is null)
        {
            Axpy(g, p, n, -lr);
            return;
        }

        if (!Fit(p, g, v))
        {
            base.SgdStepKernel(p, g, v, n, lr, momentum);
            return;
        }

        Span<byte> b = stackalloc byte[12];
        Grid(VulkanKernels.SgdMomentumKernel, n, [p, g, v], new Push(b).I(n).F(lr).F(momentum).Bytes);
    }

    public override void AdamStepKernel(Storage p, Storage g, Storage m, Storage v, int n, float lr, float beta1, float beta2, float eps)
    {
        if (!Fit(p, g, m, v))
        {
            base.AdamStepKernel(p, g, m, v, n, lr, beta1, beta2, eps);
            return;
        }

        Span<byte> b = stackalloc byte[20];
        Grid(VulkanKernels.AdamKernel, n, [p, g, m, v], new Push(b).I(n).F(lr).F(beta1).F(beta2).F(eps).Bytes);
    }

    public override void DropoutKernel(Storage x, Storage y, int n, float p, uint seed)
    {
        if (!Fit(x, y))
        {
            base.DropoutKernel(x, y, n, p, seed);
            return;
        }

        Span<byte> b = stackalloc byte[16];
        Grid(VulkanKernels.DropoutKernel, n, [x, y], new Push(b).I(n).F(p).F(1f / (1f - p)).U(seed).Bytes);
    }

    public override void DropoutBackwardKernel(Storage dy, Storage dx, int n, float p, uint seed)
    {
        if (!Fit(dy, dx))
        {
            base.DropoutBackwardKernel(dy, dx, n, p, seed);
            return;
        }

        Span<byte> b = stackalloc byte[16];
        Grid(VulkanKernels.DropoutBackwardKernel, n, [dy, dx], new Push(b).I(n).F(p).F(1f / (1f - p)).U(seed).Bytes);
    }

    public override void ClipFactorKernel(Storage sumSquares, Storage factor, float maxNorm)
    {
        if (!Fit(sumSquares, factor))
        {
            base.ClipFactorKernel(sumSquares, factor, maxNorm);
            return;
        }

        Span<byte> b = stackalloc byte[4];
        Run(VulkanKernels.ClipFactorKernel, 1, 1, 1, [sumSquares, factor], new Push(b).F(maxNorm).Bytes);
    }

    // ------------------------------------------------------------------ rows

    public override void SoftmaxKernel(Storage x, Storage y, int rows, int cols, bool log)
    {
        if (!Fit(x, y))
        {
            base.SoftmaxKernel(x, y, rows, cols, log);
            return;
        }

        Span<byte> b = stackalloc byte[12];
        Rows(VulkanKernels.Row(VulkanKernels.RowsSoftmax), rows, cols, [x, y], new Push(b).I(rows).I(cols).B(log).Bytes);
    }

    public override void SoftmaxBackwardKernel(Storage y, Storage dy, Storage dx, int rows, int cols, bool log)
    {
        if (!Fit(y, dy, dx))
        {
            base.SoftmaxBackwardKernel(y, dy, dx, rows, cols, log);
            return;
        }

        Span<byte> b = stackalloc byte[12];
        Rows(VulkanKernels.Row(VulkanKernels.RowsSoftmaxBackward), rows, cols, [y, dy, dx], new Push(b).I(rows).I(cols).B(log).Bytes);
    }

    public override void ScaleMaskSoftmaxKernel(Storage x, Storage? mask, Storage y, int rows, int cols, int maskRows, float scale)
    {
        if (!Fit(x, mask ?? x, y))
        {
            base.ScaleMaskSoftmaxKernel(x, mask, y, rows, cols, maskRows, scale);
            return;
        }

        Span<byte> b = stackalloc byte[20];
        Rows(VulkanKernels.Row(VulkanKernels.RowsScaleMaskSoftmax), rows, cols, [x, mask ?? x, y], new Push(b).I(rows).I(cols).I(maskRows).F(scale).B(mask is not null).Bytes);
    }

    public override void RmsNormKernel(Storage x, Storage y, Storage inv, int rows, int cols, float eps)
    {
        if (!Fit(x, y, inv))
        {
            base.RmsNormKernel(x, y, inv, rows, cols, eps);
            return;
        }

        Span<byte> b = stackalloc byte[12];
        Rows(VulkanKernels.Row(VulkanKernels.RowsRmsNorm), rows, cols, [x, y, inv], new Push(b).I(rows).I(cols).F(eps).Bytes);
    }

    public override void RmsNormBackwardKernel(Storage dy, Storage y, Storage inv, Storage dx, int rows, int cols)
    {
        if (!Fit(dy, y, inv, dx))
        {
            base.RmsNormBackwardKernel(dy, y, inv, dx, rows, cols);
            return;
        }

        Span<byte> b = stackalloc byte[8];
        Rows(VulkanKernels.Row(VulkanKernels.RowsRmsNormBackward), rows, cols, [dy, y, inv, dx], new Push(b).I(rows).I(cols).Bytes);
    }

    [ReadsStored(nameof(gain))]
    public override void RmsNormAffineKernel(Storage x, Storage gain, Storage y, int rows, int cols, float eps, float offset)
    {
        // A gain kept as stored: its type read in registers (VulkanBackend.Gains.cs), else the host's norm.
        Span<byte> b = stackalloc byte[16];
        var push = new Push(b).I(rows).I(cols).F(eps).F(offset).Bytes;
        if (StoredOperand(gain) ? !StoredGainRows(StoredNorm.Affine, gain, "rms_norm_affine", rows, cols, [x, gain, y], push) : !Fit(x, gain, y))
        {
            base.RmsNormAffineKernel(x, gain, y, rows, cols, eps, offset);
            return;
        }

        if (!StoredOperand(gain))
        {
            Rows(VulkanKernels.Row(VulkanKernels.RowsRmsNormAffine), rows, cols, [x, gain, y], push);
        }
    }

    [ReadsStored(nameof(gain))]
    public override void AddRmsNormAffineKernel(Storage a, Storage b, Storage sum, Storage gain, Storage y, int rows, int cols, float eps, float offset)
    {
        Span<byte> p = stackalloc byte[16];
        var push = new Push(p).I(rows).I(cols).F(eps).F(offset).Bytes;
        if (StoredOperand(gain) ? !StoredGainRows(StoredNorm.AddAffine, gain, "add_rms_norm_affine", rows, cols, [a, b, sum, gain, y], push) : !Fit(a, b, sum, gain, y))
        {
            base.AddRmsNormAffineKernel(a, b, sum, gain, y, rows, cols, eps, offset);
            return;
        }

        if (!StoredOperand(gain))
        {
            Rows(VulkanKernels.Row(VulkanKernels.RowsAddRmsNormAffine), rows, cols, [a, b, sum, gain, y], push);
        }
    }

    [ReadsStored(nameof(gamma), nameof(beta))]
    public override void LayerNormFusedKernel(Storage x, Storage gamma, Storage beta, Storage y, int rows, int cols, float eps)
    {
        // A gain or shift kept as stored (both of one type where both are): read through its type (VulkanBackend.Gains.cs),
        // else the host's norm.
        Span<byte> b = stackalloc byte[12];
        var push = new Push(b).I(rows).I(cols).F(eps).Bytes;
        var (storedGain, storedShift) = (StoredOperand(gamma), StoredOperand(beta));
        if (storedGain || storedShift)
        {
            var norm = storedGain ? storedShift ? StoredNorm.LayerNorm : StoredNorm.LayerNormGain : StoredNorm.LayerNormShift;
            if (norm == StoredNorm.LayerNorm && !Equals(gamma.Description, beta.Description)
                || !StoredGainRows(norm, storedGain ? gamma : beta, "layer_norm", rows, cols, [x, gamma, beta, y], push))
            {
                base.LayerNormFusedKernel(x, gamma, beta, y, rows, cols, eps);
            }

            return;
        }

        if (!Fit(x, gamma, beta, y))
        {
            base.LayerNormFusedKernel(x, gamma, beta, y, rows, cols, eps);
            return;
        }

        Rows(VulkanKernels.Row(VulkanKernels.RowsLayerNorm), rows, cols, [x, gamma, beta, y], push);
    }

    public override void LayerNormTrainKernel(Storage x, Storage gamma, Storage beta, Storage y, Storage stats, int rows, int cols, float eps)
    {
        if (!Fit(x, gamma, beta, y, stats) || StoredOperand(gamma) || StoredOperand(beta))
        {
            base.LayerNormTrainKernel(x, gamma, beta, y, stats, rows, cols, eps);
            return;
        }

        Span<byte> b = stackalloc byte[12];
        Rows(VulkanKernels.Row(VulkanKernels.RowsLayerNormTrain), rows, cols, [x, gamma, beta, y, stats], new Push(b).I(rows).I(cols).F(eps).Bytes);
    }

    public override void ArgMaxKernel(Storage x, Storage y, int rows, int cols)
    {
        if (!Fit(x, y))
        {
            base.ArgMaxKernel(x, y, rows, cols);
            return;
        }

        Span<byte> b = stackalloc byte[8];
        Rows(VulkanKernels.Row(VulkanKernels.RowsArgMax), rows, cols, [x, y], new Push(b).I(rows).I(cols).Bytes);
    }

    public override void SoftmaxCrossEntropyRowsKernel(Storage logits, Storage targets, Storage weights, Storage losses, int rows, int vocabulary, float scale)
    {
        if (!Fit(logits, targets, weights, losses))
        {
            base.SoftmaxCrossEntropyRowsKernel(logits, targets, weights, losses, rows, vocabulary, scale);
            return;
        }

        Span<byte> b = stackalloc byte[12];
        Rows(VulkanKernels.Row(VulkanKernels.RowsSoftmaxCrossEntropyRows), rows, vocabulary, [logits, targets, weights, losses], new Push(b).I(rows).I(vocabulary).F(scale).Bytes);
    }

    // ------------------------------------------------------------------ shapes

    protected override void Copy2DOnDevice(Storage src, int srcOffset, int srcStride, Storage dst, int dstOffset, int dstStride, int rows, int cols, bool accumulate)
    {
        if (!Fit(src, dst))
        {
            base.Copy2DOnDevice(src, srcOffset, srcStride, dst, dstOffset, dstStride, rows, cols, accumulate);
            return;
        }

        Span<byte> b = stackalloc byte[28];
        Grid(VulkanKernels.Copy2dKernel, (long)rows * cols, [src, dst],
            new Push(b).I(srcOffset).I(srcStride).I(dstOffset).I(dstStride).I(rows).I(cols).B(accumulate).Bytes);
    }

    // A permutation on the float32 kernel; an operand kept as stored that its words would not give (CpuBackend.PermutesWords)
    // the host's, which reads it through its type, never its words as floats.
    [ReadsStored(nameof(x), nameof(y))]
    public override void PermuteKernel(Storage x, Storage y, ReadOnlySpan<int> outShape, ReadOnlySpan<int> inStrides, bool accumulate)
    {
        const int Rank = VulkanKernels.PermuteRank;
        if (outShape.Length > Rank || !Fit(x, y) || !Idrak.Abstraction.Devices.Cpu.CpuBackend.PermutesWords(x, y, accumulate))
        {
            base.PermuteKernel(x, y, outShape, inStrides, accumulate);
            return;
        }

        // Padded in front with size 1, stride 0.
        int pad = Rank - outShape.Length;
        long total = 1;
        Span<byte> b = stackalloc byte[4 * (2 * Rank + 1)];
        var push = new Push(b);
        for (int d = 0; d < Rank; d++)
        {
            int size = d < pad ? 1 : outShape[d - pad];
            total *= size;
            push = push.I(size);
        }

        for (int d = 0; d < Rank; d++)
        {
            push = push.I(d < pad ? 0 : inStrides[d - pad]);
        }

        Grid(VulkanKernels.PermuteKernel, total, [x, y], push.B(accumulate).Bytes);
    }

    public override void SumAxisKernel(Storage x, Storage y, int outer, int dim, int inner, float scale, bool accumulate)
    {
        if (!Fit(x, y))
        {
            base.SumAxisKernel(x, y, outer, dim, inner, scale, accumulate);
            return;
        }

        if (inner == 1)
        {
            // The summed axis is the last: a row kernel (a workgroup a row, coalesced, or an invocation a row for short
            // rows, whichever measures faster) instead of one invocation walking a whole row alone.
            Span<byte> rowPush = stackalloc byte[16];
            Rows(VulkanKernels.Row(VulkanKernels.RowsSumAxisRows), outer, dim, [x, y], new Push(rowPush).I(outer).I(dim).F(scale).B(accumulate).Bytes);
            return;
        }

        Span<byte> b = stackalloc byte[20];
        Grid(VulkanKernels.SumAxisKernel, (long)outer * inner, [x, y], new Push(b).I(outer).I(dim).I(inner).F(scale).B(accumulate).Bytes);
    }

    public override void BroadcastAxisKernel(Storage dy, Storage dx, int outer, int dim, int inner, float scale)
    {
        if (!Fit(dy, dx))
        {
            base.BroadcastAxisKernel(dy, dx, outer, dim, inner, scale);
            return;
        }

        Span<byte> b = stackalloc byte[16];
        Grid(VulkanKernels.BroadcastAxisKernel, (long)outer * dim * inner, [dy, dx], new Push(b).I(outer).I(dim).I(inner).F(scale).Bytes);
    }

    // One-hot rows over int32 index words; float32 ids (a float tensor's labels) made words on the device first, as the CPU
    // reads an index (index_words: truncated toward zero, NaN as -1, saturating). An id outside the classes gives a zero row,
    // as the CPU's. Another index type, the host's.
    [ReadsStored(nameof(indices))]
    public override void OneHotKernel(Storage indices, Storage y, int count, int classes)
    {
        if (!IndexWords(indices) && FloatIds(indices) && count > 0 && Fit(indices, y))
        {
            var words = Allocate(Idrak.Abstraction.Types.I32.Type, count, zeroed: false);
            try
            {
                MakeIndexWords(indices, words, count);
                OneHotKernel(words, y, count, classes);
            }
            finally
            {
                words.Release();                                              // reused in queue order
            }

            return;
        }

        if (!IndexWords(indices) || !Fit(indices, y))
        {
            base.OneHotKernel(indices, y, count, classes);
            return;
        }

        Span<byte> b = stackalloc byte[8];
        Grid(VulkanKernels.OneHotKernel, (long)count * classes, [indices, y], new Push(b).I(count).I(classes).Bytes);
    }

    // dtable[indices[i], :] += dy[i, :] over int32 index words (an id outside the table adds nothing, as the CPU's); float32
    // ids (a float tensor's) made words on the device first, as the CPU reads an index (index_words: truncated toward zero,
    // NaN as -1). Ids of a 64-bit type, the host's.
    [ReadsStored(nameof(indices))]
    public override void ScatterAddKernel(Storage dy, Storage indices, Storage dtable, int count, int dim, int vocabulary)
    {
        if (!IndexWords(indices) && FloatIds(indices) && count > 0 && Fit(dy, indices, dtable))
        {
            var words = Allocate(Idrak.Abstraction.Types.I32.Type, count, zeroed: false);
            try
            {
                MakeIndexWords(indices, words, count);
                ScatterAddKernel(dy, words, dtable, count, dim, vocabulary);
            }
            finally
            {
                words.Release();                                              // reused in queue order
            }

            return;
        }

        if (!IndexWords(indices) || !Fit(dy, indices, dtable))
        {
            base.ScatterAddKernel(dy, indices, dtable, count, dim, vocabulary);
            return;
        }

        Span<byte> b = stackalloc byte[12];
        Grid(VulkanKernels.ScatterAddKernel, dim, [dy, indices, dtable], new Push(b).I(count).I(dim).I(vocabulary).Bytes);
    }

    // ------------------------------------------------------------------ products

    /// <summary>Tests and benchmarks only: the position splits of decoding attention instead of the measured or formula's.</summary>
    internal static int? AttentionSplits { get; set; }

    /// <summary>
    /// Tests and benchmarks only: the float32 product kernel (0 small, 1 tiled, 2 register-blocked, 4 cooperative_matrix2's
    /// terms, 3 + 16 · c + 64 · l the few-rows lane at <see cref="VulkanKernels.MatRowsColumns"/>' place c and
    /// <see cref="VulkanKernels.MatRowsLoads"/>' place l, 5 + 16 · t the staged cooperative_matrix2 lane at
    /// <see cref="VulkanKernels.Coop2StagedTiles"/>' place t) when it fits.
    /// </summary>
    internal static int? MatMulKernel { get; set; }

    // The float32 product's variants (a stored choice of any other number is not valid: measured again), in a choice's low
    // four bits; the few-rows lane's columns (VulkanKernels.MatRowsColumns' place) in the two above them, its loads an
    // invocation (VulkanKernels.MatRowsLoads' place) above those; the staged cooperative_matrix2 lane's tile
    // (VulkanKernels.Coop2StagedTiles' place) in the columns' bits.
    private const int MatSmall = 0, MatTiled = 1, MatBlocked = 2, MatRows = 3, MatCoop2 = 4, MatCoop2Staged = 5, MatPlaceShift = 4, MatLoadsShift = 6;

    // The few-rows lane's kernels (VulkanKernels.MatRows.cs): a slot a width (MinWidth to MaxWidth), columns place, loads
    // place, layout of b and load width, each made the first time it runs.
    private readonly VulkanKernel?[] _matRows = new VulkanKernel?[5 * 4 * 2 * 2 * 2];
    private readonly Lock _matRowsLock = new();

    // The few-rows lane's kernel; null where its workgroup memory passes the device's.
    private VulkanKernel? MatRowsKernel(int width, int place, int loadsAt, bool transB, bool vector)
    {
        int columns = VulkanKernels.MatRowsColumns[place], loads = VulkanKernels.MatRowsLoads[loadsAt];
        if (VulkanKernels.MatRowsShared(width, columns, loads, transB) > Limits.SharedBytes)
        {
            return null;
        }

        int at = ((((BitOperations.Log2((uint)width) - BitOperations.Log2(VulkanKernels.MinWidth)) * 4 + place) * VulkanKernels.MatRowsLoads.Length + loadsAt) * 2 + (transB ? 1 : 0)) * 2 + (vector ? 1 : 0);
        if (Volatile.Read(ref _matRows[at]) is { } made)
        {
            return made;
        }

        lock (_matRowsLock)
        {
            if (_matRows[at] is null)
            {
                var built = VulkanKernels.MatMulRows(width, columns, loads, transB, vector);
                Volatile.Write(ref _matRows[at], new VulkanKernel(built) { DefaultSubgroupSize = true });
            }

            return _matRows[at];
        }
    }

    [ReadsStored(nameof(b))]
    public override void BatchedMatMulKernel(Storage a, Storage b, Storage c, int batch, int m, int n, int k, bool transA, bool transB, float beta)
    {
        // A B kept as stored (a recurrent layer's weights): read through its type (VulkanBackend.Operands.cs), else the
        // host's product, which reads it in registers (never widened).
        if (StoredOperand(b) ? !StoredBatchedMatMul(a, b, c, batch, m, n, k, transA, transB, beta) : !Fit(a, b, c))
        {
            base.BatchedMatMulKernel(a, b, c, batch, m, n, k, transA, transB, beta);
            return;
        }

        if (StoredOperand(b))
        {
            return;
        }

        if (batch <= 0 || m <= 0 || n <= 0)
        {
            return;
        }

        // Formula: the device's width, register-blocked when every side is at least half its block, else small (an
        // invocation per output wastes nothing on partial blocks). Measured: every candidate (MatCandidates).
        int blocked = VulkanKernels.MatPer * VulkanKernels.MatSide(Width);
        int fallback = WithWidth(Width, MatFits(blocked, m, n) && Math.Min(m, Math.Min(n, k)) >= blocked / 2 ? MatBlocked : MatSmall);
        Span<byte> bytes = stackalloc byte[28];
        var push = new Push(bytes).I(batch).I(m).I(n).I(k).B(transA).B(transB).F(beta).Bytes;
        int chosen;
        if (MatMulKernel is int forced)
        {
            chosen = MatValid(WithWidth(Width, forced), batch, m, n, k, transA, transB) ? WithWidth(Width, forced) : fallback;
        }
        else
        {
            // Measured once per class of the shape (TuneSizes: the batch, m, n and k each to its class), on the shape at hand,
            // and a class none measured takes the nearest measured one's within ComputeResources.TuningNeighbourOctaves (as
            // CUDA's float32 products do): a product whose sides change call by call (a trainer's batches of episodes of any
            // length) reads a known choice instead of measuring every size. A choice this shape cannot run takes the formula's.
            var key = new VulkanTuneKey(VulkanTuneOp.MatMul, (transA ? 2 : 0) + (transB ? 1 : 0), TuneSizes.Class(batch), TuneSizes.Class(m), TuneSizes.Class(n),
                TuneSizes.Class(k));
            if (TryTuned(key, out chosen) || TryLentKnown(key, out chosen))
            {
                if (!MatValid(chosen, batch, m, n, k, transA, transB))
                {
                    chosen = fallback;
                }
            }
            else
            {
                chosen = fallback;
                if (CanTune)
                {
                    var candidates = MatCandidates(batch, m, n, k, transA, transB, fallback, out _);
                    chosen = candidates.Length > 1 && TryLent(key, candidates, out int lent) ? lent
                        : MeasureMatMul(key, fallback, a, b, c, batch, m, n, k, transA, transB, beta, push);
                }
            }
        }

        RunMatMul(chosen, a, b, c, batch, m, n, k, transA, transB, beta, push);
    }

    // Measures a float32 product's candidates (MatCandidates) on a scratch output, the clearly slower ones left out on parts
    // of its rows (the products of the first rows of op(a) and c, any transposition: their elements are the first ones of
    // the same storages). Kept apart from the operation so its usual calls make no closure.
    private int MeasureMatMul(VulkanTuneKey key, int fallback, Storage a, Storage b, Storage c, int batch, int m, int n, int k, bool transA, bool transB, float beta,
        ReadOnlySpan<byte> push)
    {
        var pushed = push.ToArray();
        return TuneWithScratch(key, MatCandidates(batch, m, n, k, transA, transB, fallback, out int fallbackAt), fallbackAt, [a, b, c], 1UL << 2,
            (choice, s) => RunMatMul(choice, s[0], s[1], s[2], batch, m, n, k, transA, transB, beta, pushed), rotated: m <= DecodeRows ? 1UL << 1 : 0,
            partsOf: s => new VulkanParts(m, "rows", (choice, rows) => MatValid(choice, batch, rows, n, k, transA, transB), (choice, rows) =>
            {
                var part = new byte[28];
                RunMatMul(choice, s[0], s[1], s[2], batch, rows, n, k, transA, transB, beta, new Push(part).I(batch).I(rows).I(n).I(k).B(transA).B(transB).F(beta).Bytes);
            }));
    }

    // At each candidate width: the small kernel (an invocation per output, any shape), the tiled one and the
    // register-blocked one where their workgroup counts fit, and for a few rows the few-rows lane at each of its columns
    // and loads (VulkanKernels.MatRows.cs: IDRAK_VULKAN_HIDE floatrows takes it away); and the cooperative_matrix2 kernel (its own
    // workgroup) where this backend runs it (VulkanBackend.Matrix.cs), and that lane staged ahead at each of its tiles
    // (VulkanKernels.Coop2Staged.cs: IDRAK_VULKAN_HIDE coop2staged takes it away), whose bits are that lane's. Every one
    // but the cooperative_matrix2 lanes adds each output's terms in the same order (theirs is the matrix units').
    private int[] MatCandidates(int batch, int m, int n, int k, bool transA, bool transB, int formula, out int formulaAt)
    {
        formulaAt = -1;                                                        // the formula's position, noted as it is placed
        var candidates = new List<int>((3 + VulkanKernels.MatRowsColumns.Length * VulkanKernels.MatRowsLoads.Length) * CandidateWidths.Length + 1
            + VulkanKernels.Coop2StagedTiles.Length);
        foreach (int width in CandidateWidths)
        {
            foreach (int variant in new[] { MatSmall, MatTiled, MatBlocked })
            {
                if (MatValid(WithWidth(width, variant), batch, m, n, k, transA, transB))
                {
                    formulaAt = WithWidth(width, variant) == formula ? candidates.Count : formulaAt;
                    candidates.Add(WithWidth(width, variant));
                }
            }

            for (int place = 0; place < VulkanKernels.MatRowsColumns.Length; place++)
            {
                for (int loadsAt = 0; loadsAt < VulkanKernels.MatRowsLoads.Length; loadsAt++)
                {
                    int rows = MatRows | place << MatPlaceShift | loadsAt << MatLoadsShift;
                    if (MatValid(WithWidth(width, rows), batch, m, n, k, transA, transB))
                    {
                        candidates.Add(WithWidth(width, rows));
                    }
                }
            }
        }

        if (MatValid(WithWidth(Width, MatCoop2), batch, m, n, k, transA, transB))
        {
            candidates.Add(WithWidth(Width, MatCoop2));
        }

        for (int tile = 0; tile < VulkanKernels.Coop2StagedTiles.Length; tile++)
        {
            if (MatValid(WithWidth(Width, MatCoop2Staged | tile << MatPlaceShift), batch, m, n, k, transA, transB))
            {
                candidates.Add(WithWidth(Width, MatCoop2Staged | tile << MatPlaceShift));
            }
        }

        return [.. candidates];
    }

    // Whether a choice (a stored one too) can run here: a candidate width, and its blocks within the workgroup counts; the
    // few-rows lane where this backend runs it, for at most the rows its workgroup takes, its kernel within the device's
    // workgroup memory; the staged cooperative_matrix2 lane for one product of more rows than a decoding step's, x not
    // transposed, b's rows (transposed: its columns) whole 16-byte words, its kernel made and accepted.
    private bool MatValid(int choice, int batch, int m, int n, int k, bool transA, bool transB)
    {
        int width = WidthOf(choice), variant = choice & 15, place = (choice & Rest) >> MatPlaceShift & 3, loadsAt = (choice & Rest) >> MatLoadsShift;
        if (!CandidateWidth(width) || place != 0 && variant is not (MatRows or MatCoop2Staged) || loadsAt != 0 && variant != MatRows
            || loadsAt >= VulkanKernels.MatRowsLoads.Length)
        {
            return false;
        }

        return variant switch
        {
            MatSmall => true,
            MatTiled => MatFits(VulkanKernels.MatSide(width), m, n),
            MatBlocked => MatFits(VulkanKernels.MatPer * VulkanKernels.MatSide(width), m, n),
            MatRows => Has(VulkanFeatures.FloatRows) && m <= DecodeRows && m <= VulkanKernels.MatRowsRows(width, VulkanKernels.MatRowsColumns[place])
                       && MatFits(VulkanKernels.MatRowsColumns[place], 1, n)
                       && VulkanKernels.MatRowsShared(width, VulkanKernels.MatRowsColumns[place], VulkanKernels.MatRowsLoads[loadsAt], transB) <= Limits.SharedBytes,
            MatCoop2 => width == Width && MatFits(VulkanKernels.CoopBlock, m, n) && CoopKernel() is not null,
            MatCoop2Staged => width == Width && batch == 1 && !transA && m > DecodeRows && (transB ? k : n) % 4 == 0 && place < VulkanKernels.Coop2StagedTiles.Length
                              && (n + VulkanKernels.Coop2StagedColumns - 1) / VulkanKernels.Coop2StagedColumns <= Limits.MaxGroupsX
                              && (m + VulkanKernels.Coop2StagedTiles[place].Rows - 1) / VulkanKernels.Coop2StagedTiles[place].Rows <= Limits.MaxGroupsY
                              && 3L * m * VulkanKernels.XTermRowWords(k) <= int.MaxValue && BlockBytes((int)Math.Min(int.MaxValue, 3L * m * VulkanKernels.XTermRowWords(k))) <= MaxStorageBytes
                              && Coop2StagedKernel(place, transB) is not null,
            _ => false,
        };
    }

    /// <summary>Tests: whether the float32 product's kernel <paramref name="kernel"/> (<see cref="MatMulKernel"/>'s numbers) runs the shape here.</summary>
    internal bool MatMulKernelRuns(int kernel, int batch, int m, int n, int k, bool transA, bool transB) => MatValid(WithWidth(Width, kernel), batch, m, n, k, transA, transB);

    // Whether the product's blocks of `edge` fit the device's workgroup counts.
    private bool MatFits(int edge, int m, int n) =>
        (n + edge - 1) / edge <= Limits.MaxGroupsX && (m + edge - 1) / edge <= Limits.MaxGroupsY;

    private void RunMatMul(int choice, Storage a, Storage b, Storage c, int batch, int m, int n, int k, bool transA, bool transB, float beta, ReadOnlySpan<byte> push)
    {
        int width = WidthOf(choice), variant = choice & 15;
        if (variant == MatSmall)
        {
            long total = (long)batch * m * n;
            RunAt(VulkanKernels.BatchedMatmulSmallKernel, width, (uint)Math.Clamp((total + width - 1) / width, 1, Limits.MaxGroupsX), 1, 1, [a, b, c], push);
            return;
        }

        uint gz = (uint)Math.Min(batch, Limits.MaxGroupsZ);
        if (variant == MatRows)
        {
            int place = (choice & Rest) >> MatPlaceShift & 3, loadsAt = (choice & Rest) >> MatLoadsShift, columns = VulkanKernels.MatRowsColumns[place];
            bool vector = (transB ? k : n) % 4 == 0;                       // b's rows (transposed: its columns) whole 16-byte words
            DispatchKernel(MatRowsKernel(width, place, loadsAt, transB, vector)!, (uint)((n + columns - 1) / columns), 1, gz, [a, b, c], push);
            return;
        }

        if (variant == MatCoop2Staged)
        {
            RunCoop2Staged((choice & Rest) >> MatPlaceShift & 3, a, b, c, m, n, k, transB, beta);
            return;
        }

        if (variant == MatCoop2)
        {
            const int Block = VulkanKernels.CoopBlock;
            DispatchKernel(CoopKernel()!, (uint)((n + Block - 1) / Block), (uint)((m + Block - 1) / Block), gz, [a, b, c], push);
            return;
        }

        int edge = VulkanKernels.MatSide(width) * (variant == MatBlocked ? VulkanKernels.MatPer : 1);
        RunAt(variant == MatBlocked ? VulkanKernels.BatchedMatmulKernel : VulkanKernels.BatchedMatmulTileKernel, width, (uint)((n + edge - 1) / edge), (uint)((m + edge - 1) / edge), gz, [a, b, c], push);
    }

    // ------------------------------------------------------------------ language models

    public override void RopeKernel(Storage x, Storage y, Storage cos, Storage sin, Storage positions, int rows, int heads, int steps, int dim, int half, bool interleaved, float sign)
    {
        if (!Fit(x, y, cos, sin, positions))
        {
            base.RopeKernel(x, y, cos, sin, positions, rows, heads, steps, dim, half, interleaved, sign);
            return;
        }

        Span<byte> b = stackalloc byte[28];
        Grid(VulkanKernels.RopeKernel, (long)rows * half, [x, y, cos, sin, positions],
            new Push(b).I(rows).I(heads).I(steps).I(dim).I(half).B(interleaved).F(sign).Bytes);
    }

    // Indices outside the table are clamped into it (the CPU throws; CUDA clamps too). A table stored as its type is read
    // through its description, each row decoded in registers (VulkanBackend.Described.cs).
    [ReadsStored(nameof(table), nameof(indices))]
    public override void GatherKernel(Storage table, Storage indices, Storage y, int count, int dim, int vocabulary)
    {
        if (!IndexWords(indices) && FloatIds(indices) && count > 0 && Fit(indices, y))
        {
            GatherFloatIds(table, indices, y, count, dim, vocabulary);     // float32 ids: made int32 words here, any table
            return;
        }

        if (IndexWords(indices) && table.Typed && table.Type.Native != NativeKind.Float32 && DescribedGather(table, indices, y, count, dim, vocabulary))
        {
            return;
        }

        if (!IndexWords(indices) || table.Typed && table.Type.Native != NativeKind.Float32)
        {
            // The kernel reads int32 words and float32 rows: another index type, or a table of a type this device does not
            // read, the host's.
            base.GatherKernel(table, indices, y, count, dim, vocabulary);
            return;
        }

        if (!Fit(table, indices, y))
        {
            if (!GatherWindows(VulkanKernels.GatherKernel, table, indices, y, count, dim, vocabulary, dim))
            {
                base.GatherKernel(table, indices, y, count, dim, vocabulary);
            }

            return;
        }

        Span<byte> b = stackalloc byte[20];
        Grid(VulkanKernels.GatherKernel, (long)count * dim, [table, indices, y], new Push(b).I(count).I(dim).I(vocabulary).I(0).I(vocabulary).Bytes);
    }

    // Whether ids are float32 values (a float tensor's: a public form of Gather's ids).
    private static bool FloatIds(Storage indices) => !indices.Typed || indices.Type.Native == NativeKind.Float32;

    // float32 values' indices as int32 words on the device (index_words: truncated toward zero, NaN as -1, saturating), as
    // the CPU reads them; another pair of types, the host's.
    internal override void MakeIndexWords(Storage values, Storage words, int n)
    {
        if (n > 0 && FloatIds(values) && IndexWords(words) && Fit(values, words))
        {
            Span<byte> c = stackalloc byte[4];
            Grid(VulkanKernels.IndexWordsKernel, n, [values, words], new Push(c).I(n).Bytes);
            return;
        }

        base.MakeIndexWords(values, words, n);
    }

    // Gather over float32 ids on the device, as the CPU's gather reads them: the ids made int32 words as the CPU reads an
    // index (index_words: truncated toward zero, NaN as -1, saturating; where a Copy would round), the
    // gather over the words (any table: as stored, typed or in windows), then the rows whose id the CPU reads as outside the
    // table (NaN, -1 or below, the vocabulary or past it: its zero rows) made zeros, where the device's gather over a word
    // clamps it into the table.
    private void GatherFloatIds(Storage table, Storage indices, Storage y, int count, int dim, int vocabulary)
    {
        var words = Allocate(Idrak.Abstraction.Types.I32.Type, count, zeroed: false);
        try
        {
            MakeIndexWords(indices, words, count);
            GatherKernel(table, words, y, count, dim, vocabulary);
            Span<byte> b = stackalloc byte[12];
            Grid(VulkanKernels.GatherOutsideZeroKernel, (long)count * dim, [indices, words, y], new Push(b).I(count).I(dim).I(vocabulary).Bytes);
        }
        finally
        {
            words.Release();                                                  // reused in queue order
        }
    }

    public override void KeyValueWriteKernel(Storage source, Storage cache, Storage position, int heads, int steps, int capacity, int dim)
    {
        if (!Fit(source, cache, position))
        {
            base.KeyValueWriteKernel(source, cache, position, heads, steps, capacity, dim);
            return;
        }

        Span<byte> b = stackalloc byte[16];
        Grid(VulkanKernels.KeyValueWriteKernel, (long)heads * steps * dim, [source, cache, position], new Push(b).I(heads).I(steps).I(capacity).I(dim).Bytes);
    }

    public override void DecoderMaskKernel(Storage position, Storage mask, int rows, int capacity)
    {
        if (!Fit(position, mask))
        {
            base.DecoderMaskKernel(position, mask, rows, capacity);
            return;
        }

        Span<byte> b = stackalloc byte[8];
        Grid(VulkanKernels.DecoderMaskKernel, (long)rows * capacity, [position, mask], new Push(b).I(rows).I(capacity).Bytes);
    }

    public override void AttentionDecodeKernel(Storage q, Storage keys, Storage values, Storage position, Storage y, int heads, int rowsPerHead,
        int steps, int capacity, int dim, float scale, AttentionVariant variant = default)
    {
        if (dim > VulkanKernels.AttentionMaxDim || !Fit(q, keys, values, position, y))
        {
            base.AttentionDecodeKernel(q, keys, values, position, y, heads, rowsPerHead, steps, capacity, dim, scale, variant);
            return;
        }

        Span<Storage> storages = [q, keys, values, position, y];
        if (!DecodeFloatByBlocks(storages, heads, rowsPerHead, steps, capacity, dim, scale, variant))   // the block lane where measured faster
        {
            Attend(VulkanKernels.AttentionDecodeKernel, 0, storages, heads, rowsPerHead, steps, capacity, dim, scale, variant);
        }
    }

    // Dispatches an attention kernel (storages: its bindings, the position second to last, the output last): query rows ×
    // splits of the cached positions (a power of two). The split count depends only on the shapes (split s takes the
    // blocks of positions b ≡ s modulo the splits, decoding attention's one order: every count and width gives the same
    // bits, VulkanKernels.Order.cs): measured per shape over a full cache (where
    // attention costs most; shorter contexts then leave the extra splits empty), up to one per AttentionMinChunk
    // positions of capacity; the formula's choice is a tile (the width) of positions per split. With several splits the
    // kernel writes each split's (weighted values, max, total) to a temporary [rows, splits, dim + 2] and
    // attention_combine merges them into the output. A window shorter than the capacity is measured under a key of its
    // own (formats 3 to 5), over the window's positions: each split then takes a share of the window. The kernels for rows
    // of different lengths (attention_rows_*, VulkanBackend.AttentionRows.cs) take formats 6 and 7 (9 and 10 windowed),
    // their starts before the position and `headsPerRow` (> 0) as their last push constant.
    // The float16 cache's decoding kernel (attention_decode_h, VulkanBackend.Half.cs) takes format 20 (23 windowed).
    private void Attend(AttentionKernel kernel, int format, Span<Storage> storages, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale,
        AttentionVariant variant = default, int headsPerRow = 0)
    {
        int rows = heads * rowsPerHead;
        if (rows <= 0 || dim <= 0)
        {
            return;
        }

        // Formula: the device's width, a tile (the width) of positions per split. Measured: every candidate. A window
        // shorter than the capacity counts as the positions each row reads.
        bool windowed = variant.Window > 0 && variant.Window < capacity;
        int span = windowed ? variant.Window : capacity;
        int fallback = WithWidth(Width, LargestPowerOfTwo(Math.Min(Math.Max(1, span / Width), AttentionMaxSplits(Width, rows, span, dim))));
        int choice;
        if (AttentionSplits is int forced)
        {
            choice = WithWidth(Width, LargestPowerOfTwo(Math.Min(Math.Max(1, forced), AttentionMaxSplits(Width, rows, span, dim))));
        }
        else
        {
            // Sizes that follow the data by their class (TuneSizes): a prompt's pieces and every conversation's own length would
            // otherwise measure again at nearly every call. A class-mate's choice this shape cannot take gives the formula's.
            var key = windowed
                ? new VulkanTuneKey(VulkanTuneOp.Attention, format + 3, TuneSizes.Class(rows), TuneSizes.Class(rowsPerHead), TuneSizes.Class(steps),
                    TuneSizes.Class(capacity), dim, span)
                : new VulkanTuneKey(VulkanTuneOp.Attention, format, TuneSizes.Class(rows), TuneSizes.Class(rowsPerHead), TuneSizes.Class(steps),
                    TuneSizes.Class(capacity), dim);
            if (!TryTuned(key, out choice))
            {
                choice = fallback;
                if (CanTune)
                {
                    choice = MeasureAttention(key, kernel, fallback, storages, rows, span, heads, rowsPerHead, steps, capacity, dim, scale, variant, headsPerRow);
                }
            }
            else if (!CandidateWidth(WidthOf(choice)) || (choice & Rest) > AttentionMaxSplits(WidthOf(choice), rows, span, dim)
                     || (choice & Plain) != 0 && !Limits.SubgroupReductions)
            {
                choice = fallback;
            }
        }

        RunAttention(kernel, storages, rows, choice, heads, rowsPerHead, steps, capacity, dim, scale, variant, headsPerRow);
    }

    // Measures decoding attention's candidates: at each candidate width, 1, 2, 4, … splits; timed over a full cache (the
    // position read from a scratch storage holding capacity - 1). Kept apart from Attend so its usual calls make no
    // closure.
    private int MeasureAttention(VulkanTuneKey key, AttentionKernel kernel, int fallback, Span<Storage> storages, int rows, int span, int heads, int rowsPerHead,
        int steps, int capacity, int dim, float scale, AttentionVariant variant, int headsPerRow)
    {
        var candidates = CandidateWidths.SelectMany(w => PowersOfTwo(AttentionMaxSplits(w, rows, span, dim))
            .SelectMany(s => ReductionFlags.Select(f => WithWidth(w, s | f)))).ToArray();
        var saved = storages.ToArray();
        var full = Allocate(1, zeroed: false);
        try
        {
            Fill(full, 1, capacity - 1);
            saved[^2] = full;
            // The formula's: the module's width (CandidateWidths' first where it is a candidate), its splits, no flag.
            int fallbackAt = CandidateWidths[0] == Width ? BitOperations.Log2((uint)(fallback & Rest)) * ReductionFlags.Length : -1;
            return TuneWithScratch(key, candidates, fallbackAt, saved, 1UL << (saved.Length - 1),
                (c, bound) => RunAttention(kernel, bound, rows, c, heads, rowsPerHead, steps, capacity, dim, scale, variant, headsPerRow));
        }
        finally
        {
            full.Release();
        }
    }

    // Most splits at a width: one per AttentionMinChunk(width) positions of capacity, fewer when the partial results would
    // not fit one storage.
    private int AttentionMaxSplits(int width, int rows, int capacity, int dim)
    {
        int most = (int)Math.Clamp(capacity / VulkanKernels.AttentionMinChunk(width), 1, Limits.MaxGroupsY);
        while (most > 1 && ((long)rows * most * (dim + 2) > int.MaxValue || BlockBytes((int)Math.Min(int.MaxValue, (long)rows * most * (dim + 2))) > MaxStorageBytes))
        {
            most /= 2;
        }

        return most;
    }

    // Runs attention with `choice` = its width (WithWidth) and split count; `headsPerRow` > 0 for attention_rows_*.
    private void RunAttention(AttentionKernel kernel, Span<Storage> storages, int rows, int choice, int heads, int rowsPerHead, int steps, int capacity, int dim, float scale,
        AttentionVariant variant, int headsPerRow = 0)
    {
        // Dimensions per part of the workgroup: the head size rounded up to a power of two, at most the width.
        int width = WidthOf(choice), splits = LargestPowerOfTwo(choice & (Plain - 1));   // a power of two: the blocks' tree takes its bits
        // A part of a workgroup walks at most 2^16 blocks of the head size (rounded up) per split (its stack's depth): more
        // splits where a cache is longer (any count gives the same bits).
        long blockSize = BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, dim));
        long parts = Math.Max(1, width / blockSize), blocks = (capacity + blockSize - 1) / blockSize;
        while ((long)splits * parts << 16 < blocks && splits < Limits.MaxGroupsY / 2)
        {
            splits *= 2;
        }
        bool subgroups = SubgroupsOf(choice);
        int dimShift = Math.Min(BitOperations.Log2(BitOperations.RoundUpToPowerOf2((uint)dim)), BitOperations.Log2((uint)width));
        Span<byte> b = stackalloc byte[40];
        var pushed = new Push(b).I(heads).I(rowsPerHead).I(steps).I(capacity).I(dim).F(scale).I(dimShift).I(variant.Window).F(variant.Softcap);
        if (headsPerRow > 0)
        {
            pushed = pushed.I(headsPerRow);
        }

        var push = pushed.Bytes;

        if (splits <= 1)
        {
            RunAt(kernel, width, RowGroups(rows), 1, 1, storages, push, subgroups);
            return;
        }

        var y = storages[^1];
        var part = Allocate(rows * splits * (dim + 2), zeroed: false);
        try
        {
            storages[^1] = part;
            RunAt(kernel, width, RowGroups(rows), (uint)splits, 1, storages, push, subgroups);
            Span<byte> c = stackalloc byte[12];
            Grid(VulkanKernels.AttentionCombineKernel, (long)rows * dim, [part, y], new Push(c).I(rows).I(splits).I(dim).Bytes);
        }
        finally
        {
            storages[^1] = y;
            part.Release();                                                    // reused in queue order
        }
    }
}
