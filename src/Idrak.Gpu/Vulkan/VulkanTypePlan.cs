// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Gpu.Cuda;

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// The forms of a type's kernels a device keeps (each piece's kernels over the type's description, in one slot of
/// <see cref="VulkanTypePlan.OnDevice"/>): an index the code names, never a name looked up.
/// </summary>
internal enum VulkanForm
{
    /// <summary>The stored product's decode lanes (m ≤ 8: the rows lane and the integer-dot lanes).</summary>
    Decode,

    /// <summary>Rows of a stored table decoded (the embedding: GatherKernel).</summary>
    Gather,

    /// <summary>The prompt products' tiles (m &gt; 8).</summary>
    Prompt,

    /// <summary>The prompt products' cooperative-matrix lanes.</summary>
    Cooperative,

    /// <summary>The experts' stored products.</summary>
    Experts,

    /// <summary>Stored operands other than a product's weight (biases, gains, shifts, filters).</summary>
    Operands,

    /// <summary>The norms over a stored gain.</summary>
    Norms,

    /// <summary>The few-row fused passes over stored weights.</summary>
    Fused,

    /// <summary>The input's gradient through a stored weight (dx += dy · W: VulkanBackend.StoredGradient.cs).</summary>
    Gradient,

    /// <summary>A prompt's gate/up pair's fused tiles (VulkanBackend.PromptGated.cs).</summary>
    PromptGated,

    /// <summary>The number of forms.</summary>
    Count,
}

/// <summary>
/// Vulkan's plan of one type's description, held by the description itself (<see cref="TypeDescription.VulkanPlan{T}"/>),
/// made the first time a Vulkan backend reads the type: no table keyed by the description or its type. It holds the
/// described lane's plan (its own <see cref="DescribedPlan.Of"/>, the description compiled into what the kernels decode)
/// or the reason there is none, the number its measured choices are keyed by (from the description's own fields, so a
/// choice saved to disk names the same type in the next run), and for each device of the probe (by ordinal) what that
/// device keeps of the type: its kernels in one slot a form (<see cref="VulkanForm"/>), whether its proof refused the
/// type, and the rate it measured.
/// </summary>
internal sealed class VulkanTypePlan
{
    private readonly OnDevice[] _devices;

    private VulkanTypePlan(TypeDescription description)
    {
        Description = description;
        Plan = DescribedPlan.Of(description, out string? reason);
        Reason = Plan is null ? reason : null;
        Reader = VulkanReader.Of(description, out string? readerReason);
        ReaderReason = Reader is null ? readerReason : null;
        RowsReader = SharesTables(Reader) ? VulkanReader.Of(description, out _, tablesShared: true) ?? Reader : Reader;
        KeyNumber = description.KeyNumber;
        _devices = new OnDevice[Math.Max(0, VulkanBackend.DeviceCount)];
        for (int i = 0; i < _devices.Length; i++)
        {
            _devices[i] = new OnDevice();
        }
    }

    /// <summary>The plan <paramref name="description"/> holds, made the first time.</summary>
    public static VulkanTypePlan Of(TypeDescription description) => description.VulkanPlan(static d => new VulkanTypePlan(d))!;

    /// <summary>The description planned.</summary>
    public TypeDescription Description { get; }

    /// <summary>The described lane's plan, or null where the lane does not read the description (<see cref="Reason"/>).</summary>
    public DescribedPlan? Plan { get; }

    /// <summary>Why the described lane does not read the description, or null where it does.</summary>
    public string? Reason { get; }

    /// <summary>The description compiled for the Vulkan kernels' decode in registers (VulkanKernels.Described.cs), or null (<see cref="ReaderReason"/>).</summary>
    public VulkanReader? Reader { get; }

    /// <summary>
    /// The rows lane's reading of the description (the decoding products, VulkanKernels.DescribedRows): <see cref="Reader"/>
    /// with its small int8 tables among the workgroup tables as well (VulkanReader.Of's tablesShared) where those are its
    /// only tables (<see cref="SharesTables"/>), else the same reader.
    /// </summary>
    public VulkanReader? RowsReader { get; }

    /// <summary>
    /// Whether the rows lane reads <paramref name="reader"/>'s small int8 tables from workgroup memory: where it holds some in
    /// registers and no table of its own in workgroup memory, so the workgroup copies those few words alone (a lane of a
    /// split block decodes a few values a block, and one workgroup read of an entry ran faster than the select over four
    /// register words). A reader that already holds a large table there (a codebook's places) keeps the small ones in
    /// registers, as its other lanes read them: there the shared reading made the rows lane slower than every other lane
    /// at every place, and slower the wider its group, so the formula's place was the slowest of all. The numbers are
    /// the tables' either way, so the bits are the same.
    /// </summary>
    internal static bool SharesTables(VulkanReader? reader) => reader is { RegisterTables: true, TableWords.Length: 0 };

    /// <summary>Why the Vulkan kernels do not decode the description, or null where they do.</summary>
    public string? ReaderReason { get; }

    /// <summary>The description's number in the measured choices' keys (<see cref="TypeDescription.KeyNumber"/>).</summary>
    public int KeyNumber { get; }

    /// <summary>What device <paramref name="ordinal"/> keeps of the type, or null for an ordinal past the probe's.</summary>
    public OnDevice? On(int ordinal) => (uint)ordinal < (uint)_devices.Length ? _devices[ordinal] : null;

    /// <summary>What one device keeps of the type.</summary>
    internal sealed class OnDevice
    {
        private readonly object?[] _forms = new object?[(int)VulkanForm.Count];
        private readonly Lock _gate = new();
        private bool _refused;

        /// <summary>The rate the device measured for the type's product of one row (bytes a second), or null before it is measured.</summary>
        public double? Rate { get; set; }

        /// <summary>Whether the device's proof refused the type (its products differed from the CPU's): the device no longer reads it.</summary>
        public bool Refused
        {
            get => Volatile.Read(ref _refused);
            set => Volatile.Write(ref _refused, value);
        }

        /// <summary>
        /// The kernels of <paramref name="form"/>: made by <paramref name="make"/> the first time (all of the form's lanes and
        /// sizes at once, under the slot's lock), then held for the process.
        /// </summary>
        public T Form<T>(VulkanForm form, Func<T> make) where T : class
        {
            if (Volatile.Read(ref _forms[(int)form]) is T made)
            {
                return made;
            }

            lock (_gate)
            {
                if (_forms[(int)form] is not T kept)
                {
                    kept = make();
                    Volatile.Write(ref _forms[(int)form], kept);
                }

                return kept;
            }
        }
    }
}
