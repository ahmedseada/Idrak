// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Cuda;

/// <summary>
/// CUDA's plan of one type's description, held by the description itself (<see cref="TypeDescription.CudaPlan{T}"/>), made
/// the first time a CUDA backend reads the type: no table keyed by the description or its type. It holds the described
/// lane's plan or the reason there is none, the number its measured choices are keyed by (from the description's own
/// fields, so a choice saved to disk names the same type in the next run), and for each process-wide device (its own
/// backend, by ordinal) the kernels loaded for it and the shapes already reported, and the rate the device measured for
/// the type. A separate backend keeps its own kernels (it unloads its modules when disposed).
/// </summary>
internal sealed class CudaTypePlan
{
    private readonly OnDevice[] _devices;

    private CudaTypePlan(TypeDescription description)
    {
        Plan = DescribedPlan.Of(description, out string? reason);
        Reason = Plan is null ? reason : null;
        if (Plan is not null)
        {
            Plan.Owner = this;
        }

        KeyNumber = description.KeyNumber;
        _devices = new OnDevice[Math.Max(0, CudaBackend.DeviceCount)];
        for (int i = 0; i < _devices.Length; i++)
        {
            _devices[i] = new OnDevice();
        }
    }

    /// <summary>The plan <paramref name="description"/> holds, made the first time.</summary>
    public static CudaTypePlan Of(TypeDescription description) => description.CudaPlan(static d => new CudaTypePlan(d))!;

    /// <summary>The described lane's plan, or null where the lane does not read the description (<see cref="Reason"/>).</summary>
    public DescribedPlan? Plan { get; }

    /// <summary>Why the described lane does not read the description, or null where it does.</summary>
    public string? Reason { get; }

    /// <summary>The description's number in the measured choices' keys (<see cref="TypeDescription.KeyNumber"/>).</summary>
    public int KeyNumber { get; }

    /// <summary>What device <paramref name="ordinal"/>'s own backend keeps of the type, or null for an ordinal past the probe's.</summary>
    public OnDevice? On(int ordinal) => (uint)ordinal < (uint)_devices.Length ? _devices[ordinal] : null;

    // The separate backends' own parts (each its own kernels, unloaded when it is disposed): few, held here until then.
    private (Backend Owner, OnDevice Kept)[] _separate = [];
    private readonly Lock _gate = new();

    /// <summary>What separate backend <paramref name="owner"/> keeps of the type (made the first time: <paramref name="added"/>).</summary>
    public OnDevice Separate(Backend owner, out bool added)
    {
        foreach (var (o, kept) in Volatile.Read(ref _separate))
        {
            if (ReferenceEquals(o, owner))
            {
                added = false;
                return kept;
            }
        }

        lock (_gate)
        {
            foreach (var (o, kept) in _separate)
            {
                if (ReferenceEquals(o, owner))
                {
                    added = false;
                    return kept;
                }
            }

            var made = new OnDevice();
            Volatile.Write(ref _separate, [.. _separate, (owner, made)]);
            added = true;
            return made;
        }
    }

    /// <summary>Drops what a disposed separate backend kept of the type.</summary>
    public void Forget(Backend owner)
    {
        lock (_gate)
        {
            Volatile.Write(ref _separate, [.. _separate.Where(e => !ReferenceEquals(e.Owner, owner))]);
        }
    }

    /// <summary>What one device's own backend keeps of the type.</summary>
    internal sealed class OnDevice
    {
        // The kernels loaded for each (alignment, pairs), null where they could not be: few entries, walked.
        private (int Align, bool Pairs, object? Functions)[] _functions = [];

        // The shapes whose lane was reported: (what, its shape's five numbers): 0 a product (rows class, columns, depth), 1
        // a group sharing x (rows, depth, each product's columns), 2 and 3 a fused pass (detail, rows, columns, depth).
        private readonly HashSet<(int What, int A, int B, int C, int D, int E)> _said = [];

        /// <summary>The rate the device measured for the type's product (values a second), or null before it is measured.</summary>
        public double? Rate { get; set; }

        /// <summary>Whether the device's proof refused the type's described lane (its products differed from the CPU's): the device no longer reads it.</summary>
        public bool Refused
        {
            get => Volatile.Read(ref _refused);
            set => Volatile.Write(ref _refused, value);
        }

        private bool _refused;

        /// <summary>The kernels loaded for (<paramref name="align"/>, <paramref name="pairs"/>): found (and what, null when they could not load) or not yet.</summary>
        public bool TryFunctions(int align, bool pairs, out object? functions)
        {
            foreach (var entry in Volatile.Read(ref _functions))
            {
                if (entry.Align == align && entry.Pairs == pairs)
                {
                    functions = entry.Functions;
                    return true;
                }
            }

            functions = null;
            return false;
        }

        /// <summary>Keeps the kernels loaded for (<paramref name="align"/>, <paramref name="pairs"/>) (the caller holds its load lock).</summary>
        public void Keep(int align, bool pairs, object? functions) => Volatile.Write(ref _functions, [.. _functions, (align, pairs, functions)]);

        // The block-scaled float4 lane's kernels (CudaBackend.Float4.cs: one module a type and device), once loaded.
        private object? _float4;
        private bool _float4Loaded;

        /// <summary>Whether the float4 lane's kernels were loaded (<see cref="Float4"/>: what, null where they could not be).</summary>
        public bool Float4Loaded => Volatile.Read(ref _float4Loaded);

        /// <summary>The float4 lane's kernels, or null (not loaded, or they could not be).</summary>
        public object? Float4 => Volatile.Read(ref _float4);

        /// <summary>Keeps the float4 lane's kernels (the caller holds its load lock).</summary>
        public void KeepFloat4(object? functions)
        {
            Volatile.Write(ref _float4, functions);
            Volatile.Write(ref _float4Loaded, true);
        }

        // The RMS norms' kernels over a gain kept as stored in the type (CudaBackend.Inference.cs: one module a type and
        // device), once loaded.
        private object? _norms;
        private bool _normsLoaded;

        /// <summary>Whether the stored gain's norm kernels were loaded (<see cref="Norms"/>: what, null where the type has none or they could not load).</summary>
        public bool NormsLoaded => Volatile.Read(ref _normsLoaded);

        /// <summary>The stored gain's norm kernels, or null (not loaded, the type not read so, or they could not load).</summary>
        public object? Norms => Volatile.Read(ref _norms);

        /// <summary>Keeps the stored gain's norm kernels (the caller holds its load lock).</summary>
        public void KeepNorms(object? functions)
        {
            Volatile.Write(ref _norms, functions);
            Volatile.Write(ref _normsLoaded, true);
        }

        // The kernels over operands kept as stored in the type (a bias, a layer norm's gain and shift, a group's scale and
        // shift, a convolution's filters: CudaBackend.StoredOperands.cs, one module a type and device), once loaded.
        private object? _operands;
        private bool _operandsLoaded;

        /// <summary>Whether the stored operands' kernels were loaded (<see cref="Operands"/>: what, null where the type has none or they could not load).</summary>
        public bool OperandsLoaded => Volatile.Read(ref _operandsLoaded);

        /// <summary>The stored operands' kernels, or null (not loaded, the type not read so, or they could not load).</summary>
        public object? Operands => Volatile.Read(ref _operands);

        /// <summary>Keeps the stored operands' kernels (the caller holds its load lock).</summary>
        public void KeepOperands(object? functions)
        {
            Volatile.Write(ref _operands, functions);
            Volatile.Write(ref _operandsLoaded, true);
        }

        // The term lane's kernels (CudaBackend.Terms.cs: one module a type and device), once loaded.
        private object? _terms;
        private bool _termsLoaded;

        /// <summary>Whether the term lane's kernels were loaded (<see cref="Terms"/>: what, null where they could not be).</summary>
        public bool TermsLoaded => Volatile.Read(ref _termsLoaded);

        /// <summary>The term lane's kernels, or null (not loaded, or they could not be).</summary>
        public object? Terms => Volatile.Read(ref _terms);

        /// <summary>Keeps the term lane's kernels (the caller holds its load lock).</summary>
        public void KeepTerms(object? functions)
        {
            Volatile.Write(ref _terms, functions);
            Volatile.Write(ref _termsLoaded, true);
        }

        // Kernels in sizes other than the module's (measured candidates and choices), each a module of its own, by name; 0
        // where one did not load. Few entries, walked.
        private (string Name, IntPtr Function)[] _variants = [];

        /// <summary>The kernel <paramref name="name"/> in sizes of its own: found (0 where it did not load) or not yet.</summary>
        public bool TryVariant(string name, out IntPtr function)
        {
            foreach (var entry in Volatile.Read(ref _variants))
            {
                if (entry.Name == name)
                {
                    function = entry.Function;
                    return true;
                }
            }

            function = IntPtr.Zero;
            return false;
        }

        /// <summary>Keeps kernel <paramref name="name"/> (the caller holds its load lock).</summary>
        public void KeepVariant(string name, IntPtr function) => Volatile.Write(ref _variants, [.. _variants, (name, function)]);

        /// <summary>Every module's kernels kept (what <see cref="Keep"/> was given, null where they did not load) and every variant loaded.</summary>
        public (object?[] Modules, IntPtr[] Variants) Loaded() =>
            ([.. Volatile.Read(ref _functions).Select(f => f.Functions)], [.. Volatile.Read(ref _variants).Select(v => v.Function).Where(f => f != IntPtr.Zero)]);

        /// <summary>Whether the product's shape is reported for the first time (true once a shape).</summary>
        public bool FirstSaid(int rows, int columns, int depth) => FirstSaid(0, rows, columns, depth, 0, 0);

        /// <summary>Whether a shape of <paramref name="what"/> (see the set's note) is reported for the first time (true once a shape).</summary>
        public bool FirstSaid(int what, int a, int b, int c, int d, int e)
        {
            lock (_said)
            {
                return _said.Add((what, a, b, c, d, e));
            }
        }
    }
}
