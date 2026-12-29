// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;
using System.Collections.Concurrent;
using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Operations;

/// <summary>
/// The kernel table and dispatcher: kernels registered for an operation on a kind of device ("cpu", "cuda",
/// "vulkan", …), each with an optional requirement on the device. A call to an operation (<c>Backend.Name(...)</c>) runs
/// the kernel registered last whose requirement holds, else the device's own (<c>Backend.NameKernel</c>, whose default
/// body is the host fallback, a composition of other operations, or none). <see cref="Chain"/> tells which one each
/// operation runs on a device, <see cref="Trace"/> counts the calls, and <see cref="HostCalls"/> the host fallbacks.
/// Operations a plug-in declares (<see cref="PluginOperations"/>) take kernels the same way: a packed weight format, a
/// key/value cache layout, a graph operation or an <see cref="Autograd.Function"/> gets a fast path on a device instead
/// of its default kernel.
/// </summary>
/// <remarks>
/// Each device resolves its slots on its first call and again after a registration changes; a device with nothing
/// registered for it and no trace pays one field read per call (a plug-in operation, one array read).
/// </remarks>
public static class Kernels
{
    private static readonly List<Registration> Registry = [];

    private static readonly List<WeakReference<Backend>> Devices = [];

    // Per backend type, which operations it has a kernel of its own for.
    private static readonly ConcurrentDictionary<Type, OwnKernelSet> Overrides = new();

    /// <summary>
    /// Registers <paramref name="kernel"/> for <paramref name="operation"/> (one of <see cref="Ops"/>, or a plug-in's
    /// <see cref="PluginOperation{TKernel}"/>) on devices of <paramref name="deviceKind"/> (any case); it runs instead of
    /// the device's own kernel wherever <paramref name="requirement"/> holds (always when null). A later registration for
    /// the same operation and kind takes precedence. Returns a handle that removes it. The kernel's type is the
    /// operation's (<see cref="Operation.KernelType"/>), checked by the compiler.
    /// </summary>
    /// <remarks>
    /// A kernel receives the device's backend first, so it can run the device's own kernel for the cases it does not
    /// handle (<c>backend.SoftmaxKernel(...)</c>). A requirement reads what the device reports
    /// (<see cref="Backend.Capabilities"/>), never a card's name. For a plug-in operation,
    /// <see cref="PluginOperation{TKernel}.KernelFor"/> returns it on such devices instead of the operation's default kernel.
    /// </remarks>
    public static IDisposable Register<TKernel>(Operation<TKernel> operation, string deviceKind, TKernel kernel, Func<Backend, bool>? requirement = null)
        where TKernel : Delegate
    {
        ArgumentNullException.ThrowIfNull(operation);
        ArgumentException.ThrowIfNullOrWhiteSpace(deviceKind);
        ArgumentNullException.ThrowIfNull(kernel);
        var registration = new Registration(operation, deviceKind, kernel, requirement);
        lock (Registry)
        {
            Registry.Add(registration);
        }

        Changed();
        return registration;
    }

    /// <summary>
    /// Registers <paramref name="kernel"/> as <see cref="Register"/>
    /// does, for the calls of one of <paramref name="types"/> only: a kernel of one's own for a weight format
    /// (<see cref="Ops.StoredMatMul"/>, <see cref="Ops.StoredGather"/>, <see cref="Ops.ExpertStoredMatMul"/>) or for a
    /// key/value cache's (<see cref="Ops.KeyValueWriteStored"/>, <see cref="Ops.AttentionStored"/>). A call of another type
    /// runs the kernel registered before it that takes the type, else the device's own. Saying which types it reads is also
    /// what tells a load to keep weights of them as stored on the device (<see cref="Generation.WeightStorage.Multiplies"/>).
    /// </summary>
    /// <remarks>
    /// A kernel registered without types runs for every call, whatever the weight's type, and changes nothing about what a
    /// load keeps: nothing says which types it reads, so a load keeps only those the device's own kernels take. A type is
    /// matched by its name and its block (<see cref="ElementType.BlockSize"/>, <see cref="ElementType.BlockBits"/>), so a
    /// type registered again under its name is still the kernel's.
    /// </remarks>
    /// <param name="operation">An operation whose calls are of an element type (<see cref="Operation.TypeParameter"/>).</param>
    /// <param name="deviceKind">The kind of device (any case).</param>
    /// <param name="types">The element types the kernel reads (at least one).</param>
    /// <param name="kernel">The kernel.</param>
    /// <param name="requirement">What the device must report, or null.</param>
    /// <exception cref="ArgumentException">No type given, or an operation whose kernels are not chosen by a type.</exception>
    public static IDisposable RegisterFor<TKernel>(Operation<TKernel> operation, string deviceKind, IEnumerable<ElementType> types, TKernel kernel, Func<Backend, bool>? requirement = null)
        where TKernel : Delegate
    {
        ArgumentNullException.ThrowIfNull(operation);
        ArgumentException.ThrowIfNullOrWhiteSpace(deviceKind);
        ArgumentNullException.ThrowIfNull(types);
        ArgumentNullException.ThrowIfNull(kernel);
        if (operation.TypeParameter is null)
        {
            throw new ArgumentException($"{operation}'s calls are of no element type, so its kernels are not chosen by one "
                + $"(those that are: {string.Join(", ", Ops.All.Where(o => o.TypeParameter is not null))}).", nameof(operation));
        }

        ElementType[] taken = [.. types];
        if (taken.Length == 0 || Array.Exists(taken, t => t is null))
        {
            throw new ArgumentException($"Name the element types the kernel of {operation} reads: at least one, none null.", nameof(types));
        }

        var registration = new Registration(operation, deviceKind, kernel, requirement) { Types = taken };
        lock (Registry)
        {
            Registry.Add(registration);
        }

        Changed();
        return registration;
    }

    /// <summary>
    /// Whether a call of <paramref name="operation"/> on <paramref name="backend"/> with a weight stored as
    /// <paramref name="type"/> runs a kernel registered for that type (named among its types): what a load asks before it
    /// keeps weights of a type the device has no kernel of its own for. False when a kernel registered without types would run.
    /// </summary>
    public static bool RegisteredFor(Operation operation, Backend backend, ElementType type)
    {
        ArgumentNullException.ThrowIfNull(operation);
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(type);
        if (operation.TypeParameter is null)
        {
            return false;
        }

        Registration[] registrations;
        lock (Registry)
        {
            registrations = [.. Registry];
        }

        for (int i = registrations.Length - 1; i >= 0; i--)
        {
            var r = registrations[i];
            if (ReferenceEquals(r.Operation, operation) && Applies(r, backend) && KernelsByType.Takes(r.Types, type))
            {
                return r.Types is not null;                               // the kernel the call would run (KernelsByType.For)
            }
        }

        return false;
    }

    /// <summary>
    /// Which kernel each operation runs on <paramref name="backend"/> now, in <see cref="Operation.Index"/> order (the
    /// library's operations, <see cref="Ops.All"/>, then the plug-ins', <see cref="PluginOperations.All"/>): a registered
    /// one, the device's own, the composed default, the host fallback, or none. An operation with a kernel registered for some
    /// element types only is listed as registered.
    /// </summary>
    public static IReadOnlyList<KernelChoice> Chain(Backend backend)
    {
        ArgumentNullException.ThrowIfNull(backend);
        var registered = Resolve(backend);
        var own = backend.OwnKernels;
        var plugins = ResolvePlugins(backend, out var pluginRegistered);
        var chain = new KernelChoice[Ops.All.Count + plugins.Length];
        foreach (var operation in Ops.All)
        {
            var source = registered[operation.Index] is not null ? KernelSource.Registered
                : own.Contains(operation) ? KernelSource.Device
                : operation.Fallback;
            chain[operation.Index] = new KernelChoice(operation, source);
        }

        var declared = PluginOperations.All;
        for (int slot = 0; slot < plugins.Length; slot++)
        {
            var operation = declared[slot];
            var source = pluginRegistered[slot] ? KernelSource.Registered
                : operation.Fallback == KernelSource.Host && OnHost(backend) ? KernelSource.Device
                : operation.Fallback;
            chain[operation.Index] = new KernelChoice(operation, source);
        }

        return chain;
    }

    /// <summary>
    /// Starts counting the calls of each operation on <paramref name="backend"/> and its host fallbacks by operation,
    /// until the trace is disposed. Calls cost a little more while a trace is on (they leave the inlined fast path). One
    /// trace per device at a time.
    /// </summary>
    /// <exception cref="InvalidOperationException">The device is traced already.</exception>
    public static KernelTrace Trace(Backend backend)
    {
        ArgumentNullException.ThrowIfNull(backend);
        var trace = new KernelTrace(backend);
        lock (Devices)
        {
            if (backend.Trace is not null)
            {
                throw new InvalidOperationException($"{backend.Name} is traced already; dispose that trace first.");
            }

            backend.Trace = trace;
        }

        return trace;
    }

    /// <summary>The operations <paramref name="backend"/> has run through the host fallback since it started.</summary>
    public static long HostCalls(Backend backend)
    {
        ArgumentNullException.ThrowIfNull(backend);
        return backend.HostCalls;
    }

    /// <summary>
    /// The host fallbacks of <paramref name="backend"/> by operation, counted while a telemetry hook listened at
    /// <see cref="TelemetryLevel.Devices"/> (nothing is counted by operation while nobody listens): a copy.
    /// </summary>
    public static IReadOnlyDictionary<string, long> HostCallsByOperation(Backend backend)
    {
        ArgumentNullException.ThrowIfNull(backend);
        return backend.HostCallsByOperation;
    }

    /// <summary>
    /// Whether a failure on a device of <paramref name="kind"/> would be retried on the host (for the hint of a
    /// <see cref="DeviceFailed"/> event): <see cref="Backend.RetryOnHost"/> of a live device of that kind, or, before one
    /// starts, <c>IDRAK_RETRY_ON_HOST</c>.
    /// </summary>
    internal static bool RetriesOnHost(string kind)
    {
        bool any = false;
        lock (Devices)
        {
            foreach (var d in Devices)
            {
                if (d.TryGetTarget(out var backend) && backend.Kind.Equals(kind, StringComparison.OrdinalIgnoreCase))
                {
                    any = true;
                    if (backend.RetryOnHost)
                    {
                        return true;
                    }
                }
            }
        }

        return !any && Backend.RetryOnHostFrom(Environment.GetEnvironmentVariable("IDRAK_RETRY_ON_HOST"), kind);
    }

    /// <summary><see cref="Unresolved"/> for a device's own slots (<see cref="Resolve"/>).</summary>
    internal static object?[] UnresolvedSlots() => new object?[0];

    /// <summary>A fresh marker meaning "resolve again" (a new instance each time, so a resolution that raced a change is not kept).</summary>
    internal static Delegate?[] Unresolved() => new Delegate?[0];

    /// <summary>Remembers a device so it is told when the registered kernels change.</summary>
    internal static void Track(Backend backend)
    {
        lock (Devices)
        {
            Devices.RemoveAll(d => !d.TryGetTarget(out _));
            Devices.Add(new(backend));
        }
    }

    /// <summary>Ends <paramref name="trace"/> on its device.</summary>
    internal static void EndTrace(KernelTrace trace)
    {
        lock (Devices)
        {
            if (ReferenceEquals(trace.Backend.Trace, trace))
            {
                trace.Backend.Trace = null;
            }
        }
    }

    /// <summary>
    /// The kernel each operation runs on <paramref name="backend"/> (null: the device's own), by <see cref="Operation.Index"/>:
    /// the kernel's delegate, or a <see cref="KernelsByType"/> where one of them was registered for some element types only.
    /// </summary>
    internal static object?[] Resolve(Backend backend)
    {
        var slots = new object?[OperationIndex.Count];
        Registration[] registrations;
        lock (Registry)
        {
            registrations = [.. Registry];
        }

        foreach (var r in registrations)
        {
            if (!r.Operation.IsPlugin && Applies(r, backend))
            {
                // In registration order: the last that applies wins (for its types, the one before it for the others).
                ref object? slot = ref slots[r.Operation.Index];
                slot = r.Types is null ? r.Kernel : new KernelsByType(r.Types, r.Kernel, slot);
            }
        }

        return slots;
    }

    /// <summary>
    /// The kernel each plug-in operation runs on <paramref name="backend"/>, by its place in <see cref="PluginOperations.All"/>:
    /// the one registered last whose requirement holds, else its default kernel, or null where that default is the host
    /// fallback of a device that is not the host (the call then counts it). <paramref name="registered"/> tells which
    /// came from a registration.
    /// </summary>
    internal static Delegate?[] ResolvePlugins(Backend backend, out bool[] registered)
    {
        var operations = PluginOperations.All;
        var slots = new Delegate?[operations.Count];
        registered = new bool[operations.Count];
        bool host = OnHost(backend);
        for (int slot = 0; slot < slots.Length; slot++)
        {
            var operation = operations[slot];
            slots[slot] = operation.Fallback == KernelSource.Host && !host ? null : operation.Default;
        }

        Registration[] registrations;
        lock (Registry)
        {
            registrations = [.. Registry];
        }

        foreach (var r in registrations)
        {
            int slot = r.Operation.Index - OperationIndex.Count;
            if (slot >= 0 && slot < slots.Length && Applies(r, backend))
            {
                slots[slot] = r.Kernel;              // in registration order: the last that applies wins
                registered[slot] = true;
            }
        }

        return slots;
    }

    private static bool Applies(Registration r, Backend backend) =>
        r.DeviceKind.Equals(backend.Kind, StringComparison.OrdinalIgnoreCase) && (r.Requirement is null || r.Requirement(backend));

    // Whether the device runs on the host already (the CPU device): a plug-in's host default is its own kernel there.
    private static bool OnHost(Backend backend) => backend is Devices.Cpu.CpuBackend;

    // Every device resolves its slots again on its next call.
    private static void Changed()
    {
        lock (Devices)
        {
            foreach (var d in Devices)
            {
                if (d.TryGetTarget(out var backend))
                {
                    backend.KernelsChanged();
                }
            }
        }
    }

    // Which operations the backend has a kernel of its own for (Backend.OwnKernels), built once per device type: the
    // capabilities a device implements and the kernels it overrides belong to its type.
    internal static OwnKernelSet OwnKernels(Backend backend) =>
        Overrides.GetOrAdd(backend.GetType(), static (_, b) => new OwnKernelSet(Backend.OwnKernelsOf(b)), backend);

    private static void Remove(Registration registration)
    {
        bool removed;
        lock (Registry)
        {
            removed = Registry.Remove(registration);
        }

        if (removed)
        {
            Changed();
        }
    }

    private sealed class Registration(Operation operation, string deviceKind, Delegate kernel, Func<Backend, bool>? requirement) : IDisposable
    {
        public Operation Operation { get; } = operation;

        public string DeviceKind { get; } = deviceKind;

        public Delegate Kernel { get; } = kernel;

        public Func<Backend, bool>? Requirement { get; } = requirement;

        // The element types of the stored weight it reads, or null: every call.
        public ElementType[]? Types { get; init; }

        public void Dispose() => Remove(this);
    }
}

/// <summary>
/// A slot whose newest kernel was registered for some element types only: that kernel for a weight of them, else what the
/// slot held before it (<paramref name="before"/>: a kernel, another such slot, or null for the device's own).
/// </summary>
internal sealed class KernelsByType(ElementType[] types, Delegate kernel, object? before)
{
    // The kernel for a weight stored as `type`, or null for the device's own.
    public object? For(ElementType type)
    {
        for (var at = this; ;)
        {
            if (Takes(at.Types, type))
            {
                return at.Kernel;
            }

            if (at.Before is not KernelsByType older)
            {
                return at.Before;
            }

            at = older;
        }
    }

    // Whether a kernel registered for `types` (null: every one) reads `type`.
    public static bool Takes(ElementType[]? types, ElementType type)
    {
        if (types is null)
        {
            return true;
        }

        foreach (var taken in types)
        {
            if (ReferenceEquals(taken, type)
                || taken.BlockSize == type.BlockSize && taken.BlockBits == type.BlockBits && taken.Name.Equals(type.Name, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }

    private ElementType[] Types { get; } = types;

    private Delegate Kernel { get; } = kernel;

    private object? Before { get; } = before;
}

/// <summary>The library's operations a device has a kernel of its own for (<see cref="Backend.OwnKernels"/>), by index.</summary>
internal sealed class OwnKernelSet(bool[] own) : IReadOnlySet<Operation>
{
    private readonly bool[] _own = own;
    private readonly int _count = own.Count(static o => o);

    public int Count => _count;

    // Whether the device has a kernel of its own for the operation at `index` (a library operation's).
    public bool Has(int index) => _own[index];

    public bool Contains(Operation item) => item is { IsPlugin: false } && _own[item.Index];

    public IEnumerator<Operation> GetEnumerator()
    {
        foreach (var operation in Ops.All)
        {
            if (_own[operation.Index])
            {
                yield return operation;
            }
        }
    }

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    public bool IsProperSubsetOf(IEnumerable<Operation> other) => Others(other) is var set && set.Count > _count && IsSubsetOf(set);

    public bool IsProperSupersetOf(IEnumerable<Operation> other) => Others(other) is var set && set.Count < _count && IsSupersetOf(set);

    public bool IsSubsetOf(IEnumerable<Operation> other) => Others(other) is var set && this.All(set.Contains);

    public bool IsSupersetOf(IEnumerable<Operation> other) => other.All(Contains);

    public bool Overlaps(IEnumerable<Operation> other) => other.Any(Contains);

    public bool SetEquals(IEnumerable<Operation> other) => Others(other) is var set && set.Count == _count && set.All(Contains);

    private static HashSet<Operation> Others(IEnumerable<Operation> other) => other as HashSet<Operation> ?? [.. other];
}

/// <summary>Which kernel runs an operation on a device (<see cref="Kernels.Chain"/>).</summary>
/// <param name="Operation">The operation.</param>
/// <param name="Source">Where its kernel comes from.</param>
public readonly record struct KernelChoice(Operation Operation, KernelSource Source);

/// <summary>
/// The calls of each operation on one device and its host fallbacks, counted from <see cref="Kernels.Trace"/> until
/// disposed.
/// </summary>
public sealed class KernelTrace : IDisposable
{
    private readonly long[] _calls = new long[Ops.All.Count];
    private readonly ConcurrentDictionary<int, long> _pluginCalls = new();
    private readonly ConcurrentDictionary<string, long> _hostCalls = new(StringComparer.Ordinal);

    internal KernelTrace(Backend backend) => Backend = backend;

    /// <summary>The device traced.</summary>
    public Backend Backend { get; }

    /// <summary>
    /// The calls of <paramref name="operation"/> through the dispatcher so far: <c>Backend.Name(...)</c> for the library's
    /// operations, <see cref="PluginOperation{TKernel}.KernelFor"/> for a plug-in's.
    /// </summary>
    public long Calls(Operation operation)
    {
        ArgumentNullException.ThrowIfNull(operation);
        return operation.IsPlugin ? _pluginCalls.GetValueOrDefault(operation.Index) : Interlocked.Read(ref _calls[operation.Index]);
    }

    /// <summary>The host fallbacks so far.</summary>
    public long HostCalls => _hostCalls.Values.Sum();

    /// <summary>
    /// The host fallbacks so far by operation name (<see cref="Operation.Name"/> without the overload number, or a
    /// copy's method name), a snapshot.
    /// </summary>
    public IReadOnlyDictionary<string, long> HostCallsByOperation => new Dictionary<string, long>(_hostCalls, StringComparer.Ordinal);

    /// <summary>Stops counting; the counts stay readable.</summary>
    public void Dispose() => Kernels.EndTrace(this);

    internal void Called(int operation)
    {
        if (operation < _calls.Length)
        {
            Interlocked.Increment(ref _calls[operation]);
        }
        else
        {
            _pluginCalls.AddOrUpdate(operation, 1, static (_, n) => n + 1);
        }
    }

    internal void HostCalled(string operation) => _hostCalls.AddOrUpdate(operation, 1, static (_, n) => n + 1);
}
