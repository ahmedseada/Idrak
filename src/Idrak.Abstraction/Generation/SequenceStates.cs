// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// One fixed-shape tensor a layer keeps for each sequence it decodes (a recurrent layer's state: a delta rule's or a
/// scan's matrix, a short convolution's carry), declared by the layer from its own sizes and held by the decoding context
/// (<see cref="DecodingContext.StateFor"/>): [batch, ..<see cref="Shape"/>]. Nothing here says what the state means.
/// </summary>
/// <param name="Name">The tensor's name within its layer (unique there).</param>
/// <param name="Shape">Its shape for one sequence (every dimension positive).</param>
/// <param name="Kind">How it starts and is kept (<see cref="SequenceStateKinds"/>: "recurrent", "carry", or a plug-in's).</param>
/// <param name="Type">Its element type; null: float32 (the only one the context keeps for now: a narrower one is refused).</param>
public sealed record SequenceStateSpec(string Name, IReadOnlyList<int> Shape, string Kind = SequenceStateKinds.RecurrentName, IElementType? Type = null)
{
    /// <summary>Values one sequence's tensor holds.</summary>
    public long Values
    {
        get
        {
            long values = 1;
            foreach (int d in Shape)
            {
                values *= d;
            }

            return values;
        }
    }

    /// <summary>Bytes one sequence's tensor takes.</summary>
    public long Bytes => Type is null ? 4 * Values : Type.ByteCount(Values);
}

/// <summary>A layer that keeps state for each sequence it decodes (<see cref="SequenceStateSpec"/>): what it declares.</summary>
public interface IStatefulModule
{
    /// <summary>The state it keeps for one sequence: any number of fixed-shape tensors, from its own sizes.</summary>
    IReadOnlyList<SequenceStateSpec> States { get; }
}

/// <summary>
/// How a kind of per-sequence state starts (<see cref="SequenceStateKinds"/>): the context sets each of a sequence's
/// tensors of this kind by it when the sequence starts (<see cref="DecodingContext.Reset"/>, a new context). Rewinding a
/// state (a shared prompt reused, a draft's tokens refused) restores a snapshot the context took
/// (<see cref="DecodingContext.Snapshot"/>), for every kind alike.
/// </summary>
public interface ISequenceStateKind
{
    /// <summary>The kind's name, as a <see cref="SequenceStateSpec.Kind"/> names it.</summary>
    string Name { get; }

    /// <summary>Sets <paramref name="state"/> (rows of one or more sequences) to how the kind starts.</summary>
    void Initialize(Tensor state);
}

/// <summary>
/// The kinds of per-sequence state: the library's (<see cref="BuiltIns"/>) and a plug-in's own (an
/// <see cref="ISequenceStateKind"/> among what its <see cref="Plugins.IIdrakPlugin.Provided"/> lists, passed to
/// <see cref="Of"/>).
/// </summary>
public static class SequenceStateKinds
{
    /// <summary>The name of <see cref="Recurrent"/>.</summary>
    public const string RecurrentName = "recurrent";

    /// <summary>The name of <see cref="Carry"/>.</summary>
    public const string CarryName = "carry";

    /// <summary>A state each step rewrites from the last (a recurrence's matrix): zeros at a sequence's start.</summary>
    public static ISequenceStateKind Recurrent { get; } = new Zeros(RecurrentName);

    /// <summary>The last inputs of a sequence a layer reads again (a short convolution's carry): zeros at its start.</summary>
    public static ISequenceStateKind Carry { get; } = new Zeros(CarryName);

    /// <summary>The library's kinds.</summary>
    public static IReadOnlyList<ISequenceStateKind> BuiltIns { get; } = [Recurrent, Carry];

    /// <summary>
    /// The kind <paramref name="name"/> names: among <paramref name="provided"/> (what plug-ins provide; the first that
    /// matches), else the built-ins (case and spaces around ignored).
    /// </summary>
    /// <exception cref="NotSupportedException">No kind has that name: the message names those there are.</exception>
    public static ISequenceStateKind Of(string name, IEnumerable<object>? provided = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        string wanted = name.Trim();
        var known = new List<string>();
        foreach (var item in provided ?? [])
        {
            if (item is ISequenceStateKind kind)
            {
                if (kind.Name.Equals(wanted, StringComparison.OrdinalIgnoreCase))
                {
                    return kind;
                }

                known.Add(kind.Name);
            }
        }

        foreach (var kind in BuiltIns)
        {
            if (kind.Name.Equals(wanted, StringComparison.OrdinalIgnoreCase))
            {
                return kind;
            }

            known.Add(kind.Name);
        }

        throw new NotSupportedException($"The sequence state kind '{name}' is not registered (known: {string.Join(", ", known)}).");
    }

    private sealed class Zeros(string name) : ISequenceStateKind
    {
        public string Name => name;

        public void Initialize(Tensor state) => state.FillInPlace(0f);
    }
}

/// <summary>
/// The state one layer keeps for the sequences of a decoding context (<see cref="DecodingContext.StateFor"/>): a tensor
/// for each of the layer's <see cref="SequenceStateSpec"/>s, [batch, ..its shape], on the context's device, owned by the
/// context.
/// </summary>
public sealed class SequenceState : IDisposable
{
    private readonly Tensor[] _tensors;

    internal SequenceState(IReadOnlyList<SequenceStateSpec> specs, IReadOnlyList<ISequenceStateKind> kinds, Tensor[] tensors)
    {
        Specs = specs;
        Kinds = kinds;
        _tensors = tensors;
    }

    /// <summary>
    /// A state for <paramref name="batch"/> sequences of <paramref name="specs"/> on <paramref name="device"/> held by no
    /// context (a plain pass's, or a test's), set as each spec's kind starts (<paramref name="provided"/>: plug-ins' kinds);
    /// the caller disposes of it.
    /// </summary>
    /// <exception cref="ArgumentException">Two specs share a name, a shape is not positive, or a kind is not registered.</exception>
    /// <exception cref="NotSupportedException">A spec asks for an element type other than float32 (not kept yet).</exception>
    public static SequenceState Create(IReadOnlyList<SequenceStateSpec> specs, int batch, Device device, IEnumerable<object>? provided = null)
    {
        ArgumentNullException.ThrowIfNull(specs);
        ArgumentNullException.ThrowIfNull(device);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batch);
        var kinds = new ISequenceStateKind[specs.Count];
        var names = new List<string>(specs.Count);
        for (int i = 0; i < specs.Count; i++)
        {
            var spec = specs[i];
            ArgumentNullException.ThrowIfNull(spec);
            if (names.Contains(spec.Name))
            {
                throw new ArgumentException($"Two state tensors are named '{spec.Name}'.", nameof(specs));
            }

            names.Add(spec.Name);
            if (spec.Shape.Count == 0 || spec.Shape.Any(d => d <= 0))
            {
                throw new ArgumentException($"The state tensor '{spec.Name}' has the shape [{string.Join(", ", spec.Shape)}]: every dimension is positive.", nameof(specs));
            }

            if (spec.Type is not null)
            {
                throw new NotSupportedException($"The state tensor '{spec.Name}' asks for {spec.Type.Name}: a decoding context keeps float32 states only for now.");
            }

            try
            {
                kinds[i] = SequenceStateKinds.Of(spec.Kind, provided);
            }
            catch (NotSupportedException e)
            {
                throw new ArgumentException(e.Message, nameof(specs), e);
            }
        }

        var tensors = new Tensor[specs.Count];
        using (device.Backend.LongLivedAllocations())
        {
            for (int i = 0; i < specs.Count; i++)
            {
                int[] shape = [batch, .. specs[i].Shape];
                tensors[i] = Tensor.Empty(shape, device, zeroed: true, track: false);
            }
        }

        var state = new SequenceState([.. specs], kinds, tensors);
        state.Initialize();
        return state;
    }

    /// <summary>What the layer declared, in its order.</summary>
    public IReadOnlyList<SequenceStateSpec> Specs { get; }

    // Each spec's kind, in the same order.
    internal IReadOnlyList<ISequenceStateKind> Kinds { get; }

    /// <summary>The tensors, in the specs' order.</summary>
    public int Count => _tensors.Length;

    /// <summary>Spec <paramref name="index"/>'s tensor, [batch, ..its shape].</summary>
    public Tensor this[int index] => _tensors[index];

    /// <summary>The tensor of the spec named <paramref name="name"/>.</summary>
    /// <exception cref="KeyNotFoundException">No spec has that name.</exception>
    public Tensor this[string name]
    {
        get
        {
            for (int i = 0; i < Specs.Count; i++)
            {
                if (Specs[i].Name == name)
                {
                    return _tensors[i];
                }
            }

            throw new KeyNotFoundException($"The layer's state has no tensor '{name}' ({string.Join(", ", Specs.Select(s => s.Name))}).");
        }
    }

    /// <summary>The device the tensors are on.</summary>
    public Device Device => _tensors.Length > 0 ? _tensors[0].Device : Device.Cpu;

    /// <summary>The bytes the tensors take.</summary>
    public long Bytes
    {
        get
        {
            long bytes = 0;
            foreach (var t in _tensors)
            {
                bytes += 4L * t.Storage.Length;
            }

            return bytes;
        }
    }

    // Sets every tensor to how its kind starts.
    internal void Initialize()
    {
        for (int i = 0; i < _tensors.Length; i++)
        {
            Kinds[i].Initialize(_tensors[i]);
        }
    }

    // A copy of the tensors on `device` (a snapshot on the same device, or a move).
    internal SequenceState CopyTo(Device device)
    {
        var copies = new Tensor[_tensors.Length];
        for (int i = 0; i < copies.Length; i++)
        {
            copies[i] = Tensor.Empty(_tensors[i].Shape, device, zeroed: false, track: false);
            copies[i].CopyFrom(_tensors[i]);
        }

        return new SequenceState(Specs, Kinds, copies);
    }

    // Takes `source`'s values (a snapshot restored).
    internal void CopyFrom(SequenceState source)
    {
        for (int i = 0; i < _tensors.Length; i++)
        {
            _tensors[i].CopyFrom(source._tensors[i]);
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        foreach (var t in _tensors)
        {
            t.Dispose();
        }
    }
}
