// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Devices;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// A layer that keeps more than a key and a value per position in the context of a cached pass (<see cref="DecodingContext.StateFor"/>,
/// <see cref="DecodingContext.RowsFor"/>), said by the layer itself, so what drives a model knows it before the first pass: such a
/// context is not paged in a shared pool, and goes back to a saved position only (<see cref="DecodingContext.RestorableTo"/>).
/// </summary>
public interface IStatefulLayer
{
}

// What a layer keeps between steps that is not a key and a value per position:
// - a state of the whole sequence so far (StateFor): a recurrent layer's memory, the last inputs of a causal convolution.
//   It is updated in place, so a recorded step replays over it, and it cannot be cut back to an earlier position unless a
//   copy was kept there (SaveStates);
// - rows by position (RowsFor): one row per `stride` positions, growing with the caches and cut back like them.
// Both are found by the layer itself (by identity) and a name of the layer's own, follow the context's rows (ReorderRows),
// its counterparts on other devices (On, MoveCache) and its end (Dispose).
public sealed partial class DecodingContext
{
    /// <summary>The variable holding the default of <see cref="StateSaves"/>: "IDRAK_STATE_SAVES".</summary>
    public const string StateSavesVariable = "IDRAK_STATE_SAVES";

    private readonly Dictionary<(object Owner, string Name), LayerState> _states = new(StateKeys.Instance);
    private bool _statesLost;
    private int _stateSaves = DefaultStateSaves;

    /// <summary>
    /// How many earlier positions a context keeps a copy of its layers' states at (<see cref="SaveStates"/>), the newest
    /// ones: what lets a prompt that starts as an earlier one go on from there. 0 keeps none. IDRAK_STATE_SAVES, else 2.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Negative.</exception>
    public static int DefaultStateSaves
    {
        get;
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegative(value);
            field = value;
        }
    } = int.TryParse(Environment.GetEnvironmentVariable(StateSavesVariable), NumberStyles.None, CultureInfo.InvariantCulture, out int saves) ? saves : 2;

    /// <summary>The copies this context keeps (<see cref="DefaultStateSaves"/> unless set); lowering it frees the oldest at the next save.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Negative.</exception>
    public int StateSaves
    {
        get => _stateSaves;
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegative(value);
            _stateSaves = value;
            ForMirrors(m => m.StateSaves = value);
        }
    }

    /// <summary>
    /// Whether a layer keeps a state of the whole sequence so far (<see cref="StateFor"/>), here or in a counterpart on
    /// another device: such a context goes back to a saved position only (<see cref="RestorableTo"/>).
    /// </summary>
    public bool HasStates => _states.Values.Any(s => s.Stride == 0) || _mirrors is { } mirrors && mirrors.Any(m => m.Context.HasStates);

    /// <summary>Memory of the layers' states and rows by position, their kept copies included, in bytes.</summary>
    public long StateBytes => _states.Values.Sum(s => s.Bytes) + (_mirrors?.Sum(m => m.Context.StateBytes) ?? 0);

    /// <summary>
    /// The state <paramref name="name"/> of <paramref name="owner"/> (a layer), [<see cref="Batch"/>, <paramref name="width"/>]
    /// float32 values of the whole sequence so far: zeros at position 0, then what the layer wrote into it, in place, in
    /// each step. A layer asks for it within a step and leaves in it the state after the step's last position. It is copied
    /// before a pass that may be stopped part-way (<see cref="Cancellation"/>) and put back when that pass is withdrawn.
    /// </summary>
    /// <param name="owner">The layer.</param>
    /// <param name="name">The state's name in the layer.</param>
    /// <param name="width">Values per row of the batch.</param>
    /// <param name="device">Where the state lives: the context's device when null; the CPU for one the layer reads on the host.</param>
    /// <exception cref="InvalidOperationException">Outside a step, or a layer first asks after positions it did not see were decoded.</exception>
    /// <exception cref="NotSupportedException">A context paged in a shared pool: its pages hold keys and values only.</exception>
    public Tensor StateFor(object owner, string name, int width, Device? device = null)
    {
        var state = LayerStateFor(owner, name, width, 0, device);
        if (!state.Touched && !(ComputeGraph.IsCapturing && state.Value.Device == Device))   // a recording changes nothing on the device: one that fails loses no state
        {
            state.Touched = true;
            if (Cancellation.CanBeCanceled || Share is { HasCompany: true })  // withdrawn when cancelled, or when a shared device refuses memory
            {
                state.Before = LayerState.CopyOf(state.Value);
            }
        }

        return state.Value;
    }

    /// <summary>
    /// The rows <paramref name="name"/> of <paramref name="owner"/> (a layer), [<see cref="Batch"/>, rows,
    /// <paramref name="width"/>] float32 values, one row for each <paramref name="stride"/> positions the context has slots
    /// for: they grow with the caches, and going back to an earlier position leaves the rows before it as they are.
    /// </summary>
    /// <param name="owner">The layer.</param>
    /// <param name="name">The rows' name in the layer.</param>
    /// <param name="width">Values per row.</param>
    /// <param name="stride">Positions per row (at least 1).</param>
    /// <exception cref="InvalidOperationException">Outside a step, or a layer first asks after positions it did not see were decoded.</exception>
    /// <exception cref="NotSupportedException">A context paged in a shared pool: its pages hold keys and values only.</exception>
    public Tensor RowsFor(object owner, string name, int width, int stride)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(stride);
        return LayerStateFor(owner, name, width, stride, null).Value;
    }

    private LayerState LayerStateFor(object owner, string name, int width, int stride, Device? device)
    {
        ArgumentNullException.ThrowIfNull(owner);
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        if (!InStep)
        {
            throw new InvalidOperationException("A layer asks for its state within a step (DecodingContext.OpenStep).");
        }

        if (_states.TryGetValue((owner, name), out var state))
        {
            return state.Width == width && state.Stride == stride ? state
                : throw new InvalidOperationException($"The state '{name}' of {owner} is {state.Width} values wide with a stride of {state.Stride}, not {width} and {stride}.");
        }

        RefusePaged("A layer's state");
        if (Length > 0)
        {
            throw new InvalidOperationException($"{owner} asks for its state '{name}' at position {Length}: it would lack the positions before. Reset the context first.");
        }

        using (Device.Backend.LongLivedAllocations())                      // a read's states live as long as it
        {
            var value = Tensor.Empty(stride == 0 ? [Batch, width] : [Batch, RowsOf(stride), width], device ?? Device, zeroed: true, track: false);
            _states[(owner, name)] = state = new LayerState(width, stride, value, stays: device is not null);
        }

        return state;
    }

    // The rows by position the context's slots take, `stride` positions each.
    private int RowsOf(int stride) => Math.Max(1, (Math.Max(_slots, SlotsFor(Length + Math.Max(1, _steps))) + stride - 1) / stride);

    /// <summary>
    /// Keeps a copy of the layers' states at the current position (<see cref="Length"/>), so the context can go back to it
    /// later (<see cref="Truncate"/>): a generator saves them at the end of a prompt. At most <see cref="StateSaves"/>
    /// copies are kept, the newest. Nothing without a layer that keeps such a state.
    /// </summary>
    /// <exception cref="InvalidOperationException">A step is open.</exception>
    public void SaveStates()
    {
        if (InStep)
        {
            throw new InvalidOperationException("Save the layers' states between steps.");
        }

        ForMirrors(m => m.SaveStates());
        if (_statesLost)
        {
            return;
        }

        foreach (var state in _states.Values)
        {
            if (state.Stride == 0)
            {
                state.Save(Length, _stateSaves);
            }
        }
    }

    /// <summary>
    /// The last position at or before <paramref name="length"/> the context can go back to (<see cref="Truncate"/>):
    /// <paramref name="length"/> itself for keys and values alone; with layers that keep a state of the whole sequence, the
    /// current position when it is not past <paramref name="length"/>, else the last saved one (<see cref="SaveStates"/>),
    /// else 0.
    /// </summary>
    public int RestorableTo(int length)
    {
        length = Math.Clamp(length, 0, Length);
        while (length > 0)
        {
            int at = OwnRestorableTo(length);
            if (_mirrors is { } mirrors)
            {
                foreach (var (_, mirror) in mirrors)
                {
                    at = Math.Min(at, mirror.OwnRestorableTo(at));
                }
            }

            if (at == length)
            {
                break;
            }

            length = at;
        }

        return length;
    }

    // RestorableTo of this device's states alone.
    private int OwnRestorableTo(int length)
    {
        foreach (var state in _states.Values)
        {
            if (state.Stride == 0 && (_statesLost || length != Length))
            {
                length = Math.Min(length, state.SavedAtOrBefore(length));
            }
        }

        return length;
    }

    // Before a step: the states must be those of the current position.
    private void CheckStates()
    {
        if (_statesLost)
        {
            throw new InvalidOperationException("A step was withdrawn after layers had changed their states, which were not copied before it (DecodingContext.Cancellation "
                + "was not set): the context no longer holds the state of its position. Reset it, or go back to a saved position (RestorableTo, Truncate).");
        }
    }

    // The rows by position grown to the context's slots (Reserve), before a step.
    private void GrowRows()
    {
        foreach (var state in _states.Values)
        {
            if (state.Stride > 0)
            {
                state.Grow((_slots + state.Stride - 1) / state.Stride);
            }
        }
    }

    private bool HasRows => _states.Values.Any(s => s.Stride > 0);

    // A step ended: its states are the current ones.
    private void KeepStepStates()
    {
        foreach (var state in _states.Values)
        {
            state.Touched = false;
            state.Before?.Dispose();
            state.Before = null;
        }
    }

    // A step withdrawn: the states it changed are put back, or marked lost when no copy was made before it.
    private void WithdrawStepStates()
    {
        foreach (var state in _states.Values)
        {
            if (state.Before is { } before)
            {
                state.Value.CopyFrom(before);
                before.Dispose();
                state.Before = null;
            }
            else
            {
                _statesLost |= state.Touched;
            }

            state.Touched = false;
        }
    }

    // The states back to `length`: a saved position, the current one, or 0 (zeros).
    private void RestoreStates(int length)
    {
        foreach (var state in _states.Values)
        {
            if (state.Stride == 0 && (_statesLost || length != Length))
            {
                state.Restore(length);
            }
        }

        _statesLost = false;
    }

    // The rows of every state in the order `sources` gives (ReorderRows).
    private void ReorderStates(IReadOnlyList<int> sources)
    {
        if (_states.Count == 0)
        {
            return;
        }

        int[] index = [.. sources];
        foreach (var state in _states.Values)
        {
            using var indices = Tensor.Indices(index, state.Value.Device);
            state.Reorder(indices);
        }
    }

    // Moves the states of `owner` to `to` (a counterpart of the same run on another device), between steps; the bytes moved.
    private long MoveStatesTo(object owner, DecodingContext to)
    {
        long bytes = 0;
        foreach (var key in _states.Keys.Where(k => ReferenceEquals(k.Owner, owner)).ToList())
        {
            var state = _states[key];
            if (!state.Stays)
            {
                long held = state.Bytes;
                state.MoveTo(to.Device);                                   // all of it or nothing: refused, it stays this context's
                bytes += held;
            }

            _states.Remove(key);
            to._states[key] = state;
            if (state.Stride > 0)
            {
                state.Grow((to._slots + state.Stride - 1) / state.Stride);  // rows for the slots its steps there count on
            }
        }

        return bytes;
    }

    /// <summary>Memory of the key/value caches and states of <paramref name="layers"/>, here and in the counterparts on other devices, in bytes.</summary>
    public long BytesOf(IEnumerable<Module> layers)
    {
        ArgumentNullException.ThrowIfNull(layers);
        return layers.Sum(layer => OwnBytesOf(layer) + (_mirrors?.Sum(m => m.Context.OwnBytesOf(layer)) ?? 0));
    }

    private long OwnBytesOf(Module layer) => (_caches.TryGetValue(layer, out var cache) ? cache.Bytes : 0) + _states.Where(s => ReferenceEquals(s.Key.Owner, layer)).Sum(s => s.Value.Bytes);

    private bool HoldsStatesOf(object owner) => _states.Keys.Any(k => ReferenceEquals(k.Owner, owner));

    private void DisposeStates()
    {
        foreach (var state in _states.Values)
        {
            state.Dispose();
        }

        _states.Clear();
    }

    // One layer's state (stride 0) or its rows by position, with the copies kept at earlier positions.
    private sealed class LayerState(int width, int stride, Tensor value, bool stays) : IDisposable
    {
        private readonly List<(int Position, Tensor Copy)> _saved = [];

        public int Width => width;

        public int Stride => stride;

        // Whether it stays on the device it was asked on when its layer moves (a state the layer reads on the host).
        public bool Stays => stays;

        public Tensor Value { get; private set; } = value;

        // Whether the open step asked for it, and its copy from before the step when the step may be withdrawn.
        public bool Touched { get; set; }

        public Tensor? Before { get; set; }

        public IEnumerable<Tensor> Tensors => Before is { } before ? [Value, before, .. _saved.Select(s => s.Copy)] : [Value, .. _saved.Select(s => s.Copy)];

        public long Bytes => sizeof(float) * ((long)Value.Size * (1 + _saved.Count) + (Before?.Size ?? 0));

        // A copy of its own, outside any TensorScope.
        public static Tensor CopyOf(Tensor from)
        {
            var copy = Tensor.Empty(from.Shape, from.Device, track: false);
            try
            {
                copy.CopyFrom(from);
            }
            catch
            {
                copy.Dispose();
                throw;
            }

            return copy;
        }

        public void Save(int position, int most)
        {
            // A copy of a later position is of a sequence that is no longer this one's.
            Drop(s => s.Position >= position);
            if (most > 0)
            {
                _saved.Add((position, CopyOf(Value)));
            }

            while (_saved.Count > most)
            {
                _saved[0].Copy.Dispose();
                _saved.RemoveAt(0);
            }
        }

        public int SavedAtOrBefore(int position)
        {
            for (int i = _saved.Count - 1; i >= 0; i--)
            {
                if (_saved[i].Position <= position)
                {
                    return _saved[i].Position;
                }
            }

            return 0;
        }

        public void Restore(int position)
        {
            if (position == 0)
            {
                Value.FillInPlace(0f);
                Drop(_ => true);
                return;
            }

            int at = _saved.FindIndex(s => s.Position == position);
            if (at < 0)
            {
                throw new InvalidOperationException($"A layer keeps a state of the whole sequence and no copy of it at position {position} "
                    + "(DecodingContext.SaveStates): go back to the position RestorableTo gives and feed the rest again.");
            }

            Value.CopyFrom(_saved[at].Copy);
            Drop(s => s.Position > position);
        }

        public void Grow(int rows)
        {
            int batch = Value.Shape[0], old = Value.Shape[1];
            if (rows <= old)
            {
                return;
            }

            var grown = Tensor.Empty([batch, rows, width], Value.Device, zeroed: true, track: false);
            try
            {
                Value.Backend.Copy2D(Value.Storage, 0, old * width, grown.Storage, 0, rows * width, batch, old * width, accumulate: false);
            }
            catch
            {
                grown.Dispose();
                throw;
            }

            Value.Dispose();
            Value = grown;
        }

        public void Reorder(Tensor indices)
        {
            Gather(Value);
            foreach (var (_, copy) in _saved)
            {
                Gather(copy);
            }

            void Gather(Tensor rows)
            {
                int n = rows.Shape[0];
                using var table = rows.Reshape(n, rows.Size / n);
                using var gathered = table.EmbeddingLookup(indices);
                rows.CopyFrom(gathered);
            }
        }

        public void MoveTo(Device device)
        {
            var made = new List<Tensor>(1 + _saved.Count);
            try
            {
                Copy(Value);
                foreach (var (_, copy) in _saved)
                {
                    Copy(copy);
                }
            }
            catch
            {
                made.ForEach(t => t.Dispose());
                throw;
            }

            Value.Dispose();
            Value = made[0];
            for (int i = 0; i < _saved.Count; i++)
            {
                _saved[i].Copy.Dispose();
                _saved[i] = (_saved[i].Position, made[i + 1]);
            }

            void Copy(Tensor from)
            {
                var to = Tensor.Empty(from.Shape, device, track: false);
                made.Add(to);
                if (!HostCopy.TryCopy(from, to))
                {
                    to.Load(from.ToArray());
                }
            }
        }

        public void Dispose()
        {
            Value.Dispose();
            Before?.Dispose();
            Before = null;
            Drop(_ => true);
        }

        private void Drop(Predicate<(int Position, Tensor Copy)> which)
        {
            for (int i = _saved.Count - 1; i >= 0; i--)
            {
                if (which(_saved[i]))
                {
                    _saved[i].Copy.Dispose();
                    _saved.RemoveAt(i);
                }
            }
        }
    }

    // The states' keys: a layer by identity and a name of its own.
    private sealed class StateKeys : IEqualityComparer<(object Owner, string Name)>
    {
        public static readonly StateKeys Instance = new();

        public bool Equals((object Owner, string Name) a, (object Owner, string Name) b) => ReferenceEquals(a.Owner, b.Owner) && a.Name.Equals(b.Name, StringComparison.Ordinal);

        public int GetHashCode((object Owner, string Name) key) =>
            HashCode.Combine(System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(key.Owner), key.Name.GetHashCode(StringComparison.Ordinal));
    }
}
