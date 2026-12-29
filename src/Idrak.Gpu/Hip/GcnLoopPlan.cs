// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Hip.GcnBlockLoops;

namespace Idrak.Gpu.Hip;

/// <summary>
/// How an encoder is written as loops: its bodies (<see cref="Body"/>, several of a short loop's passes as one, so that a
/// pass waits for its reads once for all of them), where each reads what others made, and the words of a thread's local
/// memory that hold a loop's results for the loops after it. A slot is used again as soon as its value was read for the last
/// time, by the loop that is then writing if need be: the block's values, their scaled ones and their codes take one place.
/// </summary>
internal sealed class GcnLoopPlan
{
    // The steps a body has at least where its loop allows, some times what a pass waits for a read of local memory, and the
    // steps written that a pass less is worth.
    private const int FullBody = 64, PassCost = 16;

    // The steps of straight code that reads what it needs together, before anything else: more would hold too much at once.
    private const int LongestStraight = 192;

    // The steps from what is held that make a value again where it is read, rather than hold it too.
    private const int CheapSteps = 3;

    /// <summary><paramref name="Length"/> steps from <paramref name="Start"/>, run <paramref name="Times"/> times over the steps that follow.</summary>
    internal readonly record struct Body(int Start, int Length, int Times);

    /// <summary>What a pass of a body reads from before it: one of the kinds below, for pass 0, 1, ...</summary>
    internal record Input
    {
        private protected Input()
        {
        }
    }

    /// <summary>A constant's bits (a table's first word), pass by pass.</summary>
    internal sealed record Number(int[] Bits, BlockKind Kind) : Input;

    /// <summary>The result of a step that is still in its register.</summary>
    internal sealed record Register(int Step) : Input;

    /// <summary>Element <paramref name="First"/> + pass · <paramref name="By"/> of an array.</summary>
    internal sealed record Element(Held Array, int First, int By) : Input;

    /// <summary>An operation made again from what it reads.</summary>
    internal sealed record Again(BlockOp Op, BlockKind Kind, Input[] Operands) : Input;

    /// <summary>What a pass takes from the one before: the result of its step <paramref name="Position"/>, at first <paramref name="Initial"/>.</summary>
    internal sealed record Carried(int Position, Input Initial, BlockKind Kind);

    /// <summary>
    /// One step's results in every pass of a loop (and those of its kind that straight code makes beside it), a word each in
    /// local memory; <paramref name="count"/> 0: results of straight code alone, of another kind than the loop's there.
    /// </summary>
    internal sealed class Held(int step, int by, int count, BlockKind kind)
    {
        public int Step => step;

        public int By => by;

        public BlockKind Kind => kind;

        /// <summary>Its first and last elements (0: the loop's first pass).</summary>
        public int Low = count == 0 ? int.MaxValue : 0, High = count == 0 ? int.MinValue : count - 1;

        /// <summary>The word of its first element, and the words from one element to the next.</summary>
        public int Slot, Stride = 1;

        /// <summary>The word of an element.</summary>
        public int WordOf(int element) => Slot + (element - Low) * Stride;

        /// <summary>The largest an element may be, read as unsigned, once they are written.</summary>
        public uint Most;

        // When each element is written and last read.
        internal int[] Written = [], Read = [];

        /// <summary>The element that is <paramref name="step"/>'s result, or null.</summary>
        public int? ElementOf(int step)
        {
            int e = Math.DivRem(step - Step, By, out int rest);
            return rest == 0 && e >= Low && e <= High ? e : null;
        }
    }

    private readonly GcnBlockLoops _loops;
    private readonly int[] _starts;
    private readonly List<Body> _bodies = [];
    private readonly Dictionary<(int Part, int Position, BlockKind Kind), Held> _held = [];
    private readonly List<Input?[]> _inputs = [];
    private readonly List<List<Carried>> _carried = [];
    private readonly List<int[]> _taken = [];                                   // the entry of _carried an operand reads, or -1
    private readonly HashSet<int> _registers = [];

    public IReadOnlyList<Body> Bodies => _bodies;

    /// <summary>The words of local memory a thread takes.</summary>
    public int Words { get; }

    /// <summary>The steps written: every body once.</summary>
    public int Written => _bodies.Sum(b => b.Length);

    private GcnLoopPlan(GcnBlockLoops loops, int[] tableStarts)
    {
        (_loops, _starts) = (loops, tableStarts);
        foreach (var part in loops.Parts)
        {
            Unroll(part);
        }

        for (int b = 0; b < _bodies.Count; b++)
        {
            Resolve(b);
        }

        Words = Place();
    }

    /// <summary>The plan of <paramref name="encoder"/>, whose tables start at <paramref name="tableStarts"/> (words); null when it is no encoder.</summary>
    public static GcnLoopPlan? Of(BlockProgram encoder, int[] tableStarts) => GcnBlockLoops.Of(encoder) is { } loops ? new(loops, tableStarts) : null;

    /// <summary>The steps, as <see cref="GcnBlockLoops.Steps"/>.</summary>
    public ReadOnlySpan<Step> Steps => _loops.Steps;

    /// <summary>The threads of a block whose <paramref name="localMemory"/> bytes hold each one's words, a power of two up to <paramref name="most"/>; 0: none does.</summary>
    public int Threads(int localMemory, int most)
    {
        while (most > 0 && 4L * Words * most > localMemory)
        {
            most /= 2;
        }

        return most;
    }

    /// <summary>What operand <paramref name="operand"/> of step <paramref name="position"/> of a body reads from before the body; null: from its own pass (<see cref="Own"/>) or the one before (<see cref="Taken"/>).</summary>
    public Input? InputOf(int body, int position, int operand) => _inputs[body][3 * position + operand];

    /// <summary>What a body's passes take from the pass before.</summary>
    public IReadOnlyList<Carried> CarriedInto(int body) => _carried[body];

    /// <summary>The entry of <see cref="CarriedInto"/> an operand reads, or -1.</summary>
    public int Taken(int body, int position, int operand) => _taken[body][3 * position + operand];

    /// <summary>The position in its own pass that an operand reads.</summary>
    public int Own(int body, int position, int operand) => Steps[_bodies[body].Start + position].At(operand).Step - _bodies[body].Start;

    /// <summary>Whether a body after it reads <paramref name="step"/>'s result from its register.</summary>
    public bool Leaves(int step) => _registers.Contains(step);

    /// <summary>The arrays step <paramref name="step"/>'s result goes into, with its element there.</summary>
    public IEnumerable<(Held Array, int Element)> Into(int step)
    {
        foreach (var array in _held.Values)
        {
            // Straight code beside a loop may have an operation of another kind where an element would be: another array's.
            if (array.ElementOf(step) is { } e && Steps[step].Kind == array.Kind)
            {
                yield return (array, e);
            }
        }
    }

    // A loop's passes several at a time, as many as make a full body, evenly where that can be; what is left straight after it.
    private void Unroll(Part part)
    {
        if (part.Times > 1)
        {
            int least = Math.Min(part.Times, (FullBody + part.Length - 1) / part.Length), together = least, cost = int.MaxValue;
            for (int u = least; u <= Math.Min(part.Times, 2 * least); u++)
            {
                int costs = (u + part.Times % u) * part.Length + part.Times / u * PassCost;
                (together, cost) = costs < cost ? (u, costs) : (together, cost);
            }

            int passes = part.Times / together;
            if (passes > 1)
            {
                _bodies.Add(new(part.Start, part.Length * together, passes));
                part = part with { Start = part.Start + part.Length * together * passes, Times = part.Times % together };
            }
        }

        for (int start = part.Start; start < part.End;)
        {
            var last = _bodies is [.., { Times: 1, Length: < LongestStraight } open] ? open : default;
            int steps = Math.Min(part.End - start, LongestStraight - last.Length);
            if (last.Length > 0)
            {
                _bodies[^1] = last with { Length = last.Length + steps };
            }
            else
            {
                _bodies.Add(new(start, steps, 1));
            }

            start += steps;
        }
    }

    private int BodyOf(int step)
    {
        int low = 0, high = _bodies.Count - 1;
        while (low < high)
        {
            int middle = (low + high + 1) / 2;
            (low, high) = _bodies[middle].Start <= step ? (middle, high) : (low, middle - 1);
        }

        return low;
    }

    // ---- What each body reads ----------------------------------------------------------------------------------------

    private void Resolve(int b)
    {
        var body = _bodies[b];
        var inputs = new Input?[3 * body.Length];
        var carried = new List<Carried>();
        int[] taken = new int[inputs.Length];
        taken.AsSpan().Fill(-1);
        for (int j = 0; j < body.Length; j++)
        {
            for (int o = 0; o < OperandsOf(Steps[body.Start + j].Op); o++)
            {
                Operand first = Steps[body.Start + j].At(o), second = body.Times > 1 ? Steps[body.Start + body.Length + j].At(o) : first;
                if (second.IsConstant)
                {
                    inputs[3 * j + o] = Numbers(k => Steps[body.Start + k * body.Length + j].At(o).Bits, body.Times, first.Kind);
                }
                else if (second.Step < body.Start)
                {
                    inputs[3 * j + o] = Made(first.Step, second.Step - first.Step, body.Times);
                }
                else if (body.Times > 1 && second.Step < body.Start + body.Length)
                {
                    int position = second.Step - body.Start;
                    var kind = Steps[second.Step].Kind;
                    Input initial = first.IsConstant ? new Number([first.Bits], kind) : Made(first.Step, 0, 1);
                    int which = carried.FindIndex(c => c.Position == position && SameInput(c.Initial, initial));
                    if (which < 0)
                    {
                        which = carried.Count;
                        carried.Add(new(position, initial, kind));
                    }

                    taken[3 * j + o] = which;
                }
            }
        }

        _inputs.Add(inputs);
        _carried.Add(carried);
        _taken.Add(taken);
    }

    private static bool SameInput(Input a, Input b) => (a, b) switch
    {
        (Number x, Number y) => x.Kind == y.Kind && x.Bits.AsSpan().SequenceEqual(y.Bits),
        (Again x, Again y) => x.Op == y.Op && x.Kind == y.Kind && x.Operands.Zip(y.Operands).All(o => SameInput(o.First, o.Second)),
        _ => a.Equals(b),
    };

    private static Number Numbers(Func<int, int> bits, int times, BlockKind kind)
    {
        var all = new int[times];
        for (int k = 0; k < times; k++)
        {
            all[k] = bits(k);
        }

        return new(all, kind);
    }

    /// <summary>The first words of the tables that step <paramref name="position"/> of a body reads, pass by pass.</summary>
    public Number TablesOf(int body, int position)
    {
        var b = _bodies[body];
        return Numbers(k => _starts[_loops.Steps[b.Start + k * b.Length + position].Value], b.Times, BlockKind.Int);
    }

    // The results of steps step, step + by, ... (one a pass), each made before the body; made again if that takes `cheap` operations at most.
    private Input Made(int step, int by, int times, int cheap = CheapSteps)
    {
        var body = _bodies[BodyOf(step)];
        if (by == 0 && (step - body.Start) / body.Length == body.Times - 1)
        {
            _registers.Add(step);
            return new Register(step);
        }

        int part = _loops.ArrayOf(step, step + (times - 1) * by, by);
        var loop = part < 0 ? throw new InvalidOperationException("A loop reads results no loop made.") : _loops.Parts[part];
        int position = (int)Math.Floor((step - loop.Start) / (double)loop.Length), at = step - loop.Start - position * loop.Length;
        Step result = Steps[step], ofLoop = Steps[loop.Start + at];
        if (result.Op == ofLoop.Op && result.Kind == ofLoop.Kind && Cost(part, at, cheap) <= cheap && MadeAgain(step, by, times, cheap) is { } again)
        {
            return again;
        }

        if (!_held.TryGetValue((part, at, result.Kind), out var array))
        {
            _held[(part, at, result.Kind)] = array = new(loop.Start + at, loop.Length, result.Kind == ofLoop.Kind ? loop.Times : 0, result.Kind);
        }

        int last = position + (times - 1) * by / loop.Length;
        array.Low = Math.Min(array.Low, Math.Min(position, last));
        array.High = Math.Max(array.High, Math.Max(position, last));
        return new Element(array, position, by / loop.Length);
    }

    // The operation the results have in common over what each reads, when that is one step further from pass to pass too; its
    // operands made again as well while all of them take `cheap` operations, whatever loops they are from.
    private Again? MadeAgain(int step, int by, int times, int cheap)
    {
        var first = _loops.Steps[step];
        int count = OperandsOf(first.Op);
        for (int k = 1; k < times; k++)
        {
            var now = _loops.Steps[step + k * by];
            var second = _loops.Steps[step + by];
            if (now.Op != first.Op || now.Kind != first.Kind)
            {
                return null;
            }

            for (int o = 0; o < count; o++)
            {
                Operand a = first.At(o), b = second.At(o), c = now.At(o);
                if (a.IsConstant ? !c.IsConstant || c.Bits != a.Bits : !b.IsStep || !c.IsStep || c.Step != a.Step + k * (b.Step - a.Step) || (a.Step != c.Step && _loops.ArrayOf(a.Step, c.Step, b.Step - a.Step) < 0))
                {
                    return null;
                }
            }
        }

        var operands = new Input[count];
        for (int o = 0; o < count; o++)
        {
            var a = first.At(o);
            operands[o] = a.IsConstant ? Numbers(_ => a.Bits, times, a.Kind)
                : Made(a.Step, times > 1 ? _loops.Steps[step + by].At(o).Step - a.Step : 0, times, cheap - CostOf(first.Op));
        }

        return new(first.Op, first.Kind, operands);
    }

    // The operations that make a loop's result from what other loops and straight code made, and from its results that are held
    // for others anyway; more than `most` when it takes a table's entry, a division, the block's value or something of the pass before.
    private int Cost(int part, int position, int most)
    {
        var loop = _loops.Parts[part];
        int pass = loop.Start + loop.Length;
        var step = _loops.Steps[pass + position];
        int cost = CostOf(step.Op);
        if (step.Op is BlockOp.Table or BlockOp.FloatDivide or BlockOp.Value or BlockOp.ToHalf or BlockOp.HalfToFloat)
        {
            return most + 1;
        }

        for (int o = 0; o < OperandsOf(step.Op) && cost <= most; o++)
        {
            var read = step.At(o);
            if (read.IsStep && read.Step >= loop.Start && !_held.ContainsKey((part, read.Step - pass, read.Kind)))
            {
                cost += read.Step < pass ? most + 1 : Cost(part, read.Step - pass, most - cost);
            }
        }

        return cost;
    }

    // A value's bits read as another kind take no instruction.
    private static int CostOf(BlockOp op) => op is BlockOp.AsInt or BlockOp.AsFloat ? 0 : 1;

    // ---- Local memory ------------------------------------------------------------------------------------------------

    // A moment of the kernel: a body's pass reads before it writes.
    private static int Moment(int body, int pass, bool write) => (body << 16) + 2 * pass + (write ? 1 : 0);

    // Every array's place: the first where no slot holds another's element while it holds its own. Gives the words taken.
    private int Place()
    {
        foreach (var array in _held.Values)
        {
            array.Written = new int[array.High - array.Low + 1];
            array.Read = new int[array.Written.Length];
            for (int e = array.Low; e <= array.High; e++)
            {
                int step = array.Step + e * array.By, b = BodyOf(step);
                array.Written[e - array.Low] = array.Read[e - array.Low] = Moment(b, (step - _bodies[b].Start) / _bodies[b].Length, write: true);
            }
        }

        for (int b = 0; b < _bodies.Count; b++)
        {
            var body = _bodies[b];
            foreach (var input in _inputs[b])
            {
                Reads(input, b, body.Times);
            }

            foreach (var carried in _carried[b])
            {
                Reads(carried.Initial, b, 1);
            }
        }

        // Results of one loop that live as long go side by side, a pass's together: they take the place of what the pass read.
        var placed = new List<(int Slot, int[] Written, int[] Read)>();
        int words = 0;
        foreach (var together in _held.GroupBy(h => (h.Key.Part, h.Value.Low, h.Value.High, Last: h.Value.Read.Max() >> 16))
            .Select(g => g.Select(h => h.Value).OrderBy(a => a.Step).ToArray()).OrderBy(g => g[0].Written.Min()).ThenByDescending(g => g.Length * g[0].Written.Length))
        {
            int count = together.Length, length = count * together[0].Written.Length;
            int[] written = new int[length], read = new int[length];
            for (int i = 0; i < length; i++)
            {
                (written[i], read[i]) = (together[i % count].Written[i / count], together[i % count].Read[i / count]);
            }

            int slot = placed.SelectMany(p => (int[])[p.Slot, p.Slot + p.Written.Length]).Append(0).Distinct().Order().First(at => placed.All(p => Apart(p, (at, written, read))));
            for (int i = 0; i < count; i++)
            {
                (together[i].Slot, together[i].Stride) = (slot + i, count);
            }

            placed.Add((slot, written, read));
            words = Math.Max(words, slot + length);
        }

        return words;

        static void Reads(Input? input, int body, int times)
        {
            if (input is Again again)
            {
                foreach (var operand in again.Operands)
                {
                    Reads(operand, body, times);
                }
            }
            else if (input is Element(var array, int first, int by))
            {
                for (int k = 0; k < times; k++)
                {
                    ref int last = ref array.Read[first + k * by - array.Low];
                    last = Math.Max(last, Moment(body, k, write: false));
                }
            }
        }

        static bool Apart((int Slot, int[] Written, int[] Read) a, (int Slot, int[] Written, int[] Read) b)
        {
            int from = Math.Max(a.Slot, b.Slot), to = Math.Min(a.Slot + a.Written.Length, b.Slot + b.Written.Length);
            for (int s = from; s < to; s++)
            {
                if (a.Written[s - a.Slot] <= b.Read[s - b.Slot] && b.Written[s - b.Slot] <= a.Read[s - a.Slot])
                {
                    return false;
                }
            }

            return true;
        }
    }
}
