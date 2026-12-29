// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Idrak.Gpu.Hip;

/// <summary>
/// An encoder's program as the loops it was written out from. A program has no loops: one that takes a block's 256 values
/// through nine steps is nine bodies of a few operations written 256 times, longer than an instruction cache and slow to
/// assemble. Here its operations are taken in order as <see cref="Parts"/>, each a body and how often it follows itself:
/// the same operations, whose operands are in every pass the same value, the one a fixed distance back in the pass or in the
/// pass before, the next element of an earlier loop's results, or a whole number that grows by the same step. The words the
/// block is stored as are written where they are made, an operation of their own (<see cref="Store"/>).
/// </summary>
internal sealed class GcnBlockLoops
{
    /// <summary>The operation storing <see cref="Step.A"/> as word <see cref="Step.Value"/> of the block.</summary>
    public const BlockOp Store = (BlockOp)255;

    /// <summary>The same for the last word of a block that ends within it: only its first bytes are the block's.</summary>
    public const BlockOp StoreEnd = (BlockOp)254;

    // The operations of the longest body looked for, and the operations a loop must save.
    private const int MostPeriod = 1024, LeastSaved = 16;

    // How often a number may change from pass to pass where it does not grow evenly (each change is a comparison a pass).
    private const int MostChanges = 3;

    // How many steps further on a loop that saves more is looked for before one is taken: a few operations that happen to
    // repeat must not cut a longer loop starting among them.
    private const int LookAhead = 96;

    /// <summary>An operation that is no constant: its operands by <see cref="Operand"/>.</summary>
    [StructLayout(LayoutKind.Auto)]
    public readonly record struct Step(BlockOp Op, BlockKind Kind, Operand A, Operand B, Operand C, int Value)
    {
        public Operand At(int i) => i switch { 0 => A, 1 => B, _ => C };
    }

    /// <summary>What an operation reads: a step before it, by number (0 and up), a constant's bits, or nothing.</summary>
    [StructLayout(LayoutKind.Auto)]
    public readonly record struct Operand(int Step, int Bits, BlockKind Kind)
    {
        public const int Constant = -1, Nothing = -2;

        public bool IsStep => Step >= 0;

        public bool IsConstant => Step == Constant;
    }

    /// <summary><paramref name="Length"/> steps from <paramref name="Start"/>, written <paramref name="Times"/> times one after another.</summary>
    [StructLayout(LayoutKind.Auto)]
    public readonly record struct Part(int Start, int Length, int Times)
    {
        public int End => Start + Length * Times;
    }

    /// <summary>The program's operations in order, constants apart, each stored word after the operation that makes it.</summary>
    public Step[] Steps { get; }

    /// <summary>The steps' parts, in order: every step is in one.</summary>
    public IReadOnlyList<Part> Parts { get; }

    // The part each step is in, and each step's operation and kind as one number.
    private readonly int[] _partOf;
    private readonly ushort[] _codes;
    private readonly List<Part> _parts = [];

    // For each length, the last start two steps found that far apart rule out, whatever comes between; and the one Follows found.
    private readonly int[] _ruledOut = new int[MostPeriod + 1];
    private int _until;

    private GcnBlockLoops(Step[] steps)
    {
        (Steps, Parts, _partOf, _codes) = (steps, _parts, new int[steps.Length], new ushort[steps.Length]);
        for (int i = 0; i < steps.Length; i++)
        {
            _codes[i] = (ushort)((int)steps[i].Op << 2 | (int)steps[i].Kind);
        }

        _ruledOut.AsSpan().Fill(-1);
        int straight = 0;
        for (int at = 0; at < steps.Length;)
        {
            var best = Longest(at, LeastSaved - 1, int.MaxValue);
            if (best.Times < 2)
            {
                at++;
                continue;
            }

            for (int next = at + 1; next < Math.Min(best.End, at + LookAhead); next++)
            {
                var later = Longest(next, Saved(best) + Math.Max(LeastSaved, best.Length), best.Length);
                best = later.Times < 2 ? best : later;
            }

            at = best.Start;

            Add(new(straight, at - straight, 1));
            Add(best);
            straight = at = best.End;
        }

        Add(new(straight, steps.Length - straight, 1));
    }

    private static int Saved(Part part) => part.Length * (part.Times - 1);

    private void Add(Part part)
    {
        if (part.Length > 0)
        {
            _partOf.AsSpan(part.Start..part.End).Fill(_parts.Count);
            _parts.Add(part);
            _ruledOut.AsSpan().Fill(-1);                                        // a loop more: its results may be an array's
        }
    }

    /// <summary>The loops of <paramref name="encoder"/>'s program; null when it is no encoder's, which reads a block's bytes.</summary>
    public static GcnBlockLoops? Of(BlockProgram encoder)
    {
        var program = encoder.Instructions;
        var words = new List<int>[program.Length];
        for (int w = 0; w < encoder.Outputs.Length; w++)
        {
            (words[encoder.Outputs[w]] ??= []).Add(w);
        }

        var steps = new List<Step>(program.Length);
        var place = new Operand[program.Length];
        for (int i = 0; i < program.Length; i++)
        {
            var x = program[i];
            if (x.Op is BlockOp.Load or BlockOp.Index)
            {
                return null;
            }

            place[i] = x.Op == BlockOp.Constant ? new(Operand.Constant, x.Value, x.Kind) : new(steps.Count, 0, x.Kind);
            if (x.Op != BlockOp.Constant)
            {
                int operands = OperandsOf(x.Op);
                steps.Add(new(x.Op, x.Kind, Read(0, x.A), Read(1, x.B), Read(2, x.C), x.Op == BlockOp.Value ? program[x.A].Value : x.Value));
                Operand Read(int at, int id) => at < operands ? place[id] : new(Operand.Nothing, 0, default);
            }

            foreach (int w in words[i] ?? [])
            {
                bool end = w == encoder.Lanes - 1 && encoder.BlockBytes % 4 != 0;
                steps.Add(new(end ? StoreEnd : Store, BlockKind.Int, place[i], new(Operand.Nothing, 0, default), new(Operand.Nothing, 0, default), w));
            }
        }

        return new([.. steps]);
    }

    /// <summary>The operands an operation takes.</summary>
    public static int OperandsOf(BlockOp op) => op switch
    {
        BlockOp.Value => 0,
        BlockOp.Table or BlockOp.ToFloat or BlockOp.ToInt or BlockOp.AsFloat or BlockOp.AsInt or BlockOp.HalfToFloat or BlockOp.ToHalf or Store or StoreEnd => 1,
        BlockOp.Select => 3,
        _ => 2,
    };

    // The body that, from step `at`, saves the most operations by following itself, more than `saved` of them; none of `known`
    // steps, whose passes are known to end within one of where a loop found just before `at` does.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private Part Longest(int at, int saved, int known)
    {
        ReadOnlySpan<ushort> codes = _codes;
        int most = Math.Min(MostPeriod, (codes.Length - at) / 2);
        var best = new Part(at, 0, 1);
        var run = new Part(at, 1, 1);                                           // the last body found to follow itself, whatever it saves
        for (int length = 1; length <= most; length++)
        {
            if (codes[at + length] != codes[at] || at <= _ruledOut[length] || codes.Length - at - length <= saved || !SameOperations(at, at + length, length))
            {
                continue;
            }

            if (length % known == 0 || (length % run.Length == 0 && at + 2 * length <= run.End && run.Times > 1))
            {
                continue;                                                       // several of that body's passes as one
            }

            int times = Times(at, length);
            if (times == 1)
            {
                _ruledOut[length] = _until;
                continue;
            }

            run = new(at, length, times);
            if (length * (times - 1) > saved)
            {
                (best, saved) = (new(at, length, times), length * (times - 1));
            }
        }

        return best;
    }

    private bool SameOperations(int a, int b, int length) => _codes.AsSpan(a, length).SequenceEqual(_codes.AsSpan(b, length));

    // How often the `length` steps from `start` follow themselves with their operands as a loop's are (once: _until is set).
    private int Times(int start, int length)
    {
        int times = 1;
        _until = start;
        while (start + (times + 1) * length <= Steps.Length && SameOperations(start, start + times * length, length))
        {
            for (int i = 0; i < length; i++)
            {
                if (!Follows(start, length, i, times))
                {
                    return times;
                }
            }

            times++;
        }

        return times;
    }

    // Whether step i of pass k reads what passes 0 and 1 say it does (k 1: whether what those two read can be a loop's).
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private bool Follows(int start, int length, int i, int k)
    {
        ref readonly Step first = ref Steps[start + i], second = ref Steps[start + length + i], now = ref Steps[start + k * length + i];
        if (first.Op is BlockOp.Value or Store && now.Value != first.Value + k * (second.Value - first.Value))
        {
            return false;
        }

        if (first.Op == BlockOp.Table && !Counts(start + i, -1, length, k))
        {
            return false;
        }

        int operands = OperandsOf(first.Op);
        for (int o = 0; o < operands; o++)
        {
            Operand a = first.At(o), b = second.At(o), c = now.At(o);
            if (a.IsConstant && b.IsConstant)
            {
                if (!c.IsConstant || !Counts(start + i, o, length, k))
                {
                    return false;
                }

                continue;
            }

            if (!b.IsStep || !c.IsStep)
            {
                _until = start + i;
                return false;
            }

            if (b.Step >= start)
            {
                // Of its own pass, or of the one before (what pass 0 reads there is the loop's first value).
                bool own = b.Step >= start + length;
                if (own ? a.Step != b.Step - length : a.Step >= start)
                {
                    _until = Math.Min(start + i, own ? b.Step - length : a.Step);
                    return false;
                }

                if (c.Step != b.Step + (k - 1) * length)
                {
                    return false;
                }

                continue;
            }

            if (a.Step >= start)
            {
                _until = Math.Min(start + i, a.Step);                           // pass 0 reads its own result, pass 1 one from before the loop
                return false;
            }

            if (!a.IsStep || c.Step != a.Step + k * (b.Step - a.Step) || c.Step < 0 || c.Step >= start || (a.Step != b.Step && ArrayOf(a.Step, c.Step, b.Step - a.Step) < 0))
            {
                _until = start + i;
                return false;
            }
        }

        return true;
    }

    // Whether the numbers of passes 0 to `last` (operand `o` of the steps from `step`, `length` apart; -1: their tables) grow
    // by one step a pass, or change a few times at most.
    private bool Counts(int step, int o, int length, int last)
    {
        int first = Number(0), before = Number(1), by = before - first;
        if (Number(last) == first + last * by)
        {
            return true;
        }

        int changes = by == 0 ? 0 : 1;
        for (int pass = 2; pass <= last && changes <= MostChanges; pass++)
        {
            int now = Number(pass);
            changes += now == before ? 0 : 1;
            before = now;
        }

        return changes <= MostChanges;

        int Number(int pass)
        {
            ref readonly Step x = ref Steps[step + pass * length];
            return o < 0 ? x.Value : x.At(o).Bits;
        }
    }

    /// <summary>
    /// The loop that steps <paramref name="a"/>, <paramref name="a"/> + <paramref name="by"/>, ... <paramref name="b"/> are one
    /// operation of, in as many passes; -1 when none. Results where a pass before the loop's first, or after its last, would
    /// have them count as its own when they are straight code's: a loop found an operation late ends a pass early, and the last
    /// pass's results follow it.
    /// </summary>
    public int ArrayOf(int a, int b, int by)
    {
        (int low, int high) = (Math.Min(a, b), Math.Max(a, b));
        int from = PartOf(low), to = PartOf(high), loop = -1;
        for (int p = from; p <= to; p++)
        {
            // Its elements between the two, if it has any there.
            if (p < _parts.Count && _parts[p].Times > 1)
            {
                if (loop >= 0)
                {
                    return -1;
                }

                loop = p;
            }
        }

        // Straight code's results alone: beside a loop they may continue.
        for (int p = Math.Max(0, from - 1); loop < 0 && p <= to + 1 && p < _parts.Count; p++)
        {
            loop = _parts[p].Times > 1 && by % _parts[p].Length == 0 ? p : -1;
        }

        return loop >= 0 && by % _parts[loop].Length == 0 ? loop : -1;
    }

    private int PartOf(int step) => _parts.Count == 0 || step >= _parts[^1].End ? _parts.Count : _partOf[step];
}
