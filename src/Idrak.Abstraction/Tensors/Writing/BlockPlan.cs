// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;

namespace Idrak.Abstraction;

// How hard a scale is searched for. Scales: tried over the whole range. Finer: tried between the best one's neighbours.
// Again: times the codes are chosen again at the fitted scale. Places: where the levels start for a scale with an offset.
// Rounds: times the shared numbers are fitted and rounded again. Near: neighbours of each multiplier tried.
internal readonly record struct WriterSearch(int Scales, int Finer, int Again, int Places, int Rounds, int Near)
{
    // From here on more effort does no more.
    private const int MostEffort = 8;

    public static WriterSearch Of(int effort) => effort switch
    {
        <= 0 => new(1, 0, 0, 1, 0, 0),
        1 => new(12, 4, 1, 3, 1, 1),
        2 => new(24, 8, 2, 3, 2, 2),
        _ => new(16 << Math.Min(effort, MostEffort), 4 << Math.Min(effort, MostEffort), 3, 5, 3, 4),
    };

    // A single first guess for a scale, with no search after it.
    public bool IsGuess => Scales <= 1;
}

// One group of a block's values as the writer takes it.
internal readonly record struct GroupPlan(int First, int Count, CodePlan Codes, NumberField Scale, int ScaleRow, NumberField Offset, int OffsetRow);

// Everything the general writer needs to know of a type, from its structure: made once and shared by every thread.
internal sealed class BlockPlan
{
    // Bits From.. (Mask of them, or -1 for a whole pattern) of row Row, to bit To of a word.
    public readonly record struct Move(int Word, int Row, int From, int Mask, int To);

    private BlockPlan(BlockStructure structure, IBlockCodes? step, BlockPlan? single, int joined)
    {
        (Values, Bytes, Tie, Single, Joined) = (structure.Values, structure.Bytes, structure.Tie, single, joined);
        bool multipliers = structure.Groups.Any(g => g.Scale.Any), steps = structure.Groups.Any(g => g.Offset.Any);

        // Groups with no numbers of their own are one group.
        var groups = !multipliers && !steps && structure.Groups.All(g => g.Variants == 1)
            ? [new CodeGroup { Positions = [.. structure.Groups.SelectMany(g => g.Positions)], Scopes = [.. structure.Groups.SelectMany(g => g.Scopes)] }] : structure.Groups;
        var rows = new PatternRows();
        var parts = new CodeParts();
        var fields = new Dictionary<int, List<NumberField>>();
        var order = new List<int>();
        Groups = new GroupPlan[groups.Length];
        for (int g = 0; g < groups.Length; g++)
        {
            var codes = step is null ? CodePlan.Of(groups[g], rows, parts) : ChosenPlan.Of(groups[g], step, rows, parts);
            Groups[g] = new(order.Count, codes.Size, codes, FieldOf(groups[g].Scale), rows.Add(groups[g].Scale.Bits), FieldOf(groups[g].Offset), rows.Add(groups[g].Offset.Bits));
            order.AddRange(codes.Order);
        }

        Order = [.. order];
        InOrder = true;
        for (int i = 0; i < Order.Length; i++)
        {
            InOrder &= Order[i] == i;
        }

        (Scale, ScaleRow) = (FieldOf(structure.Scale), rows.Add(structure.Scale.Bits));
        (Offset, OffsetRow) = (FieldOf(structure.Offset), rows.Add(structure.Offset.Bits));
        (Rows, Words, Moves) = (rows.Count, (structure.Bytes + 3) / 4, MovesOf(rows));
        WordMoves = new int[Words + 1];
        for (int word = 0, at = 0; word < Words; word++)
        {
            while (at < Moves.Length && Moves[at].Word == word)
            {
                at++;
            }

            WordMoves[word + 1] = at;
        }

        var first = Groups[0];
        (HasScale, HasOffset, HasMultipliers, HasSteps) = (Scale.Any, Offset.Any, first.Scale.Any, first.Offset.Any);

        // A scale is negative by its multiplier (each group picks) or by the block's scale alone (one choice for all).
        Negative = HasScale ? HasMultipliers && first.Scale.Negative || Groups.Length == 1 && Scale.Negative : first.Scale.Negative;
        OnlyBlockSign = !Negative && HasScale && Scale.Negative && !IsMoved && Groups.Any(g => Math.Min(-g.Codes.Low, g.Codes.High) < 0.999f * g.Codes.Top);
        Multipliers = HasScale && HasMultipliers ? CodePlan.OfMultipliers(first.Scale.Along!, Groups.Length) : null;
        Steps = HasOffset && HasSteps ? CodePlan.OfMultipliers(first.Offset.Along!, Groups.Length) : null;

        NumberField FieldOf(NumberSet numbers)
        {
            var alike = CollectionsMarshal.GetValueRefOrAddDefault(fields, BookComparer.HashOf(numbers.Values), out _) ??= [];
            var field = alike.Find(f => f.SameAs(numbers));
            if (field is null)
            {
                alike.Add(field = new NumberField(numbers));
            }

            return field;
        }
    }

    public int Values { get; }

    public int Bytes { get; }

    // How many of the type's blocks are written as one of these, and the plan of one alone for those left over.
    public int Joined { get; }

    public BlockPlan? Single { get; }

    public GroupPlan[] Groups { get; }

    // The block's values as the groups take them, and whether that is their own order.
    public int[] Order { get; }

    public bool InOrder { get; }

    public NumberField Scale { get; }

    public int ScaleRow { get; }

    public NumberField Offset { get; }

    public int OffsetRow { get; }

    public OffsetTie Tie { get; }

    // Rows of patterns, and the 32-bit words of the block they are moved to: word w takes Moves[WordMoves[w]..WordMoves[w + 1]].
    public int Rows { get; }

    public int Words { get; }

    public Move[] Moves { get; }

    public int[] WordMoves { get; }

    // The numbers a block has: a scale and an offset of its own, a multiplier and an offset for each group.
    public bool HasScale { get; }

    public bool HasOffset { get; }

    public bool HasMultipliers { get; }

    public bool HasSteps { get; }

    public bool IsScaled => HasScale || HasMultipliers;

    public bool IsMoved => HasOffset || HasSteps;

    // Whether a group's scale may be negative by itself; whether only the block's sign turns levels that are longer on one side.
    public bool Negative { get; }

    public bool OnlyBlockSign { get; }

    // The groups' multipliers, and their offsets' steps, as codes whose scale is the block's own number.
    public CodePlan? Multipliers { get; }

    public CodePlan? Steps { get; }

    // One group with one number of each kind: nothing is shared.
    public bool IsAlone => Groups.Length == 1 && !(HasScale && HasMultipliers) && !(HasOffset && HasSteps);

    /// <summary>
    /// The plan of a structure, its codes chosen by <paramref name="step"/> where one is given: of several blocks as one where
    /// nothing holds a block's values together.
    /// </summary>
    public static BlockPlan Of(BlockStructure structure, IBlockCodes? step = null) =>
        structure.Joined(out int blocks) is { } joined && blocks > 1 ? new(joined, step, new(structure, step, null, 1), blocks) : new(structure, step, null, 1);

    /// <summary>Why blocks made this way cannot be written, or null when they can.</summary>
    public static string? Refusal(BlockStructure structure)
    {
        var first = structure.Groups[0];
        bool several = structure.Groups.Length > 1, moved = structure.Offset.Any || structure.Groups.Any(g => g.Offset.Any);
        if (structure.Tie != OffsetTie.None && structure.Offset.Any && (several || first.Offset.Any))
        {
            return "its offset is a product of three stored numbers";
        }

        if (structure.Tie == OffsetTie.Block && first.Scale.Any && !structure.Scale.Any)
        {
            return "its offsets follow a scale the block does not have";
        }

        if (structure.Scale.Any && first.Scale.Any && first.Scale.Values.Length is 0 or > NumberField.MostAlong
            || structure.Offset.Any && first.Offset.Any && first.Offset.Values.Length is 0 or > NumberField.MostAlong)
        {
            return $"its groups multiply the block's number by one of more than {NumberField.MostAlong} numbers each";
        }

        foreach (var group in structure.Groups.Where(g => !CodePlan.IsPlain(g)))
        {
            if (moved && group.Scopes.Any(s => s.Signs != SignForm.None))
            {
                return "its values' signs are stored apart from their levels and it has an offset too";
            }

            int widest = group.Scopes.SelectMany(s => s.Units).Max(u => u.Positions.Length);
            if (widest > EntryTable.MostValues)
            {
                return $"one code of it decides {widest} values together";
            }
        }

        return null;
    }

    private static Move[] MovesOf(PatternRows rows)
    {
        var stored = new int[rows.Count][];
        foreach (var (row, bits) in rows.Stored)
        {
            stored[row] = bits;
        }

        var moves = new List<Move>();
        for (int row = 0; row < stored.Length; row++)
        {
            int[] bits = stored[row] ?? [];
            for (int i = 0; i < bits.Length;)
            {
                int next = i + 1;
                while (next < bits.Length && bits[next] == bits[next - 1] + 1 && bits[next] >> 5 == bits[i] >> 5)
                {
                    next++;
                }

                moves.Add(new(bits[i] >> 5, row, i, i == 0 && next == bits.Length ? -1 : (int)((1L << (next - i)) - 1), bits[i] & 31));
                i = next;
            }
        }

        // By word, those of a word as they are: by row.
        var keys = new ulong[moves.Count];
        for (int k = 0; k < keys.Length; k++)
        {
            keys[k] = (ulong)moves[k].Word << 32 | (uint)k;
        }

        Array.Sort(keys);
        return Array.ConvertAll(keys, key => moves[(int)(uint)key]);
    }
}
