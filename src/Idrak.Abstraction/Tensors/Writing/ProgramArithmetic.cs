// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction;

// One block's numbers as the operations of a program being written (BlockProgram): the general writer's steps run once over
// these give the program devices write the type with. A number known now is kept as it is and worked out here, in the same
// float32 arithmetic, so only what follows from the block's values becomes an operation.
internal readonly struct ProgramReal : IWriterReal<ProgramReal, ProgramWhole>
{
    private readonly BlockValue _value;                                        // no builder: the number is `_known`
    private readonly float _known;

    private ProgramReal(float known) => _known = known;

    public ProgramReal(BlockValue value)
    {
        if (value.Builder.Known(value) is { } bits)
        {
            _known = BitConverter.Int32BitsToSingle(bits);
        }
        else
        {
            _value = value;
        }
    }

    internal BlockBuilder? Builder => _value.Builder;

    internal BlockValue In(BlockBuilder builder) => _value.Builder is null ? builder.Float(_known) : _value;

    public static ProgramReal Of(float value) => new(value);

    public static ProgramReal operator +(ProgramReal a, ProgramReal b) =>
        (a.Builder ?? b.Builder) is { } to ? new(a.In(to) + b.In(to)) : new(a._known + b._known);

    // x - 0 is x, -0 too.
    public static ProgramReal operator -(ProgramReal a, ProgramReal b) =>
        (a.Builder ?? b.Builder) is not { } to ? new(a._known - b._known) : b.Builder is null && BitConverter.SingleToInt32Bits(b._known) == 0 ? a : new(a.In(to) - b.In(to));

    public static ProgramReal operator *(ProgramReal a, ProgramReal b) =>
        (a.Builder ?? b.Builder) is not { } to ? new(a._known * b._known) : b.IsOne ? a : a.IsOne ? b : new(a.In(to) * b.In(to));

    public static ProgramReal operator /(ProgramReal a, ProgramReal b) =>
        (a.Builder ?? b.Builder) is not { } to ? new(a._known / b._known) : b.IsOne ? a : new(a.In(to) / b.In(to));

    public static ProgramWhole operator <(ProgramReal a, ProgramReal b) =>
        (a.Builder ?? b.Builder) is { } to ? new(a.In(to) < b.In(to)) : ProgramWhole.Mask(a._known < b._known);

    public static ProgramWhole operator >(ProgramReal a, ProgramReal b) => b < a;

    public static ProgramReal Min(ProgramReal a, ProgramReal b) => Pick(a < b, a, b);

    public static ProgramReal Max(ProgramReal a, ProgramReal b) => Pick(b < a, a, b);

    public static ProgramReal Abs(ProgramReal a) => a.Builder is null ? new(MathF.Abs(a._known)) : new(a._value.Abs());

    public static ProgramWhole IsZero(ProgramReal a) => a.Builder is null ? ProgramWhole.Mask(a._known == 0) : new((a._value.AsInt() & int.MaxValue).Is(0));

    public static ProgramReal Round(ProgramReal a) => a.Builder is null ? new(MathF.Round(a._known)) : new(a._value.Round().ToFloat());

    public static ProgramWhole ToWhole(ProgramReal a) => a.Builder is null ? ProgramWhole.Of((int)MathF.Round(a._known)) : new(a._value.Round());

    public static ProgramWhole Bits(ProgramReal a) => a.Builder is null ? ProgramWhole.Of(BitConverter.SingleToInt32Bits(a._known)) : new(a._value.AsInt());

    public static ProgramReal Pick(ProgramWhole mask, ProgramReal a, ProgramReal b) =>
        mask.Holds is { } known ? known ? a : b : new(mask.Builder!.Select(mask.In(mask.Builder), a.In(mask.Builder), b.In(mask.Builder)));

    public static ProgramReal At(WriterTable table, ProgramWhole index, int from = 0) => index.Builder is { } builder
        ? new(builder.Table(table.Block, index.In(builder) + from)) : new(BitConverter.Int32BitsToSingle(table.Block.Words[index.Number + from]));

    public static ProgramReal AtEight(WriterTable table, ProgramWhole index) => At(table, index & ProgramWhole.Of(7));

    public static ProgramReal AtSixteen(WriterTable table, ProgramWhole index) => At(table, index & ProgramWhole.Of(15));

    private bool IsOne => Builder is null && _known == 1;
}

internal readonly struct ProgramWhole : IWriterWhole<ProgramReal, ProgramWhole>
{
    private readonly BlockValue _value;                                        // no builder: the number, or the mask, is `_known`
    private readonly int _known;
    private readonly bool _mask;

    private ProgramWhole(int known, bool mask) => (_known, _mask) = (known, mask);

    public ProgramWhole(BlockValue value)
    {
        _mask = value.Kind == BlockKind.Bool;
        if (value.Builder.Known(value) is { } bits)
        {
            _known = bits;
        }
        else
        {
            _value = value;
        }
    }

    internal BlockBuilder? Builder => _value.Builder;

    // What a mask known now says; null for one that follows from the block's values.
    internal bool? Holds => Builder is null ? _known != 0 : null;

    internal int Number => _known;

    internal BlockValue In(BlockBuilder builder) => _value.Builder is not null ? _value : _mask ? builder.Int(0).Is(_known != 0 ? 0 : 1) : builder.Int(_known);

    // A mask as 1 or 0: devices select numbers, so a mask picked by another goes through one.
    private BlockValue Flag(BlockBuilder builder) => _value.Builder is null ? builder.Int(_known) : builder.Select(_value, builder.Int(1), builder.Int(0));

    internal static ProgramWhole Mask(bool holds) => new(holds ? 1 : 0, mask: true);

    public static ProgramWhole Of(int value) => new(value, mask: false);

    public static ProgramWhole Always => Mask(true);

    public static ProgramWhole Never => Mask(false);

    public static ProgramWhole operator +(ProgramWhole a, ProgramWhole b) => (a.Builder ?? b.Builder) is { } to ? new(a.In(to) + b.In(to)) : Of(a._known + b._known);

    public static ProgramWhole operator -(ProgramWhole a, ProgramWhole b) => (a.Builder ?? b.Builder) is { } to ? new(a.In(to) - b.In(to)) : Of(a._known - b._known);

    public static ProgramWhole operator *(ProgramWhole a, ProgramWhole b) => (a.Builder ?? b.Builder) is { } to ? new(a.In(to) * b.In(to)) : Of(a._known * b._known);

    public static ProgramWhole operator &(ProgramWhole a, ProgramWhole b) =>
        a._mask ? Pick(a, b, Never) : (a.Builder ?? b.Builder) is { } to ? new(a.In(to) & b.In(to)) : Of(a._known & b._known);

    public static ProgramWhole operator |(ProgramWhole a, ProgramWhole b) =>
        a._mask ? Pick(a, Always, b) : (a.Builder ?? b.Builder) is { } to ? new(a.In(to) | b.In(to)) : Of(a._known | b._known);

    public static ProgramWhole operator ^(ProgramWhole a, ProgramWhole b) => (a.Builder ?? b.Builder) is { } to ? new(a.In(to) ^ b.In(to)) : Of(a._known ^ b._known);

    public static ProgramWhole operator <<(ProgramWhole a, int bits) => a.Builder is null ? Of(a._known << bits) : new(a._value << bits);

    public static ProgramWhole operator >>(ProgramWhole a, int bits) => a.Builder is null ? Of(a._known >>> bits) : new(a._value >> bits);

    public static ProgramWhole operator ~(ProgramWhole mask) => Pick(mask, Never, Always);

    public static ProgramWhole Is(ProgramWhole a, ProgramWhole b) => (a.Builder ?? b.Builder) is { } to ? new(a.In(to).Is(b.In(to))) : Mask(a._known == b._known);

    public static ProgramWhole Below(ProgramWhole a, ProgramWhole b) => (a.Builder ?? b.Builder) is { } to ? new(a.In(to) < b.In(to)) : Mask(a._known < b._known);

    public static ProgramWhole Pick(ProgramWhole mask, ProgramWhole a, ProgramWhole b)
    {
        if (mask.Holds is { } known)
        {
            return known ? a : b;
        }

        var builder = mask.Builder!;
        return a._mask ? new(builder.Select(mask._value, a.Flag(builder), b.Flag(builder)).Is(1)) : new(builder.Select(mask._value, a.In(builder), b.In(builder)));
    }

    public static ProgramReal ToReal(ProgramWhole a) => a.Builder is null ? ProgramReal.Of(a._known) : new(a._value.ToFloat());

    public static ProgramReal AsReal(ProgramWhole a) => a.Builder is null ? ProgramReal.Of(BitConverter.Int32BitsToSingle(a._known)) : new(a._value.AsFloat());

    public static ProgramWhole At(WriterTable table, ProgramWhole index, int from = 0) =>
        index.Builder is { } builder ? new(builder.Table(table.Block, index._value + from)) : Of(table.Block.Words[index._known + from]);

    public static bool Any(ProgramWhole mask) => mask.Holds ?? true;
}
