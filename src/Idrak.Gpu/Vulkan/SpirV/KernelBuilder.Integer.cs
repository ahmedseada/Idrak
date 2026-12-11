// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The integer, bit-field, dot-product, half-pair, subgroup and rounding-mode operations the described lanes are written
// with (VulkanKernels.Described.cs and the lanes after it): constants and conversions of every width, fields of a stored
// word by bit-field extracts, 4×8-bit packed dot products (SPV_KHR_integer_dot_product: Vulkan 1.3's core, or its
// extension), float16 pairs in a word (GLSL.std.450's Pack/UnpackHalf2x16: every device), subgroup sums, maxima,
// broadcasts and shuffles of any 32-bit value, and round-to-nearest-even float conversions (SPV_KHR_float_controls). Each
// operation declares the capability it needs; a kernel that uses one is generated only where the device's feature is
// enabled (VulkanBackend.Features.cs).
internal sealed partial class KernelBuilder
{
    // SPIR-V capabilities and the GLSL.std.450 numbers used here.
    private const uint CapabilityGroupNonUniformArithmetic = 63, CapabilityGroupNonUniformBallot = 64, CapabilityGroupNonUniformShuffle = 65,
        CapabilityGroupNonUniformClustered = 67, CapabilityDotProductInput4x8BitPacked = 6018, CapabilityDotProduct = 6019,
        CapabilityRoundingModeRte = 4467, ExecutionModeRoundingModeRte = 4462;

    /// <summary>A constant of <paramref name="kind"/> with the integer value <paramref name="value"/> (a float kind: that number).</summary>
    public Val Constant(ScalarKind kind, long value) => kind switch
    {
        ScalarKind.Int => Int((int)value),
        ScalarKind.UInt => UInt((uint)value),
        ScalarKind.Float => Float(value),
        ScalarKind.Bool => Bool(value != 0),
        ScalarKind.Half => new(this, _m.ConstantWide(TypeOf(kind), BitConverter.HalfToUInt16Bits((Half)value), 16), kind),
        ScalarKind.Double => new(this, _m.ConstantWide(TypeOf(kind), BitConverter.DoubleToUInt64Bits(value), 64), kind),
        ScalarKind.SByte => new(this, _m.ConstantWide(TypeOf(kind), (ulong)(uint)(int)(sbyte)value, 8), kind),
        ScalarKind.Short => new(this, _m.ConstantWide(TypeOf(kind), (ulong)(uint)(int)(short)value, 16), kind),
        ScalarKind.Byte => new(this, _m.ConstantWide(TypeOf(kind), (byte)value, 8), kind),
        ScalarKind.UShort => new(this, _m.ConstantWide(TypeOf(kind), (ushort)value, 16), kind),
        _ => new(this, _m.ConstantWide(TypeOf(kind), (ulong)value, 64), kind),
    };

    /// <summary>A constant of float kind <paramref name="kind"/> with the number <paramref name="value"/> (rounded to the kind).</summary>
    public Val Constant(ScalarKind kind, double value) => kind switch
    {
        ScalarKind.Float => Float((float)value),
        ScalarKind.Half => new(this, _m.ConstantWide(TypeOf(kind), BitConverter.HalfToUInt16Bits((Half)value), 16), kind),
        ScalarKind.Double => new(this, _m.ConstantWide(TypeOf(kind), BitConverter.DoubleToUInt64Bits(value), 64), kind),
        _ => throw new InvalidOperationException($"SPIR-V kernel: a number constant of {kind}."),
    };

    /// <summary>
    /// <paramref name="value"/> converted to <paramref name="kind"/>: integers to integers keep the value (sign-extended
    /// from a signed source, zero-extended from an unsigned one; a narrower kind keeps the low bits), integers to floats
    /// and floats to floats round to nearest even (as the driver's conversions do), floats to integers truncate.
    /// </summary>
    public Val Convert(Val value, ScalarKind kind)
    {
        var from = value.Kind;
        if (from == kind)
        {
            return value;
        }

        if (from == ScalarKind.Bool || kind == ScalarKind.Bool)
        {
            throw new InvalidOperationException("SPIR-V kernel: a boolean is not converted (select instead).");
        }

        if (IsFloat(kind))
        {
            return Op(IsFloat(from) ? SpirvOp.FConvert : IsUnsigned(from) ? SpirvOp.ConvertUToF : SpirvOp.ConvertSToF, kind, value);
        }

        if (IsFloat(from))
        {
            return Op(IsUnsigned(kind) ? SpirvOp.ConvertFToU : SpirvOp.ConvertFToS, kind, value);
        }

        if (BitsOf(from) == BitsOf(kind))
        {
            return Op(SpirvOp.Bitcast, kind, value);                       // the same bits, the other signedness
        }

        if (IsSigned(from))
        {
            return Op(SpirvOp.SConvert, kind, value);                      // its result may be either signedness
        }

        // OpUConvert's result is unsigned: the unsigned kind of the width, then the bits as the kind asked for.
        var unsigned = BitsOf(kind) switch { 8 => ScalarKind.Byte, 16 => ScalarKind.UShort, 64 => ScalarKind.ULong, _ => ScalarKind.UInt };
        var widened = Op(SpirvOp.UConvert, unsigned, value);
        return unsigned == kind ? widened : Op(SpirvOp.Bitcast, kind, widened);
    }

    /// <summary>The 64-bit value (<see cref="ScalarKind.Long"/>, <see cref="ScalarKind.ULong"/> or <see cref="ScalarKind.Double"/>) whose low word is <paramref name="low"/> and high word <paramref name="high"/> (32-bit integers).</summary>
    public Val FromWords(Val low, Val high, ScalarKind kind)
    {
        if (BitsOf(kind) != 64 || BitsOf(low.Kind) != 32 || BitsOf(high.Kind) != 32 || IsFloat(low.Kind) || IsFloat(high.Kind))
        {
            throw new InvalidOperationException($"SPIR-V kernel: two 32-bit integer words make a 64-bit value, not {low.Kind} and {high.Kind} into {kind}.");
        }

        uint pair = _m.TypeVector(TypeOf(ScalarKind.UInt), 2);
        uint words = _m.Value(SpirvOp.CompositeConstruct, pair, low.AsUInt().Id, high.AsUInt().Id);
        return new Val(this, _m.Value(SpirvOp.Bitcast, TypeOf(kind), words), kind);
    }

    // ------------------------------------------------------------------ bit fields

    /// <summary>
    /// <paramref name="count"/> bits of <paramref name="value"/> (a 32-bit integer) from bit <paramref name="offset"/>, as an
    /// unsigned number (OpBitFieldUExtract). Offset plus count at most 32.
    /// </summary>
    public Val BitFieldUExtract(Val value, Val offset, Val count) => BitField(SpirvOp.BitFieldUExtract, value, offset, count);

    /// <inheritdoc cref="BitFieldUExtract(Val, Val, Val)"/>
    public Val BitFieldUExtract(Val value, int offset, int count) => BitField(SpirvOp.BitFieldUExtract, value, Int(offset), Int(count));

    /// <summary>
    /// <paramref name="count"/> bits of <paramref name="value"/> (a 32-bit integer) from bit <paramref name="offset"/>, as a
    /// two's complement number of that many bits, sign-extended (OpBitFieldSExtract).
    /// </summary>
    public Val BitFieldSExtract(Val value, Val offset, Val count) => BitField(SpirvOp.BitFieldSExtract, value, offset, count);

    /// <inheritdoc cref="BitFieldSExtract(Val, Val, Val)"/>
    public Val BitFieldSExtract(Val value, int offset, int count) => BitField(SpirvOp.BitFieldSExtract, value, Int(offset), Int(count));

    /// <summary><paramref name="value"/> (a 32-bit integer) with its <paramref name="count"/> bits from <paramref name="offset"/> replaced by <paramref name="insert"/>'s low bits.</summary>
    public Val BitFieldInsert(Val value, Val insert, Val offset, Val count)
    {
        Same(value, insert);
        Expect32(value);
        return new Val(this, _m.Value(SpirvOp.BitFieldInsert, TypeOf(value.Kind), value.Id, insert.Id, offset.Id, count.Id), value.Kind);
    }

    /// <summary>The number of set bits of <paramref name="value"/> (a 32-bit integer).</summary>
    public Val BitCount(Val value)
    {
        Expect32(value);
        return Op(SpirvOp.BitCount, value.Kind, value);
    }

    private Val BitField(SpirvOp op, Val value, Val offset, Val count)
    {
        Expect32(value);
        if (IsFloat(offset.Kind) || IsFloat(count.Kind) || offset.Kind == ScalarKind.Bool || count.Kind == ScalarKind.Bool)
        {
            throw new InvalidOperationException("SPIR-V kernel: a bit field's offset and count are integers.");
        }

        return new Val(this, _m.Value(op, TypeOf(value.Kind), value.Id, offset.Id, count.Id), value.Kind);
    }

    // Vulkan's bit instructions take 32-bit integers only.
    private static void Expect32(Val value)
    {
        if (value.Kind is not (ScalarKind.Int or ScalarKind.UInt))
        {
            throw new InvalidOperationException($"SPIR-V kernel: a bit instruction on {value.Kind} (32-bit integers only).");
        }
    }

    // ------------------------------------------------------------------ integer dot products

    /// <summary>
    /// The dot product of the four 8-bit lanes of <paramref name="a"/> and <paramref name="b"/> (32-bit words, lane i in
    /// bits 8i to 8i + 7), each lane signed or not as <paramref name="signedA"/> and <paramref name="signedB"/> say: OpSDot,
    /// OpUDot or OpSUDot (a signed and b unsigned) in the 4×8-bit packed format, exact in 32 bits. Needs the device's
    /// shaderIntegerDotProduct (<see cref="VulkanFeatures.Dot"/>). Signed (Int) unless both are unsigned.
    /// </summary>
    public Val Dot4x8(Val a, Val b, bool signedA, bool signedB)
    {
        if (BitsOf(a.Kind) != 32 || BitsOf(b.Kind) != 32 || IsFloat(a.Kind) || IsFloat(b.Kind))
        {
            throw new InvalidOperationException("SPIR-V kernel: a packed dot product of two 32-bit integer words.");
        }

        if (!signedA && signedB)
        {
            (a, b, signedA, signedB) = (b, a, signedB, signedA);              // OpSUDot takes the signed operand first
        }

        _m.Capability(CapabilityDotProduct);
        _m.Capability(CapabilityDotProductInput4x8BitPacked);
        _m.Extension("SPV_KHR_integer_dot_product");
        var op = signedA && signedB ? SpirvOp.SDot : !signedA ? SpirvOp.UDot : SpirvOp.SUDot;
        var kind = signedA || signedB ? ScalarKind.Int : ScalarKind.UInt;
        return new Val(this, _m.Value(op, TypeOf(kind), a.AsUInt().Id, b.AsUInt().Id, 0), kind);   // 0: PackedVectorFormat4x8Bit
    }

    // ------------------------------------------------------------------ float16 pairs

    /// <summary>The float16 numbers of a word's low and high halves as floats (GLSL.std.450 UnpackHalf2x16: exact).</summary>
    public (Val Low, Val High) UnpackHalf2x16(Val word)
    {
        uint pair = _m.TypeVector(TypeOf(ScalarKind.Float), 2);
        uint unpacked = _m.Ext(Glsl.UnpackHalf2x16, pair, word.AsUInt().Id);
        return (new Val(this, _m.Value(SpirvOp.CompositeExtract, TypeOf(ScalarKind.Float), unpacked, 0), ScalarKind.Float),
            new Val(this, _m.Value(SpirvOp.CompositeExtract, TypeOf(ScalarKind.Float), unpacked, 1), ScalarKind.Float));
    }

    /// <summary>
    /// <paramref name="low"/> and <paramref name="high"/> rounded to float16 into one word's halves (GLSL.std.450
    /// PackHalf2x16: the rounding is the driver's; a kernel that must round to nearest even rounds by bits first).
    /// </summary>
    public Val PackHalf2x16(Val low, Val high)
    {
        Expect(low, ScalarKind.Float);
        Expect(high, ScalarKind.Float);
        uint pair = _m.TypeVector(TypeOf(ScalarKind.Float), 2);
        uint both = _m.Value(SpirvOp.CompositeConstruct, pair, low.Id, high.Id);
        return new Val(this, _m.Ext(Glsl.PackHalf2x16, TypeOf(ScalarKind.UInt), both), ScalarKind.UInt);
    }

    // ------------------------------------------------------------------ subgroups (any 32-bit value)

    /// <summary>The sum of <paramref name="value"/> over the subgroup's active invocations, in the driver's order (OpGroupNonUniformIAdd / FAdd, Reduce).</summary>
    public Val SubgroupAdd(Val value) => SubgroupArithmetic(IsFloat(value.Kind) ? SpirvOp.GroupNonUniformFAdd : SpirvOp.GroupNonUniformIAdd, value, 0, 0);

    /// <summary>The largest <paramref name="value"/> over the subgroup's active invocations (OpGroupNonUniformSMax / UMax / FMax, Reduce).</summary>
    public Val SubgroupMax(Val value) => SubgroupArithmetic(
        IsFloat(value.Kind) ? SpirvOp.GroupNonUniformFMax : IsUnsigned(value.Kind) ? SpirvOp.GroupNonUniformUMax : SpirvOp.GroupNonUniformSMax, value, 0, 0);

    /// <summary>The sum of <paramref name="value"/> over each cluster of <paramref name="cluster"/> consecutive invocations (a power of two; ClusteredReduce).</summary>
    public Val SubgroupClusteredAdd(Val value, int cluster)
    {
        _m.Capability(CapabilityGroupNonUniformClustered);
        return SubgroupArithmetic(IsFloat(value.Kind) ? SpirvOp.GroupNonUniformFAdd : SpirvOp.GroupNonUniformIAdd, value, 3, (uint)cluster);
    }

    private Val SubgroupArithmetic(SpirvOp op, Val value, uint operation, uint cluster)
    {
        _m.Capability(61);                                                 // GroupNonUniform
        _m.Capability(CapabilityGroupNonUniformArithmetic);
        uint scope = _m.ConstantUInt(3);                                   // Subgroup
        uint id = cluster > 0
            ? _m.Value(op, TypeOf(value.Kind), scope, operation, value.Id, _m.ConstantUInt(cluster))
            : _m.Value(op, TypeOf(value.Kind), scope, operation, value.Id);
        return new Val(this, id, value.Kind);
    }

    /// <summary><paramref name="value"/> of invocation <paramref name="lane"/> of the subgroup (a constant lane: OpGroupNonUniformBroadcast).</summary>
    public Val SubgroupBroadcast(Val value, int lane)
    {
        _m.Capability(61);
        _m.Capability(CapabilityGroupNonUniformBallot);
        return new Val(this, _m.Value(SpirvOp.GroupNonUniformBroadcast, TypeOf(value.Kind), _m.ConstantUInt(3), value.Id, _m.ConstantUInt((uint)lane)), value.Kind);
    }

    /// <summary><paramref name="value"/> of the subgroup's first active invocation (OpGroupNonUniformBroadcastFirst).</summary>
    public Val SubgroupBroadcastFirst(Val value)
    {
        _m.Capability(61);
        _m.Capability(CapabilityGroupNonUniformBallot);
        return new Val(this, _m.Value(SpirvOp.GroupNonUniformBroadcastFirst, TypeOf(value.Kind), _m.ConstantUInt(3), value.Id), value.Kind);
    }

    /// <summary><paramref name="value"/> of invocation <paramref name="lane"/> (a value) of the subgroup (OpGroupNonUniformShuffle; that invocation must take part).</summary>
    public Val SubgroupShuffle(Val value, Val lane)
    {
        _m.Capability(61);
        _m.Capability(CapabilityGroupNonUniformShuffle);
        return new Val(this, _m.Value(SpirvOp.GroupNonUniformShuffle, TypeOf(value.Kind), _m.ConstantUInt(3), value.Id, lane.AsUInt().Id), value.Kind);
    }

    /// <summary>
    /// <paramref name="value"/> (any 32-bit kind) of the invocation whose index differs from this one's by the bits of
    /// <paramref name="mask"/> (OpGroupNonUniformShuffleXor; that invocation must take part).
    /// </summary>
    public Val ShuffleXor(Val value, uint mask)
    {
        _m.Capability(61);
        _m.Capability(CapabilityGroupNonUniformShuffle);
        return new Val(this, _m.Value(SpirvOp.GroupNonUniformShuffleXor, TypeOf(value.Kind), _m.ConstantUInt(3), value.Id, _m.ConstantUInt(mask)), value.Kind);
    }

    // ------------------------------------------------------------------ rounding modes

    /// <summary>
    /// Declares the kernel's float operations of <paramref name="width"/> bits round to nearest even (the RoundingModeRTE
    /// execution mode of SPV_KHR_float_controls): where the device reports shaderRoundingModeRTEFloat16 (16) or its 32/64-bit
    /// counterparts (<see cref="VulkanFeatures.Rte16"/>).
    /// </summary>
    public void RoundToNearestEven(int width)
    {
        _m.Capability(CapabilityRoundingModeRte);
        _m.Extension("SPV_KHR_float_controls");
        _m.ExecutionMode(ExecutionModeRoundingModeRte, (uint)width);
    }

    /// <summary><paramref name="value"/> converted to float kind <paramref name="kind"/> rounding to nearest even (the FPRoundingMode decoration on OpFConvert).</summary>
    public Val ConvertToNearestEven(Val value, ScalarKind kind)
    {
        var converted = Convert(value, kind);
        _m.Decorate(converted.Id, Decoration.FPRoundingMode, 0);           // RTE
        return converted;
    }

    // ------------------------------------------------------------------ 16-byte loads and words in shared memory

    // The block of a 16-byte view of a binding (struct { uvec4 data[]; }, stride 16) and its pointers, made with the first
    // view; the views (variable, binding) the build decorates as the bindings they alias.
    private uint _vec4Pointer, _vec4Element, _uvec4;
    private readonly List<(uint Variable, int Binding)> _views = [];

    // A variable over binding `binding` read as 16-byte words (another view of the same storage: Aliased, as every binding).
    internal uint Vec4View(int binding)
    {
        if (_vec4Pointer == 0)
        {
            _uvec4 = _m.TypeVector(TypeOf(ScalarKind.UInt), 4);
            uint array = _m.TypeRuntimeArrayStrided(_uvec4, 16);
            uint block = _m.TypeStruct(array);
            _m.Decorate(block, Decoration.Block);
            _m.MemberDecorate(block, 0, Decoration.Offset, 0);
            _m.Name(block, "Words4");
            _vec4Pointer = _m.TypePointer(StorageClass.StorageBuffer, block);
            _vec4Element = _m.TypePointer(StorageClass.StorageBuffer, _uvec4);
        }

        uint variable = _m.GlobalVariable(_vec4Pointer, StorageClass.StorageBuffer);
        _m.Decorate(variable, Decoration.DescriptorSet, 0);
        _m.Decorate(variable, Decoration.Binding, (uint)binding);
        _m.Decorate(variable, Decoration.Aliased);
        _views.Add((variable, binding));
        return variable;
    }

    // The four words of 16-byte word `index` of a view.
    internal (Val X, Val Y, Val Z, Val W) LoadVec4(uint view, Val index)
    {
        if (index.Kind is not (ScalarKind.Int or ScalarKind.UInt))
        {
            throw new InvalidOperationException("SPIR-V kernel: buffer index must be an integer.");
        }

        uint pointer = _m.Value(SpirvOp.AccessChain, _vec4Element, view, _m.ConstantInt(0), index.Id);
        uint loaded = _m.Value(SpirvOp.Load, _uvec4, pointer);
        uint word = TypeOf(ScalarKind.UInt);
        return (new Val(this, _m.Value(SpirvOp.CompositeExtract, word, loaded, 0), ScalarKind.UInt),
            new Val(this, _m.Value(SpirvOp.CompositeExtract, word, loaded, 1), ScalarKind.UInt),
            new Val(this, _m.Value(SpirvOp.CompositeExtract, word, loaded, 2), ScalarKind.UInt),
            new Val(this, _m.Value(SpirvOp.CompositeExtract, word, loaded, 3), ScalarKind.UInt));
    }

    // Writes the four words of 16-byte word `index` of a view of binding `binding` (marked written).
    internal void StoreVec4(uint view, int binding, Val index, Val x, Val y, Val z, Val w)
    {
        if (index.Kind is not (ScalarKind.Int or ScalarKind.UInt))
        {
            throw new InvalidOperationException("SPIR-V kernel: buffer index must be an integer.");
        }

        Written(binding);
        uint pointer = _m.Value(SpirvOp.AccessChain, _vec4Element, view, _m.ConstantInt(0), index.Id);
        _m.Code(SpirvOp.Store, pointer, _m.Value(SpirvOp.CompositeConstruct, _uvec4, x.AsUInt().Id, y.AsUInt().Id, z.AsUInt().Id, w.AsUInt().Id));
    }

    /// <summary>A workgroup-shared array of 32-bit unsigned words (a table's packed int8s, staged words).</summary>
    public SharedWords SharedWords(string name, int length)
    {
        uint type = _m.TypeArray(TypeOf(ScalarKind.UInt), (uint)length);
        uint variable = _m.GlobalVariable(_m.TypePointer(StorageClass.Workgroup, type), StorageClass.Workgroup);
        _m.Name(variable, name);
        _sharedBytes += 4 * length;
        return new SharedWords(this, variable, length);
    }

    // Decorates the views of bindings the kernel only reads NonWritable (called by Build).
    private void DecorateViews()
    {
        foreach (var (variable, binding) in _views)
        {
            if ((_writes & (1UL << binding)) == 0)
            {
                _m.Decorate(variable, Decoration.NonWritable);
            }
        }
    }
}

/// <summary>A workgroup-shared array of 32-bit unsigned words: <c>w[i]</c> reads or writes word i.</summary>
internal sealed class SharedWords(KernelBuilder builder, uint variable, int length)
{
    /// <summary>Words.</summary>
    public int Length => length;

    /// <summary>Word <paramref name="index"/>.</summary>
    public Val this[Val index]
    {
        get => new(builder, builder.OrderedLoad(builder.TypeOf(ScalarKind.UInt), Pointer(index)), ScalarKind.UInt);
        set => builder.OrderedStore(Pointer(index), value.AsUInt().Id);
    }

    /// <summary>A pointer to word <paramref name="index"/> (where a cooperative matrix is loaded from).</summary>
    internal uint Pointer(Val index) =>
        builder.Module.Value(SpirvOp.AccessChain, builder.Module.TypePointer(StorageClass.Workgroup, builder.TypeOf(ScalarKind.UInt)), variable, index.Id);
}
