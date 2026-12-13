// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// What the cooperative-matrix products need beyond 32-bit values: workgroup arrays of 16-bit floats (capability Float16,
// for devices that report shaderFloat16), and cooperative matrices of them (SPV_KHR_cooperative_matrix, capability
// CooperativeMatrixKHR, subgroup scope) loaded from and stored to workgroup memory, row-major. Values in registers stay
// 32-bit: a 16-bit value exists only in workgroup memory and inside a matrix.
internal sealed partial class KernelBuilder
{
    /// <summary>A workgroup-shared array of 16-bit floats: stores round a float to the nearest 16-bit float, loads widen it.</summary>
    public OperandArray SharedHalf(string name, int length)
    {
        uint element = OperandElement();
        uint array = _m.TypeArray(element, (uint)length);
        uint variable = _m.GlobalVariable(_m.TypePointer(StorageClass.Workgroup, array), StorageClass.Workgroup);
        _m.Name(variable, name);
        _sharedBytes += 2 * length;
        return new OperandArray(this, variable, length);
    }

    /// <summary>Whether a float is infinite.</summary>
    public Val IsInf(Val x) => Op(SpirvOp.IsInf, ScalarKind.Bool, x);

    /// <summary>
    /// A cooperative matrix type of <paramref name="rows"/> × <paramref name="columns"/>: 16-bit float components for the
    /// operands (<paramref name="use"/> A or B), 32-bit floats for the accumulator. Declares the extension and capability.
    /// </summary>
    public uint MatrixType(int rows, int columns, MatrixUse use)
    {
        _m.Capability(6022);                                             // CooperativeMatrixKHR
        _m.Extension("SPV_KHR_cooperative_matrix");
        uint component = use == MatrixUse.Accumulator ? TypeOf(ScalarKind.Float) : OperandElement();
        return _m.TypeCooperativeMatrix(component, (uint)rows, (uint)columns, (uint)use);
    }

    /// <summary>A function-local cooperative matrix of <paramref name="type"/> (an accumulator kept across loop iterations).</summary>
    public uint MatrixLocal(uint type) => _m.LocalVariable(_m.TypePointer(StorageClass.Function, type));

    /// <summary>Stores a matrix of zeros into the local <paramref name="local"/> of <paramref name="type"/>.</summary>
    public void MatrixZero(uint local, uint type) => _m.Code(SpirvOp.Store, local, _m.ConstantComposite(type, _m.ConstantFloat(0f)));

    /// <summary>
    /// Loads a matrix of <paramref name="type"/> from <paramref name="source"/>, row-major: row r starts at element
    /// <paramref name="offset"/> + r · <paramref name="stride"/>. Every invocation of the subgroup must take part.
    /// </summary>
    public uint MatrixLoad(uint type, OperandArray source, Val offset, int stride) =>
        _m.Value(SpirvOp.CooperativeMatrixLoadKHR, type, source.Pointer(offset), _m.ConstantUInt(0), _m.ConstantUInt((uint)stride));   // layout 0: RowMajorKHR

    /// <summary>
    /// local = a · b + local: float sums, or (<paramref name="signedComponents"/>) integer ones of signed components (A, B, C
    /// and the result all signed: int8 operands, int32 sums). Every invocation of the matrices' scope must take part.
    /// </summary>
    public void MatrixMulAdd(uint local, uint accumulatorType, uint a, uint b, bool signedComponents = false)
    {
        uint c = _m.Value(SpirvOp.Load, accumulatorType, local);
        _m.Code(SpirvOp.Store, local, signedComponents
            ? _m.Value(SpirvOp.CooperativeMatrixMulAddKHR, accumulatorType, a, b, c, 0xF)                 // A, B, C and the result signed
            : _m.Value(SpirvOp.CooperativeMatrixMulAddKHR, accumulatorType, a, b, c));
    }

    /// <summary>Stores the accumulator <paramref name="local"/> into <paramref name="target"/>, row-major (as <see cref="MatrixLoad(uint, OperandArray, Val, int)"/>).</summary>
    public void MatrixStore(uint local, uint accumulatorType, SharedArray target, Val offset, int stride)
    {
        uint value = _m.Value(SpirvOp.Load, accumulatorType, local);
        _m.Code(SpirvOp.CooperativeMatrixStoreKHR, target.Pointer(offset), value, _m.ConstantUInt(0), _m.ConstantUInt((uint)stride));
    }

    /// <summary>
    /// A cooperative matrix type of <paramref name="rows"/> × <paramref name="columns"/> whose components are
    /// <paramref name="component"/> (subgroup scope): float16, bfloat16 (SPV_KHR_bfloat16) or int8 operands, float32 or
    /// int32 accumulators. Declares the extensions and capabilities the kind needs.
    /// </summary>
    public uint MatrixType(int rows, int columns, MatrixUse use, MatrixComponent component)
    {
        _m.Capability(6022);                                             // CooperativeMatrixKHR
        _m.Extension("SPV_KHR_cooperative_matrix");
        return _m.TypeCooperativeMatrix(ComponentOf(component), (uint)rows, (uint)columns, (uint)use);
    }

    // The type of a matrix component kind, its capabilities declared.
    private uint ComponentOf(MatrixComponent component) => component switch
    {
        MatrixComponent.Half => OperandElement(),
        MatrixComponent.BFloat16 => BFloat16Element(matrix: true),
        MatrixComponent.SByte => TypeOf(ScalarKind.SByte),
        MatrixComponent.Int => TypeOf(ScalarKind.Int),
        _ => TypeOf(ScalarKind.Float),
    };

    // The bfloat16 type with its capability and extension (and, in a matrix, the matrix capability).
    internal uint BFloat16Element(bool matrix)
    {
        _m.Capability(5116);                                             // BFloat16TypeKHR
        if (matrix)
        {
            _m.Capability(5118);                                         // BFloat16CooperativeMatrixKHR
        }

        _m.Extension("SPV_KHR_bfloat16");
        return _m.TypeBFloat16();
    }

    /// <summary>
    /// Loads a matrix of <paramref name="type"/> from the words of <paramref name="source"/>, row-major: row r starts at
    /// word <paramref name="offset"/> + r · <paramref name="stride"/> and holds the components packed as stored in the words
    /// (two 16-bit components a word, four 8-bit ones, the first in the low bits); <paramref name="columnMajor"/>: column c
    /// starts there instead (a B whose columns are rows of the stored matrix). The offset and the stride are whole 16-byte
    /// steps. Every invocation of the subgroup must take part.
    /// </summary>
    public uint MatrixLoad(uint type, SharedWords source, Val offset, int stride, bool columnMajor = false) =>
        _m.Value(SpirvOp.CooperativeMatrixLoadKHR, type, source.Pointer(offset), _m.ConstantUInt(columnMajor ? 1u : 0u), _m.ConstantUInt((uint)stride));   // 0 RowMajorKHR, 1 ColumnMajorKHR

    /// <summary>
    /// Stores the accumulator <paramref name="local"/> into the words of <paramref name="target"/>, row-major, a 32-bit
    /// component a word (row r at word <paramref name="offset"/> + r · <paramref name="stride"/>; read back as floats by
    /// their bits): a workgroup array of words that served the matrices' operands before.
    /// </summary>
    public void MatrixStore(uint local, uint accumulatorType, SharedWords target, Val offset, int stride)
    {
        uint value = _m.Value(SpirvOp.Load, accumulatorType, local);
        _m.Code(SpirvOp.CooperativeMatrixStoreKHR, target.Pointer(offset), value, _m.ConstantUInt(0), _m.ConstantUInt((uint)stride));
    }

    /// <summary>total = total + part (both locals of the accumulator type <paramref name="type"/>; int32 components where <paramref name="integer"/>).</summary>
    public void MatrixAdd(uint total, uint type, uint part, bool integer = false)
    {
        uint a = _m.Value(SpirvOp.Load, type, total), b = _m.Value(SpirvOp.Load, type, part);
        _m.Code(SpirvOp.Store, total, _m.Value(integer ? SpirvOp.IAdd : SpirvOp.FAdd, type, a, b));
    }

    /// <summary>a + b, element by element, of two matrix values of <paramref name="type"/> (int32 components where <paramref name="integer"/>).</summary>
    public uint MatrixSum(uint type, uint a, uint b, bool integer = false) => _m.Value(integer ? SpirvOp.IAdd : SpirvOp.FAdd, type, a, b);

    /// <summary>a · b, element by element, of two matrix values of <paramref name="type"/> (int32 components where <paramref name="integer"/>).</summary>
    public uint MatrixTimes(uint type, uint a, uint b, bool integer = false) => _m.Value(integer ? SpirvOp.IMul : SpirvOp.FMul, type, a, b);

    /// <summary>local = local · scalar (a float32 accumulator times a float: OpMatrixTimesScalar).</summary>
    public void MatrixScale(uint local, uint type, Val scalar)
    {
        Expect(scalar, ScalarKind.Float);
        uint a = _m.Value(SpirvOp.Load, type, local);
        _m.Code(SpirvOp.Store, local, _m.Value(SpirvOp.MatrixTimesScalar, type, a, scalar.Id));
    }

    // The 16-bit float type of an operand array's elements, with its capability declared.
    internal uint OperandElement()
    {
        _m.Capability(9);                                                // Float16
        return _m.TypeHalf();
    }

    internal uint OperandPointer(uint variable, Val index) =>
        _m.Value(SpirvOp.AccessChain, _m.TypePointer(StorageClass.Workgroup, OperandElement()), variable, index.Id);
}

/// <summary>The components of a cooperative matrix.</summary>
internal enum MatrixComponent
{
    /// <summary>float16.</summary>
    Half,

    /// <summary>bfloat16 (SPV_KHR_bfloat16).</summary>
    BFloat16,

    /// <summary>Signed 8-bit integers.</summary>
    SByte,

    /// <summary>float32 (accumulators).</summary>
    Float,

    /// <summary>Signed 32-bit integers (accumulators).</summary>
    Int,
}

/// <summary>What a cooperative matrix is for (the Use operand of OpTypeCooperativeMatrixKHR).</summary>
internal enum MatrixUse : uint
{
    A = 0,
    B = 1,
    Accumulator = 2,
}

/// <summary>A workgroup-shared array of 16-bit float matrix operands, read and written as floats.</summary>
internal sealed class OperandArray(KernelBuilder builder, uint variable, int length)
{
    /// <summary>Elements.</summary>
    public int Length => length;

    /// <summary>Element <paramref name="index"/>, widened to a float; a stored float is converted to a 16-bit float.</summary>
    public Val this[Val index]
    {
        get
        {
            var m = builder.Module;
            uint floatType = builder.TypeOf(ScalarKind.Float);
            uint narrow = m.Value(SpirvOp.Load, builder.OperandElement(), Pointer(index));
            return new Val(builder, m.Value(SpirvOp.FConvert, floatType, narrow), ScalarKind.Float);
        }
        set
        {
            KernelBuilder.Expect(value, ScalarKind.Float);
            var m = builder.Module;
            m.Code(SpirvOp.Store, Pointer(index), m.Value(SpirvOp.FConvert, builder.OperandElement(), value.Id));
        }
    }

    /// <summary>A pointer to element <paramref name="index"/> (where a cooperative matrix is loaded from).</summary>
    internal uint Pointer(Val index) => builder.OperandPointer(variable, index);
}
