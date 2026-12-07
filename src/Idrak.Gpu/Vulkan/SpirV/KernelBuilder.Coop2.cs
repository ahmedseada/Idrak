// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// NV cooperative_matrix2 (SPV_NV_cooperative_matrix2) and what it needs beyond the KHR matrices (KernelBuilder.Matrix.cs):
// matrices of workgroup scope (the whole workgroup one matrix, its staging the compiler's), the module's helper functions
// (OpFunction: a per-element operation's or a reduction's combine), a function applied to every element with its row and
// column (registers, no memory), reductions of an accumulator's rows, columns or 2 × 2 blocks, an accumulator made an A or B
// operand (and transposed), and component conversions of whole matrices. Each operation declares its capability; a kernel
// that uses one is generated only where the device enables Coop2 (its parts: VulkanFeatureSet.Coop2Parts), each part a
// feature the caller checks (per-element operations, reductions, conversions).
internal sealed partial class KernelBuilder
{
    private const uint CapabilityMatrixReductions = 5430, CapabilityMatrixConversions = 5431, CapabilityMatrixPerElement = 5432;

    /// <summary>
    /// A cooperative matrix type at <paramref name="scope"/>: subgroup scope as <see cref="MatrixType(int, int, MatrixUse, MatrixComponent)"/>,
    /// workgroup scope (NV cooperative_matrix2: the kernel's whole workgroup holds the matrix; its dimensions any multiple of
    /// the device's granularity, within its flexible dimensions) with its extension declared.
    /// </summary>
    public uint MatrixType(int rows, int columns, MatrixUse use, MatrixComponent component, MatrixScope scope)
    {
        if (scope == MatrixScope.Subgroup)
        {
            return MatrixType(rows, columns, use, component);
        }

        _m.Capability(6022);                                             // CooperativeMatrixKHR
        _m.Extension("SPV_KHR_cooperative_matrix");
        _m.Extension("SPV_NV_cooperative_matrix2");
        return _m.TypeCooperativeMatrix(ComponentOf(component), (uint)rows, (uint)columns, (uint)use, (uint)scope);
    }

    /// <summary>
    /// A helper function of the module returning <paramref name="result"/> over <paramref name="parameters"/>, its body
    /// written by <paramref name="body"/> from its parameters' values (control flow and locals as anywhere). It may read
    /// constants, its parameters and module memory (workgroup arrays, storage buffers), never the entry point's own values
    /// (built-ins, push constants, values made before it): its caller passes those as parameters.
    /// </summary>
    public uint Function(ScalarKind result, ScalarKind[] parameters, Func<Val[], Val> body)
    {
        uint function = _m.BeginFunction(TypeOf(result), [.. parameters.Select(TypeOf)], out uint[] ids);
        var values = new Val[ids.Length];
        for (int i = 0; i < ids.Length; i++)
        {
            values[i] = new Val(this, ids[i], parameters[i]);
        }

        var value = body(values);
        Expect(value, result);
        _m.EndFunction(value.Id);
        return function;
    }

    /// <summary>
    /// The matrix of <paramref name="type"/> whose every element is <paramref name="function"/>(row, column, the element of
    /// <paramref name="matrix"/>, then each operand: a matrix's element at the same place, else the value) (NV
    /// cooperative_matrix2's per-element operation: in registers). The function's first two parameters are 32-bit
    /// integers, its third and its result the matrix's component kind.
    /// </summary>
    public uint MatrixPerElement(uint type, uint matrix, uint function, params uint[] operands)
    {
        _m.Extension("SPV_NV_cooperative_matrix2");
        _m.Capability(CapabilityMatrixPerElement);
        return _m.Value(SpirvOp.CooperativeMatrixPerElementOpNV, type, [matrix, function, .. operands]);
    }

    /// <summary>
    /// <see cref="MatrixPerElement(uint, uint, uint, uint[])"/> with its function written here: <paramref name="body"/>(row,
    /// column, element, the operands' values) of components <paramref name="component"/>, the operands' kinds
    /// <paramref name="operandKinds"/> (a matrix operand's: its component kind).
    /// </summary>
    public uint MatrixPerElement(uint type, ScalarKind component, uint matrix, Func<Val, Val, Val, Val[], Val> body, uint[]? operands = null,
        ScalarKind[]? operandKinds = null)
    {
        ScalarKind[] parameters = [ScalarKind.UInt, ScalarKind.UInt, component, .. operandKinds ?? []];
        uint function = Function(component, parameters, p => body(p[0], p[1], p[2], p[3..]));
        return MatrixPerElement(type, matrix, function, operands ?? []);
    }

    /// <summary>
    /// An accumulator's rows, columns or 2 × 2 blocks combined by <paramref name="combine"/> (a function of two components
    /// returning one): a row reduction's result has the matrix's rows (every element of a row its combination), a column
    /// reduction's its columns, a 2 × 2's half each dimension (NV cooperative_matrix2's reduction).
    /// </summary>
    public uint MatrixReduce(uint resultType, uint matrix, MatrixReduction reduce, uint combine)
    {
        _m.Extension("SPV_NV_cooperative_matrix2");
        _m.Capability(CapabilityMatrixReductions);
        return _m.Value(SpirvOp.CooperativeMatrixReduceNV, resultType, matrix, (uint)reduce, combine);
    }

    /// <summary><see cref="MatrixReduce(uint, uint, MatrixReduction, uint)"/> with its combine written here (two components of <paramref name="component"/>).</summary>
    public uint MatrixReduce(uint resultType, ScalarKind component, uint matrix, MatrixReduction reduce, Func<Val, Val, Val> combine) =>
        MatrixReduce(resultType, matrix, reduce, Function(component, [component, component], p => combine(p[0], p[1])));

    /// <summary>An accumulator made an A or B operand of the same components and dimensions (NV cooperative_matrix2's conversion).</summary>
    public uint MatrixUseOf(uint resultType, uint accumulator)
    {
        _m.Extension("SPV_NV_cooperative_matrix2");
        _m.Capability(CapabilityMatrixConversions);
        return _m.Value(SpirvOp.CooperativeMatrixConvertNV, resultType, accumulator);
    }

    /// <summary>
    /// A float32 accumulator made an A or B operand of 16-bit float components (<paramref name="resultType"/>: float16 or
    /// bfloat16; NV cooperative_matrix2's conversions): each component converted, exactly where it is a number of the
    /// operand's kind (the term lanes' terms, VulkanKernels.Coop2Terms.cs), else rounded as the driver's conversions round.
    /// </summary>
    public uint MatrixOperandOf(uint resultType, uint floats)
    {
        _m.Capability(CapabilityMatrixConversions);
        _m.Extension("SPV_NV_cooperative_matrix2");
        return _m.Value(SpirvOp.FConvert, resultType, floats);
    }

    /// <summary>An accumulator transposed into a B operand (its rows and columns swapped; NV cooperative_matrix2's).</summary>
    public uint MatrixTranspose(uint resultType, uint accumulator)
    {
        _m.Extension("SPV_NV_cooperative_matrix2");
        _m.Capability(CapabilityMatrixConversions);
        return _m.Value(SpirvOp.CooperativeMatrixTransposeNV, resultType, accumulator);
    }

    /// <summary>
    /// A matrix's components converted from <paramref name="from"/> to <paramref name="to"/> (float to float rounds as the
    /// driver's conversions do, integer to float, float to integer truncating): the KHR conversions over whole matrices;
    /// <paramref name="changesUse"/>: an accumulator made an A or B operand at once (cooperative_matrix2's conversions).
    /// </summary>
    public uint MatrixConvert(uint resultType, uint matrix, ScalarKind from, ScalarKind to, bool changesUse = false)
    {
        if (changesUse)
        {
            _m.Capability(CapabilityMatrixConversions);
            _m.Extension("SPV_NV_cooperative_matrix2");
        }

        var op = IsFloat(to)
            ? IsFloat(from) ? SpirvOp.FConvert : IsUnsigned(from) ? SpirvOp.ConvertUToF : SpirvOp.ConvertSToF
            : IsFloat(from) ? IsUnsigned(to) ? SpirvOp.ConvertFToU : SpirvOp.ConvertFToS : IsSigned(from) ? SpirvOp.SConvert : SpirvOp.UConvert;
        return _m.Value(op, resultType, matrix);
    }

    /// <summary>The value of a matrix local.</summary>
    public uint MatrixValue(uint local, uint type) => _m.Value(SpirvOp.Load, type, local);

    /// <summary>Stores <paramref name="value"/> into the matrix local <paramref name="local"/>.</summary>
    public void MatrixSet(uint local, uint value) => _m.Code(SpirvOp.Store, local, value);

    /// <summary>a · b + c as a value (float sums, or <paramref name="signedComponents"/>: signed int8 operands and int32 sums).</summary>
    public uint MatrixProduct(uint accumulatorType, uint a, uint b, uint c, bool signedComponents = false) => signedComponents
        ? _m.Value(SpirvOp.CooperativeMatrixMulAddKHR, accumulatorType, a, b, c, 0xF)
        : _m.Value(SpirvOp.CooperativeMatrixMulAddKHR, accumulatorType, a, b, c);

    /// <summary>A matrix of <paramref name="type"/> with every component <paramref name="value"/> (a constant).</summary>
    public uint MatrixFilled(uint type, Val value) => _m.ConstantComposite(type, value.Id);

    /// <summary>Stores a matrix value into <paramref name="target"/> (float32 components), row-major (as the locals' store).</summary>
    public void MatrixStoreValue(uint value, SharedArray target, Val offset, int stride) =>
        _m.Code(SpirvOp.CooperativeMatrixStoreKHR, target.Pointer(offset), value, _m.ConstantUInt(0), _m.ConstantUInt((uint)stride));
}

/// <summary>The scope a cooperative matrix lives at (its type's Scope operand).</summary>
internal enum MatrixScope : uint
{
    /// <summary>The workgroup (NV cooperative_matrix2).</summary>
    Workgroup = 2,

    /// <summary>A subgroup (KHR).</summary>
    Subgroup = 3,
}

/// <summary>What a cooperative-matrix reduction combines (NV cooperative_matrix2's Reduce mask).</summary>
[Flags]
internal enum MatrixReduction : uint
{
    /// <summary>Each row's elements.</summary>
    Row = 1,

    /// <summary>Each column's elements.</summary>
    Column = 2,

    /// <summary>Each 2 × 2 block's elements.</summary>
    TwoByTwo = 4,
}
