// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// A generated compute kernel as the Vulkan backend loads it: SPIR-V words with entry point "main", storage buffers at
/// descriptor set 0, bindings 0 … <see cref="Bindings"/> - 1 (in the order the kernel declared them), and
/// <see cref="PushBytes"/> bytes of push constants (4-byte members in declaration order).
/// </summary>
/// <param name="Name">The kernel's name (the generator's catalog key).</param>
/// <param name="Words">The SPIR-V module.</param>
/// <param name="Bindings">Storage buffers the dispatch passes, in binding order.</param>
/// <param name="PushBytes">Size of the push-constant block (0 when there is none, at most 128).</param>
/// <param name="LocalSizeX">Workgroup width.</param>
/// <param name="LocalSizeY">Workgroup height.</param>
/// <param name="LocalSizeZ">Workgroup depth.</param>
/// <param name="BindingNames">Each binding's name, for messages and documentation.</param>
/// <param name="PushNames">Each push constant's name with its type ("n:int", "alpha:float").</param>
/// <param name="Writes">Bit i set when the kernel writes binding i (the others are only read, and decorated NonWritable).</param>
/// <param name="SharedBytes">Workgroup memory the kernel declares (bytes), checked against the device's limit.</param>
internal sealed record SpirvKernel(string Name, uint[] Words, int Bindings, int PushBytes, int LocalSizeX, int LocalSizeY, int LocalSizeZ,
    string[] BindingNames, string[] PushNames, ulong Writes, int SharedBytes = 0)
{
    /// <summary>Invocations per workgroup.</summary>
    public int LocalSize => LocalSizeX * LocalSizeY * LocalSizeZ;

    /// <summary>Whether the module declares subgroup operations (GroupNonUniform), as its builder made it.</summary>
    public bool UsesSubgroups { get; init; }

    /// <summary>
    /// A row kernel's row length (its columns) among its push constants' 4-byte words (KernelBuilder.PushRowLength), which a
    /// measurement's column part lowers; −1 where it declares none.
    /// </summary>
    public int RowLengthWord { get; init; } = -1;

    /// <summary>The push words a column part lowers in proportion to the row length (bit i: word i; KernelBuilder.PushRowShare).</summary>
    public uint RowShareWords { get; init; }

    /// <summary>The module with 32-bit floats' signed zeros, infinities and NaNs kept (SpirvModule.Finish), as its builder made it.</summary>
    public uint[]? InfNanWords { get; init; }

    /// <summary>The contract in one line: "name(x, y | n:int, alpha:float) local 256".</summary>
    public override string ToString() =>
        $"{Name}({string.Join(", ", BindingNames)} | {string.Join(", ", PushNames)}) local {LocalSizeX}x{LocalSizeY}x{LocalSizeZ}";
}

/// <summary>
/// The scalar types kernels compute with: 32-bit integers and floats, and (SpirV\KernelBuilder.Integer.cs) the other
/// widths where the device has them (each declares its capability: shaderInt8, shaderInt16, shaderInt64, shaderFloat16,
/// shaderFloat64).
/// </summary>
internal enum ScalarKind
{
    Bool,
    Int,
    UInt,
    Float,
    SByte,
    Byte,
    Short,
    UShort,
    Long,
    ULong,
    Half,
    Double,
}

/// <summary>
/// Builds a compute kernel in C# that reads like the code it generates:
/// <code>
/// var k = new KernelBuilder("axpy", 256);
/// var x = k.Buffer("x"); var y = k.Buffer("y");
/// var n = k.PushInt("n"); var alpha = k.PushFloat("alpha");
/// k.For(k.GlobalX, n, i => y[i] = k.Fma(x[i], alpha, y[i]), step: k.GridStrideX);
/// SpirvKernel kernel = k.Build();
/// </code>
/// Values (<see cref="Val"/>) are SSA results valid in the block that made them and the blocks it dominates; a value
/// needed after an If or a loop goes through a <see cref="Var"/>. Control flow is structured (each If and loop has
/// its merge block), as Vulkan requires.
/// <para>
/// Where a driver may round a kernel its own way, the kernel decides (NoContraction): a driver compiles each kernel on
/// its own and may fuse, split or reorder the same source differently in each (one width's kernel, its narrow twin, a
/// composed path), so two kernels meant to give the same bits would not. Every <see cref="Fma"/> is decorated (one fused
/// operation, never split into a product and a sum), and every float division (never combined with the operations
/// around it, as a product by its reciprocal fused into a sum); a sum fed a product directly is too (the product never
/// fused into it: the kernel writes <see cref="Fma"/> where it means one); and from <see cref="AsWritten"/> on, every
/// float operation (a row kernel's: its row's bits fixed by its length alone). Other float operations are left to the
/// driver, which may still fuse a product carried through a <see cref="Var"/> into a later sum: a kernel whose bits must
/// not depend on it rounds that product itself (<see cref="MulRounded"/>, <see cref="AddRounded"/>).
/// </para>
/// </summary>
internal sealed partial class KernelBuilder
{
    private readonly SpirvModule _m = new();
    private readonly string _name;
    private readonly int _localX, _localY, _localZ;
    private readonly List<string> _bindingNames = [];
    private readonly List<uint> _bindingVariables = [];
    private ulong _writes;
    private readonly List<(string Name, ScalarKind Kind)> _push = [];
    private readonly uint _pushStruct, _pushVariable;
    private readonly uint _bufferPointer, _bufferElement;
    // The built-ins loaded (their vector's id at the built-in's value; 0 until loaded) and their components' values (at
    // the built-in's value · 3 + the component), each made the first time the kernel reads it.
    private const int BuiltIns = 48;
    private readonly uint[] _builtIns = new uint[BuiltIns];
    private readonly Val?[] _builtInValues = new Val?[BuiltIns * 3];
    private int _sharedBytes;
    private int _rowLength = -1;
    private uint _rowShares;
    private readonly int _butterfly = t_butterfly;
    private bool _asWritten;                                       // every float operation decorated from AsWritten on

    /// <summary>
    /// The subgroup butterfly kernels built on this thread from now on finish their reductions with: a power of two no
    /// larger than the smallest subgroup the device runs them in (the levels of the reduction's tree below it run as
    /// subgroup shuffles, the others through workgroup memory), or 0 for workgroup memory alone. Set around a build by the
    /// kernel catalog.
    /// </summary>
    [ThreadStatic]
    internal static int t_butterfly;

    /// <summary>Starts a kernel with this workgroup size.</summary>
    public KernelBuilder(string name, int localSizeX, int localSizeY = 1, int localSizeZ = 1)
    {
        _name = name;
        (_localX, _localY, _localZ) = (localSizeX, localSizeY, localSizeZ);
        _m.Name(_m.Function, name);
        _pushStruct = _m.Id();
        _pushVariable = _m.Id();

        // Every storage buffer is struct { float data[]; } (Block, member offset 0, stride 4).
        uint array = _m.TypeRuntimeArray(TypeOf(ScalarKind.Float));
        uint block = _m.TypeStruct(array);
        _m.Decorate(block, Decoration.Block);
        _m.MemberDecorate(block, 0, Decoration.Offset, 0);
        _m.Name(block, "Words");
        _m.MemberName(block, 0, "data");
        _bufferPointer = _m.TypePointer(StorageClass.StorageBuffer, block);
        _bufferElement = _m.TypePointer(StorageClass.StorageBuffer, TypeOf(ScalarKind.Float));
    }

    internal SpirvModule Module => _m;

    /// <summary>Workgroup width.</summary>
    public int LocalSizeX => _localX;

    /// <summary>Workgroup height.</summary>
    public int LocalSizeY => _localY;

    /// <summary>Whether this kernel's reductions finish in subgroups (see <see cref="t_butterfly"/>).</summary>
    public bool Subgroups => _butterfly > 0;

    /// <summary>The butterfly width this kernel's reductions finish with (0: workgroup memory alone; see <see cref="t_butterfly"/>).</summary>
    public int Butterfly => _butterfly;

    // ------------------------------------------------------------------ declarations

    /// <summary>The next storage buffer (binding = how many were declared before it).</summary>
    /// <param name="name">The binding's name.</param>
    /// <param name="reread">Every load reads memory again (Volatile, Coherent): for a binding one invocation stores into
    /// and loads back from at addresses only known at run time, so no compiler keeps an earlier value of it.</param>
    public Buf Buffer(string name, bool reread = false)
    {
        uint variable = _m.GlobalVariable(_bufferPointer, StorageClass.StorageBuffer);
        _m.Decorate(variable, Decoration.DescriptorSet, 0);
        _m.Decorate(variable, Decoration.Binding, (uint)_bindingNames.Count);
        _m.Decorate(variable, Decoration.Aliased);                       // a dispatch may pass one storage twice (in place)
        if (reread)
        {
            _m.Decorate(variable, Decoration.Volatile);
            _m.Decorate(variable, Decoration.Coherent);
        }

        _m.Name(variable, name);
        _bindingNames.Add(name);
        _bindingVariables.Add(variable);
        return new Buf(this, variable, _bindingNames.Count - 1);
    }

    // Records that the kernel stores into binding `binding` (the runtime orders dispatches by what they write).
    internal void Written(int binding) => _writes |= 1UL << binding;

    /// <summary>The next push constant, a signed 32-bit integer.</summary>
    public Val PushInt(string name) => Push(name, ScalarKind.Int);

    /// <summary>The next push constant, an unsigned 32-bit integer.</summary>
    public Val PushUInt(string name) => Push(name, ScalarKind.UInt);

    /// <summary>The next push constant, a 32-bit float.</summary>
    public Val PushFloat(string name) => Push(name, ScalarKind.Float);

    /// <summary>
    /// The next push constant, a signed 32-bit integer: a row kernel's row length (its columns). A measurement's column
    /// part sets it lower (SpirvKernel.RowLengthWord): each row's first columns, rows that far apart, every storage read
    /// and written within its first elements, the same work as a shorter row's.
    /// </summary>
    public Val PushRowLength(string name)
    {
        _rowLength = _push.Count;
        return Push(name, ScalarKind.Int);
    }

    /// <summary>
    /// The next push constant, a signed 32-bit integer that a column part lowers in proportion to the row length (a share of
    /// the row, such as the rotated half of a head): SpirvKernel.RowShareWords.
    /// </summary>
    public Val PushRowShare(string name)
    {
        _rowShares |= 1u << _push.Count;
        return Push(name, ScalarKind.Int);
    }

    private Val Push(string name, ScalarKind kind)
    {
        InEntry();
        if (_push.Count == 32)
        {
            throw new InvalidOperationException($"{_name}: more than 128 bytes of push constants.");
        }

        uint member = _m.ConstantInt(_push.Count);
        _push.Add((name, kind));
        uint pointer = _m.PrologueValue(SpirvOp.AccessChain, _m.TypePointer(StorageClass.PushConstant, TypeOf(kind)), _pushVariable, member);
        return new Val(this, _m.PrologueValue(SpirvOp.Load, TypeOf(kind), pointer), kind);
    }

    /// <summary>A workgroup-shared float array.</summary>
    public SharedArray Shared(string name, int length)
    {
        uint type = _m.TypeArray(TypeOf(ScalarKind.Float), (uint)length);
        uint variable = _m.GlobalVariable(_m.TypePointer(StorageClass.Workgroup, type), StorageClass.Workgroup);
        _m.Name(variable, name);
        _sharedBytes += 4 * length;
        return new SharedArray(this, variable, length);
    }

    /// <summary>A float array of this invocation's own (function memory): a few values indexed at run time.</summary>
    public SharedArray LocalArray(int length)
    {
        uint type = _m.TypeArray(TypeOf(ScalarKind.Float), (uint)length);
        return new SharedArray(this, _m.LocalVariable(_m.TypePointer(StorageClass.Function, type)), length, StorageClass.Function);
    }

    /// <summary>A function-local variable (for values that live across Ifs and loop iterations).</summary>
    public Var Local(ScalarKind kind) => new(this, _m.LocalVariable(_m.TypePointer(StorageClass.Function, TypeOf(kind))), kind);

    /// <summary>A local variable starting at <paramref name="initial"/>.</summary>
    public Var Local(Val initial)
    {
        var v = Local(initial.Kind);
        v.V = initial;
        return v;
    }

    /// <summary>A float local variable starting at <paramref name="initial"/>.</summary>
    public Var Local(float initial) => Local(Float(initial));

    /// <summary>An int local variable starting at <paramref name="initial"/>.</summary>
    public Var Local(int initial) => Local(Int(initial));

    // ------------------------------------------------------------------ built-in indices (signed ints)

    /// <summary>gl_GlobalInvocationID.x.</summary>
    public Val GlobalX => BuiltInValue(BuiltIn.GlobalInvocationId, 0);

    /// <summary>gl_GlobalInvocationID.y.</summary>
    public Val GlobalY => BuiltInValue(BuiltIn.GlobalInvocationId, 1);

    /// <summary>gl_LocalInvocationID.x.</summary>
    public Val LocalX => BuiltInValue(BuiltIn.LocalInvocationId, 0);

    /// <summary>gl_LocalInvocationID.y.</summary>
    public Val LocalY => BuiltInValue(BuiltIn.LocalInvocationId, 1);

    /// <summary>gl_WorkGroupID.x.</summary>
    public Val GroupX => BuiltInValue(BuiltIn.WorkgroupId, 0);

    /// <summary>gl_WorkGroupID.y.</summary>
    public Val GroupY => BuiltInValue(BuiltIn.WorkgroupId, 1);

    /// <summary>gl_WorkGroupID.z.</summary>
    public Val GroupZ => BuiltInValue(BuiltIn.WorkgroupId, 2);

    /// <summary>gl_NumWorkGroups.x.</summary>
    public Val GroupsX => BuiltInValue(BuiltIn.NumWorkgroups, 0);

    /// <summary>gl_NumWorkGroups.y.</summary>
    public Val GroupsY => BuiltInValue(BuiltIn.NumWorkgroups, 1);

    /// <summary>gl_NumWorkGroups.z.</summary>
    public Val GroupsZ => BuiltInValue(BuiltIn.NumWorkgroups, 2);

    /// <summary>Invocations in the whole dispatch along x (the step of a grid-stride loop).</summary>
    public Val GridStrideX => GroupsX * _localX;

    /// <summary>gl_SubgroupSize (subgroup kernels only).</summary>
    public Val SubgroupSize => ScalarBuiltIn(BuiltIn.SubgroupSize);

    /// <summary>gl_NumSubgroups (subgroup kernels only).</summary>
    public Val NumSubgroups => ScalarBuiltIn(BuiltIn.NumSubgroups);

    /// <summary>gl_SubgroupID (subgroup kernels only).</summary>
    public Val SubgroupId => ScalarBuiltIn(BuiltIn.SubgroupId);

    /// <summary>gl_SubgroupInvocationID (subgroup kernels only).</summary>
    public Val SubgroupLocalId => ScalarBuiltIn(BuiltIn.SubgroupLocalInvocationId);

    // A scalar uint built-in (the subgroup ones), loaded once at the start, as a signed int.
    private Val ScalarBuiltIn(BuiltIn builtIn)
    {
        InEntry();
        if (_builtInValues[(int)builtIn * 3] is { } cached)
        {
            return cached;
        }

        _m.Capability(61);                                               // GroupNonUniform
        uint uintType = TypeOf(ScalarKind.UInt);
        uint variable = _m.GlobalVariable(_m.TypePointer(StorageClass.Input, uintType), StorageClass.Input);
        _m.Decorate(variable, Decoration.BuiltIn, (uint)builtIn);
        uint loaded = _m.PrologueValue(SpirvOp.Load, uintType, variable);
        var value = new Val(this, _m.PrologueValue(SpirvOp.Bitcast, TypeOf(ScalarKind.Int), loaded), ScalarKind.Int);
        _builtInValues[(int)builtIn * 3] = value;
        return value;
    }

    /// <summary>The float <paramref name="value"/> of the invocation of this subgroup whose index differs from this one's
    /// by the bits of <paramref name="mask"/> (subgroup kernels only; that invocation must take part).</summary>
    public Val SubgroupShuffleXor(Val value, uint mask)
    {
        Expect(value, ScalarKind.Float);
        _m.Capability(61);                                               // GroupNonUniform
        _m.Capability(65);                                               // GroupNonUniformShuffle
        uint scope = _m.ConstantUInt(3);                                 // Subgroup
        return new Val(this, _m.Value(SpirvOp.GroupNonUniformShuffleXor, TypeOf(ScalarKind.Float), scope, value.Id, _m.ConstantUInt(mask)), ScalarKind.Float);
    }

    private Val BuiltInValue(BuiltIn builtIn, int component)
    {
        InEntry();
        if (_builtInValues[(int)builtIn * 3 + component] is { } cached)
        {
            return cached;
        }

        uint uint3 = _m.TypeVector(TypeOf(ScalarKind.UInt), 3);
        uint loaded = _builtIns[(int)builtIn];
        if (loaded == 0)
        {
            uint variable = _m.GlobalVariable(_m.TypePointer(StorageClass.Input, uint3), StorageClass.Input);
            _m.Decorate(variable, Decoration.BuiltIn, (uint)builtIn);
            loaded = _m.PrologueValue(SpirvOp.Load, uint3, variable);
            _builtIns[(int)builtIn] = loaded;
        }

        uint part = _m.PrologueValue(SpirvOp.CompositeExtract, TypeOf(ScalarKind.UInt), loaded, (uint)component);
        var value = new Val(this, _m.PrologueValue(SpirvOp.Bitcast, TypeOf(ScalarKind.Int), part), ScalarKind.Int);
        _builtInValues[(int)builtIn * 3 + component] = value;
        return value;
    }

    // The entry point's own values (built-ins, push constants) are made in its first block: none in a helper function.
    private void InEntry()
    {
        if (_m.InHelper)
        {
            throw new InvalidOperationException($"{_name}: a built-in or push constant inside a helper function (pass it as a parameter).");
        }
    }

    // ------------------------------------------------------------------ constants

    /// <summary>A signed integer constant.</summary>
    public Val Int(int value) => new(this, _m.ConstantInt(value), ScalarKind.Int);

    /// <summary>An unsigned integer constant.</summary>
    public Val UInt(uint value) => new(this, _m.ConstantUInt(value), ScalarKind.UInt);

    /// <summary>A float constant.</summary>
    public Val Float(float value) => new(this, _m.ConstantFloat(value), ScalarKind.Float);

    /// <summary>A boolean constant.</summary>
    public Val Bool(bool value) => new(this, _m.ConstantBool(value), ScalarKind.Bool);

    // ------------------------------------------------------------------ math

    /// <summary>e^x.</summary>
    public Val Exp(Val x) => Ext(Glsl.Exp, x);

    /// <summary>Natural logarithm.</summary>
    public Val Log(Val x) => Ext(Glsl.Log, x);

    /// <summary>Base-2 logarithm.</summary>
    public Val Log2(Val x) => Ext(Glsl.Log2, x);

    /// <summary>tanh as the driver computes it (GLSL.std.450; may lose accuracy or overflow for large |x| on some drivers).</summary>
    public Val Tanh(Val x) => Ext(Glsl.Tanh, x);

    /// <summary>Sine (radians; accurate near zero only, so reduce the argument first).</summary>
    public Val Sin(Val x) => Ext(Glsl.Sin, x);

    /// <summary>Cosine (radians; accurate near zero only, so reduce the argument first).</summary>
    public Val Cos(Val x) => Ext(Glsl.Cos, x);

    /// <summary>Square root.</summary>
    public Val Sqrt(Val x) => Ext(Glsl.Sqrt, x);

    /// <summary>1 / sqrt(x).</summary>
    public Val InverseSqrt(Val x) => Ext(Glsl.InverseSqrt, x);

    /// <summary>x^y.</summary>
    public Val Pow(Val x, Val y) => Ext(Glsl.Pow, x, y);

    /// <summary>Largest integer value not above x.</summary>
    public Val Floor(Val x) => Ext(Glsl.Floor, x);

    /// <summary>x rounded to the nearest integer value, ties to even.</summary>
    public Val RoundEven(Val x) => Ext(Glsl.RoundEven, x);

    /// <summary>
    /// a · b + c as one fused operation, rounded once, on every driver: decorated NoContraction, which GLSL.std.450 gives
    /// fma's single-operation precision (undecorated, a driver may split it into a product and a sum, each rounded, in one
    /// kernel and not in another).
    /// </summary>
    public Val Fma(Val a, Val b, Val c) => Rounded(Ext(Glsl.Fma, a, b, c));

    /// <summary>a + b rounded on its own: never contracted with the multiplication that made b (NoContraction), so every
    /// kernel that adds the same terms in the same order gets the same bits, whatever its driver fuses.</summary>
    public Val AddRounded(Val a, Val b)
    {
        ExpectFloat(a);
        Same(a, b);
        return Rounded(Op(SpirvOp.FAdd, a.Kind, a, b));
    }

    /// <summary>a · b rounded on its own: never fused into the addition it feeds (NoContraction), for sums whose every
    /// term must round the same way in every kernel.</summary>
    public Val MulRounded(Val a, Val b)
    {
        ExpectFloat(a);
        Same(a, b);
        return Rounded(Op(SpirvOp.FMul, a.Kind, a, b));
    }

    /// <summary>
    /// From here on every float operation of this kernel is rounded as written (NoContraction: never fused, split or
    /// reordered by its driver): a row kernel's (VulkanKernels' RowWork), whose row's bits are fixed by its length alone at
    /// every width and through every path. Returns this builder.
    /// </summary>
    public KernelBuilder AsWritten()
    {
        _asWritten = true;
        return this;
    }

    // A float operation's result `value` (op of a and b) as the kernel rounds it (the class's rule): decorated NoContraction
    // when the kernel is rounded as written, when it is a division, or when it is a sum fed a product directly; a product
    // left undecorated is marked, so a sum it feeds is decorated.
    internal Val RoundedFloat(SpirvOp op, Val a, Val b, Val value)
    {
        if (_asWritten || op == SpirvOp.FDiv || op is SpirvOp.FAdd or SpirvOp.FSub && (a.Product || b.Product))
        {
            return Rounded(value);
        }

        return op == SpirvOp.FMul ? new(this, value.Id, value.Kind, product: true) : value;
    }

    // `value` rounded as its own operation: decorated NoContraction. Returns it.
    private Val Rounded(Val value)
    {
        _m.Decorate(value.Id, Decoration.NoContraction);
        return value;
    }

    /// <summary>The index of the highest set bit of an integer (-1 for 0).</summary>
    public Val FindMsb(Val x) => Ext(Glsl.FindUMsb, x);

    /// <summary>An integer's bits in reverse order.</summary>
    public Val BitReverse(Val x) => Op(SpirvOp.BitReverse, x.Kind, x);

    /// <summary>|x| (float or signed int).</summary>
    public Val Abs(Val x) => Ext(IsFloat(x.Kind) ? Glsl.FAbs : Glsl.SAbs, x);

    /// <summary>The larger of two values of the same type.</summary>
    public Val Max(Val a, Val b) => Ext(IsFloat(a.Kind) ? Glsl.FMax : IsUnsigned(a.Kind) ? Glsl.UMax : Glsl.SMax, a, b);

    /// <summary>The smaller of two values of the same type.</summary>
    public Val Min(Val a, Val b) => Ext(IsFloat(a.Kind) ? Glsl.FMin : IsUnsigned(a.Kind) ? Glsl.UMin : Glsl.SMin, a, b);

    /// <summary>x limited to [lo, hi].</summary>
    public Val Clamp(Val x, Val lo, Val hi) => Ext(IsFloat(x.Kind) ? Glsl.FClamp : Glsl.SClamp, x, lo, hi);

    /// <summary>condition ? a : b (both evaluated).</summary>
    public Val Select(Val condition, Val a, Val b)
    {
        Same(a, b);
        return new(this, _m.Value(SpirvOp.Select, TypeOf(a.Kind), condition.Id, a.Id, b.Id), a.Kind);
    }

    private Val Ext(Glsl op, params Val[] args)
    {
        foreach (var a in args)
        {
            Same(args[0], a);
        }

        return new(this, _m.Ext(op, TypeOf(args[0].Kind), [.. args.Select(a => a.Id)]), args[0].Kind);
    }

    // ------------------------------------------------------------------ control flow

    /// <summary>if (condition) then(); else otherwise();</summary>
    public void If(Val condition, Action then, Action? otherwise = null)
    {
        Expect(condition, ScalarKind.Bool);
        uint thenLabel = _m.Id(), merge = _m.Id(), elseLabel = otherwise is null ? merge : _m.Id();
        _m.Code(SpirvOp.SelectionMerge, merge, 0);
        _m.Terminate(SpirvOp.BranchConditional, condition.Id, thenLabel, elseLabel);
        _m.Label(thenLabel);
        then();
        _m.Terminate(SpirvOp.Branch, merge);
        if (otherwise is not null)
        {
            _m.Label(elseLabel);
            otherwise();
            _m.Terminate(SpirvOp.Branch, merge);
        }

        _m.Label(merge);
    }

    /// <summary>for (int i = start; i &lt; end; i += step) body(i); with step 1 when not given.</summary>
    public void For(Val start, Val end, Action<Val> body, Val? step = null)
    {
        Expect(start, ScalarKind.Int);
        var i = Local(start);
        Val by = step ?? Int(1);
        Loop(() => i.V < end, () => body(i.V), () => i.V = i.V + by);
    }

    /// <summary>for (int i = start; i &lt; end; i += step) body(i); with a constant step.</summary>
    public void For(Val start, Val end, int step, Action<Val> body) => For(start, end, body, Int(step));

    /// <summary>while (condition()) body();</summary>
    public void While(Func<Val> condition, Action body) => Loop(condition, body, static () => { });

    // header: merge declaration → condition block: exit or body → body → continue block: next → header.
    private void Loop(Func<Val> condition, Action body, Action next)
    {
        uint header = _m.Id(), test = _m.Id(), bodyLabel = _m.Id(), continueLabel = _m.Id(), merge = _m.Id();
        _m.Terminate(SpirvOp.Branch, header);
        _m.Label(header);
        _m.Code(SpirvOp.LoopMerge, merge, continueLabel, 0);
        _m.Terminate(SpirvOp.Branch, test);
        _m.Label(test);
        var c = condition();
        Expect(c, ScalarKind.Bool);
        _m.Terminate(SpirvOp.BranchConditional, c.Id, bodyLabel, merge);
        _m.Label(bodyLabel);
        body();
        _m.Terminate(SpirvOp.Branch, continueLabel);
        _m.Label(continueLabel);
        next();
        _m.Terminate(SpirvOp.Branch, header);
        _m.Label(merge);
    }

    /// <summary>
    /// barrier(): every invocation of the workgroup waits here, and their workgroup-memory writes before it are visible
    /// after it. Only in control flow that is uniform across the workgroup.
    /// </summary>
    public void Barrier() =>
        _m.Code(SpirvOp.ControlBarrier, _m.ConstantUInt(2), _m.ConstantUInt(2), _m.ConstantUInt(Ordering(0x108)));   // Workgroup, AcquireRelease | WorkgroupMemory

    /// <summary>
    /// <see cref="Barrier"/> that also orders storage-buffer memory: the workgroup's buffer writes before it are visible to
    /// its invocations after it (a buffer written by some invocations, then read or written by others). Uniform control flow only.
    /// </summary>
    public void BufferBarrier() =>
        _m.Code(SpirvOp.ControlBarrier, _m.ConstantUInt(2), _m.ConstantUInt(2), _m.ConstantUInt(Ordering(0x148)));   // + UniformMemory

    /// <summary>
    /// The sum of <paramref name="value"/> over the workgroup's x invocations (a power of two), returned to all of them
    /// through <paramref name="scratch"/> (at least the workgroup width long). Uniform control flow only.
    /// </summary>
    public Val ReduceSum(SharedArray scratch, Val value) => Reduce(scratch, value, (a, b) => a + b);

    /// <summary>The largest <paramref name="value"/> over the workgroup's x invocations (see <see cref="ReduceSum"/>).</summary>
    public Val ReduceMax(SharedArray scratch, Val value) => Reduce(scratch, value, Max);

    // One order whatever the reduction: a tree over the workgroup's invocations whose every level pairs invocation l with
    // l + stride, the strides halving from half the width to 1. Without subgroups every level goes through workgroup
    // memory (a barrier each). With them, the levels whose stride reaches the butterfly (the smallest subgroup the device
    // runs the kernel in, fixed when the kernel is built) still do, and the rest run in each subgroup as a xor butterfly
    // over the same pairs, a shuffle a level and no barrier: float addition is commutative, so every invocation ends with
    // the tree's own bits, at any subgroup size. The subgroup's own reduction (OpGroupNonUniformFAdd) sums in an order the
    // driver picks: a fused kernel and the composed operation it stands for gave different bits (docs/optimization.md
    // rule 86).
    private Val Reduce(SharedArray scratch, Val value, Func<Val, Val, Val> combine)
    {
        if (_localY * _localZ != 1 || (_localX & (_localX - 1)) != 0 || scratch.Length < _localX)
        {
            throw new InvalidOperationException($"{_name}: reductions need a 1-D power-of-two workgroup and scratch as wide.");
        }

        int butterfly = Math.Min(_butterfly, _localX);
        var lane = LocalX;
        scratch[lane] = value;
        Barrier();
        for (int stride = _localX / 2; stride > 0 && stride >= butterfly; stride /= 2)
        {
            int s = stride;
            If(lane < s, () => scratch[lane] = combine(scratch[lane], scratch[lane + s]));
            Barrier();
        }

        if (butterfly == 0)
        {
            var total = scratch[Int(0)];
            Barrier();                                                   // everyone has read it before the scratch is reused
            return total;
        }

        // Each subgroup takes the first butterfly's worth of partials (by its own index, so every subgroup ends with them).
        var acc = Local(scratch[SubgroupLocalId % butterfly]);
        for (int stride = butterfly / 2; stride > 0; stride /= 2)
        {
            acc.V = combine(acc.V, SubgroupShuffleXor(acc.V, (uint)stride));
        }

        var result = acc.V;
        Barrier();                                                       // everyone has read the scratch before it is reused
        return result;
    }

    /// <summary>
    /// The merge of <paramref name="values"/> over the workgroup's x invocations (a power of two) in the pairwise tree of
    /// consecutive invocations: invocation 2i with 2i + 1, then aligned pairs of those, and so on, the lower invocation's
    /// value always the left operand of <paramref name="merge"/> (which need not commute). So the invocations' values
    /// stand for consecutive, aligned parts of a sequence, and the result is the sequence's own tree whatever the width.
    /// Returned to every invocation through <paramref name="scratch"/> (one array per value, each at least the width
    /// long). With subgroups the levels below the butterfly run as xor shuffles over the same pairs (each pair computes
    /// one merge with its operands in order), the rest through workgroup memory. Uniform control flow only.
    /// </summary>
    public Val[] ReducePairwise(SharedArray[] scratch, Val[] values, Func<Val[], Val[], Val[]> merge)
    {
        if (_localY * _localZ != 1 || (_localX & (_localX - 1)) != 0 || scratch.Length != values.Length || scratch.Any(s => s.Length < _localX))
        {
            throw new InvalidOperationException($"{_name}: reductions need a 1-D power-of-two workgroup and scratch as wide for each value.");
        }

        int butterfly = Math.Min(_butterfly, _localX);
        var lane = LocalX;
        var acc = values.Select(v => Local(v)).ToArray();
        for (int stride = 1; stride < butterfly; stride *= 2)
        {
            var other = acc.Select(a => SubgroupShuffleXor(a.V, (uint)stride)).ToArray();
            var upper = (lane & stride).Ne(0);                           // this invocation holds the right operand
            var left = acc.Select((a, i) => Select(upper, other[i], a.V)).ToArray();
            var right = acc.Select((a, i) => Select(upper, a.V, other[i])).ToArray();
            var merged = merge(left, right);
            for (int i = 0; i < acc.Length; i++)
            {
                acc[i].V = merged[i];
            }
        }

        for (int i = 0; i < acc.Length; i++)
        {
            scratch[i][lane] = acc[i].V;
        }

        Barrier();
        for (int stride = Math.Max(butterfly, 1); stride < _localX; stride *= 2)
        {
            int s = stride;
            If((lane & (2 * s - 1)).Eq(0), () =>
            {
                var left = scratch.Select(a => a[lane]).ToArray();
                var right = scratch.Select(a => a[lane + s]).ToArray();
                var merged = merge(left, right);
                for (int i = 0; i < scratch.Length; i++)
                {
                    scratch[i][lane] = merged[i];
                }
            });
            Barrier();
        }

        var result = scratch.Select(a => a[Int(0)]).ToArray();
        Barrier();                                                       // everyone has read the scratch before it is reused
        return result;
    }

    // ------------------------------------------------------------------ the module

    /// <summary>The finished kernel.</summary>
    public SpirvKernel Build()
    {
        if (_push.Count > 0)
        {
            uint[] members = [.. _push.Select(p => TypeOf(p.Kind))];
            _m.TypeStructAs(_pushStruct, members);
            _m.Decorate(_pushStruct, Decoration.Block);
            for (int i = 0; i < _push.Count; i++)
            {
                _m.MemberDecorate(_pushStruct, (uint)i, Decoration.Offset, (uint)(4 * i));
                _m.MemberName(_pushStruct, (uint)i, _push[i].Name);
            }

            _m.Name(_pushStruct, "Push");
            _m.GlobalVariableAs(_pushVariable, _m.TypePointer(StorageClass.PushConstant, _pushStruct), StorageClass.PushConstant);
        }

        // Bindings the kernel only reads are NonWritable (drivers may read them through faster caches), their 16-byte views too.
        for (int i = 0; i < _bindingVariables.Count; i++)
        {
            if ((_writes & (1UL << i)) == 0)
            {
                _m.Decorate(_bindingVariables[i], Decoration.NonWritable);
            }
        }

        DecorateViews();

        var words = _m.Finish((uint)_localX, (uint)_localY, (uint)_localZ);
        var preserved = _m.Finish((uint)_localX, (uint)_localY, (uint)_localZ, infNanPreserved: true);
        return new SpirvKernel(_name, words, _bindingNames.Count, 4 * _push.Count, _localX, _localY, _localZ,
            [.. _bindingNames], [.. _push.Select(p => $"{p.Name}:{p.Kind.ToString().ToLowerInvariant()}")], _writes, _sharedBytes)
        { UsesSubgroups = _m.Declares(61), InfNanWords = preserved, RowLengthWord = _rowLength, RowShareWords = _rowShares };
    }

    // ------------------------------------------------------------------ helpers for Val

    internal uint TypeOf(ScalarKind kind) => kind switch
    {
        ScalarKind.Bool => _m.TypeBool(),
        ScalarKind.Int => _m.TypeInt(true),
        ScalarKind.UInt => _m.TypeInt(false),
        ScalarKind.SByte => _m.TypeInt8(true),
        ScalarKind.Byte => _m.TypeInt8(false),
        ScalarKind.Short => _m.TypeInt16(true),
        ScalarKind.UShort => _m.TypeInt16(false),
        ScalarKind.Long => _m.TypeInt64(true),
        ScalarKind.ULong => _m.TypeInt64(false),
        ScalarKind.Half => HalfType(),
        ScalarKind.Double => _m.TypeDouble(),
        _ => _m.TypeFloat(),
    };

    // The 16-bit float type with its capability (Float16).
    private uint HalfType()
    {
        _m.Capability(9);                                                  // Float16
        return _m.TypeHalf();
    }

    /// <summary>Whether <paramref name="kind"/> is a float type (any width).</summary>
    internal static bool IsFloat(ScalarKind kind) => kind is ScalarKind.Float or ScalarKind.Half or ScalarKind.Double;

    /// <summary>Whether <paramref name="kind"/> is an unsigned integer type (any width).</summary>
    internal static bool IsUnsigned(ScalarKind kind) => kind is ScalarKind.UInt or ScalarKind.Byte or ScalarKind.UShort or ScalarKind.ULong;

    /// <summary>Whether <paramref name="kind"/> is a signed integer type (any width).</summary>
    internal static bool IsSigned(ScalarKind kind) => kind is ScalarKind.Int or ScalarKind.SByte or ScalarKind.Short or ScalarKind.Long;

    /// <summary>The bits of <paramref name="kind"/> (a boolean: 32, as a word).</summary>
    internal static int BitsOf(ScalarKind kind) => kind switch
    {
        ScalarKind.SByte or ScalarKind.Byte => 8,
        ScalarKind.Short or ScalarKind.UShort or ScalarKind.Half => 16,
        ScalarKind.Long or ScalarKind.ULong or ScalarKind.Double => 64,
        _ => 32,
    };

    internal Val Op(SpirvOp op, ScalarKind result, params Val[] operands) =>
        new(this, _m.Value(op, TypeOf(result), [.. operands.Select(o => o.Id)]), result);

    internal static void Same(Val a, Val b)
    {
        if (a.Kind != b.Kind)
        {
            throw new InvalidOperationException($"SPIR-V kernel: {a.Kind} combined with {b.Kind} (convert one first).");
        }
    }

    // A float of any width (float32, float16, float64).
    internal static void ExpectFloat(Val v)
    {
        if (!IsFloat(v.Kind))
        {
            throw new InvalidOperationException($"SPIR-V kernel: expected a float, got {v.Kind}.");
        }
    }

    internal static void Expect(Val v, ScalarKind kind)
    {
        if (v.Kind != kind)
        {
            throw new InvalidOperationException($"SPIR-V kernel: expected {kind}, got {v.Kind}.");
        }
    }

    internal uint BufferElement(uint variable, Val index)
    {
        if (index.Kind is not (ScalarKind.Int or ScalarKind.UInt))
        {
            throw new InvalidOperationException("SPIR-V kernel: buffer index must be an integer.");
        }

        return _m.Value(SpirvOp.AccessChain, _bufferElement, variable, _m.ConstantInt(0), index.Id);
    }

    internal uint SharedElement(uint variable, Val index, StorageClass storage = StorageClass.Workgroup) =>
        _m.Value(SpirvOp.AccessChain, _m.TypePointer(storage, TypeOf(ScalarKind.Float)), variable, index.Id);
}

/// <summary>A 32-bit value computed by a kernel (an SSA id with its type), with C# operators that emit SPIR-V.</summary>
internal readonly struct Val
{
    internal Val(KernelBuilder builder, uint id, ScalarKind kind, bool product = false)
    {
        Builder = builder;
        Id = id;
        Kind = kind;
        Product = product;
    }

    /// <summary>The kernel this value belongs to.</summary>
    public KernelBuilder Builder { get; }

    /// <summary>The SPIR-V result id.</summary>
    public uint Id { get; }

    /// <summary>The value's type.</summary>
    public ScalarKind Kind { get; }

    // A float product its driver may fuse (not decorated NoContraction): a sum it feeds directly is decorated, so it never is.
    internal bool Product { get; }

    // A literal of this value's type (an int literal next to a float value is a float).
    private Val Literal(int v) => Kind switch
    {
        ScalarKind.Float => Builder.Float(v),
        ScalarKind.UInt => Builder.UInt((uint)v),
        ScalarKind.Int => Builder.Int(v),
        ScalarKind.Bool => Builder.Int(v),
        _ => Builder.Constant(Kind, v),
    };

    private Val Literal(float v)
    {
        if (Kind == ScalarKind.Double)
        {
            return Builder.Constant(Kind, v);
        }

        KernelBuilder.Expect(this, ScalarKind.Float);
        return Builder.Float(v);
    }

    private static Val Arith(Val a, Val b, SpirvOp signed, SpirvOp unsigned, SpirvOp floating)
    {
        KernelBuilder.Same(a, b);
        var op = KernelBuilder.IsFloat(a.Kind) ? floating
            : KernelBuilder.IsUnsigned(a.Kind) ? unsigned
            : KernelBuilder.IsSigned(a.Kind) ? signed
            : throw new InvalidOperationException("SPIR-V kernel: arithmetic on a boolean.");
        var value = a.Builder.Op(op, a.Kind, a, b);
        return KernelBuilder.IsFloat(a.Kind) ? a.Builder.RoundedFloat(op, a, b, value) : value;
    }

    private static Val Compare(Val a, Val b, SpirvOp signed, SpirvOp unsigned, SpirvOp floating)
    {
        KernelBuilder.Same(a, b);
        var op = KernelBuilder.IsFloat(a.Kind) ? floating
            : KernelBuilder.IsUnsigned(a.Kind) ? unsigned
            : KernelBuilder.IsSigned(a.Kind) ? signed
            : throw new InvalidOperationException("SPIR-V kernel: ordering booleans.");
        return a.Builder.Op(op, ScalarKind.Bool, a, b);
    }

    public static Val operator +(Val a, Val b) => Arith(a, b, SpirvOp.IAdd, SpirvOp.IAdd, SpirvOp.FAdd);

    public static Val operator -(Val a, Val b) => Arith(a, b, SpirvOp.ISub, SpirvOp.ISub, SpirvOp.FSub);

    public static Val operator *(Val a, Val b) => Arith(a, b, SpirvOp.IMul, SpirvOp.IMul, SpirvOp.FMul);

    public static Val operator /(Val a, Val b) => Arith(a, b, SpirvOp.SDiv, SpirvOp.UDiv, SpirvOp.FDiv);

    /// <summary>Remainder with the sign of the dividend (as in C#).</summary>
    public static Val operator %(Val a, Val b) => Arith(a, b, SpirvOp.SRem, SpirvOp.UMod, SpirvOp.FRem);

    public static Val operator +(Val a, int b) => a + a.Literal(b);

    public static Val operator +(int a, Val b) => b.Literal(a) + b;

    public static Val operator -(Val a, int b) => a - a.Literal(b);

    public static Val operator -(int a, Val b) => b.Literal(a) - b;

    public static Val operator *(Val a, int b) => a * a.Literal(b);

    public static Val operator *(int a, Val b) => b.Literal(a) * b;

    public static Val operator /(Val a, int b) => a / a.Literal(b);

    public static Val operator /(int a, Val b) => b.Literal(a) / b;

    public static Val operator %(Val a, int b) => a % a.Literal(b);

    public static Val operator +(Val a, float b) => a + a.Literal(b);

    public static Val operator +(float a, Val b) => b.Literal(a) + b;

    public static Val operator -(Val a, float b) => a - a.Literal(b);

    public static Val operator -(float a, Val b) => b.Literal(a) - b;

    public static Val operator *(Val a, float b) => a * a.Literal(b);

    public static Val operator *(float a, Val b) => b.Literal(a) * b;

    public static Val operator /(Val a, float b) => a / a.Literal(b);

    public static Val operator /(float a, Val b) => b.Literal(a) / b;

    public static Val operator -(Val a) => KernelBuilder.IsFloat(a.Kind)
        ? a.Builder.Op(SpirvOp.FNegate, a.Kind, a)
        : a.Builder.Op(SpirvOp.SNegate, a.Kind, a);

    public static Val operator <(Val a, Val b) => Compare(a, b, SpirvOp.SLessThan, SpirvOp.ULessThan, SpirvOp.FOrdLessThan);

    public static Val operator >(Val a, Val b) => Compare(a, b, SpirvOp.SGreaterThan, SpirvOp.UGreaterThan, SpirvOp.FOrdGreaterThan);

    public static Val operator <=(Val a, Val b) => Compare(a, b, SpirvOp.SLessThanEqual, SpirvOp.ULessThanEqual, SpirvOp.FOrdLessThanEqual);

    public static Val operator >=(Val a, Val b) => Compare(a, b, SpirvOp.SGreaterThanEqual, SpirvOp.UGreaterThanEqual, SpirvOp.FOrdGreaterThanEqual);

    public static Val operator <(Val a, int b) => a < a.Literal(b);

    public static Val operator >(Val a, int b) => a > a.Literal(b);

    public static Val operator <=(Val a, int b) => a <= a.Literal(b);

    public static Val operator >=(Val a, int b) => a >= a.Literal(b);

    public static Val operator <(Val a, float b) => a < a.Literal(b);

    public static Val operator >(Val a, float b) => a > a.Literal(b);

    public static Val operator <=(Val a, float b) => a <= a.Literal(b);

    public static Val operator >=(Val a, float b) => a >= a.Literal(b);

    /// <summary>Bitwise and of integers, logical and of booleans.</summary>
    public static Val operator &(Val a, Val b) => a.Kind == ScalarKind.Bool
        ? a.Builder.Op(SpirvOp.LogicalAnd, ScalarKind.Bool, a, b)
        : Arith(a, b, SpirvOp.BitwiseAnd, SpirvOp.BitwiseAnd, SpirvOp.BitwiseAnd);

    /// <summary>Bitwise or of integers, logical or of booleans.</summary>
    public static Val operator |(Val a, Val b) => a.Kind == ScalarKind.Bool
        ? a.Builder.Op(SpirvOp.LogicalOr, ScalarKind.Bool, a, b)
        : Arith(a, b, SpirvOp.BitwiseOr, SpirvOp.BitwiseOr, SpirvOp.BitwiseOr);

    public static Val operator ^(Val a, Val b) => Arith(a, b, SpirvOp.BitwiseXor, SpirvOp.BitwiseXor, SpirvOp.BitwiseXor);

    public static Val operator &(Val a, int b) => a & a.Literal(b);

    public static Val operator |(Val a, int b) => a | a.Literal(b);

    public static Val operator ^(Val a, int b) => a ^ a.Literal(b);

    /// <summary>Logical not of a boolean, bitwise not of an integer.</summary>
    public static Val operator !(Val a) => a.Builder.Op(a.Kind == ScalarKind.Bool ? SpirvOp.LogicalNot : SpirvOp.Not, a.Kind, a);

    public static Val operator <<(Val a, int bits) => a.Builder.Op(SpirvOp.ShiftLeftLogical, a.Kind, a, a.Builder.Int(bits));

    /// <summary>Arithmetic shift for signed values, logical for unsigned.</summary>
    public static Val operator >>(Val a, int bits) =>
        a.Builder.Op(KernelBuilder.IsUnsigned(a.Kind) ? SpirvOp.ShiftRightLogical : SpirvOp.ShiftRightArithmetic, a.Kind, a, a.Builder.Int(bits));

    /// <summary>Shift left by a computed amount.</summary>
    public Val ShiftLeft(Val bits) => Builder.Op(SpirvOp.ShiftLeftLogical, Kind, this, bits);

    /// <summary>Shift right (arithmetic for signed values) by a computed amount.</summary>
    public Val ShiftRight(Val bits) => Builder.Op(KernelBuilder.IsUnsigned(Kind) ? SpirvOp.ShiftRightLogical : SpirvOp.ShiftRightArithmetic, Kind, this, bits);

    /// <summary>this == other.</summary>
    public Val Eq(Val other)
    {
        KernelBuilder.Same(this, other);
        var op = KernelBuilder.IsFloat(Kind) ? SpirvOp.FOrdEqual : Kind == ScalarKind.Bool ? SpirvOp.LogicalEqual : SpirvOp.IEqual;
        return Builder.Op(op, ScalarKind.Bool, this, other);
    }

    /// <summary>this == literal.</summary>
    public Val Eq(int other) => Eq(Literal(other));

    /// <summary>this != other.</summary>
    public Val Ne(Val other)
    {
        KernelBuilder.Same(this, other);
        var op = KernelBuilder.IsFloat(Kind) ? SpirvOp.FOrdNotEqual : Kind == ScalarKind.Bool ? SpirvOp.LogicalNotEqual : SpirvOp.INotEqual;
        return Builder.Op(op, ScalarKind.Bool, this, other);
    }

    /// <summary>this != literal.</summary>
    public Val Ne(int other) => Ne(Literal(other));

    /// <summary>The value converted to float (from a signed or unsigned integer, or a float of another width).</summary>
    public Val ToFloat() => Kind switch
    {
        ScalarKind.Float => this,
        ScalarKind.UInt => Builder.Op(SpirvOp.ConvertUToF, ScalarKind.Float, this),
        ScalarKind.Int => Builder.Op(SpirvOp.ConvertSToF, ScalarKind.Float, this),
        _ => Builder.Convert(this, ScalarKind.Float),
    };

    /// <summary>The value converted to a signed integer (floats truncate toward zero; unsigned values keep their bits).</summary>
    public Val ToInt() => Kind switch
    {
        ScalarKind.Int => this,
        ScalarKind.Float => Builder.Op(SpirvOp.ConvertFToS, ScalarKind.Int, this),
        ScalarKind.UInt => Builder.Op(SpirvOp.Bitcast, ScalarKind.Int, this),
        _ => Builder.Convert(this, ScalarKind.Int),
    };

    /// <summary>The value converted to an unsigned integer (floats truncate; signed values keep their bits).</summary>
    public Val ToUInt() => Kind switch
    {
        ScalarKind.UInt => this,
        ScalarKind.Float => Builder.Op(SpirvOp.ConvertFToU, ScalarKind.UInt, this),
        ScalarKind.Int => Builder.Op(SpirvOp.Bitcast, ScalarKind.UInt, this),
        _ => Builder.Convert(this, ScalarKind.UInt),
    };

    /// <summary>The same 32 bits read as a float.</summary>
    public Val AsFloat() => Kind == ScalarKind.Float ? this : Builder.Op(SpirvOp.Bitcast, ScalarKind.Float, this);

    /// <summary>The same 32 bits read as a signed integer.</summary>
    public Val AsInt() => Kind == ScalarKind.Int ? this : Builder.Op(SpirvOp.Bitcast, ScalarKind.Int, this);

    /// <summary>The same 32 bits read as an unsigned integer.</summary>
    public Val AsUInt() => Kind == ScalarKind.UInt ? this : Builder.Op(SpirvOp.Bitcast, ScalarKind.UInt, this);

    /// <summary>Whether a float is NaN.</summary>
    public Val IsNan() => Builder.Op(SpirvOp.IsNan, ScalarKind.Bool, this);
}

/// <summary>A function-local variable: <c>v.V</c> loads it, <c>v.V = x</c> stores.</summary>
internal sealed class Var(KernelBuilder builder, uint pointer, ScalarKind kind)
{
    /// <summary>The variable's type.</summary>
    public ScalarKind Kind => kind;

    /// <summary>The current value (a load), or a new one (a store).</summary>
    public Val V
    {
        get => new(builder, builder.Module.Value(SpirvOp.Load, builder.TypeOf(kind), pointer), kind);
        set
        {
            KernelBuilder.Expect(value, kind);
            builder.Module.Code(SpirvOp.Store, pointer, value.Id);
        }
    }
}

/// <summary>A storage buffer of 32-bit words: <c>b[i]</c> reads or writes word i as a float; <see cref="Int"/> and
/// <see cref="UInt"/> read its bits as integers.</summary>
internal sealed class Buf(KernelBuilder builder, uint variable, int binding)
{
    /// <summary>Word <paramref name="index"/> as a float.</summary>
    public Val this[Val index]
    {
        get => new(builder, builder.Module.Value(SpirvOp.Load, builder.TypeOf(ScalarKind.Float), builder.BufferElement(variable, index)), ScalarKind.Float);
        set
        {
            builder.Written(binding);
            builder.Module.Code(SpirvOp.Store, builder.BufferElement(variable, index), value.AsFloat().Id);
        }
    }

    /// <summary>Word <paramref name="index"/>'s bits as a signed integer.</summary>
    public Val Int(Val index) => this[index].AsInt();

    /// <summary>Word <paramref name="index"/>'s bits as an unsigned integer.</summary>
    public Val UInt(Val index) => this[index].AsUInt();

    /// <summary>
    /// Word <paramref name="index"/> as a float, a load that takes part in the Vulkan memory model's ordering
    /// (NonPrivatePointer): after a device-scope acquire it reads what other workgroups wrote with <see cref="Publish"/>.
    /// </summary>
    public Val Visible(Val index)
    {
        builder.RequireDeviceOrdering();
        return new(builder, builder.OrderedLoad(builder.TypeOf(ScalarKind.Float), builder.BufferElement(variable, index)), ScalarKind.Float);
    }

    /// <summary>
    /// Writes word <paramref name="index"/>, a store that takes part in the Vulkan memory model's ordering
    /// (NonPrivatePointer): a device-scope release after it makes it available to other workgroups.
    /// </summary>
    public void Publish(Val index, Val value)
    {
        builder.RequireDeviceOrdering();
        builder.Written(binding);
        builder.OrderedStore(builder.BufferElement(variable, index), value.AsFloat().Id);
    }

    /// <summary>
    /// Adds <paramref name="value"/> to word <paramref name="index"/> read as an unsigned integer, atomically at device
    /// scope (acquire and release, making the workgroup's earlier storage-buffer writes available and later reads visible):
    /// the word before the add.
    /// </summary>
    public Val AtomicAdd(Val index, Val value)
    {
        if (_words == 0)
        {
            _words = builder.WordView(binding);
        }

        return builder.AtomicAdd(_words, binding, index, value);
    }

    // The binding read as unsigned 32-bit words (SpirV\KernelBuilder.Memory.cs), declared with its first atomic.
    private uint _words;

    // The binding read as 16-byte words (SpirV\KernelBuilder.Integer.cs), declared with its first load.
    private uint _view;

    /// <summary>16-byte word <paramref name="index"/> (words 4·index to 4·index + 3) as four unsigned integers: one 16-byte load.</summary>
    public (Val X, Val Y, Val Z, Val W) UInt4(Val index)
    {
        if (_view == 0)
        {
            _view = builder.Vec4View(binding);
        }

        return builder.LoadVec4(_view, index);
    }

    /// <summary>Writes 16-byte word <paramref name="index"/> (words 4·index to 4·index + 3) from four words' bits: one 16-byte store.</summary>
    public void SetUInt4(Val index, Val x, Val y, Val z, Val w)
    {
        if (_view == 0)
        {
            _view = builder.Vec4View(binding);
        }

        builder.StoreVec4(_view, binding, index, x, y, z, w);
    }
}

/// <summary>A float array in workgroup memory (shared by the workgroup) or function memory (an invocation's own).</summary>
internal sealed class SharedArray(KernelBuilder builder, uint variable, int length, StorageClass storage = StorageClass.Workgroup)
{
    /// <summary>Elements.</summary>
    public int Length => length;

    /// <summary>Element <paramref name="index"/>.</summary>
    public Val this[Val index]
    {
        get => new(builder, storage == StorageClass.Workgroup ? builder.OrderedLoad(builder.TypeOf(ScalarKind.Float), builder.SharedElement(variable, index, storage))
            : builder.Module.Value(SpirvOp.Load, builder.TypeOf(ScalarKind.Float), builder.SharedElement(variable, index, storage)), ScalarKind.Float);
        set
        {
            KernelBuilder.Expect(value, ScalarKind.Float);
            if (storage == StorageClass.Workgroup)
            {
                builder.OrderedStore(builder.SharedElement(variable, index, storage), value.Id);
            }
            else
            {
                builder.Module.Code(SpirvOp.Store, builder.SharedElement(variable, index, storage), value.Id);
            }
        }
    }

    /// <summary>A pointer to element <paramref name="index"/> (where a cooperative matrix is stored).</summary>
    internal uint Pointer(Val index) => builder.SharedElement(variable, index, storage);
}
