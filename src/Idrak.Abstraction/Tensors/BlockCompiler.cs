// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Idrak.Abstraction;

// A BlockCode as running code, made where the runtime can compile (an application compiled ahead of time has its decoders
// written as C# instead: BlockSource).
internal static unsafe class BlockCompiler
{
    [RequiresDynamicCode("Generates the program's vector code.")]
    public static BlockKernel[] Compile(BlockCode code)
    {
        Isa isa = code.Width == 8 ? new Isa256() : new Isa128();
        return [.. code.Parts.Select(part => Compile(code, part, isa))];
    }

    [RequiresDynamicCode("Generates the program's vector code.")]
    private static BlockKernel Compile(BlockCode code, BlockCode.Part part, Isa isa)
    {
        var (nodes, outputs, firstStep, width) = (part.Nodes, part.Outputs, part.First, code.Width);
        var left = nodes.Select(n => n.Uses).ToArray();                    // reads still to come
        var locals = new LocalBuilder?[nodes.Count];
        var method = new DynamicMethod("BlockProgram", null, [typeof(byte*), typeof(float*), typeof(nint), typeof(int**)], typeof(BlockCompiler).Module, skipVisibility: true);
        var il = method.GetILGenerator(1 << 14);
        var free = new Stack<LocalBuilder>();
        Label loop = il.DefineLabel(), end = il.DefineLabel();
        il.MarkLabel(loop);
        il.Emit(OpCodes.Ldarg_2);
        il.Emit(OpCodes.Ldc_I4_0);
        il.Emit(OpCodes.Conv_I);
        il.Emit(OpCodes.Ble, end);
        for (int s = 0; s < outputs.Length; s++)
        {
            Emit(outputs[s]);
            Address(OpCodes.Ldarg_1, (firstStep + s) * width * sizeof(float));
            il.Emit(OpCodes.Call, isa.Store);
        }

        Step(0, code.Bytes);
        Step(1, code.Values * sizeof(float));
        Step(2, -1);
        il.Emit(OpCodes.Br, loop);
        il.MarkLabel(end);
        il.Emit(OpCodes.Ret);
        return method.CreateDelegate<BlockKernel>();

        void Step(short argument, int by)
        {
            il.Emit(OpCodes.Ldarg, argument);
            il.Emit(OpCodes.Ldc_I4, by);
            il.Emit(OpCodes.Conv_I);
            il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Starg, argument);
        }

        void Address(OpCode from, int offset)
        {
            il.Emit(from);
            il.Emit(OpCodes.Ldc_I4, offset);
            il.Emit(OpCodes.Conv_I);
            il.Emit(OpCodes.Add);
        }

        void Read(int offset, int bytes)
        {
            Address(OpCodes.Ldarg_0, offset);
            if (bytes > 1)
            {
                il.Emit(OpCodes.Unaligned, (byte)1);
            }

            il.Emit(bytes switch { 1 => OpCodes.Ldind_U1, 2 => OpCodes.Ldind_U2, _ => OpCodes.Ldind_I4 });
        }

        // The node's vector on the stack: made where it is first needed, and kept in a local while others need it.
        void Emit(int at)
        {
            var node = nodes[at];
            left[at]--;
            if (locals[at] is { } kept)
            {
                il.Emit(OpCodes.Ldloc, kept);
                if (left[at] == 0)
                {
                    free.Push(kept);
                }

                return;
            }

            Make(node);
            if (left[at] > 0 && node.Kind != BlockCode.Kind.Constant)               // a constant is the JIT's to keep
            {
                var local = locals[at] = free.Count > 0 ? free.Pop() : il.DeclareLocal(isa.Vector);
                il.Emit(OpCodes.Dup);
                il.Emit(OpCodes.Stloc, local);
            }
        }

        void Make(BlockCode.Node node)
        {
            switch (node.Kind)
            {
                case BlockCode.Kind.Constant:
                    Constant(node.Lanes!);
                    break;
                case BlockCode.Kind.Broadcast:
                    Read(node.Lanes![0], node.Bytes);
                    il.Emit(OpCodes.Call, isa.Broadcast);
                    break;
                case BlockCode.Kind.Scattered:
                    foreach (int offset in node.Lanes!)
                    {
                        Read(offset, node.Bytes);
                    }

                    il.Emit(OpCodes.Call, isa.Create);
                    break;
                case BlockCode.Kind.Bytes:
                    isa.EmitWindows(il, node.Lanes!, offset => Address(OpCodes.Ldarg_0, offset));
                    break;
                case BlockCode.Kind.Shuffle:
                    Emit(node.A);
                    il.Emit(OpCodes.Call, isa.ToBytes);
                    isa.EmitBytes(il, node.Lanes!);
                    il.Emit(OpCodes.Call, isa.Shuffle);
                    il.Emit(OpCodes.Call, isa.FromBytes);
                    break;
                case BlockCode.Kind.Shift:
                    Emit(node.A);
                    if (Array.TrueForAll(node.Lanes!, v => v == node.Lanes![0]))
                    {
                        il.Emit(OpCodes.Ldc_I4, node.Lanes![0]);
                        il.Emit(OpCodes.Call, isa.Shift(node.Op));
                    }
                    else
                    {
                        Constant(node.Lanes!);
                        il.Emit(OpCodes.Call, isa.ShiftEach(node.Op));
                    }

                    break;
                case BlockCode.Kind.Table:
                    Address(OpCodes.Ldarg_3, node.Bytes * sizeof(nint));
                    il.Emit(OpCodes.Ldind_I);
                    Emit(node.A);
                    if (node.Limit is { } limit)
                    {
                        Constant([.. Enumerable.Repeat(limit, width)]);       // never past the table, whatever the bytes
                        il.Emit(OpCodes.Call, isa.LeastUnsigned);
                    }

                    il.Emit(OpCodes.Call, isa.Lookup);
                    break;
                default:
                    Emit(node.A);
                    bool real = node.Op is BlockOp.FloatAdd or BlockOp.FloatSubtract or BlockOp.FloatMultiply or BlockOp.FloatDivide or BlockOp.FloatLess or BlockOp.ToInt;
                    Real();
                    if (node.B >= 0)
                    {
                        Emit(node.B);
                        Real();
                    }

                    if (node.C >= 0)
                    {
                        Emit(node.C);
                    }

                    il.Emit(OpCodes.Call, node.Op is BlockOp.ShiftLeft or BlockOp.ShiftRight or BlockOp.ShiftRightSigned ? isa.ShiftEach(node.Op) : isa.Operation(node.Op));
                    if (real && node.Op != BlockOp.ToInt || node.Op == BlockOp.ToFloat)
                    {
                        il.Emit(OpCodes.Call, isa.FromFloats);
                    }

                    void Real()
                    {
                        if (real)
                        {
                            il.Emit(OpCodes.Call, isa.ToFloats);
                        }
                    }

                    break;
            }
        }

        void Constant(int[] lanes)
        {
            if (Array.TrueForAll(lanes, v => v == lanes[0]))
            {
                il.Emit(OpCodes.Ldc_I4, lanes[0]);
                il.Emit(OpCodes.Call, isa.Broadcast);
                return;
            }

            foreach (int lane in lanes)
            {
                il.Emit(OpCodes.Ldc_I4, lane);
            }

            il.Emit(OpCodes.Call, isa.Create);
        }
    }

    // ---- The machine's vectors: each operation the method the JIT makes one instruction of.

    private abstract class Isa
    {
        public abstract int Width { get; }

        public abstract Type Vector { get; }

        public required MethodInfo Store, Broadcast, Create, ToBytes, FromBytes, Shuffle, ToFloats, FromFloats, LeastUnsigned, Lookup;

        public required MethodInfo ShiftLeft, ShiftRight, ShiftRightSigned, ShiftLeftEach, ShiftRightEach, ShiftRightSignedEach;

        public required Dictionary<BlockOp, MethodInfo> Operations;

        public MethodInfo Operation(BlockOp op) => Operations.TryGetValue(op, out var method) ? method : throw new NotSupportedException($"No vector operation for {op}.");

        public MethodInfo Shift(BlockOp op) => op switch { BlockOp.ShiftLeft => ShiftLeft, BlockOp.ShiftRight => ShiftRight, _ => ShiftRightSigned };

        public MethodInfo ShiftEach(BlockOp op) => op switch { BlockOp.ShiftLeft => ShiftLeftEach, BlockOp.ShiftRight => ShiftRightEach, _ => ShiftRightSignedEach };

        // The windows' bytes as a vector of integers; `address` puts a window's address on the stack.
        public abstract void EmitWindows(ILGenerator il, int[] windows, Action<int> address);

        public abstract void EmitBytes(ILGenerator il, int[] bytes);

        protected static void Longs(ILGenerator il, int[] bytes)
        {
            for (int i = 0; i < bytes.Length; i += 8)
            {
                ulong value = 0;
                for (int b = 0; b < 8; b++)
                {
                    value |= (ulong)(byte)bytes[i + b] << (8 * b);
                }

                il.Emit(OpCodes.Ldc_I8, (long)value);
            }
        }
    }

    private delegate Vector256<int> LoadInts256(int* from);

    private delegate Vector128<int> LoadInts128(int* from);

    private delegate void Store256(Vector256<int> value, int* to);

    private delegate void Store128(Vector128<int> value, int* to);

    private delegate Vector256<int> Lookup256(int* table, Vector256<int> index);

    private delegate Vector128<int> Lookup128(int* table, Vector128<int> index);

    private sealed class Isa256 : Isa
    {
        private static readonly MethodInfo Load = ((LoadInts256)Vector256.Load).Method, LoadHalf = ((LoadInts128)Vector128.Load).Method,
            Join = ((Func<Vector128<int>, Vector128<int>, Vector256<int>>)Vector256.Create).Method,
            Both = ((Func<Vector128<int>, Vector256<int>>)Vector256.Create).Method,
            Longs4 = ((Func<ulong, ulong, ulong, ulong, Vector256<ulong>>)Vector256.Create).Method,
            LongsToBytes = ((Func<Vector256<ulong>, Vector256<byte>>)Vector256.AsByte).Method;

        public override int Width => 8;

        public override Type Vector => typeof(Vector256<int>);

        [SetsRequiredMembers]
        public Isa256()
        {
            Store = ((Store256)Vector256.Store).Method;
            Broadcast = ((Func<int, Vector256<int>>)Vector256.Create).Method;
            Create = ((Func<int, int, int, int, int, int, int, int, Vector256<int>>)Vector256.Create).Method;
            ToBytes = ((Func<Vector256<int>, Vector256<byte>>)Vector256.AsByte).Method;
            FromBytes = ((Func<Vector256<byte>, Vector256<int>>)Vector256.AsInt32).Method;
            // Every pick is within its own 128 bits (a window), or past them all: zero.
            Shuffle = Avx2.IsSupported ? ((Func<Vector256<byte>, Vector256<byte>, Vector256<byte>>)Avx2.Shuffle).Method : ((Func<Vector256<byte>, Vector256<byte>, Vector256<byte>>)Vector256.Shuffle).Method;
            ToFloats = ((Func<Vector256<int>, Vector256<float>>)Vector256.AsSingle).Method;
            FromFloats = ((Func<Vector256<float>, Vector256<int>>)Vector256.AsInt32).Method;
            LeastUnsigned = ((Func<Vector256<int>, Vector256<int>, Vector256<int>>)Least).Method;
            Lookup = ((Lookup256)Find).Method;
            ShiftLeft = ((Func<Vector256<int>, int, Vector256<int>>)Vector256.ShiftLeft).Method;
            ShiftRight = ((Func<Vector256<int>, int, Vector256<int>>)Vector256.ShiftRightLogical).Method;
            ShiftRightSigned = ((Func<Vector256<int>, int, Vector256<int>>)Vector256.ShiftRightArithmetic).Method;
            ShiftLeftEach = ((Func<Vector256<int>, Vector256<int>, Vector256<int>>)Left).Method;
            ShiftRightEach = ((Func<Vector256<int>, Vector256<int>, Vector256<int>>)Right).Method;
            ShiftRightSignedEach = ((Func<Vector256<int>, Vector256<int>, Vector256<int>>)RightSigned).Method;
            Operations = new()
            {
                [BlockOp.Add] = Ints(Vector256.Add), [BlockOp.Subtract] = Ints(Vector256.Subtract), [BlockOp.Multiply] = Ints(Vector256.Multiply),
                [BlockOp.And] = Ints(Vector256.BitwiseAnd), [BlockOp.Or] = Ints(Vector256.BitwiseOr), [BlockOp.Xor] = Ints(Vector256.Xor),
                [BlockOp.Equal] = Ints(Vector256.Equals), [BlockOp.Less] = Ints(Vector256.LessThan),
                [BlockOp.Select] = ((Func<Vector256<int>, Vector256<int>, Vector256<int>, Vector256<int>>)Vector256.ConditionalSelect).Method,
                [BlockOp.ToFloat] = ((Func<Vector256<int>, Vector256<float>>)Vector256.ConvertToSingle).Method,
                [BlockOp.FloatAdd] = Floats(Vector256.Add), [BlockOp.FloatSubtract] = Floats(Vector256.Subtract), [BlockOp.FloatMultiply] = Floats(Vector256.Multiply),
                [BlockOp.ToInt] = ((Func<Vector256<float>, Vector256<int>>)Avx.ConvertToVector256Int32).Method,
                [BlockOp.FloatDivide] = Floats(Vector256.Divide), [BlockOp.FloatLess] = Floats(Vector256.LessThan),
            };
        }

        public override void EmitWindows(ILGenerator il, int[] windows, Action<int> address)
        {
            address(windows[0]);
            if (windows[1] == windows[0] + 16)
            {
                il.Emit(OpCodes.Call, Load);
            }
            else if (windows[1] == windows[0])
            {
                il.Emit(OpCodes.Call, LoadHalf);
                il.Emit(OpCodes.Call, Both);
            }
            else
            {
                il.Emit(OpCodes.Call, LoadHalf);
                address(windows[1]);
                il.Emit(OpCodes.Call, LoadHalf);
                il.Emit(OpCodes.Call, Join);
            }
        }

        public override void EmitBytes(ILGenerator il, int[] bytes)
        {
            // Avx2.Shuffle reads each byte's low four bits within its own half, and gives zero for one of 128 or more.
            Longs(il, Avx2.IsSupported ? [.. bytes.Select(b => b == 255 ? 255 : b & 15)] : bytes);
            il.Emit(OpCodes.Call, Longs4);
            il.Emit(OpCodes.Call, LongsToBytes);
        }

        private static MethodInfo Ints(Func<Vector256<int>, Vector256<int>, Vector256<int>> operation) => operation.Method;

        private static MethodInfo Floats(Func<Vector256<float>, Vector256<float>, Vector256<float>> operation) => operation.Method;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> Least(Vector256<int> a, Vector256<int> b) => Vector256.Min(a.AsUInt32(), b.AsUInt32()).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> Find(int* table, Vector256<int> index) =>
            Avx2.IsSupported ? Avx2.GatherVector256(table, index, 4)
            : Vector256.Create(Isa128.Find(table, index.GetLower()), Isa128.Find(table, index.GetUpper()));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> Left(Vector256<int> a, Vector256<int> by) => Avx2.IsSupported ? Avx2.ShiftLeftLogicalVariable(a, by.AsUInt32())
            : Vector256.Create(Isa128.Left(a.GetLower(), by.GetLower()), Isa128.Left(a.GetUpper(), by.GetUpper()));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> Right(Vector256<int> a, Vector256<int> by) => Avx2.IsSupported ? Avx2.ShiftRightLogicalVariable(a, by.AsUInt32())
            : Vector256.Create(Isa128.Right(a.GetLower(), by.GetLower()), Isa128.Right(a.GetUpper(), by.GetUpper()));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> RightSigned(Vector256<int> a, Vector256<int> by) => Avx2.IsSupported ? Avx2.ShiftRightArithmeticVariable(a, by.AsUInt32())
            : Vector256.Create(Isa128.RightSigned(a.GetLower(), by.GetLower()), Isa128.RightSigned(a.GetUpper(), by.GetUpper()));
    }

    private sealed class Isa128 : Isa
    {
        private static readonly MethodInfo Load = ((LoadInts128)Vector128.Load).Method,
            Longs2 = ((Func<ulong, ulong, Vector128<ulong>>)Vector128.Create).Method,
            LongsToBytes = ((Func<Vector128<ulong>, Vector128<byte>>)Vector128.AsByte).Method;

        public override int Width => 4;

        public override Type Vector => typeof(Vector128<int>);

        [SetsRequiredMembers]
        public Isa128()
        {
            Store = ((Store128)Vector128.Store).Method;
            Broadcast = ((Func<int, Vector128<int>>)Vector128.Create).Method;
            Create = ((Func<int, int, int, int, Vector128<int>>)Vector128.Create).Method;
            ToBytes = ((Func<Vector128<int>, Vector128<byte>>)Vector128.AsByte).Method;
            FromBytes = ((Func<Vector128<byte>, Vector128<int>>)Vector128.AsInt32).Method;
            Shuffle = ((Func<Vector128<byte>, Vector128<byte>, Vector128<byte>>)Vector128.Shuffle).Method;
            ToFloats = ((Func<Vector128<int>, Vector128<float>>)Vector128.AsSingle).Method;
            FromFloats = ((Func<Vector128<float>, Vector128<int>>)Vector128.AsInt32).Method;
            LeastUnsigned = ((Func<Vector128<int>, Vector128<int>, Vector128<int>>)Least).Method;
            Lookup = ((Lookup128)Find).Method;
            ShiftLeft = ((Func<Vector128<int>, int, Vector128<int>>)Vector128.ShiftLeft).Method;
            ShiftRight = ((Func<Vector128<int>, int, Vector128<int>>)Vector128.ShiftRightLogical).Method;
            ShiftRightSigned = ((Func<Vector128<int>, int, Vector128<int>>)Vector128.ShiftRightArithmetic).Method;
            ShiftLeftEach = ((Func<Vector128<int>, Vector128<int>, Vector128<int>>)Left).Method;
            ShiftRightEach = ((Func<Vector128<int>, Vector128<int>, Vector128<int>>)Right).Method;
            ShiftRightSignedEach = ((Func<Vector128<int>, Vector128<int>, Vector128<int>>)RightSigned).Method;
            Operations = new()
            {
                [BlockOp.Add] = Ints(Vector128.Add), [BlockOp.Subtract] = Ints(Vector128.Subtract), [BlockOp.Multiply] = Ints(Vector128.Multiply),
                [BlockOp.And] = Ints(Vector128.BitwiseAnd), [BlockOp.Or] = Ints(Vector128.BitwiseOr), [BlockOp.Xor] = Ints(Vector128.Xor),
                [BlockOp.Equal] = Ints(Vector128.Equals), [BlockOp.Less] = Ints(Vector128.LessThan),
                [BlockOp.Select] = ((Func<Vector128<int>, Vector128<int>, Vector128<int>, Vector128<int>>)Vector128.ConditionalSelect).Method,
                [BlockOp.ToFloat] = ((Func<Vector128<int>, Vector128<float>>)Vector128.ConvertToSingle).Method,
                [BlockOp.FloatAdd] = Floats(Vector128.Add), [BlockOp.FloatSubtract] = Floats(Vector128.Subtract), [BlockOp.FloatMultiply] = Floats(Vector128.Multiply),
                [BlockOp.ToInt] = ((Func<Vector128<float>, Vector128<int>>)CompiledBlocks.Nearest).Method,
                [BlockOp.FloatDivide] = Floats(Vector128.Divide), [BlockOp.FloatLess] = Floats(Vector128.LessThan),
            };
        }

        public override void EmitWindows(ILGenerator il, int[] windows, Action<int> address)
        {
            address(windows[0]);
            il.Emit(OpCodes.Call, Load);
        }

        public override void EmitBytes(ILGenerator il, int[] bytes)
        {
            Longs(il, bytes);
            il.Emit(OpCodes.Call, Longs2);
            il.Emit(OpCodes.Call, LongsToBytes);
        }

        private static MethodInfo Ints(Func<Vector128<int>, Vector128<int>, Vector128<int>> operation) => operation.Method;

        private static MethodInfo Floats(Func<Vector128<float>, Vector128<float>, Vector128<float>> operation) => operation.Method;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<int> Least(Vector128<int> a, Vector128<int> b) => Vector128.Min(a.AsUInt32(), b.AsUInt32()).AsInt32();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<int> Find(int* table, Vector128<int> index) =>
            Vector128.Create(table[index.GetElement(0)], table[index.GetElement(1)], table[index.GetElement(2)], table[index.GetElement(3)]);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<int> Left(Vector128<int> a, Vector128<int> by) =>
            Avx2.IsSupported ? Avx2.ShiftLeftLogicalVariable(a, by.AsUInt32())
            : System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported ? System.Runtime.Intrinsics.Arm.AdvSimd.ShiftLogical(a, by)
            : Vector128.Create(a.GetElement(0) << by.GetElement(0), a.GetElement(1) << by.GetElement(1), a.GetElement(2) << by.GetElement(2), a.GetElement(3) << by.GetElement(3));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<int> Right(Vector128<int> a, Vector128<int> by) =>
            Avx2.IsSupported ? Avx2.ShiftRightLogicalVariable(a, by.AsUInt32())
            : System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported ? System.Runtime.Intrinsics.Arm.AdvSimd.ShiftLogical(a, -by)
            : Vector128.Create(a.GetElement(0) >>> by.GetElement(0), a.GetElement(1) >>> by.GetElement(1), a.GetElement(2) >>> by.GetElement(2), a.GetElement(3) >>> by.GetElement(3));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector128<int> RightSigned(Vector128<int> a, Vector128<int> by) =>
            Avx2.IsSupported ? Avx2.ShiftRightArithmeticVariable(a, by.AsUInt32())
            : System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported ? System.Runtime.Intrinsics.Arm.AdvSimd.ShiftArithmetic(a, -by)
            : Vector128.Create(a.GetElement(0) >> by.GetElement(0), a.GetElement(1) >> by.GetElement(1), a.GetElement(2) >> by.GetElement(2), a.GetElement(3) >> by.GetElement(3));
    }
}
