// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Idrak.Abstraction.Devices.Cpu;

// Stored operands read a value at a time in registers: a norm's gain, a layer norm's gain and shift, a bias, a group's
// scale and shift, a convolution's filters, kept as their checkpoint stores them. An operand of a type whose blocks are one
// value of 1, 2 or 4 bytes with no scale or minimum, which the described lane's float read reads (DescribedMode.Single: a
// 16-bit float by its bits, a 16-bit integer, a byte's code through its numbers, float32; its code offset added), is made
// float32 in registers where an operation's step uses it (its element read, ISingleRead), never read into a buffer;
// float32's own words are read by the same read (SingleRead), so an operation over stored operands of two types takes
// each through its own. Decided from the description alone.
internal sealed unsafe partial class CpuBackend
{
    /// <summary>An operation run with a stored operand's element read (Run's TR): <see cref="WithElementRead{TU}(Storage, ref TU)"/>.</summary>
    private interface IElementUser
    {
        bool Run<TR>(TR read) where TR : struct, ISingleRead;
    }

    /// <summary>
    /// Runs <paramref name="user"/> with the element read of <paramref name="s"/>'s values (float32's own words by
    /// SingleRead); false, nothing run, where its type is not read so (its values need float64, or its blocks are not one
    /// value of 1, 2 or 4 bytes the described lane's float read reads).
    /// </summary>
    private static bool WithElementRead<TU>(Storage s, ref TU user) where TU : struct, IElementUser =>
        NativeFloats(s) ? user.Run(new SingleRead()) : WithElementRead(s.Type, ref user);

    /// <summary><see cref="WithElementRead{TU}(Storage, ref TU)"/> for values of <paramref name="type"/> (not float32's own words).</summary>
    private static bool WithElementRead<TU>(IElementType type, ref TU user) where TU : struct, IElementUser
    {
        if (WideValues(type) || type.Description is not { Values: 1, Group: 1 } d || d.Scales is { Count: > 0 } || d.Mins is { Count: > 0 }
            || d.CpuPlan is not { Mode: DescribedMode.Single } plan)
        {
            return false;
        }

        float code = (float)d.CodeOffset;
        return plan.Wide switch
        {
            WideRead.Half when plan.Half16 is { Shift: 16, Times: 1f, Special: 0, SignShift: 16 } => Offset(ref user, new HighHalfRead(), code),
            WideRead.Half when HalfVectors.Scales(plan.Half16) => Offset(ref user, new ScaledHalfRead<No>(plan.Half16Vectors, plan.Half16), code),
            WideRead.Half => Offset(ref user, new HalfRead(plan.Half16), code),
            WideRead.Short => Offset(ref user, new ShortRead(d.Code.Signed), code),
            WideRead.Table when d.Bytes == 1 => user.Run(new TableRead(plan.CodeValues)),
            WideRead.Single => Offset(ref user, new SingleRead(), code),
            _ => false,
        };

        static bool Offset<TR>(ref TU user, TR read, float code) where TR : struct, ISingleRead =>
            code == 0f ? user.Run(read) : user.Run(new SingleOffset<TR>(read, code));
    }

    /// <summary>Whether the CPU reads <paramref name="s"/>'s values a value at a time in registers (<see cref="WithElementRead{TU}(Storage, ref TU)"/>).</summary>
    internal static bool ElementReadable(Storage s)
    {
        var probe = new ElementProbe();
        return WithElementRead(s, ref probe);
    }

    private readonly struct ElementProbe : IElementUser
    {
        public bool Run<TR>(TR read) where TR : struct, ISingleRead => true;
    }

    /// <summary>Whether a stored operand is of a type other than float32's own words (read through its element read then).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool StoredOperand(Storage? s) => s is not null && !NativeFloats(s);

    /// <summary>
    /// The machine's instructions for the element reads' vector forms (x86's AVX2 where the CPU has it, else the portable
    /// ones), the type of their operations: the user's run over them.
    /// </summary>
    private interface IMachineUser
    {
        bool Run<TI>() where TI : struct, IInstructions;
    }

    private static bool OnMachine<TU>(ref TU user) where TU : struct, IMachineUser =>
        Avx2.IsSupported ? user.Run<Avx2Instructions>() : user.Run<PortableInstructions>();

    /// <summary>A row kernel's vector of <typeparamref name="TV"/> stored values from <paramref name="at"/>, made float32 in registers by <paramref name="read"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TV StoredLoad<TV, TR, TI>(TR read, byte* at) where TV : unmanaged where TR : struct, ISingleRead where TI : struct, IInstructions =>
        typeof(TV) == typeof(Vector512<float>) ? Unsafe.BitCast<Vector512<float>, TV>(Vector512.Create(read.Eight<TI>(at), read.Eight<TI>(at + 8 * TR.Bytes)))
        : typeof(TV) == typeof(Vector256<float>) ? Unsafe.BitCast<Vector256<float>, TV>(read.Eight<TI>(at))
        : typeof(TV) == typeof(Vector128<float>) ? Unsafe.BitCast<Vector128<float>, TV>(read.Four<TI>(at))
        : Unsafe.BitCast<float, TV>(read.One(at));

    /// <summary>A vector operand a row kernel reads by element index: <see cref="At{TV, TF}"/> the step's values, <see cref="One"/> a value.</summary>
    private interface IVectorRead
    {
        TV At<TV, TF>(nint i) where TV : unmanaged where TF : struct, IFloats<TV>;

        float One(nint i);
    }

    /// <summary>A vector operand of float32's own words, read where they lie (the operations' float32 path).</summary>
    private readonly struct FloatVector(float* values) : IVectorRead
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public TV At<TV, TF>(nint i) where TV : unmanaged where TF : struct, IFloats<TV> => TF.Load(values + i);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public float One(nint i) => values[i];
    }

    /// <summary>A stored vector operand read through its element read <typeparamref name="TR"/> at use, by the instructions <typeparamref name="TI"/>.</summary>
    private readonly struct StoredVector<TR, TI>(byte* values, TR read) : IVectorRead where TR : struct, ISingleRead where TI : struct, IInstructions
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public TV At<TV, TF>(nint i) where TV : unmanaged where TF : struct, IFloats<TV> => StoredLoad<TV, TR, TI>(read, values + i * TR.Bytes);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public float One(nint i) => read.One(values + i * TR.Bytes);
    }

    /// <summary>
    /// Runs <paramref name="user"/> with <paramref name="s"/>'s vector read (<see cref="StoredVector{TR, TI}"/> over its
    /// element read, by the machine's instructions); false where its type is not read so.
    /// </summary>
    private static bool WithVector<TU>(Storage s, byte* values, ref TU user) where TU : struct, IVectorUser
    {
        var bridge = new VectorBridge<TU>(values, user);
        bool ran = WithElementRead(s, ref bridge);
        user = bridge.User;
        return ran;
    }

    /// <summary><see cref="WithVector{TU}(Storage, byte*, ref TU)"/> for values of <paramref name="type"/> (not float32's own words).</summary>
    private static bool WithVector<TU>(IElementType type, byte* values, ref TU user) where TU : struct, IVectorUser
    {
        var bridge = new VectorBridge<TU>(values, user);
        bool ran = WithElementRead(type, ref bridge);
        user = bridge.User;
        return ran;
    }

    /// <summary>An operation run with a stored vector operand's read (Run's TG).</summary>
    private interface IVectorUser
    {
        bool Run<TG>(TG vector) where TG : struct, IVectorRead;
    }

    private struct VectorBridge<TU>(byte* values, TU user) : IElementUser where TU : struct, IVectorUser
    {
        public TU User = user;

        public bool Run<TR>(TR read) where TR : struct, ISingleRead
        {
            var machine = new VectorMachine<TU, TR>(values, read, User);
            bool ran = OnMachine(ref machine);
            User = machine.User;
            return ran;
        }
    }

    private struct VectorMachine<TU, TR>(byte* values, TR read, TU user) : IMachineUser where TU : struct, IVectorUser where TR : struct, ISingleRead
    {
        public TU User = user;

        public bool Run<TI>() where TI : struct, IInstructions => User.Run(new StoredVector<TR, TI>(values, read));
    }
}
