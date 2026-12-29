// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Tests.Gcn;

/// <summary>
/// The float arithmetic of gfx9's vector ALU as the interpreter models it. Adds, multiplies, fused multiply-adds,
/// conversions and square roots round as IEEE 754 does (round to nearest even), as the hardware does. The
/// transcendentals the hardware computes to about 1 ULP are computed in double precision and rounded once:
/// v_exp_f32 is 2^x, v_log_f32 log2(x), v_sin_f32 and v_cos_f32 take revolutions (sin(2πx)), v_rcp_f32 1/x,
/// v_rsq_f32 1/√x; a kernel's result may so differ from the device's by about an ULP per such step, which the
/// device-against-CPU tolerance covers. v_mad_f32 and v_mac_f32 round the product before the add and flush
/// denormals, as gfx9 does.
/// <para>
/// With <see cref="Inexact"/> those seven err as the hardware may, so that two kernels claimed equal bit for bit are
/// proven to take the same instructions on the same values, not only the same mathematics. The error is a fixed function
/// of the instruction and its input's bits: other inputs err otherwise, one input always alike, on every machine.
/// </para>
/// <para>
/// What is allowed, from LLVM 21's AMDGPU backend (no accuracy is taken from a card): v_rcp_f32 and v_rsq_f32 "do not
/// support denormals", with "a worst case error of 1 ulp" by AMD's documentation (AMDGPUCodeGenPrepare.cpp,
/// optimizeWithRcp); v_sqrt_f32, "the raw instruction is 1 ulp" (there, visitSqrt); v_exp_f32 and v_log_f32, "1ULP
/// accuracy for float", no denormal inputs (AMDGPUUsage.rst, llvm.exp2 and llvm.log2). So an exact value that is no
/// float gives either of the two floats around it (each less than 1 ulp away), an exact one itself, and denormal inputs
/// and results are zeros of their sign. For v_sin_f32 and v_cos_f32 no bound is documented there; published measurements
/// of a card give an absolute error of about 2^-23 near their zeros, so they are taken wrong by up to 2^-23, absolutely.
/// </para>
/// </summary>
/// <remarks>
/// 2^x, log2 x, sin and cos are the interpreter's own series in double precision (exact reductions, a fixed number of
/// terms), not the C runtime's: the runtime's pow, log2, sin and cos differ between platforms in their last bits, which
/// a rounding to float32 now and then keeps, and a kernel's outputs pinned bit for bit must be the same on every machine
/// (rule 70). Reciprocals and square roots are IEEE operations, the same everywhere.
/// </remarks>
internal static class GcnFloat
{
    internal static float F(ulong bits) => BitConverter.UInt32BitsToSingle((uint)bits);

    internal static ulong B(float value) => BitConverter.SingleToUInt32Bits(value);

    internal static double D(ulong bits) => BitConverter.UInt64BitsToDouble(bits);

    internal static ulong B(double value) => BitConverter.DoubleToUInt64Bits(value);

    internal static Half H(ulong bits) => BitConverter.UInt16BitsToHalf((ushort)bits);

    internal static ulong B(Half value) => BitConverter.HalfToUInt16Bits(value);

    // Follows a test into whatever threads it starts.
    private static readonly AsyncLocal<bool?> s_inexact = new();

    private static readonly bool s_inexactRun = Environment.GetEnvironmentVariable("IDRAK_GCN_INEXACT") == "1";

    /// <summary>
    /// Whether the approximate instructions err as the hardware may (see the class): for what a test runs through
    /// <see cref="RunInexact"/>, or for the whole run with IDRAK_GCN_INEXACT=1.
    /// </summary>
    internal static bool Inexact => s_inexact.Value ?? s_inexactRun;

    /// <summary>Whether an approximate instruction has run since this was last set false (a second run with them inexact proves nothing without one).</summary>
    internal static bool Approximated { get; set; }

    /// <summary>Runs <paramref name="run"/> with <see cref="Inexact"/> on.</summary>
    internal static void RunInexact(Action run)
    {
        bool? before = s_inexact.Value;
        s_inexact.Value = true;
        try
        {
            run();
        }
        finally
        {
            s_inexact.Value = before;
        }
    }

    // The instructions' own streams of errors.
    private const uint RcpErrors = 1, RsqErrors = 2, SqrtErrors = 3, ExpErrors = 4, LogErrors = 5, SinErrors = 6, CosErrors = 7;

    // 32 even bits of the instruction and its input (a bijection of the input for each instruction: Murmur3's finalizer).
    private static uint ErrorBits(float x, uint instruction)
    {
        uint h = BitConverter.SingleToUInt32Bits(x) ^ (instruction * 0x9E3779B9u);
        h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
        h = (h ^ (h >> 13)) * 0xC2B2AE35u;
        return h ^ (h >> 16);
    }

    // A value of an instruction right to 1 ulp: rounded to nearest, or with Inexact either float around it, by the input.
    private static float Rounded(double exact, float x, uint instruction)
    {
        float nearest = (float)exact;
        Approximated = true;
        if (!Inexact)
        {
            return nearest;
        }

        if (nearest != exact && float.IsFinite(nearest) && (ErrorBits(x, instruction) & 1) != 0)
        {
            float other = nearest < exact ? MathF.BitIncrement(nearest) : MathF.BitDecrement(nearest);
            nearest = float.IsFinite(other) ? other : nearest;
        }

        return Flush(nearest);
    }

    // The input of an instruction that reads no denormals.
    private static float Input(float x) => Inexact ? Flush(x) : x;

    // A sine or cosine, with Inexact off by up to 2^-23 of 1 (never past ±1; a zero stays one).
    private static float Turned(double exact, float x, uint instruction)
    {
        Approximated = true;
        return !Inexact || exact == 0 ? (float)exact : (float)Math.Clamp(exact + (ErrorBits(x, instruction) / (double)uint.MaxValue * 2 - 1) * Math.ScaleB(1, -23), -1, 1);
    }

    /// <summary>A denormal flushed to a zero of its sign.</summary>
    internal static float Flush(float x) => float.IsSubnormal(x) ? (float.IsNegative(x) ? -0f : 0f) : x;

    internal static float Quiet(float x) => BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(x) | 0x00400000);

    /// <summary>IEEE minNum (IEEE mode): a NaN operand yields the other; -0 is less than +0.</summary>
    internal static float Min(float a, float b)
    {
        if (float.IsNaN(a))
        {
            return float.IsNaN(b) ? Quiet(a) : b;
        }

        if (float.IsNaN(b))
        {
            return a;
        }

        if (a == b)
        {
            return float.IsNegative(a) ? a : b;
        }

        return a < b ? a : b;
    }

    internal static float Max(float a, float b)
    {
        if (float.IsNaN(a))
        {
            return float.IsNaN(b) ? Quiet(a) : b;
        }

        if (float.IsNaN(b))
        {
            return a;
        }

        if (a == b)
        {
            return float.IsNegative(a) ? b : a;
        }

        return a > b ? a : b;
    }

    internal static double Min(double a, double b) => double.IsNaN(a) ? b : double.IsNaN(b) ? a : a == b ? (double.IsNegative(a) ? a : b) : Math.Min(a, b);

    internal static double Max(double a, double b) => double.IsNaN(a) ? b : double.IsNaN(b) ? a : a == b ? (double.IsNegative(a) ? b : a) : Math.Max(a, b);

    /// <summary>v_med3_f32: the middle value; with a NaN, the least of the three (as min3).</summary>
    internal static float Med3(float a, float b, float c)
    {
        if (float.IsNaN(a) || float.IsNaN(b) || float.IsNaN(c))
        {
            return Min(Min(a, b), c);
        }

        float max = Max(Max(a, b), c);
        return max == a ? Max(b, c) : max == b ? Max(a, c) : Max(a, b);
    }

    internal static float Mad(float a, float b, float c) => Flush(Flush(Flush(a) * Flush(b)) + Flush(c));

    internal static float MulLegacy(float a, float b) => a == 0 || b == 0 ? 0f : a * b;

    internal static float Exp(float x) => Rounded(Exp2(Input(x)), x, ExpErrors);

    internal static float Log(float x)
    {
        float v = Input(x);
        return v == 0 ? float.NegativeInfinity : v < 0 ? float.NaN : Rounded(Log2(v), x, LogErrors);
    }

    internal static float Sin(float x) => float.IsFinite(x) ? Turned(SinTurns(x - Math.Round((double)x)), x, SinErrors) : float.NaN;

    internal static float Cos(float x) => float.IsFinite(x) ? Turned(SinTurns(0.25 - Math.Abs(x - Math.Round((double)x))), x, CosErrors) : float.NaN;

    private const double Ln2 = 0.6931471805599453;

    // 2^x for a float x: 2^⌊x⌋ exactly (ScaleB), times e^(f·ln 2) for the fraction f ∈ [0, 1) by its Taylor series to
    // 1e-18 (30 terms, in a fixed order).
    internal static double Exp2(double x)
    {
        if (double.IsNaN(x))
        {
            return x;
        }

        if (x >= 1024)
        {
            return double.PositiveInfinity;
        }

        if (x <= -1100)
        {
            return 0;
        }

        double whole = Math.Floor(x), t = (x - whole) * Ln2, term = 1, sum = 1;
        for (int k = 1; k <= 30; k++)
        {
            term *= t / k;
            sum += term;
        }

        return Math.ScaleB(sum, (int)whole);
    }

    // log2 x for x > 0: x = m · 2^e with m ∈ [√½, √2) from its bits, ln m = 2 · atanh(s), s = (m − 1) / (m + 1), by the
    // series of atanh (|s| ≤ 0.172: 40 terms), in a fixed order.
    internal static double Log2(double x)
    {
        if (double.IsNaN(x) || double.IsPositiveInfinity(x))
        {
            return x;
        }

        int e = Math.ILogB(x);
        double m = Math.ScaleB(x, -e);
        if (m > 1.4142135623730951)
        {
            m /= 2;
            e++;
        }

        double s = (m - 1) / (m + 1), s2 = s * s, power = s, sum = 0;
        for (int k = 0; k < 40; k++)
        {
            sum += power / (2 * k + 1);
            power *= s2;
        }

        return e + 2 * sum / Ln2;
    }

    // sin(2πr) for r ∈ [-0.5, 0.75] (exact differences of a float and a whole number): folded to |2πr| ≤ π/2, then the
    // Taylor series (24 terms), in a fixed order.
    internal static double SinTurns(double r)
    {
        if (r > 0.25)
        {
            r = 0.5 - r;                                                    // sin(π − a) = sin a
        }
        else if (r < -0.25)
        {
            r = -0.5 - r;
        }

        double a = 2 * Math.PI * r, a2 = a * a, term = a, sum = a;
        for (int k = 1; k <= 24; k++)
        {
            term *= -a2 / ((2 * k) * (2 * k + 1));
            sum += term;
        }

        return sum;
    }

    internal static float Rcp(float x) => Rounded(1.0 / Input(x), x, RcpErrors);

    internal static float Rsq(float x) => Rounded(1.0 / Math.Sqrt(Input(x)), x, RsqErrors);

    internal static float Sqrt(float x) => Rounded(Math.Sqrt(Input(x)), x, SqrtErrors);

    internal static float Fract(float x)
    {
        if (float.IsNaN(x))
        {
            return x;
        }

        if (float.IsInfinity(x))
        {
            return float.NaN;
        }

        return Math.Min(x - MathF.Floor(x), BitConverter.UInt32BitsToSingle(0x3F7FFFFF));
    }

    internal static double Fract(double x) => double.IsNaN(x) ? x : double.IsInfinity(x) ? double.NaN : Math.Min(x - Math.Floor(x), BitConverter.UInt64BitsToDouble(0x3FEFFFFFFFFFFFFF));

    internal static float Ldexp(float x, int e) => MathF.ScaleB(x, Math.Clamp(e, -1000, 1000));

    internal static int Exponent(float x) => (int)(BitConverter.SingleToUInt32Bits(x) >> 23 & 0xFF);

    internal static int FrexpExp(float x) => float.IsFinite(x) && x != 0 ? MathF.ILogB(x) + 1 : 0;

    internal static float FrexpMant(float x) => float.IsFinite(x) && x != 0 ? MathF.ScaleB(x, -FrexpExp(x)) : x;

    internal static int FrexpExp(double x) => double.IsFinite(x) && x != 0 ? Math.ILogB(x) + 1 : 0;

    internal static double FrexpMant(double x) => double.IsFinite(x) && x != 0 ? Math.ScaleB(x, -FrexpExp(x)) : x;

    /// <summary>A float32 to int32: truncated toward zero, saturated, NaN to 0.</summary>
    internal static int ToInt(double x) => double.IsNaN(x) ? 0 : x >= int.MaxValue ? int.MaxValue : x <= int.MinValue ? int.MinValue : (int)Math.Truncate(x);

    internal static uint ToUInt(double x) => double.IsNaN(x) || x <= 0 ? 0 : x >= uint.MaxValue ? uint.MaxValue : (uint)Math.Truncate(x);

    internal static ushort ToUShort(double x) => double.IsNaN(x) || x <= 0 ? (ushort)0 : x >= ushort.MaxValue ? ushort.MaxValue : (ushort)Math.Truncate(x);

    internal static short ToShort(double x) => double.IsNaN(x) ? (short)0 : x >= short.MaxValue ? short.MaxValue : x <= short.MinValue ? short.MinValue : (short)Math.Truncate(x);

    /// <summary>A float32 to float16 rounded toward zero (v_cvt_pkrtz_f16_f32).</summary>
    internal static Half ToHalfTowardZero(float x)
    {
        if (float.IsNaN(x) || float.IsInfinity(x))
        {
            return (Half)x;
        }

        var h = (Half)x;
        if (Half.IsInfinity(h) || Math.Abs((float)h) > Math.Abs(x))
        {
            ushort bits = BitConverter.HalfToUInt16Bits(h);
            bits = Half.IsInfinity(h) ? (ushort)((bits & 0x8000) | 0x7BFF) : (ushort)(bits - 1);
            return BitConverter.UInt16BitsToHalf(bits);
        }

        return h;
    }

    /// <summary>
    /// v_div_scale_f32 (ISA pseudocode): scales the numerator or the denominator (S0 is one of them; S1 the denominator,
    /// S2 the numerator) by 2^±64 so the division in between stays in range; the flag (VCC's lane) asks v_div_fmas_f32 to
    /// undo a scale of the quotient.
    /// </summary>
    internal static float DivScale(float s0, float s1, float s2, out bool flag)
    {
        flag = false;
        if (s2 == 0 || s1 == 0)
        {
            return float.NaN;
        }

        if (Exponent(s2) - Exponent(s1) >= 96)
        {
            flag = true;
            return s0 == s1 ? MathF.ScaleB(s0, 64) : s0;
        }

        if (float.IsSubnormal(s1))
        {
            return MathF.ScaleB(s0, 64);
        }

        if (float.IsSubnormal((float)(1.0 / s1)) && float.IsSubnormal(s2 / s1))
        {
            // The reference's pseudocode reads ldexp(S0, 64) here, which overflows every such denominator (1/S1 is a
            // denormal only past 2^126) and would make LLVM's 1 / 2.7e38 infinite; its comment ("only scale the
            // denominator") and v_div_fmas's 2^-64 for a small quotient mean the denominator scaled down.
            flag = true;
            return s0 == s1 ? MathF.ScaleB(s0, -64) : s0;
        }

        if (float.IsSubnormal((float)(1.0 / s1)))
        {
            return MathF.ScaleB(s0, -64);
        }

        if (float.IsSubnormal(s2 / s1))
        {
            flag = true;
            return s0 == s2 ? MathF.ScaleB(s0, 64) : s0;
        }

        if (Exponent(s2) <= 23)
        {
            return MathF.ScaleB(s0, 64);
        }

        return s0;
    }

    /// <summary>v_div_fmas_f32: fma(S0, S1, S2), and with the flag the quotient's scale undone (2^64 when S2 is large, else 2^-64).</summary>
    internal static float DivFmas(float s0, float s1, float s2, bool flag)
    {
        float fma = MathF.FusedMultiplyAdd(s0, s1, s2);
        return flag ? MathF.ScaleB(fma, Exponent(s2) >= 127 ? 64 : -64) : fma;
    }

    /// <summary>v_div_fixup_f32 (ISA pseudocode): the special cases of S2 / S1 (NaN, zero, infinity), else S0 with the quotient's sign.</summary>
    internal static float DivFixup(float s0, float s1, float s2)
    {
        bool negative = float.IsNegative(s1) ^ float.IsNegative(s2);
        if (float.IsNaN(s2))
        {
            return Quiet(s2);
        }

        if (float.IsNaN(s1))
        {
            return Quiet(s1);
        }

        if (s1 == 0 && s2 == 0 || float.IsInfinity(s1) && float.IsInfinity(s2))
        {
            return float.NaN;
        }

        if (s1 == 0 || float.IsInfinity(s2))
        {
            return negative ? float.NegativeInfinity : float.PositiveInfinity;
        }

        if (float.IsInfinity(s1) || s2 == 0)
        {
            return negative ? -0f : 0f;
        }

        float magnitude = float.IsNaN(s0) ? float.PositiveInfinity : Math.Abs(s0);
        return negative ? -magnitude : magnitude;
    }

    internal static double DivScale(double s0, double s1, double s2, out bool flag)
    {
        flag = false;
        if (s2 == 0 || s1 == 0)
        {
            return double.NaN;
        }

        int e1 = (int)(BitConverter.DoubleToUInt64Bits(s1) >> 52 & 0x7FF), e2 = (int)(BitConverter.DoubleToUInt64Bits(s2) >> 52 & 0x7FF);
        if (e2 - e1 >= 768)
        {
            flag = true;
            return s0 == s1 ? Math.ScaleB(s0, 128) : s0;
        }

        if (double.IsSubnormal(s1))
        {
            return Math.ScaleB(s0, 128);
        }

        if (double.IsSubnormal(1.0 / s1) && double.IsSubnormal(s2 / s1))
        {
            flag = true;
            return s0 == s1 ? Math.ScaleB(s0, 128) : s0;
        }

        if (double.IsSubnormal(1.0 / s1))
        {
            return Math.ScaleB(s0, -128);
        }

        if (double.IsSubnormal(s2 / s1))
        {
            flag = true;
            return s0 == s2 ? Math.ScaleB(s0, 128) : s0;
        }

        return e2 <= 53 ? Math.ScaleB(s0, 128) : s0;
    }

    internal static double DivFmas(double s0, double s1, double s2, bool flag)
    {
        double fma = Math.FusedMultiplyAdd(s0, s1, s2);
        int e = (int)(BitConverter.DoubleToUInt64Bits(s2) >> 52 & 0x7FF);
        return flag ? Math.ScaleB(fma, e >= 1023 ? 128 : -128) : fma;
    }

    internal static double DivFixup(double s0, double s1, double s2)
    {
        bool negative = double.IsNegative(s1) ^ double.IsNegative(s2);
        if (double.IsNaN(s2) || double.IsNaN(s1))
        {
            return double.IsNaN(s2) ? s2 : s1;
        }

        if (s1 == 0 && s2 == 0 || double.IsInfinity(s1) && double.IsInfinity(s2))
        {
            return double.NaN;
        }

        if (s1 == 0 || double.IsInfinity(s2))
        {
            return negative ? double.NegativeInfinity : double.PositiveInfinity;
        }

        if (double.IsInfinity(s1) || s2 == 0)
        {
            return negative ? -0.0 : 0.0;
        }

        double magnitude = double.IsNaN(s0) ? double.PositiveInfinity : Math.Abs(s0);
        return negative ? -magnitude : magnitude;
    }

    /// <summary>v_cmp_class: which of the ten classes (signaling NaN, quiet NaN, -inf, -normal, -denormal, -0, +0, +denormal, +normal, +inf) the value is in.</summary>
    internal static int Class(double x, bool signaling)
    {
        if (double.IsNaN(x))
        {
            return signaling ? 0 : 1;
        }

        bool negative = double.IsNegative(x);
        if (double.IsInfinity(x))
        {
            return negative ? 2 : 9;
        }

        if (x == 0)
        {
            return negative ? 5 : 6;
        }

        return negative ? 3 : 8;
    }
}
