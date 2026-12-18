// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

/// <summary>
/// Generates the PTX (NVIDIA's virtual instruction set) for every kernel the CUDA backend uses.
/// The driver JIT-compiles this text for the installed CUDA device when the module is loaded, so the
/// library needs neither nvcc nor NVRTC nor any precompiled CUDA binaries.
/// </summary>
internal static partial class PtxKernels
{
    // The shapes the PTX is being generated for (KernelShapes; set by MainModule on the generating thread).
    [ThreadStatic]
    private static KernelShapes? t_shapes;

    private static KernelShapes Shapes => t_shapes ?? KernelShapes.Default;

    /// <summary>Threads per block for 1-D kernels (KernelShapes.BlockSize). The reduction in <c>sum_f32</c> is unrolled for exactly this size.</summary>
    private static int BlockSize => Shapes.BlockSize;

    /// <summary>Tile edge of the shared-memory matrix multiply; blocks are Tile x Tile threads.</summary>
    public const int Tile = 16;

    private const string One = "0f3F800000";
    private const string Zero = "0f00000000";

    public static readonly string[] Names =
    [
        "fill_f32", "affine_f32", "axpy_f32", "muladd_f32",
        "add_f32", "sub_f32", "mul_f32",
        "sigmoid_f32", "tanh_f32", "relu_f32", "square_f32", "abs_f32",
        "sigmoid_bwd_f32", "tanh_bwd_f32", "relu_bwd_f32", "square_bwd_f32", "abs_bwd_f32", "dropout_f32", "add_dropout_f32",
        "add_rowvec_f32", "add_scalar_f32", "sum_rows_f32", "sum_f32",
        "sgd_momentum_f32", "adam_f32", "matmul_f32", "clip_factor_f32",
    ];

    /// <summary>
    /// The main module generated for <paramref name="shapes"/> in the form the generating thread is in (<see cref="Generate"/>;
    /// as written outside one), its header written through <paramref name="header"/>: made where it is wanted (the backend
    /// loads its own once), never kept here.
    /// </summary>
    public static string MainModule(PtxHeader header, KernelShapes shapes)
    {
        var previous = t_shapes;
        t_shapes = shapes;
        try
        {
            return Build(header);
        }
        finally
        {
            t_shapes = previous;
        }
    }

    /// <summary>The main module for the shapes every CUDA device so far derives (KernelShapes.Default), as written.</summary>
    public static string Source => MainModule(PtxHeader.Written(), KernelShapes.Default);

    /// <summary>Parameters each kernel of <paramref name="source"/> declares (its <c>.param</c>s), in the order declared (tests).</summary>
    public static List<(string Name, int Parameters)> ParameterCountsOf(string source)
    {
        var counts = new List<(string Name, int Parameters)>();
        foreach (var entry in Entries(source))
        {
            if (entry.Parameters is { } parameters)
            {
                counts.Add((entry.Name, CountParams(source.AsSpan(parameters))));
            }
        }

        return counts;
    }

    // ------------------------------------------------------------------ the form a module's text is written in

    /// <summary>
    /// The form a module's text is generated in, for the device that loads it (CudaBackend.LoadLibraryModule's ladder):
    /// <see cref="Dependent"/>, for a device that launches its kernels as programmatic dependents (compute 9.0 and later):
    /// PTX 7.8 and sm_90 at least (griddepcontrol's), every kernel waiting for the kernels before it (griddepcontrol.wait)
    /// as it starts, or where it says (<see cref="WaitPoint"/>, after reads of what no kernel writes, such as weights), and
    /// letting the kernel after it launch once its blocks have begun (griddepcontrol.launch_dependents: they all hold
    /// their room by then); <see cref="Version"/> and <see cref="Target"/> (as one number, 9.3 → 93), the PTX ISA and target
    /// each module declares where it declares less (a text never declares less than its instructions need; an
    /// architecture-specific target, sm_NNa or sm_NNf, is kept as declared), 0 for what the text declares. The default:
    /// as written.
    /// </summary>
    internal readonly record struct PtxForm(bool Dependent, int Version, int Target)
    {
        /// <summary>The text as its generator writes it: what it declares, no dependent launch.</summary>
        public static PtxForm AsWritten => default;
    }

    // The form the generating thread writes in (Generate): the kernels' entries and wait points read it (EntryOpen,
    // WaitPoint), as the kernels' shapes are read from t_shapes.
    [ThreadStatic]
    private static PtxForm t_form;

    /// <summary>
    /// The text <paramref name="build"/> generates in <paramref name="form"/>, with the PTX ISA and target its header
    /// declares as written ("6.0", "sm_50"; "?" and "" where it writes none): the header it writes through the
    /// <see cref="PtxHeader"/> handed to it keeps them.
    /// </summary>
    internal static (string Text, string Version, string Target) Generate(PtxForm form, Func<PtxHeader, string> build)
    {
        var previous = t_form;
        t_form = form;
        try
        {
            var header = new PtxHeader(form);
            string text = build(header);
            return (text, header.DeclaredVersion ?? "?", header.DeclaredTarget ?? "");
        }
        finally
        {
            t_form = previous;
        }
    }

    /// <summary>
    /// A module's header lines (<c>.version</c>, <c>.target</c>) in the form its text is generated in: its generator writes
    /// each through it, handed in by <see cref="Generate"/>, and keeps on it what it declared as written
    /// (<see cref="DeclaredVersion"/>, <see cref="DeclaredTarget"/>) for Generate to read when the generator returns. Only
    /// a module's first of each is its header's; a later one is written as declared.
    /// </summary>
    internal sealed class PtxHeader(PtxForm form)
    {
        /// <summary>A header written as its generator declares it (a text made outside <see cref="Generate"/>: tests, listings).</summary>
        public static PtxHeader Written() => new(PtxForm.AsWritten);

        /// <summary>The PTX ISA the header declared as written ("6.0"), or null before it is written.</summary>
        public string? DeclaredVersion { get; private set; }

        /// <summary>The target the header declared as written ("sm_50", "sm_90a"), or null before it is written.</summary>
        public string? DeclaredTarget { get; private set; }

        /// <summary>
        /// The PTX ISA the header declares (<c>.version</c>), as written <paramref name="declared"/> ("6.0"), in the form: PTX
        /// 7.8 at least for a dependent text, and the form's own where it is more.
        /// </summary>
        public string Version(string declared)
        {
            if (DeclaredVersion is not null)
            {
                return declared;
            }

            DeclaredVersion = declared;
            string version = declared;
            if (form.Dependent)
            {
                version = System.Version.TryParse(version, out var v) && v >= new System.Version(7, 8) ? version : "7.8";
            }

            if (form.Version > 0)
            {
                bool known = System.Version.TryParse(version, out var v);
                version = known && v!.Major * 10 + v.Minor >= form.Version ? version
                    : string.Create(CultureInfo.InvariantCulture, $"{form.Version / 10}.{form.Version % 10}");
            }

            return version;
        }

        /// <summary>
        /// The target the header declares (<c>.target</c>), as written <paramref name="declared"/> ("sm_50", "sm_90a"), in
        /// the form: sm_90 at least for a dependent text, and the form's own where it is more (an architecture-specific
        /// target, sm_NNa or sm_NNf, kept: that target alone has its instructions).
        /// </summary>
        public string Target(string declared)
        {
            if (DeclaredTarget is not null || !declared.StartsWith("sm_", StringComparison.Ordinal))
            {
                return declared;
            }

            DeclaredTarget = declared;
            int end = 3;
            while (end < declared.Length && char.IsAsciiDigit(declared[end]))
            {
                end++;
            }

            string digits = declared[3..end], suffix = declared[end..];
            if (form.Dependent)
            {
                digits = int.TryParse(digits, out int sm) && sm >= 90 ? digits : "90";
            }

            if (form.Target > 0)
            {
                bool specific = suffix.Length > 0 && char.IsAsciiLetter(suffix[0]);
                bool known = int.TryParse(digits, NumberStyles.None, CultureInfo.InvariantCulture, out int sm);
                digits = specific || (known && sm >= form.Target) ? digits : form.Target.ToString(CultureInfo.InvariantCulture);
            }

            return "sm_" + digits + suffix;
        }
    }

    /// <summary>
    /// A kernel's opening brace in the generating thread's form: in a dependent text followed by its wait for the kernels
    /// before it (where it places none of its own: <paramref name="ownWait"/>) and its leave for the kernel after it to launch.
    /// </summary>
    internal static string EntryOpen(bool ownWait = false) => !t_form.Dependent ? "{"
        : ownWait ? "{\n    griddepcontrol.launch_dependents;" : "{\n    griddepcontrol.wait;\n    griddepcontrol.launch_dependents;";

    /// <summary>
    /// Where a kernel waits for the kernels before it (after reads of what no kernel writes, such as weights), in the
    /// generating thread's form: griddepcontrol.wait in a dependent text, a comment saying so in another. A kernel that
    /// places one opens with <see cref="EntryOpen"/>(ownWait: true).
    /// </summary>
    internal static string WaitPoint => t_form.Dependent ? "griddepcontrol.wait;" : "//@wait";

    /// <summary>A kernel declared in PTX text: its name, where its <c>.entry</c> starts, and its parameter list (the text
    /// between the parentheses; null when the declaration has no closing one).</summary>
    internal readonly record struct PtxEntry(string Name, int Start, Range? Parameters);

    /// <summary>
    /// The <c>.entry</c> declarations of <paramref name="ptx"/> in order (".entry", white space, the name's word
    /// characters, white space, "(" and the parameters up to ")"), found by searching the text once: the module text is
    /// read this way on every load, so no regular expressions.
    /// </summary>
    internal static List<PtxEntry> Entries(string ptx)
    {
        var entries = new List<PtxEntry>();
        ReadOnlySpan<char> text = ptx;
        int position = 0;
        while (text[position..].IndexOf(".entry", StringComparison.Ordinal) is >= 0 and var found)
        {
            int start = position + found;
            int end = start + ".entry".Length;
            int name = SkipWhiteSpace(text, end);
            int nameEnd = SkipWord(text, name);
            if (name == end || nameEnd == name)
            {
                position = start + 1;                               // no white space or no name: not a declaration
                continue;
            }

            position = nameEnd;
            int open = SkipWhiteSpace(text, nameEnd);
            Range? parameters = null;
            if (open < text.Length && text[open] == '(')
            {
                int close = text[(open + 1)..].IndexOf(')');
                if (close >= 0)
                {
                    parameters = new Range(open + 1, open + 1 + close);
                    position = open + 2 + close;
                }
            }

            entries.Add(new PtxEntry(ptx[name..nameEnd], start, parameters));
        }

        return entries;
    }

    // The ".param"s of a parameter list (".param" not followed by a word character).
    private static int CountParams(ReadOnlySpan<char> parameters)
    {
        int count = 0, position = 0;
        while (parameters[position..].IndexOf(".param", StringComparison.Ordinal) is >= 0 and var found)
        {
            position += found + ".param".Length;
            if (position == parameters.Length || !IsWordChar(parameters[position]))
            {
                count++;
            }
        }

        return count;
    }

    // The first position at or after `position` that is not white space.
    internal static int SkipWhiteSpace(ReadOnlySpan<char> text, int position)
    {
        while (position < text.Length && char.IsWhiteSpace(text[position]))
        {
            position++;
        }

        return position;
    }

    // The first position at or after `position` that is not a word character.
    internal static int SkipWord(ReadOnlySpan<char> text, int position)
    {
        while (position < text.Length && IsWordChar(text[position]))
        {
            position++;
        }

        return position;
    }

    // A regular expression's \w: letters, decimal digits, connector punctuation (the underscore) and non-spacing marks.
    private static bool IsWordChar(char c) => char.IsAsciiLetterOrDigit(c) || c == '_'
        || (c > 127 && CharUnicodeInfo.GetUnicodeCategory(c) is UnicodeCategory.UppercaseLetter or UnicodeCategory.LowercaseLetter
            or UnicodeCategory.TitlecaseLetter or UnicodeCategory.ModifierLetter or UnicodeCategory.OtherLetter
            or UnicodeCategory.NonSpacingMark or UnicodeCategory.DecimalDigitNumber or UnicodeCategory.ConnectorPunctuation);

    private static string Build(PtxHeader header)
    {
        var sb = new StringBuilder();
        sb.AppendLine($".version {header.Version("6.0")}");
        sb.AppendLine($".target {header.Target("sm_50")}");
        sb.AppendLine(".address_size 64");
        sb.AppendLine();

        Elementwise(sb, "fill_f32", ["y"], [("f32", "value")],
            "st.global.f32 [%a_y], %s_value;");

        Elementwise(sb, "affine_f32", ["x", "y"], [("f32", "alpha"), ("f32", "beta")],
            """
            ld.global.f32 %f1, [%a_x];
            fma.rn.f32 %f2, %f1, %s_alpha, %s_beta;
            st.global.f32 [%a_y], %f2;
            """);

        // y = min(1, maxNorm / √x) for one value (1 when x ≤ 0): the gradient-clipping factor.
        Elementwise(sb, "clip_factor_f32", ["x", "y"], [("f32", "maxnorm")],
            $"""
            ld.global.f32 %f1, [%a_x];
            mov.f32 %f4, {One};
            setp.le.f32 %p1, %f1, {Zero};
            @%p1 bra CLIP_STORE;
            sqrt.rn.f32 %f2, %f1;
            div.rn.f32 %f3, %s_maxnorm, %f2;
            min.f32 %f4, %f3, %f4;
            CLIP_STORE:
            st.global.f32 [%a_y], %f4;
            """);

        Elementwise(sb, "axpy_f32", ["x", "y"], [("f32", "alpha")],
            """
            ld.global.f32 %f1, [%a_x];
            ld.global.f32 %f2, [%a_y];
            fma.rn.f32 %f2, %f1, %s_alpha, %f2;
            st.global.f32 [%a_y], %f2;
            """);

        Elementwise(sb, "muladd_f32", ["a", "b", "c"], [],
            """
            ld.global.f32 %f1, [%a_a];
            ld.global.f32 %f2, [%a_b];
            ld.global.f32 %f3, [%a_c];
            fma.rn.f32 %f3, %f1, %f2, %f3;
            st.global.f32 [%a_c], %f3;
            """);

        foreach (var (name, instr) in new[] { ("add_f32", "add.f32"), ("sub_f32", "sub.f32"), ("mul_f32", "mul.f32") })
        {
            Elementwise(sb, name, ["a", "b", "c"], [],
                $"""
                ld.global.f32 %f1, [%a_a];
                ld.global.f32 %f2, [%a_b];
                {instr} %f3, %f1, %f2;
                st.global.f32 [%a_c], %f3;
                """);
        }

        // sigmoid(x) = 1 / (1 + 2^(-x * log2(e)))
        Elementwise(sb, "sigmoid_f32", ["x", "y"], [],
            $"""
            ld.global.f32 %f1, [%a_x];
            mul.f32 %f2, %f1, {F(-1.4426950408889634f)};
            ex2.approx.ftz.f32 %f2, %f2;
            add.f32 %f2, %f2, {One};
            rcp.rn.f32 %f3, %f2;
            st.global.f32 [%a_y], %f3;
            """);

        // tanh as the CPU's (TanhOf).
        Elementwise(sb, "tanh_f32", ["x", "y"], [],
            $"""
            ld.global.f32 %f1, [%a_x];
            {TanhOf("%f6", "%f1", "%f2", "%f3", "%f4", "%f5", "%p1")}
            st.global.f32 [%a_y], %f6;
            """);

        Elementwise(sb, "relu_f32", ["x", "y"], [],
            $"""
            ld.global.f32 %f1, [%a_x];
            max.f32 %f2, %f1, {Zero};
            st.global.f32 [%a_y], %f2;
            """);

        Elementwise(sb, "square_f32", ["x", "y"], [],
            """
            ld.global.f32 %f1, [%a_x];
            mul.f32 %f2, %f1, %f1;
            st.global.f32 [%a_y], %f2;
            """);

        Elementwise(sb, "abs_f32", ["x", "y"], [],
            """
            ld.global.f32 %f1, [%a_x];
            abs.f32 %f2, %f1;
            st.global.f32 [%a_y], %f2;
            """);

        // Backward kernels: dx += dy * f'(.)
        Elementwise(sb, "sigmoid_bwd_f32", ["x", "y", "dy", "dx"], [],
            $"""
            ld.global.f32 %f1, [%a_y];
            ld.global.f32 %f2, [%a_dy];
            ld.global.f32 %f3, [%a_dx];
            sub.f32 %f4, {One}, %f1;
            mul.f32 %f4, %f4, %f1;
            fma.rn.f32 %f3, %f2, %f4, %f3;
            st.global.f32 [%a_dx], %f3;
            """);

        Elementwise(sb, "tanh_bwd_f32", ["x", "y", "dy", "dx"], [],
            $"""
            ld.global.f32 %f1, [%a_y];
            ld.global.f32 %f2, [%a_dy];
            ld.global.f32 %f3, [%a_dx];
            mul.f32 %f4, %f1, %f1;
            sub.f32 %f4, {One}, %f4;
            fma.rn.f32 %f3, %f2, %f4, %f3;
            st.global.f32 [%a_dx], %f3;
            """);

        Elementwise(sb, "relu_bwd_f32", ["x", "y", "dy", "dx"], [],
            $"""
            ld.global.f32 %f1, [%a_x];
            ld.global.f32 %f2, [%a_dy];
            ld.global.f32 %f3, [%a_dx];
            setp.gt.f32 %p1, %f1, {Zero};
            selp.f32 %f4, %f2, {Zero}, %p1;
            add.f32 %f3, %f3, %f4;
            st.global.f32 [%a_dx], %f3;
            """);

        Elementwise(sb, "square_bwd_f32", ["x", "y", "dy", "dx"], [],
            """
            ld.global.f32 %f1, [%a_x];
            ld.global.f32 %f2, [%a_dy];
            ld.global.f32 %f3, [%a_dx];
            add.f32 %f4, %f1, %f1;
            fma.rn.f32 %f3, %f4, %f2, %f3;
            st.global.f32 [%a_dx], %f3;
            """);

        // dx += dy * sign(x)
        Elementwise(sb, "abs_bwd_f32", ["x", "y", "dy", "dx"], [],
            $"""
            ld.global.f32 %f1, [%a_x];
            ld.global.f32 %f2, [%a_dy];
            ld.global.f32 %f3, [%a_dx];
            setp.gt.f32 %p1, %f1, {Zero};
            setp.lt.f32 %p2, %f1, {Zero};
            selp.f32 %f4, %f2, {Zero}, %p1;
            neg.f32 %f5, %f2;
            selp.f32 %f6, %f5, {Zero}, %p2;
            add.f32 %f3, %f3, %f4;
            add.f32 %f3, %f3, %f6;
            st.global.f32 [%a_dx], %f3;
            """);

        // Inverted dropout with the stateless hash mask of DropoutMask.Keep (bit-identical to the CPU):
        // y = keep ? x * scale : 0, or y += ... when accumulate != 0 (the backward pass).
        Elementwise(sb, "dropout_f32", ["x", "y"], [("f32", "p"), ("f32", "scale"), ("u32", "seed"), ("u32", "accumulate")],
            $"""
            mul.lo.u32 %r5, %i, 0x9E3779B9;
            xor.b32 %r5, %r5, %s_seed;
            shr.u32 %r6, %r5, 16;
            xor.b32 %r5, %r5, %r6;
            mul.lo.u32 %r5, %r5, 0x85EBCA6B;
            shr.u32 %r6, %r5, 13;
            xor.b32 %r5, %r5, %r6;
            mul.lo.u32 %r5, %r5, 0xC2B2AE35;
            shr.u32 %r6, %r5, 16;
            xor.b32 %r5, %r5, %r6;
            shr.u32 %r6, %r5, 8;
            cvt.rn.f32.u32 %f1, %r6;
            mul.f32 %f1, %f1, {F(1f / 16777216f)};
            setp.ge.f32 %p1, %f1, %s_p;
            ld.global.f32 %f2, [%a_x];
            mul.f32 %f3, %f2, %s_scale;
            selp.f32 %f3, %f3, {Zero}, %p1;
            setp.eq.u32 %p2, %s_accumulate, 0;
            @%p2 bra STORE;
            ld.global.f32 %f4, [%a_y];
            add.f32 %f3, %f3, %f4;
            STORE:
            st.global.f32 [%a_y], %f3;
            """);

        // out[i] = r[i] + (dropout mask of dropout_f32 with this seed)[i] · y[i] · scale: a residual addition and dropout in one pass.
        Elementwise(sb, "add_dropout_f32", ["r", "x", "y"], [("f32", "p"), ("f32", "scale"), ("u32", "seed")],
            $"""
            mul.lo.u32 %r5, %i, 0x9E3779B9;
            xor.b32 %r5, %r5, %s_seed;
            shr.u32 %r6, %r5, 16;
            xor.b32 %r5, %r5, %r6;
            mul.lo.u32 %r5, %r5, 0x85EBCA6B;
            shr.u32 %r6, %r5, 13;
            xor.b32 %r5, %r5, %r6;
            mul.lo.u32 %r5, %r5, 0xC2B2AE35;
            shr.u32 %r6, %r5, 16;
            xor.b32 %r5, %r5, %r6;
            shr.u32 %r6, %r5, 8;
            cvt.rn.f32.u32 %f1, %r6;
            mul.f32 %f1, %f1, {F(1f / 16777216f)};
            setp.ge.f32 %p1, %f1, %s_p;
            ld.global.f32 %f2, [%a_x];
            mul.f32 %f3, %f2, %s_scale;
            selp.f32 %f3, %f3, {Zero}, %p1;
            ld.global.f32 %f4, [%a_r];
            add.f32 %f3, %f3, %f4;
            st.global.f32 [%a_y], %f3;
            """);

        AddRowVector(sb, null);

        // y[i] += scale * s[0]
        Elementwise(sb, "add_scalar_f32", ["s", "y"], [("f32", "scale")],
            """
            ld.global.f32 %f1, [%b_s];
            ld.global.f32 %f2, [%a_y];
            fma.rn.f32 %f2, %f1, %s_scale, %f2;
            st.global.f32 [%a_y], %f2;
            """);

        // v = momentum * v + g; p += nlr * v   (nlr = -learning rate)
        Elementwise(sb, "sgd_momentum_f32", ["p", "g", "v"], [("f32", "nlr"), ("f32", "momentum")],
            """
            ld.global.f32 %f1, [%a_p];
            ld.global.f32 %f2, [%a_g];
            ld.global.f32 %f3, [%a_v];
            fma.rn.f32 %f3, %s_momentum, %f3, %f2;
            fma.rn.f32 %f1, %f3, %s_nlr, %f1;
            st.global.f32 [%a_v], %f3;
            st.global.f32 [%a_p], %f1;
            """);

        // m = b1 m + (1-b1) g; v = b2 v + (1-b2) g^2; p -= lr * m / (sqrt(v) + eps)
        Elementwise(sb, "adam_f32", ["p", "g", "m", "v"],
            [("f32", "lr"), ("f32", "b1"), ("f32", "b2"), ("f32", "c1"), ("f32", "c2"), ("f32", "eps")],
            """
            ld.global.f32 %f1, [%a_p];
            ld.global.f32 %f2, [%a_g];
            ld.global.f32 %f3, [%a_m];
            ld.global.f32 %f4, [%a_v];
            mul.f32 %f5, %f2, %s_c1;
            fma.rn.f32 %f3, %s_b1, %f3, %f5;
            mul.f32 %f6, %f2, %f2;
            mul.f32 %f6, %f6, %s_c2;
            fma.rn.f32 %f4, %s_b2, %f4, %f6;
            sqrt.rn.f32 %f7, %f4;
            add.f32 %f7, %f7, %s_eps;
            div.rn.f32 %f8, %f3, %f7;
            mul.f32 %f8, %f8, %s_lr;
            sub.f32 %f1, %f1, %f8;
            st.global.f32 [%a_m], %f3;
            st.global.f32 [%a_v], %f4;
            st.global.f32 [%a_p], %f1;
            """);

        SumRows(sb);
        Sum(sb);
        MatMul(sb);
        BuildAdvanced(sb);
        BuildDecoding(sb);
        BuildDecoder(sb);
        BuildRows(sb);
        return sb.ToString();
    }

    /// <summary>Formats a float as a PTX hexadecimal literal (bit-exact).</summary>
    // target = tanh(x) as the CPU computes it, bit for bit (TanhRational): the clamped input's odd rational, with mul.rn so
    // the products are not contracted into FMAs the CPU does not take, and div.rn; ±1 past |x| = 9 and NaN kept. Uses the
    // f32 scratch registers s0-s3 and the predicate p; x is read again at the end, so it must not be one of them.
    private static string TanhOf(string target, string x, string s0, string s1, string s2, string s3, string p)
    {
        var (a, b) = (TanhRational.A, TanhRational.B);
        return $"""
            max.f32 {s0}, {x}, {F(-TanhRational.Clamp)};
            min.f32 {s0}, {s0}, {F(TanhRational.Clamp)};
            mul.rn.f32 {s1}, {s0}, {s0};
            fma.rn.f32 {s2}, {s1}, {F(a[6])}, {F(a[5])};
            fma.rn.f32 {s2}, {s1}, {s2}, {F(a[4])};
            fma.rn.f32 {s2}, {s1}, {s2}, {F(a[3])};
            fma.rn.f32 {s2}, {s1}, {s2}, {F(a[2])};
            fma.rn.f32 {s2}, {s1}, {s2}, {F(a[1])};
            fma.rn.f32 {s2}, {s1}, {s2}, {F(a[0])};
            mul.rn.f32 {s2}, {s2}, {s0};
            fma.rn.f32 {s3}, {s1}, {F(b[3])}, {F(b[2])};
            fma.rn.f32 {s3}, {s1}, {s3}, {F(b[1])};
            fma.rn.f32 {s3}, {s1}, {s3}, {F(b[0])};
            div.rn.f32 {target}, {s2}, {s3};
            setp.gt.f32 {p}, {x}, {F(TanhRational.Saturated)};
            @{p} mov.f32 {target}, {One};
            setp.lt.f32 {p}, {x}, {F(-TanhRational.Saturated)};
            @{p} mov.f32 {target}, {F(-1f)};
            setp.nan.f32 {p}, {x}, {x};
            @{p} mov.f32 {target}, {x};
            """;
    }

    /// <summary>The registers <see cref="WarpRounding"/> uses (a kernel declares them once).</summary>
    internal const string WarpRoundingRegisters = "    .reg .f32 %wqf<8>;\n    .reg .b32 %wqr<12>;\n    .reg .b64 %wqd<6>;\n    .reg .pred %wqp<4>;";

    /// <summary>The parameters <see cref="WarpRounding"/> reads: the codes, the scales, the chunks' sums (0: none).</summary>
    internal static readonly string[] WarpRoundingPointers = ["wq", "ws", "wsums"];

    /// <summary>
    /// Its scalars: x's row length (k, a multiple of 32, the codes' rows too), the chunk (16 or 32; 0 no sums), x's rows
    /// (the scales' and sums' rows rounded up to 4, the planes' size).
    /// </summary>
    internal static readonly (string Type, string Name)[] WarpRoundingScalars = [("u32", "wk"), ("u32", "wchunk"), ("u32", "wrows")];

    // x's values rounded to int8 as the described lane's DescribedQuant rounds them, a value a lane: the warp's 32 lanes one
    // block of 32 (`flat`, the lane's place in x [rows, wk], the warp's lanes 32 consecutive places from a multiple of 32;
    // every lane of the warp here). The block's largest magnitude by butterflies, scale = most / 127, the first digit
    // round(v · 127 / most) clamped to ±127, the next (`digits` 2) the rest times 254 so rounded (the same instructions);
    // the codes at p_wq [rows, wk] (digit 2's plane after digit 1's), the block's scale at p_ws [wk / 32, ms] by its first
    // lane, and with a chunk the chunks' code sums (each digit's exact, joined d1 + d2 / 254) at p_wsums [wk / chunk, ms]
    // by each chunk's first lane, ms the rows rounded up to 4. `label` names its labels (unique in the kernel).
    internal static string WarpRounding(string value, string flat, int digits, string label)
    {
        var inv = CultureInfo.InvariantCulture;
        var b = new StringBuilder();
        b.AppendLine("ld.param.u32 %wqr0, [p_wk];");
        b.AppendLine(inv, $"div.u32 %wqr1, {flat}, %wqr0;");                   // the row
        b.AppendLine(inv, $"rem.u32 %wqr2, {flat}, %wqr0;");                   // the column
        b.AppendLine(inv, $"abs.f32 %wqf0, {value};");
        foreach (int lanes in new[] { 16, 8, 4, 2, 1 })
        {
            b.AppendLine(inv, $"shfl.sync.bfly.b32 %wqf1, %wqf0, {lanes}, 31, -1;");
            b.AppendLine("max.f32 %wqf0, %wqf0, %wqf1;");
        }

        b.AppendLine("div.rn.f32 %wqf2, %wqf0, 0f42FE0000;");
        b.AppendLine("div.rn.f32 %wqf3, 0f42FE0000, %wqf0;");
        b.AppendLine("setp.eq.f32 %wqp0, %wqf0, 0f00000000;");
        b.AppendLine("@%wqp0 mov.f32 %wqf3, 0f00000000;");
        b.AppendLine(inv, $"mul.rn.f32 %wqf4, {value}, %wqf3;");
        b.AppendLine("cvt.rni.s32.f32 %wqr3, %wqf4;");
        b.AppendLine("max.s32 %wqr3, %wqr3, -127;");
        b.AppendLine("min.s32 %wqr3, %wqr3, 127;");
        b.AppendLine("mov.u32 %wqr4, 0;");
        b.AppendLine("ld.param.u64 %wqd0, [p_wq];");
        b.AppendLine("cvta.to.global.u64 %wqd0, %wqd0;");
        b.AppendLine("mul.wide.u32 %wqd1, %wqr1, %wqr0;");
        b.AppendLine("cvt.u64.u32 %wqd2, %wqr2;");
        b.AppendLine("add.u64 %wqd1, %wqd1, %wqd2;");
        b.AppendLine("add.u64 %wqd1, %wqd1, %wqd0;");
        b.AppendLine("st.global.u8 [%wqd1], %wqr3;");
        b.AppendLine("ld.param.u32 %wqr5, [p_wrows];");
        if (digits == 2)
        {
            b.AppendLine("cvt.rn.f32.s32 %wqf5, %wqr3;");
            b.AppendLine("sub.rn.f32 %wqf5, %wqf4, %wqf5;");
            b.AppendLine("mul.rn.f32 %wqf5, %wqf5, 0f437E0000;");
            b.AppendLine("cvt.rni.s32.f32 %wqr4, %wqf5;");
            b.AppendLine("max.s32 %wqr4, %wqr4, -127;");
            b.AppendLine("min.s32 %wqr4, %wqr4, 127;");
            b.AppendLine("mul.wide.u32 %wqd2, %wqr5, %wqr0;");
            b.AppendLine("add.u64 %wqd2, %wqd2, %wqd1;");
            b.AppendLine("st.global.u8 [%wqd2], %wqr4;");
        }

        // The block's scale by its first lane at [column / 32, row].
        b.AppendLine("add.u32 %wqr6, %wqr5, 3;");
        b.AppendLine("and.b32 %wqr6, %wqr6, -4;");
        b.AppendLine("and.b32 %wqr7, %wqr2, 31;");
        b.AppendLine("setp.eq.u32 %wqp1, %wqr7, 0;");
        b.AppendLine("shr.u32 %wqr8, %wqr2, 5;");
        b.AppendLine("mad.lo.u32 %wqr8, %wqr8, %wqr6, %wqr1;");
        b.AppendLine("ld.param.u64 %wqd3, [p_ws];");
        b.AppendLine("cvta.to.global.u64 %wqd3, %wqd3;");
        b.AppendLine("mul.wide.u32 %wqd4, %wqr8, 4;");
        b.AppendLine("add.u64 %wqd4, %wqd4, %wqd3;");
        b.AppendLine("@%wqp1 st.global.f32 [%wqd4], %wqf2;");
        // The chunk's sums (the chunk is the launch's: uniform) by butterflies over its lanes, by its first lane at
        // [column / chunk, row].
        b.AppendLine("ld.param.u32 %wqr9, [p_wchunk];");
        b.AppendLine("setp.eq.u32 %wqp2, %wqr9, 0;");
        b.AppendLine(inv, $"@%wqp2 bra {label}_DONE;");
        foreach (int lanes in new[] { 1, 2, 4, 8, 16 })
        {
            b.AppendLine(inv, $"setp.le.u32 %wqp2, %wqr9, {lanes};");
            b.AppendLine(inv, $"@%wqp2 bra {label}_S{lanes};");
            b.AppendLine(inv, $"shfl.sync.bfly.b32 %wqr10, %wqr3, {lanes}, 31, -1;");
            b.AppendLine("add.s32 %wqr3, %wqr3, %wqr10;");
            b.AppendLine(inv, $"shfl.sync.bfly.b32 %wqr10, %wqr4, {lanes}, 31, -1;");
            b.AppendLine("add.s32 %wqr4, %wqr4, %wqr10;");
            b.AppendLine(inv, $"{label}_S{lanes}:");
        }

        b.AppendLine("rem.u32 %wqr7, %wqr2, %wqr9;");
        b.AppendLine("setp.ne.u32 %wqp2, %wqr7, 0;");
        b.AppendLine(inv, $"@%wqp2 bra {label}_DONE;");
        b.AppendLine("div.u32 %wqr8, %wqr2, %wqr9;");
        b.AppendLine("mad.lo.u32 %wqr8, %wqr8, %wqr6, %wqr1;");
        b.AppendLine("ld.param.u64 %wqd3, [p_wsums];");
        b.AppendLine("cvta.to.global.u64 %wqd3, %wqd3;");
        b.AppendLine("mul.wide.u32 %wqd4, %wqr8, 4;");
        b.AppendLine("add.u64 %wqd4, %wqd4, %wqd3;");
        b.AppendLine("cvt.rn.f32.s32 %wqf6, %wqr3;");
        if (digits == 2)
        {
            b.AppendLine("cvt.rn.f32.s32 %wqf7, %wqr4;");
            b.AppendLine("div.rn.f32 %wqf7, %wqf7, 0f437E0000;");
            b.AppendLine("add.rn.f32 %wqf6, %wqf6, %wqf7;");
        }

        b.AppendLine("st.global.f32 [%wqd4], %wqf6;");
        b.AppendLine(inv, $"{label}_DONE:");
        return b.ToString();
    }

    private static string F(float value) => "0f" + BitConverter.SingleToUInt32Bits(value).ToString("X8", CultureInfo.InvariantCulture);

    /// <summary>
    /// Emits a one-thread-per-element kernel over [0, n). For each pointer parameter p the body can use
    /// %b_p (global base address) and %a_p (address of element i); scalars are in %s_name; the index is %i.
    /// </summary>
    private static void Elementwise(StringBuilder sb, string name, string[] pointers, (string Type, string Name)[] scalars, string body, string? registers = null)
    {
        sb.AppendLine($".visible .entry {name}(");
        AppendParameters(sb, pointers, scalars);
        sb.AppendLine(")");
        sb.AppendLine(EntryOpen());
        sb.AppendLine("    .reg .pred %p<16>;");
        sb.AppendLine("    .reg .f32 %f<32>;");
        sb.AppendLine("    .reg .b32 %r<32>;");
        sb.AppendLine("    .reg .b64 %rd<16>;");
        sb.AppendLine("    .reg .u32 %i, %n;");
        sb.AppendLine("    .reg .u64 %off;");
        if (registers is not null)
        {
            sb.AppendLine(registers);
        }

        foreach (var p in pointers)
        {
            sb.AppendLine($"    .reg .u64 %a_{p}, %b_{p};");
        }

        foreach (var s in scalars)
        {
            sb.AppendLine($"    .reg .{s.Type} %s_{s.Name};");
        }

        sb.AppendLine("""
                mov.u32 %r1, %ctaid.x;
                mov.u32 %r2, %ntid.x;
                mov.u32 %r3, %tid.x;
                mad.lo.u32 %i, %r1, %r2, %r3;
                ld.param.u32 %n, [p_n];
                setp.ge.u32 %p0, %i, %n;
                @%p0 bra DONE;
                mul.wide.u32 %off, %i, 4;
            """);
        foreach (var p in pointers)
        {
            sb.AppendLine($"    ld.param.u64 %b_{p}, [p_{p}];");
            sb.AppendLine($"    cvta.to.global.u64 %b_{p}, %b_{p};");
            sb.AppendLine($"    add.u64 %a_{p}, %b_{p}, %off;");
        }

        foreach (var s in scalars)
        {
            sb.AppendLine($"    ld.param.{s.Type} %s_{s.Name}, [p_{s.Name}];");
        }

        AppendBody(sb, body);
        sb.AppendLine("DONE:");
        sb.AppendLine("    ret;");
        sb.AppendLine("}");
        sb.AppendLine();
    }

    /// <summary>
    /// The parameter lines of an <see cref="Elementwise"/> or <see cref="RowBlock"/> kernel: a <c>.u64</c> per pointer, the
    /// scalars, then <c>.u32 p_n</c>, separated by ",\n" (the last line ends the builder's way).
    /// </summary>
    private static void AppendParameters(StringBuilder sb, string[] pointers, (string Type, string Name)[] scalars)
    {
        foreach (string p in pointers)
        {
            sb.Append("    .param .u64 p_").Append(p).Append(",\n");
        }

        foreach (var (type, name) in scalars)
        {
            sb.Append("    .param .").Append(type).Append(" p_").Append(name).Append(",\n");
        }

        sb.AppendLine("    .param .u32 p_n");
    }

    /// <summary>A kernel body's lines, each indented by four spaces with its trailing white space removed.</summary>
    private static void AppendBody(StringBuilder sb, string body)
    {
        ReadOnlySpan<char> text = body;
        foreach (Range line in text.Split('\n'))
        {
            sb.Append("    ").Append(text[line].TrimEnd()).AppendLine();
        }
    }

    /// <summary>y[j] += sum over rows of x[r, j]; one thread per column so reads are coalesced.</summary>
    private static void SumRows(StringBuilder sb) => sb.AppendLine($$"""
        .visible .entry sum_rows_f32(
            .param .u64 p_x,
            .param .u64 p_y,
            .param .u32 p_rows,
            .param .u32 p_cols
        )
        {{EntryOpen()}}
            .reg .pred %p<4>;
            .reg .f32 %f<4>;
            .reg .b32 %r<8>;
            .reg .b64 %rd<8>;
            mov.u32 %r1, %ctaid.x;
            mov.u32 %r2, %ntid.x;
            mov.u32 %r3, %tid.x;
            mad.lo.u32 %r4, %r1, %r2, %r3;
            ld.param.u32 %r5, [p_cols];
            setp.ge.u32 %p0, %r4, %r5;
            @%p0 bra DONE;
            ld.param.u32 %r6, [p_rows];
            ld.param.u64 %rd1, [p_x];
            cvta.to.global.u64 %rd1, %rd1;
            mul.wide.u32 %rd2, %r4, 4;
            add.u64 %rd1, %rd1, %rd2;
            mul.wide.u32 %rd3, %r5, 4;
            mov.f32 %f1, {{Zero}};
            mov.u32 %r7, 0;
        LOOP:
            setp.ge.u32 %p1, %r7, %r6;
            @%p1 bra END;
            ld.global.f32 %f2, [%rd1];
            add.f32 %f1, %f1, %f2;
            add.u64 %rd1, %rd1, %rd3;
            add.u32 %r7, %r7, 1;
            bra LOOP;
        END:
            ld.param.u64 %rd4, [p_y];
            cvta.to.global.u64 %rd4, %rd4;
            add.u64 %rd4, %rd4, %rd2;
            ld.global.f32 %f3, [%rd4];
            add.f32 %f3, %f3, %f1;
            st.global.f32 [%rd4], %f3;
        DONE:
            ret;
        }

        """);

    /// <summary>
    /// out[0] = scale * sum(x). Grid-stride accumulation per thread over a grid fixed by n, a shared-memory tree reduction
    /// per block; one block stores the result, several store their sums in partials[block] for sum_blocks_f32 to add in
    /// block order (rule 86: no atomics, the same bits on every run and card).
    /// </summary>
    private static void Sum(StringBuilder sb)
    {
        sb.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry sum_f32(
                .param .u64 p_x,
                .param .u64 p_out,
                .param .u64 p_partials,
                .param .u32 p_n,
                .param .f32 p_scale
            )
            {{EntryOpen()}}
                .reg .pred %p<4>;
                .reg .f32 %f<8>;
                .reg .b32 %r<12>;
                .reg .b64 %rd<8>;
                .shared .align 4 .f32 sdata[{{BlockSize}}];
                mov.u32 %r1, %ctaid.x;
                mov.u32 %r2, %ntid.x;
                mov.u32 %r3, %tid.x;
                mad.lo.u32 %r4, %r1, %r2, %r3;
                mov.u32 %r5, %nctaid.x;
                mul.lo.u32 %r5, %r5, %r2;
                ld.param.u32 %r6, [p_n];
                ld.param.u64 %rd1, [p_x];
                cvta.to.global.u64 %rd1, %rd1;
                mov.f32 %f1, {{Zero}};
            LOOP:
                setp.ge.u32 %p1, %r4, %r6;
                @%p1 bra REDUCE;
                mul.wide.u32 %rd2, %r4, 4;
                add.u64 %rd3, %rd1, %rd2;
                ld.global.f32 %f2, [%rd3];
                add.f32 %f1, %f1, %f2;
                add.u32 %r4, %r4, %r5;
                bra LOOP;
            REDUCE:
                mov.u32 %r7, sdata;
                shl.b32 %r8, %r3, 2;
                add.u32 %r9, %r7, %r8;
                st.shared.f32 [%r9], %f1;
                bar.sync 0;
            """);

        for (int stride = BlockSize / 2; stride > 0; stride /= 2)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $$"""
                    setp.ge.u32 %p2, %r3, {{stride}};
                    @%p2 bra SKIP{{stride}};
                    ld.shared.f32 %f3, [%r9];
                    ld.shared.f32 %f4, [%r9+{{stride * 4}}];
                    add.f32 %f3, %f3, %f4;
                    st.shared.f32 [%r9], %f3;
                SKIP{{stride}}:
                    bar.sync 0;
                """);
        }

        sb.AppendLine("""
                setp.ne.u32 %p3, %r3, 0;
                @%p3 bra DONE;
                ld.shared.f32 %f5, [%r7];
                mov.u32 %r10, %nctaid.x;
                setp.ne.u32 %p3, %r10, 1;
                @%p3 bra PARTIAL;
                ld.param.f32 %f6, [p_scale];
                mul.f32 %f5, %f5, %f6;
                ld.param.u64 %rd4, [p_out];
                cvta.to.global.u64 %rd4, %rd4;
                st.global.f32 [%rd4], %f5;
                bra DONE;
            PARTIAL:
                ld.param.u64 %rd5, [p_partials];
                cvta.to.global.u64 %rd5, %rd5;
                mul.wide.u32 %rd6, %r1, 4;
                add.u64 %rd5, %rd5, %rd6;
                st.global.f32 [%rd5], %f5;
            DONE:
                ret;
            }

            """);
    }

    /// <summary>
    /// C = op(A) op(B) + beta C with 16x16 shared-memory tiles. Thread (tx, ty) of block (bx, by)
    /// owns C[by*16+ty, bx*16+tx]. Out-of-range tile elements are loaded as zero, so any
    /// m, n, k work. transA / transB select the [k, m] / [n, k] storage layouts.
    /// </summary>
    private static void MatMul(StringBuilder sb)
    {
        sb.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry matmul_f32(
                .param .u64 p_a,
                .param .u64 p_b,
                .param .u64 p_c,
                .param .u32 p_m,
                .param .u32 p_n,
                .param .u32 p_k,
                .param .u32 p_ta,
                .param .u32 p_tb,
                .param .f32 p_beta,
                .param .u32 p_sa,
                .param .u32 p_sb,
                .param .u32 p_sc
            )
            {{EntryOpen()}}
                .reg .pred %p<8>;
                .reg .f32 %f<8>;
                .reg .f32 %acc;
                .reg .b32 %r<24>;
                .reg .b64 %rd<12>;
                .reg .u32 %tx, %ty, %row, %col, %m, %n, %k, %t, %sa, %sb, %sarow, %sbcol;
                .reg .pred %pta, %ptb;
                .shared .align 4 .f32 As[{{Tile * Tile}}];
                .shared .align 4 .f32 Bs[{{Tile * Tile}}];

                mov.u32 %tx, %tid.x;
                mov.u32 %ty, %tid.y;
                mov.u32 %r1, %ctaid.x;
                mov.u32 %r2, %ctaid.y;
                mad.lo.u32 %col, %r1, {{Tile}}, %tx;
                mad.lo.u32 %row, %r2, {{Tile}}, %ty;
                ld.param.u32 %m, [p_m];
                ld.param.u32 %n, [p_n];
                ld.param.u32 %k, [p_k];
                ld.param.u32 %r3, [p_ta];
                setp.ne.u32 %pta, %r3, 0;
                ld.param.u32 %r4, [p_tb];
                setp.ne.u32 %ptb, %r4, 0;
                ld.param.u64 %rd1, [p_a];
                cvta.to.global.u64 %rd1, %rd1;
                ld.param.u64 %rd2, [p_b];
                cvta.to.global.u64 %rd2, %rd2;

                // Batched mode: blockIdx.z selects the matrix triple; strides are in elements.
                mov.u32 %r19, %ctaid.z;
                ld.param.u32 %r20, [p_sa];
                mul.lo.u32 %r21, %r19, %r20;
                mul.wide.u32 %rd10, %r21, 4;
                add.u64 %rd1, %rd1, %rd10;
                ld.param.u32 %r20, [p_sb];
                mul.lo.u32 %r21, %r19, %r20;
                mul.wide.u32 %rd10, %r21, 4;
                add.u64 %rd2, %rd2, %rd10;

                // Shared addresses: this thread's slot in As/Bs, the start of its As row and its Bs column.
                mov.u32 %r5, As;
                mov.u32 %r6, Bs;
                mad.lo.u32 %r7, %ty, {{Tile}}, %tx;
                shl.b32 %r7, %r7, 2;
                add.u32 %sa, %r5, %r7;
                add.u32 %sb, %r6, %r7;
                mul.lo.u32 %r8, %ty, {{Tile * 4}};
                add.u32 %sarow, %r5, %r8;
                shl.b32 %r9, %tx, 2;
                add.u32 %sbcol, %r6, %r9;

                mov.f32 %acc, {{Zero}};
                mov.u32 %t, 0;
            TILE:
                setp.ge.u32 %p1, %t, %k;
                @%p1 bra STORE;

                // As[ty][tx] = op(A)[row, t + tx]
                add.u32 %r10, %t, %tx;
                mov.f32 %f1, {{Zero}};
                setp.lt.u32 %p2, %row, %m;
                setp.lt.and.u32 %p2, %r10, %k, %p2;
                @!%p2 bra ASTORE;
                mad.lo.u32 %r11, %row, %k, %r10;
                mad.lo.u32 %r12, %r10, %m, %row;
                selp.u32 %r13, %r12, %r11, %pta;
                mul.wide.u32 %rd3, %r13, 4;
                add.u64 %rd4, %rd1, %rd3;
                ld.global.f32 %f1, [%rd4];
            ASTORE:
                st.shared.f32 [%sa], %f1;

                // Bs[ty][tx] = op(B)[t + ty, col]
                add.u32 %r14, %t, %ty;
                mov.f32 %f2, {{Zero}};
                setp.lt.u32 %p3, %col, %n;
                setp.lt.and.u32 %p3, %r14, %k, %p3;
                @!%p3 bra BSTORE;
                mad.lo.u32 %r15, %r14, %n, %col;
                mad.lo.u32 %r16, %col, %k, %r14;
                selp.u32 %r17, %r16, %r15, %ptb;
                mul.wide.u32 %rd5, %r17, 4;
                add.u64 %rd6, %rd2, %rd5;
                ld.global.f32 %f2, [%rd6];
            BSTORE:
                st.shared.f32 [%sb], %f2;
                bar.sync 0;
            """);

        for (int kk = 0; kk < Tile; kk++)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $"    ld.shared.f32 %f3, [%sarow+{kk * 4}];");
            sb.AppendLine(CultureInfo.InvariantCulture, $"    ld.shared.f32 %f4, [%sbcol+{kk * Tile * 4}];");
            sb.AppendLine("    fma.rn.f32 %acc, %f3, %f4, %acc;");
        }

        sb.AppendLine(CultureInfo.InvariantCulture, $$"""
                bar.sync 0;
                add.u32 %t, %t, {{Tile}};
                bra TILE;

            STORE:
                setp.lt.u32 %p4, %row, %m;
                setp.lt.and.u32 %p4, %col, %n, %p4;
                @!%p4 bra DONE;
                mad.lo.u32 %r18, %row, %n, %col;
                mul.wide.u32 %rd7, %r18, 4;
                ld.param.u64 %rd8, [p_c];
                cvta.to.global.u64 %rd8, %rd8;
                ld.param.u32 %r20, [p_sc];
                mul.lo.u32 %r21, %r19, %r20;
                mul.wide.u32 %rd10, %r21, 4;
                add.u64 %rd8, %rd8, %rd10;
                add.u64 %rd9, %rd8, %rd7;
                ld.param.f32 %f5, [p_beta];
                setp.eq.f32 %p5, %f5, {{Zero}};
                @%p5 bra WRITE;
                ld.global.f32 %f6, [%rd9];
                fma.rn.f32 %acc, %f5, %f6, %acc;
            WRITE:
                st.global.f32 [%rd9], %acc;
            DONE:
                ret;
            }
            """);
    }

    // c[i] = a[i] + v[i % cols]; `stored`: v kept as stored, read by its element read (PtxKernels.StoredOperands), else
    // float32's words.
    private static void AddRowVector(StringBuilder sb, ElementGain? stored) =>
        Elementwise(sb, "add_rowvec_f32", ["a", "v", "c"], [("u32", "cols")],
            $"""
            rem.u32 %r5, %i, %s_cols;
            mul.wide.u32 %rd1, %r5, {ValueBytes(stored)};
            add.u64 %rd2, %b_v, %rd1;
            ld.global.f32 %f1, [%a_a];
            {ValueLoad(stored, "[%rd2]", "%f2")}
            add.f32 %f3, %f1, %f2;
            st.global.f32 [%a_c], %f3;
            """, ValueRegisters(stored));
}
