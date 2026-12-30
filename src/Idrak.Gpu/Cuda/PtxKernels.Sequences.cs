// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// PTX for the operations over a state carried along a sequence (Backend.Sequences.cs). Their order and arithmetic are the
// CPU's (CpuBackend.Sequences.cs) and Vulkan's (VulkanKernels.Sequences.cs): one fused multiply-add chain a sum, in order
// from zero (rule 86).
//
// The gated delta rule changes each column of a head's memory apart from the others, so a thread takes one column of one
// head through every step of the run in one launch: no thread waits for another, and consecutive threads read consecutive
// columns of the same row (coalesced, rule 83).
// - gated_delta_K, a module of its own for each key size K up to DeltaKeysHeld: the thread loads its column once, all loads
//   in flight together (rule 80), keeps it in registers for the whole run and stores it once at the end. The keys and
//   queries, the same for every column of a head, are read four values a load where K allows.
// - gated_delta_f32, for a larger key size: the column stays in memory, read and written each step.
//
// | Kernel              | Arguments                                                                                       | Thread                    |
// |---------------------|-------------------------------------------------------------------------------------------------|---------------------------|
// | gated_delta_K       | queries, keys, values, decay, rate, state, output; steps, keyheads, heads, valuedim, keyrun; n  | a column of a head        |
// | gated_delta_f32     | as gated_delta_K, keydim after keyrun                                                           | a column of a head        |
// | causal_depthwise_f32| input, history, taps, output; steps, channels, kernel, dilation, silu; n                        | a channel of a step       |
// | causal_history_f32  | input, history; steps, channels, before; n                                                      | a channel of a row        |
// | softplus_decay_f32  | input, shift, lograte, output; columns; n                                                       | an element                |
internal static partial class PtxKernels
{
    /// <summary>The kernels of this file in the main module.</summary>
    public static readonly string[] SequenceNames = ["gated_delta_f32", "causal_depthwise_f32", "causal_history_f32", "softplus_decay_f32"];

    /// <summary>The largest key size whose memory column a thread keeps in registers through a run (a thread has at most 255).</summary>
    public const int DeltaKeysHeld = 192;

    /// <summary>The kernel <see cref="GatedDeltaHeld"/> writes for a key size.</summary>
    public static string GatedDeltaName(int keyDim) => string.Create(CultureInfo.InvariantCulture, $"gated_delta_{keyDim}");

    // A thread's place, from %i = ((b · heads + h) · valuedim + j): %r4 the head of the batch, %r5 = j, %r6 = b, %r7 = h,
    // %r8 its key head. Then its addresses: %rd4 its column's first value and %rd5 the bytes between the column's values,
    // %rd6 and %rd7 step 0's key and query, %rd8 bytes to the next step's; %rd9 its value and %rd10 its output of step 0,
    // %rd11 bytes to the next step's; %rd12 and %rd13 its decay and rate of step 0, %rd14 bytes to the next step's.
    private static string DeltaPlace(string keyDim) => $"""
        div.u32 %r4, %i, %s_valuedim;
        mul.lo.u32 %r5, %r4, %s_valuedim;
        sub.u32 %r5, %i, %r5;
        div.u32 %r6, %r4, %s_heads;
        mul.lo.u32 %r7, %r6, %s_heads;
        sub.u32 %r7, %r4, %r7;
        div.u32 %r8, %r7, %s_keyrun;
        rem.u32 %r8, %r8, %s_keyheads;
        mul.lo.u32 %r9, %r4, {keyDim};
        mul.wide.u32 %rd4, %r9, %s_valuedim;
        cvt.u64.u32 %rd1, %r5;
        add.u64 %rd4, %rd4, %rd1;
        shl.b64 %rd4, %rd4, 2;
        add.u64 %rd4, %b_state, %rd4;
        mul.wide.u32 %rd5, %s_valuedim, 4;
        mul.lo.u32 %r9, %s_steps, %s_keyheads;
        mul.lo.u32 %r9, %r9, %r6;
        add.u32 %r9, %r9, %r8;
        mul.wide.u32 %rd1, %r9, {keyDim};
        shl.b64 %rd1, %rd1, 2;
        add.u64 %rd6, %b_keys, %rd1;
        add.u64 %rd7, %b_queries, %rd1;
        mul.wide.u32 %rd8, %s_keyheads, {keyDim};
        shl.b64 %rd8, %rd8, 2;
        mul.lo.u32 %r9, %s_steps, %s_heads;
        mul.lo.u32 %r9, %r9, %r6;
        add.u32 %r9, %r9, %r7;
        mul.wide.u32 %rd1, %r9, 4;
        add.u64 %rd12, %b_decay, %rd1;
        add.u64 %rd13, %b_rate, %rd1;
        mul.wide.u32 %rd14, %s_heads, 4;
        mul.wide.u32 %rd1, %r9, %s_valuedim;
        cvt.u64.u32 %rd2, %r5;
        add.u64 %rd1, %rd1, %rd2;
        shl.b64 %rd1, %rd1, 2;
        add.u64 %rd9, %b_values, %rd1;
        add.u64 %rd10, %b_output, %rd1;
        mul.wide.u32 %rd11, %s_heads, %s_valuedim;
        shl.b64 %rd11, %rd11, 2;
        """;

    // The step's correction %f7 = rate · (value - decay · %f1), %f4 its decay.
    private const string DeltaCorrection = """
        ld.global.f32 %f4, [%rd12];
        ld.global.f32 %f5, [%rd13];
        ld.global.f32 %f6, [%rd9];
        neg.f32 %f7, %f4;
        fma.rn.f32 %f7, %f7, %f1, %f6;
        mul.rn.f32 %f7, %f5, %f7;
        """;

    private const string DeltaNextStep = """
        add.u64 %rd6, %rd6, %rd8;
        add.u64 %rd7, %rd7, %rd8;
        add.u64 %rd9, %rd9, %rd11;
        add.u64 %rd10, %rd10, %rd11;
        add.u64 %rd12, %rd12, %rd14;
        add.u64 %rd13, %rd13, %rd14;
        """;

    private static readonly string[] DeltaPointers = ["queries", "keys", "values", "decay", "rate", "state", "output"];

    /// <summary>
    /// The module of <c>gated_delta_K</c> for a key size of at most <see cref="DeltaKeysHeld"/>: a thread keeps its column of
    /// a head's memory in registers through every step of the run.
    /// </summary>
    public static string GatedDeltaHeld(int keyDim)
    {
        var sb = new StringBuilder(".version 6.0\n.target sm_50\n.address_size 64\n\n");
        string keys = keyDim.ToString(CultureInfo.InvariantCulture);
        var body = new StringBuilder();
        body.Append(CultureInfo.InvariantCulture, $"""
            .reg .f32 %m<{keyDim}>;
            .reg .f32 %k<{keyDim}>;
            .reg .f32 %q<{keyDim}>;
            {DeltaPlace(keys)}
            mov.u64 %rd3, %rd4;

            """);
        for (int i = 0; i < keyDim; i++)
        {
            body.Append(CultureInfo.InvariantCulture, $"ld.global.f32 %m{i}, [%rd3];\n");
            if (i + 1 < keyDim)
            {
                body.Append("add.u64 %rd3, %rd3, %rd5;\n");
            }
        }

        body.Append("""
            mov.u32 %r20, 0;
            GD_STEP:
            mov.f32 %f1, 0f00000000;

            """);
        for (int i = 0; i < keyDim; i += Vector(i))
        {
            Load("%k", "%rd6", i);
            for (int j = i; j < i + Vector(i); j++)
            {
                body.Append(CultureInfo.InvariantCulture, $"fma.rn.f32 %f1, %k{j}, %m{j}, %f1;\n");
            }
        }

        body.Append(DeltaCorrection).Append("\nmov.f32 %f9, 0f00000000;\n");
        for (int i = 0; i < keyDim; i += Vector(i))
        {
            Load("%q", "%rd7", i);
            for (int j = i; j < i + Vector(i); j++)
            {
                body.Append(CultureInfo.InvariantCulture, $"""
                    mul.rn.f32 %m{j}, %f4, %m{j};
                    fma.rn.f32 %m{j}, %k{j}, %f7, %m{j};
                    fma.rn.f32 %f9, %q{j}, %m{j}, %f9;

                    """);
            }
        }

        body.Append(CultureInfo.InvariantCulture, $"""
            st.global.f32 [%rd10], %f9;
            {DeltaNextStep}
            add.u32 %r20, %r20, 1;
            setp.lt.u32 %p1, %r20, %s_steps;
            @%p1 bra GD_STEP;

            """);
        for (int i = 0; i < keyDim; i++)
        {
            body.Append(CultureInfo.InvariantCulture, $"st.global.f32 [%rd4], %m{i};\n");
            if (i + 1 < keyDim)
            {
                body.Append("add.u64 %rd4, %rd4, %rd5;\n");
            }
        }

        Elementwise(sb, GatedDeltaName(keyDim), DeltaPointers, [("u32", "steps"), ("u32", "keyheads"), ("u32", "heads"), ("u32", "valuedim"), ("u32", "keyrun")], body.ToString());
        return sb.ToString();

        // Values a load takes from value `i` of a key or query: four where every vector starts at a multiple of 16 bytes
        // (the storages do).
        int Vector(int i) => keyDim % 4 == 0 ? 4 : 1;

        void Load(string registers, string address, int i) => body.Append(Vector(i) == 4
            ? string.Create(CultureInfo.InvariantCulture, $"ld.global.v4.f32 {{{registers}{i}, {registers}{i + 1}, {registers}{i + 2}, {registers}{i + 3}}}, [{address}+{4 * i}];\n")
            : string.Create(CultureInfo.InvariantCulture, $"ld.global.f32 {registers}{i}, [{address}+{4 * i}];\n"));
    }

    private static void BuildSequences(StringBuilder sb)
    {
        Elementwise(sb, "gated_delta_f32", DeltaPointers, [("u32", "steps"), ("u32", "keyheads"), ("u32", "heads"), ("u32", "valuedim"), ("u32", "keyrun"), ("u32", "keydim")],
            $"""
            {DeltaPlace("%s_keydim")}
            mov.u32 %r20, 0;
            GD_STEP:
            mov.f32 %f1, {Zero};
            mov.u64 %rd1, %rd6;
            mov.u64 %rd2, %rd4;
            mov.u32 %r21, 0;
            GD_READ:
            ld.global.f32 %f2, [%rd1];
            ld.global.f32 %f3, [%rd2];
            fma.rn.f32 %f1, %f2, %f3, %f1;
            add.u64 %rd1, %rd1, 4;
            add.u64 %rd2, %rd2, %rd5;
            add.u32 %r21, %r21, 1;
            setp.lt.u32 %p1, %r21, %s_keydim;
            @%p1 bra GD_READ;
            {DeltaCorrection}
            mov.f32 %f9, {Zero};
            mov.u64 %rd1, %rd6;
            mov.u64 %rd2, %rd4;
            mov.u64 %rd3, %rd7;
            mov.u32 %r21, 0;
            GD_UPDATE:
            ld.global.f32 %f2, [%rd1];
            ld.global.f32 %f3, [%rd2];
            ld.global.f32 %f8, [%rd3];
            mul.rn.f32 %f3, %f4, %f3;
            fma.rn.f32 %f3, %f2, %f7, %f3;
            st.global.f32 [%rd2], %f3;
            fma.rn.f32 %f9, %f8, %f3, %f9;
            add.u64 %rd1, %rd1, 4;
            add.u64 %rd2, %rd2, %rd5;
            add.u64 %rd3, %rd3, 4;
            add.u32 %r21, %r21, 1;
            setp.lt.u32 %p1, %r21, %s_keydim;
            @%p1 bra GD_UPDATE;
            st.global.f32 [%rd10], %f9;
            {DeltaNextStep}
            add.u32 %r20, %r20, 1;
            setp.lt.u32 %p1, %r20, %s_steps;
            @%p1 bra GD_STEP;
            """);

        // %i = (b · steps + t) · channels + c. The taps are walked from the oldest position: `at` = t - (kernel - 1) ·
        // dilation, then `dilation` later each; before the input's first position the value is the history's.
        Elementwise(sb, "causal_depthwise_f32", ["input", "history", "taps", "output"], [("u32", "steps"), ("u32", "channels"), ("u32", "kernel"), ("u32", "dilation"), ("u32", "silu")],
            $"""
            div.u32 %r4, %i, %s_channels;
            mul.lo.u32 %r5, %r4, %s_channels;
            sub.u32 %r5, %i, %r5;
            div.u32 %r6, %r4, %s_steps;
            mul.lo.u32 %r7, %r6, %s_steps;
            sub.u32 %r7, %r4, %r7;
            sub.u32 %r8, %s_kernel, 1;
            mul.lo.u32 %r8, %r8, %s_dilation;
            sub.u32 %r9, %r7, %r8;
            mul.lo.u32 %r10, %r6, %s_steps;
            mul.lo.u32 %r11, %r6, %r8;
            add.u32 %r11, %r11, %r8;
            mul.wide.u32 %rd1, %r5, 4;
            add.u64 %rd4, %b_taps, %rd1;
            mul.wide.u32 %rd5, %s_channels, 4;
            mov.f32 %f1, {Zero};
            mov.u32 %r12, 0;
            CD_TAP:
            setp.lt.s32 %p1, %r9, 0;
            selp.b64 %rd2, %b_history, %b_input, %p1;
            selp.b32 %r13, %r11, %r10, %p1;
            add.u32 %r13, %r13, %r9;
            mul.wide.u32 %rd3, %r13, %s_channels;
            shl.b64 %rd3, %rd3, 2;
            add.u64 %rd3, %rd3, %rd1;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.f32 %f2, [%rd4];
            ld.global.f32 %f3, [%rd2];
            fma.rn.f32 %f1, %f2, %f3, %f1;
            add.u64 %rd4, %rd4, %rd5;
            add.u32 %r9, %r9, %s_dilation;
            add.u32 %r12, %r12, 1;
            setp.lt.u32 %p2, %r12, %s_kernel;
            @%p2 bra CD_TAP;
            setp.eq.u32 %p3, %s_silu, 0;
            @%p3 bra CD_STORE;
            {SigmoidOf("%f4", "%f1")}
            mul.rn.f32 %f1, %f1, %f4;
            CD_STORE:
            st.global.f32 [%a_output], %f1;
            """);

        // %i = b · channels + c: the history's `before` positions, oldest first, each from the position `steps` later (its
        // own while there is one, then the input's), so a thread reads a position before it writes it.
        Elementwise(sb, "causal_history_f32", ["input", "history"], [("u32", "steps"), ("u32", "channels"), ("u32", "before")],
            """
            div.u32 %r4, %i, %s_channels;
            mul.lo.u32 %r5, %r4, %s_channels;
            sub.u32 %r5, %i, %r5;
            mul.wide.u32 %rd1, %r5, 4;
            mul.lo.u32 %r6, %r4, %s_before;
            mul.lo.u32 %r7, %r4, %s_steps;
            mov.u32 %r8, 0;
            CH_NEXT:
            add.u32 %r9, %r8, %s_steps;
            setp.lt.u32 %p1, %r9, %s_before;
            selp.b64 %rd2, %b_history, %b_input, %p1;
            add.u32 %r10, %r6, %r9;
            add.u32 %r11, %r7, %r9;
            sub.u32 %r11, %r11, %s_before;
            selp.b32 %r12, %r10, %r11, %p1;
            mul.wide.u32 %rd3, %r12, %s_channels;
            shl.b64 %rd3, %rd3, 2;
            add.u64 %rd3, %rd3, %rd1;
            add.u64 %rd2, %rd2, %rd3;
            ld.global.f32 %f1, [%rd2];
            add.u32 %r13, %r6, %r8;
            mul.wide.u32 %rd4, %r13, %s_channels;
            shl.b64 %rd4, %rd4, 2;
            add.u64 %rd4, %rd4, %rd1;
            add.u64 %rd4, %b_history, %rd4;
            st.global.f32 [%rd4], %f1;
            add.u32 %r8, %r8, 1;
            setp.lt.u32 %p2, %r8, %s_before;
            @%p2 bra CH_NEXT;
            """);

        // The steps of sigmoid_f32, log_f32 and exp_f32, each rounded on its own (.rn: ptxas fuses none), so the bits are those
        // kernels' one after another. The three values are loaded together (rule 80).
        Elementwise(sb, "softplus_decay_f32", ["input", "shift", "lograte", "output"], [("u32", "columns")],
            $"""
            rem.u32 %r4, %i, %s_columns;
            mul.wide.u32 %rd1, %r4, 4;
            add.u64 %rd2, %b_shift, %rd1;
            add.u64 %rd3, %b_lograte, %rd1;
            ld.global.f32 %f1, [%a_input];
            ld.global.f32 %f2, [%rd2];
            ld.global.f32 %f3, [%rd3];
            add.rn.f32 %f1, %f1, %f2;
            max.f32 %f4, %f1, {Zero};
            abs.f32 %f5, %f1;
            {SigmoidQuick("%f6", "%f5")}
            lg2.approx.ftz.f32 %f6, %f6;
            mul.rn.f32 %f6, %f6, {Ln2};
            sub.rn.f32 %f4, %f4, %f6;
            mul.rn.f32 %f3, %f3, {Log2E};
            ex2.approx.ftz.f32 %f3, %f3;
            neg.f32 %f3, %f3;
            mul.rn.f32 %f4, %f4, %f3;
            mul.rn.f32 %f4, %f4, {Log2E};
            ex2.approx.ftz.f32 %f4, %f4;
            st.global.f32 [%a_output], %f4;
            """);
    }
}
