// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Numerics;
using System.Text;
using Idrak.Abstraction.Devices;

namespace Idrak.Gpu.Cuda;

// Linear attention over a per-sequence state (Backend.LinearAttention; the CPU's CpuBackend.LinearAttention.cs is its
// working model, Vulkan's VulkanKernels.LinearAttention.cs the same layout on its own device) and the short causal
// convolution with its carry. Two forms: the recurrence's own kernel (LinearRecurrentModule: a value column to some lanes
// of a warp, no shared memory and no barrier), and the chunked kernel below.
//
// The chunked linear attention: a block a (value-column block, state head, sequence) of LinearThreads threads, `columns` value columns
// by `groups` row groups (groups = LinearThreads / columns): thread (r, c) holds the head's state S[a, b] for column
// b = block · columns + c and rows a ≡ r modulo the groups (`rowSlots` of them) in registers from the first token to the
// last. A value column's work is its own given the chunk's A and M, so a head's columns spread over blocks. Its tokens run
// in chunks of the pushed length (at most the kernel's `capacity`; 1 the recurrence), with G_i the cumulative log-decay to
// token i:
//   1. the chunk's q and k into shared memory, each row normalized (L2 where asked: x / sqrt(Σ x² + eps), q times the
//      scale), G (per key channel, or the head's) and β;
//   2. A_ij = β_i Σ_x k_ix k_jx e^{G_ix − G_jx} (delta, j < i) and M_ij = Σ_x q_ix k_jx e^{G_ix − G_jx} (j ≤ i);
//   3. each token i in turn: w_i = S0ᵀ (e^{G_i} ⊙ k_i) and y0_i = S0ᵀ (e^{G_i} ⊙ q_i), each a column's sum over its row
//      groups in group order through shared memory; u_i = β_i (v_i − w_i) (delta) or β_i v_i (additive);
//   4. u_i −= A_ij u_j for j < i in order (a column's thread alone, tokens in order);
//   5. y_i = y0_i + Σ_{j ≤ i} M_ij u_j in order;
//   6. S ← e^{G_last} ⊙ S + Σ_j (e^{G_last − G_j} ⊙ k_j) ⊗ u_j (rows), j in order.
// Every exponent is a difference of cumulative log-decays that is never above 0 (j ≤ i), so nothing overflows. A chunk of
// one token is the recurrence (decay, write, read). Tokens before a sequence's start leave its state and output zeros.
// Every sum is in an order the sizes fix (rule 86); the shared memory is the module's dynamic block (rule 84).
internal static partial class PtxKernels
{
    /// <summary>A linear-attention block's threads (its value columns by its row groups).</summary>
    internal const int LinearThreads = 256;

    /// <summary>The row slots a linear-attention kernel may hold in registers, at most (the key dim it takes: slots · row groups).</summary>
    internal const int LinearRowSlotsMost = 32;

    /// <summary>The linear-attention kernel's parameters.</summary>
    internal const int LinearAttentionParameterCount = 18;

    /// <summary>The causal convolution's parameters.</summary>
    internal const int CausalConvParameterCount = 12;

    /// <summary>The linear-attention kernel's name: the rule, the gate's kind (0 none, 1 a head's, 2 a key channel's), the chunk capacity, the row slots and the value columns a block takes.</summary>
    internal static string LinearAttentionName(bool delta, int gateKind, int capacity, int rowSlots, int columns) => string.Create(CultureInfo.InvariantCulture,
        $"linear_attention_{(delta ? "delta" : "additive")}_g{gateKind}_c{capacity}_r{rowSlots}_b{columns}");

    /// <summary>
    /// The shared memory (bytes) of the linear-attention kernel of a gate kind, a chunk capacity, row slots and value columns:
    /// the chunk's q and k, its cumulative log-decays, β, the norm factors, A and M, u and y0 for the block's columns, and
    /// the row groups' partial sums.
    /// </summary>
    internal static int LinearAttentionShared(int gateKind, int capacity, int rowSlots, int columns)
    {
        var (qn, kn, cum, betas, factors, am, u, y0, red, total) = LinearLayout(gateKind, capacity, rowSlots, columns);
        _ = (qn, kn, cum, betas, factors, am, u, y0, red);
        return 4 * total;
    }

    // The shared memory's places (floats): q, k [capacity][dkMost], G [capacity][key channels or 1], β, the norm factors (q's,
    // then k's), A then M [capacity][capacity], u and y0 [capacity][columns], the partial sums (w's, then y0's) [groups][columns].
    private static (int Qn, int Kn, int Cum, int Betas, int Factors, int Am, int U, int Y0, int Red, int Total) LinearLayout(int gateKind, int capacity, int rowSlots,
        int columns)
    {
        int groups = LinearThreads / columns, dkMost = groups * rowSlots, c = capacity;
        int cumSize = gateKind == 2 ? c * dkMost : gateKind == 1 ? c : 0;
        int qn = 0, kn = qn + c * dkMost, cum = kn + c * dkMost, betas = cum + cumSize, factors = betas + c, am = factors + 2 * c, u = am + 2 * c * c;
        int y0 = u + c * columns, red = y0 + c * columns, total = red + 2 * groups * columns;
        return (qn, kn, cum, betas, factors, am, u, y0, red, total);
    }

    /// <summary>
    /// The module (PTX 6.0, sm_50) of the fused linear attention of a rule (delta, or additive) and a gate kind (0 none, 1 per
    /// head, 2 per key channel) over chunks of at most <paramref name="capacity"/> tokens (a power of two; 1 the recurrence),
    /// for key dims up to <paramref name="rowSlots"/> times the row groups (LinearThreads / <paramref name="columns"/>).
    /// Parameters: q, k, v, gate, beta, state, y, starts (a call without a gate, β or starts passes 0 there: the flags say
    /// which it reads), heads, key heads, value heads, key dim, value dim, tokens, the chunk length, flags (1 L2 norm, 2 β
    /// given, 4 starts given), the norm's epsilon, the scale. Grid: (value dim / columns, heads, sequences); LinearThreads
    /// threads; <see cref="LinearAttentionShared"/> bytes of dynamic shared memory.
    /// </summary>
    internal static (string Name, string Source) LinearAttentionModule(PtxHeader header, bool delta, int gateKind, int capacity, int rowSlots, int columns)
    {
        string name = LinearAttentionName(delta, gateKind, capacity, rowSlots, columns);
        int groups = LinearThreads / columns, dkMost = groups * rowSlots, c = capacity, T = LinearThreads;
        int lgD = BitOperations.Log2((uint)dkMost), lgC = BitOperations.Log2((uint)c), lgB = BitOperations.Log2((uint)columns);
        var (oQn, oKn, oCum, oBetas, oFactors, oAm, oU, oY0, oRed, _) = LinearLayout(gateKind, capacity, rowSlots, columns);
        var s = new StringBuilder();
        void L(string line) => s.Append("    ").AppendLine(line);
        void Label(string label) => s.Append(label).AppendLine(":");
        string I(int value) => value.ToString(CultureInfo.InvariantCulture);
        string At(int floats) => I(4 * floats);

        s.AppendLine(CultureInfo.InvariantCulture, $".version {header.Version("6.0")}");
        s.AppendLine(CultureInfo.InvariantCulture, $".target {header.Target("sm_50")}");
        s.AppendLine(".address_size 64");
        s.AppendLine(CultureInfo.InvariantCulture, $".extern .shared .align 16 .b8 {name}_smem[];");
        s.AppendLine(CultureInfo.InvariantCulture, $".visible .entry {name}(");
        s.AppendLine("    .param .u64 p_q, .param .u64 p_k, .param .u64 p_v, .param .u64 p_gate, .param .u64 p_beta, .param .u64 p_state, .param .u64 p_y, .param .u64 p_starts,");
        s.AppendLine("    .param .u32 p_heads, .param .u32 p_kheads, .param .u32 p_vheads, .param .u32 p_dk, .param .u32 p_dv, .param .u32 p_tokens, .param .u32 p_chunk,");
        s.AppendLine("    .param .u32 p_flags, .param .f32 p_eps, .param .f32 p_scale");
        s.AppendLine(")");
        s.AppendLine(CultureInfo.InvariantCulture, $".maxntid {T}, 1, 1");
        s.AppendLine(EntryOpen());
        L(".reg .pred %p<16>;");
        L(".reg .pred %inCol, %norm, %hasBeta, %hasStarts, %pin, %pa;");
        L(".reg .b32 %r<24>;");
        L(".reg .b32 %heads, %kh_n, %vh_n, %dk, %dv, %tokens, %len, %flags, %th, %col, %grp, %blk, %h, %sq, %b, %kh, %vh, %start;");
        L(".reg .b32 %t0, %n, %i, %j, %e, %a, %sm, %stBase, %rowQK, %t, %ii, %jj;");
        L(".reg .b64 %rd<12>;");
        L(".reg .b64 %pq, %pk, %pv, %pg, %pb, %pst, %py, %pstarts;");
        L(".reg .f32 %f<32>;");
        L(".reg .f32 %eps, %scale, %wp, %yp, %kk, %qk, %acc, %last;");
        L(string.Create(CultureInfo.InvariantCulture, $".reg .f32 %st<{rowSlots}>;"));
        foreach (var (reg, param) in new[] { ("%pq", "p_q"), ("%pk", "p_k"), ("%pv", "p_v"), ("%pg", "p_gate"), ("%pb", "p_beta"), ("%pst", "p_state"), ("%py", "p_y"), ("%pstarts", "p_starts") })
        {
            L($"ld.param.u64 {reg}, [{param}];");
            L($"cvta.to.global.u64 {reg}, {reg};");
        }

        L("ld.param.u32 %heads, [p_heads];");
        L("ld.param.u32 %kh_n, [p_kheads];");
        L("ld.param.u32 %vh_n, [p_vheads];");
        L("ld.param.u32 %dk, [p_dk];");
        L("ld.param.u32 %dv, [p_dv];");
        L("ld.param.u32 %tokens, [p_tokens];");
        L("ld.param.u32 %len, [p_chunk];");
        L("ld.param.u32 %flags, [p_flags];");
        L("ld.param.f32 %eps, [p_eps];");
        L("ld.param.f32 %scale, [p_scale];");
        L("mov.u32 %th, %tid.x;");
        L($"and.b32 %col, %th, {I(columns - 1)};");
        L($"shr.u32 %grp, %th, {I(lgB)};");
        L("mov.u32 %blk, %ctaid.x;");
        L("mov.u32 %h, %ctaid.y;");
        L("mov.u32 %sq, %ctaid.z;");
        L($"mad.lo.u32 %b, %blk, {I(columns)}, %col;");
        L("setp.lt.u32 %inCol, %b, %dv;");
        L("mul.lo.u32 %r0, %h, %kh_n;");
        L("div.u32 %kh, %r0, %heads;");
        L("and.b32 %r0, %flags, 8;");                                        // key heads tiled: h mod key heads
        L("setp.ne.u32 %p9, %r0, 0;");
        L("@%p9 rem.u32 %kh, %h, %kh_n;");
        L("mul.lo.u32 %r0, %h, %vh_n;");
        L("div.u32 %vh, %r0, %heads;");
        L("and.b32 %r0, %flags, 1;");
        L("setp.ne.u32 %norm, %r0, 0;");
        L("and.b32 %r0, %flags, 2;");
        L("setp.ne.u32 %hasBeta, %r0, 0;");
        L("and.b32 %r0, %flags, 4;");
        L("setp.ne.u32 %hasStarts, %r0, 0;");
        L("mov.u32 %start, 0;");
        L("@!%hasStarts bra NOSTARTS;");
        L("mul.wide.u32 %rd0, %sq, 4;");
        L("add.u64 %rd0, %rd0, %pstarts;");
        L("ld.global.s32 %r0, [%rd0];");
        L("max.s32 %r0, %r0, 0;");
        L("min.s32 %r0, %r0, %tokens;");
        L("mov.u32 %start, %r0;");
        Label("NOSTARTS");
        L($"mov.u32 %sm, {name}_smem;");
        L("mad.lo.u32 %stBase, %sq, %heads, %h;");
        L("mul.lo.u32 %stBase, %stBase, %dk;");

        // The head's state, this thread's rows of column b (zeros past the key dim or the value dim).
        for (int slot = 0; slot < rowSlots; slot++)
        {
            L($"add.u32 %a, %grp, {I(groups * slot)};");
            L($"mov.f32 %st{I(slot)}, 0f00000000;");
            L("setp.lt.u32 %pa, %a, %dk;");
            L("and.pred %pa, %pa, %inCol;");
            L("add.u32 %r0, %stBase, %a;");
            L("mad.lo.u32 %r0, %r0, %dv, %b;");
            L("mul.wide.u32 %rd0, %r0, 4;");
            L("add.u64 %rd0, %rd0, %pst;");
            L($"@%pa ld.global.f32 %st{I(slot)}, [%rd0];");
        }

        // Tokens before the start: output zeros.
        L("mov.u32 %t, %grp;");
        Label("ZL");
        L("setp.ge.u32 %p0, %t, %start;");
        L("@%p0 bra ZL_END;");
        L("mad.lo.u32 %r0, %sq, %tokens, %t;");
        L("mad.lo.u32 %r0, %r0, %heads, %h;");
        L("mad.lo.u32 %r0, %r0, %dv, %b;");
        L("mul.wide.u32 %rd0, %r0, 4;");
        L("add.u64 %rd0, %rd0, %py;");
        L("@%inCol st.global.f32 [%rd0], 0f00000000;");
        L($"add.u32 %t, %t, {I(groups)};");
        L("bra ZL;");
        Label("ZL_END");

        // The chunks.
        L("mov.u32 %t0, %start;");
        Label("CL");
        L("setp.ge.u32 %p0, %t0, %tokens;");
        L("@%p0 bra CL_END;");
        L("sub.u32 %n, %tokens, %t0;");
        L("min.u32 %n, %n, %len;");

        // 1. q and k as read (rows past n or the key dim left as they are: never read as values).
        for (int p = 0; p < (c * dkMost + T - 1) / T; p++)
        {
            L($"add.u32 %e, %th, {I(p * T)};");
            L($"shr.u32 %i, %e, {I(lgD)};");
            L($"and.b32 %a, %e, {I(dkMost - 1)};");
            L("setp.lt.u32 %p1, %i, %n;");
            L("setp.lt.u32 %p2, %a, %dk;");
            L("and.pred %p1, %p1, %p2;");
            if ((p + 1) * T > c * dkMost)
            {
                L($"setp.lt.and.u32 %p1, %e, {I(c * dkMost)}, %p1;");
            }

            L("add.u32 %r0, %t0, %i;");
            L("mad.lo.u32 %r0, %sq, %tokens, %r0;");
            L("mad.lo.u32 %r0, %r0, %kh_n, %kh;");
            L("mad.lo.u32 %r0, %r0, %dk, %a;");
            L("mul.wide.u32 %rd0, %r0, 4;");
            L("add.u64 %rd1, %rd0, %pq;");
            L("add.u64 %rd2, %rd0, %pk;");
            L("@%p1 ld.global.nc.f32 %f1, [%rd1];");
            L("@%p1 ld.global.nc.f32 %f2, [%rd2];");
            L("shl.b32 %r1, %e, 2;");
            L("add.u32 %r1, %r1, %sm;");
            L($"@%p1 st.shared.f32 [%r1+{At(oQn)}], %f1;");
            L($"@%p1 st.shared.f32 [%r1+{At(oKn)}], %f2;");
        }

        if (gateKind == 2)
        {
            // Each key channel's cumulative log-decay over the chunk, its tokens in order (a thread a channel: dk ≤ dkMost ≤ T).
            L("setp.lt.u32 %p1, %th, %dk;");
            L("@!%p1 bra GC_END;");
            L("mov.f32 %acc, 0f00000000;");
            L("mov.u32 %i, 0;");
            Label("GC");
            L("setp.ge.u32 %p2, %i, %n;");
            L("@%p2 bra GC_END;");
            L("add.u32 %r0, %t0, %i;");
            L("mad.lo.u32 %r0, %sq, %tokens, %r0;");
            L("mad.lo.u32 %r0, %r0, %heads, %h;");
            L("mad.lo.u32 %r0, %r0, %dk, %th;");
            L("mul.wide.u32 %rd0, %r0, 4;");
            L("add.u64 %rd0, %rd0, %pg;");
            L("ld.global.nc.f32 %f1, [%rd0];");
            L("add.f32 %acc, %acc, %f1;");
            L($"shl.b32 %r1, %i, {I(lgD)};");
            L("add.u32 %r1, %r1, %th;");
            L("shl.b32 %r1, %r1, 2;");
            L("add.u32 %r1, %r1, %sm;");
            L($"st.shared.f32 [%r1+{At(oCum)}], %acc;");
            L("add.u32 %i, %i, 1;");
            L("bra GC;");
            Label("GC_END");
        }
        else if (gateKind == 1)
        {
            L("setp.ne.u32 %p1, %th, 0;");
            L("@%p1 bra GH_END;");
            L("mov.f32 %acc, 0f00000000;");
            L("mov.u32 %i, 0;");
            Label("GH");
            L("setp.ge.u32 %p2, %i, %n;");
            L("@%p2 bra GH_END;");
            L("add.u32 %r0, %t0, %i;");
            L("mad.lo.u32 %r0, %sq, %tokens, %r0;");
            L("mad.lo.u32 %r0, %r0, %heads, %h;");
            L("mul.wide.u32 %rd0, %r0, 4;");
            L("add.u64 %rd0, %rd0, %pg;");
            L("ld.global.nc.f32 %f1, [%rd0];");
            L("add.f32 %acc, %acc, %f1;");
            L("shl.b32 %r1, %i, 2;");
            L("add.u32 %r1, %r1, %sm;");
            L($"st.shared.f32 [%r1+{At(oCum)}], %acc;");
            L("add.u32 %i, %i, 1;");
            L("bra GH;");
            Label("GH_END");
        }

        // β of each token (1 where none is given).
        L("setp.lt.u32 %p1, %th, %n;");
        L("mov.f32 %f1, 0f3F800000;");
        L("add.u32 %r0, %t0, %th;");
        L("mad.lo.u32 %r0, %sq, %tokens, %r0;");
        L("mad.lo.u32 %r0, %r0, %heads, %h;");
        L("mul.wide.u32 %rd0, %r0, 4;");
        L("add.u64 %rd0, %rd0, %pb;");
        L("and.pred %p2, %p1, %hasBeta;");
        L("@%p2 ld.global.nc.f32 %f1, [%rd0];");
        L("shl.b32 %r1, %th, 2;");
        L("add.u32 %r1, %r1, %sm;");
        L($"@%p1 st.shared.f32 [%r1+{At(oBetas)}], %f1;");
        L("bar.sync 0;");

        // Each row's norm factor: q's (times the scale) by threads [0, n), k's by [n, 2n); its squares summed in order.
        L("shl.b32 %r0, %n, 1;");
        L("setp.lt.u32 %p1, %th, %r0;");
        L("@!%p1 bra NF_END;");
        L("setp.ge.u32 %p2, %th, %n;");
        L("sub.u32 %r2, %th, %n;");
        L("selp.b32 %i, %r2, %th, %p2;");
        L($"shl.b32 %r1, %i, {I(lgD + 2)};");
        L("add.u32 %r1, %r1, %sm;");
        L($"selp.b32 %r3, {At(oKn)}, {At(oQn)}, %p2;");
        L("add.u32 %r1, %r1, %r3;");
        L("mov.f32 %acc, 0f00000000;");
        L("mov.u32 %a, 0;");
        Label("NFL");
        L("setp.ge.u32 %p3, %a, %dk;");
        L("@%p3 bra NFL_END;");
        L("ld.shared.f32 %f1, [%r1];");
        L("fma.rn.f32 %acc, %f1, %f1, %acc;");
        L("add.u32 %r1, %r1, 4;");
        L("add.u32 %a, %a, 1;");
        L("bra NFL;");
        Label("NFL_END");
        L("selp.f32 %f2, 0f3F800000, %scale, %p2;");
        L("add.f32 %f3, %acc, %eps;");
        L("sqrt.rn.f32 %f3, %f3;");
        L("div.rn.f32 %f4, %f2, %f3;");
        L("selp.f32 %f2, %f4, %f2, %norm;");
        L($"add.u32 %r2, %i, {I(c)};");
        L("selp.b32 %r2, %r2, %i, %p2;");
        L("shl.b32 %r2, %r2, 2;");
        L("add.u32 %r2, %r2, %sm;");
        L($"st.shared.f32 [%r2+{At(oFactors)}], %f2;");
        Label("NF_END");
        L("bar.sync 0;");
        for (int p = 0; p < (c * dkMost + T - 1) / T; p++)
        {
            L($"add.u32 %e, %th, {I(p * T)};");
            L($"shr.u32 %i, %e, {I(lgD)};");
            L($"and.b32 %a, %e, {I(dkMost - 1)};");
            L("setp.lt.u32 %p1, %i, %n;");
            L("setp.lt.u32 %p2, %a, %dk;");
            L("and.pred %p1, %p1, %p2;");
            if ((p + 1) * T > c * dkMost)
            {
                L($"setp.lt.and.u32 %p1, %e, {I(c * dkMost)}, %p1;");
            }

            L("shl.b32 %r1, %e, 2;");
            L("add.u32 %r1, %r1, %sm;");
            L("shl.b32 %r2, %i, 2;");
            L("add.u32 %r2, %r2, %sm;");
            L($"@%p1 ld.shared.f32 %f1, [%r1+{At(oQn)}];");
            L($"@%p1 ld.shared.f32 %f2, [%r1+{At(oKn)}];");
            L($"@%p1 ld.shared.f32 %f3, [%r2+{At(oFactors)}];");
            L($"@%p1 ld.shared.f32 %f4, [%r2+{At(oFactors + c)}];");
            L("@%p1 mul.f32 %f1, %f1, %f3;");
            L("@%p1 mul.f32 %f2, %f2, %f4;");
            L($"@%p1 st.shared.f32 [%r1+{At(oQn)}], %f1;");
            L($"@%p1 st.shared.f32 [%r1+{At(oKn)}], %f2;");
        }

        L("bar.sync 0;");

        // 2. A and M over the chunk's pairs (zeros above the diagonal and past n).
        for (int p = 0; p < (c * c + T - 1) / T; p++)
        {
            string tag = I(p);
            L($"add.u32 %e, %th, {I(p * T)};");
            L($"setp.lt.u32 %p4, %e, {I(c * c)};");
            L($"@!%p4 bra AM{tag}_END;");
            L($"shr.u32 %ii, %e, {I(lgC)};");
            L($"and.b32 %jj, %e, {I(c - 1)};");
            L("setp.lt.u32 %p5, %ii, %n;");
            L("setp.le.and.u32 %p5, %jj, %ii, %p5;");
            L("mov.f32 %kk, 0f00000000;");
            L("mov.f32 %qk, 0f00000000;");
            L($"@!%p5 bra AM{tag}_STORE;");
            L($"shl.b32 %r1, %ii, {I(lgD + 2)};");
            L("add.u32 %r1, %r1, %sm;");
            L($"shl.b32 %r2, %jj, {I(lgD + 2)};");
            L("add.u32 %r2, %r2, %sm;");
            L("mov.u32 %a, 0;");
            Label($"AM{tag}_X");
            L("setp.ge.u32 %p6, %a, %dk;");
            L($"@%p6 bra AM{tag}_XEND;");
            L($"ld.shared.f32 %f1, [%r1+{At(oKn)}];");
            L($"ld.shared.f32 %f2, [%r1+{At(oQn)}];");
            L($"ld.shared.f32 %f3, [%r2+{At(oKn)}];");
            if (gateKind == 2)
            {
                L($"ld.shared.f32 %f4, [%r1+{At(oCum)}];");
                L($"ld.shared.f32 %f5, [%r2+{At(oCum)}];");
                L("sub.f32 %f4, %f4, %f5;");
                Exp(L, "%f4");
                L("mul.f32 %f1, %f1, %f3;");
                L("mul.f32 %f2, %f2, %f3;");
                L("fma.rn.f32 %kk, %f1, %f4, %kk;");
                L("fma.rn.f32 %qk, %f2, %f4, %qk;");
            }
            else
            {
                L("fma.rn.f32 %kk, %f1, %f3, %kk;");
                L("fma.rn.f32 %qk, %f2, %f3, %qk;");
            }

            L("add.u32 %r1, %r1, 4;");
            L("add.u32 %r2, %r2, 4;");
            L("add.u32 %a, %a, 1;");
            L($"bra AM{tag}_X;");
            Label($"AM{tag}_XEND");
            if (gateKind == 1)
            {
                L("shl.b32 %r1, %ii, 2;");
                L("add.u32 %r1, %r1, %sm;");
                L("shl.b32 %r2, %jj, 2;");
                L("add.u32 %r2, %r2, %sm;");
                L($"ld.shared.f32 %f4, [%r1+{At(oCum)}];");
                L($"ld.shared.f32 %f5, [%r2+{At(oCum)}];");
                L("sub.f32 %f4, %f4, %f5;");
                Exp(L, "%f4");
                L("mul.f32 %kk, %kk, %f4;");
                L("mul.f32 %qk, %qk, %f4;");
            }

            Label($"AM{tag}_STORE");
            L("shl.b32 %r1, %e, 2;");
            L("add.u32 %r1, %r1, %sm;");
            if (delta)
            {
                L("shl.b32 %r2, %ii, 2;");
                L("add.u32 %r2, %r2, %sm;");
                L($"ld.shared.f32 %f1, [%r2+{At(oBetas)}];");
                L("mul.f32 %f1, %f1, %kk;");
                L("setp.lt.and.u32 %p6, %jj, %ii, %p5;");
                L("selp.f32 %f1, %f1, 0f00000000, %p6;");
                L($"st.shared.f32 [%r1+{At(oAm)}], %f1;");
            }
            else
            {
                L($"st.shared.f32 [%r1+{At(oAm)}], 0f00000000;");
            }

            L("selp.f32 %f2, %qk, 0f00000000, %p5;");
            L($"st.shared.f32 [%r1+{At(oAm + c * c)}], %f2;");
            Label($"AM{tag}_END");
        }

        L("bar.sync 0;");

        // 3. Token by token: w_i and y0_i (each column's sum over its row groups, in group order), u_i's start.
        L("mov.u32 %i, 0;");
        Label("TL");
        L("setp.ge.u32 %p0, %i, %n;");
        L("@%p0 bra TL_END;");
        L("mov.f32 %wp, 0f00000000;");
        L("mov.f32 %yp, 0f00000000;");
        L($"shl.b32 %rowQK, %i, {I(lgD)};");
        for (int slot = 0; slot < rowSlots; slot++)
        {
            L($"add.u32 %a, %grp, {I(groups * slot)};");
            L("setp.lt.u32 %pa, %a, %dk;");
            L("add.u32 %r1, %rowQK, %a;");
            L("shl.b32 %r1, %r1, 2;");
            L("add.u32 %r1, %r1, %sm;");
            L($"ld.shared.f32 %f1, [%r1+{At(oKn)}];");
            L($"ld.shared.f32 %f2, [%r1+{At(oQn)}];");
            if (gateKind != 0)
            {
                if (gateKind == 2)
                {
                    L($"ld.shared.f32 %f3, [%r1+{At(oCum)}];");
                }
                else
                {
                    L("shl.b32 %r2, %i, 2;");
                    L("add.u32 %r2, %r2, %sm;");
                    L($"ld.shared.f32 %f3, [%r2+{At(oCum)}];");
                }

                L("selp.f32 %f3, %f3, 0f00000000, %pa;");
                Exp(L, "%f3");
                L("mul.f32 %f1, %f1, %f3;");
                L("mul.f32 %f2, %f2, %f3;");
            }

            if (delta)
            {
                L("selp.f32 %f1, %f1, 0f00000000, %pa;");
                L($"fma.rn.f32 %wp, %f1, %st{I(slot)}, %wp;");
            }

            L("selp.f32 %f2, %f2, 0f00000000, %pa;");
            L($"fma.rn.f32 %yp, %f2, %st{I(slot)}, %yp;");
        }

        L($"shl.b32 %r1, %grp, {I(lgB)};");
        L("add.u32 %r1, %r1, %col;");
        L("shl.b32 %r1, %r1, 2;");
        L("add.u32 %r1, %r1, %sm;");
        L($"st.shared.f32 [%r1+{At(oRed)}], %wp;");
        L($"st.shared.f32 [%r1+{At(oRed + groups * columns)}], %yp;");
        L("bar.sync 0;");
        L("setp.eq.u32 %p1, %grp, 0;");
        L("and.pred %p1, %p1, %inCol;");
        L("@!%p1 bra TL_SUMMED;");
        L("shl.b32 %r1, %col, 2;");
        L("add.u32 %r1, %r1, %sm;");
        L("mov.f32 %f5, 0f00000000;");
        L("mov.f32 %f6, 0f00000000;");
        for (int r = 0; r < groups; r++)
        {
            L($"ld.shared.f32 %f1, [%r1+{At(oRed + r * columns)}];");
            L($"ld.shared.f32 %f2, [%r1+{At(oRed + (groups + r) * columns)}];");
            L("add.f32 %f5, %f5, %f1;");
            L("add.f32 %f6, %f6, %f2;");
        }

        L("add.u32 %r0, %t0, %i;");
        L("mad.lo.u32 %r0, %sq, %tokens, %r0;");
        L("mad.lo.u32 %r0, %r0, %vh_n, %vh;");
        L("mad.lo.u32 %r0, %r0, %dv, %b;");
        L("mul.wide.u32 %rd0, %r0, 4;");
        L("add.u64 %rd0, %rd0, %pv;");
        L("ld.global.nc.f32 %f7, [%rd0];");
        L("shl.b32 %r2, %i, 2;");
        L("add.u32 %r2, %r2, %sm;");
        L($"ld.shared.f32 %f8, [%r2+{At(oBetas)}];");
        if (delta)
        {
            L("sub.f32 %f7, %f7, %f5;");
        }

        L("mul.f32 %f7, %f8, %f7;");
        L($"shl.b32 %r3, %i, {I(lgB)};");
        L("add.u32 %r3, %r3, %col;");
        L("shl.b32 %r3, %r3, 2;");
        L("add.u32 %r3, %r3, %sm;");
        L($"st.shared.f32 [%r3+{At(oU)}], %f7;");
        L($"st.shared.f32 [%r3+{At(oY0)}], %f6;");
        Label("TL_SUMMED");
        L("bar.sync 0;");
        L("add.u32 %i, %i, 1;");
        L("bra TL;");
        Label("TL_END");

        // 4. u_i −= A_ij u_j, j < i in order, tokens in order (a column's thread).
        if (delta)
        {
            L("setp.eq.u32 %p1, %grp, 0;");
            L("and.pred %p1, %p1, %inCol;");
            L("@!%p1 bra FS_END;");
            L("mov.u32 %i, 1;");
            Label("FSI");
            L("setp.ge.u32 %p2, %i, %n;");
            L("@%p2 bra FS_END;");
            L($"shl.b32 %r3, %i, {I(lgB)};");
            L("add.u32 %r3, %r3, %col;");
            L("shl.b32 %r3, %r3, 2;");
            L("add.u32 %r3, %r3, %sm;");
            L($"ld.shared.f32 %acc, [%r3+{At(oU)}];");
            L($"shl.b32 %r1, %i, {I(lgC + 2)};");
            L("add.u32 %r1, %r1, %sm;");
            L("shl.b32 %r2, %col, 2;");
            L("add.u32 %r2, %r2, %sm;");
            L("mov.u32 %j, 0;");
            Label("FSJ");
            L("setp.ge.u32 %p3, %j, %i;");
            L("@%p3 bra FSJ_END;");
            L($"ld.shared.f32 %f1, [%r1+{At(oAm)}];");
            L($"ld.shared.f32 %f2, [%r2+{At(oU)}];");
            L("neg.f32 %f1, %f1;");
            L("fma.rn.f32 %acc, %f1, %f2, %acc;");
            L("add.u32 %r1, %r1, 4;");
            L($"add.u32 %r2, %r2, {I(4 * columns)};");
            L("add.u32 %j, %j, 1;");
            L("bra FSJ;");
            Label("FSJ_END");
            L($"st.shared.f32 [%r3+{At(oU)}], %acc;");
            L("add.u32 %i, %i, 1;");
            L("bra FSI;");
            Label("FS_END");
            L("bar.sync 0;");
        }

        // 5. y_i = y0_i + Σ_{j ≤ i} M_ij u_j, j in order.
        for (int p = 0; p < (c * columns + T - 1) / T; p++)
        {
            string tag = I(p);
            L($"add.u32 %e, %th, {I(p * T)};");
            L($"shr.u32 %ii, %e, {I(lgB)};");
            L($"and.b32 %jj, %e, {I(columns - 1)};");
            L($"mad.lo.u32 %r4, %blk, {I(columns)}, %jj;");
            L("setp.lt.u32 %p1, %ii, %n;");
            L("setp.lt.and.u32 %p1, %r4, %dv, %p1;");
            if ((p + 1) * T > c * columns)
            {
                L($"setp.lt.and.u32 %p1, %e, {I(c * columns)}, %p1;");
            }

            L($"@!%p1 bra YO{tag}_END;");
            L("shl.b32 %r3, %e, 2;");
            L("add.u32 %r3, %r3, %sm;");
            L($"ld.shared.f32 %acc, [%r3+{At(oY0)}];");
            L($"shl.b32 %r1, %ii, {I(lgC + 2)};");
            L("add.u32 %r1, %r1, %sm;");
            L("shl.b32 %r2, %jj, 2;");
            L("add.u32 %r2, %r2, %sm;");
            L("mov.u32 %j, 0;");
            Label($"YO{tag}_J");
            L("setp.gt.u32 %p3, %j, %ii;");
            L($"@%p3 bra YO{tag}_JEND;");
            L($"ld.shared.f32 %f1, [%r1+{At(oAm + c * c)}];");
            L($"ld.shared.f32 %f2, [%r2+{At(oU)}];");
            L("fma.rn.f32 %acc, %f1, %f2, %acc;");
            L("add.u32 %r1, %r1, 4;");
            L($"add.u32 %r2, %r2, {I(4 * columns)};");
            L("add.u32 %j, %j, 1;");
            L($"bra YO{tag}_J;");
            Label($"YO{tag}_JEND");
            L("add.u32 %r0, %t0, %ii;");
            L("mad.lo.u32 %r0, %sq, %tokens, %r0;");
            L("mad.lo.u32 %r0, %r0, %heads, %h;");
            L("mad.lo.u32 %r0, %r0, %dv, %r4;");
            L("mul.wide.u32 %rd0, %r0, 4;");
            L("add.u64 %rd0, %rd0, %py;");
            L("st.global.f32 [%rd0], %acc;");
            Label($"YO{tag}_END");
        }

        // 6. S ← e^{G_last} ⊙ S + Σ_j (e^{G_last − G_j} ⊙ k_j) ⊗ u_j, j in order.
        L("sub.u32 %r5, %n, 1;");
        for (int slot = 0; slot < rowSlots; slot++)
        {
            string tag = I(slot);
            L($"add.u32 %a, %grp, {I(groups * slot)};");
            L("setp.lt.u32 %pa, %a, %dk;");
            L("and.pred %pin, %pa, %inCol;");
            if (gateKind != 0)
            {
                // The last token's cumulative log-decay at the row's channel (the head's).
                if (gateKind == 2)
                {
                    L($"shl.b32 %r1, %r5, {I(lgD)};");
                    L("add.u32 %r1, %r1, %a;");
                }
                else
                {
                    L("mov.u32 %r1, %r5;");
                }

                L("shl.b32 %r1, %r1, 2;");
                L("add.u32 %r1, %r1, %sm;");
                L($"ld.shared.f32 %last, [%r1+{At(oCum)}];");
                L("selp.f32 %last, %last, 0f00000000, %pa;");
                L("mov.f32 %f1, %last;");
                Exp(L, "%f1");
                L($"mul.f32 %st{tag}, %st{tag}, %f1;");
            }

            L("shl.b32 %r1, %a, 2;");
            L("add.u32 %r1, %r1, %sm;");
            L("shl.b32 %r2, %col, 2;");
            L("add.u32 %r2, %r2, %sm;");
            if (gateKind == 1)
            {
                L("mov.u32 %r3, %sm;");
            }

            L("mov.u32 %j, 0;");
            Label($"SU{tag}");
            L("setp.ge.u32 %p3, %j, %n;");
            L($"@%p3 bra SU{tag}_END;");
            L($"ld.shared.f32 %f1, [%r1+{At(oKn)}];");
            L($"ld.shared.f32 %f2, [%r2+{At(oU)}];");
            if (gateKind == 2)
            {
                L($"ld.shared.f32 %f3, [%r1+{At(oCum)}];");
            }
            else if (gateKind == 1)
            {
                L($"ld.shared.f32 %f3, [%r3+{At(oCum)}];");
            }

            if (gateKind != 0)
            {
                L("selp.f32 %f3, %f3, 0f00000000, %pa;");
                L("sub.f32 %f3, %last, %f3;");
                Exp(L, "%f3");
                L("mul.f32 %f1, %f3, %f1;");
            }

            L("selp.f32 %f1, %f1, 0f00000000, %pin;");
            L($"fma.rn.f32 %st{tag}, %f1, %f2, %st{tag};");
            L($"add.u32 %r1, %r1, {I(4 * dkMost)};");
            L($"add.u32 %r2, %r2, {I(4 * columns)};");
            if (gateKind == 1)
            {
                L("add.u32 %r3, %r3, 4;");
            }

            L("add.u32 %j, %j, 1;");
            L($"bra SU{tag};");
            Label($"SU{tag}_END");
        }

        L("bar.sync 0;");
        L("add.u32 %t0, %t0, %len;");
        L("bra CL;");
        Label("CL_END");

        // The state back (this thread's rows of column b).
        for (int slot = 0; slot < rowSlots; slot++)
        {
            L($"add.u32 %a, %grp, {I(groups * slot)};");
            L("setp.lt.u32 %pa, %a, %dk;");
            L("and.pred %pa, %pa, %inCol;");
            L("add.u32 %r0, %stBase, %a;");
            L("mad.lo.u32 %r0, %r0, %dv, %b;");
            L("mul.wide.u32 %rd0, %r0, 4;");
            L("add.u64 %rd0, %rd0, %pst;");
            L($"@%pa st.global.f32 [%rd0], %st{I(slot)};");
        }

        L("ret;");
        s.AppendLine("}");
        return (name, s.ToString());
    }

    /// <summary>A recurrent linear-attention block's threads (four warps).</summary>
    internal const int RecurrentThreads = 128;

    /// <summary>The state rows a recurrent linear-attention lane may hold, at most (the key dim it takes: rows · lanes).</summary>
    internal const int RecurrentRowsMost = 16;

    /// <summary>The tokens a recurrent linear-attention block stages in shared memory at a time (the next stage read while one runs).</summary>
    internal const int RecurrentStage = 8;

    /// <summary>The recurrent linear-attention kernel's name: the rule, the gate's kind, the lanes a value column takes and the rows each lane holds.</summary>
    internal static string LinearRecurrentName(bool delta, int gateKind, int lanes, int rows) => string.Create(CultureInfo.InvariantCulture,
        $"linear_recurrent_{(delta ? "delta" : "additive")}_g{gateKind}_l{lanes}_r{rows}");

    /// <summary>The shared memory (bytes) of the recurrent kernel of a gate kind, lanes and rows: a stage's normalized q and k (and its per-channel decays), v for the block's columns, β, the head's decays and each token's q̂ · k̂.</summary>
    internal static int LinearRecurrentShared(int gateKind, int lanes, int rows) => 4 * RecurrentLayout(gateKind, lanes, rows).Total;

    // A stage token's row stride (floats) in shared memory: each lane's rows contiguous, padded by 4 where they are read
    // 4 at a time (rows a multiple of 4), so the 8 lanes of a 16-byte read's phase fall on distinct banks.
    private static int RecurrentRowStride(int lanes, int rows) => lanes * (rows % 4 == 0 ? rows + 4 : rows);

    // The shared memory's places (floats, each a multiple of 4): q̂, k̂, the per-channel decays [stage][row stride], v
    // [stage][block columns], β, the head's decays, q̂ · k̂ [stage].
    private static (int Q, int K, int G2, int V, int B, int G1, int QK, int Total) RecurrentLayout(int gateKind, int lanes, int rows)
    {
        int P = RecurrentStage, dp = RecurrentRowStride(lanes, rows), cb = RecurrentThreads / lanes;
        static int Up(int x) => (x + 3) & ~3;
        int q = 0, k = Up(q + P * dp), g2 = Up(k + P * dp), v = Up(g2 + (gateKind == 2 ? P * dp : 0)), b = Up(v + P * cb), g1 = Up(b + P), qk = Up(g1 + P);
        return (q, k, g2, v, b, g1, qk, qk + P);
    }

    /// <summary>
    /// The module (PTX 6.0, sm_50) of the recurrent linear attention (a token at a time: decay, write, read) of a rule and a
    /// gate kind, a value column to <paramref name="lanes"/> lanes of a warp (8, 16 or 32), each lane holding
    /// <paramref name="rows"/> contiguous rows of the column's state (a power of two, at most RecurrentRowsMost) in
    /// registers. The block stages RecurrentStage tokens at a time in its dynamic shared memory, the next stage's operands
    /// read into registers while a stage runs (rule 80): a warp reads its own tokens' q and k, sums their norms and q · k
    /// (its lanes' channels in order, then a butterfly) and writes them normalized, with v of the block's columns, β and
    /// the decays as factors. A token's state reads (by k̂ and by q̂) are each lane's rows in two interleaved sums, then a
    /// butterfly over the column's lanes (rule 86): no barrier between a stage's tokens. The norms' factor is the hardware's
    /// reciprocal square root where <paramref name="approximateNorm"/>, else the rounded square root and division.
    /// Parameters as <see cref="LinearAttentionModule"/>'s (the chunk length unread). Grid: (value dim / (RecurrentThreads
    /// / lanes), heads, sequences); RecurrentThreads threads; <see cref="LinearRecurrentShared"/> bytes of dynamic shared
    /// memory.
    /// </summary>
    internal static (string Name, string Source) LinearRecurrentModule(PtxHeader header, bool delta, int gateKind, int lanes, int rows, bool approximateNorm = true)
    {
        string name = LinearRecurrentName(delta, gateKind, lanes, rows);
        int R = rows, Lanes = lanes, W = 32 / lanes, CB = RecurrentThreads / lanes, P = RecurrentStage, T = RecurrentThreads, warps = T / 32;
        int Dp = lanes * rows, Ds = RecurrentRowStride(lanes, rows), lane4 = rows % 4 == 0 ? rows + 4 : rows;
        int lgL = BitOperations.Log2((uint)lanes), lgR = BitOperations.Log2((uint)rows), lgCB = BitOperations.Log2((uint)CB);
        int TPW = P / warps, M = Math.Max(1, Dp / 32);
        bool vector = rows % 4 == 0;
        var (oQ, oK, oG2, oV, oB, oG1, oQK, _) = RecurrentLayout(gateKind, lanes, rows);
        var s = new StringBuilder();
        void L(string line) => s.Append("    ").AppendLine(line);
        void Label(string label) => s.Append(label).AppendLine(":");
        string I(int value) => value.ToString(CultureInfo.InvariantCulture);
        string At(int floats) => I(4 * floats);
        string X(string prefix, int m, int c) => $"{prefix}{I(m)}_{I(c)}";

        s.AppendLine(CultureInfo.InvariantCulture, $".version {header.Version("6.0")}");
        s.AppendLine(CultureInfo.InvariantCulture, $".target {header.Target("sm_50")}");
        s.AppendLine(".address_size 64");
        s.AppendLine(CultureInfo.InvariantCulture, $".extern .shared .align 16 .b8 {name}_smem[];");
        s.AppendLine(CultureInfo.InvariantCulture, $".visible .entry {name}(");
        s.AppendLine("    .param .u64 p_q, .param .u64 p_k, .param .u64 p_v, .param .u64 p_gate, .param .u64 p_beta, .param .u64 p_state, .param .u64 p_y, .param .u64 p_starts,");
        s.AppendLine("    .param .u32 p_heads, .param .u32 p_kheads, .param .u32 p_vheads, .param .u32 p_dk, .param .u32 p_dv, .param .u32 p_tokens, .param .u32 p_chunk,");
        s.AppendLine("    .param .u32 p_flags, .param .f32 p_eps, .param .f32 p_scale");
        s.AppendLine(")");
        s.AppendLine(CultureInfo.InvariantCulture, $".maxntid {T}, 1, 1");
        s.AppendLine(EntryOpen());
        L(".reg .pred %p<10>;");
        L(".reg .pred %inCol, %norm, %hasBeta, %hasStarts, %lead;");
        L(string.Create(CultureInfo.InvariantCulture, $".reg .pred %pr<{R}>;"));
        L(string.Create(CultureInfo.InvariantCulture, $".reg .pred %pc<{M}>;"));
        L(".reg .b32 %r<16>;");
        L(".reg .b32 %heads, %kh_n, %vh_n, %dk, %dv, %tokens, %flags, %th, %lane, %li, %warp, %cbk, %b, %b0, %h, %sq, %kh, %vh, %start, %t0, %n, %i, %sm, %row0;");
        L(".reg .b32 %aq, %ai, %av, %sw;");
        L(string.Create(CultureInfo.InvariantCulture, $".reg .b32 %pa<{M}>;"));
        L(".reg .b64 %rd<8>;");
        L(".reg .b64 %pq, %pk, %pv_, %pg, %pb_, %pst, %py, %pstarts, %sY, %sS;");
        L(".reg .f32 %f<16>;");
        L(".reg .f32 %eps, %scale, %v, %bt, %qk, %wp, %yp, %wp1, %yp1, %u, %xv, %xb, %xh;");
        string Regs(string prefix, int count) => string.Join(", ", Enumerable.Range(0, count).Select(j => prefix + I(j)));
        string Grid(string prefix) => string.Join(", ", Enumerable.Range(0, TPW).SelectMany(m => Enumerable.Range(0, M).Select(c => X(prefix, m, c))));
        L($".reg .f32 {Regs("%s", R)}, {Regs("%q", R)}, {Regs("%k", R)}, {Grid("%xq")}, {Grid("%xk")};");
        L($".reg .f32 {Regs("%nq", TPW)}, {Regs("%nk", TPW)}, {Regs("%nqk", TPW)}, {Regs("%rq", TPW)}, {Regs("%rk", TPW)};");
        if (gateKind == 2)
        {
            L($".reg .f32 {Regs("%g", R)}, {Grid("%xg")};");
        }

        foreach (var (reg, param) in new[] { ("%pq", "p_q"), ("%pk", "p_k"), ("%pv_", "p_v"), ("%pg", "p_gate"), ("%pb_", "p_beta"), ("%pst", "p_state"), ("%py", "p_y"), ("%pstarts", "p_starts") })
        {
            L($"ld.param.u64 {reg}, [{param}];");
            L($"cvta.to.global.u64 {reg}, {reg};");
        }

        L("ld.param.u32 %heads, [p_heads];");
        L("ld.param.u32 %kh_n, [p_kheads];");
        L("ld.param.u32 %vh_n, [p_vheads];");
        L("ld.param.u32 %dk, [p_dk];");
        L("ld.param.u32 %dv, [p_dv];");
        L("ld.param.u32 %tokens, [p_tokens];");
        L("ld.param.u32 %flags, [p_flags];");
        L("ld.param.f32 %eps, [p_eps];");
        L("ld.param.f32 %scale, [p_scale];");
        L($"mov.u32 %sm, {name}_smem;");
        L("mov.u32 %th, %tid.x;");
        L("and.b32 %lane, %th, 31;");
        L($"and.b32 %li, %lane, {I(Lanes - 1)};");
        L("shr.u32 %warp, %th, 5;");
        L($"shr.u32 %r1, %lane, {I(lgL)};");                               // the column in the warp
        L($"mad.lo.u32 %cbk, %warp, {I(W)}, %r1;");                         // the column in the block
        L("mov.u32 %r3, %ctaid.x;");
        L($"mul.lo.u32 %b0, %r3, {I(CB)};");
        L("add.u32 %b, %b0, %cbk;");
        L("setp.lt.u32 %inCol, %b, %dv;");
        L("setp.eq.u32 %lead, %li, 0;");
        L("and.pred %lead, %lead, %inCol;");
        L("mov.u32 %h, %ctaid.y;");
        L("mov.u32 %sq, %ctaid.z;");
        L("mul.lo.u32 %r0, %h, %kh_n;");
        L("div.u32 %kh, %r0, %heads;");
        L("and.b32 %r0, %flags, 8;");                                        // key heads tiled: h mod key heads
        L("setp.ne.u32 %p9, %r0, 0;");
        L("@%p9 rem.u32 %kh, %h, %kh_n;");
        L("mul.lo.u32 %r0, %h, %vh_n;");
        L("div.u32 %vh, %r0, %heads;");
        L("and.b32 %r0, %flags, 1;");
        L("setp.ne.u32 %norm, %r0, 0;");
        L("and.b32 %r0, %flags, 2;");
        L("setp.ne.u32 %hasBeta, %r0, 0;");
        L("and.b32 %r0, %flags, 4;");
        L("setp.ne.u32 %hasStarts, %r0, 0;");
        L("mov.u32 %start, 0;");
        L("@!%hasStarts bra NOSTARTS;");
        L("mul.wide.u32 %rd0, %sq, 4;");
        L("add.u64 %rd0, %rd0, %pstarts;");
        L("ld.global.s32 %r0, [%rd0];");
        L("max.s32 %r0, %r0, 0;");
        L("min.s32 %r0, %r0, %tokens;");
        L("mov.u32 %start, %r0;");
        Label("NOSTARTS");
        for (int j = 0; j < R; j++)
        {
            L($"mad.lo.u32 %r0, %li, {I(R)}, {I(j)};");                      // the lane's row j: li · rows + j
            L($"setp.lt.u32 %pr{I(j)}, %r0, %dk;");
        }

        // This lane's channels of its warp's staged tokens (lane + 32 · c) and their places in a token's padded row.
        for (int c = 0; c < M; c++)
        {
            L($"add.u32 %r0, %lane, {I(32 * c)};");
            L($"setp.lt.u32 %pc{I(c)}, %r0, %dk;");
            if (Dp < 32)
            {
                L($"setp.lt.and.u32 %pc{I(c)}, %r0, {I(Dp)}, %pc{I(c)};");
            }

            L(vector ? $"shr.u32 %r1, %r0, {I(lgR)};" : "mov.u32 %r1, 0;");
            L(vector ? $"and.b32 %r2, %r0, {I(R - 1)};" : "mov.u32 %r2, %r0;");
            L($"mad.lo.u32 %r1, %r1, {I(lane4)}, %r2;");
            L($"mad.lo.u32 %r1, %warp, {I(Ds)}, %r1;");                    // the warp's first token's row
            L("shl.b32 %r1, %r1, 2;");
            L($"add.u32 %pa{I(c)}, %r1, %sm;");
        }

        L("mul.lo.u32 %r0, %heads, %dv;");
        L("mul.wide.u32 %sY, %r0, 4;");
        L("mul.wide.u32 %sS, %dv, 4;");

        // The output's pointer at token 0; tokens before the start output zeros.
        L("mul.lo.u32 %row0, %sq, %tokens;");                               // the sequence's first row of tokens
        L("mad.lo.u32 %r0, %row0, %heads, %h;");
        L("mad.lo.u32 %r0, %r0, %dv, %b;");
        L("mul.wide.u32 %rd0, %r0, 4;");
        L("add.u64 %py, %py, %rd0;");
        L("mov.u32 %i, 0;");
        Label("ZL");
        L("setp.ge.u32 %p0, %i, %start;");
        L("@%p0 bra ZL_END;");
        L("@%lead st.global.f32 [%py], 0f00000000;");
        L("add.u64 %py, %py, %sY;");
        L("add.u32 %i, %i, 1;");
        L("bra ZL;");
        Label("ZL_END");

        // The state's rows of this lane (rows li · rows + j; zeros past the key dim or the value dim).
        L("mad.lo.u32 %r0, %sq, %heads, %h;");
        L($"mul.lo.u32 %r1, %li, {I(R)};");
        L("mad.lo.u32 %r0, %r0, %dk, %r1;");
        L("mad.lo.u32 %r0, %r0, %dv, %b;");
        L("mul.wide.u32 %rd0, %r0, 4;");
        L("add.u64 %rd6, %pst, %rd0;");
        L("mov.u64 %rd7, %rd6;");
        for (int j = 0; j < R; j++)
        {
            L($"mov.f32 %s{I(j)}, 0f00000000;");
            L($"and.pred %p1, %pr{I(j)}, %inCol;");
            L($"@%p1 ld.global.f32 %s{I(j)}, [%rd6];");
            L("add.u64 %rd6, %rd6, %sS;");
        }

        // A stage's operands from token %r10 (its first) into the prefetch registers, zeros past the tokens or the dims:
        // this warp's tokens warp + warps · m (q, k and the per-channel decays at this lane's channels), v's element tid of
        // [stage][block columns], and β and the head's decay of token tid.
        void Prefetch()
        {
            L("sub.u32 %r11, %tokens, %r10;");                              // the tokens left (none past the last)
            L("setp.gt.u32 %p6, %r10, %tokens;");
            L("@%p6 mov.u32 %r11, 0;");
            L("add.u32 %r12, %row0, %r10;");                                // the stage's first row of tokens
            for (int m = 0; m < TPW; m++)
            {
                L($"add.u32 %r1, %warp, {I(warps * m)};");                  // the token
                L("setp.lt.u32 %p1, %r1, %r11;");
                L("add.u32 %r3, %r12, %r1;");
                L("mad.lo.u32 %r4, %r3, %kh_n, %kh;");
                L("mad.lo.u32 %r4, %r4, %dk, %lane;");
                L("mul.wide.u32 %rd0, %r4, 4;");
                L("add.u64 %rd1, %rd0, %pq;");
                L("add.u64 %rd2, %rd0, %pk;");
                if (gateKind == 2)
                {
                    L("mad.lo.u32 %r4, %r3, %heads, %h;");
                    L("mad.lo.u32 %r4, %r4, %dk, %lane;");
                    L("mul.wide.u32 %rd0, %r4, 4;");
                    L("add.u64 %rd3, %rd0, %pg;");
                }

                for (int c = 0; c < M; c++)
                {
                    L($"and.pred %p2, %p1, %pc{I(c)};");
                    L($"mov.f32 {X("%xq", m, c)}, 0f00000000;");
                    L($"mov.f32 {X("%xk", m, c)}, 0f00000000;");
                    L($"@%p2 ld.global.nc.f32 {X("%xq", m, c)}, [%rd1+{At(32 * c)}];");
                    L($"@%p2 ld.global.nc.f32 {X("%xk", m, c)}, [%rd2+{At(32 * c)}];");
                    if (gateKind == 2)
                    {
                        L($"mov.f32 {X("%xg", m, c)}, 0f00000000;");
                        L($"@%p2 ld.global.nc.f32 {X("%xg", m, c)}, [%rd3+{At(32 * c)}];");
                    }
                }
            }

            L($"shr.u32 %r1, %th, {I(lgCB)};");                             // v's token
            L($"and.b32 %r2, %th, {I(CB - 1)};");                           // v's column in the block
            L("add.u32 %r5, %b0, %r2;");
            L("setp.lt.u32 %p1, %r1, %r11;");
            L("setp.lt.and.u32 %p1, %r5, %dv, %p1;");
            if (P * CB < T)
            {
                L($"setp.lt.and.u32 %p1, %th, {I(P * CB)}, %p1;");
            }

            L("add.u32 %r3, %r12, %r1;");
            L("mad.lo.u32 %r4, %r3, %vh_n, %vh;");
            L("mad.lo.u32 %r4, %r4, %dv, %r5;");
            L("mul.wide.u32 %rd0, %r4, 4;");
            L("add.u64 %rd1, %rd0, %pv_;");
            L("mov.f32 %xv, 0f00000000;");
            L("@%p1 ld.global.nc.f32 %xv, [%rd1];");
            L("setp.lt.u32 %p1, %th, %r11;");
            L($"setp.lt.and.u32 %p1, %th, {I(P)}, %p1;");
            L("add.u32 %r3, %r12, %th;");
            L("mad.lo.u32 %r4, %r3, %heads, %h;");
            L("mul.wide.u32 %rd0, %r4, 4;");
            L("add.u64 %rd1, %rd0, %pb_;");
            L("add.u64 %rd2, %rd0, %pg;");
            L("and.pred %p2, %p1, %hasBeta;");
            L("mov.f32 %xb, 0f3F800000;");
            L("@%p2 ld.global.nc.f32 %xb, [%rd1];");
            if (gateKind == 1)
            {
                L("mov.f32 %xh, 0f00000000;");
                L("@%p1 ld.global.nc.f32 %xh, [%rd2];");
            }
        }

        L("mov.u32 %t0, %start;");
        L("mov.u32 %r10, %t0;");
        Prefetch();
        Label("STAGE");
        L("setp.ge.u32 %p0, %t0, %tokens;");
        L("@%p0 bra STAGE_END;");
        L("sub.u32 %n, %tokens, %t0;");
        L($"min.u32 %n, %n, {I(P)};");

        // The warp's prefetched tokens' norms and q · k: its lanes' channels in order, then a butterfly over the warp
        // (before the barrier: they read only this warp's registers).
        for (int m = 0; m < TPW; m++)
        {
            L($"mul.f32 %nq{I(m)}, {X("%xq", m, 0)}, {X("%xq", m, 0)};");
            L($"mul.f32 %nk{I(m)}, {X("%xk", m, 0)}, {X("%xk", m, 0)};");
            L($"mul.f32 %nqk{I(m)}, {X("%xq", m, 0)}, {X("%xk", m, 0)};");
            for (int c = 1; c < M; c++)
            {
                L($"fma.rn.f32 %nq{I(m)}, {X("%xq", m, c)}, {X("%xq", m, c)}, %nq{I(m)};");
                L($"fma.rn.f32 %nk{I(m)}, {X("%xk", m, c)}, {X("%xk", m, c)}, %nk{I(m)};");
                L($"fma.rn.f32 %nqk{I(m)}, {X("%xq", m, c)}, {X("%xk", m, c)}, %nqk{I(m)};");
            }
        }

        for (int offset = 16; offset >= 1; offset /= 2)
        {
            for (int m = 0; m < TPW; m++)
            {
                foreach (string sum in new[] { "%nq", "%nk", "%nqk" })
                {
                    L($"shfl.sync.bfly.b32 %f3, {sum}{I(m)}, {I(offset)}, 31, 0xffffffff;");
                    L($"add.f32 {sum}{I(m)}, {sum}{I(m)}, %f3;");
                }
            }
        }

        // k's factor 1 / sqrt(Σ k² + eps) and q's scale / sqrt(Σ q² + eps) (1 and the scale without the norm); q̂ · k̂.
        for (int m = 0; m < TPW; m++)
        {
            L($"mov.f32 %rk{I(m)}, 0f3F800000;");
            L($"mov.f32 %rq{I(m)}, %scale;");
            L($"@%norm add.f32 %f3, %nk{I(m)}, %eps;");
            L($"@%norm add.f32 %f4, %nq{I(m)}, %eps;");
            if (approximateNorm)
            {
                L($"@%norm rsqrt.approx.f32 %rk{I(m)}, %f3;");
                L("@%norm rsqrt.approx.f32 %f4, %f4;");
                L($"@%norm mul.f32 %rq{I(m)}, %scale, %f4;");
            }
            else
            {
                L("@%norm sqrt.rn.f32 %f3, %f3;");
                L($"@%norm div.rn.f32 %rk{I(m)}, 0f3F800000, %f3;");
                L("@%norm sqrt.rn.f32 %f4, %f4;");
                L($"@%norm div.rn.f32 %rq{I(m)}, %scale, %f4;");
            }

            L($"mul.f32 %nqk{I(m)}, %nqk{I(m)}, %rq{I(m)};");
            L($"mul.f32 %nqk{I(m)}, %nqk{I(m)}, %rk{I(m)};");
        }

        L("bar.sync 0;");                                                    // the last stage's tokens read

        // The prefetched stage into shared memory: q̂, k̂ (and the per-channel decays as factors) at this lane's channels
        // of the warp's tokens; v, β and the head's decay by their threads; each token's q̂ · k̂ by its warp's lane 0.
        string guard = Dp < 32 ? "@%p7 " : "";                              // lanes past a row of fewer than 32 channels
        if (Dp < 32)
        {
            L($"setp.lt.u32 %p7, %lane, {I(Dp)};");
        }

        for (int m = 0; m < TPW; m++)
        {
            int row = warps * m * Ds;
            for (int c = 0; c < M; c++)
            {
                L($"mul.f32 %f5, {X("%xq", m, c)}, %rq{I(m)};");
                L($"mul.f32 %f6, {X("%xk", m, c)}, %rk{I(m)};");
                L($"{guard}st.shared.f32 [%pa{I(c)}+{At(oQ + row)}], %f5;");
                L($"{guard}st.shared.f32 [%pa{I(c)}+{At(oK + row)}], %f6;");
                if (gateKind == 2)
                {
                    Exp(L, X("%xg", m, c));
                    L($"{guard}st.shared.f32 [%pa{I(c)}+{At(oG2 + row)}], {X("%xg", m, c)};");
                }
            }

            L("setp.eq.u32 %p5, %lane, 0;");
            L($"add.u32 %r1, %warp, {I(warps * m)};");
            L("shl.b32 %r1, %r1, 2;");
            L("add.u32 %r1, %r1, %sm;");
            L($"@%p5 st.shared.f32 [%r1+{At(oQK)}], %nqk{I(m)};");
        }

        L("shl.b32 %r1, %th, 2;");
        L("add.u32 %r1, %r1, %sm;");
        L($"setp.lt.u32 %p3, %th, {I(P * CB)};");
        L($"@%p3 st.shared.f32 [%r1+{At(oV)}], %xv;");
        L($"setp.lt.u32 %p3, %th, {I(P)};");
        L($"@%p3 st.shared.f32 [%r1+{At(oB)}], %xb;");
        if (gateKind == 1)
        {
            Exp(L, "%xh");
            L($"@%p3 st.shared.f32 [%r1+{At(oG1)}], %xh;");
        }

        L("bar.sync 0;");
        L($"add.u32 %r10, %t0, {I(P)};");
        Prefetch();                                                          // the next stage, read while this one runs

        // The stage's tokens in order: decay, the state read by k̂ and by q̂, u, the state's write, y.
        L($"mul.lo.u32 %sw, %li, {I(lane4)};");
        L("shl.b32 %sw, %sw, 2;");
        L("add.u32 %sw, %sw, %sm;");                                        // this lane's rows in a token's padded row
        L("mov.u32 %i, 0;");
        Label("TL");
        L("setp.ge.u32 %p0, %i, %n;");
        L("@%p0 bra TL_END;");
        L($"mad.lo.u32 %aq, %i, {I(4 * Ds)}, %sw;");
        L("shl.b32 %ai, %i, 2;");
        L("add.u32 %ai, %ai, %sm;");
        L($"shl.b32 %av, %i, {I(lgCB)};");
        L("add.u32 %av, %av, %cbk;");
        L("shl.b32 %av, %av, 2;");
        L("add.u32 %av, %av, %sm;");
        if (vector)
        {
            for (int j = 0; j < R; j += 4)
            {
                L($"ld.shared.v4.f32 {{%q{I(j)}, %q{I(j + 1)}, %q{I(j + 2)}, %q{I(j + 3)}}}, [%aq+{At(oQ + j)}];");
                L($"ld.shared.v4.f32 {{%k{I(j)}, %k{I(j + 1)}, %k{I(j + 2)}, %k{I(j + 3)}}}, [%aq+{At(oK + j)}];");
                if (gateKind == 2)
                {
                    L($"ld.shared.v4.f32 {{%g{I(j)}, %g{I(j + 1)}, %g{I(j + 2)}, %g{I(j + 3)}}}, [%aq+{At(oG2 + j)}];");
                }
            }
        }
        else
        {
            for (int j = 0; j < R; j++)
            {
                L($"ld.shared.f32 %q{I(j)}, [%aq+{At(oQ + j)}];");
                L($"ld.shared.f32 %k{I(j)}, [%aq+{At(oK + j)}];");
                if (gateKind == 2)
                {
                    L($"ld.shared.f32 %g{I(j)}, [%aq+{At(oG2 + j)}];");
                }
            }
        }

        L($"ld.shared.f32 %bt, [%ai+{At(oB)}];");
        L($"ld.shared.f32 %qk, [%ai+{At(oQK)}];");
        L($"ld.shared.f32 %v, [%av+{At(oV)}];");
        if (gateKind == 1)
        {
            L($"ld.shared.f32 %f0, [%ai+{At(oG1)}];");
        }

        for (int j = 0; j < R; j++)
        {
            if (gateKind == 1)
            {
                L($"mul.f32 %s{I(j)}, %s{I(j)}, %f0;");
            }
            else if (gateKind == 2)
            {
                L($"mul.f32 %s{I(j)}, %s{I(j)}, %g{I(j)};");
            }
        }

        // Two interleaved sums (even rows, odd rows) in order, then their sum.
        L("mul.f32 %yp, %s0, %q0;");
        L(R > 1 ? "mul.f32 %yp1, %s1, %q1;" : "mov.f32 %yp1, 0f00000000;");
        if (delta)
        {
            L("mul.f32 %wp, %s0, %k0;");
            L(R > 1 ? "mul.f32 %wp1, %s1, %k1;" : "mov.f32 %wp1, 0f00000000;");
        }

        for (int j = 2; j < R; j++)
        {
            string even = j % 2 == 0 ? "" : "1";
            L($"fma.rn.f32 %yp{even}, %s{I(j)}, %q{I(j)}, %yp{even};");
            if (delta)
            {
                L($"fma.rn.f32 %wp{even}, %s{I(j)}, %k{I(j)}, %wp{even};");
            }
        }

        L("add.f32 %yp, %yp, %yp1;");
        if (delta)
        {
            L("add.f32 %wp, %wp, %wp1;");
        }

        for (int offset = Lanes / 2; offset >= 1; offset /= 2)
        {
            foreach (string sum in delta ? new[] { "%yp", "%wp" } : new[] { "%yp" })
            {
                L($"shfl.sync.bfly.b32 %f2, {sum}, {I(offset)}, 31, 0xffffffff;");
                L($"add.f32 {sum}, {sum}, %f2;");
            }
        }

        // u = β (v − w) (delta, w = Sᵀ k̂) or β v; S ← S + k̂ ⊗ u; y = Sᵀ q̂ = Sᵀ q̂ (before the write) + (q̂ · k̂) u.
        if (delta)
        {
            L("sub.f32 %f5, %v, %wp;");
            L("mul.f32 %u, %bt, %f5;");
        }
        else
        {
            L("mul.f32 %u, %bt, %v;");
        }

        for (int j = 0; j < R; j++)
        {
            L($"fma.rn.f32 %s{I(j)}, %k{I(j)}, %u, %s{I(j)};");
        }

        L("fma.rn.f32 %f6, %qk, %u, %yp;");
        L("@%lead st.global.f32 [%py], %f6;");
        L("add.u64 %py, %py, %sY;");
        L("add.u32 %i, %i, 1;");
        L("bra TL;");
        Label("TL_END");
        L($"add.u32 %t0, %t0, {I(P)};");
        L("bra STAGE;");
        Label("STAGE_END");

        // The state back.
        for (int j = 0; j < R; j++)
        {
            L($"and.pred %p1, %pr{I(j)}, %inCol;");
            L($"@%p1 st.global.f32 [%rd7], %s{I(j)};");
            L("add.u64 %rd7, %rd7, %sS;");
        }

        L("ret;");
        s.AppendLine("}");
        return (name, s.ToString());
    }

    // value = e^value (ex2 of value · log2 e).
    private static void Exp(Action<string> line, string value)
    {
        line($"mul.f32 {value}, {value}, 0f3FB8AA3B;");
        line($"ex2.approx.ftz.f32 {value}, {value};");
    }

    /// <summary>The short causal convolution's kernel name for an activation.</summary>
    internal static string CausalConvName(ConvActivation activation) => "causal_conv_" + activation.ToString().ToLowerInvariant();

    /// <summary>A short causal convolution block's threads (its channels).</summary>
    internal const int CausalConvThreads = 128;

    /// <summary>
    /// The module (PTX 6.0, sm_50) of the short causal convolution with its carry, a kernel each activation:
    /// y[s, t, c] = act(bias[c] + Σ_j weight[c, j] · x̃[s, t + j, c]) over the window's width, x̃ the sequence's carry
    /// [keep, channels] then x from its start; and, in the same grid past y's rows, the new carry (the last keep inputs of
    /// x̃) written to `next` (the caller copies it over the carry after the launch: the old carry is still read here).
    /// Tokens before a sequence's start output zeros. Parameters: x, weight, bias, carry, y, next, starts, sequences, tokens,
    /// channels, width, flags (1 bias given, 2 starts given). Grid: (channels / CausalConvThreads, rows (up to the tokens and
    /// the carry's rows: a block takes every grid-y-th row), sequences); CausalConvThreads threads, a channel each.
    /// </summary>
    internal static (string Name, string Source) CausalConvModule(PtxHeader header)
    {
        var s = new StringBuilder();
        s.AppendLine(CultureInfo.InvariantCulture, $".version {header.Version("6.0")}");
        s.AppendLine(CultureInfo.InvariantCulture, $".target {header.Target("sm_50")}");
        s.AppendLine(".address_size 64");
        foreach (var activation in Enum.GetValues<ConvActivation>())
        {
            CausalConvKernel(s, activation);
        }

        return ("causal conv", s.ToString());
    }

    private static void CausalConvKernel(StringBuilder s, ConvActivation activation)
    {
        void L(string line) => s.Append("    ").AppendLine(line);
        void Label(string label) => s.Append(label).AppendLine(":");
        s.AppendLine(CultureInfo.InvariantCulture, $".visible .entry {CausalConvName(activation)}(");
        s.AppendLine("    .param .u64 p_x, .param .u64 p_w, .param .u64 p_bias, .param .u64 p_carry, .param .u64 p_y, .param .u64 p_next, .param .u64 p_starts,");
        s.AppendLine("    .param .u32 p_seqs, .param .u32 p_tokens, .param .u32 p_channels, .param .u32 p_width, .param .u32 p_flags");
        s.AppendLine(")");
        s.AppendLine(CultureInfo.InvariantCulture, $".maxntid {CausalConvThreads}, 1, 1");
        s.AppendLine(EntryOpen());
        L(".reg .pred %p<12>;");
        L(".reg .b32 %r<24>;");
        L(".reg .b64 %rd<16>;");
        L(".reg .f32 %f<16>;");
        foreach (var (index, param) in new[] { (1, "p_x"), (2, "p_w"), (3, "p_bias"), (4, "p_carry"), (5, "p_y"), (6, "p_next"), (7, "p_starts") })
        {
            L($"ld.param.u64 %rd{index}, [{param}];");
            L($"cvta.to.global.u64 %rd{index}, %rd{index};");
        }

        L("ld.param.u32 %r1, [p_seqs];");
        L("ld.param.u32 %r2, [p_tokens];");
        L("ld.param.u32 %r3, [p_channels];");
        L("ld.param.u32 %r4, [p_width];");
        L("ld.param.u32 %r5, [p_flags];");
        L("mov.u32 %r7, %ctaid.x;");
        L($"mov.u32 %r9, %tid.x;");
        L($"mad.lo.u32 %r13, %r7, {CausalConvThreads}, %r9;");             // c
        L("setp.ge.u32 %p0, %r13, %r3;");
        L("@%p0 bra DONE;");
        L("mov.u32 %r17, %ctaid.z;");                                         // s
        L("sub.u32 %r10, %r4, 1;");                                           // keep
        L("add.u32 %r11, %r2, %r10;");                                        // the rows: outputs, then the new carry's
        L("mov.u32 %r18, 0;");                                                // the sequence's start
        L("and.b32 %r19, %r5, 2;");
        L("setp.ne.u32 %p2, %r19, 0;");
        L("@!%p2 bra STARTED;");
        L("mul.wide.u32 %rd8, %r17, 4;");
        L("add.u64 %rd8, %rd8, %rd7;");
        L("ld.global.s32 %r18, [%rd8];");
        L("max.s32 %r18, %r18, 0;");
        L("min.s32 %r18, %r18, %r2;");
        Label("STARTED");
        L("mov.f32 %f11, 0f00000000;");                                       // the bias
        L("and.b32 %r19, %r5, 1;");
        L("setp.ne.u32 %p4, %r19, 0;");
        L("mul.wide.u32 %rd10, %r13, 4;");
        L("add.u64 %rd10, %rd10, %rd3;");
        L("@%p4 ld.global.nc.f32 %f11, [%rd10];");
        L("mul.lo.u32 %r12, %r13, %r4;");
        L("mul.wide.u32 %rd14, %r12, 4;");
        L("add.u64 %rd14, %rd14, %rd2;");                                     // the channel's weights
        L("mov.u32 %r14, %ctaid.y;");                                         // the row
        Label("ROW");
        L("setp.ge.u32 %p0, %r14, %r11;");
        L("@%p0 bra DONE;");
        L("setp.lt.u32 %p1, %r14, %r2;");
        L("@!%p1 bra CARRY;");

        // An output (t = the row): zero before the start; else the window over the carry, then x from the start.
        L("mov.u32 %r16, %r14;");
        L("mad.lo.u32 %r22, %r17, %r2, %r16;");
        L("mad.lo.u32 %r22, %r22, %r3, %r13;");
        L("mul.wide.u32 %rd9, %r22, 4;");
        L("add.u64 %rd9, %rd9, %rd5;");
        L("setp.lt.u32 %p3, %r16, %r18;");
        L("@%p3 st.global.f32 [%rd9], 0f00000000;");
        L("@%p3 bra NEXT;");
        L("mov.f32 %f1, %f11;");
        L("sub.u32 %r19, %r16, %r18;");                                       // t − start
        L("mov.u32 %r20, 0;");                                                // j
        L("mov.u64 %rd12, %rd14;");
        Label("TAP");
        L("setp.ge.u32 %p5, %r20, %r4;");
        L("@%p5 bra TAPPED;");
        L("add.u32 %r21, %r19, %r20;");
        L("sub.u32 %r21, %r21, %r10;");                                       // at = t − start + j − keep
        WindowInput(L);
        L("ld.global.nc.f32 %f3, [%rd12];");
        L("fma.rn.f32 %f1, %f3, %f2, %f1;");
        L("add.u64 %rd12, %rd12, 4;");
        L("add.u32 %r20, %r20, 1;");
        L("bra TAP;");
        Label("TAPPED");
        Activate(L, activation);
        L("st.global.f32 [%rd9], %f1;");
        L("bra NEXT;");

        // The new carry's row t of keep: x̃'s input fed − keep + t (the carry as it was where nothing was fed).
        Label("CARRY");
        L("sub.u32 %r16, %r14, %r2;");                                        // t
        L("mad.lo.u32 %r22, %r17, %r10, %r16;");
        L("mad.lo.u32 %r22, %r22, %r3, %r13;");
        L("mul.wide.u32 %rd9, %r22, 4;");
        L("add.u64 %rd9, %rd9, %rd6;");
        L("sub.u32 %r19, %r2, %r18;");                                        // fed
        L("setp.eq.u32 %p6, %r19, 0;");
        L("@%p6 bra KEPT;");
        L("sub.u32 %r21, %r19, %r10;");
        L("add.u32 %r21, %r21, %r16;");                                       // at = fed − keep + t
        WindowInput(L);
        L("st.global.f32 [%rd9], %f2;");
        L("bra NEXT;");
        Label("KEPT");
        L("mad.lo.u32 %r22, %r17, %r10, %r16;");
        L("mad.lo.u32 %r22, %r22, %r3, %r13;");
        L("mul.wide.u32 %rd12, %r22, 4;");
        L("add.u64 %rd12, %rd12, %rd4;");
        L("ld.global.f32 %f2, [%rd12];");
        L("st.global.f32 [%rd9], %f2;");
        Label("NEXT");
        L("mov.u32 %r15, %nctaid.y;");
        L("add.u32 %r14, %r14, %r15;");
        L("bra ROW;");
        Label("DONE");
        L("ret;");
        s.AppendLine("}");

        // The window's input at x̃ position %r21 (from the sequence's start; below 0 the carry's, at least -keep) of channel
        // %r13 into %f2: x[s, start + at, c], or carry[s, keep + at, c].
        static void WindowInput(Action<string> L)
        {
            L("setp.lt.s32 %p7, %r21, 0;");
            L("add.u32 %r22, %r18, %r21;");
            L("mad.lo.u32 %r22, %r17, %r2, %r22;");
            L("mad.lo.u32 %r22, %r22, %r3, %r13;");
            L("mul.wide.u32 %rd11, %r22, 4;");
            L("add.u64 %rd11, %rd11, %rd1;");
            L("add.u32 %r23, %r10, %r21;");
            L("mad.lo.u32 %r23, %r17, %r10, %r23;");
            L("mad.lo.u32 %r23, %r23, %r3, %r13;");
            L("mul.wide.u32 %rd13, %r23, 4;");
            L("add.u64 %rd13, %rd13, %rd4;");
            L("@!%p7 ld.global.f32 %f2, [%rd11];");
            L("@%p7 ld.global.f32 %f2, [%rd13];");
        }
    }

    // %f1 = act(%f1), as the CPU's CausalConv (CpuBackend.LinearAttention.cs; tanh by TanhRational, as the CPU's). Uses %f4
    // to %f10 and %p8.
    private static void Activate(Action<string> L, ConvActivation activation)
    {
        switch (activation)
        {
            case ConvActivation.Relu:
                L("max.f32 %f1, %f1, 0f00000000;");
                break;
            case ConvActivation.Sigmoid:
                L("neg.f32 %f4, %f1;");
                Exp(L, "%f4");
                L("add.f32 %f4, %f4, 0f3F800000;");
                L("rcp.rn.f32 %f1, %f4;");
                break;
            case ConvActivation.Tanh:
                L(TanhOf("%f9", "%f1", "%f6", "%f7", "%f8", "%f10", "%p8"));
                L("mov.f32 %f1, %f9;");
                break;
            case ConvActivation.Gelu:
                L("mul.f32 %f5, %f1, %f1;");
                L("mul.f32 %f5, %f5, %f1;");
                L($"fma.rn.f32 %f5, %f5, {F(0.044715f)}, %f1;");
                L($"mul.f32 %f5, %f5, {F(0.7978845608f)};");
                L(TanhOf("%f9", "%f5", "%f6", "%f7", "%f8", "%f10", "%p8"));
                L("add.f32 %f5, %f9, 0f3F800000;");
                L("mul.f32 %f5, %f5, %f1;");
                L("mul.f32 %f1, %f5, 0f3F000000;");
                break;
            case ConvActivation.Silu:
                L("neg.f32 %f4, %f1;");
                Exp(L, "%f4");
                L("add.f32 %f4, %f4, 0f3F800000;");
                L("div.rn.f32 %f1, %f1, %f4;");
                break;
        }
    }
}
