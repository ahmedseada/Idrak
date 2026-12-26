// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Devices;

namespace Idrak.Gpu.Vulkan;

// Linear attention over a per-sequence state (Backend.LinearAttention; the CPU's CpuBackend.LinearAttention.cs is its
// working model, the same formulas) and the short causal convolution with its carry.
//
// Linear attention: a workgroup a (value-column block, state head, sequence); its invocations are LinearColumns columns
// by `groups` row groups, invocation (r, c) holding the head's state S[a, b] for column b = block · LinearColumns + c and
// rows a ≡ r modulo the groups (`rowSlots` of them) in registers from the first token to the last. A value column's work
// is its own given the chunk's A and M, so a head's columns spread over workgroups. Its tokens run in chunks of `chunk`
// (pushed; at most the kernel's `capacity`, 1 the recurrence), with G_i the cumulative log-decay to token i:
//   1. the chunk's q and k into workgroup memory, each row normalized (L2 where asked: x / sqrt(Σ x² + eps), q times the
//      scale), G (per key channel, or the head's) and β;
//   2. A_ij = β_i Σ_x k_ix k_jx e^{G_ix − G_jx} (delta, j < i) and M_ij = Σ_x q_ix k_jx e^{G_ix − G_jx} (j ≤ i);
//   3. each token i in turn: w_i = S0ᵀ (e^{G_i} ⊙ k_i) and y0_i = S0ᵀ (e^{G_i} ⊙ q_i), each a column's sum over its rows'
//      row groups in group order through workgroup memory; u_i = β_i (v_i − w_i) (delta) or β_i v_i (additive);
//   4. u_i −= A_ij u_j for j < i in order (a column's invocation alone, tokens in order);
//   5. y_i = y0_i + Σ_{j ≤ i} M_ij u_j in order;
//   6. S ← e^{G_last} ⊙ S + Σ_j (e^{G_last − G_j} ⊙ k_j) ⊗ u_j (rows), j in order.
// Every exponent is a difference of cumulative log-decays that is never above 0 (j ≤ i), so nothing overflows. A chunk of
// one token is the recurrence (decay, write, read). Tokens before a sequence's start leave its state and output zeros.
internal static partial class VulkanKernels
{
    /// <summary>The value columns a linear-attention workgroup takes (its invocations are these columns by row groups).</summary>
    internal const int LinearColumns = 32;

    /// <summary>The row slots a linear-attention kernel may hold in registers, at most (the key dim it takes: slots · row groups).</summary>
    internal const int LinearRowSlotsMost = 32;

    /// <summary>The linear-attention kernel's name: the rule, the gate's kind (0 none, 1 a head's, 2 a key channel's), the chunk capacity, the row slots and the width.</summary>
    internal static string LinearAttentionName(bool delta, int gateKind, int capacity, int rowSlots, int threads) => string.Create(CultureInfo.InvariantCulture,
        $"linear_attention_{(delta ? "delta" : "additive")}_g{gateKind}_c{capacity}_r{rowSlots}_w{threads}");

    /// <summary>
    /// The fused linear attention of a rule (delta, or additive) and a gate kind (0 none, 1 per head, 2 per key channel)
    /// over chunks of at most <paramref name="capacity"/> tokens, for key dims up to <paramref name="rowSlots"/> times the
    /// row groups (<paramref name="threads"/> / <see cref="LinearColumns"/>). Bindings: q, k, v, gate, beta, state, y,
    /// starts (a call without a gate, β or starts binds another storage there: the flags say which it reads). Push: heads,
    /// key heads, value heads, key dim, value dim, tokens, the chunk length, flags (1 L2 norm, 2 β given, 4 starts given),
    /// the norm's epsilon, the scale. Grid: (value dim / LinearColumns, heads, sequences).
    /// </summary>
    internal static SpirvKernel LinearAttention(bool delta, int gateKind, int capacity, int rowSlots, int threads)
    {
        int cb = Math.Min(LinearColumns, threads), groups = threads / cb, dkMost = groups * rowSlots, c = capacity;
        int g = gateKind == 2 ? dkMost : gateKind == 1 ? 1 : 0;
        var k = new KernelBuilder(LinearAttentionName(delta, gateKind, capacity, rowSlots, threads), threads);
        var (q, key, v, gate, beta) = (k.Buffer("q"), k.Buffer("k"), k.Buffer("v"), k.Buffer("gate"), k.Buffer("beta"));
        var (state, y, starts) = (k.Buffer("state"), k.Buffer("y"), k.Buffer("starts"));
        var (heads, keyHeads, valueHeads) = (k.PushInt("heads"), k.PushInt("keyHeads"), k.PushInt("valueHeads"));
        var (dk, dv, tokens, length, flags) = (k.PushInt("keyDim"), k.PushInt("valueDim"), k.PushInt("tokens"), k.PushInt("chunk"), k.PushInt("flags"));
        var (eps, scale) = (k.PushFloat("eps"), k.PushFloat("scale"));

        var qn = k.Shared("qn", c * dkMost);                                  // the chunk's normalized q (scaled) and k
        var kn = k.Shared("kn", c * dkMost);
        var cum = g > 0 ? k.Shared("cum", c * g) : null;                    // G: cumulative log-decays [token][key channel, or 1]
        var betas = k.Shared("betas", c);
        var factors = k.Shared("factors", 2 * c);                            // each row's norm factor: q's, then k's
        var am = k.Shared("am", 2 * c * c);                                  // A [i][j], then M [i][j]
        var u = k.Shared("u", c * cb);                                       // the chunk's u for this workgroup's columns
        var y0 = k.Shared("y0", c * cb);
        var red = k.Shared("red", 2 * groups * cb);                          // the row groups' partial sums: w's, then y0's

        var tid = k.LocalX;
        var (col, group) = (tid % cb, tid / cb);
        var (block, h, s) = (k.GroupX, k.GroupY, k.GroupZ);
        var b = block * cb + col;
        var inColumn = b < dv;
        var (kh, vh) = (k.Select((flags & 8) > 0, h % keyHeads, h * keyHeads / heads), h * valueHeads / heads);   // flags 8: the key heads tiled
        var norm = (flags & 1) > 0;
        var hasBeta = (flags & 2) > 0;                                      // (each optional storage read only where given)
        var start = k.Local(0);
        k.If((flags & 4) > 0, () => start.V = k.Clamp(starts.Int(s), k.Int(0), tokens));

        // The head's state, this invocation's rows of column b (zeros past the key dim or the value dim).
        var st = new Var[rowSlots];
        var stateBase = (s * heads + h) * dk;
        for (int slot = 0; slot < rowSlots; slot++)
        {
            var a = group + groups * slot;
            st[slot] = k.Local(0f);
            int at = slot;
            k.If(inColumn & (a < dk), () => st[at].V = state[(stateBase + a) * dv + b]);
        }

        // Tokens before the start: output zeros.
        k.For(group, start.V, groups, t => k.If(inColumn, () => y[((s * tokens + t) * heads + h) * dv + b] = k.Float(0f)));

        // A cumulative log-decay of token i at key channel x (0 without a gate).
        Val Cum(Val i, Val x) => gateKind == 2 ? cum![i * dkMost + x] : gateKind == 1 ? cum![i] : k.Float(0f);

        k.For(start.V, tokens, t0 =>
        {
            var n = k.Min(tokens - t0, length);

            // 1. q and k as read, the cumulative gates and β.
            for (int p = 0; p < (c * dkMost + threads - 1) / threads; p++)
            {
                var e = tid + p * threads;
                var (i, a) = (e / dkMost, e % dkMost);
                k.If((e < c * dkMost) & (i < n) & (a < dk), () =>
                {
                    var row = ((s * tokens + t0 + i) * keyHeads + kh) * dk + a;
                    qn[i * dkMost + a] = q[row];
                    kn[i * dkMost + a] = key[row];
                });
            }

            if (gateKind == 2)
            {
                k.For(tid, dk, threads, x =>
                {
                    var sum = k.Local(0f);
                    k.For(k.Int(0), n, 1, i =>
                    {
                        sum.V = sum.V + gate[((s * tokens + t0 + i) * heads + h) * dk + x];
                        cum![i * dkMost + x] = sum.V;
                    });
                });
            }
            else if (gateKind == 1)
            {
                k.If(tid.Eq(0), () =>
                {
                    var sum = k.Local(0f);
                    k.For(k.Int(0), n, 1, i =>
                    {
                        sum.V = sum.V + gate[(s * tokens + t0 + i) * heads + h];
                        cum![i] = sum.V;
                    });
                });
            }

            k.If(tid < n, () =>
            {
                betas[tid] = k.Float(1f);
                k.If(hasBeta, () => betas[tid] = beta[(s * tokens + t0 + tid) * heads + h]);    // (a call without β binds another storage)
            });
            k.Barrier();

            // Each row's norm factor: q's (times the scale) by invocations [0, n), k's by [n, 2n).
            k.If(tid < n * 2, () =>
            {
                var isKey = tid >= n;
                var i = k.Select(isKey, tid - n, tid);
                var sum = k.Local(0f);
                k.For(k.Int(0), dk, 1, a =>
                {
                    var x = k.Select(isKey, kn[i * dkMost + a], qn[i * dkMost + a]);
                    sum.V = k.Fma(x, x, sum.V);
                });
                var times = k.Select(isKey, k.Float(1f), scale);
                factors[k.Select(isKey, i + c, i)] = k.Select(norm, times / k.Sqrt(sum.V + eps), times);
            });
            k.Barrier();
            for (int p = 0; p < (c * dkMost + threads - 1) / threads; p++)
            {
                var e = tid + p * threads;
                var (i, a) = (e / dkMost, e % dkMost);
                k.If((e < c * dkMost) & (i < n) & (a < dk), () =>
                {
                    qn[i * dkMost + a] = qn[i * dkMost + a] * factors[i];
                    kn[i * dkMost + a] = kn[i * dkMost + a] * factors[i + c];
                });
            }

            k.Barrier();

            // 2. A and M over the chunk's pairs (zeros above the diagonal and past n).
            for (int p = 0; p < (c * c + threads - 1) / threads; p++)
            {
                var e = tid + p * threads;
                var (i, j) = (e / c, e % c);
                k.If(e < c * c, () =>
                {
                    var kk = k.Local(0f);
                    var qk = k.Local(0f);
                    var pair = (i < n) & (j <= i);
                    k.If(pair, () =>
                    {
                        if (gateKind == 2)
                        {
                            k.For(k.Int(0), dk, 1, x =>
                            {
                                var f = k.Exp(Cum(i, x) - Cum(j, x));
                                var kj = kn[j * dkMost + x];
                                kk.V = k.Fma(kn[i * dkMost + x] * kj, f, kk.V);
                                qk.V = k.Fma(qn[i * dkMost + x] * kj, f, qk.V);
                            });
                        }
                        else
                        {
                            k.For(k.Int(0), dk, 1, x =>
                            {
                                var kj = kn[j * dkMost + x];
                                kk.V = k.Fma(kn[i * dkMost + x], kj, kk.V);
                                qk.V = k.Fma(qn[i * dkMost + x], kj, qk.V);
                            });
                            if (gateKind == 1)
                            {
                                var f = k.Exp(Cum(i, k.Int(0)) - Cum(j, k.Int(0)));
                                kk.V = kk.V * f;
                                qk.V = qk.V * f;
                            }
                        }
                    });
                    am[e] = delta ? k.Select(pair & (j < i), betas[i] * kk.V, k.Float(0f)) : k.Float(0f);
                    am[e + c * c] = k.Select(pair, qk.V, k.Float(0f));
                });
            }

            k.Barrier();

            // 3. Token by token: w_i and y0_i (each column's sum over its row groups, in group order), u_i's start.
            k.For(k.Int(0), n, 1, i =>
            {
                var wp = k.Local(0f);
                var yp = k.Local(0f);
                for (int slot = 0; slot < rowSlots; slot++)
                {
                    var a = group + groups * slot;
                    var inside = a < dk;
                    var f = gateKind == 0 ? k.Float(1f) : k.Exp(k.Select(inside, Cum(i, gateKind == 2 ? a : k.Int(0)), k.Float(0f)));
                    var sv = st[slot].V;
                    if (delta)
                    {
                        wp.V = k.Fma(k.Select(inside, f * kn[i * dkMost + a], k.Float(0f)), sv, wp.V);
                    }

                    yp.V = k.Fma(k.Select(inside, f * qn[i * dkMost + a], k.Float(0f)), sv, yp.V);
                }

                red[group * cb + col] = wp.V;
                red[(group + groups) * cb + col] = yp.V;
                k.Barrier();
                k.If(group.Eq(0) & inColumn, () =>
                {
                    var w = k.Local(0f);
                    var y0v = k.Local(0f);
                    for (int r = 0; r < groups; r++)
                    {
                        w.V = w.V + red[r * cb + col];
                        y0v.V = y0v.V + red[(groups + r) * cb + col];
                    }

                    var vv = v[((s * tokens + t0 + i) * valueHeads + vh) * dv + b];
                    u[i * cb + col] = betas[i] * (delta ? vv - w.V : vv);
                    y0[i * cb + col] = y0v.V;
                });
                k.Barrier();
            });

            // 4. u_i −= A_ij u_j, j < i in order, tokens in order (a column's invocation).
            if (delta)
            {
                k.If(group.Eq(0) & inColumn, () =>
                {
                    k.For(k.Int(1), n, 1, i =>
                    {
                        var acc = k.Local(u[i * cb + col]);
                        k.For(k.Int(0), i, 1, j => acc.V = k.Fma(-am[i * c + j], u[j * cb + col], acc.V));
                        u[i * cb + col] = acc.V;
                    });
                });
                k.Barrier();
            }

            // 5. y_i = y0_i + Σ_{j ≤ i} M_ij u_j, j in order.
            for (int p = 0; p < (c * cb + threads - 1) / threads; p++)
            {
                var e = tid + p * threads;
                var (i, cc) = (e / cb, e % cb);
                var bb = block * cb + cc;
                k.If((e < c * cb) & (i < n) & (bb < dv), () =>
                {
                    var acc = k.Local(y0[i * cb + cc]);
                    k.For(k.Int(0), i + 1, 1, j => acc.V = k.Fma(am[i * c + j + c * c], u[j * cb + cc], acc.V));
                    y[((s * tokens + t0 + i) * heads + h) * dv + bb] = acc.V;
                });
            }

            // 6. S ← e^{G_last} ⊙ S + Σ_j (e^{G_last − G_j} ⊙ k_j) ⊗ u_j, j in order.
            for (int slot = 0; slot < rowSlots; slot++)
            {
                var a = group + groups * slot;
                var inside = a < dk;
                int at = slot;
                var channel = gateKind == 2 ? a : k.Int(0);
                var last = gateKind == 0 ? k.Float(0f) : k.Select(inside, Cum(n - 1, channel), k.Float(0f));
                if (gateKind != 0)
                {
                    st[at].V = st[at].V * k.Exp(last);
                }

                k.For(k.Int(0), n, 1, j =>
                {
                    var f = gateKind == 0 ? kn[j * dkMost + a] : k.Exp(last - k.Select(inside, Cum(j, channel), k.Float(0f))) * kn[j * dkMost + a];
                    st[at].V = k.Fma(k.Select(inside & inColumn, f, k.Float(0f)), u[j * cb + col], st[at].V);
                });
            }

            k.Barrier();
        }, length);

        for (int slot = 0; slot < rowSlots; slot++)
        {
            var a = group + groups * slot;
            int at = slot;
            k.If(inColumn & (a < dk), () => state[(stateBase + a) * dv + b] = st[at].V);
        }

        return k.Build();
    }

    /// <summary>The short causal convolution's kernel name for an activation.</summary>
    internal static string CausalConvName(ConvActivation activation, int threads) => string.Create(CultureInfo.InvariantCulture,
        $"causal_conv_{activation.ToString().ToLowerInvariant()}_w{threads}");

    /// <summary>
    /// The short causal convolution with its carry: y[s, t, c] = act(bias[c] + Σ_j weight[c, j] · x̃[s, t + j, c]) over the
    /// window's width, x̃ the sequence's carry [keep, channels] then x; and, in the same grid past y's elements, the new carry
    /// (the last keep inputs of x̃) written to `next` (the caller copies it over the carry after the dispatch: the old carry
    /// is still read here). Bindings: x, weight, bias, carry, y, next, starts. Push: sequences, tokens, channels, width,
    /// flags (1 bias given, 2 starts given).
    /// </summary>
    internal static SpirvKernel CausalConv(ConvActivation activation, int threads)
    {
        var k = new KernelBuilder(CausalConvName(activation, threads), threads);
        var (x, weight, bias, carry, y, next, starts) = (k.Buffer("x"), k.Buffer("weight"), k.Buffer("bias"), k.Buffer("carry"), k.Buffer("y"), k.Buffer("next"), k.Buffer("starts"));
        var (sequences, tokens, channels, width, flags) = (k.PushInt("sequences"), k.PushInt("tokens"), k.PushInt("channels"), k.PushInt("width"), k.PushInt("flags"));
        var keep = width - 1;
        var outputs = sequences * tokens * channels;

        // The window's input at x̃ position `at` (counted from the sequence's start; below 0: the carry, at least -keep) of
        // channel c, each read only where it is the one taken.
        Val Input(Val s, Val start, Val at, Val c)
        {
            var value = k.Local(0f);
            k.If(at >= 0, () => value.V = x[(s * tokens + start + at) * channels + c], () => value.V = carry[(s * keep + keep + at) * channels + c]);
            return value.V;
        }

        Grid(k, outputs + sequences * keep * channels, idx =>
        {
            var inY = idx < outputs;
            var rest = k.Select(inY, idx, idx - outputs);
            var c = rest % channels;
            var row = rest / channels;
            var per = k.Select(inY, tokens, keep);
            var (t, s) = (row % per, row / per);
            var first = k.Local(0);
            k.If((flags & 2) > 0, () => first.V = k.Clamp(starts.Int(s), k.Int(0), tokens));
            var start = first.V;
            k.If(inY, () =>
            {
                k.If(t < start, () => y[idx] = k.Float(0f), () =>
                {
                    var sum = k.Local(0f);
                    k.If((flags & 1) > 0, () => sum.V = bias[c]);
                    k.For(k.Int(0), width, 1, j => sum.V = k.Fma(weight[c * width + j], Input(s, start, t - start + j - keep, c), sum.V));
                    y[idx] = Activate(k, sum.V, activation);
                });
            }, () =>
            {
                // The new carry's row t of keep: x̃'s input fed − keep + t (the carry as it was where nothing was fed).
                var fed = tokens - start;
                k.If(fed > 0, () => next[idx - outputs] = Input(s, start, fed - keep + t, c), () => next[idx - outputs] = carry[(s * keep + t) * channels + c]);
            });
        });
        return k.Build();
    }

    // The convolution's activation, as the CPU's CausalConv (CpuBackend.LinearAttention.cs).
    private static Val Activate(KernelBuilder k, Val v, ConvActivation activation) => activation switch
    {
        ConvActivation.Relu => k.Max(v, k.Float(0f)),
        ConvActivation.Sigmoid => 1f / (1f + k.Exp(-v)),
        ConvActivation.Tanh => Tanh(k, v),
        ConvActivation.Gelu => 0.5f * v * (1f + Tanh(k, GeluK * (v + GeluC * v * v * v))),
        ConvActivation.Silu => v / (1f + k.Exp(-v)),
        _ => v,
    };
}
