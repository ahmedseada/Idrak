// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Hip;

// HIP's kernels of recurrent layers over a per-sequence state (Backend.LinearAttention.cs): the fused linear attention of
// the library's form pairs and the short causal convolution with its carry, in GCN, with the CPU backend's recurrence
// (CpuBackend.LinearAttention.cs) token by token. A prompt takes the recurrence too (a launch walks the call's tokens in
// order) until the chunked form is measured against it on a device.
//
// - linear_attention_f32: a work-item a (sequence s, state head h, value channel b), grid-stride (GcnKernels.Training.cs's
//   frame "Single"): it owns column b of its head's state [KeyDim, ValueDim] in the state buffer and walks the tokens:
//   q and k normalized (L2 where flags say) and q scaled; then, where a gate or the delta rule needs it, a pass over
//   the key channels a decays the column's S[a, b] (the head's e^g, or the channel's) and reads it against k; then
//   β (v_b − read) (delta) or β v_b (additive) is written back along k and the column read against q into
//   y[s, t, h, b]. Tokens before the sequence's start (flags: a starts buffer) leave the column as it is and write zeros.
// - causal_conv_f32: a work-item a (sequence s, channel c): its tokens from the start, each the sum of weight[c, j] over
//   the window of the carry then x, the activation after it; the carry then holds the last width − 1 inputs.
//
// | Kernel               | Arguments                                                                                         |
// |----------------------|---------------------------------------------------------------------------------------------------|
// | linear_attention_f32 | q, k, v, gate, beta, state, y, starts; tokens, heads, keyHeads, valueHeads, keyDim, valueDim, flags, eps, scale, n |
// | causal_conv_f32      | x, weight, bias, carry, y, starts; tokens, channels, width, flags, activation, n                    |
//
// Flags of linear_attention_f32: 1 the delta rule (else additive), 2 a gate a head, 4 a gate a key channel, 8 β given,
// 16 the L2 norm, 32 starts given. Of causal_conv_f32: 1 a bias, 2 starts given. The buffers a flag leaves out are any
// valid pointer.
internal static partial class GcnKernels
{
    /// <summary>The kernels of recurrent layers over a per-sequence state, in the order they join <see cref="All"/>.</summary>
    internal static IReadOnlyList<GcnKernelSource> Linear => _linear ??= [LinearAttentionKernel(), CausalConvKernel()];

    private static GcnKernelSource[]? _linear;

    private static GcnKernelSource LinearAttentionKernel()
    {
        string[] buffers = ["q", "k", "v", "gate", "beta", "state", "y", "starts"];
        string[] values = ["tokens", "heads", "keyHeads", "valueHeads", "keyDim", "valueDim", "flags", "eps", "scale"];
        return TrainingElementwise("linear_attention_f32", new(buffers, values, [], []) { Index = true, Single = true }, (w, e) =>
        {
            string Value(string name) => e.Values[Array.IndexOf(values, name)];
            string Pointer(string name) => e.Pointers[Array.IndexOf(buffers, name)];
            string tokens = Value("tokens"), heads = Value("heads"), keyHeads = Value("keyHeads"), valueHeads = Value("valueHeads");
            string dk = Value("keyDim"), dv = Value("valueDim"), flags = Value("flags"), eps = Value("eps"), scale = Value("scale");
            string label = e.Label, temp = CvScalar(w);

            // The item's sequence, head and value channel, and the query/key and value heads it reads.
            var (sh, b) = TrainingDivMod(w, e.Index, dv, TrainingReciprocal(w, dv));
            string headsReciprocal = TrainingReciprocal(w, heads);
            var (s, h) = TrainingDivMod(w, sh, heads, headsReciprocal);
            string t0 = w.V(), t1 = w.V();
            w.I(TrainingText($"v_mul_lo_u32 {t0}, {h}, {keyHeads}"));
            var (kh, _) = TrainingDivMod(w, t0, heads, headsReciprocal);
            string notTiled = TrainingText($"{label}_nottiled");                // flags 64: the key heads tiled, h mod key heads
            TrainingGate(w, flags, 6, notTiled);
            var (_, tiled) = TrainingDivMod(w, h, keyHeads, TrainingReciprocal(w, keyHeads));
            CvLines(w, $"""
                v_mov_b32_e32 {kh}, {tiled}
                {notTiled}:
                """);
            w.I(TrainingText($"v_mul_lo_u32 {t1}, {h}, {valueHeads}"));
            var (vh, _) = TrainingDivMod(w, t1, heads, headsReciprocal);

            // The column's first element: ((s · heads + h) · dk · dv + b) · 4; a key channel's row dv · 4 bytes on.
            string column = w.V(), rowBytes = CvScalar(w), dkdv = CvScalar(w);
            CvLines(w, $"""
                s_mul_i32 {dkdv}, {dk}, {dv}
                s_lshl_b32 {rowBytes}, {dv}, 2
                v_mul_lo_u32 {column}, {sh}, {dkdv}
                v_add_u32_e32 {column}, {column}, {b}
                v_lshlrev_b32_e32 {column}, 2, {column}
                """);

            // The sequence's start (0 without starts).
            string start = w.V();
            w.I(TrainingText($"v_mov_b32_e32 {start}, 0"));
            string noStarts = TrainingText($"{label}_nostarts");
            TrainingGate(w, flags, 5, noStarts);
            string startAt = w.V();
            CvLines(w, $"""
                v_lshlrev_b32_e32 {startAt}, 2, {s}
                global_load_dword {start}, {startAt}, {Pointer("starts")}
                {noStarts}:
                """);

            string one = w.VC(1f);
            string t = CvScalar(w), a = CvScalar(w), saved = w.Mask();
            string tokenRow = w.V(), qkRow = w.V(), at = w.V(), qa = w.V(), ka = w.V(), qn = w.V(), kn = w.V(), fq = w.V(), fk = w.V(), root = w.V();
            string headGate = w.V(), gateAt = w.V(), decay = w.V(), cell = w.V(), cellAt = w.V(), read = w.V(), vb = w.V(), beta = w.V(), d = w.V(), y = w.V(), yAt = w.V();
            CvScalarLoop(w, TrainingText($"{label}_t"), t, tokens, () =>
            {
                // y is 0 where the token is before the sequence's start (the lanes from it on set it).
                CvLines(w, $"""
                    v_mul_lo_u32 {tokenRow}, {s}, {tokens}
                    v_add_u32_e32 {tokenRow}, {t}, {tokenRow}
                    v_mul_lo_u32 {yAt}, {tokenRow}, {heads}
                    v_add_u32_e32 {yAt}, {yAt}, {h}
                    v_mul_lo_u32 {yAt}, {yAt}, {dv}
                    v_add_u32_e32 {yAt}, {yAt}, {b}
                    v_lshlrev_b32_e32 {yAt}, 2, {yAt}
                    v_mov_b32_e32 {y}, 0
                    v_cmp_ge_u32_e32 vcc, {t}, {start}
                    s_and_saveexec_b64 {saved}, vcc
                    s_cbranch_execz {label}_t_skip
                    v_mul_lo_u32 {qkRow}, {tokenRow}, {keyHeads}
                    v_add_u32_e32 {qkRow}, {qkRow}, {kh}
                    v_mul_lo_u32 {qkRow}, {qkRow}, {dk}
                    v_lshlrev_b32_e32 {qkRow}, 2, {qkRow}
                    """);

                // With the norm, fq = scale / sqrt(Σq² + eps) and fk = 1 / sqrt(Σk² + eps) (the sums in key order); else
                // scale and 1.
                string plain = TrainingText($"{label}_plain"), scaled = w.V();
                CvLines(w, $"""
                    v_mov_b32_e32 {fq}, {scale}
                    v_mov_b32_e32 {fk}, {one}
                    s_bitcmp1_b32 {flags}, 4
                    s_cbranch_scc0 {plain}
                    v_mov_b32_e32 {qn}, 0
                    v_mov_b32_e32 {kn}, 0
                    """);
                CvScalarLoop(w, TrainingText($"{label}_norm"), a, dk, () => CvLines(w, $"""
                    v_lshl_add_u32 {at}, {a}, 2, {qkRow}
                    global_load_dword {qa}, {at}, {Pointer("q")}
                    global_load_dword {ka}, {at}, {Pointer("k")}
                    v_fma_f32 {qn}, {qa}, {qa}, {qn}
                    v_fma_f32 {kn}, {ka}, {ka}, {kn}
                    """));
                CvLines(w, $"""
                    v_add_f32_e32 {qn}, {eps}, {qn}
                    v_add_f32_e32 {kn}, {eps}, {kn}
                    """);
                w.Sqrt(root, qn);
                w.Div(scaled, fq, root);
                w.I(TrainingText($"v_mov_b32_e32 {fq}, {scaled}"));
                w.Sqrt(root, kn);
                w.Div(fk, one, root);
                w.I(TrainingText($"{plain}:"));

                // The head's decay e^g (a gate a head), else 1.
                string noHeadGate = TrainingText($"{label}_nohead");
                CvLines(w, $"""
                    v_mov_b32_e32 {headGate}, {one}
                    v_mul_lo_u32 {gateAt}, {tokenRow}, {heads}
                    v_add_u32_e32 {gateAt}, {gateAt}, {h}
                    """);
                TrainingGate(w, flags, 1, noHeadGate);
                string g = w.V(), gAt = w.V();
                CvLines(w, $"""
                    v_lshlrev_b32_e32 {gAt}, 2, {gateAt}
                    global_load_dword {g}, {gAt}, {Pointer("gate")}
                    """);
                w.Exp(headGate, g);
                w.I(TrainingText($"{noHeadGate}:"));

                // Pass 1 (a gate or the delta rule): each key channel's S[a, b] decayed and written back (a gate), and read
                // against k (delta).
                string noDecay = TrainingText($"{label}_nodecay");
                CvLines(w, $"""
                    v_mov_b32_e32 {read}, 0
                    s_and_b32 {temp}, {flags}, 7
                    s_cbranch_scc0 {noDecay}
                    """);
                CvScalarLoop(w, TrainingText($"{label}_decay"), a, dk, () =>
                {
                    string noChannel = TrainingText($"{label}_nochannel"), noRead = TrainingText($"{label}_noread"), kept = TrainingText($"{label}_kept");
                    CvLines(w, $"""
                        s_mul_i32 {temp}, {a}, {rowBytes}
                        v_add_u32_e32 {cellAt}, {temp}, {column}
                        global_load_dword {cell}, {cellAt}, {Pointer("state")}
                        v_mov_b32_e32 {decay}, {headGate}
                        """);
                    TrainingGate(w, flags, 2, noChannel);
                    string cg = w.V(), cgAt = w.V();
                    CvLines(w, $"""
                        v_mul_lo_u32 {cgAt}, {gateAt}, {dk}
                        v_add_u32_e32 {cgAt}, {a}, {cgAt}
                        v_lshlrev_b32_e32 {cgAt}, 2, {cgAt}
                        global_load_dword {cg}, {cgAt}, {Pointer("gate")}
                        """);
                    w.Exp(decay, cg);
                    CvLines(w, $"""
                        {noChannel}:
                        v_mul_f32_e32 {cell}, {decay}, {cell}
                        s_and_b32 {temp}, {flags}, 6
                        s_cbranch_scc0 {kept}
                        global_store_dword {cellAt}, {cell}, {Pointer("state")}
                        {kept}:
                        s_bitcmp1_b32 {flags}, 0
                        s_cbranch_scc0 {noRead}
                        v_lshl_add_u32 {at}, {a}, 2, {qkRow}
                        global_load_dword {ka}, {at}, {Pointer("k")}
                        v_mul_f32_e32 {ka}, {fk}, {ka}
                        v_fma_f32 {read}, {cell}, {ka}, {read}
                        {noRead}:
                        """);
                });
                w.I(TrainingText($"{noDecay}:"));

                // d = β (v_b − read) (delta) or β v_b (additive).
                string noBeta = TrainingText($"{label}_nobeta"), additive = TrainingText($"{label}_additive");
                CvLines(w, $"""
                    v_mul_lo_u32 {at}, {tokenRow}, {valueHeads}
                    v_add_u32_e32 {at}, {at}, {vh}
                    v_mul_lo_u32 {at}, {at}, {dv}
                    v_add_u32_e32 {at}, {at}, {b}
                    v_lshlrev_b32_e32 {at}, 2, {at}
                    global_load_dword {vb}, {at}, {Pointer("v")}
                    v_mov_b32_e32 {beta}, {one}
                    """);
                TrainingGate(w, flags, 3, noBeta);
                string betaAt = w.V();
                CvLines(w, $"""
                    v_lshlrev_b32_e32 {betaAt}, 2, {gateAt}
                    global_load_dword {beta}, {betaAt}, {Pointer("beta")}
                    {noBeta}:
                    v_mov_b32_e32 {d}, {vb}
                    s_bitcmp1_b32 {flags}, 0
                    s_cbranch_scc0 {additive}
                    v_sub_f32_e32 {d}, {vb}, {read}
                    {additive}:
                    v_mul_f32_e32 {d}, {beta}, {d}
                    """);

                // Pass 2: each S[a, b] += k_a · d, written back and read against q into y.
                CvScalarLoop(w, TrainingText($"{label}_write"), a, dk, () => CvLines(w, $"""
                    s_mul_i32 {temp}, {a}, {rowBytes}
                    v_add_u32_e32 {cellAt}, {temp}, {column}
                    global_load_dword {cell}, {cellAt}, {Pointer("state")}
                    v_lshl_add_u32 {at}, {a}, 2, {qkRow}
                    global_load_dword {ka}, {at}, {Pointer("k")}
                    global_load_dword {qa}, {at}, {Pointer("q")}
                    v_mul_f32_e32 {ka}, {fk}, {ka}
                    v_mul_f32_e32 {qa}, {fq}, {qa}
                    v_fma_f32 {cell}, {ka}, {d}, {cell}
                    global_store_dword {cellAt}, {cell}, {Pointer("state")}
                    v_fma_f32 {y}, {qa}, {cell}, {y}
                    """));
                CvLines(w, $"""
                    {label}_t_skip:
                    s_or_b64 exec, exec, {saved}
                    global_store_dword {yAt}, {y}, {Pointer("y")}
                    """);
            });
        });
    }

    private static GcnKernelSource CausalConvKernel()
    {
        string[] buffers = ["x", "weight", "bias", "carry", "y", "starts"];
        string[] values = ["tokens", "channels", "width", "flags", "activation"];
        return TrainingElementwise("causal_conv_f32", new(buffers, values, [], []) { Index = true, Single = true }, (w, e) =>
        {
            string Value(string name) => e.Values[Array.IndexOf(values, name)];
            string Pointer(string name) => e.Pointers[Array.IndexOf(buffers, name)];
            string tokens = Value("tokens"), channels = Value("channels"), width = Value("width"), flags = Value("flags"), activation = Value("activation");
            string label = e.Label;
            var (s, c) = TrainingDivMod(w, e.Index, channels, TrainingReciprocal(w, channels));
            string keep = CvScalar(w);
            w.I(TrainingText($"s_sub_u32 {keep}, {width}, 1"));

            string start = w.V();
            w.I(TrainingText($"v_mov_b32_e32 {start}, 0"));
            string noStarts = TrainingText($"{label}_nostarts");
            TrainingGate(w, flags, 1, noStarts);
            string startAt = w.V();
            CvLines(w, $"""
                v_lshlrev_b32_e32 {startAt}, 2, {s}
                global_load_dword {start}, {startAt}, {Pointer("starts")}
                {noStarts}:
                """);

            string biasValue = w.V();
            w.I(TrainingText($"v_mov_b32_e32 {biasValue}, 0"));
            string noBias = TrainingText($"{label}_nobias");
            TrainingGate(w, flags, 0, noBias);
            string biasAt = w.V();
            CvLines(w, $"""
                v_lshlrev_b32_e32 {biasAt}, 2, {c}
                global_load_dword {biasValue}, {biasAt}, {Pointer("bias")}
                {noBias}:
                """);

            string t = CvScalar(w), j = CvScalar(w), saved = w.Mask(), inner = w.Mask();
            string yAt = w.V(), sum = w.V(), index = w.V(), value = w.V(), at = w.V(), weightAt = w.V(), weight = w.V(), outValue = w.V();
            CvScalarLoop(w, TrainingText($"{label}_t"), t, tokens, () =>
            {
                CvLines(w, $"""
                    v_mul_lo_u32 {yAt}, {s}, {tokens}
                    v_add_u32_e32 {yAt}, {t}, {yAt}
                    v_mul_lo_u32 {yAt}, {yAt}, {channels}
                    v_add_u32_e32 {yAt}, {yAt}, {c}
                    v_lshlrev_b32_e32 {yAt}, 2, {yAt}
                    v_mov_b32_e32 {outValue}, 0
                    v_cmp_ge_u32_e32 vcc, {t}, {start}
                    s_and_saveexec_b64 {saved}, vcc
                    s_cbranch_execz {label}_t_skip
                    v_mov_b32_e32 {sum}, {biasValue}
                    """);
                CvScalarLoop(w, TrainingText($"{label}_j"), j, width, () =>
                {
                    // Window position j: index t − start + j − keep among the fed inputs; below 0 the carry's.
                    CvLines(w, $"""
                        v_sub_u32_e32 {index}, {t}, {start}
                        v_add_u32_e32 {index}, {j}, {index}
                        v_subrev_u32_e32 {index}, {keep}, {index}
                        v_cmp_lt_i32_e32 vcc, -1, {index}
                        s_and_saveexec_b64 {inner}, vcc
                        v_mul_lo_u32 {at}, {s}, {tokens}
                        v_add_u32_e32 {at}, {index}, {at}
                        v_add_u32_e32 {at}, {start}, {at}
                        v_mul_lo_u32 {at}, {at}, {channels}
                        v_add_u32_e32 {at}, {at}, {c}
                        v_lshlrev_b32_e32 {at}, 2, {at}
                        global_load_dword {value}, {at}, {Pointer("x")}
                        s_xor_b64 exec, {inner}, exec
                        v_mul_lo_u32 {at}, {s}, {keep}
                        v_add_u32_e32 {at}, {keep}, {at}
                        v_add_u32_e32 {at}, {index}, {at}
                        v_mul_lo_u32 {at}, {at}, {channels}
                        v_add_u32_e32 {at}, {at}, {c}
                        v_lshlrev_b32_e32 {at}, 2, {at}
                        global_load_dword {value}, {at}, {Pointer("carry")}
                        s_or_b64 exec, exec, {inner}
                        v_mul_lo_u32 {weightAt}, {c}, {width}
                        v_add_u32_e32 {weightAt}, {j}, {weightAt}
                        v_lshlrev_b32_e32 {weightAt}, 2, {weightAt}
                        global_load_dword {weight}, {weightAt}, {Pointer("weight")}
                        v_fma_f32 {sum}, {weight}, {value}, {sum}
                        """);
                });

                // The activation (ConvActivation: 0 none, 1 relu, 2 sigmoid, 3 tanh, 4 gelu, 5 silu).
                ConvActivate(w, label, activation, outValue, sum);
                CvLines(w, $"""
                    {label}_t_skip:
                    s_or_b64 exec, exec, {saved}
                    global_store_dword {yAt}, {outValue}, {Pointer("y")}
                    """);
            });

            // The carry: the last `keep` inputs of carry then x, in order (each read before any is written: the newest
            // carry rows come from x, or from older carry rows the loop reads before it overwrites them).
            string fed = w.V(), r = CvScalar(w), from = w.V(), carryAt = w.V(), moved = w.V();
            w.I(TrainingText($"v_sub_u32_e32 {fed}, {tokens}, {start}"));
            CvScalarLoop(w, TrainingText($"{label}_carry"), r, keep, () => CvLines(w, $"""
                v_subrev_u32_e32 {from}, {keep}, {fed}
                v_add_u32_e32 {from}, {r}, {from}
                v_cmp_lt_i32_e32 vcc, -1, {from}
                s_and_saveexec_b64 {inner}, vcc
                v_mul_lo_u32 {at}, {s}, {tokens}
                v_add_u32_e32 {at}, {from}, {at}
                v_add_u32_e32 {at}, {start}, {at}
                v_mul_lo_u32 {at}, {at}, {channels}
                v_add_u32_e32 {at}, {at}, {c}
                v_lshlrev_b32_e32 {at}, 2, {at}
                global_load_dword {moved}, {at}, {Pointer("x")}
                s_xor_b64 exec, {inner}, exec
                v_mul_lo_u32 {at}, {s}, {keep}
                v_add_u32_e32 {at}, {keep}, {at}
                v_add_u32_e32 {at}, {from}, {at}
                v_mul_lo_u32 {at}, {at}, {channels}
                v_add_u32_e32 {at}, {at}, {c}
                v_lshlrev_b32_e32 {at}, 2, {at}
                global_load_dword {moved}, {at}, {Pointer("carry")}
                s_or_b64 exec, exec, {inner}
                v_mul_lo_u32 {carryAt}, {s}, {keep}
                v_add_u32_e32 {carryAt}, {r}, {carryAt}
                v_mul_lo_u32 {carryAt}, {carryAt}, {channels}
                v_add_u32_e32 {carryAt}, {carryAt}, {c}
                v_lshlrev_b32_e32 {carryAt}, 2, {carryAt}
                global_store_dword {carryAt}, {moved}, {Pointer("carry")}
                """));
        });
    }

    // ConvActivation `activation` (a uniform value) of `x` into `target`.
    private static void ConvActivate(PointwiseWriter w, string label, string activation, string target, string x)
    {
        string done = TrainingText($"{label}_act_done");
        w.I(TrainingText($"v_mov_b32_e32 {target}, {x}"));
        (int Kind, Action Body)[] kinds =
        [
            (1, () => w.I(TrainingText($"v_max_f32_e32 {target}, 0, {x}"))),
            (2, () => w.Sigmoid(target, x)),
            (3, () => w.Tanh(target, x)),
            (4, () => w.GeluTanh(target, x)),
            (5, () => w.Silu(target, x)),
        ];
        foreach (var (kind, body) in kinds)
        {
            string next = TrainingText($"{label}_act{kind}");
            w.I(TrainingText($"s_cmp_eq_u32 {activation}, {kind}"));
            w.I(TrainingText($"s_cbranch_scc0 {next}"));
            body();
            w.I(TrainingText($"s_branch {done}"));
            w.I(TrainingText($"{next}:"));
        }

        w.I(TrainingText($"{done}:"));
    }
}
