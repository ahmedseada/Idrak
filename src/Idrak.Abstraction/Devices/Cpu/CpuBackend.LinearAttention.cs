// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using Idrak.Abstraction.Generation;

namespace Idrak.Abstraction.Devices.Cpu;

// The CPU's fused linear attention for the library's form pairs (rule additive or delta, gate none, per-head or
// per-key-channel) and its short causal convolution with a carry. Each (sequence, state head) is a unit of its own over
// the threads; a unit runs its tokens in order, one at a time by the recurrence or `chunk` at a time by the chunked form:
// inside a chunk of C tokens, with G_i the cumulative log-decay to token i (a key channel's own, or the head's),
//   u_i = β_i (v_i − S0ᵀ (e^{G_i} ⊙ k_i)) − Σ_{j<i} A_ij u_j, A_ij = β_i Σ_c k_ic k_jc e^{G_ic − G_jc} (delta; additive: u_i = β_i v_i),
//   y_i = S0ᵀ (e^{G_i} ⊙ q_i) + Σ_{j≤i} M_ij u_j, M_ij = Σ_c q_ic k_jc e^{G_ic − G_jc},
//   S_C = e^{G_C} ⊙ S0 (rows) + Σ_j (e^{G_C − G_j} ⊙ k_j) ⊗ u_j,
// every exponent a difference of cumulative log-decays (never above 0 where j ≤ i), so nothing overflows.
internal sealed unsafe partial class CpuBackend
{
    public override bool LinearAttentionKernel(Storage q, Storage k, Storage v, Storage? gate, Storage? beta, Storage state, Storage y, in LinearAttentionShape shape,
        int sequences, int tokens, int chunk, int[]? starts)
    {
        bool delta = shape.Rule.Equals(LinearAttentionRules.Delta.Name, StringComparison.OrdinalIgnoreCase);
        if (!delta && !shape.Rule.Equals(LinearAttentionRules.Additive.Name, StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        int gateKind = shape.Gate.Equals(LinearAttentionGates.None.Name, StringComparison.OrdinalIgnoreCase) ? 0
            : shape.Gate.Equals(LinearAttentionGates.PerHead.Name, StringComparison.OrdinalIgnoreCase) ? 1
            : shape.Gate.Equals(LinearAttentionGates.PerKeyChannel.Name, StringComparison.OrdinalIgnoreCase) ? 2 : -1;
        if (gateKind < 0 || gateKind > 0 && gate is null)
        {
            return false;
        }

        shape.Check();
        int c = tokens <= 1 ? 1 : chunk > 0 ? chunk : ComputeResources.LinearAttentionChunk > 0 ? ComputeResources.LinearAttentionChunk : MeasuredLinearChunk(shape, delta, gateKind, tokens);
        fixed (float* pq = D(q), pk = D(k), pv = D(v), pg = gate is null ? null : D(gate), pb = beta is null ? null : D(beta), ps = D(state), py = V(y))
        {
            var body = new LinearUnits(new LinearOperands(pq, pk, pv, pg, pb, ps, py), shape, delta, gateKind, tokens, Math.Max(1, c), starts);
            int units = sequences * shape.Heads;
            CpuRanges.Run(units, 1, units, ComputeResources.MaxCpuThreads, ref body);
        }

        return true;
    }

    // The operands' first elements.
    private readonly struct LinearOperands(float* q, float* k, float* v, float* gate, float* beta, float* state, float* y)
    {
        public float* Q { get; } = q;

        public float* K { get; } = k;

        public float* V { get; } = v;

        public float* Gate { get; } = gate;

        public float* Beta { get; } = beta;

        public float* State { get; } = state;

        public float* Y { get; } = y;
    }

    // The units of one call: unit u is sequence u / Heads, state head u % Heads.
    private readonly struct LinearUnits(LinearOperands o, LinearAttentionShape shape, bool delta, int gateKind, int tokens, int chunk, int[]? starts)
        : IRangeBody
    {
        public void Run(int first, int last, CpuWorker worker)
        {
            for (int unit = first; unit < last; unit++)
            {
                LinearUnit(o, shape, delta, gateKind, unit / shape.Heads, unit % shape.Heads, tokens, chunk, starts);
            }
        }
    }

    // One (sequence, head): its tokens from its start, chunk by chunk (a chunk of one token by the recurrence).
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void LinearUnit(in LinearOperands o, in LinearAttentionShape shape, bool delta, int gateKind, int s, int h, int tokens, int chunk, int[]? starts)
    {
        int heads = shape.Heads, dk = shape.KeyDim, dv = shape.ValueDim, kh = shape.KeyHeadOf(h), vh = shape.ValueHeadOf(h);
        int start = starts is null ? 0 : Math.Clamp(starts[s], 0, tokens);
        float* state = o.State + ((long)s * heads + h) * dk * dv;
        for (int t = 0; t < start; t++)
        {
            new Span<float>(o.Y + (((long)s * tokens + t) * heads + h) * dv, dv).Clear();
        }

        int c = Math.Max(1, chunk);
        int need = c * (3 * dk + 2 * dv + 2 * c + 2) + (gateKind == 2 ? c * dk : c) + dk + dv;
        var scratch = ArrayPool<float>.Shared.Rent(need);
        try
        {
            fixed (float* w = scratch)
            {
                for (int t0 = start; t0 < tokens; t0 += c)
                {
                    int n = Math.Min(c, tokens - t0);
                    var chunkOf = new LinearChunk(o, shape, delta, gateKind, s, h, kh, vh, tokens, t0, n, state, w);
                    if (n == 1)
                    {
                        chunkOf.Recurrent();
                    }
                    else
                    {
                        chunkOf.Chunked();
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(scratch);
        }
    }

    // One chunk of n tokens of a (sequence, head) from token t0, its scratch at w.
    private readonly ref struct LinearChunk
    {
        private readonly LinearOperands _o;
        private readonly int _heads, _keyHeads, _valueHeads, _dk, _dv, _gateKind, _s, _h, _kh, _vh, _tokens, _t0, _n;
        private readonly bool _delta, _norm;
        private readonly float _eps, _scale;
        private readonly float* _state, _w;

        public LinearChunk(in LinearOperands o, in LinearAttentionShape shape, bool delta, int gateKind, int s, int h, int kh, int vh, int tokens, int t0, int n, float* state,
            float* w)
        {
            (_o, _heads, _keyHeads, _valueHeads, _dk, _dv) = (o, shape.Heads, shape.KeyHeads, shape.ValueHeads, shape.KeyDim, shape.ValueDim);
            (_delta, _gateKind, _s, _h, _kh, _vh, _tokens, _t0, _n) = (delta, gateKind, s, h, kh, vh, tokens, t0, n);
            (_norm, _eps, _scale) = (shape.QueryKeyNorm == LinearQueryKeyNorm.L2, shape.NormEps, shape.Scale);
            _state = state;
            _w = w;
        }

        private float* QOf(int t) => _o.Q + (((long)_s * _tokens + t) * _keyHeads + _kh) * _dk;

        private float* KOf(int t) => _o.K + (((long)_s * _tokens + t) * _keyHeads + _kh) * _dk;

        private float* VOf(int t) => _o.V + (((long)_s * _tokens + t) * _valueHeads + _vh) * _dv;

        private float* YOf(int t) => _o.Y + (((long)_s * _tokens + t) * _heads + _h) * _dv;

        private float BetaOf(int t) => _o.Beta == null ? 1f : _o.Beta[((long)_s * _tokens + t) * _heads + _h];

        // The token's log-decay: the head's (gate kind 1), or key channel a's (2); 0 without a gate.
        private float GateOf(int t, int a) => _gateKind switch
        {
            1 => _o.Gate[((long)_s * _tokens + t) * _heads + _h],
            2 => _o.Gate[(((long)_s * _tokens + t) * _heads + _h) * _dk + a],
            _ => 0f,
        };

        // q (normalized, scaled) and k (normalized) of token t into qn, kn.
        private void Prepare(int t, float* qn, float* kn)
        {
            Normalized(QOf(t), qn, _dk, _norm, _eps, _scale);
            Normalized(KOf(t), kn, _dk, _norm, _eps, 1f);
        }

        // A token alone: decay, write, read.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Recurrent()
        {
            int dk = _dk, dv = _dv, t = _t0;
            float* qn = _w, kn = qn + dk, read = kn + dk, y = YOf(t);
            Prepare(t, qn, kn);
            float* v = VOf(t);
            float beta = BetaOf(t);
            new Span<float>(read, dv).Clear();
            for (int a = 0; a < dk; a++)
            {
                float* row = _state + (long)a * dv;
                float f = _gateKind == 0 ? 1f : MathF.Exp(GateOf(t, a));
                Scale(row, f, dv);
                if (_delta)
                {
                    Axpy(read, kn[a], row, dv);                         // read = Sᵀ k over the decayed S
                }
            }

            // delta: d = β (v − read); additive: d = β v.
            for (int b = 0; b < dv; b++)
            {
                read[b] = beta * (_delta ? v[b] - read[b] : v[b]);
            }

            new Span<float>(y, dv).Clear();
            for (int a = 0; a < dk; a++)
            {
                float* row = _state + (long)a * dv;
                Axpy(row, kn[a], read, dv);
                Axpy(y, qn[a], row, dv);
            }
        }

        // n tokens by the chunked form.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Chunked()
        {
            int dk = _dk, dv = _dv, n = _n;
            bool channels = _gateKind == 2;
            int g = channels ? dk : 1;
            float* qn = _w, kn = qn + n * dk, u = kn + n * dk, y0 = u + n * dv, a = y0 + n * dv, m = a + n * n, cum = m + n * n;
            for (int i = 0; i < n; i++)
            {
                Prepare(_t0 + i, qn + i * dk, kn + i * dk);
            }

            // Cumulative log-decays G [n, g].
            for (int x = 0; x < g; x++)
            {
                float sum = 0f;
                for (int i = 0; i < n; i++)
                {
                    sum += _gateKind == 0 ? 0f : GateOf(_t0 + i, x);
                    cum[i * g + x] = sum;
                }
            }

            // A (delta) and M, i over rows, j ≤ i (A strictly below the diagonal).
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j <= i; j++)
                {
                    float kk = 0f, qk = 0f;
                    if (channels)
                    {
                        for (int x = 0; x < dk; x++)
                        {
                            float e = MathF.Exp(cum[i * dk + x] - cum[j * dk + x]);
                            kk += kn[i * dk + x] * kn[j * dk + x] * e;
                            qk += qn[i * dk + x] * kn[j * dk + x] * e;
                        }
                    }
                    else
                    {
                        float e = MathF.Exp(cum[i] - cum[j]);
                        kk = Dot(kn + i * dk, kn + j * dk, dk) * e;
                        qk = Dot(qn + i * dk, kn + j * dk, dk) * e;
                    }

                    a[i * n + j] = j < i && _delta ? BetaOf(_t0 + i) * kk : 0f;
                    m[i * n + j] = qk;
                }
            }

            // u_i = β_i (v_i − S0ᵀ (e^G ⊙ k_i)) − Σ_{j<i} A_ij u_j (delta), β_i v_i (additive); y0_i = S0ᵀ (e^G ⊙ q_i).
            for (int i = 0; i < n; i++)
            {
                float* ui = u + i * dv, yi = y0 + i * dv, v = VOf(_t0 + i);
                float beta = BetaOf(_t0 + i);
                new Span<float>(ui, dv).Clear();
                new Span<float>(yi, dv).Clear();
                for (int x = 0; x < dk; x++)
                {
                    float e = MathF.Exp(cum[i * g + (channels ? x : 0)]);
                    float* row = _state + (long)x * dv;
                    if (_delta)
                    {
                        Axpy(ui, e * kn[i * dk + x], row, dv);
                    }

                    Axpy(yi, e * qn[i * dk + x], row, dv);
                }

                for (int b = 0; b < dv; b++)
                {
                    ui[b] = beta * (_delta ? v[b] - ui[b] : v[b]);
                }

                for (int j = 0; j < i; j++)
                {
                    float aij = a[i * n + j];
                    if (aij != 0f)
                    {
                        Axpy(ui, -aij, u + j * dv, dv);
                    }
                }

            }

            // y_i = y0_i + Σ_{j≤i} M_ij u_j.
            for (int i = 0; i < n; i++)
            {
                float* y = YOf(_t0 + i), yi = y0 + i * dv;
                for (int b = 0; b < dv; b++)
                {
                    y[b] = yi[b];
                }

                for (int j = 0; j <= i; j++)
                {
                    Axpy(y, m[i * n + j], u + j * dv, dv);
                }
            }

            // S_C = e^{G_C} ⊙ S0 + Σ_j (e^{G_C − G_j} ⊙ k_j) ⊗ u_j.
            for (int x = 0; x < dk; x++)
            {
                float* row = _state + (long)x * dv;
                int at = channels ? x : 0;
                float last = cum[(n - 1) * g + at];
                Scale(row, MathF.Exp(last), dv);
                for (int j = 0; j < n; j++)
                {
                    float f = MathF.Exp(last - cum[j * g + at]) * kn[j * dk + x];
                    Axpy(row, f, u + j * dv, dv);
                }
            }
        }
    }

    // `to` = x / (‖x‖ + ...) · scale: x divided by sqrt(Σ x² + eps) where `norm`, then times `scale`.
    private static void Normalized(float* x, float* to, int n, bool norm, float eps, float scale)
    {
        float f = scale;
        if (norm)
        {
            float sum = Dot(x, x, n);
            f = scale / MathF.Sqrt(sum + eps);
        }

        for (int i = 0; i < n; i++)
        {
            to[i] = x[i] * f;
        }
    }

    // y += a · x over n values (vectors, then a scalar tail).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Axpy(float* y, float a, float* x, int n)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            var va = new Vector<float>(a);
            for (; i + Vector<float>.Count <= n; i += Vector<float>.Count)
            {
                var vy = Unsafe.ReadUnaligned<Vector<float>>(y + i);
                var vx = Unsafe.ReadUnaligned<Vector<float>>(x + i);
                Unsafe.WriteUnaligned(y + i, Vector.FusedMultiplyAdd(va, vx, vy));
            }
        }

        for (; i < n; i++)
        {
            y[i] = MathF.FusedMultiplyAdd(a, x[i], y[i]);
        }
    }

    // x *= a over n values.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Scale(float* x, float a, int n)
    {
        if (a == 1f)
        {
            return;
        }

        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            var va = new Vector<float>(a);
            for (; i + Vector<float>.Count <= n; i += Vector<float>.Count)
            {
                Unsafe.WriteUnaligned(x + i, Unsafe.ReadUnaligned<Vector<float>>(x + i) * va);
            }
        }

        for (; i < n; i++)
        {
            x[i] *= a;
        }
    }

    // Σ a_i b_i over n values (vector lanes, then a scalar tail, the lanes summed in order).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Dot(float* a, float* b, int n)
    {
        int i = 0;
        float sum = 0f;
        if (Vector.IsHardwareAccelerated && n >= Vector<float>.Count)
        {
            var acc = Vector<float>.Zero;
            for (; i + Vector<float>.Count <= n; i += Vector<float>.Count)
            {
                acc = Vector.FusedMultiplyAdd(Unsafe.ReadUnaligned<Vector<float>>(a + i), Unsafe.ReadUnaligned<Vector<float>>(b + i), acc);
            }

            for (int l = 0; l < Vector<float>.Count; l++)
            {
                sum += acc[l];
            }
        }

        for (; i < n; i++)
        {
            sum = MathF.FusedMultiplyAdd(a[i], b[i], sum);
        }

        return sum;
    }

    // ------------------------------------------------------------------ the chunk length, measured

    // The chunk lengths measured for a prompt (1: the recurrence, token by token).
    private static readonly int[] LinearChunks = [1, 16, 32, 64, 128];

    // The chunk length kept for this shape and prompt length's class (the machine's record), else measured now on scratch
    // operands of the shape (the call's own are not touched) and kept.
    private static int MeasuredLinearChunk(in LinearAttentionShape shape, bool delta, int gateKind, int tokens)
    {
        int tokensClass = (int)Math.Min(BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, tokens)), 1 << 16);
        string file = string.Create(System.Globalization.CultureInfo.InvariantCulture,
            $"linear attention {(delta ? "delta" : "additive")}/{gateKind} h{shape.Heads} k{shape.KeyDim} v{shape.ValueDim} t{tokensClass} {ComputeResources.CpuVectors} t{ComputeResources.MaxCpuThreads}");
        string variant = "c" + CpuCode.Of(typeof(LinearUnits)) + "/" + string.Join('.', LinearChunks);
        if (CpuChoices.TryGet(file, variant, out var kept) && int.TryParse(kept, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out int known)
            && Array.IndexOf(LinearChunks, known) >= 0)
        {
            return known;
        }

        if (!CpuTuning.Autotune || CpuTuning.Held)
        {
            return 64;
        }

        // Scratch operands of the shape at the class's length (one sequence; random values, decays in (-1, 0)).
        int n = Math.Min(tokensClass, 4096);
        var candidates = new LinearChunkCandidates(shape, delta, gateKind, n);
        try
        {
            bool settled = false;
            var times = CpuChoices.RoundTimes(ref candidates, candidates.Count, ref settled);
            int best = candidates.Length(CpuChoices.Pick(ref candidates, times));
            CpuChoices.Keep(file, variant, best.ToString(System.Globalization.CultureInfo.InvariantCulture));
            ProductRoutes.Chose("cpu", file, string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"chunk {best} ({string.Join(", ", Enumerable.Range(0, candidates.Count).Select(i => $"{candidates.Length(i)}: {times[i]:0.###} ms"))})"));
            return best;
        }
        finally
        {
            candidates.Free();
        }
    }

    // The chunk lengths as CpuChoices times them: each a whole call over scratch operands (the state reset each run).
    private struct LinearChunkCandidates : CpuChoices.ICandidates
    {
        private readonly LinearAttentionShape _shape;
        private readonly bool _delta;
        private readonly int _gateKind, _tokens;
        private readonly float[] _q, _k, _v, _gate, _beta, _state, _y;
        private readonly int[] _lengths;

        public LinearChunkCandidates(LinearAttentionShape shape, bool delta, int gateKind, int tokens)
        {
            (_shape, _delta, _gateKind, _tokens) = (shape, delta, gateKind, tokens);
            _lengths = [.. LinearChunks.Where(c => c == 1 || c <= tokens)];
            var random = new Random(17);
            float[] Values(long count, float lo, float hi) => [.. Enumerable.Range(0, (int)count).Select(_ => lo + (hi - lo) * random.NextSingle())];
            _q = Values((long)tokens * shape.KeyHeads * shape.KeyDim, -1, 1);
            _k = Values((long)tokens * shape.KeyHeads * shape.KeyDim, -1, 1);
            _v = Values((long)tokens * shape.ValueHeads * shape.ValueDim, -1, 1);
            _gate = Values((long)tokens * shape.Heads * (gateKind == 2 ? shape.KeyDim : 1), -0.5f, -0.01f);
            _beta = Values((long)tokens * shape.Heads, 0, 1);
            _state = new float[(long)shape.Heads * shape.KeyDim * shape.ValueDim];
            _y = new float[(long)tokens * shape.Heads * shape.ValueDim];
        }

        public readonly int Count => _lengths.Length;

        public readonly int Length(int index) => _lengths[index];

        public readonly void Run(int index)
        {
            Array.Clear(_state);
            fixed (float* pq = _q, pk = _k, pv = _v, pg = _gate, pb = _beta, ps = _state, py = _y)
            {
                var body = new LinearUnits(new LinearOperands(pq, pk, pv, _gateKind == 0 ? null : pg, pb, ps, py), _shape, _delta, _gateKind, _tokens, _lengths[index], null);
                CpuRanges.Run(_shape.Heads, 1, _shape.Heads, ComputeResources.MaxCpuThreads, ref body);
            }
        }

        public readonly void Free()
        {
        }
    }

    // ------------------------------------------------------------------ the short causal convolution with its carry

    public override void CausalConvKernel(Storage x, Storage weight, Storage? bias, Storage carry, Storage y, int sequences, int tokens, int channels, int width,
        ConvActivation activation, int[]? starts)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        fixed (float* px = D(x), pw = D(weight), pb = bias is null ? null : D(bias), pc = D(carry), py = V(y))
        {
            var body = new CausalConvRows(px, pw, pb, pc, py, tokens, channels, width, activation, starts);
            CpuRanges.Run(sequences, 1, sequences, ComputeResources.MaxCpuThreads, ref body);
        }
    }

    // A sequence a unit: its tokens in order, each channel's window of the carry then x.
    private readonly struct CausalConvRows(float* x, float* weight, float* bias, float* carry, float* y, int tokens, int channels, int width, ConvActivation activation,
        int[]? starts) : IRangeBody
    {
        public void Run(int first, int last, CpuWorker worker)
        {
            int keep = width - 1;
            for (int s = first; s < last; s++)
            {
                int start = starts is null ? 0 : Math.Clamp(starts[s], 0, tokens);
                float* xs = x + (long)s * tokens * channels, ys = y + (long)s * tokens * channels, cs = carry + (long)s * keep * channels;
                new Span<float>(ys, start * channels).Clear();
                for (int t = start; t < tokens; t++)
                {
                    for (int c = 0; c < channels; c++)
                    {
                        float sum = bias == null ? 0f : bias[c];
                        for (int j = 0; j < width; j++)
                        {
                            // Window position j: token t + j − keep of the sequence (counted from its start), before it the carry.
                            int at = t - start + j - keep;
                            float value = at >= 0 ? xs[(long)(start + at) * channels + c] : cs[(long)(keep + at) * channels + c];
                            sum = MathF.FusedMultiplyAdd(weight[(long)c * width + j], value, sum);
                        }

                        ys[(long)t * channels + c] = Activate(sum, activation);
                    }
                }

                // The carry: the last `keep` inputs of carry then x.
                int fed = tokens - start;
                if (keep > 0 && fed > 0)
                {
                    var buffer = ArrayPool<float>.Shared.Rent(keep * channels);
                    try
                    {
                        for (int r = 0; r < keep; r++)
                        {
                            int at = fed - keep + r;                         // index into x's fed tokens; below 0: the carry
                            for (int c = 0; c < channels; c++)
                            {
                                buffer[r * channels + c] = at >= 0 ? xs[(long)(start + at) * channels + c] : cs[(long)(keep + at) * channels + c];
                            }
                        }

                        new Span<float>(buffer, 0, keep * channels).CopyTo(new Span<float>(cs, keep * channels));
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(buffer);
                    }
                }
            }
        }
    }

    private static float Activate(float v, ConvActivation activation) => activation switch
    {
        ConvActivation.Relu => MathF.Max(v, 0f),
        ConvActivation.Sigmoid => 1f / (1f + MathF.Exp(-v)),
        ConvActivation.Tanh => MathF.Tanh(v),
        ConvActivation.Gelu => 0.5f * v * (1f + MathF.Tanh(0.7978845608f * (v + 0.044715f * v * v * v))),
        ConvActivation.Silu => v / (1f + MathF.Exp(-v)),
        _ => v,
    };
}
