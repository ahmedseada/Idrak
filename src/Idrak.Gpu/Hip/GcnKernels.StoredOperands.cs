// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Hip;

// HIP's kernels over operands kept as stored in a per-element type (plan A3, as CUDA's PtxKernels.StoredOperands): a type
// HipTypePlan reads as one value a block of 1, 2 or 4 bytes with no scale or minimum (bfloat16, float16, the float8 types
// through their table, the 8-, 16- and 32-bit integers). Each kernel is made by its float32 kernel's own generator (the
// same name, arguments, blocks and sums), the stored operand's word load replaced by its element read (ElementRead): the
// word holding the element loaded, its bits taken out (v_bfe), made float32 in registers where the kernel uses them
// (an integer's conversion, float16's, a float with float32's exponent by a shift, a code through its table in the type's
// table buffer, the code offset added), never staged wider. A table type's kernels take the table buffer as one more
// pointer, after the float32 kernel's. A type of blocks (scales, minimums, codebooks of several values) is not read so:
// its operations go to the host, as on CUDA.
internal static partial class GcnKernels
{
    /// <summary>
    /// How a stored operand's element reads: its <paramref name="Bytes"/> (1, 2 or 4), its code's first bit in them
    /// (<paramref name="Bit"/>) and <paramref name="Bits"/>, how the code becomes a number (<paramref name="Read"/>), what is
    /// added to it (<paramref name="Add"/>: the code offset; 0 for a table, which holds it) and its table's first float in
    /// the type's table buffer (<paramref name="TableAt"/>).
    /// </summary>
    internal sealed record ElementRead(int Bytes, int Bit, int Bits, HipRead Read, float Add, int TableAt)
    {
        /// <summary>Whether a code reads through the type's table (the kernel then takes the table buffer).</summary>
        public bool Table => Read == HipRead.Table;

        /// <summary>
        /// <paramref name="plan"/>'s element read, or null where its type is not one value a block of 1, 2 or 4 bytes with
        /// no factor, its code a single field within the block, read by a kernel.
        /// </summary>
        internal static ElementRead? Of(HipTypePlan plan)
        {
            ArgumentNullException.ThrowIfNull(plan);
            if (!plan.Readable || plan.UnitValues != 1 || plan.UnitBytes is not (1 or 2 or 4) || plan.Scales.Length > 0 || plan.Mins.Length > 0 || plan.Periodic
                || plan.Code.Width != 1 || plan.Fields.Length == 0 || plan.Fields[0] is not [var field] || field.Radix != 0 || field.Low != 0)
            {
                return null;
            }

            int bit = 8 * field.Byte + field.Shift;
            if (field.Bits is < 1 or > 32 || bit + field.Bits > 8 * plan.UnitBytes || plan.Code.Read == HipRead.Table && plan.Code.TableAt < 0)
            {
                return null;
            }

            return new ElementRead(plan.UnitBytes, bit, field.Bits, plan.Code.Read, plan.Code.Read == HipRead.Table ? 0f : plan.Code.Add, plan.Code.TableAt);
        }

        /// <summary>
        /// The lines that load element <paramref name="index"/> (a vector register) of <paramref name="pointer"/>'s buffer:
        /// the word holding it into <paramref name="word"/>, its first bit there into <paramref name="shift"/> (an element
        /// narrower than a word), <paramref name="address"/> a temporary (read by the load as it issues).
        /// </summary>
        internal string Load(string word, string shift, string address, string index, string pointer) =>
            Address(shift, address, index) + F($"global_load_dword {word}, {address}, {pointer}\n");

        /// <summary>
        /// <see cref="Load"/>'s lines before its load: the byte address of the word holding element <paramref name="index"/>
        /// into <paramref name="address"/> (which may be <paramref name="index"/>), the element's first bit there into
        /// <paramref name="shift"/>; for a load issued apart (under a mask, the address made under the whole EXEC).
        /// </summary>
        internal string Address(string shift, string address, string index)
        {
            var t = new StringBuilder();
            if (Bytes == 4)
            {
                t.Append(F($"v_lshlrev_b32_e32 {address}, 2, {index}             ; the element's word\n"));
            }
            else
            {
                t.Append(Bytes == 2 ? F($"v_lshlrev_b32_e32 {address}, 1, {index}\n") : F($"v_mov_b32_e32 {address}, {index}\n"));
                t.Append(F($"v_and_b32_e32 {shift}, 3, {address}\n"));
                t.Append(F($"v_lshlrev_b32_e32 {shift}, 3, {shift}              ; the element's first bit in its word\n"));
                if (Bit != 0)
                {
                    t.Append(F($"v_add_u32_e32 {shift}, {Bit}, {shift}\n"));
                }

                t.Append(F($"v_and_b32_e32 {address}, -4, {address}             ; the word holding it\n"));
            }

            return t.ToString();
        }

        /// <summary>
        /// The lines that make the word <see cref="Load"/> loaded float32 in place in <paramref name="word"/> (its code's
        /// bits taken out, read as the type reads them), <paramref name="shift"/> Load's and then a temporary;
        /// <paramref name="tables"/> the table buffer's pointer for a table type.
        /// </summary>
        internal string Make(string word, string shift, string? tables)
        {
            var t = new StringBuilder();
            string extract = Read == HipRead.Signed ? "v_bfe_i32" : "v_bfe_u32";
            if (Bytes < 4)
            {
                t.Append(F($"{extract} {word}, {word}, {shift}, {Bits}         ; the element's code\n"));
            }
            else if (Bit != 0 || Bits < 32)
            {
                t.Append(F($"{extract} {word}, {word}, {Bit}, {Bits}\n"));
            }

            switch (Read)
            {
                case HipRead.Unsigned:
                    t.Append(F($"v_cvt_f32_u32_e32 {word}, {word}\n"));
                    break;
                case HipRead.Signed:
                    t.Append(F($"v_cvt_f32_i32_e32 {word}, {word}\n"));
                    break;
                case HipRead.Half:
                    t.Append(F($"v_cvt_f32_f16_e32 {word}, {word}\n"));
                    break;
                case HipRead.High:
                    t.Append(F($"v_lshlrev_b32_e32 {word}, {32 - Bits}, {word}      ; float32's high bits\n"));
                    break;
                case HipRead.Table:
                    ArgumentNullException.ThrowIfNull(tables);
                    t.Append(F($"v_lshlrev_b32_e32 {shift}, 2, {word}\n"));
                    if (TableAt != 0)
                    {
                        t.Append(F($"v_add_u32_e32 {shift}, 0x{4 * TableAt:x}, {shift}   ; the type's table in its buffer\n"));
                    }

                    t.Append(F($"global_load_dword {word}, {shift}, {tables}          ; the code's number\n"));
                    break;
            }

            if (Add != 0f && Read != HipRead.Table)
            {
                t.Append(F($"v_add_f32_e32 {word}, 0x{BitConverter.SingleToUInt32Bits(Add):x}, {word}   ; the code offset\n"));
            }

            return t.ToString();
        }

        private static string F(FormattableString text) => text.ToString(CultureInfo.InvariantCulture);
    }

    /// <summary>The kernels over stored operands a per-element type's module holds, in order (<see cref="StoredOperandKernel"/>'s <c>which</c>).</summary>
    internal static readonly string[] StoredOperandNames =
    [
        "add_rowvec_f32", "bias_gelu_f32", "rms_norm_affine_f32", "layernorm_fused_f32", "layernorm_train_f32", "layernorm_bwd_f32", "matmul_stored_f32",
        "conv_dw_f32", "conv_dw_bwd_input_f32", "conv_fwd_tile_f32", "conv_bwd_input_tile_f32", "conv_fwd_f32", "conv_bwd_input_f32", "group_scale_shift_f32",
        "gru_cell_f32", "lstm_step_f32", "gru_step_f32", "lstm_seq_f32", "gru_seq_f32",
        "add_rms_norm_affine_f32", "rms_norm_rope_f32", "rms_norm_rope2_f32", "norm_rope_heads_f32", "norm_rope_heads_h", "norm_rope_heads_sb", "norm_rope_heads_s8",
        "permute_f32", "norm_rope_heads_s8g",
    ];

    /// <summary>Places in <see cref="StoredOperandNames"/>.</summary>
    internal const int StoredAddRow = 0, StoredBiasGelu = 1, StoredRmsNormAffine = 2, StoredLayerNorm = 3, StoredLayerNormTrain = 4, StoredLayerNormBackward = 5,
        StoredMatMul = 6, StoredDepthwise = 7, StoredDepthwiseInput = 8, StoredGroupScaleShift = 13, StoredGruCell = 14, StoredLstmStep = 15, StoredGruStep = 16,
        StoredLstmSequence = 17, StoredGruSequence = 18, StoredAddRmsNormAffine = 19, StoredRmsNormRope = 20, StoredRmsNormRopePair = 21, StoredPermute = 26;

    /// <summary>The place in <see cref="StoredOperandNames"/> of the norm_rope_heads kernel <paramref name="kernel"/> (its cache's form) over stored gains.</summary>
    internal static int StoredNormRopeHeads(string kernel) => kernel switch
    {
        "norm_rope_heads_h" => 23,
        "norm_rope_heads_sb" => 24,
        "norm_rope_heads_s8" => 25,
        "norm_rope_heads_s8g" => 27,
        _ => 22,
    };

    /// <summary>
    /// The flags' bit of a GRU step or sequence kernel over stored weights whose candidate bias is read through the
    /// weights' type too (else as float32's words): past the sequence kernels' SequenceReverse.
    /// </summary>
    internal const int StoredHiddenBiasFlag = 512;

    /// <summary>The place in <see cref="StoredOperandNames"/> of an implicit product over stored filters: the forward pass's or the input gradient's, on 16 × 16 or 64 × 64 tiles.</summary>
    internal static int StoredImplicit(bool input, bool blocked) => 9 + (input ? 1 : 0) + (blocked ? 2 : 0);

    /// <summary>The flags' bit of a convolution whose bias is read through the filters' type (else as float32's words): past the activation's bits, CUDA's.</summary>
    internal const int StoredBiasFlag = 256;

    /// <summary>The flags' bits of group_scale_shift_f32's scale and shift read through the type (else as float32's words), CUDA's StoredFirst and StoredSecond.</summary>
    internal const int StoredScaleFlag = 8, StoredShiftFlag = 16;

    /// <summary>Threads of a <c>matmul_stored_f32</c> block (a thread an output, grid-stride).</summary>
    internal const int StoredMatMulBlock = 256;

    /// <summary>The element read of float32's own words (tests: the stored product's kernel over float32 values, its bits the stored one's over its values).</summary>
    internal static ElementRead Float32Words { get; } = new(4, 0, 32, HipRead.Float32, 0f, -1);

    /// <summary>
    /// The kernel <paramref name="which"/> of <see cref="StoredOperandNames"/> for operands read by <paramref name="read"/>:
    /// the float32 kernel's generator with its stored operand's read (a bias, a gain, gamma and beta: both read so), the
    /// table buffer after its pointers for a table type.
    /// </summary>
    internal static GcnKernelSource StoredOperandKernel(ElementRead read, int which)
    {
        ArgumentNullException.ThrowIfNull(read);
        return which switch
        {
            StoredAddRow => Kernel("add_rowvec_f32", RowVectorShape(["a", "v", "c"], read), AddRowBody, read),
            StoredBiasGelu => Kernel("bias_gelu_f32", RowVectorShape(["x", "bias", "y"], read), BiasGeluBody, read),
            StoredRmsNormAffine => RmsNorm(affine: true, read),
            StoredLayerNorm => LayerNorm(train: false, read),
            StoredLayerNormTrain => LayerNorm(train: true, read),
            StoredLayerNormBackward => LayerNormBackward(read),
            StoredMatMul => MatMulStored(read),
            StoredDepthwise => DepthwiseConvolution(read),
            StoredDepthwiseInput => DepthwiseInput(read),
            9 or 10 or 11 or 12 => ConvProduct(which % 2 == 0 ? ConvPass.Input : ConvPass.Forward, blocked: which >= 11, read),
            StoredGroupScaleShift => GroupScaleShift(read),
            StoredGruCell => GruCellKernel(read),
            StoredLstmStep => LstmStepKernel(read),
            StoredGruStep => GruStepKernel(read),
            StoredLstmSequence => LstmSequenceKernel(read),
            StoredGruSequence => GruSequenceKernel(read),
            StoredAddRmsNormAffine => AddRmsNormAffine(read),
            StoredRmsNormRope => NormRope(NormRopeForm.Single, AttentionCache.Float32, read),
            StoredRmsNormRopePair => NormRope(NormRopeForm.Pair, AttentionCache.Float32, read),
            22 => NormRope(NormRopeForm.Heads, AttentionCache.Float32, read),
            23 => NormRope(NormRopeForm.Heads, AttentionCache.Half16, read),
            24 => NormRope(NormRopeForm.Heads, AttentionCache.Brain16, read),
            25 => NormRope(NormRopeForm.Heads, AttentionCache.Codes8, read),
            27 => NormRope(NormRopeForm.Heads, AttentionCache.Codes8Groups, read),
            StoredPermute => ShapePermute(read),
            _ => throw new ArgumentOutOfRangeException(nameof(which), which, "not a stored operand's kernel"),
        };
    }

    // c[q, i, j] = Σ_p a[q, i, p] · B(q, p, j) over a B kept as stored, B [k, n] or (flags' bit 0) Bᵀ [n, k] a matrix (a
    // recurrent layer's weights, CUDA's matmul_stored_f32): a thread an output, grid-stride, its sum over the depth's terms
    // in order from 0, one fused multiply-add a term, each B value made float32 by its element read where the term uses it.
    // Arguments: a, b, c (the table buffer, a table type's), m, n, k, flags, outputs (batch · m · n).
    private static GcnKernelSource MatMulStored(ElementRead read)
    {
        var w = new ProductWriter("matmul_stored_f32");
        int at = read.Table ? 32 : 24;
        GcnArgument[] arguments =
        [
            GcnArgument.Buffer(0, "a"), GcnArgument.Buffer(8, "b"), GcnArgument.Buffer(16, "c"), .. read.Table ? [GcnArgument.Buffer(24, "tables")] : Array.Empty<GcnArgument>(),
            GcnArgument.Value(at, 4, "m"), GcnArgument.Value(at + 4, 4, "n"), GcnArgument.Value(at + 8, 4, "k"), GcnArgument.Value(at + 12, 4, "flags"),
            GcnArgument.Value(at + 16, 4, "outputs"),
        ];
        w.Head(arguments, StoredMatMulBlock, dispatch: true);
        string a = w.Pointer("a"), b = w.Pointer("b"), c = w.Pointer("c"), m = w.Scalar("m"), n = w.Scalar("n"), k = w.Scalar("k");
        string flags = w.Scalar("flags"), outputs = w.Scalar("outputs"), tables = read.Table ? w.Pointer("tables") : "";
        string index = w.GridIndex();
        string rn = w.Reciprocal(n), rm = w.Reciprocal(m);

        // B's step a term (n, or 1 for Bᵀ), its column's multiplier (1, or k for Bᵀ), a matrix's elements (k · n).
        string step = w.S(), column = w.S(), matrix = w.S(), transposed = w.S();
        w.L($"s_and_b32 {transposed}, {flags}, 1");
        w.L($"s_cmp_lg_u32 {transposed}, 0");
        w.L($"s_cselect_b32 {step}, 1, {n}");
        w.L($"s_cselect_b32 {column}, {k}, 1");
        w.L($"s_mul_i32 {matrix}, {k}, {n}");
        w.GridLoop(outputs, index, () =>
        {
            var (row, col) = w.DivMod(index, n, rn);
            var (q, _) = w.DivMod(row, m, rm);
            string aAt = w.V(), bAt = w.V(), t = w.V(), sum = w.V(), av = w.V(), bv = w.V(), shift = w.V(), address = w.V(), p = w.S();
            string loop = w.NewLabel(), end = w.NewLabel();
            w.L($"v_mul_lo_u32 {aAt}, {row}, {k}");
            w.L($"v_lshlrev_b32_e32 {aAt}, 2, {aAt}");
            w.L($"v_mul_lo_u32 {bAt}, {q}, {matrix}");
            w.L($"v_mul_lo_u32 {t}, {col}, {column}");
            w.L($"v_add_u32_e32 {bAt}, {bAt}, {t}");
            w.L($"v_mov_b32_e32 {sum}, 0");
            w.L($"s_mov_b32 {p}, 0");
            w.Label(loop);
            w.L($"s_cmp_ge_u32 {p}, {k}");
            w.L($"s_cbranch_scc1 {end}");
            w.L($"global_load_dword {av}, {aAt}, {a}");
            w.Block(read.Load(bv, shift, address, bAt, b) + read.Make(bv, shift, tables));
            w.L($"v_fma_f32 {sum}, {av}, {bv}, {sum}");
            w.L($"v_add_u32_e32 {aAt}, 4, {aAt}");
            w.L($"v_add_u32_e32 {bAt}, {step}, {bAt}");
            w.L($"s_add_u32 {p}, {p}, 1");
            w.L($"s_branch {loop}");
            w.Label(end);
            w.L($"v_lshlrev_b32_e32 {t}, 2, {index}");
            w.L($"global_store_dword {t}, {sum}, {c}");
        });
        return w.Source();
    }

    // A convolution's bias of filter `filter` into `bias` (0 without one: the flags' bit 0): read through the filters' type
    // where the flags' StoredBiasFlag is set, else as float32's word; its load under `mask` where one is given, the rest
    // under the whole EXEC (the branches on the flags uniform). `at` and `shift` temporaries.
    private static void ConvBias(PointwiseWriter w, ElementRead read, string label, string flags, string filter, string bias, string at, string shift, string pointer,
        string? tables, string? mask)
    {
        CvLines(w, $"""
            v_mov_b32_e32 {bias}, 0
            s_bitcmp1_b32 {flags}, 0
            s_cbranch_scc0 {label}_none
            s_bitcmp1_b32 {flags}, {System.Numerics.BitOperations.Log2((uint)StoredBiasFlag)}
            s_cbranch_scc1 {label}_typed
            v_lshlrev_b32_e32 {at}, 2, {filter}
            """);
        MaskedLine(w, label + "_word", mask, TrainingText($"global_load_dword {bias}, {at}, {pointer}"));
        CvLines(w, $"""
            s_branch {label}_none
            {label}_typed:
            """);
        Each(w, read.Address(shift, at, filter));
        MaskedLine(w, label + "_code", mask, TrainingText($"global_load_dword {bias}, {at}, {pointer}"));
        Each(w, read.Make(bias, shift, tables));
        CvLines(w, $"{label}_none:");
    }

    // A convolution's activation code from its flags: the bits past bit 0, below StoredBiasFlag's.
    private static void ConvActivationCode(PointwiseWriter w, string code, string flags) => CvLines(w, $"""
        s_and_b32 {code}, {flags}, {StoredBiasFlag - 1}
        s_lshr_b32 {code}, {code}, 1
        """);

    // `line` for the lanes of `mask` (every lane where it is null).
    private static void MaskedLine(PointwiseWriter w, string label, string? mask, string line)
    {
        if (mask is null)
        {
            w.I(line);
            return;
        }

        CvMasked(w, label, mask, () => w.I(line));
    }

    // Each line of `text` written by the element-wise writer.
    private static void Each(PointwiseWriter w, string text)
    {
        foreach (string line in text.Split('\n', StringSplitOptions.RemoveEmptyEntries))
        {
            w.I(line.Trim());
        }
    }

    // A row-vector kernel's shape over `buffers` (the row vector second), the table buffer after them for a table type.
    private static PointwiseShape RowVectorShape(string[] buffers, ElementRead read) =>
        new(read.Table ? [.. buffers, "tables"] : buffers, ["cols"], [0], 2, RowVector: true);
}
