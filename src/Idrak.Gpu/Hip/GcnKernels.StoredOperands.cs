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
        internal string Load(string word, string shift, string address, string index, string pointer)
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

            t.Append(F($"global_load_dword {word}, {address}, {pointer}\n"));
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
        ["add_rowvec_f32", "bias_gelu_f32", "rms_norm_affine_f32", "layernorm_fused_f32", "layernorm_train_f32", "layernorm_bwd_f32"];

    /// <summary>Places in <see cref="StoredOperandNames"/>.</summary>
    internal const int StoredAddRow = 0, StoredBiasGelu = 1, StoredRmsNormAffine = 2, StoredLayerNorm = 3, StoredLayerNormTrain = 4, StoredLayerNormBackward = 5;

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
            _ => throw new ArgumentOutOfRangeException(nameof(which), which, "not a stored operand's kernel"),
        };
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
