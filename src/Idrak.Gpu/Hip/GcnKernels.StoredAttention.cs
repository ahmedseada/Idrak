// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Hip;

// Attention over a key/value cache kept in a stored type's blocks (a type with an encoder): attention_decode_f32's and
// attention_tiled_r{R}_f32's own texts (GcnKernels.Attention.cs, .AttentionTiled.cs), their two reads of the cache replaced
// by the type's program. The sums keep their order, so the results are those kernels' over the cache expanded to float32,
// bit for bit. A key's row is decoded along the head for a tile of 256 keys, every lane at the same position (L values a
// step, the block's scales once a block); a value's element by its own lane (one value at a time, what follows from the
// lane's place in the block worked out once, before the loop over the keys).
internal static partial class GcnKernels
{
    /// <summary>The name of the attention kernels over a stored cache.</summary>
    internal const string StoredAttentionKernel = "stored_attention";

    /// <summary>The programs an attention over stored blocks reads with: keys several values at a time (<see cref="StoredForm.WholeBlocks"/>), values one.</summary>
    internal sealed record StoredAttention(BlockProgram Keys, BlockProgram Values, bool Unaligned, bool WholeBlocks = false);

    /// <summary>Attention over a stored cache, a query row (and a split of its keys) a block: attention_decode_f32's arguments, `words` after the scale, the programs' tables after the counters.</summary>
    internal static GcnKernelSource StoredAttentionRows(StoredAttention stored) => AttentionRows(StoredAttentionKernel, AttentionCache.Stored, spans: false, stored: stored);

    /// <summary>Attention over a stored cache, <paramref name="rows"/> query rows of a head a block sharing each key and value: attention_tiled_r{R}_f32's arguments with the same additions.</summary>
    internal static GcnKernelSource StoredAttentionTiled(int rows, StoredAttention stored) => AttentionTiled(rows, stored);

    // The two reads of a stored cache.
    private sealed class StoredAttentionReader
    {
        private readonly RowWriter _w;
        private readonly StoredAttention _stored;
        private readonly GcnBlockEmitter _values;
        private readonly string _keyTables, _lastDim, _stop;

        public StoredAttentionReader(RowWriter w, StoredAttention stored, string keyTables, string valueTables, string dim)
        {
            (_w, _stored, _keyTables, _lastDim, _stop) = (w, stored, keyTables, w.S(), w.S());
            _values = new GcnBlockEmitter(w, valueTables, stored.Values.Tables, stored.Unaligned);
            _values.Begin();
            w.L($"s_sub_u32 {_lastDim}, {dim}, 1");
            w.L($"s_add_u32 {_stop}, {dim}, {stored.Keys.Lanes - 1}");
            w.L($"s_and_b32 {_stop}, {_stop}, {-stored.Keys.Lanes}               ; the head in whole steps");
        }

        /// <summary>Where dimension <paramref name="dimension"/> (a vector register; the last one past the head) lies in a cached row: its block's byte, its place in the block.</summary>
        public (string Bytes, string Index) ValueAt(string dimension)
        {
            string within = _w.V();
            _w.L($"v_min_u32_e32 {within}, {_lastDim}, {dimension}");
            return BlockOf(_w, within, _stored.Values);
        }

        /// <summary>
        /// Each query row's dot product (its values in LDS from <paramref name="queryLds"/>, 1,024 bytes a row, zeros past the head)
        /// with this thread's key <paramref name="firstKey"/> + tid, those past the tile's <paramref name="count"/> with its last one.
        /// </summary>
        public void Scores(string keys, string rowBytes, string firstKey, string count, int queryLds, string[] dots)
        {
            string last = _w.S(), key = _w.V(), offset = _w.V(), query = _w.V();
            _w.L($"s_sub_u32 {last}, {count}, 1");
            _w.L($"v_min_u32_e32 {key}, {last}, {_w.Tid}");
            _w.L($"v_add_u32_e32 {key}, {firstKey}, {key}");
            _w.L($"v_mul_lo_u32 {offset}, {key}, {rowBytes}");
            _w.L($"v_mov_b32_e32 {query}, 0x{queryLds:x}");
            foreach (string dot in dots)
            {
                _w.L($"v_mov_b32_e32 {dot}, 0");
            }

            int lanes = _stored.Keys.Lanes, together = Math.Min(4, lanes) == 4 ? 4 : 1;
            var held = new int[dots.Length];
            StoredWalk(_w, _stored.Keys, _stored.Unaligned, _stored.WholeBlocks, _keyTables, keys, offset, "0", _stop, new((e, value) =>
            {
                for (int r = 0; r < dots.Length; r++)
                {
                    _w.L($"v_fma_f32 {dots[r]}, %v{held[r] + e % together}, {value}, {dots[r]}");
                }
            })
            {
                Before = e =>
                {
                    for (int r = 0; r < dots.Length && e % together == 0; r++)
                    {
                        held[r] = _w.Range(together);
                        string target = together == 4 ? StoredText($"%v[{held[r]}:{held[r] + 3}]") : StoredText($"%v{held[r]}");
                        _w.L($"ds_read_b{32 * together} {target}, {query}{AttentionOffset(1024 * r + 4 * e)}");
                    }
                },
                Next = () => _w.L($"v_add_u32_e32 {query}, {4 * lanes}, {query}"),
            });
        }

        /// <summary>
        /// Each query row's weighted values added in key order: this thread's element at <paramref name="at"/> of row after row,
        /// <paramref name="j"/> from 0 to <paramref name="count"/>, four rows a step up to <paramref name="count4"/>, their weights in LDS from
        /// <paramref name="weightAt"/> (1,024 bytes a query row).
        /// </summary>
        public void Values(string label, string values, string at, string index, string rowBytes, string weightAt, string j, string count, string count4, string[] sums)
        {
            var program = _stored.Values;
            string[] rows = [_w.V(), _w.V(), _w.V(), _w.V()];
            string one = _w.V();
            GcnBlockNode Value(string row)
            {
                _values.Place = new(values, row, index, MostIndex: MostIndex(program));
                return program.EmitValues(_values, program.EmitBlock(_values))[0];
            }

            GcnBlockNode[] four = Array.ConvertAll(rows, Value);
            var last = Value(one);
            _values.Write(GcnBlockEmitter.ReadPerIndex([.. four, last]));
            _w.Label(label);
            _w.L($"s_cmp_ge_u32 {j}, {count4}");
            _w.L($"s_cbranch_scc1 {label}_tail");
            _w.L($"v_mov_b32_e32 {rows[0]}, {at}");
            for (int e = 1; e < 4; e++)
            {
                _w.L($"v_add_u32_e32 {rows[e]}, {rowBytes}, {rows[e - 1]}");
            }

            _w.L($"v_add_u32_e32 {at}, {rowBytes}, {rows[3]}");
            var weights = new int[sums.Length];
            for (int r = 0; r < sums.Length; r++)
            {
                weights[r] = _w.Range(4);
                _w.L($"ds_read_b128 %v[{weights[r]}:{weights[r] + 3}], {weightAt}{AttentionOffset(1024 * r)}");
            }

            _values.Write(four, (e, value) =>
            {
                for (int r = 0; r < sums.Length; r++)
                {
                    _w.L($"v_fma_f32 {sums[r]}, %v{weights[r] + e}, {value}, {sums[r]}");
                }
            });
            _w.L($"v_add_u32_e32 {weightAt}, 16, {weightAt}");
            _w.L($"s_add_u32 {j}, {j}, 4");
            _w.L($"s_branch {label}");
            _w.Label(label + "_tail");
            _w.L($"s_cmp_ge_u32 {j}, {count}");
            _w.L($"s_cbranch_scc1 {label}_end");
            _w.L($"v_mov_b32_e32 {one}, {at}");
            for (int r = 0; r < sums.Length; r++)
            {
                weights[r] = _w.Range(1);
                _w.L($"ds_read_b32 %v{weights[r]}, {weightAt}{AttentionOffset(1024 * r)}");
            }

            _values.Write([last], (_, value) =>
            {
                for (int r = 0; r < sums.Length; r++)
                {
                    _w.L($"v_fma_f32 {sums[r]}, %v{weights[r]}, {value}, {sums[r]}");
                }
            });
            _w.L($"v_add_u32_e32 {at}, {rowBytes}, {at}");
            _w.L($"v_add_u32_e32 {weightAt}, 4, {weightAt}");
            _w.L($"s_add_u32 {j}, {j}, 1");
            _w.L($"s_branch {label}_tail");
            _w.Label(label + "_end");
        }
    }
}
