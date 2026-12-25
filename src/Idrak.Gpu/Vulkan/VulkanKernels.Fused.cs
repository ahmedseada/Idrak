// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// Fused decoding kernels (Backend.FusedKernels): the attention layer's norms, rotary positions and head layout (or cache
// writes) in one row pass.
internal static partial class VulkanKernels
{
    /// <summary>Largest head size of <c>norm_rope_heads</c> (its row is staged in workgroup memory).</summary>
    public const int NormRopeMaxCols = AttentionMaxDim;

    // The attention layer's projections in the layouts attention reads (Backend.NormRopeHeads): rows1 query rows of q,
    // then rows2 key rows of k and rows2 value rows of v (row = (b · steps + s) · heads + h, heads = kvHeads for keys
    // and values). A workgroup per row: the row is staged in workgroup memory, query and key rows RMS-normalized with
    // their gain when flags bit 0 (as rms_norm_rope: x · inv · (gain + offset)) and turned by the rotary tables (pairs
    // p < half, as rope; half 0: none); values copied. Queries go to yq [batch, heads, steps, cols]; keys and values to
    // yk / yv [batch, kvHeads, capacity, stride] at row offset + s (offset = position[0] when flags bit 2, else 0).
    //
    // Workgroup memory: row[j] is written by invocation j % width while loading (the reduction's barriers follow), then
    // each element by one invocation while normalizing and turning (pairs (i, j) by the invocation of p, the rest by
    // the invocation of their index), read for the stores after a barrier; a barrier ends the row.
    internal static readonly VulkanKernelSpec NormRopeHeadsKernel = new("norm_rope_heads", () => NormRopeHeads("norm_rope_heads"));

    // The specs of this file, in the order the catalog lists them (VulkanKernels.All).
    private static VulkanKernelSpec[] FusedKernels() => [NormRopeHeadsKernel];

    /// <summary>
    /// <c>norm_rope_heads</c> (see FusedKernels): its gains float32 words (<paramref name="reader"/> null: the catalog's
    /// kernel), or both kept as the reader's type of one value a unit, each value read where the norm uses it. With
    /// <paramref name="halfCache"/> (norm_rope_heads_h) its keys and values go into a float16 cache (VulkanKernels.Half.cs):
    /// stride is the cache row's words (cols / 2), each word the row's values 2w and 2w + 1 rounded to float16 by the
    /// invocation of w. With <paramref name="storedRows"/> (norm_rope_heads_sb, norm_rope_heads_s8: VulkanKernels.Stored.cs)
    /// they go into a cache of stored rows, each row rounded once as KeyValueLayouts.RoundRows rounds it (kv_write_sb's and
    /// kv_write_s8's rounding): bfloat16 rows of cols / 2 words, each word values 2w and 2w + 1 by the invocation of w; int8
    /// rows of 1 + cols / 4 words, the row's largest magnitude by the workgroup, its scale (that over 127) by invocation 0,
    /// each word four codes by the invocation of w.
    /// </summary>
    internal static SpirvKernel NormRopeHeads(string name, VulkanReader? reader = null, bool halfCache = false,
        Cuda.PtxKernels.StoredRead storedRows = Cuda.PtxKernels.StoredRead.None, Cuda.PtxKernels.CodeScales scales = default)
    {
        var k = new KernelBuilder(name, Block);
        var (q, key, value) = (k.Buffer("q"), k.Buffer("k"), k.Buffer("v"));
        var (gainQ, gainK) = (k.Buffer("gainQ"), k.Buffer("gainK"));
        var (cos, sin, positions, position) = (k.Buffer("cos"), k.Buffer("sin"), k.Buffer("positions"), k.Buffer("position"));
        var (yq, yk, yv) = (k.Buffer("yq"), k.Buffer("yk"), k.Buffer("yv"));
        var (rows1, rows2, heads, kvHeads, steps) = (k.PushInt("rows1"), k.PushInt("rows2"), k.PushInt("heads"), k.PushInt("kvHeads"), k.PushInt("steps"));
        var (cols, half, interleaved, flags) = (k.PushInt("cols"), k.PushInt("half"), k.PushInt("interleaved"), k.PushInt("flags"));
        var (capacity, stride) = (k.PushInt("capacity"), k.PushInt("stride"));
        var (epsQ, offsetQ, epsK, offsetK) = (k.PushFloat("epsQ"), k.PushFloat("offsetQ"), k.PushFloat("epsK"), k.PushFloat("offsetK"));
        var row = k.Shared("row", NormRopeMaxCols);
        var scratch = k.Shared("scratch", Block);
        var lane = k.LocalX;
        var (normed, cached) = ((flags & 1).Ne(0), (flags & 4).Ne(0));
        var pairs = interleaved.Ne(0);
        var read = GainRead.Of(k, reader);
        var start = k.Local(k.Int(0));
        k.If(cached, () => start.V = position[k.Int(0)].ToInt());
        EachRow(k, rows1 + 2 * rows2, at =>
        {
            var segment = k.Select(at < rows1, k.Int(0), k.Select(at < rows1 + rows2, k.Int(1), k.Int(2)));
            var r = at - k.Select(segment.Eq(0), k.Int(0), k.Select(segment.Eq(1), rows1, rows1 + rows2));
            var perStep = k.Select(segment.Eq(0), heads, kvHeads);
            var (h, t) = (r % perStep, r / perStep);
            var (s, b) = (t % steps, t / steps);
            var squares = k.Local(0f);
            k.For(lane, cols, Block, j =>
            {
                var x = k.Local(ScalarKind.Float);
                k.If(segment.Eq(0), () => x.V = q[r * cols + j], () => k.If(segment.Eq(1), () => x.V = key[r * cols + j], () => x.V = value[r * cols + j]));
                row[j] = x.V;
                squares.V = k.Fma(x.V, x.V, squares.V);
            });
            var total = k.ReduceSum(scratch, squares.V);                  // its barriers also order the row's stores
            var norm = normed & (segment < 2);
            var query = segment.Eq(0);
            var scale = k.Select(norm, 1f / k.Sqrt(total / cols.ToFloat() + k.Select(query, epsQ, epsK)), k.Float(1f));
            var shift = k.Select(query, offsetQ, offsetK);
            var turned = k.Select(segment < 2, half, k.Int(0));

            // (gain[j] + offset), or 1 without a norm.
            Val Gain(Val j)
            {
                var g = k.Local(1f);
                k.If(norm, () => k.If(query, () => g.V = read.Element(gainQ, j) + shift, () => g.V = read.Element(gainK, j) + shift));
                return g.V;
            }

            k.For(lane, turned, Block, p =>
            {
                var position = positions[s].ToInt();
                var i = k.Select(pairs, 2 * p, p);
                var j = k.Select(pairs, 2 * p + 1, p + half);
                var a = row[i] * scale * Gain(i);
                var c = row[j] * scale * Gain(j);
                var co = cos[position * half + p];
                var si = sin[position * half + p];
                row[i] = k.Fma(a, co, -(c * si));
                row[j] = k.Fma(c, co, a * si);
            });
            k.For(lane, cols - 2 * turned, Block, e =>
            {
                var j = 2 * turned + e;
                row[j] = row[j] * scale * Gain(j);
            });
            k.Barrier();
            k.If(query, () =>
            {
                var first = ((b * heads + h) * steps + s) * cols;
                k.For(lane, cols, Block, j => yq[first + j] = row[j]);
            }, () =>
            {
                var slot = (b * kvHeads + h) * capacity + start.V + s;
                var isKey = segment.Eq(1);
                var first = slot * stride;
                if (halfCache)
                {
                    k.For(lane, stride, Block, w =>
                    {
                        var word = k.PackHalves(row[2 * w], row[2 * w + 1]);
                        k.If(isKey, () => yk[first + w] = word, () => yv[first + w] = word);
                    });
                }
                else if (storedRows == Cuda.PtxKernels.StoredRead.Brain16)
                {
                    var words = cols / 2;
                    var at = slot * words;
                    k.For(lane, words, Block, w =>
                    {
                        var word = BrainBits(k, row[2 * w]) | BrainBits(k, row[2 * w + 1]) << 16;
                        k.If(isKey, () => yk[at + w] = word, () => yv[at + w] = word);
                    });
                }
                else if (storedRows == Cuda.PtxKernels.StoredRead.Codes8 && scales != Cuda.PtxKernels.CodeScales.Row)
                {
                    // A scale a group of G values (dim / G + dim / 4 words, the scales first): an invocation a group of the
                    // staged row, its largest magnitude, its scale, then its words of codes, as kv_write_s8's groups.
                    int g = scales.Group;
                    var groups = cols / g;
                    var words = groups + cols / 4;
                    var at = slot * words;
                    k.For(lane, groups, Block, gi =>
                    {
                        var largest = k.Local(0f);
                        for (int e = 0; e < g; e++)
                        {
                            largest.V = k.Max(largest.V, k.Abs(row[gi * g + e]));
                        }

                        var groupScale = DividedExactly(k, largest.V, k.Float(127f));
                        var zero = largest.V.Eq(k.Float(0f));
                        k.If(isKey, () => yk[at + gi] = groupScale, () => yv[at + gi] = groupScale);
                        for (int w = 0; w < g / 4; w++)
                        {
                            var packed = k.Local(k.UInt(0));
                            for (int u = 0; u < 4; u++)
                            {
                                var x = row[gi * g + 4 * w + u];
                                var magnitude = k.RoundEven(DividedExactly(k, k.Abs(x), groupScale));
                                var code = k.Min(magnitude, k.Float(127f)).ToInt();
                                var signed = k.Select(x < 0f, k.Int(0) - code, code);
                                var kept = k.Select(zero, k.Int(0), signed);
                                packed.V = packed.V | (kept.AsUInt() & 0xFF) << 8 * u;
                            }

                            int word = w;
                            k.If(isKey, () => yk[at + groups + gi * (g / 4) + word] = packed.V, () => yv[at + groups + gi * (g / 4) + word] = packed.V);
                        }
                    });
                }
                else if (storedRows == Cuda.PtxKernels.StoredRead.Codes8)
                {
                    var largest = k.Local(0f);
                    k.For(lane, cols, Block, j => largest.V = k.Max(largest.V, k.Abs(row[j])));
                    var top = k.ReduceMax(scratch, largest.V);
                    var rowScale = DividedExactly(k, top, k.Float(127f));
                    var zero = top.Eq(k.Float(0f));
                    var words = cols / 4 + 1;
                    var at = slot * words;
                    k.If(lane.Eq(0), () => k.If(isKey, () => yk[at] = rowScale, () => yv[at] = rowScale));
                    k.For(lane, cols / 4, Block, w =>
                    {
                        var packed = k.Local(k.UInt(0));
                        for (int u = 0; u < 4; u++)
                        {
                            var x = row[w * 4 + u];
                            var magnitude = k.RoundEven(DividedExactly(k, k.Abs(x), rowScale));
                            var code = k.Min(magnitude, k.Float(127f)).ToInt();
                            var signed = k.Select(x < 0f, k.Int(0) - code, code);
                            var kept = k.Select(zero, k.Int(0), signed);
                            packed.V = packed.V | (kept.AsUInt() & 0xFF) << 8 * u;
                        }

                        k.If(isKey, () => yk[at + 1 + w] = packed.V, () => yv[at + 1 + w] = packed.V);
                    });
                }
                else
                {
                    k.For(lane, cols, Block, j => k.If(isKey, () => yk[first + j] = row[j], () => yv[first + j] = row[j]));
                }
            });
            k.Barrier();                                                      // the row is read before the next one is staged
        });
        return k.Build();
    }

    /// <summary>
    /// <c>norm_rope_heads</c> with a team of <paramref name="team"/> invocations a head (consecutive lanes of one subgroup:
    /// a power of two no larger than the device's smallest subgroup), <paramref name="width"/> / team heads a workgroup:
    /// the same bindings, push constants and math as the workgroup a head, its rows one team each. Each lane sums the
    /// squares of the values j ≡ lane (mod team) in order, then the team's xor butterfly (KernelBuilder.TeamSum): a fixed
    /// order of its own (the workgroup a head sums over the workgroup's lanes, so the two lanes may differ in the last
    /// bit; the device measures which runs, VulkanBackend.Fused.cs). A team's row is staged in its own slice of workgroup
    /// memory and ordered by subgroup barriers: the workgroup's rows advance together (a uniform trip count), a team past
    /// the last row skipping the work between the barriers. The gains as <see cref="NormRopeHeads"/>'s. With
    /// <paramref name="halfCache"/> (norm_rope_heads_teams_h, float32 gains) its keys and values go into a float16 cache as
    /// norm_rope_heads_h writes them: stride is the cache row's words (cols / 2), each word the row's values 2w and 2w + 1
    /// rounded to float16 by the lane of w.
    /// </summary>
    internal static SpirvKernel NormRopeHeadsTeams(int width, int team, VulkanReader? reader = null, bool halfCache = false)
    {
        if (team <= 0 || (team & (team - 1)) != 0 || width % team != 0 || halfCache && reader is not null)
        {
            throw new ArgumentOutOfRangeException(nameof(team), team, $"A power of two dividing the width ({width}); a float16 cache's with float32 gains.");
        }

        int teams = width / team;
        string name = halfCache ? "norm_rope_heads_teams_h"
            : reader is null ? "norm_rope_heads_teams" : "norm_rope_heads_teams_" + reader.Description.KeyNumber.ToString("x8", System.Globalization.CultureInfo.InvariantCulture);
        var k = new KernelBuilder(name, width);
        var (q, key, value) = (k.Buffer("q"), k.Buffer("k"), k.Buffer("v"));
        var (gainQ, gainK) = (k.Buffer("gainQ"), k.Buffer("gainK"));
        var (cos, sin, positions, position) = (k.Buffer("cos"), k.Buffer("sin"), k.Buffer("positions"), k.Buffer("position"));
        var (yq, yk, yv) = (k.Buffer("yq"), k.Buffer("yk"), k.Buffer("yv"));
        var (rows1, rows2, heads, kvHeads, steps) = (k.PushInt("rows1"), k.PushInt("rows2"), k.PushInt("heads"), k.PushInt("kvHeads"), k.PushInt("steps"));
        var (cols, half, interleaved, flags) = (k.PushInt("cols"), k.PushInt("half"), k.PushInt("interleaved"), k.PushInt("flags"));
        var (capacity, stride) = (k.PushInt("capacity"), k.PushInt("stride"));
        var (epsQ, offsetQ, epsK, offsetK) = (k.PushFloat("epsQ"), k.PushFloat("offsetQ"), k.PushFloat("epsK"), k.PushFloat("offsetK"));
        var row = k.Shared("row", teams * NormRopeMaxCols);
        var lane = k.LocalX % team;
        var slot = k.LocalX / team;
        var first = slot * NormRopeMaxCols;                               // this team's row in workgroup memory
        var (normed, cached) = ((flags & 1).Ne(0), (flags & 4).Ne(0));
        var pairs = interleaved.Ne(0);
        var read = GainRead.Of(k, reader);
        var start = k.Local(k.Int(0));
        k.If(cached, () => start.V = position[k.Int(0)].ToInt());
        var all = rows1 + 2 * rows2;
        k.For(k.GroupX, (all + (teams - 1)) / teams, block =>
        {
            var at = block * teams + slot;
            var active = at < all;
            var segment = k.Select(at < rows1, k.Int(0), k.Select(at < rows1 + rows2, k.Int(1), k.Int(2)));
            var r = at - k.Select(segment.Eq(0), k.Int(0), k.Select(segment.Eq(1), rows1, rows1 + rows2));
            var perStep = k.Select(segment.Eq(0), heads, kvHeads);
            var (h, t) = (r % perStep, r / perStep);
            var (s, b) = (t % steps, t / steps);
            var norm = normed & (segment < 2);
            var query = segment.Eq(0);
            var shift = k.Select(query, offsetQ, offsetK);
            var turned = k.Select(segment < 2, half, k.Int(0));
            var scale = k.Local(1f);
            k.If(active, () =>
            {
                var squares = k.Local(0f);
                k.For(lane, cols, team, j =>
                {
                    var x = k.Local(ScalarKind.Float);
                    k.If(segment.Eq(0), () => x.V = q[r * cols + j], () => k.If(segment.Eq(1), () => x.V = key[r * cols + j], () => x.V = value[r * cols + j]));
                    row[first + j] = x.V;
                    squares.V = k.Fma(x.V, x.V, squares.V);
                });
                var total = k.TeamSum(squares.V, team);
                scale.V = k.Select(norm, 1f / k.Sqrt(total / cols.ToFloat() + k.Select(query, epsQ, epsK)), k.Float(1f));
            });
            k.SubgroupBarrier();                                          // the team's row staged

            // (gain[j] + offset), or 1 without a norm.
            Val Gain(Val j)
            {
                var g = k.Local(1f);
                k.If(norm, () => k.If(query, () => g.V = read.Element(gainQ, j) + shift, () => g.V = read.Element(gainK, j) + shift));
                return g.V;
            }

            k.If(active, () =>
            {
                k.For(lane, turned, team, p =>
                {
                    var position = positions[s].ToInt();
                    var i = k.Select(pairs, 2 * p, p);
                    var j = k.Select(pairs, 2 * p + 1, p + half);
                    var a = row[first + i] * scale.V * Gain(i);
                    var c = row[first + j] * scale.V * Gain(j);
                    var co = cos[position * half + p];
                    var si = sin[position * half + p];
                    row[first + i] = k.Fma(a, co, -(c * si));
                    row[first + j] = k.Fma(c, co, a * si);
                });
                k.For(lane, cols - 2 * turned, team, e =>
                {
                    var j = 2 * turned + e;
                    row[first + j] = row[first + j] * scale.V * Gain(j);
                });
            });
            k.SubgroupBarrier();                                          // the row normalized and turned
            k.If(active, () => k.If(query, () =>
            {
                var output = ((b * heads + h) * steps + s) * cols;
                k.For(lane, cols, team, j => yq[output + j] = row[first + j]);
            }, () =>
            {
                var output = ((b * kvHeads + h) * capacity + start.V + s) * stride;
                var isKey = segment.Eq(1);
                if (halfCache)
                {
                    k.For(lane, stride, team, w =>
                    {
                        var word = k.PackHalves(row[first + 2 * w], row[first + 2 * w + 1]);
                        k.If(isKey, () => yk[output + w] = word, () => yv[output + w] = word);
                    });
                }
                else
                {
                    k.For(lane, cols, team, j => k.If(isKey, () => yk[output + j] = row[first + j], () => yv[output + j] = row[first + j]));
                }
            }));
            k.SubgroupBarrier();                                          // the row read before the next one is staged
        }, k.GroupsX);
        return k.Build();
    }
}
