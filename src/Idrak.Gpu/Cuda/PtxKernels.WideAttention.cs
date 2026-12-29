// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// Attention over a key/value cache for heads of any width, made at run time from the block program of whatever the cache
// holds (float32, int8 with a scale a row, bfloat16, an app's own type). The kernels of the main module keep a head's
// dimensions in a warp's registers and shared memory, 256 of them at most (attention_decode_*) or 128 (attention_flash_*);
// here a lane holds a position and decodes 32 consecutive dimensions at a time, so a wider head is only more turns of a loop.
internal static partial class PtxKernels
{
    /// <summary>
    /// How the attention of wide heads is cut: the query rows a block serves together (each key and value decoded once for
    /// them), its warps (which share out a head's dimensions, 32 a turn), the dimensions whose sums the block keeps in shared
    /// memory (0: in its part of the partial results, for heads wider than the device's shared memory holds), whether rows
    /// start at their own sequence's start, whether the width is no multiple of 32, and the words a load of the query takes.
    /// </summary>
    internal readonly record struct WideAttentionShape(int Rows, int Warps, int SharedDim, bool Starts, bool Tail, int QueryWidth)
    {
        /// <summary>The bytes of shared memory a block uses: a tile of values a warp, the scores and weights of 32 positions a row, the sums.</summary>
        public int SharedBytes => Warps * WideTileBytes + Rows * (Warps + 1) * 128 + Rows * SharedDim * 4 + 16;
    }

    // 32 positions of 32 dimensions.
    private const int WideTileBytes = 32 * 32 * 4;

    /// <summary>
    /// y[row] = Σ softmax(scale · q[row] · keyᵀ) · value over each row's positions of its head's cache, of any head width.
    /// Grid: x = heads · ⌈rows a head / <c>Rows</c>⌉ groups of rows, y = the blocks that share out a group's positions; each
    /// adds its positions 32 at a time (scores, a running maximum and softmax sum, then the weighted values in ascending
    /// order), writes (maximum, sum, weighted values) for its share, and the last of a group to finish (counted in
    /// <c>counters</c>) merges them. The position is read on the device, so a recorded launch stays valid as the cache fills.
    /// </summary>
    internal static string WideAttention(in StoredSource source, in WideAttentionShape shape)
    {
        int rows = shape.Rows, warps = shape.Warps, sharedDim = shape.SharedDim, width = shape.QueryWidth, whole = source.Whole;
        bool sums = sharedDim > 0, tail = shape.Tail;
        const int Lanes = 32;
        int scoresAt = warps * WideTileBytes, weightsAt = scoresAt + rows * warps * 128, sumsAt = weightsAt + rows * 128, flagAt = sumsAt + rows * sharedDim * 4;
        var code = new PtxBlockCode(source.Format, source.Scales) { Widest = source.Width };
        var s = new StringBuilder();
        void Line(string line) => s.Append("    ").AppendLine(line);
        string I() => code.Int32();
        string[] Each(Func<string> register) => [.. Enumerable.Range(0, rows).Select(_ => register())];

        string lane = I(), warp = I(), tid = I(), group = I(), split = I(), splits = I(), head = I(), first = I(), keyRow = I(), units = I(), position = I(), lastSlot = I();
        string low = I(), high = I(), t = I(), t2 = I(), perHead = I(), rowIndex = I(), step = I(), root = I();
        string queries = code.Int64(), rowBytes = code.Int64(), starts = code.Int64(), d = code.Int64(), partRow = code.Int64(), partBytes = code.Int64(), groupPart = code.Int64();
        string p = code.Truth(), p2 = code.Truth(), windowed = code.Truth(), capped = code.Truth(), f = code.Float32(), f2 = code.Float32(), temp = code.Float32();
        string[] valid = Each(code.Truth), ends = Each(I), begins = Each(I), most = Each(code.Float32), total = Each(code.Float32), score = Each(code.Float32), decay = Each(code.Float32);
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                mov.u32 {root}, wide_shared;
                mov.u32 {tid}, %tid.x;
                and.b32 {lane}, {tid}, 31;
                shr.u32 {warp}, {tid}, 5;
                mov.u32 {group}, %ctaid.x;
                mov.u32 {split}, %ctaid.y;
                mov.u32 {splits}, %nctaid.y;
                add.u32 {perHead}, %k_rph, {rows - 1};
                div.u32 {perHead}, {perHead}, {rows};
                div.u32 {head}, {group}, {perHead};
                mul.lo.u32 {first}, {head}, {perHead};
                sub.u32 {first}, {group}, {first};
                mul.lo.u32 {first}, {first}, {rows};
                mul.lo.u32 {keyRow}, {head}, %k_cap;
                add.u32 {units}, %k_dim, 31;
                shr.u32 {units}, {units}, 5;
                mul.wide.u32 {rowBytes}, %k_dim, 4;
                mad.lo.u32 {t}, {head}, %k_rph, {first};
                cvt.u64.u32 {queries}, {t};
                mul.lo.u64 {d}, {queries}, {rowBytes};
                add.u64 {queries}, %k_q, {d};
                add.u64 {d}, %k_y, {d};
                mov.u64 {starts}, {d};
                ld.global.f32 {f}, [%k_pos];
                cvt.rzi.u32.f32 {position}, {f};
                sub.u32 {lastSlot}, %k_cap, 1;
                setp.gt.f32 {capped}, %k_softcap, {Zero};
                mov.u32 {low}, 0x7fffffff;
                mov.u32 {high}, 0;
            """);
        string outputs = starts;                                           // the block's first row of y
        if (shape.Starts)
        {
            starts = code.Int64();
            s.AppendLine($"""
                    div.u32 {t}, {head}, %k_hpr;
                    mul.lo.u32 {t}, {t}, %k_steps;
                    mul.wide.u32 {starts}, {t}, 4;
                    add.u64 {starts}, {starts}, %k_starts;
                """);
        }

        // Each row's positions: up to its own step's, from its window's (and its sequence's) start; none past the head's rows.
        for (int r = 0; r < rows; r++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 {rowIndex}, {first}, {r};
                    setp.lt.u32 {valid[r]}, {rowIndex}, %k_rph;
                    rem.u32 {step}, {rowIndex}, %k_steps;
                    add.u32 {t}, {position}, {step};
                    min.u32 {t}, {t}, {lastSlot};
                    add.u32 {ends[r]}, {t}, 1;
                {WindowStartPtx(begins[r], ends[r], "%k_window", windowed)}
                """);
            if (shape.Starts)
            {
                s.AppendLine($"""
                        mul.wide.u32 {d}, {step}, 4;
                        add.u64 {d}, {d}, {starts};
                        ld.global.f32 {f}, [{d}];
                        cvt.rzi.u32.f32 {t}, {f};
                        max.u32 {begins[r]}, {begins[r]}, {t};
                    """);
            }

            s.AppendLine($"""
                    selp.b32 {ends[r]}, {ends[r]}, 0, {valid[r]};
                    selp.b32 {begins[r]}, {begins[r]}, 0x7fffffff, {valid[r]};
                    min.u32 {low}, {low}, {begins[r]};
                    max.u32 {high}, {high}, {ends[r]};
                    mov.f32 {most[r]}, {NegInf};
                    mov.f32 {total[r]}, {Zero};
                """);
        }

        // This block's share: whole groups of 32 positions, at least `minchunk`.
        string chunk = I(), at = I(), stop = I(), lastRead = I();
        s.AppendLine($"""
                sub.s32 {t}, {high}, {low};
                max.s32 {t}, {t}, 0;
                add.u32 {t}, {t}, {splits};
                sub.u32 {t}, {t}, 1;
                div.u32 {chunk}, {t}, {splits};
                max.u32 {chunk}, {chunk}, %k_minchunk;
                add.u32 {chunk}, {chunk}, 31;
                and.b32 {chunk}, {chunk}, -32;
                mad.lo.u32 {at}, {split}, {chunk}, {low};
                add.u32 {stop}, {at}, {chunk};
                min.s32 {stop}, {stop}, {high};
                sub.s32 {lastRead}, {stop}, 1;
                add.u32 {t}, %k_dim, 2;
                mul.wide.u32 {partBytes}, {t}, 4;
                mul.lo.u32 {t}, {group}, {splits};
                mul.lo.u32 {t}, {t}, {rows};
                cvt.u64.u32 {groupPart}, {t};
                mul.lo.u64 {groupPart}, {groupPart}, {partBytes};
                add.u64 {groupPart}, {groupPart}, %k_part;
                mul.lo.u32 {t}, {split}, {rows};
                cvt.u64.u32 {partRow}, {t};
                mul.lo.u64 {partRow}, {partRow}, {partBytes};
                add.u64 {partRow}, {partRow}, {groupPart};
            """);

        // The turns of a warp over the dimensions: `unit` = warp, warp + warps, …, its first dimension in `column`, and whether
        // this lane's own dimension of it is one of the head's.
        string unit = I(), column = I(), own = I(), mine = code.Truth();
        void Units(string label, Action body)
        {
            s.AppendLine($"""
                    mov.u32 {unit}, {warp};
                {label}:
                    setp.ge.u32 {p}, {unit}, {units};
                    @{p} bra.uni {label}_END;
                    shl.b32 {column}, {unit}, 5;
                    add.u32 {own}, {column}, {lane};
                    setp.lt.u32 {mine}, {own}, %k_dim;
                """);
            body();
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 {unit}, {unit}, {warps};
                    bra.uni {label};
                {label}_END:
                """);
        }

        // The sum of this lane's dimension for row r: in shared memory, or in the block's own part of the partial results.
        string sumAt = I(), sumFar = code.Int64();
        string sumSpace = sums ? "shared" : "global";
        void SumPlace()
        {
            if (sums)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    shl.b32 {sumAt}, {own}, 2;\n    add.u32 {sumAt}, {sumAt}, {root};");
                return;
            }

            s.AppendLine($"    mul.wide.u32 {sumFar}, {own}, 4;\n    add.u64 {sumFar}, {sumFar}, {partRow};");
        }

        void NextSum()
        {
            if (!sums)
            {
                s.AppendLine($"    add.u64 {sumFar}, {sumFar}, {partBytes};");
            }
        }

        string Sum(int r) => sums ? string.Create(CultureInfo.InvariantCulture, $"[{sumAt}+{sumsAt + r * sharedDim * 4}]") : $"[{sumFar}+8]";

        Units("CLEAR", () =>
        {
            SumPlace();
            for (int r = 0; r < rows; r++)
            {
                Line($"@{mine} st.{sumSpace}.f32 {Sum(r)}, {Zero};");
                NextSum();
            }
        });

        string stored = I(), inside = code.Truth(), done = code.Truth(), shared = I();
        s.AppendLine($"""
            CHUNK:
                setp.ge.s32 {done}, {at}, {stop};
                @{done} bra.uni CHUNKS_END;
                add.u32 {t2}, {at}, {lane};
                setp.lt.s32 {inside}, {t2}, {stop};
                min.s32 {stored}, {t2}, {lastRead};
                add.u32 {stored}, {stored}, {keyRow};
            """);
        string keys = StoredRow(s, code, source, stored, "%k_keys", "%k_kscales"), keyScale = code.ScaleRow;
        string values = StoredRow(s, code, source, stored, "%k_values", "%k_vscales"), valueScale = code.ScaleRow;
        for (int r = 0; r < rows; r++)
        {
            Line($"mov.f32 {score[r]}, {Zero};");
        }

        // Scores: a lane's 32 key values against the same 32 of each row's query.
        code.ScaleRow = keyScale;
        Units("SCORE", () =>
        {
            string[] key = code.Unit(s, Lanes, keys, column, "%k_dim", whole);
            string[] from = Each(code.Int64);
            var guards = new string[Lanes / width];
            for (int g = 0; tail && g < guards.Length; g++)
            {
                guards[g] = code.Truth();
                s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 {t}, {column}, {g * width};\n    setp.lt.u32 {guards[g]}, {t}, %k_dim;");
            }

            s.AppendLine($"    mul.wide.u32 {from[0]}, {column}, 4;\n    add.u64 {from[0]}, {from[0]}, {queries};");
            for (int r = 1; r < rows; r++)
            {
                Line($"add.u64 {from[r]}, {from[r - 1]}, {rowBytes};");
            }

            // Four dimensions of every row in turn: the rows' sums do not wait for one another.
            for (int g = 0; g < Lanes; g += 4)
            {
                for (int r = 0; r < rows; r++)
                {
                    string[] query = [code.Float32(), code.Float32(), code.Float32(), code.Float32()];
                    for (int i = 0; i < 4; i += width)
                    {
                        string guard = "";
                        if (tail)
                        {
                            guard = $"@{guards[(g + i) / width]} ";
                            for (int j = i; j < i + width; j++)
                            {
                                Line($"mov.f32 {query[j]}, {Zero};");
                            }
                        }

                        Line(width == 1 ? string.Create(CultureInfo.InvariantCulture, $"{guard}ld.global.f32 {query[i]}, [{from[r]}+{4 * (g + i)}];")
                            : string.Create(CultureInfo.InvariantCulture, $"{guard}ld.global.v{width}.f32 {{{string.Join(", ", query.AsSpan(i, width).ToArray())}}}, [{from[r]}+{4 * (g + i)}];"));
                    }

                    for (int i = 0; i < 4; i++)
                    {
                        Line($"fma.rn.f32 {score[r]}, {query[i]}, {key[g + i]}, {score[r]};");
                    }
                }
            }
        });

        // The warps' shares of each score, added in order by all of them.
        s.AppendLine(CultureInfo.InvariantCulture, $"    shl.b32 {shared}, {tid}, 2;\n    add.u32 {shared}, {shared}, {root};");
        for (int r = 0; r < rows; r++)
        {
            Line(string.Create(CultureInfo.InvariantCulture, $"st.shared.f32 [{shared}+{scoresAt + r * warps * 128}], {score[r]};"));
        }

        s.AppendLine(CultureInfo.InvariantCulture, $"    bar.sync 0;\n    shl.b32 {shared}, {lane}, 2;\n    add.u32 {shared}, {shared}, {root};\n    setp.eq.u32 {p2}, {warp}, 0;");
        for (int r = 0; r < rows; r++)
        {
            Line(string.Create(CultureInfo.InvariantCulture, $"ld.shared.f32 {score[r]}, [{shared}+{scoresAt + r * warps * 128}];"));
            for (int w = 1; w < warps; w++)
            {
                Line(string.Create(CultureInfo.InvariantCulture, $"ld.shared.f32 {f}, [{shared}+{scoresAt + (r * warps + w) * 128}];"));
                Line($"add.f32 {score[r]}, {score[r]}, {f};");
            }

            s.AppendLine($"""
                    mul.f32 {score[r]}, {score[r]}, %k_scale;
                {SoftcapPtx(score[r], "%k_softcap", capped, temp)}
                    setp.lt.and.u32 {p}, {t2}, {ends[r]}, {inside};
                    setp.ge.and.u32 {p}, {t2}, {begins[r]}, {p};
                    selp.f32 {score[r]}, {score[r]}, {NegInf}, {p};
                    mov.f32 {f}, {score[r]};
                """);
            foreach (int offset in new[] { 16, 8, 4, 2, 1 })
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    shfl.sync.bfly.b32 {f2}, {f}, {offset}, 31, 0xffffffff;\n    max.f32 {f}, {f}, {f2};");
            }

            s.AppendLine($"""
                    max.f32 {f}, {f}, {most[r]};
                    setp.eq.f32 {p}, {f}, {NegInf};
                    selp.f32 {temp}, {Zero}, {f}, {p};
                    sub.f32 {decay[r]}, {most[r]}, {temp};
                    mul.f32 {decay[r]}, {decay[r]}, {Log2E};
                    ex2.approx.ftz.f32 {decay[r]}, {decay[r]};
                    mov.f32 {most[r]}, {f};
                    sub.f32 {score[r]}, {score[r]}, {temp};
                    mul.f32 {score[r]}, {score[r]}, {Log2E};
                    ex2.approx.ftz.f32 {score[r]}, {score[r]};
                    mov.f32 {f}, {score[r]};
                """);
            foreach (int offset in new[] { 16, 8, 4, 2, 1 })
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    shfl.sync.bfly.b32 {f2}, {f}, {offset}, 31, 0xffffffff;\n    add.f32 {f}, {f}, {f2};");
            }

            Line($"fma.rn.f32 {total[r]}, {total[r]}, {decay[r]}, {f};");
            Line(string.Create(CultureInfo.InvariantCulture, $"@{p2} st.shared.f32 [{shared}+{weightsAt + r * 128}], {score[r]};"));
        }

        Line("bar.sync 0;");

        // Values: each warp turns its tile of 32 positions by 32 dimensions over in shared memory, a lane then taking one
        // dimension of every position, and adds them by their weights in order.
        code.ScaleRow = valueScale;
        string tile = I(), mineAt = I();
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                mad.lo.u32 {tile}, {warp}, {WideTileBytes}, {root};
                mad.lo.u32 {mineAt}, {lane}, 4, {tile};
                mad.lo.u32 {tile}, {lane}, 128, {tile};
            """);
        Units("ADD", () =>
        {
            string[] value = code.Unit(s, Lanes, values, column, "%k_dim", whole);
            Line("bar.warp.sync 0xffffffff;");
            for (int i = 0; i < Lanes; i += 4)
            {
                Line(string.Create(CultureInfo.InvariantCulture, $"st.shared.v4.f32 [{tile}+{4 * i}], {{{string.Join(", ", value.AsSpan(i, 4).ToArray())}}};"));
            }

            Line("bar.warp.sync 0xffffffff;");
            var turned = new string[Lanes];
            for (int i = 0; i < Lanes; i++)
            {
                turned[i] = code.Float32();
                Line(string.Create(CultureInfo.InvariantCulture, $"ld.shared.f32 {turned[i]}, [{mineAt}+{128 * i}];"));
            }

            SumPlace();
            string[] sum = Each(code.Float32);
            for (int r = 0; r < rows; r++)
            {
                s.AppendLine($"""
                        mov.f32 {sum[r]}, {Zero};
                        @{mine} ld.{sumSpace}.f32 {sum[r]}, {Sum(r)};
                        mul.f32 {sum[r]}, {sum[r]}, {decay[r]};
                    """);
                NextSum();
            }

            for (int g = 0; g < Lanes; g += 4)
            {
                for (int r = 0; r < rows; r++)
                {
                    string[] weight = [code.Float32(), code.Float32(), code.Float32(), code.Float32()];
                    Line(string.Create(CultureInfo.InvariantCulture, $"ld.shared.v4.f32 {{{string.Join(", ", weight)}}}, [{root}+{weightsAt + r * 128 + 4 * g}];"));
                    for (int i = 0; i < 4; i++)
                    {
                        Line($"fma.rn.f32 {sum[r]}, {weight[i]}, {turned[g + i]}, {sum[r]};");
                    }
                }
            }

            SumPlace();
            for (int r = 0; r < rows; r++)
            {
                Line($"@{mine} st.{sumSpace}.f32 {Sum(r)}, {sum[r]};");
                NextSum();
            }
        });
        s.AppendLine($"""
                bar.sync 0;
                add.u32 {at}, {at}, 32;
                bra.uni CHUNK;
            CHUNKS_END:
                setp.gt.u32 {p}, {splits}, 1;
                @{p} bra.uni PARTS;
            """);

        // One block a group: the sums over the softmax's total are the outputs (zeros for a row that saw no position).
        string to = code.Int64();
        void Output(string[] scale)
        {
            SumPlace();
            s.AppendLine($"    mul.wide.u32 {to}, {own}, 4;\n    add.u64 {to}, {to}, {outputs};");
            for (int r = 0; r < rows; r++)
            {
                s.AppendLine($"""
                        and.pred {p2}, {mine}, {valid[r]};
                        mov.f32 {f}, {Zero};
                        @{p2} ld.{sumSpace}.f32 {f}, {Sum(r)};
                        mul.f32 {f}, {f}, {scale[r]};
                        @{p2} st.global.f32 [{to}], {f};
                        add.u64 {to}, {to}, {rowBytes};
                    """);
                NextSum();
            }
        }

        void Reciprocal(string value) => s.AppendLine($"    setp.eq.f32 {p}, {value}, {Zero};\n    rcp.rn.f32 {value}, {value};\n    selp.f32 {value}, {Zero}, {value}, {p};");
        for (int r = 0; r < rows; r++)
        {
            Reciprocal(total[r]);
        }

        Units("ALONE", () => Output(total));
        s.AppendLine($"""
                ret;
            PARTS:
                setp.eq.u32 {p2}, {tid}, 0;
                mov.u64 {d}, {partRow};
            """);
        for (int r = 0; r < rows; r++)
        {
            Line($"@{p2} st.global.f32 [{d}], {most[r]};");
            Line($"@{p2} st.global.f32 [{d}+4], {total[r]};");
            Line($"add.u64 {d}, {d}, {partBytes};");
        }

        if (sums)
        {
            Units("SHARE", () =>
            {
                SumPlace();
                s.AppendLine($"    mul.wide.u32 {to}, {own}, 4;\n    add.u64 {to}, {to}, {partRow};");
                for (int r = 0; r < rows; r++)
                {
                    Line($"@{mine} ld.shared.f32 {f}, {Sum(r)};");
                    Line($"@{mine} st.global.f32 [{to}+8], {f};");
                    Line($"add.u64 {to}, {to}, {partBytes};");
                }
            });
        }

        // The last block of the group to finish merges what they all wrote; the counter is left at zero for the next launch.
        string number = I(), allSplits = code.Int64(), from = code.Int64(), weightOf = code.Float32(), largest = code.Float32(), all = code.Float32();
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                membar.gl;
                bar.sync 0;
                mul.wide.u32 {d}, {group}, 4;
                add.u64 {d}, {d}, %k_counters;
                setp.eq.u32 {p2}, {tid}, 0;
                mov.u32 {t}, 0;
                @{p2} atom.global.add.u32 {t}, [{d}], 1;
                sub.u32 {t2}, {splits}, 1;
                setp.eq.u32 {p}, {t}, {t2};
                selp.b32 {t}, 1, 0, {p};
                @{p2} st.shared.u32 [{root}+{flagAt}], {t};
                bar.sync 0;
                ld.shared.u32 {t}, [{root}+{flagAt}];
                setp.eq.u32 {p}, {t}, 0;
                @{p} bra.uni FINISHED;
                membar.gl;
                @{p2} st.global.u32 [{d}], 0;
                mul.wide.u32 {allSplits}, {rows}, 1;
                mul.lo.u64 {allSplits}, {allSplits}, {partBytes};
            """);
        string rowPart = code.Int64(), rowOut = code.Int64();
        Line($"mov.u64 {rowPart}, {groupPart};");
        Line($"mov.u64 {rowOut}, {outputs};");
        for (int r = 0; r < rows; r++)
        {
            string tag = r.ToString(CultureInfo.InvariantCulture);

            // `body` for each split's partial result of this row, its address in `from`.
            void Splits(string label, Action body)
            {
                s.AppendLine($"    mov.u32 {number}, 0;\n    mov.u64 {from}, {rowPart};\n{label}{tag}:");
                body();
                s.AppendLine($"""
                        add.u64 {from}, {from}, {allSplits};
                        add.u32 {number}, {number}, 1;
                        setp.lt.u32 {p}, {number}, {splits};
                        @{p} bra.uni {label}{tag};
                    """);
            }

            void Weight() => s.AppendLine($"""
                    ld.global.cg.f32 {weightOf}, [{from}];
                    sub.f32 {weightOf}, {weightOf}, {largest};
                    mul.f32 {weightOf}, {weightOf}, {Log2E};
                    ex2.approx.ftz.f32 {weightOf}, {weightOf};
                """);
            s.AppendLine($"    @!{valid[r]} bra.uni FINISHED;\n    mov.f32 {largest}, {NegInf};\n    mov.f32 {all}, {Zero};");
            Splits("MOST", () => s.AppendLine($"    ld.global.cg.f32 {f}, [{from}];\n    max.f32 {largest}, {largest}, {f};"));
            s.AppendLine($"    setp.eq.f32 {p}, {largest}, {NegInf};\n    selp.f32 {largest}, {Zero}, {largest}, {p};");
            Splits("TOTAL", () =>
            {
                Weight();
                s.AppendLine($"    ld.global.cg.f32 {f}, [{from}+4];\n    fma.rn.f32 {all}, {f}, {weightOf}, {all};");
            });
            Reciprocal(all);
            Units("MERGE" + tag, () =>
            {
                string place = code.Int64();
                s.AppendLine($"    mov.f32 {f2}, {Zero};\n    mul.wide.u32 {to}, {own}, 4;");
                Splits("PIECE", () =>
                {
                    Weight();
                    s.AppendLine($"""
                            mov.f32 {f}, {Zero};
                            add.u64 {place}, {from}, {to};
                            @{mine} ld.global.cg.f32 {f}, [{place}+8];
                            fma.rn.f32 {f2}, {f}, {weightOf}, {f2};
                        """);
                });
                s.AppendLine($"    mul.f32 {f2}, {f2}, {all};\n    add.u64 {to}, {to}, {rowOut};\n    @{mine} st.global.f32 [{to}], {f2};");
            });
            Line($"add.u64 {rowPart}, {rowPart}, {partBytes};");
            Line($"add.u64 {rowOut}, {rowOut}, {rowBytes};");
        }

        s.AppendLine("FINISHED:");
        return StoredModule(code, WideAttentionParameters, Lanes * warps, string.Create(CultureInfo.InvariantCulture, $"    .shared .align 16 .b8 wide_shared[{shape.SharedBytes}];\n"), s);
    }

    // The same for every cache: scales only an int8 cache has (its rows' own), starts only rows of different lengths.
    private static readonly (string Type, string Name)[] WideAttentionParameters =
    [
        ("ptr", "q"), ("ptr", "keys"), ("ptr", "values"), ("ptr", "kscales"), ("ptr", "vscales"), ("ptr", "pos"), ("ptr", "y"), ("ptr", "part"), ("ptr", "counters"), ("ptr", "starts"),
        ("u64", "rowbytes"), ("u32", "blockrows"), ("u32", "scalecolumns"), ("u32", "rph"), ("u32", "steps"), ("u32", "cap"), ("u32", "dim"), ("f32", "scale"),
        ("u32", "minchunk"), ("u32", "window"), ("f32", "softcap"), ("u32", "hpr"),
    ];
}
