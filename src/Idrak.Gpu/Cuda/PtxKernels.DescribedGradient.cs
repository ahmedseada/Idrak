// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Cuda;

// The input's gradient through a weight kept as stored (Backend.StoredGradient): dx [m, k] += dy [m, n] · W, W n rows of k
// values of the plan's type, read as the stored lookup reads them (DescribedGather: a group of four lanes a pattern block,
// its bytes staged as stored, each lane's values decoded in registers through the plan), never a wider copy of W. A block
// of 64 threads takes pattern block %ctaid.x's columns of k and GradientDyRows rows of dy from %ctaid.y on; W's rows 16 a
// step: group g decodes row r0 + g's block into shared memory (zeros past n), dy's values of the step staged beside them,
// then each thread adds the step's terms into its 16 outputs (fma.rn, W's rows in order); the outputs added to dx at the
// end. Its own module (DescribedGradientModule), loaded the first time a gradient asks: nothing of it is made for a model
// that only runs.
internal static partial class PtxKernels
{
    /// <summary>Threads of a gradient block (16 groups of four lanes), W's rows a step (a group's each), dx's values a thread sums.</summary>
    internal const int GradientThreads = 64, GradientStep = 16, GradientOutputs = 16;

    /// <summary>Whether the gradient kernel reads plan <paramref name="p"/>: a pattern block of 16 to 512 values, a power of two.</summary>
    internal static bool GradientReads(DescribedPlan p) => p.PatternValues is >= 16 and <= 512 && (p.PatternValues & (p.PatternValues - 1)) == 0;

    /// <summary>Rows of dy a gradient block takes: its threads' outputs over a pattern block's columns.</summary>
    internal static int GradientDyRows(DescribedPlan p) => GradientOutputs * GradientThreads / p.PatternValues;

    // Where a gradient block's shared memory holds the tables (and a plane of digits' table), the groups' stages, the step's
    // decoded values [16][pattern] and dy's values [rows][16].
    private static (int Stages, int Values, int Scales, int Total) GradientLayout(DescribedPlan p)
    {
        int stages = DescribedTablesBytes(p) + (p.NarrowRadix is { } radix ? 8 * radix.Length : 0);
        int values = (stages + GradientStep * DescribedGatherStage(p) + 15) / 16 * 16;
        int scales = values + 4 * GradientStep * p.PatternValues;
        return (stages, values, scales, scales + 4 * GradientDyRows(p) * GradientStep);
    }

    /// <summary>Dynamic shared memory of the gradient kernel.</summary>
    internal static int GradientShared(DescribedPlan p) => GradientLayout(p).Total;

    internal static string DescribedGradientName(DescribedPlan p, int align, bool pairs) => DescribedModuleName(p, align, pairs) + "_gradient";

    /// <summary>
    /// The gradient module of a plan for rows of <paramref name="align"/>: the gradient kernel where it reads the plan and fits
    /// <paramref name="sharedLimit"/>; no kernel otherwise.
    /// </summary>
    internal static (DescribedKernel[] Kernels, string Source) DescribedGradientModule(PtxHeader header, DescribedPlan p, int align, bool pairs, int sharedLimit)
    {
        if (!GradientReads(p) || GradientShared(p) > sharedLimit)
        {
            return ([], "");
        }

        var sb = new StringBuilder($".version {header.Version("6.0")}\n.target {header.Target("sm_50")}\n.address_size 64\n");
        int words = DescribedModuleTables(sb, p);
        int start = sb.Length;
        DescribedGradient(sb, p, align, pairs, words);
        return ([Declared(sb, start, DescribedGradientName(p, align, pairs), DescribedRole.Gradient, 0, GradientShared(p))], sb.ToString());
    }

    private static void DescribedGradient(StringBuilder sb, DescribedPlan p, int align, bool pairs, int tableWords)
    {
        var e = new DescribedEmit();
        int stage = DescribedGatherStage(p), radixBytes = p.NarrowRadix is { } radix ? 8 * radix.Length : 0, pattern = p.PatternValues;
        int dyRows = GradientDyRows(p), log2 = System.Numerics.BitOperations.Log2((uint)pattern);
        var layout = GradientLayout(p);
        var (pointers, values) = DescribedParameters(e, ["p_w", "p_dy", "p_dx"], ["p_m", "p_n", "p_k", "p_rb"]);
        var (w, dy, dx) = (pointers[0], pointers[1], pointers[2]);
        var (m, n, k, rb) = (values[0], values[1], values[2], values[3]);
        string tid = e.B(), g = e.B(), t = e.B(), smem = e.B(), threads = e.B(), j = e.B(), m0 = e.B();
        e.L($"mov.u32 {tid}, %tid.x;");
        e.L($"mov.u32 {threads}, %ntid.x;");
        e.L($"shr.u32 {g}, {tid}, 2;");
        e.L($"and.b32 {t}, {tid}, 3;");
        e.L($"mov.u32 {smem}, described_smem;");
        DescribedTables(e, tid, smem, tableWords, threads);
        var (codeTable, factorTables) = DescribedTableBases(e, p, smem);
        string? radixTable = null;
        if (radixBytes > 0)
        {
            // A plane of digits' table (NarrowRadix) after the factors' tables, 16 bytes a thread at a time (coalesced).
            radixTable = e.B();
            e.L($"add.u32 {radixTable}, {smem}, {DescribedTablesBytes(p)};");
            string i0 = e.B(), past = e.P(), from0 = e.W(), to = e.B(), wide = e.W(), loop = e.Label("RADIX_TABLE"), loaded = e.Label("RADIX_TABLE_DONE");
            string[] v = [e.B(), e.B(), e.B(), e.B()];
            e.L($"mov.u32 {i0}, {tid};");
            e.Mark(loop);
            e.L($"setp.ge.u32 {past}, {i0}, {radixBytes / 16};");
            e.L($"@{past} bra {loaded};");
            e.L($"mov.u64 {from0}, described_radix;");
            e.L($"mul.wide.u32 {wide}, {i0}, 16;");
            e.L($"add.u64 {from0}, {from0}, {wide};");
            e.L($"ld.global.nc.v4.u32 {{{v[0]}, {v[1]}, {v[2]}, {v[3]}}}, [{from0}];");
            e.L($"shl.b32 {to}, {i0}, 4;");
            e.L($"add.u32 {to}, {to}, {radixTable};");
            e.L($"st.shared.v4.u32 [{to}], {{{v[0]}, {v[1]}, {v[2]}, {v[3]}}};");
            e.L($"add.u32 {i0}, {i0}, {threads};");
            e.L($"bra {loop};");
            e.Mark(loaded);
        }

        // This block's pattern block of every row (its first byte within a row) and its first row of dy.
        string first = e.B(), firstWide = e.W(), stageAt = e.B(), valuesBase = e.B(), scalesBase = e.B(), groupValues = e.B();
        e.L($"mov.u32 {j}, %ctaid.x;");
        e.L($"mov.u32 {m0}, %ctaid.y;");
        e.L($"mul.lo.u32 {m0}, {m0}, {dyRows};");
        e.L($"mul.lo.u32 {first}, {j}, {p.PatternBytes};");
        e.L($"cvt.u64.u32 {firstWide}, {first};");
        e.L($"mad.lo.u32 {stageAt}, {g}, {stage}, {smem};");
        e.L($"add.u32 {stageAt}, {stageAt}, {layout.Stages};");
        e.L($"add.u32 {valuesBase}, {smem}, {layout.Values};");
        e.L($"add.u32 {scalesBase}, {smem}, {layout.Scales};");
        e.L($"mad.lo.u32 {groupValues}, {g}, {4 * pattern}, {valuesBase};");

        // Each thread's outputs o = tid + 64 q: row o / pattern of dy's block rows, column o mod pattern; their sums from 0.
        var sums = new string[GradientOutputs];
        var scaleRows = new string[GradientOutputs];
        var valueColumns = new string[GradientOutputs];
        var outRows = new string[GradientOutputs];
        var outColumns = new string[GradientOutputs];
        for (int q = 0; q < GradientOutputs; q++)
        {
            (sums[q], scaleRows[q], valueColumns[q], outRows[q], outColumns[q]) = (e.F(), e.B(), e.B(), e.B(), e.B());
            string o = e.B();
            e.L($"mov.f32 {sums[q]}, 0f00000000;");
            e.L($"add.u32 {o}, {tid}, {GradientThreads * q};");
            e.L($"shr.u32 {outRows[q]}, {o}, {log2};");
            e.L($"and.b32 {outColumns[q]}, {o}, {pattern - 1};");
            e.L($"mad.lo.u32 {scaleRows[q]}, {outRows[q]}, {4 * GradientStep}, {scalesBase};");
            e.L($"mad.lo.u32 {valueColumns[q]}, {outColumns[q]}, 4, {valuesBase};");
        }

        string r0 = e.B(), done = e.P(), step = e.Label("GRADIENT_STEP"), steps = e.Label("GRADIENT_DONE");
        e.L($"mov.u32 {r0}, 0;");
        e.Mark(step);
        e.L($"setp.ge.u32 {done}, {r0}, {n};");
        e.L($"@{done} bra {steps};");

        // The group's row's block as stored into its stage, a byte a lane in turn (zeros past the row or past n).
        string row = e.B(), inRows = e.P(), rowAt = e.W(), b = e.B(), more = e.P(), take = e.P(), inRow = e.P(), byteValue = e.B(), at = e.B(), from = e.W(), bw = e.W();
        string copy = e.Label("COPY"), copied = e.Label("COPIED");
        e.L($"add.u32 {row}, {r0}, {g};");
        e.L($"setp.lt.u32 {inRows}, {row}, {n};");
        e.L($"mul.wide.u32 {rowAt}, {row}, {rb};");
        e.L($"add.u64 {rowAt}, {rowAt}, {w};");
        e.L($"add.u64 {rowAt}, {rowAt}, {firstWide};");
        e.L($"mov.u32 {b}, {t};");
        e.Mark(copy);
        e.L($"setp.ge.u32 {more}, {b}, {stage};");
        e.L($"@{more} bra {copied};");
        e.L($"add.u32 {at}, {first}, {b};");
        e.L($"setp.lt.u32 {inRow}, {at}, {rb};");
        e.L($"setp.lt.u32 {take}, {b}, {p.PatternBytes};");
        e.L($"and.pred {take}, {take}, {inRow};");
        e.L($"and.pred {take}, {take}, {inRows};");
        e.L($"mov.u32 {byteValue}, 0;");
        e.L($"cvt.u64.u32 {bw}, {b};");
        e.L($"add.u64 {from}, {rowAt}, {bw};");
        e.L($"@{take} ld.global.nc.u8 {byteValue}, [{from}];");
        e.L($"add.u32 {at}, {stageAt}, {b};");
        e.L($"st.shared.u8 [{at}], {byteValue};");
        e.L($"add.u32 {b}, {b}, 4;");
        e.L($"bra {copy};");
        e.Mark(copied);

        // dy's values of the step's rows for the block's rows of dy ([rows][16], zeros past m and n).
        string l = e.B(), lPast = e.P(), i = e.B(), jj = e.B(), dyRow = e.B(), dyColumn = e.B(), dyValid = e.P(), dyAt = e.W(), dyValue = e.F(), toAt = e.B();
        string stageDy = e.Label("STAGE_DY"), stagedDy = e.Label("STAGED_DY");
        e.L($"mov.u32 {l}, {tid};");
        e.Mark(stageDy);
        e.L($"setp.ge.u32 {lPast}, {l}, {dyRows * GradientStep};");
        e.L($"@{lPast} bra {stagedDy};");
        e.L($"shr.u32 {i}, {l}, 4;");
        e.L($"and.b32 {jj}, {l}, 15;");
        e.L($"add.u32 {dyRow}, {m0}, {i};");
        e.L($"add.u32 {dyColumn}, {r0}, {jj};");
        e.L($"setp.lt.u32 {dyValid}, {dyRow}, {m};");
        string columnValid = e.P();
        e.L($"setp.lt.u32 {columnValid}, {dyColumn}, {n};");
        e.L($"and.pred {dyValid}, {dyValid}, {columnValid};");
        e.L($"mov.f32 {dyValue}, 0f00000000;");
        e.L($"mul.wide.u32 {dyAt}, {dyRow}, {n};");
        string dyColumnWide = e.W();
        e.L($"cvt.u64.u32 {dyColumnWide}, {dyColumn};");
        e.L($"add.u64 {dyAt}, {dyAt}, {dyColumnWide};");
        e.L($"shl.b64 {dyAt}, {dyAt}, 2;");
        e.L($"add.u64 {dyAt}, {dyAt}, {dy};");
        e.L($"@{dyValid} ld.global.f32 {dyValue}, [{dyAt}];");
        e.L($"mad.lo.u32 {toAt}, {l}, 4, {scalesBase};");
        e.L($"st.shared.f32 [{toAt}], {dyValue};");
        e.L($"add.u32 {l}, {l}, {threads};");
        e.L($"bra {stageDy};");
        e.Mark(stagedDy);
        e.L($"bar.sync 0;");

        // Each step's values of lane t decoded through the plan, stored at their columns of the group's row.
        var (deltaByte, deltaShift, planeAlign) = DescribedDeltas(e, p, t, 16);
        var (within, factorWithin) = DescribedWithin(e, p, t);
        var planeBase = DescribedPlaneBases(e, deltaByte, stageAt);
        var read = new DescribedBlock(e, p, planeBase, stageAt, 0, planeAlign, 16, deltaShift, codeTable, factorTables, within: within, factorWithin: factorWithin);
        if (radixTable is not null)
        {
            // A plane of digits: lane t's values 32 s + 16 h + 4t + i of each step s, as the stored lookup reads them.
            string laneValues = e.B();
            e.L($"shl.b32 {laneValues}, {t}, 4;");
            e.L($"add.u32 {laneValues}, {laneValues}, {groupValues};");
            float unit = MathF.ScaleB(1f, -p.NarrowShift);
            for (int s = 0; s < p.NarrowRadixWords.Length; s++)
            {
                for (int h = 0; h < 2; h++)
                {
                    var (firstBytes, digitsOf) = p.NarrowRadixWords[s][h];
                    string offset = e.OfThread(t, firstBytes) ?? "0", wordAt = e.B();
                    e.L($"add.u32 {wordAt}, {stageAt}, {offset};");
                    int piece = 4;
                    while (piece > 1 && firstBytes.Any(f => f % piece != 0))
                    {
                        piece /= 2;
                    }

                    var bytes = new string[4];
                    for (int q = 0; q < 4; q += piece)
                    {
                        string loaded = e.B();
                        e.L($"ld.shared.{(piece switch { 1 => "u8", 2 => "u16", _ => "u32" })} {loaded}, [{wordAt}+{q}];");
                        for (int r = 0; r < piece; r++)
                        {
                            bytes[q + r] = e.B();
                            e.L($"bfe.u32 {bytes[q + r]}, {loaded}, {8 * r}, 8;");
                        }
                    }

                    string digitAt = e.OfThread(t, [.. digitsOf.Select(dg => 8 * dg)]) ?? "0";
                    var (sc, mn) = read.ScaleAndMin(p.NarrowGroups[s][h]);
                    string scale = e.F();
                    if (sc is null)
                    {
                        e.L($"mov.f32 {scale}, {DescribedEmit.Immediate(unit, false)};");
                    }
                    else
                    {
                        e.L($"mul.rn.f32 {scale}, {sc}, {DescribedEmit.Immediate(unit, false)};");
                    }

                    for (int v = 0; v < 4; v++)
                    {
                        // The entry's digit: its 64 bits shifted by 8 · digit, the low byte sign-extended.
                        string entry = e.B(), lo = e.B(), hi = e.B(), both = e.W(), shifted = e.W(), low = e.B(), code = e.B(), f = e.F();
                        e.L($"mad.lo.u32 {entry}, {bytes[v]}, 8, {radixTable};");
                        e.L($"ld.shared.v2.u32 {{{lo}, {hi}}}, [{entry}];");
                        e.L($"mov.b64 {both}, {{{lo}, {hi}}};");
                        e.L($"shr.b64 {shifted}, {both}, {digitAt};");
                        e.L($"cvt.u32.u64 {low}, {shifted};");
                        e.L($"bfe.s32 {code}, {low}, 0, 8;");
                        e.L($"cvt.rn.f32.s32 {f}, {code};");
                        if (mn is null)
                        {
                            e.L($"mul.rn.f32 {f}, {f}, {scale};");
                        }
                        else
                        {
                            string minimum = mn;
                            if (!p.Description.MinsAdded)
                            {
                                minimum = e.F();
                                e.L($"neg.f32 {minimum}, {mn};");
                            }

                            e.L($"fma.rn.f32 {f}, {f}, {scale}, {minimum};");
                        }

                        e.L($"selp.f32 {f}, {f}, 0f00000000, {inRows};");
                        e.L($"st.shared.f32 [{laneValues}+{4 * (32 * s + 16 * h + v)}], {f};");
                    }
                }
            }
        }
        else
        {
            // Lane t's values 2t + 16 s + Columns[v] of each step s.
            string laneValues = e.B();
            e.L($"shl.b32 {laneValues}, {t}, 3;");
            e.L($"add.u32 {laneValues}, {laneValues}, {groupValues};");
            for (int s = 0; s < p.Steps; s++)
            {
                for (int v = 0; v < 4; v++)
                {
                    string value = read.Value(4 * s + v), f = e.F();
                    if (p.Wide)
                    {
                        e.L($"cvt.rn.f32.f64 {f}, {value};");
                    }
                    else
                    {
                        e.L($"mov.f32 {f}, {value};");
                    }
                    e.L($"selp.f32 {f}, {f}, 0f00000000, {inRows};");
                    e.L($"st.shared.f32 [{laneValues}+{4 * (16 * s + DescribedPlan.Columns[v])}], {f};");
                }
            }
        }

        e.L($"bar.sync 0;");

        // The step's terms: each output's 16, W's rows in order.
        for (int q = 0; q < GradientOutputs; q++)
        {
            for (int r = 0; r < GradientStep; r++)
            {
                string a = e.F(), wv = e.F();
                e.L($"ld.shared.f32 {a}, [{scaleRows[q]}+{4 * r}];");
                e.L($"ld.shared.f32 {wv}, [{valueColumns[q]}+{4 * r * pattern}];");
                e.L($"fma.rn.f32 {sums[q]}, {a}, {wv}, {sums[q]};");
            }
        }

        e.L($"bar.sync 0;");                                                  // the step is read before the next is staged
        e.L($"add.u32 {r0}, {r0}, {GradientStep};");
        e.L($"bra {step};");
        e.Mark(steps);

        // The sums added to dx (rows past m left alone).
        string columnBase = e.B();
        e.L($"mul.lo.u32 {columnBase}, {j}, {pattern};");
        for (int q = 0; q < GradientOutputs; q++)
        {
            string outRow = e.B(), keep = e.P(), column = e.B(), dxAt = e.W(), columnWide = e.W(), old = e.F();
            e.L($"add.u32 {outRow}, {m0}, {outRows[q]};");
            e.L($"setp.lt.u32 {keep}, {outRow}, {m};");
            e.L($"add.u32 {column}, {columnBase}, {outColumns[q]};");
            e.L($"mul.wide.u32 {dxAt}, {outRow}, {k};");
            e.L($"cvt.u64.u32 {columnWide}, {column};");
            e.L($"add.u64 {dxAt}, {dxAt}, {columnWide};");
            e.L($"shl.b64 {dxAt}, {dxAt}, 2;");
            e.L($"add.u64 {dxAt}, {dxAt}, {dx};");
            e.L($"mov.f32 {old}, 0f00000000;");
            e.L($"@{keep} ld.global.f32 {old}, [{dxAt}];");
            e.L($"add.rn.f32 {old}, {old}, {sums[q]};");
            e.L($"@{keep} st.global.f32 [{dxAt}], {old};");
        }

        e.L($"ret;");
        sb.AppendLine(CultureInfo.InvariantCulture, $$"""
            .visible .entry {{DescribedGradientName(p, align, pairs)}}(
                .param .u64 p_w, .param .u64 p_dy, .param .u64 p_dx,
                .param .u32 p_m, .param .u32 p_n, .param .u32 p_k, .param .u32 p_rb
            )
            .maxntid {{GradientThreads}}, 1, 1
            {{EntryOpen(e.Waits)}}
            """);
        sb.Append(e.Declarations());
        sb.Append(e.ToString());
        sb.AppendLine("}");
        sb.AppendLine();
    }
}
