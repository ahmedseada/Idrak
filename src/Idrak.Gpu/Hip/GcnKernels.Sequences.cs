// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;

namespace Idrak.Gpu.Hip;

// HIP's kernels for the operations over a state carried along a sequence (Backend.Sequences.cs), as CUDA's
// PtxKernels.Sequences.cs has them and with the CPU's arithmetic, sum for sum: the recurrence of a gated linear attention and
// the causal convolution of each channel. (softplus_decay_f32, a step's decay, is element-wise: GcnKernels.Training.cs.)
//
// gated_delta_K, a kernel of its own for each key size K, written and loaded the first time a size is met
// (HipBackend.Sequences.cs). The rule changes each column of a head's memory apart from the others, so a wave takes 64
// columns of one head through every step of the run: no work-item waits for another, and the wave's lanes read and write
// 64 floats side by side (rule 83). A step's keys, queries, decay and rate are the same for every column, so the wave reads
// them once, on the scalar unit. Its waits retire scalar loads all together, so they go in batches: one is used while the
// next is in flight.
// - Up to DeltaKeysHeld keys, a lane holds its column in registers: the memory is read before the first step and written in
//   the last, however many steps there are. A step is two walks over the registers: what its key reads (a fused
//   multiply-add a row), then the rows' change and what its query reads.
// - With more keys the column stays in memory and is read and written each step, 24 rows in flight ahead of the row at hand,
//   in one walk: the rows' change, what the query reads and what the next step's key reads (the CPU's walk).
//
// causal_depthwise_f32 is a work-item an output; causal_history_f32 then moves the history on, a work-item a channel of a
// sequence walking its positions in order. A single step (generation) is one launch, causal_step_f32: a work-item owns its
// channel's history, reads it and moves it.
//
// | Kernel               | Arguments                                                                             | Launch                             | Per                  | Flops | Bytes |
// |----------------------|---------------------------------------------------------------------------------------|------------------------------------|----------------------|-------|-------|
// | gated_delta_K        | queries, keys, values, decay, rate, state, output; steps, keyheads, heads, valuedim, keyrun, first, units | ceil((units - first) / 4), a wave a unit of 64 columns | step x value of a memory | 8 | 8 a run (16 a step past DeltaKeysHeld) |
// | causal_depthwise_f32 | input, history, taps, output; steps, channels, tapcount, dilation, silu, n             | single, n = batch x steps x channels | output x tap        | 2     | 8     |
// | causal_history_f32   | input, history; steps, channels, before, n                                            | single, n = batch x channels       | position kept        | 0     | 8     |
// | causal_step_f32      | input, history, taps, output; channels, tapcount, dilation, silu, n                    | single, n = batch x channels       | output x tap         | 2     | 16    |
internal static partial class GcnKernels
{
    /// <summary>
    /// The largest key size whose memory column a lane keeps in registers through a run: a lane has 256, and a step needs a
    /// few beside the column.
    /// </summary>
    internal const int DeltaKeysHeld = 240;

    /// <summary>Columns a wave of <see cref="GatedDelta"/> takes: its lanes.</summary>
    internal const int DeltaColumns = 64;

    /// <summary>The kernel <see cref="GatedDelta"/> writes for a key size.</summary>
    internal static string GatedDeltaName(int keyDim) => string.Create(CultureInfo.InvariantCulture, $"gated_delta_{keyDim}");

    /// <summary>
    /// The recurrence of a gated linear attention for keys of <paramref name="keyDim"/> values, each lane's column in registers
    /// through the run or, for a larger size, in memory (<paramref name="held"/>; null: by <see cref="DeltaKeysHeld"/>).
    /// </summary>
    internal static GcnKernelSource GatedDelta(int keyDim, bool? held = null) => new DeltaText(keyDim, held ?? keyDim <= DeltaKeysHeld).Write();

    // One gated_delta_K. A unit is up to 64 columns of a head of a sequence: unit = (b · heads + h) · ⌈valuedim / 64⌉ + part.
    private sealed class DeltaText(int keys, bool held)
    {
        // Rows a chunk of the walk in memory takes, chunks loaded ahead of the one at hand, and chunks a pass of its loop.
        private const int Chunk = 8, Ahead = 3, Round = Ahead + 1;

        // Rows a batch of keys takes in the walk that reads with them, and one of keys and queries in the walk that updates.
        private const int ReadRows = 32, UpdateRows = ReadRows / 2;

        // Rows loaded ahead of the one at hand as the memory is read before the first step.
        private const int RowsAhead = 32;

        private const string Queries = "%s[0:1]", Keys = "%s[2:3]", Values = "%s[4:5]", Decay = "%s[6:7]", Rate = "%s[8:9]", State = "%s[10:11]",
            Output = "%s[12:13]", Steps = "%s14", KeyHeads = "%s15", Heads = "%s16", ValueDim = "%s17", KeyRun = "%s18", First = "%s19", Units = "%s20";

        private const int ArgumentDwords = 21;

        // The addresses of the step at hand (key, query, the next step's key, decay, rate, value, output) and of the memory; the
        // bytes from a step to the next in each; from a row of the memory to the next; the steps left.
        private const string Key = "%s[22:23]", Query = "%s[24:25]", Next = "%s[26:27]", DecayAt = "%s[28:29]", RateAt = "%s[30:31]", ValueAt = "%s[32:33]",
            OutputAt = "%s[34:35]", Memory = "%s[36:37]", KeyStep = "%s38", KeyRest = "%s39", HeadStep = "%s40", ValueStep = "%s41", RowBytes = "%s42",
            Left = "%s43", A = "%s44", B = "%s45", Rounds = "%s46";

        // The two batches of keys and queries: one in use, one in flight.
        private const int Batches = 64, BatchSize = ReadRows;

        private const string Lane4 = "%v1", LoadAt = "%v2", StoreAt = "%v3", Read = "%v4", Correction = "%v5", Sum = "%v6", Value = "%v7";

        private const int Rows = 16;

        private enum Walk : byte
        {
            /// <summary>What the first step's key reads.</summary>
            Read,

            /// <summary>A step, and what the next one's key reads.</summary>
            Step,

            /// <summary>The last step.</summary>
            Last,
        }

        private readonly StringBuilder _text = new();
        private readonly string _label = $".L{GatedDeltaName(keys)}";
        private int _scalar = 128;

        public GcnKernelSource Write()
        {
            string name = GatedDeltaName(keys);
            _text.Append(CultureInfo.InvariantCulture, $".kernel {name}\n");
            foreach (string buffer in (ReadOnlySpan<string>)["queries", "keys", "values", "decay", "rate", "state", "output"])
            {
                _text.Append(CultureInfo.InvariantCulture, $".arg {buffer}, 8, global\n");
            }

            foreach (string value in (ReadOnlySpan<string>)["steps", "keyheads", "heads", "valuedim", "keyrun", "first", "units"])
            {
                _text.Append(CultureInfo.InvariantCulture, $".arg {value}, 4, value\n");
            }

            _text.Append(CultureInfo.InvariantCulture, $"""
                .reqd_workgroup_size {RowThreads}, 1, 1
                .user_sgpr kernarg_segment_ptr
                .system_sgpr workgroup_id_x

                """);
            AppendArgumentLoads(_text, ArgumentDwords, "s[0:1]");
            Place();
            if (held)
            {
                InRegisters();
            }
            else
            {
                InMemory();
            }

            L($"""
                {_label}_done:
                s_endpgm
                """);
            return new GcnKernelSource(name, Encoding.UTF8.GetBytes(_text.ToString()));
        }

        // Instruction lines (split at their line breaks), each indented.
        private void L(FormattableString lines)
        {
            foreach (string line in lines.ToString(CultureInfo.InvariantCulture).Split('\n'))
            {
                if (line.Trim() is { Length: > 0 } t)
                {
                    _text.Append("  ").Append(t).Append('\n');
                }
            }
        }

        private string Scalar() => string.Create(CultureInfo.InvariantCulture, $"%s{_scalar++}");

        private static string Lo(string pair) => RowWriter.Lo(pair);

        private static string Hi(string pair) => RowWriter.Hi(pair);

        // The unit the wave takes, the addresses of its first step and of its memory's part, and EXEC the lanes that have a column.
        private void Place()
        {
            string unit = Scalar(), parts = Scalar(), t = Scalar();
            L($"""
                v_readfirstlane_b32 {unit}, v0
                s_lshr_b32 {unit}, {unit}, 6
                s_lshl_b32 {t}, s2, 2
                s_add_u32 {unit}, {unit}, {t}
                s_add_u32 {unit}, {unit}, {First}
                s_cmp_ge_u32 {unit}, {Units}
                s_cbranch_scc1 {_label}_done
                s_add_u32 {parts}, {ValueDim}, {DeltaColumns - 1}
                s_lshr_b32 {parts}, {parts}, 6
                """);
            var (memory, part) = Divide(unit, parts);
            var (b, h) = Divide(memory, Heads);
            var (run, _) = Divide(h, KeyRun);
            var (_, keyHead) = Divide(run, KeyHeads);
            string columns = Scalar(), step = Scalar(), at = Scalar(), keyAt = Scalar(), row = Scalar();
            L($"""
                s_lshl_b32 {part}, {part}, 6
                s_sub_u32 {columns}, {ValueDim}, {part}
                s_mul_i32 {step}, {b}, {Steps}
                s_mul_i32 {at}, {step}, {Heads}
                s_add_u32 {at}, {at}, {h}
                s_mul_i32 {keyAt}, {step}, {KeyHeads}
                s_add_u32 {keyAt}, {keyAt}, {keyHead}
                s_mul_i32 {row}, {memory}, {keys}
                """);
            string size = keys.ToString(CultureInfo.InvariantCulture);
            Address(Key, Keys, keyAt, size, null);
            Address(Query, Queries, keyAt, size, null);
            Address(DecayAt, Decay, at, "1", null);
            Address(RateAt, Rate, at, "1", null);
            Address(ValueAt, Values, at, ValueDim, part);
            Address(OutputAt, Output, at, ValueDim, part);
            Address(Memory, State, row, ValueDim, part);
            L($"""
                s_mul_i32 {KeyStep}, {KeyHeads}, {4 * keys}
                s_lshl_b32 {HeadStep}, {Heads}, 2
                s_mul_i32 {ValueStep}, {Heads}, {ValueDim}
                s_lshl_b32 {ValueStep}, {ValueStep}, 2
                s_lshl_b32 {RowBytes}, {ValueDim}, 2
                s_mov_b32 {Left}, {Steps}
                v_and_b32_e32 {LoadAt}, 63, v0
                v_lshlrev_b32_e32 {Lane4}, 2, {LoadAt}
                v_cmp_gt_u32_e32 vcc, {columns}, {LoadAt}
                s_and_b64 exec, exec, vcc
                """);
        }

        // x / d and x mod d on the scalar unit (LLVM's unsigned division by a uniform divisor).
        private (string Quotient, string Remainder) Divide(string x, string d)
        {
            string q = Scalar(), m = Scalar(), r = Scalar(), t = Scalar(), next = Scalar();
            L($"""
                v_cvt_f32_u32_e32 {Read}, {d}
                v_rcp_iflag_f32_e32 {Read}, {Read}
                v_mul_f32_e32 {Read}, 0x4f7ffffe, {Read}
                v_cvt_u32_f32_e32 {Read}, {Read}
                v_readfirstlane_b32 {r}, {Read}
                s_sub_i32 {t}, 0, {d}
                s_mul_i32 {t}, {t}, {r}
                s_mul_hi_u32 {t}, {r}, {t}
                s_add_u32 {r}, {r}, {t}
                s_mul_hi_u32 {q}, {x}, {r}
                s_mul_i32 {t}, {q}, {d}
                s_sub_i32 {m}, {x}, {t}
                """);
            for (int pass = 0; pass < 2; pass++)
            {
                L($"""
                    s_add_u32 {next}, {q}, 1
                    s_sub_i32 {t}, {m}, {d}
                    s_cmp_ge_u32 {m}, {d}
                    s_cselect_b32 {m}, {t}, {m}
                    s_cselect_b32 {q}, {next}, {q}
                    """);
            }

            return (q, m);
        }

        // target = source + 4 · (index · scale + more), in 64 bits.
        private void Address(string target, string source, string index, string scale, string? more)
        {
            L($"""
                s_mul_hi_u32 {Hi(target)}, {index}, {scale}
                s_mul_i32 {Lo(target)}, {index}, {scale}
                """);
            if (more is not null)
            {
                Advance(target, more);
            }

            L($"""
                s_lshl_b64 {target}, {target}, 2
                s_add_u32 {Lo(target)}, {Lo(source)}, {Lo(target)}
                s_addc_u32 {Hi(target)}, {Hi(source)}, {Hi(target)}
                """);
        }

        private void Advance(string pair, string bytes) => L($"""
            s_add_u32 {Lo(pair)}, {Lo(pair)}, {bytes}
            s_addc_u32 {Hi(pair)}, {Hi(pair)}, 0
            """);

        // `count` floats from `first` floats past `address` into the scalar registers from `at` on, as few loads as their number takes.
        private void Uniform(int at, string address, int first, int count)
        {
            for (int done = 0; done < count;)
            {
                int size = count - done >= 8 ? 8 : count - done >= 4 ? 4 : count - done >= 2 ? 2 : 1;
                L(size == 1
                    ? (FormattableString)$"s_load_dword %s{at + done}, {address}, 0x{4 * (first + done):x}"
                    : $"s_load_dwordx{size} %s[{at + done}:{at + done + size - 1}], {address}, 0x{4 * (first + done):x}");
                done += size;
            }
        }

        // Waits for the batch in flight before the next one is asked for: any later wait for a scalar load would be for both.
        private void Settle() => L($"s_waitcnt lgkmcnt(0)");

        // Register `at` of batch `set`.
        private static string Held(int set, int at) => string.Create(CultureInfo.InvariantCulture, $"%s{Batches + BatchSize * set + at}");

        // Row i of the memory: its register while it is at hand.
        private string Row(int i) => string.Create(CultureInfo.InvariantCulture, $"%v{Rows + (held ? i : i % (Round * Chunk))}");

        private void LoadRow(int i) => L($"""
            global_load_dword {Row(i)}, {LoadAt}, {Memory}
            v_add_u32_e32 {LoadAt}, {RowBytes}, {LoadAt}
            """);

        private void StoreRow(int i) => L($"""
            global_store_dword {StoreAt}, {Row(i)}, {Memory}
            v_add_u32_e32 {StoreAt}, {RowBytes}, {StoreAt}
            """);

        // The step's values, decay and rate, and the addresses of the next step's.
        private void LoadStep()
        {
            L($"""
                global_load_dword {Value}, {Lane4}, {ValueAt}
                s_load_dword {A}, {DecayAt}, 0x0
                s_load_dword {B}, {RateAt}, 0x0
                """);
            Advance(ValueAt, ValueStep);
            Advance(DecayAt, HeadStep);
            Advance(RateAt, HeadStep);
        }

        // correction = rate · (value - decay · read)
        private void Correct() => L($"""
            v_fma_f32 {Correction}, -{A}, {Read}, {Value}
            v_mul_f32_e32 {Correction}, {B}, {Correction}
            """);

        private void StoreOutput()
        {
            L($"global_store_dword {Lane4}, {Sum}, {OutputAt}");
            Advance(OutputAt, ValueStep);
        }

        // Row i of `rows` of a step's walk: row = decay · row + key · correction, sum += query · row. A row's two operations come
        // a row ahead of each other and of the sum, so nothing waits for the instruction before it.
        private void UpdateRow(int i, int rows, Func<int, string> key, Func<int, string> query, bool fresh)
        {
            void Scale(int r) => L($"v_mul_f32_e32 {Row(r)}, {A}, {Row(r)}");
            void Add(int r) => L($"v_fma_f32 {Row(r)}, {key(r)}, {Correction}, {Row(r)}");
            if (i == 0)
            {
                Scale(0);
                if (rows > 1)
                {
                    Scale(1);
                }

                Add(0);
            }

            if (i + 2 < rows)
            {
                Scale(i + 2);
            }

            if (i + 1 < rows)
            {
                Add(i + 1);
            }

            L($"v_fma_f32 {Sum}, {query(i)}, {Row(i)}, {(fresh && i == 0 ? "0" : Sum)}");
        }

        // ---- The column in registers ---------------------------------------------------------------------------------

        // The batches of a step, one after another in the two sets of registers by turns: those of the walk that reads, then
        // those of the walk that updates. An even number of them, so that each step starts with the same set.
        private (List<(int First, int Count)> Read, List<(int First, int Count)> Update) StepBatches()
        {
            static List<(int First, int Count)> Split(int rows, int size) => [.. Enumerable.Range(0, (rows + size - 1) / size).Select(b => (b * size, Math.Min(size, rows - b * size)))];
            var (read, update) = (Split(keys, ReadRows), Split(keys, UpdateRows));
            if ((read.Count + update.Count) % 2 != 0)
            {
                int rows = read[0].Count;                                          // more than UpdateRows: with no more, a step has two batches
                read[0] = (0, UpdateRows);
                read.Insert(1, (UpdateRows, rows - UpdateRows));
            }

            return (read, update);
        }

        private void InRegisters()
        {
            var (read, update) = StepBatches();
            void LoadKeys((int First, int Count) batch, int set) => Uniform(Batches + BatchSize * set, Key, batch.First, batch.Count);
            void LoadBoth((int First, int Count) batch, int set)
            {
                LoadKeys(batch, set);
                Uniform(Batches + BatchSize * set + UpdateRows, Query, batch.First, batch.Count);
            }

            // What the step's key reads, and its correction; `first`: the memory's rows loaded on the way.
            void ReadWalk(bool first)
            {
                for (int b = 0; b < read.Count; b++)
                {
                    int set = b % 2;
                    Settle();
                    if (b == 0)
                    {
                        LoadStep();
                    }

                    if (b + 1 < read.Count)
                    {
                        LoadKeys(read[b + 1], 1 - set);
                    }
                    else
                    {
                        LoadBoth(update[0], 1 - set);
                    }

                    for (int i = read[b].First; i < read[b].First + read[b].Count; i++)
                    {
                        if (first && i + RowsAhead < keys)
                        {
                            LoadRow(i + RowsAhead);
                        }

                        L($"v_fma_f32 {Read}, {Held(set, i - read[b].First)}, {Row(i)}, {(i == 0 ? "0" : Read)}");
                    }
                }

                Correct();
            }

            // The rows' change and the step's output; `last`: the rows stored on the way, else the next step's keys asked for.
            void UpdateWalk(bool last)
            {
                int Of(int i) => (read.Count + i / UpdateRows) % 2;
                for (int i = 0; i < keys; i++)
                {
                    if (i % UpdateRows == 0)
                    {
                        if (i == 0)
                        {
                            Settle();                                              // later batches are in use a row before they start
                        }

                        if (i / UpdateRows + 1 < update.Count)
                        {
                            LoadBoth(update[i / UpdateRows + 1], 1 - Of(i));
                        }
                        else if (!last)
                        {
                            Advance(Key, KeyStep);
                            Advance(Query, KeyStep);
                            LoadKeys(read[0], 0);
                        }
                    }

                    UpdateRow(i, keys, r => Held(Of(r), r % UpdateRows), r => Held(Of(r), UpdateRows + r % UpdateRows), fresh: true);
                    if (last)
                    {
                        StoreRow(i);
                    }
                }

                StoreOutput();
            }

            L($"v_mov_b32_e32 {LoadAt}, {Lane4}");
            LoadKeys(read[0], 0);
            for (int i = 0; i < Math.Min(RowsAhead, keys); i++)
            {
                LoadRow(i);
            }

            ReadWalk(first: true);
            L($"""
                {_label}_step:
                s_cmp_le_u32 {Left}, 1
                s_cbranch_scc1 {_label}_last
                """);
            UpdateWalk(last: false);
            ReadWalk(first: false);
            L($"""
                s_sub_u32 {Left}, {Left}, 1
                s_branch {_label}_step
                {_label}_last:
                v_mov_b32_e32 {StoreAt}, {Lane4}
                """);
            UpdateWalk(last: true);
        }

        // ---- The column in memory ------------------------------------------------------------------------------------

        private void InMemory()
        {
            // The loop takes whole chunks alone, with those it loads ahead; the rows after it are written out.
            int loops = Math.Max(0, (keys / Chunk - Ahead) / Round), looped = loops * Round * Chunk, rest = keys - looped;
            L($"s_sub_u32 {KeyRest}, {KeyStep}, {4 * looped}");
            WalkMemory(Walk.Read, loops, rest);
            L($"""
                {_label}_step:
                s_cmp_le_u32 {Left}, 1
                s_cbranch_scc1 {_label}_last
                """);
            WalkMemory(Walk.Step, loops, rest);
            L($"""
                s_sub_u32 {Left}, {Left}, 1
                s_branch {_label}_step
                {_label}_last:
                """);
            WalkMemory(Walk.Last, loops, rest);
        }

        private void WalkMemory(Walk walk, int loops, int rest)
        {
            string[] vectors = walk switch { Walk.Read => [Key], Walk.Step => [Key, Query, Next], _ => [Key, Query] };
            void Vectors(int chunk, int count)
            {
                for (int v = 0; v < vectors.Length; v++)
                {
                    Uniform(Batches + BatchSize * (chunk % 2) + Chunk * v, vectors[v], Chunk * chunk, count);
                }
            }

            string Of(int v, int i) => Held(i / Chunk % 2, Chunk * v + i % Chunk);

            // `rows` rows from the addresses at hand, of `there` rows that follow them.
            void Take(int rows, int there)
            {
                for (int i = 0; i < rows; i++)
                {
                    if (i % Chunk == 0)
                    {
                        int chunk = i / Chunk;
                        for (int r = Chunk * (chunk + Ahead); r < Math.Min(there, Chunk * (chunk + Ahead + 1)); r++)
                        {
                            LoadRow(r);
                        }

                        if (i == 0 || walk == Walk.Read)
                        {
                            Settle();                                              // a step's later chunks are in use a row before they start
                        }

                        if (Chunk * (chunk + 1) < there)
                        {
                            Vectors(chunk + 1, Math.Min(Chunk, there - Chunk * (chunk + 1)));
                        }
                    }

                    if (walk == Walk.Read)
                    {
                        L($"v_fma_f32 {Read}, {Of(0, i)}, {Row(i)}, {Read}");
                        continue;
                    }

                    UpdateRow(i, rows, r => Of(0, r), r => Of(1, r), fresh: false);
                    if (walk == Walk.Step)
                    {
                        L($"v_fma_f32 {Read}, {Of(2, i)}, {Row(i)}, {Read}");
                    }

                    StoreRow(i);
                }
            }

            if (walk == Walk.Step)
            {
                L($"""
                    s_add_u32 {Lo(Next)}, {Lo(Key)}, {KeyStep}
                    s_addc_u32 {Hi(Next)}, {Hi(Key)}, 0
                    """);
            }

            if (walk != Walk.Read)
            {
                LoadStep();
            }

            Vectors(0, Math.Min(Chunk, keys));
            L($"v_mov_b32_e32 {LoadAt}, {Lane4}");
            for (int i = 0; i < Math.Min(Ahead * Chunk, keys); i++)
            {
                LoadRow(i);
            }

            if (walk != Walk.Read)
            {
                Correct();
                L($"""
                    v_mov_b32_e32 {Sum}, 0
                    v_mov_b32_e32 {StoreAt}, {Lane4}
                    """);
            }

            if (walk != Walk.Last)
            {
                L($"v_mov_b32_e32 {Read}, 0");
            }

            if (loops > 0)
            {
                string loop = $"{_label}_{walk.ToString().ToLowerInvariant()}_rows";
                L($"""
                    s_mov_b32 {Rounds}, {loops}
                    {loop}:
                    """);
                Take(Round * Chunk, 2 * Round * Chunk);
                foreach (string vector in vectors)
                {
                    Advance(vector, (4 * Round * Chunk).ToString(CultureInfo.InvariantCulture));
                }

                L($"""
                    s_sub_u32 {Rounds}, {Rounds}, 1
                    s_cmp_lg_u32 {Rounds}, 0
                    s_cbranch_scc1 {loop}
                    """);
            }

            Take(rest, rest);
            if (walk == Walk.Read)
            {
                // Back to the first step's key, which the first step takes.
                if (loops > 0)
                {
                    L($"""
                        s_add_u32 {Lo(Key)}, {Lo(Key)}, 0x{unchecked((uint)(-4 * loops * Round * Chunk)):x}
                        s_addc_u32 {Hi(Key)}, {Hi(Key)}, -1
                        """);
                }

                return;
            }

            StoreOutput();
            if (walk == Walk.Step)
            {
                Advance(Key, KeyRest);
                Advance(Query, KeyRest);
            }
        }
    }

    // ---- The causal convolution of each channel ------------------------------------------------------------------------

    // output[b, t, c] = Σ_j taps[j, c] · x[b, t - (tapcount - 1 - j) · dilation, c], j from 0 (the oldest position) up; the
    // positions before 0 from the history [batch, before, channels], before = (tapcount - 1) · dilation. Then x · σ(x) (silu).
    private static GcnKernelSource CausalDepthwise() =>
        TrainingElementwise("causal_depthwise_f32", new(["input", "history", "taps", "output"], ["steps", "channels", "tapcount", "dilation", "silu"], [0], [3])
        {
            Index = true,
            Single = true,
            Divisors = [0, 1],
        }, (w, e) =>
        {
            string channels = e.Values[1];
            var (row, channel) = TrainingDivMod(w, e.Index, channels, e.Reciprocals[1]);
            var (sequence, time) = TrainingDivMod(w, row, e.Values[0], e.Reciprocals[0]);
            var taps = new CausalTaps(w, channels, e.Values[2], e.Values[3]);
            string inputAt = w.V(), historyAt = w.V();
            CvMad(w, historyAt, sequence, taps.Before, time);
            CvMad(w, historyAt, historyAt, channels, channel);
            CvLines(w, $"""
                v_lshlrev_b32_e32 {historyAt}, 2, {historyAt}
                v_lshlrev_b32_e32 {inputAt}, 2, {e.Index}
                v_subrev_u32_e32 {inputAt}, {taps.Reach}, {inputAt}
                """);
            string sum = CausalSum(w, e.Label, taps, e.Pointers[2], channel, e.In[0], [(e.Pointers[0], inputAt), (e.Pointers[1], historyAt)], time);
            CausalActivation(w, e.Label, sum, e.Values[4], e.Out[3]);
        });

    // The convolution of one step and its history moved on by it (n = batch · channels): each work-item owns its channel's history.
    private static GcnKernelSource CausalStep() =>
        TrainingElementwise("causal_step_f32", new(["input", "history", "taps", "output"], ["channels", "tapcount", "dilation", "silu"], [0], [3])
        {
            Index = true,
            Single = true,
            Divisors = [0],
        }, (w, e) =>
        {
            string channels = e.Values[0], history = e.Pointers[1];
            var (sequence, channel) = TrainingDivMod(w, e.Index, channels, e.Reciprocals[0]);
            var taps = new CausalTaps(w, channels, e.Values[1], e.Values[2]);
            string first = w.V(), at = w.V(), next = w.V();
            CvLines(w, $"v_mul_lo_u32 {first}, {sequence}, {taps.Before}");
            CvMad(w, first, first, channels, channel);
            CvLines(w, $"""
                v_lshlrev_b32_e32 {first}, 2, {first}
                v_mov_b32_e32 {at}, {first}
                """);
            string sum = CausalSum(w, e.Label, taps, e.Pointers[2], channel, e.In[0], [(history, at)], null);
            CausalActivation(w, e.Label, sum, e.Values[3], e.Out[3]);

            // Every position one on, and the step's input the last.
            string moved = CvScalar(w), none = e.Label + "_no_history";
            CvLines(w, $"""
                s_cmp_eq_u32 {taps.Before}, 0
                s_cbranch_scc1 {none}
                s_sub_u32 {moved}, {taps.Before}, 1
                v_add_u32_e32 {next}, {taps.Row}, {first}
                """);
            CausalMove(w, e.Label + "_move", moved, history, next, history, first, taps.Row);
            CvLines(w, $"""
                global_store_dword {first}, {e.In[0]}, {history}
                {none}:
                """);
        });

    // The history after a run (n = batch · channels): its last `before` positions of the history and the input together, a
    // work-item a channel of a sequence, the positions in order (a position moves to an earlier place, read before it is
    // written over).
    private static GcnKernelSource CausalHistory() =>
        TrainingElementwise("causal_history_f32", new(["input", "history"], ["steps", "channels", "before"], [], [])
        {
            Index = true,
            Single = true,
            Divisors = [1],
        }, (w, e) =>
        {
            string steps = e.Values[0], channels = e.Values[1], before = e.Values[2];
            var (sequence, channel) = TrainingDivMod(w, e.Index, channels, e.Reciprocals[1]);
            string row = CvHeld(w, TrainingText($"s_lshl_b32 {{0}}, {channels}, 2")), shift = CvHeld(w, TrainingText($"s_mul_i32 {{0}}, {row}, {steps}"));

            // The history's own positions that stay, those the input brings, and the input's first that is kept.
            string kept = CvScalar(w), brought = CvScalar(w), skipped = CvScalar(w);
            w.Held.Append(TrainingText($"""
                  s_sub_u32 {kept}, {before}, {steps}
                  s_cselect_b32 {kept}, 0, {kept}
                  s_sub_u32 {brought}, {before}, {kept}
                  s_sub_u32 {skipped}, {steps}, {brought}

                """));
            string to = w.V(), from = w.V();
            CvLines(w, $"v_mul_lo_u32 {to}, {sequence}, {before}");
            CvMad(w, to, to, channels, channel);
            CvLines(w, $"""
                v_lshlrev_b32_e32 {to}, 2, {to}
                v_add_u32_e32 {from}, {shift}, {to}
                """);
            CausalMove(w, e.Label + "_kept", kept, e.Pointers[1], from, e.Pointers[1], to, row);
            CvMad(w, from, sequence, steps, skipped);
            CvMad(w, from, from, channels, channel);
            CvLines(w, $"v_lshlrev_b32_e32 {from}, 2, {from}");
            CausalMove(w, e.Label + "_brought", brought, e.Pointers[0], from, e.Pointers[1], to, row);
        });

    // What a causal kernel's taps come to, set once at its start: the taps before the last, the positions they reach back,
    // and the bytes of a row of channels, of a tap's dilation, of the whole reach and to the last tap.
    private sealed class CausalTaps
    {
        public CausalTaps(PointwiseWriter w, string channels, string count, string dilation)
        {
            Dilation = dilation;
            Earlier = CvHeld(w, TrainingText($"s_sub_u32 {{0}}, {count}, 1"));
            Before = CvHeld(w, TrainingText($"s_mul_i32 {{0}}, {Earlier}, {dilation}"));
            Row = CvHeld(w, TrainingText($"s_lshl_b32 {{0}}, {channels}, 2"));
            Hop = CvHeld(w, TrainingText($"s_mul_i32 {{0}}, {Row}, {dilation}"));
            Reach = CvHeld(w, TrainingText($"s_mul_i32 {{0}}, {Row}, {Before}"));
            Last = CvHeld(w, TrainingText($"s_mul_i32 {{0}}, {Row}, {Earlier}"));
        }

        public string Dilation { get; }

        public string Earlier { get; }

        public string Before { get; }

        public string Row { get; }

        public string Hop { get; }

        public string Reach { get; }

        public string Last { get; }
    }

    // Taps, and positions of a history, whose loads are in flight together.
    private const int CausalTapsInFlight = 4;

    // Σ_j tap_j · x_j into a fresh register, x_j a hop of positions further in `sources` for each tap: a source alone, or the
    // input and the history, the input's where position `time` has it (time >= before - j · dilation; no load outside a
    // buffer). The last tap's x is `newest`, the element itself.
    private static string CausalSum(PointwiseWriter w, string label, CausalTaps taps, string tapsAt, string channel, string newest,
        (string Pointer, string At)[] sources, string? time)
    {
        string sum = w.V(), tapAt = w.V(), lastAt = w.V(), lastTap = w.V(), saved = w.Mask(), j = CvScalar(w), t = CvScalar(w), lag = CvScalar(w);
        CvLines(w, $"""
            v_lshlrev_b32_e32 {tapAt}, 2, {channel}
            v_add_u32_e32 {lastAt}, {taps.Last}, {tapAt}
            global_load_dword {lastTap}, {lastAt}, {tapsAt}
            v_mov_b32_e32 {sum}, 0
            s_mov_b64 {saved}, exec
            s_mov_b32 {j}, 0
            s_mov_b32 {lag}, {taps.Before}
            """);
        void Group(int count)
        {
            var tapsOf = new string[count];
            var x = new string[count, sources.Length];
            var inInput = new string[count];
            for (int u = 0; u < count; u++)
            {
                tapsOf[u] = w.V();
                CvLines(w, $"""
                    global_load_dword {tapsOf[u]}, {tapAt}, {tapsAt}
                    v_add_u32_e32 {tapAt}, {taps.Row}, {tapAt}
                    """);
                if (time is not null)
                {
                    inInput[u] = w.Mask();
                    CvLines(w, $"""
                        v_cmp_le_u32_e64 {inInput[u]}, {lag}, {time}
                        s_sub_u32 {lag}, {lag}, {taps.Dilation}
                        """);
                }

                for (int s = 0; s < sources.Length; s++)
                {
                    x[u, s] = w.V();
                    if (time is not null)
                    {
                        CvLines(w, s == 0 ? (FormattableString)$"s_and_b64 exec, {saved}, {inInput[u]}" : $"s_andn2_b64 exec, {saved}, {inInput[u]}");
                    }

                    CvLines(w, $"global_load_dword {x[u, s]}, {sources[s].At}, {sources[s].Pointer}");
                }

                if (time is not null)
                {
                    CvLines(w, $"s_mov_b64 exec, {saved}");
                }

                foreach (var (_, at) in sources)
                {
                    CvLines(w, $"v_add_u32_e32 {at}, {taps.Hop}, {at}");
                }
            }

            for (int u = 0; u < count; u++)
            {
                string value = x[u, 0];
                if (time is not null)
                {
                    value = w.V();
                    CvLines(w, $"v_cndmask_b32_e64 {value}, {x[u, 1]}, {x[u, 0]}, {inInput[u]}");
                }

                CvLines(w, $"v_fma_f32 {sum}, {tapsOf[u]}, {value}, {sum}");
            }
        }

        CausalLoop(w, label + "_taps", j, t, taps.Earlier, CausalTapsInFlight, Group);
        CvLines(w, $"v_fma_f32 {sum}, {lastTap}, {newest}, {sum}");
        return sum;
    }

    // `body` over `count` (a uniform scalar) items: `together` at a time, then what is left in one body of its own.
    private static void CausalLoop(PointwiseWriter w, string label, string j, string t, string count, int together, Action<int> body)
    {
        CvLines(w, $"""
            {label}:
            s_add_u32 {t}, {j}, {together}
            s_cmp_gt_u32 {t}, {count}
            s_cbranch_scc1 {label}_rest
            """);
        body(together);
        CvLines(w, $"""
            s_mov_b32 {j}, {t}
            s_branch {label}
            {label}_rest:
            """);
        for (int left = together - 1; left > 0; left--)
        {
            CvLines(w, $"""
                s_add_u32 {t}, {j}, {left}
                s_cmp_lg_u32 {t}, {count}
                s_cbranch_scc1 {label}_not{left}
                """);
            body(left);
            CvLines(w, $"""
                s_branch {label}_end
                {label}_not{left}:
                """);
        }

        CvLines(w, $"{label}_end:");
    }

    // output = sum, or sum · σ(sum) (silu_f32's steps) where `silu` is not 0.
    private static void CausalActivation(PointwiseWriter w, string label, string sum, string silu, string output)
    {
        string plain = label + "_plain", share = w.V();
        CvLines(w, $"""
            v_mov_b32_e32 {output}, {sum}
            s_cmp_eq_u32 {silu}, 0
            s_cbranch_scc1 {plain}
            """);
        w.Sigmoid(share, sum);
        CvLines(w, $"""
            v_mul_f32_e32 {output}, {sum}, {share}
            {plain}:
            """);
    }

    // `count` (a uniform scalar) positions of a channel from `from` in `source` to `to` in `target`, a row of channels apart,
    // four in flight; both offsets end past the last. Within one buffer the target lies before the source: a position is read
    // before its place is written over.
    private static void CausalMove(PointwiseWriter w, string label, string count, string source, string from, string target, string to, string row)
    {
        string p = CvScalar(w), t = CvScalar(w);
        CvLines(w, $"s_mov_b32 {p}, 0");
        CausalLoop(w, label, p, t, count, CausalTapsInFlight, together =>
        {
            var values = new string[together];
            for (int u = 0; u < together; u++)
            {
                values[u] = w.V();
                CvLines(w, $"""
                    global_load_dword {values[u]}, {from}, {source}
                    v_add_u32_e32 {from}, {row}, {from}
                    """);
            }

            foreach (string value in values)
            {
                CvLines(w, $"""
                    global_store_dword {to}, {value}, {target}
                    v_add_u32_e32 {to}, {row}, {to}
                    """);
            }
        });
    }
}
