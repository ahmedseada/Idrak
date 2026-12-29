// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Numerics;
using Idrak.Gpu.Abstractions;

namespace Idrak.Gpu.Hip;

// The kernels over weights and caches kept as stored, for any element type that describes its blocks
// (ElementType.Decoder, Encoder): each is written at run time around the type's BlockProgram (GcnBlockEmitter), once for a
// program and a shape choice (GcnStoredKernels). They know blocks of values in bytes, never a type's name. A stored
// matrix is n rows of k values, a row whole bytes from a multiple of its bytes; a lane decodes L values at a time, a block
// (or whole blocks) at a time.
//
// - stored_rows: a few rows of x times the matrix. A lane an output (a stored row), 64 a wave, all walking k together, so
//   the position in the block is one scalar value and the block's own values (its scales) are worked out once a block:
//   decoded values go straight into the rows' FMAs, nothing is stored between. One wave walks all of k in one chain, as
//   matmul_f32 sums; or four waves a quarter each, added in order, as gemv_nn_f32 sums: the same slices, so the same bits
//   as the float32 product over the expanded weights in both cases.
// - stored_tiles: many rows. matmul_f32's shape (blocks of 256 over 64 x 64 outputs, 4 x 4 a lane) with a tile of the
//   matrix decoded into LDS (64 outputs x `depth` of k) for the 64 rows that share it. Also the transposed product (a
//   tile's columns decoded, the sum over the stored rows).
// - Both take their rows and weights from the experts of a launch instead (offsets read on the device).
// - stored_expand: the matrix as [k, n] floats; stored_gather: rows by index (or all, a key/value cache's) as floats.
// - stored_kv_write: rows of floats into blocks (the type's encoder, blocks joined into whole words).
//
// Past k, the tiled product multiplies +0 by -0: a product of -0 leaves every sum as it is, -0 included. matmul_f32 takes
// k in steps of 16 and adds products of +0 up to the next multiple, which turns a sum of -0 into +0; where k is no
// multiple of 16 these kernels add one +0 for it.
internal static partial class GcnKernels
{
    /// <summary>What a stored type's decoding kernel is written from.</summary>
    /// <param name="Program">The block's program, <see cref="BlockProgram.Lanes"/> values at a time.</param>
    /// <param name="Unaligned">Words read from any byte (<see cref="GcnBlockEmitter"/>).</param>
    /// <param name="Scales">Each value times its scale.</param>
    /// <param name="Zeros">Minus its zero point first.</param>
    /// <param name="ColumnScales">Scales that change along k (every multiple of the program's lanes at the most often).</param>
    /// <param name="WholeBlocks">A walk along the rows reads each block's bytes once (<see cref="ReadOnce"/> says where it can).</param>
    internal sealed record StoredForm(BlockProgram Program, bool Unaligned, bool Scales = false, bool Zeros = false, bool ColumnScales = false, bool WholeBlocks = false);

    /// <summary>What a tiled stored product multiplies.</summary>
    internal enum StoredTile : byte
    {
        /// <summary>y [m, n] = x [m, k] · W.</summary>
        Product,

        /// <summary>The same for each expert's rows, plus its bias.</summary>
        Experts,

        /// <summary>dx [m, k] += g [m, n] · Wᵀ.</summary>
        Transposed,
    }

    /// <summary>Lanes of a wave: a few-row block's outputs, a tile's outputs in each direction.</summary>
    internal const int StoredWave = 64;

    /// <summary>k that matmul_f32's sums are rounded up to (its tile's depth): past a k that is no multiple, sums of -0 become +0.</summary>
    internal const int StoredSumStep = MatMulDepth;

    private static readonly string[] StoredScaleValues = ["rowbytes", "scalerows", "scalecols", "scaleblock"];

    /// <summary>stored_rows' and stored_tiles' arguments.</summary>
    internal static IReadOnlyList<GcnArgument> StoredProductArguments { get; } =
        RowArgumentList(["x", "weight", "scales", "zeros", "tables", "y"], ["m", "n", "k", .. StoredScaleValues]);

    /// <summary>stored_expand's arguments.</summary>
    internal static IReadOnlyList<GcnArgument> StoredExpandArguments { get; } =
        RowArgumentList(["weight", "scales", "zeros", "tables", "w"], ["n", "k", "piece", .. StoredScaleValues]);

    /// <summary>stored_gather's arguments (indices 0: the rows in order).</summary>
    internal static IReadOnlyList<GcnArgument> StoredGatherArguments { get; } =
        RowArgumentList(["weight", "scales", "zeros", "tables", "indices", "y"], ["rows", "dim", "chunks", "total", .. StoredScaleValues]);

    /// <summary>stored_kv_write's arguments.</summary>
    internal static IReadOnlyList<GcnArgument> StoredWriteArguments { get; } =
        RowArgumentList(["source", "cache", "position", "tables"], ["steps", "capacity", "dim", "words", "chunks", "total", "lastmask"]);

    // Bytes of an expert launch's arguments before its experts' addresses (a multiple of 8), and bytes of one expert's.
    private const int StoredExpertTable = 72, StoredExpertSlot = 32;

    /// <summary>The expert products' arguments: those they share, then each expert's weight, scales, zeros and bias (0 for none).</summary>
    internal static IReadOnlyList<GcnArgument> StoredExpertArguments { get; } =
    [
        .. RowArgumentList(["x", "offsets", "tables", "y"], ["k", "n", "first", "experts", "least", "most", .. StoredScaleValues]),
        .. Enumerable.Range(0, 4 * ExpertsPerLaunch).Select(i => GcnArgument.Buffer(StoredExpertTable + 8 * i,
            string.Create(CultureInfo.InvariantCulture, $"{(i % 4 == 0 ? "weight" : i % 4 == 1 ? "scales" : i % 4 == 2 ? "zeros" : "bias")}{i / 4}"))),
    ];

    /// <summary>The LDS a tiled stored product declares: 64 rows of x and 64 outputs of the matrix, `depth` of k each.</summary>
    internal static int StoredTileLdsBytes(int depth) => 2 * 4 * StoredWave * depth;

    // ---- Shared parts ------------------------------------------------------------------------------------------------

    private static string StoredText(FormattableString text) => text.ToString(CultureInfo.InvariantCulture);

    private static string PairLo(string pair) => ProductWriter.Lo(pair);

    private static string PairHi(string pair) => ProductWriter.Hi(pair);

    private static bool IsScalar(string register) => register.StartsWith("%s", StringComparison.Ordinal);

    // x / divisor for a register x below 2^30 and a constant: a shift, or the high half of a product with 2^(30 + l) / d
    // rounded up (l = ⌈log2 d⌉), exact for such x.
    private static string DividedBy(IGcnText w, string x, int divisor)
    {
        if (divisor == 1)
        {
            return x;
        }

        bool scalar = IsScalar(x);
        string q = scalar ? w.S() : w.V();
        int log = BitOperations.Log2((uint)divisor);
        if (BitOperations.IsPow2(divisor))
        {
            w.L(scalar ? (FormattableString)$"s_lshr_b32 {q}, {x}, {log}" : $"v_lshrrev_b32_e32 {q}, {log}, {x}");
            return q;
        }

        int l = log + 1;
        ulong multiplier = ((1UL << (30 + l)) + (ulong)divisor - 1) / (ulong)divisor;
        string high = scalar ? w.S() : w.V(), m = w.S();
        w.L($"s_mov_b32 {m}, 0x{multiplier:x}");
        w.L(scalar ? (FormattableString)$"s_mul_hi_u32 {high}, {x}, {m}" : $"v_mul_hi_u32 {high}, {x}, {m}");
        w.L(scalar ? (FormattableString)$"s_lshr_b32 {q}, {high}, {l - 2}" : $"v_lshrrev_b32_e32 {q}, {l - 2}, {high}");
        return q;
    }

    // x · factor (32 bits) for a register and a constant.
    private static string TimesConstant(IGcnText w, string x, int factor)
    {
        if (factor == 1)
        {
            return x;
        }

        bool scalar = IsScalar(x);
        string p = scalar ? w.S() : w.V();
        if (BitOperations.IsPow2(factor))
        {
            int log = BitOperations.Log2((uint)factor);
            w.L(scalar ? (FormattableString)$"s_lshl_b32 {p}, {x}, {log}" : $"v_lshlrev_b32_e32 {p}, {log}, {x}");
        }
        else if (scalar)
        {
            w.L($"s_mul_i32 {p}, {x}, {factor}");
        }
        else
        {
            string f = w.S();
            w.L($"s_mov_b32 {f}, {factor}");
            w.L($"v_mul_lo_u32 {p}, {x}, {f}");
        }

        return p;
    }

    // Where position x of a stored row (a register, a multiple of the lanes) lies: its block's byte in the row, and its
    // place in the block ("" where the program always starts at the block's first value).
    private static (string Bytes, string Index) BlockOf(IGcnText w, string x, BlockProgram program)
    {
        string block = DividedBy(w, x, program.BlockValues), bytes = TimesConstant(w, block, program.BlockBytes);
        if (program.BlockValues == program.Lanes)
        {
            return (bytes, "");
        }

        string first = TimesConstant(w, block, program.BlockValues);
        bool scalar = IsScalar(x);
        string index = scalar ? w.S() : w.V();
        w.L(scalar ? (FormattableString)$"s_sub_u32 {index}, {x}, {first}" : $"v_sub_u32_e32 {index}, {x}, {first}");
        return (bytes, index);
    }

    private static uint MostIndex(BlockProgram program) => (uint)(program.BlockValues - program.Lanes);

    // The most instructions of a program one kernel writes out for its positions: an instruction is 8 bytes at most with its
    // constant, and every family's instruction cache holds 32 KB, half of it left to the rest of the kernel.
    private const int MostWrittenOut = 2048;

    /// <summary>
    /// The program at each place in its block, for a kernel whose lanes all decode at the same one and that writes each
    /// <paramref name="copies"/> times: where several of the type's blocks are joined and still take more than one step (3 values a
    /// block, 8 at a time), which block a value lies in is then a constant, not worked out a lane at a time. Null where that is
    /// not so, or where it would be too long: the kernel then keeps the place in a register.
    /// </summary>
    internal static BlockProgram[]? WrittenOut(BlockProgram program, int copies) =>
        copies < 1 || program.JoinedBlocks == 1 ? null : AtEachPlace(program, MostWrittenOut / copies);

    // The bytes of a block a walk along the rows holds at most (64 words a lane, a quarter of its registers), and the
    // instructions of a program it writes out: a walk writes little else, so all but a part of an instruction cache is its own
    // (a program's instruction is about 6 bytes there).
    private const int MostHeldBytes = 256, MostWalked = 2 * MostWrittenOut;

    /// <summary>
    /// The program at each place in its block, for a walk along the rows that reads a block's bytes once, before its first
    /// step, and holds them until its last: a block that takes several steps is otherwise read again at each of them, a lane's
    /// cache lines gone in between (a wave of 64 rows fills a first-level cache with one block of each). Null where a block is
    /// one step, is too long to hold, or is too long a text.
    /// </summary>
    internal static BlockProgram[]? ReadOnce(BlockProgram program) =>
        program.Lanes > 1 && program.BlockBytes <= MostHeldBytes ? AtEachPlace(program, MostWalked) : null;

    private static BlockProgram[]? AtEachPlace(BlockProgram program, int most)
    {
        long steps = program.BlockValues / program.Lanes;
        if (steps == 1 || steps * program.Lanes > most)
        {
            return null;
        }

        var written = new BlockProgram[steps];
        long total = 0;
        for (int s = 0; s < written.Length; s++)
        {
            written[s] = program.At(s * program.Lanes);
            total += written[s].Instructions.Length;
        }

        return total <= most ? written : null;
    }

    /// <summary>The times a tile's kernel writes a program of <paramref name="lanes"/> values: its steps along a wave's quarter of the depth.</summary>
    internal static int TileSteps(int depth, int lanes) => depth / 4 / lanes;

    /// <summary>
    /// The times the transposed product's kernel does, with a wave's lanes a stored row each and all at one place of theirs: 0 for a
    /// tile of fewer rows than a wave has lanes.
    /// </summary>
    internal static int TransposedSteps(int depth, int lanes) => depth >= StoredWave ? depth / lanes / 4 : 0;

    // `count` words from a scalar address into adjacent scalar registers.
    private static void LoadScalars(IGcnText w, int first, int count, string from, int bytes)
    {
        for (int done = 0; done < count;)
        {
            int take = count - done >= 8 ? 8 : count - done >= 4 ? 4 : count - done >= 2 ? 2 : 1;
            string target = take == 1 ? StoredText($"%s{first + done}") : StoredText($"%s[{first + done}:{first + done + take - 1}]");
            w.L($"s_load_dword{(take == 1 ? "" : StoredText($"x{take}"))} {target}, {from}, 0x{bytes + 4 * done:x}");
            done += take;
        }
    }

    // The scales of a matrix and how a kernel finds them: scales[row / scalerows · scalecols + column / scaleblock].
    private sealed class StoredScaleReader(ProductWriter w, StoredForm form, string scales, string zeros)
    {
        private readonly string _byRows = form.Scales ? w.Reciprocal(w.Scalar("scalerows")) : "";
        private readonly string _byColumns = form is { Scales: true, ColumnScales: true } ? w.Reciprocal(w.Scalar("scaleblock")) : "";

        /// <summary>The first scale of stored row <paramref name="row"/> (a vector register), as an element's index.</summary>
        public string Row(string row)
        {
            var (group, _) = w.DivMod(row, w.Scalar("scalerows"), _byRows);
            string at = w.V();
            w.L($"v_mul_lo_u32 {at}, {group}, {w.Scalar("scalecols")}");
            return at;
        }

        /// <summary>The scales' column of position <paramref name="column"/> (any register), in a vector register.</summary>
        public string Column(string column) => w.DivMod(column, w.Scalar("scaleblock"), _byColumns).Quotient;

        /// <summary>A lane's scale and zero point at element <paramref name="row"/> + <paramref name="column"/> ("" for the row's only one).</summary>
        public (string Scale, string Zero) Load(string row, string column)
        {
            string bytes = w.V(), scale = w.V(), zero = form.Zeros ? w.V() : "";
            if (column.Length > 0)
            {
                string at = w.V();
                w.L($"v_add_u32_e32 {at}, {column}, {row}");
                row = at;
            }

            w.L($"v_lshlrev_b32_e32 {bytes}, 2, {row}");
            Read(bytes, scale, zero);
            return (scale, zero);
        }

        public void Read(string bytes, string scale, string zero)
        {
            w.L($"global_load_dword {scale}, {bytes}, {scales}");
            if (zero.Length > 0)
            {
                w.L($"global_load_dword {zero}, {bytes}, {zeros}");
            }
        }

        /// <summary>(value - zero) · scale, each operation rounded alone, in a fresh register.</summary>
        public string Apply(string value, (string Scale, string Zero) by)
        {
            if (by.Scale.Length == 0)
            {
                return value;
            }

            string scaled = w.V();
            if (by.Zero.Length > 0)
            {
                string moved = w.V();
                w.L($"v_sub_f32_e32 {moved}, {value}, {by.Zero}");
                value = moved;
            }

            w.L($"v_mul_f32_e32 {scaled}, {value}, {by.Scale}");
            return scaled;
        }
    }

    // A walk along k's scales: loaded where it starts, then at each multiple of scaleblock.
    private sealed class StoredScaleWalk(ProductWriter w, StoredForm form, StoredScaleReader reader, string row)
    {
        private readonly string _at = form.ColumnScales ? w.V() : "", _next = form.ColumnScales ? w.S() : "";
        private (string Scale, string Zero) _by = ("", "");

        public void Begin(string start)
        {
            if (!form.Scales)
            {
                return;
            }

            if (!form.ColumnScales)
            {
                _by = reader.Load(row, "");
                return;
            }

            string column = reader.Column(start), first = w.S(), sum = w.V();
            w.L($"v_readfirstlane_b32 {first}, {column}");
            w.L($"s_add_u32 {_next}, {first}, 1");
            w.L($"s_mul_i32 {_next}, {_next}, {w.Scalar("scaleblock")}");
            w.L($"v_add_u32_e32 {sum}, {first}, {row}");
            w.L($"v_lshlrev_b32_e32 {_at}, 2, {sum}");
            _by = (w.V(), form.Zeros ? w.V() : "");
            reader.Read(_at, _by.Scale, _by.Zero);
        }

        public void Step(string position)
        {
            if (!form.ColumnScales)
            {
                return;
            }

            string same = w.NewLabel();
            w.L($"s_cmp_lt_u32 {position}, {_next}");
            w.L($"s_cbranch_scc1 {same}");
            w.L($"v_add_u32_e32 {_at}, 4, {_at}");
            w.L($"s_add_u32 {_next}, {_next}, {w.Scalar("scaleblock")}");
            reader.Read(_at, _by.Scale, _by.Zero);
            w.Label(same);
        }

        public string Apply(string value) => reader.Apply(value, _by);
    }

    // What a walk along the stored rows does beside decoding: before the first step, at a step's start (its loads can go
    // with the block's), before a lane's value, with each value, and after a step.
    private sealed record StoredSteps(Action<int, string> Use)
    {
        public Action<string>? Begin { get; init; }

        public Action<string>? Step { get; init; }

        public Action<int>? Before { get; init; }

        public Action? Next { get; init; }
    }

    // Positions [start, end) of the stored rows at `from` + each lane's `offset`, a wave's lanes together, L values a step
    // (start, end: scalar registers, multiples of L; start "0" for the row's own start). `once`: each block's bytes read once
    // (ReadOnce). `whole`: whole blocks of the program.
    private static void StoredWalk(IGcnText w, BlockProgram program, bool unaligned, bool once, string tables, string from, string offset, string start, string end, StoredSteps steps,
        bool whole = false)
    {
        var held = once ? ReadOnce(program) : null;
        if ((held ?? WrittenOut(program, 1)) is { } places)
        {
            StoredWalkWritten(w, program, places, unaligned, held is not null, tables, from, offset, start, end, steps, whole);
            return;
        }

        int lanes = program.Lanes;
        bool many = program.BlockValues > lanes;
        string position = w.S(), at = w.SPair(), index = many ? w.S() : "";
        string block = w.NewLabel(), step = w.NewLabel(), done = w.NewLabel();
        w.L($"s_mov_b32 {position}, {start}");
        w.L($"s_cmp_ge_u32 {position}, {end}");
        w.L($"s_cbranch_scc1 {done}");
        if (start == "0")
        {
            w.L($"s_mov_b64 {at}, {from}");
            if (many)
            {
                w.L($"s_mov_b32 {index}, 0");
            }
        }
        else
        {
            var (bytes, first) = BlockOf(w, start, program);
            w.L($"s_add_u32 {PairLo(at)}, {PairLo(from)}, {bytes}");
            w.L($"s_addc_u32 {PairHi(at)}, {PairHi(from)}, 0");
            if (many)
            {
                w.L($"s_mov_b32 {index}, {first}");
            }
        }

        var emitter = new GcnBlockEmitter(w, tables, program.Tables, unaligned) { Place = new(at, offset, index, MostIndex: MostIndex(program)) };
        emitter.Begin();
        steps.Begin?.Invoke(position);
        w.Label(block);
        var shared = program.EmitBlock(emitter);
        var values = program.EmitValues(emitter, shared);
        if (many)
        {
            emitter.Write(GcnBlockEmitter.ReadPerBlock(shared, values));
            w.Label(step);
        }

        steps.Step?.Invoke(position);
        emitter.Write(values, steps.Use, steps.Before);
        w.L($"s_add_u32 {position}, {position}, {lanes}");
        steps.Next?.Invoke();
        if (many)
        {
            w.L($"s_cmp_ge_u32 {position}, {end}");
            w.L($"s_cbranch_scc1 {done}");
            w.L($"s_add_u32 {index}, {index}, {lanes}");
            w.L($"s_cmp_lt_u32 {index}, {program.BlockValues}");
            w.L($"s_cbranch_scc1 {step}");
            w.L($"s_mov_b32 {index}, 0");
        }

        w.L($"s_add_u32 {PairLo(at)}, {PairLo(at)}, {program.BlockBytes}");
        w.L($"s_addc_u32 {PairHi(at)}, {PairHi(at)}, 0");
        w.L($"s_cmp_lt_u32 {position}, {end}");
        w.L($"s_cbranch_scc1 {block}");
        w.Label(done);
    }

    // The same walk with each place in the block written out: the loop is over blocks, the first one entered at the place
    // `start` lies at. `once`: a block's bytes are read as it starts, whichever place that is.
    private static void StoredWalkWritten(IGcnText w, BlockProgram program, BlockProgram[] places, bool unaligned, bool once, string tables, string from, string offset, string start,
        string end, StoredSteps steps, bool whole)
    {
        string position = w.S(), at = w.SPair(), block = w.NewLabel(), within = w.NewLabel(), done = w.NewLabel(), index = "";
        var enter = Array.ConvertAll(places, _ => w.NewLabel());                // a place's own basic block: its loads take the last one's registers
        w.L($"s_mov_b32 {position}, {start}");
        w.L($"s_cmp_ge_u32 {position}, {end}");
        w.L($"s_cbranch_scc1 {done}");
        if (start == "0")
        {
            w.L($"s_mov_b64 {at}, {from}");
        }
        else
        {
            (string bytes, index) = BlockOf(w, start, program);
            w.L($"s_add_u32 {PairLo(at)}, {PairLo(from)}, {bytes}");
            w.L($"s_addc_u32 {PairHi(at)}, {PairHi(from)}, 0");
        }

        var emitter = new GcnBlockEmitter(w, tables, program.Tables, unaligned) { Place = new(at, offset) };
        emitter.Begin();
        steps.Begin?.Invoke(position);
        GcnBlockNode[] Values(BlockProgram place) => place.EmitValues(emitter, place.EmitBlock(emitter));
        w.Label(block);
        if (once)
        {
            emitter.ReadBlock([.. places.SelectMany(Values)]);
        }

        bool inside = index.Length > 0 && !whole;
        if (inside)
        {
            w.L($"s_cmp_lg_u32 {index}, 0");
            w.L($"s_cbranch_scc1 {within}                    ; the first block only");
        }

        for (int p = 0; p < places.Length; p++)
        {
            if (p > 0)
            {
                w.Label(enter[p]);
            }

            steps.Step?.Invoke(position);
            emitter.Write(Values(places[p]), steps.Use, steps.Before);
            w.L($"s_add_u32 {position}, {position}, {program.Lanes}");
            steps.Next?.Invoke();
            if (!whole && p + 1 < places.Length)
            {
                w.L($"s_cmp_ge_u32 {position}, {end}");
                w.L($"s_cbranch_scc1 {done}");
            }
        }

        w.L($"s_add_u32 {PairLo(at)}, {PairLo(at)}, {program.BlockBytes}");
        w.L($"s_addc_u32 {PairHi(at)}, {PairHi(at)}, 0");
        w.L($"s_cmp_lt_u32 {position}, {end}");
        w.L($"s_cbranch_scc1 {block}");
        if (inside)
        {
            string first = w.S();
            w.L($"s_branch {done}");
            w.Label(within);
            w.L($"s_mov_b32 {first}, {index}");
            w.L($"s_mov_b32 {index}, 0");
            for (int p = 1; p + 1 < places.Length; p++)
            {
                w.L($"s_cmp_eq_u32 {first}, {p * program.Lanes}");
                w.L($"s_cbranch_scc1 {enter[p]}");
            }

            w.L($"s_branch {enter[^1]}");
        }

        w.Label(done);
    }

    // The rows a block takes: from the grid, or from the experts of the launch.
    private sealed record StoredOperands(string First, string End, string Weight, string Scales, string Zeros, string Bias);

    // The rows of this block's tile (`tile` rows, a power of two): tile workgroup_id_y of the experts' tiles counted in
    // order, those with fewer than `least` or more than `most` rows left out (the launch of the other kernel takes them).
    // A block past the last tile ends.
    private static StoredOperands StoredExpert(ProductWriter w, int tile)
    {
        string at = w.Offset64(w.Pointer("offsets"), w.Scalar("first")), left = w.S(), start = w.S(), end = w.S(), e = w.S(), count = w.S(), tiles = w.S(), t = w.S();
        w.L($"s_load_dword {start}, {at}, 0x0");
        w.L($"s_mov_b32 {left}, {w.GroupY}");
        w.L($"s_mov_b32 {e}, 0");
        w.Label(".Lexpert");
        w.L($"s_cmp_ge_u32 {e}, {w.Scalar("experts")}");
        w.L($"s_cbranch_scc1 .Ldone");
        w.L($"s_load_dword {end}, {at}, 0x4");
        w.L($"s_sub_u32 {count}, {end}, {start}");
        w.L($"s_add_u32 {tiles}, {count}, {tile - 1}");
        w.L($"s_lshr_b32 {tiles}, {tiles}, {BitOperations.Log2((uint)tile)}");
        w.L($"s_cmp_lt_u32 {count}, {w.Scalar("least")}");
        w.L($"s_cselect_b32 {tiles}, 0, {tiles}");
        w.L($"s_cmp_gt_u32 {count}, {w.Scalar("most")}");
        w.L($"s_cselect_b32 {tiles}, 0, {tiles}");
        w.L($"s_cmp_lt_u32 {left}, {tiles}");
        w.L($"s_cbranch_scc1 .Lfound");
        w.L($"s_sub_u32 {left}, {left}, {tiles}");
        w.L($"s_mov_b32 {start}, {end}");
        w.L($"s_add_u32 {e}, {e}, 1");
        w.Add64(at, "4");
        w.L($"s_branch .Lexpert");
        w.Label(".Lfound");
        string first = w.S(), entry = w.SPair();
        w.L($"s_lshl_b32 {first}, {left}, {BitOperations.Log2((uint)tile)}");
        w.L($"s_add_u32 {first}, {start}, {first}");
        w.L($"s_lshl_b32 {t}, {e}, {BitOperations.Log2(StoredExpertSlot)}");
        w.L($"s_add_u32 {t}, {t}, {StoredExpertTable}");
        w.L($"s_add_u32 {PairLo(entry)}, s0, {t}               ; the arguments' address is s[0:1]");
        w.L($"s_addc_u32 {PairHi(entry)}, s1, 0");
        int pointers = w.SRange(8);
        w.L($"s_load_dwordx8 %s[{pointers}:{pointers + 7}], {entry}, 0x0");
        string Pair(int i) => StoredText($"%s[{pointers + 2 * i}:{pointers + 2 * i + 1}]");
        return new(first, end, Pair(0), Pair(1), Pair(2), Pair(3));
    }

    private static StoredOperands StoredGrid(ProductWriter w, int tile)
    {
        string first = w.S();
        w.L($"s_mul_i32 {first}, {w.GroupY}, {tile}");
        return new(first, w.Scalar("m"), w.Pointer("weight"), w.Pointer("scales"), w.Pointer("zeros"), "");
    }

    // pointer + row · stride (bytes, both 32-bit scalars), 64-bit, in a fresh pair.
    private static string RowAddress(ProductWriter w, string pointer, string row, string stride)
    {
        string pair = w.SPair();
        w.L($"s_mul_i32 {PairLo(pair)}, {row}, {stride}");
        w.L($"s_mul_hi_u32 {PairHi(pair)}, {row}, {stride}");
        w.L($"s_add_u32 {PairLo(pair)}, {PairLo(pointer)}, {PairLo(pair)}");
        w.L($"s_addc_u32 {PairHi(pair)}, {PairHi(pointer)}, {PairHi(pair)}");
        return pair;
    }

    // ---- Few rows ----------------------------------------------------------------------------------------------------

    // Values of x a few-row block reads into scalar registers in one basic block (of the hundred or so a family has).
    private const int MostInputs = 32;

    /// <summary>
    /// y = x · W for up to <paramref name="rows"/> rows of x (the rows past m read the last one and store nothing), decoded as
    /// they multiply. <paramref name="slices"/>: 1 (a block of one wave, one chain over k) or 4 (four waves, gemv_nn_f32's
    /// slices and sums). <paramref name="inputs"/>: the values of a row of x read at a time (a power of two up to the lanes).
    /// </summary>
    internal static GcnKernelSource StoredRowsProduct(StoredForm form, int rows, int slices, int inputs, bool experts)
    {
        var program = form.Program;
        int lanes = program.Lanes;
        var w = new ProductWriter("stored_rows");
        const int rowArea = 4 * StoredWave;
        w.Head(experts ? StoredExpertArguments : StoredProductArguments, slices * StoredWave, lds: slices == 1 ? 0 : slices * rowArea * rows, workgroupIds: 2,
            loadDwords: experts ? StoredExpertTable / 4 : -1);
        string n = w.Scalar("n"), k = w.Scalar("k"), rowBytes = w.Scalar("rowbytes");
        string first = w.S(), last = w.S(), lane = w.V(), wave = w.S(), t = w.S();
        w.L($"s_lshl_b32 {first}, {w.GroupX}, 6                  ; the block's outputs: 64 stored rows, a lane each");
        w.L($"s_sub_u32 {last}, {n}, {first}");
        w.L($"s_sub_u32 {last}, {last}, 1");
        w.L($"v_and_b32_e32 {lane}, 63, {w.Tid}");
        w.L($"v_min_u32_e32 {lane}, {last}, {lane}                ; the lanes past the last output do its work again");
        w.L($"v_readfirstlane_b32 {t}, {w.Tid}");
        w.L($"s_lshr_b32 {wave}, {t}, 6");
        var from = experts ? StoredExpert(w, rows) : StoredGrid(w, rows);

        // This wave's part of k.
        string start = "0", end = k;
        if (slices > 1)
        {
            string slice = w.S();
            (start, end) = (w.S(), w.S());
            w.L($"s_add_u32 {slice}, {k}, 15");
            w.L($"s_lshr_b32 {slice}, {slice}, 4");
            w.L($"s_lshl_b32 {slice}, {slice}, 2                    ; ⌈k / 16⌉ · 4, as gemv_nn_f32");
            w.L($"s_mul_i32 {start}, {wave}, {slice}");
            w.L($"s_add_u32 {end}, {start}, {slice}");
            w.L($"s_min_u32 {end}, {end}, {k}");
        }

        string matrix = RowAddress(w, from.Weight, first, rowBytes), offset = w.V(), lastRow = w.S(), inputBytes = w.S();
        w.L($"v_mul_lo_u32 {offset}, {lane}, {rowBytes}");
        w.L($"s_sub_u32 {lastRow}, {from.End}, 1");
        w.L($"s_lshl_b32 {inputBytes}, {k}, 2");
        var acc = new string[rows];
        var x = new string[rows];
        for (int i = 0; i < rows; i++)
        {
            string row = w.S();
            w.L($"s_add_u32 {row}, {from.First}, {i}");
            w.L($"s_min_u32 {row}, {row}, {lastRow}");
            x[i] = RowAddress(w, w.Pointer("x"), row, inputBytes);
            if (slices > 1)
            {
                w.Add64Pair(x[i], w.Bytes64(start));
            }

            acc[i] = w.V();
            w.L($"v_mov_b32_e32 {acc[i]}, 0");
        }

        string stored = w.V();
        w.L($"v_add_u32_e32 {stored}, {first}, {lane}");
        var reader = new StoredScaleReader(w, form, from.Scales, from.Zeros);
        var scales = new StoredScaleWalk(w, form, reader, form.Scales ? reader.Row(stored) : "");
        var held = new int[lanes / inputs, rows];
        int loaded = 0;
        void Inputs(int part)
        {
            // No two loads of a basic block share a register: a new one every so many, or a long step runs out of them.
            if ((loaded += rows * inputs) > MostInputs)
            {
                w.Label(w.NewLabel());
                loaded = rows * inputs;
            }

            for (int i = 0; i < rows; i++)
            {
                held[part, i] = w.SRange(inputs);
                LoadScalars(w, held[part, i], inputs, x[i], 4 * part * inputs);
            }
        }

        StoredWalk(w, program, form.Unaligned, form.WholeBlocks, w.Pointer("tables"), matrix, offset, start, end, new((e, value) =>
        {
            string weight = scales.Apply(value);
            for (int i = 0; i < rows; i++)
            {
                w.L($"v_fma_f32 {acc[i]}, %s{held[e / inputs, i] + e % inputs}, {weight}, {acc[i]}");
            }
        })
        {
            Begin = scales.Begin,
            Step = position =>
            {
                scales.Step(position);
                Inputs(0);
            },
            Before = e =>
            {
                // The inputs a part ahead, so they are there when their weights are.
                if (e % inputs == 0 && e / inputs + 1 < lanes / inputs)
                {
                    Inputs(e / inputs + 1);
                }
            },
            Next = () =>
            {
                foreach (string pointer in x)
                {
                    w.Add64(pointer, StoredText($"{4 * lanes}"));
                }
            },
        }, whole: slices == 1);

        if (slices > 1)
        {
            // The slices' sums added in order by the first wave, as gemv_nn_f32.
            string slot = w.V(), own = w.V();
            w.L($"v_and_b32_e32 {own}, 63, {w.Tid}");
            w.L($"v_lshlrev_b32_e32 {own}, 2, {own}");
            w.L($"s_mul_i32 {t}, {wave}, {rowArea * rows}");
            w.L($"v_add_u32_e32 {slot}, {t}, {own}");
            for (int i = 0; i < rows; i++)
            {
                w.L($"ds_write_b32 {slot}, {acc[i]}{ProductWriter.Offset(rowArea * i)}");
            }

            w.L($"s_barrier");
            w.L($"s_cmp_lg_u32 {wave}, 0");
            w.L($"s_cbranch_scc1 .Ldone");
            var parts = new string[slices, rows];
            for (int s = 1; s < slices; s++)
            {
                for (int i = 0; i < rows; i++)
                {
                    parts[s, i] = w.V();
                    w.L($"ds_read_b32 {parts[s, i]}, {own}{ProductWriter.Offset(rowArea * (rows * s + i))}");
                }
            }

            for (int i = 0; i < rows; i++)
            {
                for (int s = 1; s < slices; s++)
                {
                    w.L($"v_add_f32_e32 {acc[i]}, {acc[i]}, {parts[s, i]}");
                }
            }
        }
        else if (!experts)
        {
            AddZeroPastStep(w, k, acc);
        }

        string column = w.V(), outputBytes = w.S();
        w.L($"v_lshlrev_b32_e32 {column}, 2, {stored}");
        w.L($"s_lshl_b32 {outputBytes}, {n}, 2");
        if (experts)
        {
            AddBias(w, from.Bias, column, acc);
        }

        for (int i = 0; i < rows; i++)
        {
            string row = w.S();
            w.L($"s_add_u32 {row}, {from.First}, {i}");
            if (i > 0)
            {
                w.L($"s_cmp_ge_u32 {row}, {from.End}");
                w.L($"s_cbranch_scc1 .Ldone");
            }

            w.L($"global_store_dword {column}, {acc[i]}, {RowAddress(w, w.Pointer("y"), row, outputBytes)}");
        }

        w.Label(".Ldone");
        w.L($"s_endpgm");
        return w.Source();
    }

    // matmul_f32's products of +0 past a k that is no multiple of its step.
    private static void AddZeroPastStep(ProductWriter w, string k, string[] sums)
    {
        string rest = w.S(), whole = w.NewLabel();
        w.L($"s_and_b32 {rest}, {k}, {StoredSumStep - 1}");
        w.L($"s_cmp_eq_u32 {rest}, 0");
        w.L($"s_cbranch_scc1 {whole}");
        foreach (string sum in sums)
        {
            w.L($"v_add_f32_e32 {sum}, 0, {sum}");
        }

        w.Label(whole);
    }

    // + bias[column] (a pair of 0: none) to every sum.
    private static void AddBias(ProductWriter w, string bias, string columnBytes, string[] sums)
    {
        string none = w.NewLabel(), value = w.V();
        w.L($"s_cmp_eq_u64 {bias}, 0");
        w.L($"s_cbranch_scc1 {none}");
        w.L($"global_load_dword {value}, {columnBytes}, {bias}");
        foreach (string sum in sums)
        {
            w.L($"v_add_f32_e32 {sum}, {sum}, {value}");
        }

        w.Label(none);
    }

    // ---- Many rows ---------------------------------------------------------------------------------------------------

    /// <summary>
    /// The product 64 x 64 outputs a block, the matrix decoded into LDS <paramref name="depth"/> of the sum's length at a time (a
    /// power of two, 16 at least and four times the lanes at least).
    /// </summary>
    internal static GcnKernelSource StoredTiles(StoredForm form, int depth, StoredTile kind)
    {
        var program = form.Program;
        bool experts = kind == StoredTile.Experts, transposed = kind == StoredTile.Transposed;
        var w = new ProductWriter("stored_tiles");
        w.Head(experts ? StoredExpertArguments : StoredProductArguments, MatMulThreads, lds: StoredTileLdsBytes(depth), workgroupIds: 2,
            loadDwords: experts ? StoredExpertTable / 4 : -1);

        // Outputs along `across`, sums along `along`: n and k, the other way round for the transposed product.
        string across = w.Scalar(transposed ? "k" : "n"), along = w.Scalar(transposed ? "n" : "k"), rowBytes = w.Scalar("rowbytes");
        string first = w.S(), t = w.S();
        w.L($"s_lshl_b32 {first}, {w.GroupX}, 6");
        var from = experts ? StoredExpert(w, StoredWave) : StoredGrid(w, StoredWave);
        int matrixLds = StoredTileLdsBytes(depth) / 2, reads = 4 * StoredWave * depth / (4 * MatMulThreads);

        // x's loads: lane tid reads k t0 + tid mod depth of the rows tid / depth + q · 256 / depth. The rows past the last
        // read it again (their outputs are not stored).
        string inputBytes = w.S(), lastRow = w.S(), kk = w.V(), row0 = w.V(), slot0 = w.V();
        int logDepth = BitOperations.Log2((uint)depth), rowsApart = MatMulThreads / depth;
        w.L($"s_lshl_b32 {inputBytes}, {along}, 2");
        w.L($"s_sub_u32 {lastRow}, {from.End}, {from.First}");
        w.L($"s_sub_u32 {lastRow}, {lastRow}, 1");
        w.L($"v_and_b32_e32 {kk}, {depth - 1}, {w.Tid}");
        w.L($"v_lshrrev_b32_e32 {row0}, {logDepth}, {w.Tid}");
        w.L($"v_lshl_add_u32 {slot0}, {kk}, 6, {row0}");
        w.L($"v_lshlrev_b32_e32 {slot0}, 2, {slot0}");
        var inputAt = new string[reads];
        for (int q = 0; q < reads; q++)
        {
            string row = w.V();
            inputAt[q] = w.V();
            w.L($"v_add_u32_e32 {row}, {q * rowsApart}, {row0}");
            w.L($"v_min_u32_e32 {row}, {lastRow}, {row}");
            w.L($"v_mul_lo_u32 {inputAt[q]}, {row}, {inputBytes}");
        }

        string inputs = RowAddress(w, w.Pointer("x"), from.First, inputBytes);
        var matrix = transposed ? new StoredColumns(w, form, from, first, matrixLds, depth) : (IStoredTileMatrix)new StoredRowsOfK(w, form, from, first, matrixLds, depth);

        var acc = new string[16];
        for (int i = 0; i < acc.Length; i++)
        {
            acc[i] = w.V();
            w.L($"v_mov_b32_e32 {acc[i]}, 0");
        }

        string tx = w.V(), ty = w.V(), aRead = w.V(), bRead = w.V(), minusZero = w.S(), t0 = w.S();
        w.L($"v_and_b32_e32 {tx}, 15, {w.Tid}");
        w.L($"v_lshrrev_b32_e32 {ty}, 4, {w.Tid}");
        w.L($"v_lshlrev_b32_e32 {aRead}, 4, {ty}");
        w.L($"v_lshlrev_b32_e32 {bRead}, 4, {tx}");
        w.L($"s_mov_b32 {minusZero}, 0x80000000");
        w.L($"s_mov_b32 {t0}, 0");
        w.Label(".Ltile");
        w.L($"s_cmp_ge_u32 {t0}, {along}");
        w.L($"s_cbranch_scc1 .Lstore");
        string left = w.S(), inside = w.SPair(), clamped = w.V(), fill = w.V();
        w.L($"s_sub_u32 {left}, {along}, {t0}                    ; what is left of the sums");
        w.L($"v_cmp_gt_u32_e64 {inside}, {left}, {kk}");
        w.L($"s_sub_u32 {t}, {left}, 1");
        w.L($"v_min_u32_e32 {clamped}, {t}, {kk}");
        w.L($"v_lshlrev_b32_e32 {clamped}, 2, {clamped}");
        w.L($"v_mov_b32_e32 {fill}, {minusZero}");
        var read = new string[reads];
        for (int q = 0; q < reads; q++)
        {
            string at = w.V();
            read[q] = w.V();
            w.L($"v_add_u32_e32 {at}, {inputAt[q]}, {clamped}");
            w.L($"global_load_dword {read[q]}, {at}, {inputs}");
        }

        matrix.Decode(t0, left);
        for (int q = 0; q < reads; q++)
        {
            string value = w.V();
            w.L($"v_cndmask_b32_e64 {value}, {fill}, {read[q]}, {inside}");
            w.L($"ds_write_b32 {slot0}, {value}{ProductWriter.Offset(4 * rowsApart * q)}");
        }

        w.L($"s_barrier");
        for (int group = 0; group < depth / 4; group++)
        {
            // Each group of four its own block: its reads in flight together (rule 80), their registers reused by the next.
            w.Label(StoredText($".Lk{group}"));
            if (group % 4 == 0 && group > 0)
            {
                w.L($"s_cmp_le_u32 {left}, {4 * group}");
                w.L($"s_cbranch_scc1 .Lsummed");
            }

            int[] ra = new int[4], rb = new int[4];
            for (int u = 0; u < 4; u++)
            {
                int at = 4 * StoredWave * (4 * group + u);
                ra[u] = w.Range(4);
                rb[u] = w.Range(4);
                w.L($"ds_read_b128 %v[{ra[u]}:{ra[u] + 3}], {aRead}{ProductWriter.Offset(at)}");
                w.L($"ds_read_b128 %v[{rb[u]}:{rb[u] + 3}], {bRead}{ProductWriter.Offset(matrixLds + at)}");
            }

            for (int u = 0; u < 4; u++)
            {
                for (int e = 0; e < 16; e++)
                {
                    w.L($"v_fma_f32 {acc[e]}, %v{ra[u] + e / 4}, %v{rb[u] + e % 4}, {acc[e]}");
                }
            }
        }

        w.Label(".Lsummed");
        w.L($"s_barrier");
        w.Add64(inputs, StoredText($"{4 * depth}"));
        matrix.Next();
        w.L($"s_add_u32 {t0}, {t0}, {depth}");
        w.L($"s_branch .Ltile");

        w.Label(".Lstore");
        if (!experts)
        {
            AddZeroPastStep(w, along, acc);
        }

        string full = w.SPair(), outputBytes = w.S();
        w.L($"s_mov_b64 {full}, exec");
        w.L($"s_lshl_b32 {outputBytes}, {across}, 2");
        string outputs = RowAddress(w, w.Pointer("y"), from.First, outputBytes);
        string[] rowMask = new string[4], rowAt = new string[4], columnAt = new string[4], columnMask = new string[4], offsets = new string[16];
        for (int i = 0; i < 4; i++)
        {
            string row = w.V();
            (rowMask[i], rowAt[i]) = (w.SPair(), w.V());
            w.L($"v_lshl_add_u32 {row}, {ty}, 2, {i}");
            w.L($"v_cmp_ge_u32_e64 {rowMask[i]}, {lastRow}, {row}");
            w.L($"v_mul_lo_u32 {rowAt[i]}, {row}, {outputBytes}");
        }

        for (int j = 0; j < 4; j++)
        {
            string column = w.V();
            (columnMask[j], columnAt[j]) = (w.SPair(), w.V());
            w.L($"v_lshl_add_u32 {column}, {tx}, 2, {j}");
            w.L($"v_add_u32_e32 {column}, {first}, {column}");
            w.L($"v_cmp_gt_u32_e64 {columnMask[j]}, {across}, {column}");
            w.L($"v_lshlrev_b32_e32 {columnAt[j]}, 2, {column}");
        }

        for (int e = 0; e < 16; e++)
        {
            offsets[e] = w.V();
            w.L($"v_add_u32_e32 {offsets[e]}, {rowAt[e / 4]}, {columnAt[e % 4]}");
        }

        if (transposed)
        {
            // Each output's old value read by its own lane alone (another wave may be writing the tile's others).
            var old = new string[16];
            for (int e = 0; e < 16; e++)
            {
                old[e] = w.V();
                w.L($"v_mov_b32_e32 {old[e]}, 0");
            }

            for (int e = 0; e < 16; e++)
            {
                w.L($"s_and_b64 exec, {rowMask[e / 4]}, {columnMask[e % 4]}");
                w.L($"global_load_dword {old[e]}, {offsets[e]}, {outputs}");
            }

            w.L($"s_mov_b64 exec, {full}");
            for (int e = 0; e < 16; e++)
            {
                w.L($"v_add_f32_e32 {acc[e]}, {old[e]}, {acc[e]}");
            }
        }

        if (experts)
        {
            string none = w.NewLabel();
            var bias = new string[4];
            w.L($"s_cmp_eq_u64 {from.Bias}, 0");
            w.L($"s_cbranch_scc1 {none}");
            for (int j = 0; j < 4; j++)
            {
                string at = w.V();
                bias[j] = w.V();
                w.L($"v_cndmask_b32_e64 {at}, 0, {columnAt[j]}, {columnMask[j]}");
                w.L($"global_load_dword {bias[j]}, {at}, {from.Bias}");
            }

            for (int e = 0; e < 16; e++)
            {
                w.L($"v_add_f32_e32 {acc[e]}, {acc[e]}, {bias[e % 4]}");
            }

            w.Label(none);
        }

        for (int e = 0; e < 16; e++)
        {
            w.L($"s_and_b64 exec, {rowMask[e / 4]}, {columnMask[e % 4]}");
            w.L($"global_store_dword {offsets[e]}, {acc[e]}, {outputs}");
        }

        w.L($"s_mov_b64 exec, {full}");
        w.Label(".Ldone");
        w.L($"s_endpgm");
        return w.Source();
    }

    // How a tile of the matrix comes into LDS: [depth, 64 outputs] floats.
    private interface IStoredTileMatrix
    {
        /// <summary>The tile from <paramref name="t0"/> of the sums, <paramref name="left"/> of them left.</summary>
        void Decode(string t0, string left);

        void Next();
    }

    // Outputs along the stored rows (a lane each), the sums along k: each wave decodes a quarter of the tile's depth, its
    // lanes at one position together.
    private sealed class StoredRowsOfK : IStoredTileMatrix
    {
        private readonly ProductWriter _w;
        private readonly StoredForm _form;
        private readonly StoredScaleReader _reader;
        private readonly string _matrix, _offset, _slot, _shift, _scaleRow, _tables;
        private readonly (string Scale, string Zero) _scale = ("", "");
        private readonly int _lds, _steps;
        private readonly BlockProgram[]? _places;

        public StoredRowsOfK(ProductWriter w, StoredForm form, StoredOperands from, string first, int lds, int depth)
        {
            (_w, _form, _lds, _steps) = (w, form, lds, TileSteps(depth, form.Program.Lanes));
            _places = WrittenOut(form.Program, _steps);
            string last = w.S(), lane = w.V(), wave = w.S(), t = w.S(), clamped = w.V();
            w.L($"s_sub_u32 {last}, {w.Scalar("n")}, {first}");
            w.L($"s_sub_u32 {last}, {last}, 1");
            w.L($"v_and_b32_e32 {lane}, 63, {w.Tid}");
            w.L($"v_min_u32_e32 {clamped}, {last}, {lane}");
            w.L($"v_readfirstlane_b32 {t}, {w.Tid}");
            w.L($"s_lshr_b32 {wave}, {t}, 6");
            _matrix = RowAddress(w, from.Weight, first, w.Scalar("rowbytes"));
            (_offset, _slot, _shift) = (w.V(), w.V(), w.S());
            w.L($"v_mul_lo_u32 {_offset}, {clamped}, {w.Scalar("rowbytes")}");
            w.L($"s_mul_i32 {_shift}, {wave}, {depth / 4}                 ; this wave's part of the tile");
            w.L($"s_lshl_b32 {t}, {_shift}, 6");
            w.L($"v_add_u32_e32 {_slot}, {t}, {lane}");
            w.L($"v_lshlrev_b32_e32 {_slot}, 2, {_slot}");
            _reader = new StoredScaleReader(w, form, from.Scales, from.Zeros);
            _scaleRow = "";
            if (form.Scales)
            {
                string row = w.V();
                w.L($"v_add_u32_e32 {row}, {first}, {clamped}");
                _scaleRow = _reader.Row(row);
                _scale = form.ColumnScales ? _scale : _reader.Load(_scaleRow, "");
            }

            _tables = w.Pointer("tables");
            _emitter = new GcnBlockEmitter(w, _tables, form.Program.Tables, form.Unaligned);
            _emitter.Begin();
        }

        private readonly GcnBlockEmitter _emitter;

        public void Decode(string t0, string left)
        {
            var program = _form.Program;
            string zero = _w.V();
            _w.L($"v_mov_b32_e32 {zero}, 0");
            for (int s = 0; s < _steps; s++)
            {
                string position = _w.S(), at = _w.SPair(), past = _w.NewLabel(), done = _w.NewLabel();
                int step = s * program.Lanes;
                string Slot(int e) => ProductWriter.Offset(_lds + 4 * StoredWave * (step + e));
                _w.L($"s_add_u32 {position}, {t0}, {_shift}");
                _w.L($"s_add_u32 {position}, {position}, {step}");
                _w.L($"s_cmp_ge_u32 {position}, {_w.Scalar("k")}");
                _w.L($"s_cbranch_scc1 {past}");
                var (bytes, index) = BlockOf(_w, position, program);
                _w.L($"s_add_u32 {PairLo(at)}, {PairLo(_matrix)}, {bytes}");
                _w.L($"s_addc_u32 {PairHi(at)}, {PairHi(_matrix)}, 0");
                var by = _form is { Scales: true, ColumnScales: true } ? _reader.Load(_scaleRow, _reader.Column(position)) : _scale;
                _emitter.Place = new(at, _offset, index, MostIndex: MostIndex(program));
                void Written(BlockProgram one)
                {
                    _emitter.Write(one.EmitValues(_emitter, one.EmitBlock(_emitter)), (e, value) => _w.L($"ds_write_b32 {_slot}, {_reader.Apply(value, by)}{Slot(e)}"));
                    _w.L($"s_branch {done}");
                }

                // The wave's place in the block chooses the code written for it.
                for (int p = 1; p < (_places?.Length ?? 0); p++)
                {
                    string other = _w.NewLabel();
                    _w.L($"s_cmp_lg_u32 {index}, {p * program.Lanes}");
                    _w.L($"s_cbranch_scc1 {other}");
                    Written(_places![p]);
                    _w.Label(other);
                }

                Written(_places?[0] ?? program);
                _w.Label(past);
                for (int e = 0; e < program.Lanes; e++)
                {
                    _w.L($"ds_write_b32 {_slot}, {zero}{Slot(e)}");
                }

                _w.Label(done);
            }
        }

        public void Next()
        {
        }
    }

    // Outputs along k, the sums along the stored rows: a lane decodes L columns of one stored row at a time, a wave's lanes
    // the chunks of L columns of some rows; or, where the program is written out for each place in its block (WrittenOut), one
    // chunk of 64 rows, so that the place is one for the wave.
    private sealed class StoredColumns : IStoredTileMatrix
    {
        private readonly ProductWriter _w;
        private readonly StoredForm _form;
        private readonly StoredScaleReader _reader;
        private readonly GcnBlockEmitter _emitter;
        private readonly BlockProgram[]? _places;
        private readonly string _matrix, _tileBytes, _bytes = "", _index = "", _row, _slot, _scaleColumn = "";
        private readonly string _first, _last, _wave = "";
        private readonly int _lds, _rounds, _rowsApart;

        public StoredColumns(ProductWriter w, StoredForm form, StoredOperands from, string first, int lds, int depth)
        {
            var program = form.Program;
            int lanes = program.Lanes, across = StoredWave / lanes;
            (_w, _form, _lds, _rounds, _rowsApart) = (w, form, lds, depth * across / MatMulThreads, MatMulThreads / across);
            _places = WrittenOut(program, TransposedSteps(depth, lanes));
            string position = w.V(), last = w.S(), column = w.V(), rowBytes = w.Scalar("rowbytes");
            (_row, _slot, _first, _last) = (w.V(), w.V(), first, last);
            w.L($"s_sub_u32 {last}, {w.Scalar("k")}, {lanes}");
            if (_places is not null)
            {
                string t = w.S();
                _wave = w.S();
                w.L($"v_readfirstlane_b32 {t}, {w.Tid}");
                w.L($"s_lshr_b32 {_wave}, {t}, 6");
                w.L($"v_and_b32_e32 {_row}, 63, {w.Tid}");
                w.L($"s_mul_i32 {t}, {_wave}, {lanes}");
                w.L($"v_lshl_add_u32 {_slot}, {_row}, 6, {t}");
                w.L($"v_lshlrev_b32_e32 {_slot}, 2, {_slot}");
            }
            else
            {
                string chunk = w.V();
                w.L($"v_and_b32_e32 {chunk}, {across - 1}, {w.Tid}");
                w.L($"v_lshrrev_b32_e32 {_row}, {BitOperations.Log2((uint)across)}, {w.Tid}");
                w.L($"v_lshlrev_b32_e32 {column}, {BitOperations.Log2((uint)lanes)}, {chunk}");
                w.L($"v_lshl_add_u32 {_slot}, {_row}, 6, {column}");
                w.L($"v_lshlrev_b32_e32 {_slot}, 2, {_slot}");
                w.L($"v_add_u32_e32 {position}, {first}, {column}");
                w.L($"v_min_u32_e32 {position}, {last}, {position}        ; the columns past k read the last ones (not stored)");
                (_bytes, _index) = BlockOf(w, position, program);
            }

            _matrix = w.SPair();
            w.L($"s_mov_b64 {_matrix}, {from.Weight}");
            _tileBytes = w.S();
            w.L($"s_mul_i32 {_tileBytes}, {rowBytes}, {depth}");
            _reader = new StoredScaleReader(w, form, from.Scales, from.Zeros);
            if (form is { Scales: true, ColumnScales: true } && _places is null)
            {
                _scaleColumn = _reader.Column(position);
            }

            _emitter = new GcnBlockEmitter(w, w.Pointer("tables"), program.Tables, form.Unaligned);
            _emitter.Begin();
        }

        public void Decode(string t0, string left)
        {
            var program = _form.Program;
            string last = _w.S();
            _w.L($"s_sub_u32 {last}, {left}, 1");
            for (int r = 0; _places is not null && r < _rounds; r++)
            {
                DecodeWritten(_places, r, t0, left, last);
            }

            for (int r = 0; _places is null && r < _rounds; r++)
            {
                string row = _w.V(), clamped = _w.V(), offset = _w.V(), inside = _w.SPair();
                _w.L($"v_add_u32_e32 {row}, {r * _rowsApart}, {_row}");
                _w.L($"v_cmp_gt_u32_e64 {inside}, {left}, {row}");
                _w.L($"v_min_u32_e32 {clamped}, {last}, {row}");
                _w.L($"v_mul_lo_u32 {offset}, {clamped}, {_w.Scalar("rowbytes")}");
                string at = _w.V();
                _w.L($"v_add_u32_e32 {at}, {_bytes}, {offset}");
                (string Scale, string Zero) by = ("", "");
                if (_form.Scales)
                {
                    string stored = _w.V();
                    _w.L($"v_add_u32_e32 {stored}, {t0}, {clamped}");
                    by = _reader.Load(_reader.Row(stored), _scaleColumn);
                }

                _emitter.Place = new(_matrix, at, _index, MostIndex: MostIndex(program));
                _emitter.Write(program.EmitValues(_emitter, program.EmitBlock(_emitter)), (e, value) =>
                {
                    string kept = _w.V();
                    _w.L($"v_cndmask_b32_e64 {kept}, 0, {_reader.Apply(value, by)}, {inside}");
                    _w.L($"ds_write_b32 {_slot}, {kept}{ProductWriter.Offset(_lds + 4 * StoredWave * _rowsApart * r + 4 * e)}");
                });
                if (r + 1 < _rounds)
                {
                    _w.Label(_w.NewLabel());
                }
            }
        }

        // Chunk 4c + wave of 64 of the tile's rows, a lane each: every lane at the same place of its block, whose own code runs.
        private void DecodeWritten(BlockProgram[] places, int round, string t0, string left, string last)
        {
            int lanes = _form.Program.Lanes, chunks = StoredWave / lanes / 4, c = round % chunks, rows = StoredWave * (round / chunks);
            string row = _w.V(), clamped = _w.V(), offset = _w.V(), inside = _w.SPair(), position = _w.S(), done = _w.NewLabel();
            _w.L($"v_add_u32_e32 {row}, {rows}, {_row}");
            _w.L($"v_cmp_gt_u32_e64 {inside}, {left}, {row}");
            _w.L($"v_min_u32_e32 {clamped}, {last}, {row}");
            _w.L($"v_mul_lo_u32 {offset}, {clamped}, {_w.Scalar("rowbytes")}");
            _w.L($"s_mul_i32 {position}, {_wave}, {lanes}");
            _w.L($"s_add_u32 {position}, {position}, {4 * c * lanes}");
            _w.L($"s_add_u32 {position}, {position}, {_first}");
            _w.L($"s_min_u32 {position}, {position}, {_last}           ; the columns past k read the last ones (not stored)");
            var (bytes, index) = BlockOf(_w, position, _form.Program);
            string at = _w.V();
            _w.L($"v_add_u32_e32 {at}, {bytes}, {offset}");
            (string Scale, string Zero) by = ("", "");
            if (_form.Scales)
            {
                string stored = _w.V();
                _w.L($"v_add_u32_e32 {stored}, {t0}, {clamped}");
                by = _reader.Load(_reader.Row(stored), _form.ColumnScales ? _reader.Column(position) : "");
            }

            _emitter.Place = new(_matrix, at);
            for (int p = places.Length - 1; p >= 0; p--)
            {
                string other = _w.NewLabel();
                if (p > 0)
                {
                    _w.L($"s_cmp_lg_u32 {index}, {p * lanes}");
                    _w.L($"s_cbranch_scc1 {other}");
                }

                _emitter.Write(places[p].EmitValues(_emitter, places[p].EmitBlock(_emitter)), (e, value) =>
                {
                    string kept = _w.V();
                    _w.L($"v_cndmask_b32_e64 {kept}, 0, {_reader.Apply(value, by)}, {inside}");
                    _w.L($"ds_write_b32 {_slot}, {kept}{ProductWriter.Offset(_lds + 4 * (StoredWave * rows + 4 * c * lanes + e))}");
                });
                if (p > 0)
                {
                    _w.L($"s_branch {done}");
                    _w.Label(other);
                }
            }

            _w.Label(done);
        }

        public void Next() => _w.Add64(_matrix, _tileBytes);
    }

    // ---- Expanding ---------------------------------------------------------------------------------------------------

    /// <summary>w [k, n] = the stored matrix's floats: a wave takes 64 stored rows over `piece` of k (whole blocks), a lane a row, so its stores lie side by side.</summary>
    internal static GcnKernelSource StoredExpand(StoredForm form)
    {
        var w = new ProductWriter("stored_expand");
        w.Head(StoredExpandArguments, StoredWave, workgroupIds: 2);
        string n = w.Scalar("n"), first = w.S(), last = w.S(), lane = w.V(), start = w.S(), end = w.S(), offset = w.V(), stored = w.V();
        w.L($"s_lshl_b32 {first}, {w.GroupX}, 6");
        w.L($"s_sub_u32 {last}, {n}, {first}");
        w.L($"s_sub_u32 {last}, {last}, 1");
        w.L($"v_min_u32_e32 {lane}, {last}, {w.Tid}               ; the lanes past the last row store its values again");
        w.L($"s_mul_i32 {start}, {w.GroupY}, {w.Scalar("piece")}");
        w.L($"s_add_u32 {end}, {start}, {w.Scalar("piece")}");
        w.L($"s_min_u32 {end}, {end}, {w.Scalar("k")}");
        string matrix = RowAddress(w, w.Pointer("weight"), first, w.Scalar("rowbytes")), step = w.S(), column = w.V();
        w.L($"v_mul_lo_u32 {offset}, {lane}, {w.Scalar("rowbytes")}");
        w.L($"v_add_u32_e32 {stored}, {first}, {lane}");
        w.L($"v_lshlrev_b32_e32 {column}, 2, {stored}");
        w.L($"s_lshl_b32 {step}, {n}, 2");
        string output = RowAddress(w, w.Pointer("w"), start, step);
        var reader = new StoredScaleReader(w, form, w.Pointer("scales"), w.Pointer("zeros"));
        var scales = new StoredScaleWalk(w, form, reader, form.Scales ? reader.Row(stored) : "");
        StoredWalk(w, form.Program, form.Unaligned, form.WholeBlocks, w.Pointer("tables"), matrix, offset, start, end, new((_, value) =>
        {
            w.L($"global_store_dword {column}, {scales.Apply(value)}, {output}");
            w.Add64(output, step);
        })
        {
            Begin = scales.Begin,
            Step = scales.Step,
        }, whole: true);
        w.L($"s_endpgm");
        return w.Source();
    }

    /// <summary>
    /// y [count, dim] = stored rows as floats, a lane L values of one row: rows indices[i] (within the matrix) or, with
    /// <paramref name="indexed"/> false, the rows in order. <paramref name="ragged"/>: dim is no multiple of L (a cache's row, whose
    /// blocks hold values past it).
    /// </summary>
    internal static GcnKernelSource StoredGather(StoredForm form, bool indexed, bool ragged)
    {
        var program = form.Program;
        int lanes = program.Lanes;
        var w = new ProductWriter("stored_gather");
        w.Head(StoredGatherArguments, StoredWave);
        string item = w.V(), last = w.S(), t = w.S(), dim = w.Scalar("dim");
        w.L($"s_lshl_b32 {t}, {w.GroupX}, 6");
        w.L($"s_sub_u32 {last}, {w.Scalar("total")}, 1");
        w.L($"v_add_u32_e32 {item}, {t}, {w.Tid}");
        w.L($"v_min_u32_e32 {item}, {last}, {item}                 ; the lanes past the last item do it again");
        var (row, chunk) = w.DivMod(item, w.Scalar("chunks"), w.Reciprocal(w.Scalar("chunks")));
        string position = TimesConstant(w, chunk, lanes), source = row;
        if (indexed)
        {
            string at = w.V(), index = w.V(), most = w.S();
            source = w.V();
            w.L($"v_lshlrev_b32_e32 {at}, 2, {row}");
            w.L($"global_load_dword {index}, {at}, {w.Pointer("indices")}");
            w.L($"s_sub_u32 {most}, {w.Scalar("rows")}, 1");
            w.L($"v_max_i32_e32 {source}, 0, {index}");
            w.L($"v_min_i32_e32 {source}, {most}, {source}           ; within the table, as gather_f32");
        }

        var (bytes, place) = BlockOf(w, position, program);
        string offset = w.V(), output = w.V(), column = w.V();
        w.L($"v_mul_lo_u32 {offset}, {source}, {w.Scalar("rowbytes")}");
        w.L($"v_add_u32_e32 {offset}, {bytes}, {offset}");
        w.L($"v_mul_lo_u32 {output}, {row}, {dim}");
        w.L($"v_add_u32_e32 {column}, {position}, {output}");
        w.L($"v_lshlrev_b32_e32 {column}, 2, {column}");
        var reader = new StoredScaleReader(w, form, w.Pointer("scales"), w.Pointer("zeros"));
        (string Scale, string Zero) by = form.Scales ? reader.Load(reader.Row(source), form.ColumnScales ? reader.Column(position) : "") : ("", "");
        var emitter = new GcnBlockEmitter(w, w.Pointer("tables"), program.Tables, form.Unaligned) { Place = new(w.Pointer("weight"), offset, place, MostIndex: MostIndex(program)) };
        emitter.Begin();
        string y = w.Pointer("y"), saved = w.SPair();
        int four = 0;
        emitter.Write(program.EmitValues(emitter, program.EmitBlock(emitter)), (e, value) =>
        {
            value = reader.Apply(value, by);
            if (ragged)
            {
                string at = w.V();
                w.L($"v_add_u32_e32 {at}, {e}, {position}");
                w.L($"v_cmp_gt_u32_e32 vcc, {dim}, {at}");
                w.L($"s_and_saveexec_b64 {saved}, vcc");
                w.L($"global_store_dword {column}, {value}, {y}{ProductWriter.Offset(4 * e)}");
                w.L($"s_mov_b64 exec, {saved}");
            }
            else if (lanes < 4)
            {
                w.L($"global_store_dword {column}, {value}, {y}{ProductWriter.Offset(4 * e)}");
            }
            else
            {
                four = e % 4 == 0 ? w.Range(4) : four;
                w.L($"v_mov_b32_e32 %v{four + e % 4}, {value}");
                if (e % 4 == 3)
                {
                    w.L($"global_store_dwordx4 {column}, %v[{four}:{four + 3}], {y}{ProductWriter.Offset(4 * (e - 3))}");
                }
            }
        });
        w.L($"s_endpgm");
        return w.Source();
    }

    // ---- Writing a cache ---------------------------------------------------------------------------------------------

    /// <summary>
    /// Rows of floats into a cache's blocks: a lane takes one of <paramref name="encoder"/>'s blocks (the type's, joined until
    /// they end on a word) and writes its words. <paramref name="ragged"/>: a row does not fill its last block, or its last
    /// word: values past the row are 0, words past it left alone, the last word's spare bytes 0. <paramref name="held"/>: where the
    /// block's values are between their uses; in local memory (<see cref="StoredHeld.Local"/>) with <paramref name="threads"/> threads a
    /// block (a power of two up to a wave), so that the block's <paramref name="localMemory"/> bytes hold more for each.
    /// </summary>
    internal static GcnKernelSource StoredWrite(BlockProgram encoder, bool ragged, StoredHeld held, int threads = StoredWave, int localMemory = int.MaxValue)
    {
        var kernel = StoredWriteText(encoder, ragged, held, threads);

        // What does not fit there either stays as it is, for the assembler to refuse with what ran out.
        return held == StoredHeld.Local ? GcnSpill.Fit(kernel, MostAlive, "%v1", threads, localMemory) ?? kernel : kernel;
    }

    /// <summary>Where a long block's values are while a kernel encodes it.</summary>
    internal enum StoredHeld : byte
    {
        /// <summary>All in registers, read before anything else.</summary>
        All,

        /// <summary>Read again, with what follows from them in a few steps, where they are used again.</summary>
        Again,

        /// <summary>That, and what still does not fit the registers in local memory.</summary>
        Local,
    }

    // The vector registers alive at once in a kernel that puts others in local memory: some of the 256 are left, since a read
    // takes none that another of its block wrote.
    private const int MostAlive = 200;

    private static GcnKernelSource StoredWriteText(BlockProgram encoder, bool ragged, StoredHeld held, int threads)
    {
        int words = encoder.Lanes, values = encoder.BlockValues;
        var w = new ProductWriter("stored_kv_write");
        w.Head(StoredWriteArguments, threads);
        string item = w.V(), last = w.S(), t = w.S(), dim = w.Scalar("dim"), bits = w.S(), at = w.V(), position = w.S();
        w.L($"s_lshl_b32 {t}, {w.GroupX}, {BitOperations.Log2((uint)threads)}");
        w.L($"s_sub_u32 {last}, {w.Scalar("total")}, 1");
        w.L($"v_add_u32_e32 {item}, {t}, {w.Tid}");
        w.L($"v_min_u32_e32 {item}, {last}, {item}                 ; the lanes past the last item do it again");
        w.L($"s_load_dword {bits}, {w.Pointer("position")}, 0x0");
        w.L($"v_cvt_u32_f32_e32 {at}, {bits}");
        w.L($"v_readfirstlane_b32 {position}, {at}");
        var (row, chunk) = w.DivMod(item, w.Scalar("chunks"), w.Reciprocal(w.Scalar("chunks")));
        var (head, step) = w.DivMod(row, w.Scalar("steps"), w.Reciprocal(w.Scalar("steps")));

        // The block's first value and first word: source[row · dim + chunk · values], cache[(head · capacity + position +
        // step) · words + chunk · its words].
        string first = TimesConstant(w, chunk, values), source = w.V(), target = w.V(), word = TimesConstant(w, chunk, words), cached = w.V();
        w.L($"v_mul_lo_u32 {source}, {row}, {dim}");
        w.L($"v_add_u32_e32 {source}, {first}, {source}");
        w.L($"v_lshlrev_b32_e32 {source}, 2, {source}");
        w.L($"v_mul_lo_u32 {cached}, {head}, {w.Scalar("capacity")}");
        w.L($"v_add_u32_e32 {cached}, {step}, {cached}");
        w.L($"v_add_u32_e32 {cached}, {position}, {cached}");
        w.L($"v_mul_lo_u32 {target}, {cached}, {w.Scalar("words")}");
        w.L($"v_add_u32_e32 {target}, {word}, {target}");
        w.L($"v_lshlrev_b32_e32 {target}, 2, {target}");
        var emitter = new GcnBlockEmitter(w, w.Pointer("tables"), encoder.Tables, unaligned: true)
        {
            Place = new("", "", Values: w.Pointer("source"), ValuesOffset: source), ValuesEnd = values,
        };
        emitter.Begin();
        if (ragged)
        {
            emitter.ReadValue = v =>
            {
                string index = w.V(), offset = w.V(), read = w.V(), value = w.V(), inside = w.SPair();
                w.L($"v_add_u32_e32 {index}, {v}, {first}");
                w.L($"v_cmp_gt_u32_e64 {inside}, {dim}, {index}");
                w.L($"v_mov_b32_e32 {index}, {4 * v}");
                w.L($"v_cndmask_b32_e64 {offset}, 0, {index}, {inside}");
                w.L($"v_add_u32_e32 {offset}, {source}, {offset}");
                w.L($"global_load_dword {read}, {offset}, {w.Pointer("source")}");
                w.L($"v_cndmask_b32_e64 {value}, 0, {read}, {inside}");
                return value;
            };
        }
        else if (held == StoredHeld.Local)
        {
            // A register at a time: four together find no place among the many that hold a value.
            emitter.ReadValue = v =>
            {
                string offset = w.V(), value = w.V();
                w.L($"v_add_u32_e32 {offset}, {4 * v}, {source}");
                w.L($"global_load_dword {value}, {offset}, {w.Pointer("source")}");
                return value;
            };
        }

        string cache = w.Pointer("cache"), saved = w.SPair(), lastWord = w.S();
        w.L($"s_sub_u32 {lastWord}, {w.Scalar("words")}, 1");
        int four = 0, reached = 0;

        // Word e of the block, the words taken in order: the address moves on where an instruction's constant ends.
        string Cached(int e)
        {
            if (4 * e - reached > GcnBlockEmitter.MostOffset)
            {
                string moved = w.SPair();
                w.L($"s_add_u32 {PairLo(moved)}, {PairLo(cache)}, {4 * e - reached}");
                w.L($"s_addc_u32 {PairHi(moved)}, {PairHi(cache)}, 0");
                (cache, reached) = (moved, 4 * e);
            }

            return cache + ProductWriter.Offset(4 * e - reached);
        }

        emitter.Write(encoder.EmitValues(emitter, encoder.EmitBlock(emitter)), (e, value) =>
        {
            if (ragged)
            {
                string index = w.V(), kept = w.V(), all = w.V();
                w.L($"v_add_u32_e32 {index}, {e}, {word}");
                w.L($"v_cmp_eq_u32_e32 vcc, {lastWord}, {index}");
                w.L($"v_mov_b32_e32 {kept}, {w.Scalar("lastmask")}");
                w.L($"v_mov_b32_e32 {all}, -1");
                w.L($"v_cndmask_b32_e32 {kept}, {all}, {kept}, vcc");
                w.L($"v_and_b32_e32 {kept}, {value}, {kept}");
                w.L($"v_cmp_ge_u32_e32 vcc, {lastWord}, {index}");
                w.L($"s_and_saveexec_b64 {saved}, vcc");
                w.L($"global_store_dword {target}, {kept}, {Cached(e)}");
                w.L($"s_mov_b64 exec, {saved}");
                return;
            }

            int run = held == StoredHeld.Local ? 0 : words - words % 4;
            if (e >= run)
            {
                w.L($"global_store_dword {target}, {value}, {Cached(e)}");
                return;
            }

            four = e % 4 == 0 ? w.Range(4) : four;
            w.L($"v_mov_b32_e32 %v{four + e % 4}, {value}");
            if (e % 4 == 3)
            {
                w.L($"global_store_dwordx4 {target}, %v[{four}:{four + 3}], {Cached(e - 3)}");
            }
        }, keepAll: held == StoredHeld.All);
        w.L($"s_endpgm");
        return w.Source();
    }
}
