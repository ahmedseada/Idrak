// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using Idrak.Abstraction;

namespace Idrak.Gpu.Cuda;

// Kernels made at run time from an element type's block program (PtxBlockCode): the operations of Backend.Stored.cs for any
// type that has one. Each text is a module of its own, compiled once per program signature and shape choice
// (CudaBackend.Stored.cs); no type's name appears in it.
internal static partial class PtxKernels
{
    /// <summary>The entry of every kernel made from a block program (each is a module of its own).</summary>
    internal const string StoredEntry = "stored";

    /// <summary>Input rows one block of the few-row stored product takes at most (more go to further blocks, as gemv_nn_f32's).</summary>
    internal const int StoredFewRows = GemvRows;

    /// <summary>Threads of a stored tile product's block.</summary>
    internal const int StoredTileThreads = 256;

    // The warps of a block of the kernels that write rows out, a unit of a row each: they share nothing, so the count only
    // says how a launch's threads are parcelled.
    private const int StoredRowWarps = 8;

    /// <summary>Threads of a block of the kernels that write stored rows out, and the values of a row it takes: a unit a warp.</summary>
    internal const int StoredRowThreads = 32 * StoredRowWarps, StoredRowValues = StoredFormat.Unit * StoredRowWarps;

    /// <summary>The registers a thread can name: a register is a byte of the instruction, one value of it standing for zero.</summary>
    internal const int ThreadRegisters = 255;

    /// <summary>The rows (a power of two) a thread can keep <paramref name="each"/> registers for beside <paramref name="besides"/> others.</summary>
    internal static int RowsWithin(int each, int besides) => (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)((ThreadRegisters - besides) / each / 2 + 1));

    /// <summary>
    /// What a stored kernel is made from: the type's format, its scales' shape, and whether rows start within a word. The
    /// kernels that read tiles also take <paramref name="Whole"/>, the stretch rows are a whole number of
    /// (<see cref="StoredFormat.WholeStretchFor"/>; 0: ends are checked value by value), and <paramref name="Width"/>, the
    /// words a load may take where the rows' addresses are aligned to it. <paramref name="Panels"/>: the tensor-core product
    /// takes the float operand rounded and in the order of its tiles (round_panels_bf16).
    /// </summary>
    internal readonly record struct StoredSource(StoredFormat Format, StoredScaleShape Scales, bool Skewed, int Whole = 0, int Width = 1, bool Panels = false);

    // The module around a stored kernel: the program's tables, the entry with its parameters each in a register %k_{name}
    // (pointers as global addresses), then `body`.
    private static string StoredModule(PtxBlockCode code, (string Type, string Name)[] parameters, int threads, string shared, StringBuilder body)
    {
        var s = new StringBuilder();
        s.AppendLine(".version 6.0");
        s.AppendLine(".target sm_50");
        s.AppendLine(".address_size 64");
        s.AppendLine();
        s.Append(code.Tables);
        s.AppendLine($".visible .entry {StoredEntry}(");
        s.AppendLine(string.Join(",\n", parameters.Select(p => $"    .param .{(p.Type == "ptr" ? "u64" : p.Type)} p_{p.Name}")));
        s.AppendLine(")");
        s.AppendLine(CultureInfo.InvariantCulture, $".maxntid {threads}, 1, 1");
        s.AppendLine("{");
        s.AppendLine(code.Declarations);
        foreach (var (type, name) in parameters)
        {
            string wide = type is "ptr" or "u64" ? "u64" : type;
            s.AppendLine($"    .reg .{wide} %k_{name};");
        }

        s.Append(shared);
        foreach (var (type, name) in parameters)
        {
            string wide = type is "ptr" or "u64" ? "u64" : type;
            s.AppendLine($"    ld.param.{wide} %k_{name}, [p_{name}];");
            if (type == "ptr")
            {
                s.AppendLine($"    cvta.to.global.u64 %k_{name}, %k_{name};");
            }
        }

        s.Append(body);
        s.AppendLine("    ret;");
        s.AppendLine("}");
        return s.ToString();
    }

    // The parameters every kernel over stored rows ends with: the bytes of a row, then the scales and where they lie.
    private static readonly (string Type, string Name)[] StoredRowParameters =
        [("ptr", "weight"), ("u64", "rowbytes"), ("ptr", "scales"), ("ptr", "zeros"), ("u32", "blockrows"), ("u32", "scalecolumns")];

    // The address of stored row `row` (a register), taken down to its word when rows start within one, and its scales' in `code`.
    private static string StoredRow(StringBuilder s, PtxBlockCode code, in StoredSource source, string row, string weight = "%k_weight", string scales = "%k_scales",
        string zeros = "%k_zeros")
    {
        string address = code.Int64();
        s.AppendLine($"""
                cvt.u64.u32 {address}, {row};
                mul.lo.u64 {address}, {address}, %k_rowbytes;
                add.u64 {address}, {address}, {weight};
            """);
        if (source.Skewed)
        {
            string skew = code.Int32(), wide = code.Int64();
            s.AppendLine($"""
                    cvt.u32.u64 {skew}, {address};
                    and.b32 {skew}, {skew}, 3;
                    cvt.u64.u32 {wide}, {skew};
                    sub.u64 {address}, {address}, {wide};
                """);
            code.Skew = skew;
        }

        if (source.Scales.Scales)
        {
            string group = code.Int32(), offset = code.Int64();
            code.ScaleRow = code.Int64();
            s.AppendLine($"""
                    div.u32 {group}, {row}, %k_blockrows;
                    mul.wide.u32 {offset}, {group}, %k_scalecolumns;
                    shl.b64 {offset}, {offset}, 2;
                    add.u64 {code.ScaleRow}, {scales}, {offset};
                """);
            if (source.Scales.Zeros)
            {
                code.ZeroRow = code.Int64();
                s.AppendLine($"    add.u64 {code.ZeroRow}, {zeros}, {offset};");
            }
        }

        return address;
    }

    // What a block of `Threads` threads reads of each of its 32 stored rows at a time: `Bytes`, `Width` a load. The rows lie in
    // shared memory an odd number of 16 bytes apart, so 32 threads that each read four words of their own row meet every bank
    // equally.
    private readonly record struct StoredStage(int Bytes, int Width, int Threads)
    {
        public int Stride => ((Bytes + 15) / 16 | 1) * 16;

        public int Loads => (32 * (Bytes / Width) + Threads - 1) / Threads;
    }

    // Reads `taken` stretches of the block's rows from `at` (their place in the first row's; moved on past them) into shared
    // memory. Neighbouring threads take neighbouring words of one row, so a warp's load is a few whole lines, where threads
    // that each read their own row ask for 32 parts of lines.
    private static void StageRows(StringBuilder s, PtxBlockCode code, in StoredStage stage, string tid, string firstRow, string at, string last, string taken, int stretchBytes)
    {
        string bytes = code.Int32(), lastRow = code.Int32(), wide = code.Int64();
        s.AppendLine(CultureInfo.InvariantCulture, $"    mul.lo.u32 {bytes}, {taken}, {stretchBytes};\n    sub.u32 {lastRow}, {last}, 1;");
        int units = stage.Bytes / stage.Width, words = stage.Width / 4;
        var loaded = new (string To, string[] Words)[stage.Loads];
        for (int i = 0; i < loaded.Length; i++)
        {
            string element = code.Int32(), row = code.Int32(), unit = code.Int32(), to = code.Int32(), inside = code.Truth(), address = code.Int64(), offset = code.Int64();
            loaded[i] = (to, [.. Enumerable.Range(0, words).Select(_ => code.Int32())]);
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 {element}, {tid}, {i * stage.Threads};
                    div.u32 {row}, {element}, {units};
                    mul.lo.u32 {unit}, {row}, {units};
                    sub.u32 {unit}, {element}, {unit};
                    mul.lo.u32 {unit}, {unit}, {stage.Width};
                    mov.u32 {to}, stored_shared;
                    mad.lo.u32 {to}, {row}, {stage.Stride}, {to};
                    add.u32 {to}, {to}, {unit};
                    setp.lt.u32 {inside}, {unit}, {bytes};
                    setp.lt.and.u32 {inside}, {row}, 32, {inside};
                    add.u32 {row}, {row}, {firstRow};
                    setp.le.and.u32 {inside}, {row}, {lastRow}, {inside};
                    cvt.u64.u32 {address}, {row};
                    mul.lo.u64 {address}, {address}, %k_rowbytes;
                    cvt.u64.u32 {offset}, {unit};
                    add.u64 {address}, {address}, {offset};
                    add.u64 {address}, {address}, {at};
                """);
            foreach (string word in loaded[i].Words)
            {
                s.AppendLine($"    mov.b32 {word}, 0;");
            }

            s.AppendLine(words == 1 ? $"    @{inside} ld.global.b32 {loaded[i].Words[0]}, [{address}];"
                : string.Create(CultureInfo.InvariantCulture, $"    @{inside} ld.global.v{words}.b32 {{{string.Join(", ", loaded[i].Words)}}}, [{address}];"));
        }

        foreach (var (to, values) in loaded)
        {
            // Threads past the block's rows (their count no multiple of the block's) have nothing to store.
            string within = code.Truth(), end = code.Int32();
            s.AppendLine(CultureInfo.InvariantCulture, $"    mov.u32 {end}, stored_shared;\n    add.u32 {end}, {end}, {32 * stage.Stride};\n    setp.lt.u32 {within}, {to}, {end};");
            s.AppendLine(words == 1 ? $"    @{within} st.shared.b32 [{to}], {values[0]};"
                : string.Create(CultureInfo.InvariantCulture, $"    @{within} st.shared.v{words}.b32 [{to}], {{{string.Join(", ", values)}}};"));
        }

        s.AppendLine($"""
                cvt.u64.u32 {wide}, {bytes};
                add.u64 {at}, {at}, {wide};
                bar.sync 0;
            """);
    }

    /// <summary>
    /// How the few-row stored product is cut: the values its code steps a row by, the slices of k a thread sums (the 32
    /// slices of gemv_nn_f32 are shared by 32 / <paramref name="Chains"/> warps), the input rows a block takes, the input's
    /// and the weight's words a load takes, and whether a row ends in a part of a stretch. A stretch of 0: a type whose places are
    /// worked out as the kernel runs. <paramref name="Staged"/>: the stretches a block reads at a time into shared memory, whole
    /// lines of its 32 stored rows (0: each thread reads its own row's words where they lie).
    /// </summary>
    internal readonly record struct StoredFewShape(int Stretch, int Chains, int Rows, int InputWidth, int WeightWidth, bool Tail, int Staged = 0);

    /// <summary>The bytes of shared memory a block of the few-row product takes with <paramref name="staged"/> bytes of each row read at a time.</summary>
    internal static int StoredFewShared(int chains, int rows, int staged) =>
        Math.Max(staged == 0 ? 0 : 32 * new StoredStage(staged, 4, 32).Stride, chains == StoredFormat.Unit ? 0 : rows * 32 * StoredFormat.Unit * 4);

    /// <summary>
    /// y [m, n] = x [m, k] · W, W stored as n rows of k values, for few rows (token by token decoding): the weights are decoded
    /// in the thread that multiplies them, each stored word read once. Every output is what gemv_nn_f32 gives over the
    /// expanded weights, bit for bit: slice s sums k = s, s + 32, … as one fused chain, then the 32 slices are added in
    /// order. A warp takes 32 outputs and <c>Chains</c> slices of each, and runs code of its own for those slices, so the
    /// place of every value it reads is a constant and one scale serves the whole block. Grid: x = ⌈n / 32⌉, y = ⌈m / Rows⌉;
    /// blocks of 32 · (32 / Chains) threads.
    /// </summary>
    internal static string StoredFew(in StoredSource source, StoredFewShape shape)
    {
        const int Slices = StoredFormat.Unit;
        var code = new PtxBlockCode(source.Format, source.Scales) { Widest = shape.WeightWidth };
        int chains = shape.Chains, rows = shape.Rows, parts = Slices / chains, stretch = shape.Stretch;
        var s = new StringBuilder();
        string tid = code.Int32(), lane = code.Int32(), part = code.Int32(), column = code.Int32(), stored = code.Int32(), first = code.Int32();
        string last = code.Int32(), inputBytes = code.Int64();
        s.AppendLine($"""
                mov.u32 {tid}, %tid.x;
                and.b32 {lane}, {tid}, 31;
                shr.u32 {part}, {tid}, 5;
                mov.u32 {column}, %ctaid.x;
                shl.b32 {column}, {column}, 5;
                add.u32 {column}, {column}, {lane};
                sub.u32 {last}, %k_n, 1;
                min.u32 {stored}, {column}, {last};
                mov.u32 {first}, %ctaid.y;
            """);
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                mul.lo.u32 {first}, {first}, {rows};
                sub.u32 {last}, %k_m, 1;
                mul.wide.u32 {inputBytes}, %k_k, 4;
            """);
        string row = StoredRow(s, code, source, stored);
        var inputs = new string[rows];
        var sums = new string[rows, chains];
        for (int r = 0; r < rows; r++)
        {
            // A row past the last reads the last one again: its sums are not stored.
            string at = code.Int32();
            inputs[r] = code.Int64();
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 {at}, {first}, {r};
                    min.u32 {at}, {at}, {last};
                    cvt.u64.u32 {inputs[r]}, {at};
                    mul.lo.u64 {inputs[r]}, {inputs[r]}, {inputBytes};
                    add.u64 {inputs[r]}, {inputs[r]}, %k_x;
                """);
            for (int c = 0; c < chains; c++)
            {
                sums[r, c] = code.Float32();
                s.AppendLine($"    mov.f32 {sums[r, c]}, {Zero};");
            }
        }

        string position = code.Int32(), count = code.Int32(), more = code.Truth(), summed = code.Label();
        if (stretch == 0)
        {
            Anywhere();
        }
        else
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    mov.u32 {position}, 0;\n    div.u32 {count}, %k_k, {stretch};");
        }

        int stageStart = s.Length;
        var labels = new string[parts];
        for (int p = 1; p < parts && stretch > 0; p++)
        {
            string mine = code.Truth();
            labels[p] = code.Label();
            s.AppendLine(CultureInfo.InvariantCulture, $"    setp.eq.u32 {mine}, {part}, {p};\n    @{mine} bra.uni {labels[p]};");
        }

        // A type whose stretch is too long to write out: 32 terms a pass, the thread's slices of them wherever they lie.
        void Anywhere()
        {
            string loop = code.Label(), at = code.Int32(), mine = code.Int32();
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    mov.u32 {position}, 0;
                    mul.lo.u32 {mine}, {part}, {chains};
                {loop}:
                    add.u32 {at}, {position}, {mine};
                """);
            var x = new string[rows, chains];
            for (int c = 0; c < chains; c++)
            {
                string term = code.Int32(), inside = code.Truth(), offset = code.Int64();
                s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 {term}, {at}, {c};\n    setp.lt.u32 {inside}, {term}, %k_k;\n    mul.wide.u32 {offset}, {term}, 4;");
                for (int r = 0; r < rows; r++)
                {
                    string address = code.Int64();
                    x[r, c] = code.Float32();
                    s.AppendLine($"    add.u64 {address}, {offset}, {inputs[r]};\n    mov.f32 {x[r, c]}, {Zero};\n    @{inside} ld.global.f32 {x[r, c]}, [{address}];");
                }
            }

            var values = code.Unit(s, chains, row, at, "%k_k");
            for (int c = 0; c < chains; c++)
            {
                for (int r = 0; r < rows; r++)
                {
                    s.AppendLine($"    fma.rn.f32 {sums[r, c]}, {x[r, c]}, {values[c]}, {sums[r, c]};");
                }
            }

            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 {position}, {position}, {Slices};
                    setp.lt.u32 {more}, {position}, %k_k;
                    @{more} bra.uni {loop};
                """);
        }

        // The multiply-adds of one stretch of the row, for slices [from, from + chains).
        void Multiply(int from, bool guarded)
        {
            var x = new string[rows, chains];
            for (int step = 0; step < stretch; step += Slices)
            {
                for (int r = 0; r < rows; r++)
                {
                    for (int c = 0; c < chains; c++)
                    {
                        x[r, c] = code.Float32();
                    }

                    int width = guarded ? 1 : Math.Min(shape.InputWidth, chains);
                    for (int c = 0; c < chains; c += width)
                    {
                        int at = 4 * (step + from + c);
                        if (guarded)
                        {
                            code.Line(string.Create(CultureInfo.InvariantCulture, $"mov.f32 {x[r, c]}, {Zero}"));
                            code.Line(string.Create(CultureInfo.InvariantCulture, $"@{code.Guard(step + from + c)} ld.global.f32 {x[r, c]}, [{inputs[r]}+{at}]"));
                        }
                        else if (width == 1)
                        {
                            code.Line(string.Create(CultureInfo.InvariantCulture, $"ld.global.f32 {x[r, c]}, [{inputs[r]}+{at}]"));
                        }
                        else
                        {
                            string registers = string.Join(", ", Enumerable.Range(c, width).Select(i => x[r, i]));
                            code.Line(string.Create(CultureInfo.InvariantCulture, $"ld.global.v{width}.f32 {{{registers}}}, [{inputs[r]}+{at}]"));
                        }
                    }
                }

                for (int c = 0; c < chains; c++)
                {
                    int at = step + from + c;
                    string value = code.Value(at), within = guarded ? $"@{code.Guard(at)} " : "";
                    for (int r = 0; r < rows; r++)
                    {
                        code.Line($"{within}fma.rn.f32 {sums[r, c]}, {x[r, c]}, {value}, {sums[r, c]}");
                    }
                }
            }
        }

        // The rows read together and, once they are used up, every thread's slices take turns in one piece of shared memory.
        int sharedBytes = 0;
        var stage = shape.Staged > 0 ? new StoredStage(shape.Staged * source.Format.Bytes(stretch), 4 * shape.WeightWidth, 32 * parts) : default;
        string stageRows = "", stageAt = "", stageRow = "";
        if (shape.Staged > 0)
        {
            sharedBytes = 32 * stage.Stride;
            (stageRows, stageAt, stageRow) = (code.Int32(), code.Int64(), code.Int32());
            s.Insert(stageStart, string.Create(CultureInfo.InvariantCulture, $"""
                    mov.u32 {stageRow}, stored_shared;
                    mad.lo.u32 {stageRow}, {lane}, {stage.Stride}, {stageRow};
                    mov.u32 {stageRows}, %ctaid.x;
                    shl.b32 {stageRows}, {stageRows}, 5;
                    mov.u64 {stageAt}, %k_weight;

                """));
        }

        for (int p = 0; p < parts && stretch > 0; p++)
        {
            if (p > 0)
            {
                s.AppendLine($"{labels[p]}:");
            }

            string loop = code.Label(), tail = code.Label();
            s.AppendLine($"""
                    setp.eq.u32 {more}, {count}, 0;
                    @{more} bra.uni {tail};
                {loop}:
                """);
            string from = row, inner = "", taken = "";
            if (shape.Staged > 0)
            {
                // The next stretches of the block's 32 rows, read together, then decoded a stretch at a time.
                (from, inner, taken) = (code.Int32(), code.Label(), code.Int32());
                s.AppendLine(CultureInfo.InvariantCulture, $"    min.u32 {taken}, {count}, {shape.Staged};");
                StageRows(s, code, stage, tid, stageRows, stageAt, last: $"%k_n", taken, source.Format.Bytes(stretch));
                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        sub.u32 {count}, {count}, {taken};
                        mov.u32 {from}, {stageRow};
                    {inner}:
                    """);
                code.Staged = true;
            }

            code.Open(from, position, stretch);
            Multiply(p * chains, guarded: false);
            code.Close(s);
            code.Staged = false;
            s.AppendLine(CultureInfo.InvariantCulture, $"    add.{(shape.Staged > 0 ? "u32" : "u64")} {from}, {from}, {source.Format.Bytes(stretch)};\n    add.u32 {position}, {position}, {stretch};");
            foreach (string input in inputs)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    add.u64 {input}, {input}, {4 * stretch};");
            }

            if (shape.Staged > 0)
            {
                s.AppendLine($"""
                        sub.u32 {taken}, {taken}, 1;
                        setp.ne.u32 {more}, {taken}, 0;
                        @{more} bra.uni {inner};
                        bar.sync 0;
                        setp.ne.u32 {more}, {count}, 0;
                        @{more} bra.uni {loop};
                    """);
                if (shape.Tail)
                {
                    // The row's own address, past the stretches read together.
                    string passed = code.Int32(), bytes = code.Int64();
                    s.AppendLine(CultureInfo.InvariantCulture, $"""
                            div.u32 {passed}, {position}, {stretch};
                            mul.wide.u32 {bytes}, {passed}, {source.Format.Bytes(stretch)};
                            add.u64 {row}, {row}, {bytes};
                        """);
                }

                s.AppendLine($"{tail}:");
            }
            else
            {
                s.AppendLine($"""
                        sub.u32 {count}, {count}, 1;
                        setp.ne.u32 {more}, {count}, 0;
                        @{more} bra.uni {loop};
                    {tail}:
                    """);
            }

            if (shape.Tail)
            {
                string left = code.Int32();
                s.AppendLine($"    sub.u32 {left}, %k_k, {position};");
                code.Open(row, position, stretch, left);
                Multiply(p * chains, guarded: true);
                code.Close(s);
            }

            if (parts > 1 && p < parts - 1)
            {
                s.AppendLine($"    bra.uni {summed};");
            }
        }

        s.AppendLine($"{summed}:");

        // y[first + r, column] = the slices added in order from zero, as gemv_nn_f32 adds them.
        void Store(string outputRow, Func<int, string> slice)
        {
            string sum = code.Float32(), inside = code.Truth(), at = code.Int32(), address = code.Int64(), offset = code.Int64();
            s.AppendLine($"    mov.f32 {sum}, {Zero};");
            for (int i = 0; i < Slices; i++)
            {
                s.AppendLine($"    add.rn.f32 {sum}, {sum}, {slice(i)};");
            }

            s.AppendLine($"""
                    add.u32 {at}, {first}, {outputRow};
                    setp.lt.u32 {inside}, {at}, %k_m;
                    setp.lt.and.u32 {inside}, {column}, %k_n, {inside};
                    mul.wide.u32 {address}, {at}, %k_n;
                    cvt.u64.u32 {offset}, {column};
                    add.u64 {address}, {address}, {offset};
                    shl.b64 {address}, {address}, 2;
                    add.u64 {address}, {address}, %k_y;
                    @{inside} st.global.f32 [{address}], {sum};
                """);
        }

        if (parts == 1)
        {
            for (int r = 0; r < rows; r++)
            {
                int current = r;
                Store(r.ToString(CultureInfo.InvariantCulture), i => sums[current, i]);
            }
        }
        else
        {
            // part[row][lane][slice]: a thread leaves its slices, warp p adds up rows p, p + parts, …
            const int LaneBytes = Slices * 4, RowBytes = 32 * LaneBytes;
            sharedBytes = Math.Max(sharedBytes, rows * RowBytes);
            string at = code.Int32(), slices = code.Int32();
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    mov.u32 {at}, stored_shared;
                    mad.lo.u32 {at}, {lane}, {LaneBytes}, {at};
                    mad.lo.u32 {slices}, {part}, {4 * chains}, {at};
                """);
            int width = Math.Min(4, chains);
            for (int r = 0; r < rows; r++)
            {
                for (int c = 0; c < chains; c += width)
                {
                    string registers = string.Join(", ", Enumerable.Range(c, width).Select(i => sums[r, i]));
                    s.AppendLine(width == 1
                        ? string.Create(CultureInfo.InvariantCulture, $"    st.shared.f32 [{slices}+{r * RowBytes + 4 * c}], {registers};")
                        : string.Create(CultureInfo.InvariantCulture, $"    st.shared.v{width}.f32 [{slices}+{r * RowBytes + 4 * c}], {{{registers}}};"));
                }
            }

            s.AppendLine("    bar.sync 0;");
            string done = code.Label();
            for (int first0 = 0; first0 < rows; first0 += parts)
            {
                string outputRow = code.Int32(), from = code.Int32(), past = code.Truth();
                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        add.u32 {outputRow}, {part}, {first0};
                        setp.ge.u32 {past}, {outputRow}, {rows};
                        @{past} bra.uni {done};
                        mad.lo.u32 {from}, {outputRow}, {RowBytes}, {at};
                    """);
                var values = new string[Slices];
                for (int i = 0; i < Slices; i += 4)
                {
                    for (int j = 0; j < 4; j++)
                    {
                        values[i + j] = code.Float32();
                    }

                    s.AppendLine(CultureInfo.InvariantCulture, $"    ld.shared.v4.f32 {{{values[i]}, {values[i + 1]}, {values[i + 2]}, {values[i + 3]}}}, [{from}+{4 * i}];");
                }

                Store(outputRow, i => values[i]);
            }

            s.AppendLine($"{done}:");
        }

        string shared = sharedBytes == 0 ? "" : string.Create(CultureInfo.InvariantCulture, $"    .shared .align 16 .b8 stored_shared[{sharedBytes}];\n");
        return StoredModule(code, [("ptr", "x"), ("ptr", "y"), ("u32", "m"), ("u32", "n"), ("u32", "k"), .. StoredRowParameters], 32 * parts, shared, s);
    }

    /// <summary>
    /// The tiled stored product (prompts and training): a block of 256 threads computes <paramref name="rows"/> ×
    /// <paramref name="columns"/> outputs, stepping 32 terms at a time: a tile of the float operand and a tile of the stored
    /// one, decoded as it is read, go to shared memory, then every thread adds its outputs' terms in ascending order with
    /// fused multiply-adds, as matmul_f32 and gemm64/128_f32 do, so the results are theirs over the expanded weights bit for bit.
    /// y [m, n] = x [m, k] · W with W stored as n rows of k values; <paramref name="transposed"/>: dx [m, k] += g [m, n] · Wᵀ.
    /// Grid: x = ⌈outputs / columns⌉, y = ⌈m / rows⌉. <paramref name="rows"/> 16 to 128, <paramref name="columns"/> 32 to
    /// 128, powers of two.
    /// </summary>
    internal static string StoredTile(in StoredSource source, int rows, int columns, bool transposed)
    {
        const int Step = StoredFormat.Unit, Side = 16;
        var code = new PtxBlockCode(source.Format, source.Scales) { Widest = source.Width };
        int down = rows / Side, across = columns / Side, loads = rows * Step / StoredTileThreads, piece = columns * Step / StoredTileThreads;
        string inner = transposed ? "%k_n" : "%k_k", outer = transposed ? "%k_k" : "%k_n";
        var s = new StringBuilder();
        string tid = code.Int32(), tileRow = code.Int32(), tileColumn = code.Int32(), threadColumn = code.Int32(), threadRow = code.Int32(), term = code.Int32();
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                mov.u32 {tid}, %tid.x;
                mov.u32 {tileRow}, %ctaid.y;
                mul.lo.u32 {tileRow}, {tileRow}, {rows};
                mov.u32 {tileColumn}, %ctaid.x;
                mul.lo.u32 {tileColumn}, {tileColumn}, {columns};
                and.b32 {threadColumn}, {tid}, {Side - 1};
                shr.u32 {threadRow}, {tid}, 4;
                mov.u32 {term}, 0;
            """);
        var sums = new string[down, across];
        for (int i = 0; i < down; i++)
        {
            for (int j = 0; j < across; j++)
            {
                sums[i, j] = code.Float32();
                s.AppendLine($"    mov.f32 {sums[i, j]}, {Zero};");
            }
        }

        // Where this thread's piece of the stored tile lies: outputs across the tile are stored rows (a piece of k each), or
        // with Wᵀ values along a stored row (a piece of them for each of 32 rows).
        string last = code.Int32(), stored = code.Int32(), place = code.Int32(), at = code.Int32();
        s.AppendLine("    sub.u32 " + last + ", %k_n, 1;");
        string row = "";
        if (transposed)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    shr.u32 {place}, {tid}, 5;
                    mul.lo.u32 {place}, {place}, {piece};
                    add.u32 {at}, {tileColumn}, {place};
                """);
        }
        else
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    and.b32 {stored}, {tid}, {columns - 1};
                    add.u32 {stored}, {tileColumn}, {stored};
                    min.u32 {stored}, {stored}, {last};
                    div.u32 {place}, {tid}, {columns};
                    mul.lo.u32 {place}, {place}, {piece};
                """);
            row = StoredRow(s, code, source, stored);
        }

        // The thread's elements of the float operand's tile: rows of 32 terms, read along the row.
        string floats = code.Int32(), codes = code.Int32(), operandBytes = code.Int64(), loop = code.Label(), end = code.Label(), done = code.Truth();
        s.AppendLine($"""
                mov.u32 {floats}, stored_a;
                mov.u32 {codes}, stored_b;
                mul.wide.u32 {operandBytes}, {inner}, 4;
            {loop}:
                setp.ge.u32 {done}, {term}, {inner};
                @{done} bra.uni {end};
            """);
        var loaded = new (string Value, string Place)[loads];
        for (int e = 0; e < loads; e++)
        {
            string value = code.Float32(), element = code.Int32(), down0 = code.Int32(), along = code.Int32(), inside = code.Truth(), address = code.Int64(), offset = code.Int64();
            string to = code.Int32();
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 {element}, {tid}, {e * StoredTileThreads};
                    shr.u32 {down0}, {element}, 5;
                    and.b32 {along}, {element}, 31;
                    mul.lo.u32 {to}, {along}, {rows};
                    add.u32 {to}, {to}, {down0};
                    shl.b32 {to}, {to}, 2;
                    add.u32 {to}, {to}, {floats};
                    add.u32 {down0}, {down0}, {tileRow};
                    add.u32 {along}, {along}, {term};
                    setp.lt.u32 {inside}, {down0}, %k_m;
                    setp.lt.and.u32 {inside}, {along}, {inner}, {inside};
                    cvt.u64.u32 {address}, {down0};
                    mul.lo.u64 {address}, {address}, {operandBytes};
                    mul.wide.u32 {offset}, {along}, 4;
                    add.u64 {address}, {address}, {offset};
                    add.u64 {address}, {address}, %k_x;
                    mov.f32 {value}, {Zero};
                    @{inside} ld.global.f32 {value}, [{address}];
                """);
            loaded[e] = (value, to);
        }

        string storeAt = code.Int32();
        if (transposed)
        {
            string term0 = code.Int32(), valid = code.Truth(), lane = code.Int32();
            s.AppendLine($"""
                    and.b32 {lane}, {tid}, 31;
                    add.u32 {term0}, {term}, {lane};
                    setp.lt.u32 {valid}, {term0}, %k_n;
                    min.u32 {stored}, {term0}, {last};
                """);
            row = StoredRow(s, code, source, stored);
            var values = code.Unit(s, piece, row, at, "%k_k", source.Whole);
            s.AppendLine(CultureInfo.InvariantCulture, $"    mad.lo.u32 {storeAt}, {lane}, {columns}, {place};\n    shl.b32 {storeAt}, {storeAt}, 2;\n    add.u32 {storeAt}, {storeAt}, {codes};");
            for (int i = 0; i < piece; i++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    selp.f32 {values[i]}, {values[i]}, {Zero}, {valid};\n    st.shared.f32 [{storeAt}+{4 * i}], {values[i]};");
            }
        }
        else
        {
            string column = code.Int32();
            s.AppendLine($"    add.u32 {at}, {term}, {place};");
            var values = code.Unit(s, piece, row, at, "%k_k", source.Whole);
            s.AppendLine(CultureInfo.InvariantCulture, $"    and.b32 {column}, {tid}, {columns - 1};\n    mad.lo.u32 {storeAt}, {place}, {columns}, {column};\n    shl.b32 {storeAt}, {storeAt}, 2;\n    add.u32 {storeAt}, {storeAt}, {codes};");
            for (int i = 0; i < piece; i++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    st.shared.f32 [{storeAt}+{4 * i * columns}], {values[i]};");
            }
        }

        foreach (var (value, to) in loaded)
        {
            s.AppendLine($"    st.shared.f32 [{to}], {value};");
        }

        // Thread (row group, column group): its `down` rows of a and `across` columns of b, a term at a time.
        string aAt = code.Int32(), bAt = code.Int32();
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                bar.sync 0;
                mad.lo.u32 {aAt}, {threadRow}, {4 * down}, {floats};
                mad.lo.u32 {bAt}, {threadColumn}, {4 * across}, {codes};
            """);
        string[] Read(string from, int offset, int count)
        {
            var registers = new string[count];
            for (int i = 0; i < count; i++)
            {
                registers[i] = code.Float32();
            }

            int width = Math.Min(4, count);
            for (int i = 0; i < count; i += width)
            {
                s.AppendLine(width == 1
                    ? string.Create(CultureInfo.InvariantCulture, $"    ld.shared.f32 {registers[i]}, [{from}+{offset + 4 * i}];")
                    : string.Create(CultureInfo.InvariantCulture, $"    ld.shared.v{width}.f32 {{{string.Join(", ", registers.AsSpan(i, width).ToArray())}}}, [{from}+{offset + 4 * i}];"));
            }

            return registers;
        }

        for (int k = 0; k < Step; k++)
        {
            var a = Read(aAt, 4 * k * rows, down);
            var b = Read(bAt, 4 * k * columns, across);
            for (int i = 0; i < down; i++)
            {
                for (int j = 0; j < across; j++)
                {
                    s.AppendLine($"    fma.rn.f32 {sums[i, j]}, {a[i]}, {b[j]}, {sums[i, j]};");
                }
            }
        }

        s.AppendLine(CultureInfo.InvariantCulture, $"""
                bar.sync 0;
                add.u32 {term}, {term}, {Step};
                bra.uni {loop};
            {end}:
                mad.lo.u32 {threadRow}, {threadRow}, {down}, {tileRow};
                mad.lo.u32 {threadColumn}, {threadColumn}, {across}, {tileColumn};
            """);
        for (int i = 0; i < down; i++)
        {
            string outputRow = code.Int32(), inside = code.Truth(), address = code.Int64(), offset = code.Int64();
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 {outputRow}, {threadRow}, {i};
                    setp.lt.u32 {inside}, {outputRow}, %k_m;
                    mul.wide.u32 {address}, {outputRow}, {outer};
                    cvt.u64.u32 {offset}, {threadColumn};
                    add.u64 {address}, {address}, {offset};
                    shl.b64 {address}, {address}, 2;
                    add.u64 {address}, {address}, %k_y;
                """);
            for (int j = 0; j < across; j++)
            {
                string column = code.Int32(), here = code.Truth(), old = code.Float32();
                s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 {column}, {threadColumn}, {j};\n    setp.lt.and.u32 {here}, {column}, {outer}, {inside};");
                if (transposed)
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"    @{here} ld.global.f32 {old}, [{address}+{4 * j}];\n    @{here} add.rn.f32 {sums[i, j]}, {old}, {sums[i, j]};");
                }

                s.AppendLine(CultureInfo.InvariantCulture, $"    @{here} st.global.f32 [{address}+{4 * j}], {sums[i, j]};");
            }
        }

        string shared = string.Create(CultureInfo.InvariantCulture, $"    .shared .align 16 .f32 stored_a[{rows * Step}];\n    .shared .align 16 .f32 stored_b[{columns * Step}];\n");
        return StoredModule(code, [("ptr", "x"), ("ptr", "y"), ("u32", "m"), ("u32", "n"), ("u32", "k"), .. StoredRowParameters], StoredTileThreads, shared, s);
    }

    /// <summary>
    /// The bfloat16 tensor-core stored product (<see cref="TensorCoreGemm"/> with a decoded operand): y [m, n] = x [m, k] · W, or
    /// <paramref name="transposed"/>, c [m, k] = beta·c + g [m, n] · Wᵀ, W stored as n rows of k values. Its tiles hold what the
    /// float32 weights' product rounds into them, so with the same splits the results are that product's bit for bit.
    /// <paramref name="half"/>: the float16 product, its lines scaled by powers of two first (<see cref="StoredShifts"/>).
    /// <paramref name="rows"/>: the output tile's, 64, 128 or <see cref="TallTile"/>; every tile adds the same terms in the same order.
    /// </summary>
    internal static string StoredTensor(in StoredSource source, bool transposed, bool half, int rows)
    {
        var code = new PtxBlockCode(source.Format, source.Scales) { Widest = source.Width, Windows = true };
        var body = new StringBuilder();
        TensorCoreGemm(body, ta: false, tb: !transposed, mode: 0, tileM: rows, half: half, code: code, stored: source);
        string shared = rows > TensorTile ? $".extern .shared .align 16 .b8 {StoredShared}[];\n" : "";
        return $".version 7.0\n.target {TensorCoreTarget}\n.address_size 64\n\n{shared}{code.Tables}{body}";
    }

    /// <summary>
    /// The shifts the float16 product scales its weights' lines by (line_shifts_* over a stored operand): s[i] = the power of
    /// two that brings the largest magnitude of stored row i, or of column i of the rows (<paramref name="columns"/>), into
    /// [2^14, 2^15). A block takes 32 lines and its warps share out their length: 32 values of a row each, or 32 rows.
    /// Grid: x = ⌈lines / 32⌉.
    /// </summary>
    internal static string StoredShifts(in StoredSource source, bool columns)
    {
        const int Step = StoredFormat.Unit, Warps = StoredRowWarps;
        var code = new PtxBlockCode(source.Format, source.Scales) { Widest = source.Width };
        var s = new StringBuilder();
        string lane = code.Int32(), warp = code.Int32(), group = code.Int32(), at = code.Int32(), ended = code.Truth(), shared = code.Int32(), root = code.Int32();
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                mov.u32 {root}, shift_shared;
                mov.u32 {warp}, %tid.x;
                mad.lo.u32 {shared}, {warp}, 4, {root};
                and.b32 {lane}, {warp}, 31;
                shr.u32 {warp}, {warp}, 5;
                mov.u32 {group}, %ctaid.x;
                shl.b32 {group}, {group}, 5;
                shl.b32 {at}, {warp}, 5;
            """);
        string line = code.Int32(), last = code.Int32(), stored = code.Int32(), limit = columns ? "%k_k" : "%k_n";
        string[] most = [.. Enumerable.Range(0, columns ? Step : 1).Select(_ => code.Int32())];
        foreach (string largest in most)
        {
            s.AppendLine($"    mov.u32 {largest}, 0;");
        }

        s.AppendLine($"    add.u32 {line}, {group}, {lane};\n    sub.u32 {last}, %k_n, 1;");
        string address = "";
        if (!columns)
        {
            s.AppendLine($"    min.u32 {stored}, {line}, {last};");
            address = StoredRow(s, code, source, stored);
        }

        s.AppendLine($"LENGTH:\n    setp.ge.u32 {ended}, {at}, {(columns ? "%k_n" : "%k_k")};\n    @{ended} bra.uni LENGTH_END;");
        string inside = code.Truth();
        if (columns)
        {
            s.AppendLine($"    add.u32 {stored}, {at}, {lane};\n    setp.lt.u32 {inside}, {stored}, %k_n;\n    min.u32 {stored}, {stored}, {last};");
            address = StoredRow(s, code, source, stored);
        }

        string[] values = code.Unit(s, Step, address, columns ? group : at, "%k_k", source.Whole);
        for (int i = 0; i < Step; i++)
        {
            string bits = code.Int32();
            s.AppendLine($"    mov.b32 {bits}, {values[i]};\n    and.b32 {bits}, {bits}, 0x7FFFFFFF;");
            if (columns)
            {
                s.AppendLine($"    selp.b32 {bits}, {bits}, 0, {inside};");
            }

            s.AppendLine($"    max.u32 {most[columns ? i : 0]}, {most[columns ? i : 0]}, {bits};");
        }

        s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 {at}, {at}, {32 * Warps};\n    bra.uni LENGTH;\nLENGTH_END:");
        string other = code.Int32(), mine = code.Int32();
        s.AppendLine($"    mov.u32 {mine}, {most[0]};");
        for (int i = 0; columns && i < Step; i++)
        {
            // Column i's largest over the lanes' rows, kept by lane i.
            foreach (int offset in new[] { 16, 8, 4, 2, 1 })
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    shfl.sync.bfly.b32 {other}, {most[i]}, {offset}, 31, 0xffffffff;\n    max.u32 {most[i]}, {most[i]}, {other};");
            }

            s.AppendLine(CultureInfo.InvariantCulture, $"    setp.eq.u32 {inside}, {lane}, {i};\n    selp.b32 {mine}, {most[i]}, {mine}, {inside};");
        }

        s.AppendLine($"""
                st.shared.u32 [{shared}], {mine};
                bar.sync 0;
                setp.ne.u32 {ended}, {warp}, 0;
                @{ended} ret;
                setp.ge.u32 {ended}, {line}, {limit};
                @{ended} ret;
            """);
        for (int w = 1; w < Warps; w++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    ld.shared.u32 {other}, [{shared}+{128 * w}];\n    max.u32 {mine}, {mine}, {other};");
        }

        string to = code.Int64();
        s.AppendLine($"""
                shr.u32 {mine}, {mine}, 23;
                sub.s32 {mine}, 141, {mine};
                max.s32 {mine}, {mine}, -126;
                min.s32 {mine}, {mine}, 126;
                mul.wide.u32 {to}, {line}, 4;
                add.u64 {to}, {to}, %k_y;
                st.global.s32 [{to}], {mine};
            """);
        return StoredModule(code, [("ptr", "y"), ("u32", "n"), ("u32", "k"), .. StoredRowParameters], StoredRowThreads,
            string.Create(CultureInfo.InvariantCulture, $"    .shared .align 4 .b8 shift_shared[{4 * StoredRowThreads}];\n"), s);
    }

    /// <summary>
    /// Stored rows widened: y [count, length] = row <c>first</c> + i, or row indices[i] (<paramref name="gathered"/>), of the
    /// stored rows, its first <c>length</c> values (<c>stored</c> of them in a row). Warps take 32 values of 32 rows. Grid: x = ⌈count / 32⌉,
    /// y = ⌈length / 256⌉, blocks of 256 threads. <paramref name="width"/>: the values a store takes (a thread writes its row's
    /// neighbouring values, so stores of one value each ask for 32 parts of lines a warp).
    /// </summary>
    internal static string StoredRows(in StoredSource source, bool gathered, int width)
    {
        const int Step = StoredFormat.Unit;
        var code = new PtxBlockCode(source.Format, source.Scales) { Widest = source.Width };
        var s = new StringBuilder();
        string row = code.Int32(), at = code.Int32(), past = code.Truth(), stored = code.Int32(), group = code.Int32();
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                mov.u32 {at}, %tid.x;
                and.b32 {row}, {at}, 31;
                shr.u32 {at}, {at}, 5;
                mov.u32 {group}, %ctaid.y;
                mad.lo.u32 {at}, {group}, {StoredRowWarps}, {at};
                mul.lo.u32 {at}, {at}, {Step};
                mov.u32 {group}, %ctaid.x;
                mad.lo.u32 {row}, {group}, 32, {row};
                setp.ge.u32 {past}, {at}, %k_length;
                setp.ge.or.u32 {past}, {row}, %k_count, {past};
                @{past} ret;
                add.u32 {stored}, {row}, %k_first;
            """);
        if (gathered)
        {
            string index = code.Int64();
            s.AppendLine($"    mul.wide.u32 {index}, {row}, 4;\n    add.u64 {index}, {index}, %k_indices;\n    ld.global.u32 {stored}, [{index}];\n    min.u32 {stored}, {stored}, %k_last;");
        }

        var values = code.Unit(s, Step, StoredRow(s, code, source, stored), at, "%k_stored", source.Whole);
        string address = code.Int64(), offset = code.Int64();
        s.AppendLine($"""
                mul.wide.u32 {address}, {row}, %k_length;
                cvt.u64.u32 {offset}, {at};
                add.u64 {address}, {address}, {offset};
                shl.b64 {address}, {address}, 2;
                add.u64 {address}, {address}, %k_y;
            """);
        for (int i = 0; i < Step; i += width)
        {
            string position = code.Int32(), inside = code.Truth();
            s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 {position}, {at}, {i};\n    setp.lt.u32 {inside}, {position}, %k_length;");
            s.AppendLine(width == 1 ? string.Create(CultureInfo.InvariantCulture, $"    @{inside} st.global.f32 [{address}+{4 * i}], {values[i]};")
                : string.Create(CultureInfo.InvariantCulture, $"    @{inside} st.global.v{width}.f32 [{address}+{4 * i}], {{{string.Join(", ", values.AsSpan(i, width).ToArray())}}};"));
        }

        return StoredModule(code, [("ptr", "indices"), ("ptr", "y"), ("u32", "count"), ("u32", "length"), ("u32", "stored"), ("u32", "last"), ("u32", "first"), .. StoredRowParameters], StoredRowThreads, "", s);
    }

    /// <summary>
    /// The stored matrix expanded, transposed: w [k, n], w[p, j] = value p of stored row j, or its rows <c>first</c> (a multiple
    /// of 32) to <c>first</c> + <c>count</c>. A warp takes 32 values of 32 rows, so
    /// its stores lie together. Grid: x = ⌈n / 32⌉, y = ⌈count / 256⌉, blocks of 256 threads.
    /// </summary>
    internal static string StoredExpand(in StoredSource source)
    {
        const int Step = StoredFormat.Unit;
        var code = new PtxBlockCode(source.Format, source.Scales) { Widest = source.Width };
        var s = new StringBuilder();
        string row = code.Int32(), at = code.Int32(), past = code.Truth(), group = code.Int32();
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                mov.u32 {at}, %tid.x;
                and.b32 {row}, {at}, 31;
                shr.u32 {at}, {at}, 5;
                mov.u32 {group}, %ctaid.y;
                mad.lo.u32 {at}, {group}, {StoredRowWarps}, {at};
                mul.lo.u32 {at}, {at}, {Step};
                mov.u32 {group}, %ctaid.x;
                mad.lo.u32 {row}, {group}, 32, {row};
                setp.ge.u32 {past}, {at}, %k_count;
                setp.ge.or.u32 {past}, {row}, %k_n, {past};
                @{past} ret;
            """);
        string from = code.Int32();
        s.AppendLine($"    add.u32 {from}, {at}, %k_first;");
        var values = code.Unit(s, Step, StoredRow(s, code, source, row), from, "%k_k", source.Whole);
        string address = code.Int64(), offset = code.Int64(), stride = code.Int64();
        s.AppendLine($"""
                mul.wide.u32 {address}, {at}, %k_n;
                cvt.u64.u32 {offset}, {row};
                add.u64 {address}, {address}, {offset};
                shl.b64 {address}, {address}, 2;
                add.u64 {address}, {address}, %k_y;
                mul.wide.u32 {stride}, %k_n, 4;
            """);
        for (int i = 0; i < Step; i++)
        {
            string position = code.Int32(), inside = code.Truth();
            s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 {position}, {at}, {i};\n    setp.lt.u32 {inside}, {position}, %k_count;\n    @{inside} st.global.f32 [{address}], {values[i]};\n    add.u64 {address}, {address}, {stride};");
        }

        return StoredModule(code, [("ptr", "y"), ("u32", "n"), ("u32", "k"), ("u32", "first"), ("u32", "count"), .. StoredRowParameters], StoredRowThreads, "", s);
    }

    /// <summary>
    /// A cache's rows encoded: source [heads · steps, dim] stored at positions position[0] + step (read on the device) of the
    /// cache [heads, capacity, words]. A thread encodes the fewest blocks that fill whole words (<paramref name="encoder"/>,
    /// already joined), a row's values past dim zeros; bytes past the row's blocks are zero. Grid: ⌈rows · groups / 256⌉ blocks.
    /// </summary>
    internal static string StoredWrite(StoredFormat format, BlockProgram encoder)
    {
        var code = new PtxBlockCode(format);
        var s = new StringBuilder();
        string index = code.Int32(), row = code.Int32(), group = code.Int32(), past = code.Truth(), block = code.Int32(), width = code.Int32();
        string head = code.Int32(), step = code.Int32(), position = code.Float32(), at = code.Int32(), first = code.Int32();
        string from = code.Int64(), offset = code.Int64(), to = code.Int64();
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                mov.u32 {index}, %tid.x;
                mov.u32 {block}, %ctaid.x;
                mov.u32 {width}, %ntid.x;
                mad.lo.u32 {index}, {block}, {width}, {index};
                mul.lo.u32 {row}, %k_heads, %k_steps;
                mul.lo.u32 {row}, {row}, %k_groups;
                setp.ge.u32 {past}, {index}, {row};
                @{past} ret;
                div.u32 {row}, {index}, %k_groups;
                mul.lo.u32 {group}, {row}, %k_groups;
                sub.u32 {group}, {index}, {group};
                div.u32 {head}, {row}, %k_steps;
                mul.lo.u32 {step}, {head}, %k_steps;
                sub.u32 {step}, {row}, {step};
                ld.global.f32 {position}, [%k_position];
                cvt.rzi.s32.f32 {at}, {position};
                add.u32 {at}, {at}, {step};
                mul.lo.u32 {first}, {group}, {encoder.BlockValues};
                mul.wide.u32 {from}, {row}, %k_dim;
                cvt.u64.u32 {offset}, {first};
                add.u64 {from}, {from}, {offset};
                shl.b64 {from}, {from}, 2;
                add.u64 {from}, {from}, %k_x;
                mul.wide.u32 {to}, {head}, %k_capacity;
                cvt.u64.u32 {offset}, {at};
                add.u64 {to}, {to}, {offset};
                cvt.u64.u32 {offset}, %k_words;
                mul.lo.u64 {to}, {to}, {offset};
                shl.b64 {to}, {to}, 2;
                add.u64 {to}, {to}, %k_y;
            """);
        var inputs = new string[encoder.BlockValues];
        for (int i = 0; i < inputs.Length; i++)
        {
            string column = code.Int32(), inside = code.Truth();
            inputs[i] = code.Float32();
            s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 {column}, {first}, {i};\n    setp.lt.u32 {inside}, {column}, %k_dim;\n    mov.f32 {inputs[i]}, {Zero};\n    @{inside} ld.global.f32 {inputs[i]}, [{from}+{4 * i}];");
        }

        var words = code.Encode(s, encoder, i => inputs[i]);
        string wordAt = code.Int32();
        s.AppendLine(CultureInfo.InvariantCulture, $"    mul.lo.u32 {wordAt}, {group}, {encoder.Lanes};");
        for (int w = 0; w < words.Length; w++)
        {
            // Bytes of the row's last word past its blocks (joined blocks may pass the row's end) are zero.
            string word = code.Int32(), left = code.Int32(), inside = code.Truth(), bits = code.Int32(), mask = code.Int32(), value = code.Int32(), whole = code.Truth(), address = code.Int64();
            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 {word}, {wordAt}, {w};
                    setp.lt.u32 {inside}, {word}, %k_words;
                    shl.b32 {left}, {word}, 2;
                    sub.s32 {left}, %k_bytes, {left};
                    max.s32 {left}, {left}, 0;
                    setp.ge.s32 {whole}, {left}, 4;
                    shl.b32 {bits}, {left}, 3;
                    shl.b32 {mask}, 1, {bits};
                    sub.u32 {mask}, {mask}, 1;
                    selp.b32 {mask}, -1, {mask}, {whole};
                    and.b32 {value}, {words[w]}, {mask};
                    mul.wide.u32 {address}, {word}, 4;
                    add.u64 {address}, {address}, {to};
                    @{inside} st.global.b32 [{address}], {value};
                """);
        }

        return StoredModule(code,
            [("ptr", "x"), ("ptr", "y"), ("ptr", "position"), ("u32", "heads"), ("u32", "steps"), ("u32", "capacity"), ("u32", "dim"), ("u32", "words"), ("u32", "groups"), ("u32", "bytes")],
            StoredTileThreads, "", s);
    }

    // Values the few-row attention over a stored cache keeps widened at a time: 32 of 32 positions a warp.
    private const int StoredCacheValues = RowThreads / 32 * 32 * StoredFormat.Unit;

    /// <summary>
    /// Attention over a cache of an element type's blocks (Backend.AttentionStored): the few-row kernel of
    /// <c>attention_decode_bf16</c>'s parameters and grid, or <paramref name="tiled"/> <c>attention_flash_bf16</c>'s, with the
    /// cached rows widened into shared memory as they are read.
    /// </summary>
    internal static string StoredAttention(in StoredSource source, bool tiled)
    {
        var code = new PtxBlockCode(source.Format);
        var body = new StringBuilder();
        if (tiled)
        {
            AttentionFlash(body, code: code, stored: source);
            body.Replace(StoredDeclarations, code.Declarations + "\n    .reg .u64 %k_rowbytes;");
        }
        else
        {
            AttentionDecode(body, code: code, stored: source);
        }

        return $".version 6.0\n.target sm_50\n.address_size 64\n\n{code.Tables}{body}";
    }

    // The loop of the few-row attention (AttentionDecode) over a stored cache, written to `b`; returns what it declares. The
    // block's positions %r25 to %r10 go a chunk at a time: a warp widens 32 values of 32 positions (as many chunks of 32
    // positions as its warps hold rows of), the keys first. Then warp w scores positions w, w + 8, … with its lanes over the
    // dimensions, the values take the keys' place, and the same positions are weighed and added, in the order a float32
    // cache's loop takes them.
    private static string StoredCachePtx(StringBuilder b, PtxBlockCode code, in StoredSource source, Action score, Action weigh, Action add)
    {
        const int Warps = RowThreads / 32;
        string units = code.Int32(), groups = code.Int32(), unit = code.Int32(), ahead = code.Int32(), at = code.Int32(), chunk = code.Int32(), rowBytes = code.Int32();
        string to = code.Int32(), from = code.Int32(), step = code.Int32(), start = code.Int32(), stop = code.Int32(), last = code.Int32(), position = code.Int32();
        string row = code.Int32(), scoreAt = code.Int32(), pass = code.Int32(), mine = code.Truth(), done = code.Truth(), values = code.Truth(), first = code.Truth(), cache = code.Int64();
        b.AppendLine(CultureInfo.InvariantCulture, $"""
            mul.wide.u32 %k_rowbytes, %s_words, 4;
            add.u32 {units}, %s_dim, 31;
            shr.u32 {units}, {units}, 5;
            mov.u32 {groups}, {Warps};
            div.u32 {groups}, {groups}, {units};
            div.u32 {ahead}, %warp, {units};
            mul.lo.u32 {unit}, {ahead}, {units};
            sub.u32 {unit}, %warp, {unit};
            setp.lt.u32 {mine}, {ahead}, {groups};
            setp.eq.u32 {first}, %lane, 0;
            shl.b32 {chunk}, {groups}, 5;
            shl.b32 {at}, {unit}, 5;
            shl.b32 {rowBytes}, {units}, 7;
            mad.lo.u32 {ahead}, {ahead}, 32, %lane;
            mov.u32 {from}, stored_rows;
            mad.lo.u32 {to}, {ahead}, {rowBytes}, {from};
            mad.lo.u32 {to}, {at}, 4, {to};
            mad.lo.u32 {from}, %warp, {rowBytes}, {from};
            mad.lo.u32 {from}, %lane, 4, {from};
            mul.lo.u32 {step}, {rowBytes}, {Warps};
            mov.u32 {start}, %r25;
            sub.u32 {last}, %r10, 1;
            CHUNK:
            setp.ge.u32 {done}, {start}, %r10;
            @{done} bra.uni DL_END;
            add.u32 {stop}, {start}, {chunk};
            min.u32 {stop}, {stop}, %r10;
            mov.u32 {pass}, 0;
            mov.u64 {cache}, %rd5;
            WIDEN:
            @!{mine} bra.uni WIDENED;
            add.u32 {position}, {start}, {ahead};
            min.u32 {position}, {position}, {last};
            """);
        var decoded = code.Unit(b, StoredFormat.Unit, StoredRow(b, code, source, position, cache), at, "%s_dim");
        for (int i = 0; i < decoded.Length; i += 4)
        {
            b.AppendLine(CultureInfo.InvariantCulture, $"st.shared.v4.f32 [{to}+{4 * i}], {{{string.Join(", ", decoded.AsSpan(i, 4).ToArray())}}};");
        }

        // Dimension lane + 32 · i of the widened row at `row`.
        void Read(char kind)
        {
            for (int i = 0; i < Warps; i++)
            {
                b.AppendLine(CultureInfo.InvariantCulture, $"@%p{1 + i} ld.shared.f32 %{kind}f{i}, [{row}+{128 * i}];");
            }
        }

        b.AppendLine($"""
            WIDENED:
            bar.sync 0;
            add.u32 %r15, {start}, %warp;
            mov.u32 {row}, {from};
            mov.u32 {scoreAt}, stored_scores;
            mad.lo.u32 {scoreAt}, %warp, 4, {scoreAt};
            setp.ne.u32 {values}, {pass}, 0;
            @{values} bra.uni ADD;
            SCORE:
            setp.ge.u32 {done}, %r15, {stop};
            @{done} bra.uni SCORED;
            mov.f32 %f2, {Zero};
            """);
        Read('k');
        score();
        b.AppendLine(CultureInfo.InvariantCulture, $"""
            @{first} st.shared.f32 [{scoreAt}], %f2;
            add.u32 %r15, %r15, {Warps};
            add.u32 {row}, {row}, {step};
            add.u32 {scoreAt}, {scoreAt}, {4 * Warps};
            bra.uni SCORE;
            SCORED:
            bar.sync 0;
            mov.u32 {pass}, 1;
            mov.u64 {cache}, %rd6;
            bra.uni WIDEN;
            ADD:
            setp.ge.u32 {done}, %r15, {stop};
            @{done} bra.uni ADDED;
            ld.shared.f32 %f2, [{scoreAt}];
            """);
        weigh();
        Read('v');
        add();
        b.AppendLine(CultureInfo.InvariantCulture, $"""
            add.u32 %r15, %r15, {Warps};
            add.u32 {row}, {row}, {step};
            add.u32 {scoreAt}, {scoreAt}, {4 * Warps};
            bra.uni ADD;
            ADDED:
            bar.sync 0;
            add.u32 {start}, {start}, {chunk};
            bra.uni CHUNK;
            """);
        return string.Create(CultureInfo.InvariantCulture, $"""
            {code.Declarations}
                .reg .u64 %k_rowbytes;
                .shared .align 16 .f32 stored_rows[{StoredCacheValues}];
                .shared .align 4 .f32 stored_scores[{RowThreads}];
            """);
    }

    // The tile at %r39 of the tiled attention (AttentionFlash) over a stored cache: a warp widens 32 dimensions of the 32
    // positions at a time, the keys' into fa_k[d, position] and the values' into fa_v[position, d]. Positions past the last
    // any of the block's rows sees (%r36) give zeros: they may never have been written.
    private static void StoredTilePtx(StringBuilder s, PtxBlockCode code, in StoredSource source)
    {
        const int T = FlashTile, D = FlashMaxDim, Warps = 4;
        string units = code.Int32(), item = code.Int32(), items = code.Int32(), unit = code.Int32(), at = code.Int32(), position = code.Int32(), to = code.Int32();
        string other = code.Int32(), step = code.Int32(), done = code.Truth(), value = code.Truth(), inside = code.Truth(), cache = code.Int64();
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                shl.b64 %k_rowbytes, %rd20, 2;
                add.u32 {units}, %r4, 31;
                shr.u32 {units}, {units}, 5;
                shl.b32 {items}, {units}, 1;
                mov.u32 {item}, %r8;
                add.u32 {position}, %r39, %r7;
                setp.le.u32 {inside}, {position}, %r36;
                min.u32 {position}, {position}, %r36;
            KL:
                setp.ge.u32 {done}, {item}, {items};
                @{done} bra.uni KL_END;
                setp.ge.u32 {value}, {item}, {units};
                selp.u32 {unit}, {units}, 0, {value};
                sub.u32 {unit}, {item}, {unit};
                shl.b32 {at}, {unit}, 5;
                selp.b64 {cache}, %rd14, %rd13, {value};
                mov.u32 {to}, fa_k;
                mad.lo.u32 {to}, {at}, {4 * T}, {to};
                mad.lo.u32 {to}, %r7, 4, {to};
                mov.u32 {other}, fa_v;
                mad.lo.u32 {other}, %r7, {4 * D}, {other};
                mad.lo.u32 {other}, {at}, 4, {other};
                selp.u32 {to}, {other}, {to}, {value};
                selp.u32 {step}, 4, {4 * T}, {value};
            """);
        foreach (string decoded in code.Unit(s, StoredFormat.Unit, StoredRow(s, code, source, position, cache), at, "%r4"))
        {
            s.AppendLine($"    selp.f32 {decoded}, {decoded}, {Zero}, {inside};\n    st.shared.f32 [{to}], {decoded};\n    add.u32 {to}, {to}, {step};");
        }

        s.AppendLine(CultureInfo.InvariantCulture, $"""
                add.u32 {item}, {item}, {Warps};
                bra.uni KL;
            KL_END:
                bar.sync 0;
            """);
    }

    /// <summary>The addresses an expert has in the table a launch over experts reads.</summary>
    internal const int ExpertAddresses = 4;

    /// <summary>Threads of a stored expert product's block: four warps, each with outputs of its own.</summary>
    internal const int StoredExpertThreads = 128;

    // The values of x a thread of the experts' product has under way through a stretch, over all its rows, and the most words a
    // stretch may have: with a stretch's decoded values and the rows' own registers, what a thread can name.
    private const int StoredExpertTerms = 64, StoredExpertWords = 64;

    /// <summary>
    /// The stretch the experts' product walks rows of <paramref name="k"/> values by; 0 where a row holds none, where a type's
    /// places are found as the kernel runs, or where one has more words than a thread keeps.
    /// </summary>
    internal static int ExpertStretch(StoredFormat format, int k)
    {
        int stretch = format.StretchFor(k);
        return stretch > 0 && stretch <= k && format.Bytes(stretch) <= sizeof(uint) * StoredExpertWords ? stretch : 0;
    }

    /// <summary>
    /// y[row, column] = x[row] · W[:, column] + bias[column] over each expert's rows (Backend.ExpertStoredMatMul), each
    /// expert's W stored as n rows of k values. One launch serves any number of experts: a warp takes 32 columns of
    /// <paramref name="rows"/> rows of x one after another, whichever experts they are of. It searches the offsets for the first
    /// one's expert, reads that expert's addresses from a table on the device (four for each expert: the weight, its scales, its
    /// zero points and the bias), decodes each value once for the expert's rows among its own, and goes on with the next
    /// expert's. So no count comes back to the host, and an expert without rows costs nothing. Terms are added in ascending order
    /// with fused multiply-adds, bias last. <paramref name="width"/>: the words a load of x takes. <paramref name="across"/>:
    /// W is stored the other way, k rows of n values (float32 weights as a layer holds them), so a warp's 32 columns are
    /// neighbours in memory and each thread reads down its own; for types whose value is whole words. Such
    /// weights are large, so warps side by side take the same columns for other rows: what one reads is cached for the next.
    /// <paramref name="activation"/>, from 0 (across only): the experts' gated pairs (Backend.ExpertGatedPair), y = act(x · gate +
    /// its bias) · (x · up + its bias) with gated_act_f32's activation of that kind; a pass then takes half as many terms, for
    /// both weights' values to have registers. <paramref name="stretch"/>, above 0 (never across): the values of a stored row the
    /// thread reads at a time, all their words and as many of x under way at once, their code written out for their places; it
    /// waits for memory once a stretch, not once a unit. <paramref name="tail"/>: whether a row ends in a part of one, whose
    /// units are then read one by one.
    /// </summary>
    internal static string StoredExperts(in StoredSource source, int rows, int width, bool across = false, int activation = -1, int stretch = 0, bool tail = false)
    {
        const int Warps = StoredExpertThreads / 32;
        bool gated = activation >= 0;
        int Unit = gated ? StoredFormat.Unit / 2 : StoredFormat.Unit;
        int valueBytes = source.Format.Program.BlockBytes;
        bool whole = source.Whole > 0;
        if (gated && !across)
        {
            throw new ArgumentException("Gated pairs are read down their weights' columns only.");
        }

        if (across && stretch > 0)
        {
            throw new ArgumentException("Stretches are read along a stored row, not across them.");
        }

        if (across && (source.Format.Program.BlockValues != 1 || valueBytes % 4 != 0 || source.Scales.Scales))
        {
            throw new ArgumentException("Weights are read down their columns only where a value is whole words with no scale apart.");
        }

        var code = new PtxBlockCode(source.Format, source.Scales) { Widest = source.Width };
        var s = new StringBuilder();
        string lane = code.Int32(), turn = code.Int32(), expert = code.Int32(), other = code.Int32(), high = code.Int32(), from = code.Int32(), end = code.Int32(), stop = code.Int32();
        string groups = code.Int32(), sharing = code.Int32(), group = code.Int32(), column = code.Int32(), stored = code.Int32(), last = code.Int32(), position = code.Int32();
        string past = code.Truth(), address = code.Int64(), inputBytes = code.Int64();
        string weight = code.Int64(), scales = code.Int64(), zeros = code.Int64(), bias = code.Int64();
        var (major, minor, inner) = across ? (column, group, sharing) : (group, column, groups);
        s.AppendLine(CultureInfo.InvariantCulture, $"""
                mov.u32 {turn}, %tid.x;
                and.b32 {lane}, {turn}, 31;
                shr.u32 {turn}, {turn}, 5;
                mov.u32 {other}, %ctaid.x;
                mad.lo.u32 {turn}, {other}, {Warps}, {turn};
                add.u32 {groups}, %k_n, 31;
                shr.u32 {groups}, {groups}, 5;
                add.u32 {sharing}, %k_rows, {rows - 1};
                div.u32 {sharing}, {sharing}, {rows};
                mul.lo.u32 {other}, {sharing}, {groups};
                setp.ge.u32 {past}, {turn}, {other};
                @{past} bra.uni DONE;
                mul.wide.u32 {inputBytes}, %k_k, 4;
                div.u32 {major}, {turn}, {inner};
                mul.lo.u32 {minor}, {major}, {inner};
                sub.u32 {minor}, {turn}, {minor};
                shl.b32 {column}, {column}, 5;
                add.u32 {column}, {column}, {lane};
                sub.u32 {last}, %k_n, 1;
                min.u32 {stored}, {column}, {last};
                mul.lo.u32 {from}, {group}, {rows};
                add.u32 {end}, {from}, {rows};
                min.u32 {end}, {end}, %k_rows;
                ld.global.u32 {other}, [%k_offsets];
                max.u32 {from}, {from}, {other};
                mul.wide.u32 {address}, %k_experts, 4;
                add.u64 {address}, {address}, %k_offsets;
                ld.global.u32 {other}, [{address}];
                min.u32 {end}, {end}, {other};
                mov.u32 {expert}, 0;
            EXPERT:
                setp.ge.u32 {past}, {from}, {end};
                @{past} bra.uni DONE;
                mov.u32 {high}, %k_experts;
            FIND:
                sub.u32 {other}, {high}, {expert};
                setp.le.u32 {past}, {other}, 1;
                @{past} bra.uni FOUND;
                add.u32 {last}, {expert}, {high};
                shr.u32 {last}, {last}, 1;
                mul.wide.u32 {address}, {last}, 4;
                add.u64 {address}, {address}, %k_offsets;
                ld.global.u32 {other}, [{address}];
                setp.le.u32 {past}, {other}, {from};
                selp.u32 {expert}, {last}, {expert}, {past};
                selp.u32 {high}, {high}, {last}, {past};
                bra.uni FIND;
            FOUND:
                mul.wide.u32 {address}, {expert}, 4;
                add.u64 {address}, {address}, %k_offsets;
                ld.global.u32 {stop}, [{address}+4];
                min.u32 {stop}, {stop}, {end};
                sub.u32 {last}, {stop}, 1;
                mul.wide.u32 {address}, {expert}, {8 * ExpertAddresses};
                add.u64 {address}, {address}, %k_table;
            """);
        // A gated pair's: the up weights where the scales are, the gate's bias where the zero points are.
        var (up, gateBias) = (scales, zeros);
        string[] pointers = [weight, scales, zeros, bias];
        for (int i = 0; i < pointers.Length; i++)
        {
            s.AppendLine(CultureInfo.InvariantCulture, $"    ld.global.u64 {pointers[i]}, [{address}+{8 * i}];");
        }

        string biased = code.Truth(), gateBiased = code.Truth();
        s.AppendLine($"    setp.ne.u64 {biased}, {bias}, 0;");
        if (gated)
        {
            s.AppendLine($"    setp.ne.u64 {gateBiased}, {gateBias}, 0;");
        }

        foreach (string register in pointers)
        {
            s.AppendLine($"    cvta.to.global.u64 {register}, {register};");
        }

        string row, upRow = "";
        if (across)
        {
            row = code.Int64();
            s.AppendLine(CultureInfo.InvariantCulture, $"    mul.wide.u32 {row}, {stored}, {valueBytes};");
            if (gated)
            {
                upRow = code.Int64();
                s.AppendLine($"    add.u64 {upRow}, {row}, {up};");
            }

            s.AppendLine($"    add.u64 {row}, {row}, {weight};");
        }
        else
        {
            row = StoredRow(s, code, source, stored, weight, scales, zeros);
        }

        string[] inputs = new string[rows], sums = new string[rows], ups = new string[gated ? rows : 0], outputs = new string[rows];
        for (int r = 0; r < rows; r++)
        {
            // A row past the expert's last among the warp's reads that one again: its sums are not stored.
            (outputs[r], inputs[r], sums[r]) = (code.Int32(), code.Int64(), code.Float32());
            if (gated)
            {
                ups[r] = code.Float32();
                s.AppendLine($"    mov.f32 {ups[r]}, {Zero};");
            }

            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 {outputs[r]}, {from}, {r};
                    min.u32 {other}, {outputs[r]}, {last};
                    cvt.u64.u32 {inputs[r]}, {other};
                    mul.lo.u64 {inputs[r]}, {inputs[r]}, {inputBytes};
                    add.u64 {inputs[r]}, {inputs[r]}, %k_x;
                    mov.f32 {sums[r]}, {Zero};
                """);
        }

        string ended = code.Truth();
        s.AppendLine($"    mov.u32 {position}, 0;");
        if (stretch > 0)
        {
            Stretches(source.Format.Bytes(stretch));
        }

        if (stretch == 0 || tail)
        {
            Units(source.Whole);
        }

        string here0 = code.Truth(), offset = code.Int64(), to = code.Int64();
        if (gated)
        {
            Biased(gateBiased, gateBias, sums, "GATE_UNBIASED");
        }

        Biased(biased, bias, gated ? ups : sums, "UNBIASED");
        for (int r = 0; r < ups.Length; r++)
        {
            // The registers the activation's text names, for a row at a time.
            s.AppendLine($"    mov.f32 %f1, {sums[r]};\n    mov.f32 %f2, {ups[r]};");
            s.AppendLine(GatedActivation.Replace("ACT_", string.Create(CultureInfo.InvariantCulture, $"ACT{r}_"), StringComparison.Ordinal));
            s.AppendLine($"    mul.f32 {sums[r]}, %f5, %f19;");
        }

        for (int r = 0; r < rows; r++)
        {
            s.AppendLine($"""
                    setp.lt.u32 {here0}, {outputs[r]}, {stop};
                    setp.lt.and.u32 {here0}, {column}, %k_n, {here0};
                    mul.wide.u32 {to}, {outputs[r]}, %k_n;
                    cvt.u64.u32 {offset}, {column};
                    add.u64 {to}, {to}, {offset};
                    shl.b64 {to}, {to}, 2;
                    add.u64 {to}, {to}, %k_y;
                    @{here0} st.global.f32 [{to}], {sums[r]};
                """);
        }

        s.AppendLine($"""
                mov.u32 {from}, {stop};
                bra.uni EXPERT;
            DONE:
            """);
        return StoredModule(code,
            [("ptr", "x"), ("ptr", "offsets"), ("ptr", "y"), ("ptr", "table"), ("u32", "rows"), ("u32", "experts"), ("u32", "k"), ("u32", "n"), ("u64", "rowbytes"), ("u32", "blockrows"), ("u32", "scalecolumns")],
            StoredExpertThreads, gated ? string.Create(CultureInfo.InvariantCulture, $"    .reg .f32 %f<20>;\n    .reg .pred %p<7>;\n    .reg .u32 %s_kind;\n    mov.u32 %s_kind, {activation};\n") : "",
            s);

        // The multiply-adds from `position` on, a unit at a time, each term checked against the row's end.
        void Units(int wholeStretch)
        {
            s.AppendLine($"""
                TERMS:
                    setp.ge.u32 {ended}, {position}, %k_k;
                    @{ended} bra.uni TERMS_END;
                """);
            var guards = new string[Unit / width];
            for (int g = 0; g < guards.Length; g++)
            {
                guards[g] = code.Truth();
                s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 {other}, {position}, {g * width};\n    setp.lt.u32 {guards[g]}, {other}, %k_k;");
            }

            var values = across ? Down(row) : code.Unit(s, Unit, row, position, "%k_k", wholeStretch);
            string[] upValues = gated ? Down(upRow) : [];
            // Four terms of every row in turn: the rows' sums do not wait for one another.
            for (int g = 0; g < Unit; g += 4)
            {
                for (int r = 0; r < rows; r++)
                {
                    string[] x = [code.Float32(), code.Float32(), code.Float32(), code.Float32()];
                    foreach (string value in x)
                    {
                        // Written whatever the guard says: a register only a guarded load writes stays alive all around the loop,
                        // and 32 of them a row are more than a thread has.
                        s.AppendLine($"    mov.f32 {value}, {Zero};");
                    }

                    for (int c = 0; c < 4; c += width)
                    {
                        s.AppendLine(width == 1
                            ? string.Create(CultureInfo.InvariantCulture, $"    @{guards[g + c]} ld.global.f32 {x[c]}, [{inputs[r]}+{4 * (g + c)}];")
                            : string.Create(CultureInfo.InvariantCulture, $"    @{guards[(g + c) / width]} ld.global.v{width}.f32 {{{string.Join(", ", x.AsSpan(c, width).ToArray())}}}, [{inputs[r]}+{4 * (g + c)}];"));
                    }

                    for (int c = 0; c < 4; c++)
                    {
                        s.AppendLine($"    @{guards[(g + c) / width]} fma.rn.f32 {sums[r]}, {x[c]}, {values[g + c]}, {sums[r]};");
                        if (gated)
                        {
                            s.AppendLine($"    @{guards[(g + c) / width]} fma.rn.f32 {ups[r]}, {x[c]}, {upValues[g + c]}, {ups[r]};");
                        }
                    }
                }
            }

            for (int r = 0; r < rows; r++)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    add.u64 {inputs[r]}, {inputs[r]}, {4 * Unit};");
            }

            s.AppendLine(CultureInfo.InvariantCulture, $"""
                    add.u32 {position}, {position}, {Unit};
                    bra.uni TERMS;
                TERMS_END:
                """);
        }

        // The multiply-adds of the row's whole stretches: a stretch's words loaded together, and x some terms of every row in
        // turn, as many as a thread has registers for.
        void Stretches(int bytes)
        {
            int terms = Math.Max(4, Math.Min(StoredFormat.Unit, StoredExpertTerms / rows));
            string next = code.Label(), done = code.Label(), at = code.Int64(), wholes = code.Int32();
            s.AppendLine($"    mov.u64 {at}, {row};");
            if (tail)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"""
                        div.u32 {wholes}, %k_k, {stretch};
                        mul.lo.u32 {wholes}, {wholes}, {stretch};
                        setp.eq.u32 {ended}, {wholes}, 0;
                        @{ended} bra.uni {done};
                    """);
            }
            else
            {
                s.AppendLine($"    mov.u32 {wholes}, %k_k;");
            }

            s.AppendLine($"{next}:");
            code.Open(at, position, stretch);
            var x = new string[rows, terms];
            for (int first = 0; first < stretch; first += terms)
            {
                for (int r = 0; r < rows; r++)
                {
                    for (int t = 0; t < terms; t += width)
                    {
                        for (int c = t; c < t + width; c++)
                        {
                            x[r, c] = code.Float32();
                        }

                        string registers = width == 1 ? x[r, t] : $"{{{string.Join(", ", Enumerable.Range(t, width).Select(c => x[r, c]))}}}";
                        code.Line(string.Create(CultureInfo.InvariantCulture, $"ld.global{(width == 1 ? "" : width == 2 ? ".v2" : ".v4")}.f32 {registers}, [{inputs[r]}+{4 * (first + t)}]"));
                    }
                }

                for (int t = 0; t < terms; t++)
                {
                    string value = code.Value(first + t);
                    for (int r = 0; r < rows; r++)
                    {
                        code.Line($"fma.rn.f32 {sums[r]}, {x[r, t]}, {value}, {sums[r]}");
                    }
                }
            }

            code.Close(s);
            s.AppendLine(CultureInfo.InvariantCulture, $"    add.u64 {at}, {at}, {bytes};\n    add.u32 {position}, {position}, {stretch};");
            foreach (string input in inputs)
            {
                s.AppendLine(CultureInfo.InvariantCulture, $"    add.u64 {input}, {input}, {4 * stretch};");
            }

            s.AppendLine($"""
                    setp.lt.u32 {ended}, {position}, {wholes};
                    @{ended} bra.uni {next};
                {done}:
                """);
        }

        // Each row's sum and the thread's column of a bias, where the expert has one.
        void Biased(string given, string from, string[] to, string none)
        {
            string added = code.Float32(), at = code.Int64();
            s.AppendLine($"""
                    @!{given} bra.uni {none};
                    mul.wide.u32 {at}, {stored}, 4;
                    add.u64 {at}, {at}, {from};
                    ld.global.f32 {added}, [{at}];
                """);
            foreach (string sum in to)
            {
                s.AppendLine($"    add.rn.f32 {sum}, {sum}, {added};");
            }

            s.AppendLine($"{none}:");
        }

        // The thread's column of the next rows of W from `row` on, all loads under way at once; zeros past the last row.
        string[] Down(string row)
        {
            var taken = new string[Unit];
            string left = code.Int32(), at = code.Int64();
            s.AppendLine($"    mov.u64 {at}, {row};");
            for (int i = 0; i < Unit; i++)
            {
                taken[i] = code.Float32();
                if (whole)
                {
                    code.Open(at, position, 1);
                    code.Line($"mov.f32 {taken[i]}, {code.Value(0)}");
                }
                else
                {
                    s.AppendLine(CultureInfo.InvariantCulture, $"    add.u32 {left}, {position}, {i};\n    min.u32 {left}, {left}, %k_k;\n    sub.u32 {left}, %k_k, {left};");
                    code.Open(at, position, 1, left);
                    code.Line($"selp.f32 {taken[i]}, {code.Value(0)}, {Zero}, {code.Guard(0)}");
                }

                code.Close(s);
                s.AppendLine($"    add.u64 {at}, {at}, %k_rowbytes;");
            }

            s.AppendLine($"    mov.u64 {row}, {at};");
            return taken;
        }
    }
}
