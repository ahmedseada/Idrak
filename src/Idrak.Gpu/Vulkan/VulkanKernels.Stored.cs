// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// Kernels over values kept as stored, made at run time from a type's block programs (BlockProgram, SpirvBlockEmitter): no
// kernel here knows a type. Each decodes as it reads: a product decodes in the invocation that multiplies (few rows of x),
// or a tile at a time into workgroup memory (many rows); nothing writes a whole matrix. A kernel is made for a program (its
// signature), its lanes, the scales' form and the shape choices of StoredSpec, by the backend that runs it
// (VulkanBackend.Stored.cs), which keeps it.
//
// A program's rows start on a word and hold whole blocks: row r starts at byte skip + r · rowBytes of the bound storage
// (skip: what a window's aligned start leaves before the first row), so nothing here depends on a block's size. The lanes
// a program gives are positions one after another from a multiple of its lanes, and every loop below visits such positions.
internal static partial class VulkanKernels
{
    /// <summary>The kernels made from block programs.</summary>
    internal enum StoredForm : byte
    {
        /// <summary>y = x · W, an invocation per output column and block of rows of x, decoding as it adds.</summary>
        Direct,

        /// <summary>y = x · W, blocks of outputs, x and W staged a step of k at a time in workgroup memory.</summary>
        Tile,

        /// <summary>y = x · W for few rows of x, each sum in parts the invocations of a workgroup add side by side.</summary>
        Split,

        /// <summary>dx += g · Wᵀ, an invocation per lanes of k and block of rows of g.</summary>
        TransposedDirect,

        /// <summary>dx += g · Wᵀ, tiled as <see cref="Tile"/>.</summary>
        TransposedTile,

        /// <summary>dx += g · Wᵀ, each sum in parts the invocations of a workgroup add side by side.</summary>
        TransposedSplit,

        /// <summary>Rows widened to float32 as they lie, [rows, k].</summary>
        Expand,

        /// <summary>Rows widened to float32 and transposed, [k, rows].</summary>
        ExpandTransposed,

        /// <summary>Rows looked up by index.</summary>
        Gather,

        /// <summary>One expert's product over its rows.</summary>
        Expert,

        /// <summary>Every expert's product over its rows, their weights read by address.</summary>
        Experts,

        /// <summary>Float32 rows stored with a type's encoder at a cache's positions.</summary>
        CacheWrite,

        /// <summary>A cache's rows widened, without their padding.</summary>
        CacheExpand,
    }

    /// <summary>How a stored weight's scales apply, as far as a kernel is made for it.</summary>
    internal enum StoredScaleForm : byte
    {
        /// <summary>No scales.</summary>
        None,

        /// <summary>One scale a row.</summary>
        Row,

        /// <summary>One scale for all of a program's lanes, which changes along the row.</summary>
        Lanes,

        /// <summary>Lanes may cross scales: one read a value.</summary>
        Value,
    }

    /// <summary>What a kernel over stored values is made for, its programs apart.</summary>
    /// <param name="Form">The operation.</param>
    /// <param name="Width">Invocations a workgroup.</param>
    /// <param name="Rows">Rows of x an invocation multiplies (<see cref="StoredForm.Direct"/>, <see cref="StoredForm.Split"/>, <see cref="StoredForm.Experts"/>).</param>
    /// <param name="Depth">Rows of k staged a step (<see cref="StoredForm.Tile"/>); the invocations that share an output's sums (<see cref="StoredForm.Split"/>); the parts of a sum (<see cref="StoredForm.TransposedSplit"/>).</param>
    /// <param name="Scales">The scales' form.</param>
    /// <param name="Zeros">Whether there are zero points.</param>
    /// <param name="Inline">The largest table kept inside the kernel, in entries.</param>
    /// <param name="Declare">Whether the kernel declares that its floats keep subnormals and round to nearest (KernelBuilder.KeepFloats).</param>
    /// <param name="Flushes">Whether the device flushes subnormals: operations that could meet one keep it themselves.</param>
    /// <param name="Staged">Sums an invocation hands over at a time (<see cref="StoredForm.Split"/>, <see cref="StoredForm.TransposedSplit"/>): what workgroup memory holds of every invocation's.</param>
    /// <param name="Steps">
    /// The program's lanes an invocation takes in one pass over its row, one after another (<see cref="StoredForm.Split"/>,
    /// <see cref="StoredForm.Experts"/>): their loads are under way together, so a sum waits for memory once in so many. A row is
    /// a whole number of such passes.
    /// </param>
    /// <param name="Columns">Outputs an invocation adds side by side (<see cref="StoredForm.Split"/>): each value of x is read once for all of them.</param>
    internal readonly record struct StoredSpec(StoredForm Form, int Width, int Rows = 1, int Depth = 0, StoredScaleForm Scales = StoredScaleForm.None, bool Zeros = false,
        int Inline = 0, bool Declare = false, bool Flushes = false, int Staged = 0, int Steps = 1, int Columns = 1)
    {
        /// <summary>The kernel's name for a program: its form, the program's signature and the shape choices.</summary>
        public string Name(BlockProgram program) =>
            $"stored_{Form.ToString().ToLowerInvariant()}_{program.Signature[..12]}_w{Width}_r{Rows}_d{Depth}_{Scales.ToString().ToLowerInvariant()}{(Zeros ? "_zeros" : "")}{(Steps > 1 ? $"_s{Steps}" : "")}{(Columns > 1 ? $"_c{Columns}" : "")}";
    }

    /// <summary>A kernel over stored values and what its tables storage holds (empty: it binds none).</summary>
    internal readonly record struct StoredKernel(SpirvKernel Kernel, int[] Tables);

    /// <summary>
    /// The kernel of <paramref name="spec"/> decoding with <paramref name="program"/> (a <see cref="StoredForm.CacheWrite"/>:
    /// a type's encoder for one block). Not kept: the backend that runs it does.
    /// </summary>
    public static StoredKernel Stored(StoredSpec spec, BlockProgram program)
    {
        var (savedWidth, savedButterfly) = (t_width, KernelBuilder.t_butterfly);
        (t_width, KernelBuilder.t_butterfly) = (spec.Width, 0);
        try
        {
            string name = spec.Name(program);
            return spec.Form switch
            {
                StoredForm.Direct => StoredDirect(name, spec, program, transposed: false),
                StoredForm.Split => StoredSums(name, spec, program),
                StoredForm.TransposedDirect => StoredDirect(name, spec, program, transposed: true),
                StoredForm.Tile => StoredTile(name, spec, program, transposed: false),
                StoredForm.TransposedTile => StoredTile(name, spec, program, transposed: true),
                StoredForm.TransposedSplit => StoredSplit(name, spec, program),
                StoredForm.Expand => StoredExpand(name, spec, program, transposed: false),
                StoredForm.ExpandTransposed => StoredExpand(name, spec, program, transposed: true),
                StoredForm.Gather => StoredGather(name, spec, program),
                StoredForm.Expert => StoredExpert(name, spec, program),
                StoredForm.Experts => StoredExperts(name, spec, program),
                StoredForm.CacheWrite => StoredCacheWrite(name, spec, program),
                StoredForm.CacheExpand => StoredCacheExpand(name, spec, program),
                _ => throw new ArgumentOutOfRangeException(nameof(spec), spec.Form, "No kernel of this form."),
            };
        }
        finally
        {
            (t_width, KernelBuilder.t_butterfly) = (savedWidth, savedButterfly);
        }
    }

    private static IEnumerable<(string, Func<SpirvKernel>)> StoredKernels()
    {
        // Columns first … + n of y [m, outputs] = (columns_put) or += (columns_add) part [m, n]: a product's panel put in its place.
        foreach (string name in new[] { "columns_put", "columns_add" })
        {
            yield return (name, () =>
            {
                var k = new KernelBuilder(name, Block);
                var (part, y) = (k.Buffer("part"), k.Buffer("y"));
                var (m, n, first, outputs) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("first"), k.PushInt("outputs"));
                Grid(k, m * n, i =>
                {
                    var o = i / n * outputs + first + i % n;
                    y[o] = name == "columns_put" ? part[i] : k.AddRounded(y[o], part[i]);
                });
                return k.Build();
            });
        }
    }

    // Workgroup memory of a tiled stored product: a step of both operands.
    public static int StoredTileBytes(int width, int depth) => 2 * depth * (MatPer * MatSide(width) + 1) * sizeof(float);

    // Rows of stored values within a kernel: their storage, tables and scales, and the decoding of a position's lanes. Its
    // bindings are the weight, then tables, scales and zeros where there are any (Declare), its push constants the last
    // ones: rowBytes, skip, and with scales blockRows, blockColumns, scaleColumns (Push).
    private sealed class StoredRows
    {
        private readonly KernelBuilder _k;
        private readonly BlockProgram _program;
        private readonly StoredScaleForm _form;
        private readonly SpirvBlockEmitter _emitter;
        private readonly Buf? _scales, _zeros;
        private Val _rowBytes, _skip, _blockRows, _blockColumns, _scaleColumns;

        public StoredRows(KernelBuilder k, StoredSpec spec, BlockProgram program, string name = "weight")
        {
            (_k, _program, _form) = (k, program, spec.Scales);
            if (spec.Declare)
            {
                k.KeepFloats();
            }

            var weight = k.Buffer(name);
            Tables = new BlockTables(k, spec.Inline, program);
            _scales = _form == StoredScaleForm.None ? null : k.Buffer("scales");
            _zeros = spec.Zeros ? k.Buffer("zeros") : null;
            _emitter = new SpirvBlockEmitter(k, program, weight, Tables, spec.Flushes);
        }

        // Over a storage and tables declared by the kernel, without scales (a cache).
        public StoredRows(KernelBuilder k, BlockProgram program, Buf cache, BlockTables tables, Val rowBytes, bool flushes)
        {
            (_k, _program, Tables) = (k, program, tables);
            _emitter = new SpirvBlockEmitter(k, program, cache, tables, flushes);
            (_rowBytes, _skip) = (rowBytes, k.UInt(0));
        }

        // One of many weights, its storage and scales read by address, with tables the kernel declared.
        public StoredRows(KernelBuilder k, StoredSpec spec, BlockProgram program, BlockTables tables, Buf weight, Buf? scales, Buf? zeros)
        {
            (_k, _program, _form, Tables, _scales, _zeros) = (k, program, spec.Scales, tables, scales, zeros);
            _emitter = new SpirvBlockEmitter(k, program, weight, tables, spec.Flushes);
        }

        public BlockTables Tables { get; }

        public int Lanes => _program.Lanes;

        public void Push()
        {
            (_rowBytes, _skip) = (_k.PushUInt("rowBytes"), _k.PushUInt("skip"));
            if (_form != StoredScaleForm.None)
            {
                (_blockRows, _blockColumns, _scaleColumns) = (_k.PushInt("blockRows"), _k.PushInt("blockColumns"), _k.PushInt("scaleColumns"));
            }
        }

        // The byte row `row` of the bound storage starts at.
        private Val Start(Val row) => _skip + row.AsUInt() * _rowBytes;

        // A scale and its zero point (null: none).
        private (Val Scale, Val? Zero) ScaleAt(Val row, Val column)
        {
            var group = row / _blockRows;
            var at = _form == StoredScaleForm.Row ? group : group * _scaleColumns + column / _blockColumns;
            return (_scales![at], _zeros is null ? null : _zeros[at]);
        }

        // Decoded values scaled: (value − zero) · scale, each operation rounded alone.
        private Val[] Scaled(Val[] values, Val row, Val at, (Val, Val?)? ofRow)
        {
            if (_form == StoredScaleForm.None)
            {
                return values;
            }

            var shared = _form switch
            {
                StoredScaleForm.Row => ofRow ?? ScaleAt(row, at),
                StoredScaleForm.Lanes => ScaleAt(row, at),
                _ => default((Val, Val?)?),
            };
            if (shared is { } all)
            {
                return all.Item2 is { } z ? _emitter.Scale(values, z, all.Item1) : _emitter.Scale(values, all.Item1);
            }

            var (moved, scales) = (new Val[values.Length], new Val[values.Length]);
            for (int i = 0; i < moved.Length; i++)
            {
                (scales[i], var zero) = ScaleAt(row, at + i);
                moved[i] = zero is { } z ? _emitter.Subtract(values[i], z) : values[i];
            }

            return _emitter.Scale(moved, scales);
        }

        /// <summary>The values from position <paramref name="at"/> (a multiple of the lanes) of row <paramref name="row"/>, whose scales are row <paramref name="scaleRow"/>'s.</summary>
        public Val[] At(Val row, Val scaleRow, Val at)
        {
            var block = at / _program.BlockValues;
            var shared = _emitter.Block(Start(row) + block.AsUInt() * _k.UInt((uint)_program.BlockBytes));
            return Scaled(_emitter.Values(shared, _program.Lanes == _program.BlockValues ? _k.Int(0) : at % _program.BlockValues), scaleRow, at, null);
        }

        /// <summary>The scale and zero point all of a row's values share, read once before a loop over them (null: none, or they change along it).</summary>
        public (Val, Val?)? RowScale(Val scaleRow) => _form == StoredScaleForm.Row ? ScaleAt(scaleRow, _k.Int(0)) : null;

        /// <summary>The values from position <paramref name="at"/> of a row, <paramref name="steps"/> times the lanes (a pass: <see cref="StepsFit"/>), what a block shares worked out once for it; <paramref name="ofRow"/>: <see cref="RowScale"/>.</summary>
        public Val[] Pass(Val row, Val scaleRow, Val at, int steps, (Val, Val?)? ofRow)
        {
            int values = _program.BlockValues, taken = steps * _program.Lanes;
            var (start, first) = (Start(row), at / values);
            var pass = new List<Val>(taken);
            for (int b = 0; b < Math.Max(1, taken / values); b++)
            {
                var block = first + b;
                var shared = _emitter.Block(start + block.AsUInt() * _k.UInt((uint)_program.BlockBytes));
                var inside = taken < values ? at % values : _k.Int(0);
                for (int i = 0; i < Math.Min(taken, values); i += _program.Lanes)
                {
                    pass.AddRange(Scaled(_emitter.Values(shared, inside + i), scaleRow, at + b * values + i, ofRow));
                }
            }

            return [.. pass];
        }

        /// <summary>
        /// <see cref="At"/> for a sum that multiplies several of the values by one factor: they reach it through an integer
        /// operation that changes nothing, which only the row's bytes (below 2^31) tell. A compiler that sees g · (code ·
        /// scale) for many codes of one scale may work out (g · scale) · code, one product for all, and round otherwise;
        /// NVIDIA's does, NoContraction on every operation or not.
        /// </summary>
        public Val[] Factors(Val row, Val scaleRow, Val at) => [.. At(row, scaleRow, at).Select(v => (v.AsUInt() ^ (_rowBytes >> 31)).AsFloat())];

        /// <summary>
        /// <paramref name="body"/>(position, values) for each of the first <paramref name="count"/> values of a row in turn, a
        /// program's lanes at a time; what a block shares (its scale) is worked out once a block. Lanes past
        /// <paramref name="count"/> in its last step are the row's own padding. With <paramref name="steps"/> above 1
        /// (<see cref="StepsFit"/>), so many times the lanes at a time, from one block or several.
        /// </summary>
        public void Each(Val row, Val scaleRow, Val count, bool wholeBlocks, Action<Val, Val[]> body, int steps = 1)
        {
            var start = Start(row);
            (Val, Val?)? ofRow = _form == StoredScaleForm.Row ? ScaleAt(scaleRow, _k.Int(0)) : null;
            int values = _program.BlockValues;
            if (steps > 1)
            {
                int taken = steps * _program.Lanes;
                Val[] Shared(Val block) => _emitter.Block(start + block.AsUInt() * _k.UInt((uint)_program.BlockBytes));
                IEnumerable<Val> Taken(Val[] shared, Val block, Val index, int size) => Enumerable.Range(0, size / _program.Lanes).Select(i => i * _program.Lanes)
                    .SelectMany(i => Scaled(_emitter.Values(shared, index + i), scaleRow, block * values + index + i, ofRow));
                _k.For(_k.Int(0), count / values, Math.Max(1, taken / values), block =>
                {
                    if (taken < values)
                    {
                        var shared = Shared(block);
                        _k.For(_k.Int(0), _k.Int(values), taken, index => body(block * values + index, [.. Taken(shared, block, index, taken)]));
                        return;
                    }

                    // One block after another: the emitter keeps what the last one shares.
                    var together = new List<Val>(taken);
                    for (int b = 0; b < taken / values; b++)
                    {
                        var number = block + b;
                        together.AddRange(Taken(Shared(number), number, _k.Int(0), values));
                    }

                    body(block * values, [.. together]);
                });
                return;
            }

            _k.For(_k.Int(0), wholeBlocks ? count / values : (count + (values - 1)) / values, block =>
            {
                var first = block * values;
                var shared = _emitter.Block(start + block.AsUInt() * _k.UInt((uint)_program.BlockBytes));
                if (_program.Lanes == values)
                {
                    body(first, Scaled(_emitter.Values(shared, _k.Int(0)), scaleRow, first, ofRow));
                    return;
                }

                _k.For(_k.Int(0), wholeBlocks ? _k.Int(values) : _k.Min(_k.Int(values), count - first), _program.Lanes, index =>
                    body(first + index, Scaled(_emitter.Values(shared, index), scaleRow, first + index, ofRow)));
            });
        }
    }

    /// <summary>Whether rows of <paramref name="row"/> values are whole passes of <paramref name="steps"/> times <paramref name="program"/>'s lanes, each whole blocks or a whole part of one.</summary>
    internal static bool StepsFit(BlockProgram program, int steps, long row)
    {
        int taken = steps * program.Lanes;
        return steps == 1 || row % taken == 0 && (taken % program.BlockValues == 0 || program.BlockValues % taken == 0);
    }

    // The inputs an invocation of the experts' product has under way at a time, over all its rows.
    private const int StoredExpertTerms = 64;

    // y[m, first + j] = x[m, k] · W's row j, for the `count` rows bound (outputs `first` on, of n): an invocation an output
    // column, over blocks of Rows rows of x; every output one FMA chain along k from +0, as the float32 kernels'. Transposed:
    // dx[m, k] += g[m, n] · W: an invocation a program's lanes along k, its chains over the bound rows of W in turn.
    private static StoredKernel StoredDirect(string name, StoredSpec spec, BlockProgram program, bool transposed)
    {
        int rows = spec.Rows;
        var k = new KernelBuilder(name, spec.Width);
        var x = k.Buffer(transposed ? "g" : "x");
        var weight = new StoredRows(k, spec, program);
        var y = k.Buffer(transposed ? "dx" : "y");
        var (m, n, depth, first, count) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"), k.PushInt("first"), k.PushInt("count"));
        weight.Push();
        int lanes = weight.Lanes, columns = transposed ? lanes : 1;
        k.For(k.GroupY, (m + (rows - 1)) / rows, block => k.For(k.GlobalX, transposed ? depth / lanes : count, column =>
        {
            var sums = Enumerable.Range(0, rows * columns).Select(_ => k.Local(0f)).ToArray();

            // Where each row of x starts (past m: the last row's, computed and not written).
            var starts = Enumerable.Range(0, rows).Select(r => (rows == 1 ? block : k.Min(block * rows + r, m - 1)) * (transposed ? n : depth)).ToArray();
            if (transposed)
            {
                k.For(k.Int(0), count, j =>
                {
                    var values = weight.Factors(j, first + j, column * lanes);
                    for (int r = 0; r < rows; r++)
                    {
                        var g = x[starts[r] + first + j];
                        for (int i = 0; i < lanes; i++)
                        {
                            sums[r * lanes + i].V = k.Fma(g, values[i], sums[r * lanes + i].V);
                        }
                    }
                });
            }
            else
            {
                weight.Each(column, first + column, depth, wholeBlocks: true, (at, values) =>
                {
                    var inputs = starts.Select(s =>
                    {
                        var from = s + at;
                        return values.Select((_, i) => x[from + i]).ToArray();
                    }).ToArray();
                    for (int r = 0; r < rows; r++)
                    {
                        var sum = sums[r].V;
                        for (int i = 0; i < lanes; i++)
                        {
                            sum = k.Fma(inputs[r][i], values[i], sum);
                        }

                        sums[r].V = sum;
                    }
                });
            }

            for (int r = 0; r < rows; r++)
            {
                int at = r;
                void Write()
                {
                    for (int i = 0; i < columns; i++)
                    {
                        if (transposed)
                        {
                            var o = (block * rows + at) * depth + column * lanes + i;
                            y[o] = k.AddRounded(y[o], sums[at * columns + i].V);
                        }
                        else
                        {
                            y[(block * rows + at) * n + first + column] = sums[at].V;
                        }
                    }
                }

                if (rows == 1)
                {
                    Write();
                }
                else
                {
                    k.If(block * rows + at < m, Write);
                }
            }
        }, k.GridStrideX), k.GroupsY);
        return new StoredKernel(k.Build(), weight.Tables.Words);
    }

    /// <summary>The sums a product in parts (<see cref="StoredForm.Split"/>) adds of every output, whatever its shape choices: a run of values (a unit) goes to each in turn.</summary>
    public const int StoredSumCount = 16;

    // The product of few rows of x, which an invocation an output would leave most of the device without: each output is 16
    // sums, unit u of its terms (Steps · lanes / (16 / S) values, the same for every choice of a type and row) in sum u mod 16,
    // added at the end in turn from +0. S = Depth of a workgroup's invocations share an output, each with 16 / S of its sums and
    // so many units a pass, their loads under way together; neighbours read one row's neighbouring passes. An invocation takes
    // Columns outputs, each value of x read once for them. The sums meet through workgroup memory, Staged outputs of every
    // invocation at a time (at most S, so the workgroup's outputs find an invocation each). One order for every S, width, number
    // of rows and columns: any choice gives any other's bits; the float32 kernels' add in one chain, so theirs to rounding.
    private static StoredKernel StoredSums(string name, StoredSpec spec, BlockProgram program)
    {
        int rows = spec.Rows, parts = spec.Depth, columns = spec.Columns, blocks = spec.Width / parts, staged = spec.Staged, taken = spec.Steps * program.Lanes;
        int held = StoredSumCount / parts, unit = taken / held;
        var k = new KernelBuilder(name, spec.Width);
        var x = k.Buffer("x");
        var weight = new StoredRows(k, spec, program);
        var y = k.Buffer("y");
        var (m, n, depth, first, count) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"), k.PushInt("first"), k.PushInt("count"));
        weight.Push();
        var shared = k.Shared("sums", spec.Width * staged * held);
        var (block, part) = (k.LocalX / parts, k.LocalX % parts);
        k.For(k.GroupY, (m + (rows - 1)) / rows, rowBlock => k.For(k.GroupX, (count + (blocks * columns - 1)) / (blocks * columns), group =>
        {
            var sums = Enumerable.Range(0, rows * columns * held).Select(_ => k.Local(0f)).ToArray();
            var starts = Enumerable.Range(0, rows).Select(r => (rows == 1 ? rowBlock : k.Min(rowBlock * rows + r, m - 1)) * depth).ToArray();
            var from = (group * blocks + block) * columns;
            var outputs = Enumerable.Range(0, columns).Select(c => k.Min(from + c, count - 1)).ToArray();
            var scales = outputs.Select(o => weight.RowScale(first + o)).ToArray();
            k.For(part, k.Select(from < count, depth / taken, k.Int(0)), parts, pass =>
            {
                var at = pass * taken;
                var inputs = starts.Select(s =>
                {
                    var lane = s + at;
                    return Enumerable.Range(0, taken).Select(i => x[lane + i]).ToArray();
                }).ToArray();
                for (int c = 0; c < columns; c++)
                {
                    var values = weight.Pass(outputs[c], first + outputs[c], at, spec.Steps, scales[c]);
                    for (int s = 0; s < rows * held; s++)
                    {
                        var (r, h) = (s / held, s % held);
                        var sum = sums[(r * columns + c) * held + h].V;
                        for (int i = h * unit; i < (h + 1) * unit; i++)
                        {
                            sum = k.Fma(inputs[r][i], values[i], sum);
                        }

                        sums[(r * columns + c) * held + h].V = sum;
                    }
                }
            });

            // The output this invocation completes of the staged ones: column `column` of block `to`.
            var (to, column) = (k.LocalX / staged, k.LocalX % staged);
            for (int r = 0; r < rows; r++)
            {
                var row = rowBlock * rows + r;
                for (int c = 0; c < columns; c += staged)
                {
                    for (int i = 0; i < staged * held; i++)
                    {
                        shared[k.LocalX * (staged * held) + i] = sums[(r * columns + c) * held + i].V;
                    }

                    k.Barrier();
                    var output = (group * blocks + to) * columns + column + c;
                    var writes = (k.LocalX < blocks * staged) & (output < count);
                    k.If(rows == 1 ? writes : writes & (row < m), () =>
                    {
                        var total = k.Local(0f);
                        k.For(k.Int(0), k.Int(parts), s =>
                        {
                            var at = ((to * parts + s) * staged + column) * held;
                            for (int h = 0; h < held; h++)
                            {
                                total.V = k.AddRounded(total.V, shared[at + h]);
                            }
                        });
                        y[row * n + first + output] = total.V;
                    });
                    k.Barrier();
                }
            }
        }, k.GroupsX), k.GroupsY);
        return new StoredKernel(k.Build(), weight.Tables.Words);
    }

    // The transposed product with each sum in S = Depth parts, so an invocation decodes many values of a block at once and the
    // device still has S times as many invocations as blocks of outputs. A workgroup of W takes C = W / S runs of a program's
    // lanes along k: invocation (part s, run c) adds the bound rows s, s + S, … for its lanes, neighbours reading one row's
    // neighbouring blocks. The parts then meet through workgroup memory, Staged lanes of every invocation at a time (at most S,
    // so C · Staged outputs find an invocation each), added in the order of s. The order differs from the float32 kernels': the
    // result is theirs to rounding, not to the bit.
    private static StoredKernel StoredSplit(string name, StoredSpec spec, BlockProgram program)
    {
        int rows = spec.Rows, parts = spec.Depth, runs = spec.Width / parts, staged = spec.Staged;
        var k = new KernelBuilder(name, spec.Width);
        var g = k.Buffer("g");
        var weight = new StoredRows(k, spec, program);
        var dx = k.Buffer("dx");
        var (m, n, depth, first, count) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"), k.PushInt("first"), k.PushInt("count"));
        weight.Push();
        int lanes = weight.Lanes;
        var shared = k.Shared("sums", spec.Width * staged);
        var (part, run, blocks) = (k.LocalX / runs, k.LocalX % runs, depth / lanes);
        k.For(k.GroupY, (m + (rows - 1)) / rows, block => k.For(k.GroupX, (blocks + (runs - 1)) / runs, group =>
        {
            var sums = Enumerable.Range(0, rows * lanes).Select(_ => k.Local(0f)).ToArray();
            var starts = Enumerable.Range(0, rows).Select(r => (rows == 1 ? block : k.Min(block * rows + r, m - 1)) * n + first).ToArray();
            var column = group * runs + run;
            k.For(part, k.Select(column < blocks, count, k.Int(0)), parts, j =>
            {
                var values = weight.At(j, first + j, column * lanes);
                for (int r = 0; r < rows; r++)
                {
                    var factor = g[starts[r] + j];
                    for (int i = 0; i < lanes; i++)
                    {
                        sums[r * lanes + i].V = k.Fma(factor, values[i], sums[r * lanes + i].V);
                    }
                }
            });

            // The sum this invocation completes of the staged ones: lane `lane` of run `to`.
            var (to, lane) = (k.LocalX / staged, k.LocalX % staged);
            var output = (group * runs + to) * lanes + lane;
            var writes = (k.LocalX < runs * staged) & (group * runs + to < blocks);
            for (int r = 0; r < rows; r++)
            {
                var row = block * rows + r;
                for (int from = 0; from < lanes; from += staged)
                {
                    for (int i = 0; i < staged; i++)
                    {
                        shared[k.LocalX * staged + i] = sums[r * lanes + from + i].V;
                    }

                    k.Barrier();
                    k.If(rows == 1 ? writes : writes & (row < m), () =>
                    {
                        var total = k.Local(0f);
                        k.For(k.Int(0), k.Int(parts), s => total.V = k.AddRounded(total.V, shared[(s * runs + to) * staged + lane]));
                        var at = row * depth + output + from;
                        dx[at] = k.AddRounded(dx[at], total.V);
                    });
                    k.Barrier();
                }
            }
        }, k.GroupsX), k.GroupsY);
        return new StoredKernel(k.Build(), weight.Tables.Words);
    }

    // The products above over blocks of T × T outputs, as batched_matmul computes them (S × S invocations, S =
    // MatSide(width), T = 4 S, each keeping 4 × 4 outputs): a step of Depth terms at a time the workgroup stages x's T rows
    // and the weights' T columns, each value of the weights decoded once for all T rows, then every invocation adds the
    // step's terms in turn. Workgroup memory as batched_matmul's: rows of the step padded by one, written only between the
    // barrier ending a step's reads and the barrier before the next step's.
    private static StoredKernel StoredTile(string name, StoredSpec spec, BlockProgram program, bool transposed)
    {
        int side = MatSide(spec.Width), threads = side * side, edge = MatPer * side, stride = edge + 1, step = spec.Depth;
        const int Unrolled = 16;                                          // terms of a step written out in a loop's body
        var k = new KernelBuilder(name, threads);
        var x = k.Buffer(transposed ? "g" : "x");
        var weight = new StoredRows(k, spec, program);
        var y = k.Buffer(transposed ? "dx" : "y");
        var (m, n, depth, first, count) = (k.PushInt("m"), k.PushInt("n"), k.PushInt("k"), k.PushInt("first"), k.PushInt("count"));
        weight.Push();
        int lanes = weight.Lanes;
        var tileA = k.Shared("tileA", step * stride);
        var tileB = k.Shared("tileB", step * stride);
        var tid = k.LocalX;
        var (tx, ty) = (tid % side, tid / side);
        var (rowBase, colBase) = (k.GroupY * edge, k.GroupX * edge);
        var (terms, cols) = transposed ? (count, depth) : (depth, count);
        var sums = Enumerable.Range(0, MatPer * MatPer).Select(_ => k.Local(0f)).ToArray();
        k.For(k.Int(0), terms, step, t =>
        {
            // x[T × step], consecutive invocations along a row.
            k.For(tid, k.Int(edge * step), threads, l =>
            {
                var (r, e) = (l / step, l % step);
                var value = k.Local(0f);
                k.If((rowBase + r < m) & (t + e < terms), () => value.V = x[(rowBase + r) * (transposed ? n : depth) + (transposed ? first + t + e : t + e)]);
                tileA[e * stride + r] = value.V;
            });

            // The weights [step × T], a program's lanes an invocation: along the step's terms, or (transposed) along the columns.
            int groups = (transposed ? edge : step) / lanes;
            k.For(tid, k.Int((transposed ? step : edge) * groups), threads, l =>
            {
                var (line, at) = (l / groups, l % groups * lanes);
                var (row, position) = transposed ? (t + line, colBase + at) : (colBase + line, t + at);
                var values = Enumerable.Range(0, lanes).Select(_ => k.Local(0f)).ToArray();
                k.If((row < count) & (position < depth), () =>
                {
                    var decoded = weight.At(row, first + row, position);
                    for (int i = 0; i < lanes; i++)
                    {
                        values[i].V = decoded[i];
                    }
                });
                for (int i = 0; i < lanes; i++)
                {
                    tileB[transposed ? line * stride + at + i : (at + i) * stride + line] = values[i].V;
                }
            });

            k.Barrier();
            void Add(Val from, int e)
            {
                var a = new Val[MatPer];
                var b = new Val[MatPer];
                for (int i = 0; i < MatPer; i++)
                {
                    a[i] = tileA[from + (e * stride + side * i) + ty];
                    b[i] = tileB[from + (e * stride + side * i) + tx];
                }

                for (int i = 0; i < sums.Length; i++)
                {
                    sums[i].V = k.Fma(a[i / MatPer], b[i % MatPer], sums[i].V);
                }
            }

            k.For(k.Int(0), k.Int(step * stride), Math.Min(step, Unrolled) * stride, from =>
            {
                for (int e = 0; e < Math.Min(step, Unrolled); e++)
                {
                    Add(from, e);
                }
            });
            k.Barrier();
        });

        for (int i = 0; i < sums.Length; i++)
        {
            var (row, col, sum) = (rowBase + ty + side * (i / MatPer), colBase + tx + side * (i % MatPer), sums[i]);
            k.If((row < m) & (col < cols), () =>
            {
                var o = transposed ? row * depth + col : row * n + first + col;
                y[o] = transposed ? k.AddRounded(y[o], sum.V) : sum.V;
            });
        }

        return new StoredKernel(k.Build(), weight.Tables.Words);
    }

    // The `count` bound rows (`first` on, for their scales), values `from` on of each, widened to float32: rows `to` on of
    // w [rows, values] as they lie, or its columns transposed (w [values, rows]). An invocation writes a program's lanes;
    // consecutive ones write consecutive addresses either way.
    private static StoredKernel StoredExpand(string name, StoredSpec spec, BlockProgram program, bool transposed)
    {
        var k = new KernelBuilder(name, spec.Width);
        var weight = new StoredRows(k, spec, program);
        var w = k.Buffer("w");
        var (rows, columns, from) = (k.PushInt("rows"), k.PushInt("values"), k.PushInt("from"));
        var (first, count, to) = (k.PushInt("first"), k.PushInt("count"), k.PushInt("to"));
        weight.Push();
        int lanes = weight.Lanes;
        var groups = columns / lanes;
        Grid(k, count * groups, i =>
        {
            var (row, group) = transposed ? (i % count, i / count) : (i / groups, i % groups);
            var at = group * lanes;
            var values = weight.At(row, first + row, from + at);
            for (int j = 0; j < lanes; j++)
            {
                w[transposed ? (at + j) * rows + to + row : (to + row) * columns + at + j] = values[j];
            }
        });
        return new StoredKernel(k.Build(), weight.Tables.Words);
    }

    // y[i, :] = row indices[i] (clamped to the table, as gather does) of the bound rows, widened; a row outside them is
    // another window's.
    private static StoredKernel StoredGather(string name, StoredSpec spec, BlockProgram program)
    {
        var k = new KernelBuilder(name, spec.Width);
        var weight = new StoredRows(k, spec, program);
        var (indices, y) = (k.Buffer("indices"), k.Buffer("y"));
        var (rows, dim, vocabulary, first, count) = (k.PushInt("rows"), k.PushInt("dim"), k.PushInt("vocabulary"), k.PushInt("first"), k.PushInt("count"));
        weight.Push();
        int lanes = weight.Lanes;
        var groups = dim / lanes;
        Grid(k, rows * groups, i =>
        {
            var at = i % groups * lanes;
            var index = k.Clamp(indices.Int(i / groups), k.Int(0), vocabulary - 1);
            var row = index - first;
            k.If((row >= 0) & (row < count), () =>
            {
                var values = weight.At(row, index, at);
                for (int j = 0; j < lanes; j++)
                {
                    y[i * lanes + j] = values[j];
                }
            });
        });
        return new StoredKernel(k.Build(), weight.Tables.Words);
    }

    // One expert's product over its rows (expert_matmul over a stored weight): workgroups take blocks of ExpertRows rows from
    // the expert's first, their invocations the outputs, each decoding its row of the weight once for the block's rows.
    private static StoredKernel StoredExpert(string name, StoredSpec spec, BlockProgram program)
    {
        var k = new KernelBuilder(name, spec.Width);
        var (x, offsets) = (k.Buffer("x"), k.Buffer("offsets"));
        var weight = new StoredRows(k, spec, program);
        var (bias, y) = (k.Buffer("bias"), k.Buffer("y"));
        var (expert, depth, n, biased) = (k.PushInt("expert"), k.PushInt("k"), k.PushInt("n"), k.PushInt("biased"));
        weight.Push();
        var (begin, end) = (offsets.Int(expert), offsets.Int(expert + 1));
        k.For(k.GroupX, (end - begin + (ExpertRows - 1)) / ExpertRows, block => k.For(k.LocalX, n, spec.Width, j =>
        {
            var row = begin + block * ExpertRows;
            var starts = Enumerable.Range(0, ExpertRows).Select(r => k.Min(row + r, end - 1) * depth).ToArray();
            var sums = starts.Select(_ => k.Local(0f)).ToArray();
            weight.Each(j, j, depth, wholeBlocks: true, (at, values) =>
            {
                for (int r = 0; r < ExpertRows; r++)
                {
                    var from = starts[r] + at;
                    var sum = sums[r].V;
                    for (int i = 0; i < values.Length; i++)
                    {
                        sum = k.Fma(x[from + i], values[i], sum);
                    }

                    sums[r].V = sum;
                }
            });
            for (int r = 0; r < ExpertRows; r++)
            {
                var (at, sum) = (row + r, sums[r]);
                k.If(at < end, () =>
                {
                    k.If(biased.Ne(0), () => sum.V = k.AddRounded(sum.V, bias[j]));
                    y[at * n + j] = sum.V;
                });
            }
        }), k.GroupsX);
        return new StoredKernel(k.Build(), weight.Tables.Words);
    }

    // Every expert's product in one dispatch (ExpertRuns), the weights with their scales and biases read by address: an
    // invocation an output, decoding its row of an expert's weight once for that expert's rows among its spec.Rows.
    private static StoredKernel StoredExperts(string name, StoredSpec spec, BlockProgram program)
    {
        var k = new KernelBuilder(name, spec.Width);
        if (spec.Declare)
        {
            k.KeepFloats();
        }

        var (x, offsets, table) = (k.Buffer("x"), k.Buffer("offsets"), k.Buffer("table"));
        var tables = new BlockTables(k, spec.Inline, program);
        var y = k.Buffer("y");
        var (rows, first, experts, depth, n) = (k.PushInt("rows"), k.PushInt("first"), k.PushInt("experts"), k.PushInt("k"), k.PushInt("n"));
        ExpertRuns(k, spec.Width, spec.Rows, offsets, rows, first, experts, n, (place, from, to, j) =>
        {
            var weight = new StoredRows(k, spec, program, tables, k.Addressed(table, place), spec.Scales == StoredScaleForm.None ? null : k.Addressed(table, place + 2),
                spec.Zeros ? k.Addressed(table, place + 4) : null);
            weight.Push();
            var starts = Enumerable.Range(0, spec.Rows).Select(r => k.Min(from + r, to - 1) * depth).ToArray();
            var sums = starts.Select(_ => k.Local(0f)).ToArray();
            weight.Each(j, j, depth, wholeBlocks: true, (at, values) =>
            {
                // Some terms of every row in turn, their inputs loaded together.
                int terms = Math.Max(4, StoredExpertTerms / starts.Length);
                var inputs = starts.Select(start => start + at).ToArray();
                var running = sums.Select(sum => sum.V).ToArray();
                for (int first = 0; first < values.Length; first += terms)
                {
                    int last = Math.Min(values.Length, first + terms);
                    var loaded = inputs.Select(input => Enumerable.Range(first, last - first).Select(i => x[input + i]).ToArray()).ToArray();
                    for (int r = 0; r < running.Length; r++)
                    {
                        for (int i = first; i < last; i++)
                        {
                            running[r] = k.Fma(loaded[r][i - first], values[i], running[r]);
                        }
                    }
                }

                for (int r = 0; r < running.Length; r++)
                {
                    sums[r].V = running[r];
                }
            }, spec.Steps);
            k.If(k.HasAddress(table, place + 6), () =>
            {
                var bias = k.Addressed(table, place + 6)[j];
                foreach (var sum in sums)
                {
                    sum.V = k.AddRounded(sum.V, bias);
                }
            });
            for (int r = 0; r < sums.Length; r++)
            {
                var (at, sum) = (from + r, sums[r]);
                k.If(at < to, () => y[at * n + j] = sum.V);
            }
        });
        return new StoredKernel(k.Build(), tables.Words);
    }

    /// <summary>The fewest blocks of <paramref name="bytes"/> bytes that end on a word: what one invocation of a cache's write stores.</summary>
    public static int StoredWriteBlocks(int bytes) => (bytes & 3) switch { 0 => 1, 2 => 2, _ => 4 };

    // source [heads · steps, dim] stored with a type's encoder at positions position[0] + step of cache [heads, capacity,
    // words]: an invocation stores the fewest blocks that end on a word (two write no word together), and one a row the blocks
    // after the last whole group (`rest`, 0: none), one kernel for rows of any length. Values past dim are zeros. Several blocks are written one after another
    // in a loop, their bytes put together in the invocation's own words: written out side by side they are so long a program
    // that a driver may take minutes to compile it (four blocks of 32 values in 17 bytes).
    private static StoredKernel StoredCacheWrite(string name, StoredSpec spec, BlockProgram encoder)
    {
        int group = StoredWriteBlocks(encoder.BlockBytes), size = encoder.BlockBytes, words = group * size / 4;
        var k = new KernelBuilder(name, spec.Width);
        if (spec.Declare)
        {
            k.KeepFloats();
        }

        var source = k.Buffer("source");
        var tables = new BlockTables(k, spec.Inline, encoder);
        var (cache, position) = (k.Buffer("cache"), k.Buffer("position"));
        var (heads, steps, capacity, dim) = (k.PushInt("heads"), k.PushInt("steps"), k.PushInt("capacity"), k.PushInt("dim"));
        var (rowWords, groups, rest) = (k.PushInt("words"), k.PushInt("groups"), k.PushInt("rest"));     // a cached row's words, its whole groups and the blocks after them
        var start = position[k.Int(0)].ToInt();
        var each = k.Select(rest > 0, groups + 1, groups);
        var made = group > 1 ? k.LocalArray(words + 1) : null;
        Grid(k, heads * steps * each, i =>
        {
            var (row, part) = (i / each, i % each);
            var to = (row / steps * capacity + start + row % steps) * rowWords + part * words;
            Val[] Encoded(Val from)
            {
                var emitter = new SpirvBlockEmitter(k, encoder, null, tables, spec.Flushes, index =>
                {
                    var at = from + index;
                    return k.Select(at < dim, source[row * dim + k.Min(at, dim - 1)], k.Float(0f));
                });
                return emitter.Values(emitter.Block(k.UInt(0)), k.Int(0));
            }

            if (made is null)
            {
                var stored = Encoded(part * encoder.BlockValues);
                for (int w = 0; w < stored.Length; w++)
                {
                    cache[to + w] = stored[w].AsFloat();
                }

                return;
            }

            for (int w = 0; w <= words; w++)
            {
                made[k.Int(w)] = k.Float(0f);
            }

            var whole = part < groups;
            k.For(k.Int(0), k.Select(whole, k.Int(group), rest), b =>
            {
                var stored = Encoded((part * group + b) * encoder.BlockValues);
                var (at, shift) = (b * size >> 2, ((b * size & 3) << 3));
                Val low = k.Int(0);                                            // what the word before left over
                for (int w = 0; w < stored.Length; w++)
                {
                    var word = stored[w].AsInt();
                    made[at + w] = (made[at + w].AsInt() | word.ShiftLeft(shift) | low).AsFloat();
                    low = k.Select(shift.Eq(0), k.Int(0), word.AsUInt().ShiftRight((32 - k.Max(shift, k.Int(1))).AsUInt()).AsInt());
                }

                made[k.Min(at + stored.Length, k.Int(words))] = low.AsFloat();     // the next block's first word starts from it
            });
            k.For(k.Int(0), k.Select(whole, k.Int(words), (rest * size + 3) >> 2), w => cache[to + w] = made[w]);
        });
        return new StoredKernel(k.Build(), tables.Words);
    }

    // y [rows, dim] = the first dim values of the cache's rows.
    private static StoredKernel StoredCacheExpand(string name, StoredSpec spec, BlockProgram program)
    {
        var k = new KernelBuilder(name, spec.Width);
        var weight = new StoredRows(k, spec, program, "cache");
        var y = k.Buffer("y");
        var (rows, dim) = (k.PushInt("rows"), k.PushInt("dim"));
        weight.Push();
        int lanes = weight.Lanes;
        var groups = (dim + (lanes - 1)) / lanes;
        Grid(k, rows * groups, i =>
        {
            var (row, at) = (i / groups, i % groups * lanes);
            var values = weight.At(row, row, at);
            for (int j = 0; j < lanes; j++)
            {
                int lane = j;
                if (lane == 0)
                {
                    y[row * dim + at] = values[0];
                }
                else
                {
                    k.If(at + lane < dim, () => y[row * dim + at + lane] = values[lane]);
                }
            }
        });
        return new StoredKernel(k.Build(), weight.Tables.Words);
    }
}
