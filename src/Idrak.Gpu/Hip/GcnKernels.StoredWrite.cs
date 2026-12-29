// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Numerics;
using Idrak.Gpu.Abstractions;

namespace Idrak.Gpu.Hip;

// stored_kv_write: rows of floats into a cache's blocks. A lane takes one block, reads its values, runs the type's encoder and
// writes the block's bytes; its neighbours write the bytes beside them, so a block that ends within a word writes its last
// bytes alone, and a row's last block zeros to the word's end.
//
// The encoder comes as one straight program. Written as it is, its code is as long as the program: a wave runs through it
// once, waiting for each line of it to come from memory, and a long one holds more values than a device has registers. So a
// program that repeats itself is written as the loops it was written out from (GcnBlockLoops, GcnLoopPlan), its values
// between them in local memory; what does not repeat, or is short, straight.
internal static partial class GcnKernels
{
    /// <summary>How a block is encoded, and where its values are meanwhile.</summary>
    internal enum StoredHeld : byte
    {
        /// <summary>Straight, all values in registers, read before anything else.</summary>
        All,

        /// <summary>In loops, what one makes for another in local memory.</summary>
        Loops,

        /// <summary>Straight, values read again, with what follows from them in a few steps, where they are used again.</summary>
        Again,

        /// <summary>That, and what still does not fit the registers in local memory.</summary>
        Local,
    }

    // The vector registers alive at once in a kernel that puts others in local memory: some of the 256 are left, since a read
    // takes none that another of its block wrote.
    private const int MostAlive = 200;

    /// <summary>What a cache's writer is written from.</summary>
    /// <param name="Encoder">The block's program; several of the type's blocks as one where they are less than a word.</param>
    /// <param name="Ragged">Whether a row may end within a block: values past it are 0 (and of joined blocks, words past it left alone).</param>
    /// <param name="Unaligned">Whether words are written to any byte.</param>
    internal sealed record StoredWriteForm(BlockProgram Encoder, bool Ragged, bool Unaligned);

    /// <summary>
    /// A cache's writer in one straight pass, its values between their uses as <paramref name="held"/> says, with
    /// <paramref name="threads"/> threads a block (a power of two up to a wave: fewer where the block's <paramref name="localMemory"/> bytes
    /// hold the values of no more).
    /// </summary>
    internal static GcnKernelSource StoredWrite(StoredWriteForm form, StoredHeld held, int threads = StoredWave, int localMemory = int.MaxValue)
    {
        // What does not fit there either stays as it is, for the assembler to refuse with what ran out.
        var kernel = new StoredWriter(form, held, threads, 0).Straight();
        return held == StoredHeld.Local ? GcnSpill.Fit(kernel, MostAlive, "%v1", threads, localMemory) ?? kernel : kernel;
    }

    /// <summary>A cache's writer in the loops of <paramref name="plan"/> (<see cref="LoopsOf"/> its encoder), <paramref name="threads"/> threads a block.</summary>
    internal static GcnKernelSource StoredWriteLoops(StoredWriteForm form, GcnLoopPlan plan, int threads) =>
        new StoredWriter(form, StoredHeld.Loops, threads, 4 * plan.Words * threads).Loops(plan);

    // The steps of a body written in its own order, what it reads first: fewer registers than its outputs one by one.
    private const int LongBody = 400;

    /// <summary>An encoder's program as loops.</summary>
    internal static GcnLoopPlan? LoopsOf(BlockProgram encoder) => GcnLoopPlan.Of(encoder, GcnBlockEmitter.Starts(encoder.Tables));

    private sealed class StoredWriter
    {
        private readonly ProductWriter w = new("stored_kv_write");
        private readonly StoredWriteForm _form;
        private readonly StoredHeld _held;
        private readonly GcnBlockEmitter _emitter;
        private readonly string _dim, _chunk, _first, _source, _target, _saved;
        private readonly bool _masked;
        private readonly int _threads;

        // The cache's address moved on by as many bytes, for the words past an instruction's constant.
        private string _cache;
        private int _reached;

        // The block's first word in its row and the row's last word, where words past it are left alone.
        private readonly string _word = "", _lastWord = "";

        public StoredWriter(StoredWriteForm form, StoredHeld held, int threads, int localBytes)
        {
            (_form, _held, _threads) = (form, held, threads);
            var encoder = form.Encoder;
            w.Head(StoredWriteArguments, threads, localBytes);
            string item = w.V(), last = w.S(), t = w.S(), bits = w.S(), at = w.V(), position = w.S();
            _dim = w.Scalar("dim");
            w.L($"s_lshl_b32 {t}, {w.GroupX}, {BitOperations.Log2((uint)threads)}");
            w.L($"s_sub_u32 {last}, {w.Scalar("total")}, 1");
            w.L($"v_add_u32_e32 {item}, {t}, {w.Tid}");
            w.L($"v_min_u32_e32 {item}, {last}, {item}                 ; the lanes past the last item do it again");
            w.L($"s_load_dword {bits}, {w.Pointer("position")}, 0x0");
            w.L($"v_cvt_u32_f32_e32 {at}, {bits}");
            w.L($"v_readfirstlane_b32 {position}, {at}");
            (string row, _chunk) = w.DivMod(item, w.Scalar("chunks"), w.Reciprocal(w.Scalar("chunks")));
            var (head, step) = w.DivMod(row, w.Scalar("steps"), w.Reciprocal(w.Scalar("steps")));

            // The block's first value and first byte: source[row · dim + chunk · values], cache[(head · capacity + position +
            // step) · 4 · words + chunk · its bytes].
            _first = TimesConstant(w, _chunk, encoder.BlockValues);
            (_source, _target, string cached, string row4, string block) = (w.V(), w.V(), w.V(), w.V(), TimesConstant(w, _chunk, encoder.BlockBytes));
            w.L($"v_mul_lo_u32 {_source}, {row}, {_dim}");
            w.L($"v_add_u32_e32 {_source}, {_first}, {_source}");
            w.L($"v_lshlrev_b32_e32 {_source}, 2, {_source}");
            w.L($"v_mul_lo_u32 {cached}, {head}, {w.Scalar("capacity")}");
            w.L($"v_add_u32_e32 {cached}, {step}, {cached}");
            w.L($"v_add_u32_e32 {cached}, {position}, {cached}");
            w.L($"v_mul_lo_u32 {row4}, {cached}, {w.Scalar("words")}");
            w.L($"v_lshl_add_u32 {_target}, {row4}, 2, {block}");
            _masked = form.Ragged && encoder.JoinedBlocks > 1;
            if (_masked)
            {
                _word = TimesConstant(w, _chunk, encoder.Lanes);
                _lastWord = w.S();
                w.L($"s_sub_u32 {_lastWord}, {w.Scalar("words")}, 1");
            }

            (_cache, _saved) = (w.Pointer("cache"), w.SPair());
            _emitter = new(w, w.Pointer("tables"), encoder.Tables, unaligned: true)
            {
                Place = new("", "", Values: w.Pointer("source"), ValuesOffset: _source), ValuesEnd = encoder.BlockValues,
            };
            _emitter.Begin();
        }

        private static string Text(FormattableString text) => text.ToString(CultureInfo.InvariantCulture);

        // ---- Straight ------------------------------------------------------------------------------------------------

        public GcnKernelSource Straight()
        {
            var encoder = _form.Encoder;
            int words = encoder.Lanes, four = 0;
            if (_held == StoredHeld.Local)
            {
                // Each register written once, alone, whatever lanes are on: what may be moved to local memory. Four values
                // together find no place among the many that hold one.
                _emitter.ReadValue = v => _form.Ragged ? ReadWithin(v) : Load(_source, 4 * v);
            }
            else if (_form.Ragged)
            {
                _emitter.ReadValue = v => ReadInside(_first, v, _source, 4 * v);
            }

            // Words four at a time where nothing else is asked of them.
            int run = _held == StoredHeld.Local || _masked || !WholeWords ? 0 : encoder.BlockBytes / 16 * 4;
            _emitter.Write(encoder.EmitValues(_emitter, encoder.EmitBlock(_emitter)), (e, value) =>
            {
                if (e >= run)
                {
                    StoreWord(e, value, _target, 4 * e);
                    return;
                }

                four = e % 4 == 0 ? w.Range(4) : four;
                w.L($"v_mov_b32_e32 %v{four + e % 4}, {value}");
                if (e % 4 == 3)
                {
                    var (cache, offset) = Cached(4 * (e - 3));
                    w.L($"global_store_dwordx4 {_target}, %v[{four}:{four + 3}], {cache}{ProductWriter.Offset(offset)}");
                }
            }, keepAll: _held == StoredHeld.All);
            return End();
        }

        // ---- A block's values ----------------------------------------------------------------------------------------

        private string Load(string at, int offset)
        {
            string value = w.V();
            (at, offset) = Near(at, offset);
            w.L($"global_load_dword {value}, {at}, {w.Pointer("source")}{ProductWriter.Offset(offset)}");
            return value;
        }

        // An offset within what an instruction holds.
        private (string At, int Offset) Near(string at, int offset)
        {
            if (offset <= GcnBlockEmitter.MostOffset)
            {
                return (at, offset);
            }

            string moved = w.V();
            w.L($"v_add_u32_e32 {moved}, {offset}, {at}");
            return (moved, 0);
        }

        // The value at `at` + `offset`, number `first` + `v` of its row; 0 past the row, where nothing is read. No lane waits for it.
        private string ReadInside(string first, int v, string at, int offset)
        {
            string value = w.V(), left = _dim;
            (at, offset) = Near(at, offset);
            if (v > 0)
            {
                left = w.S();
                w.L($"s_sub_u32 {left}, {_dim}, {v}");
            }

            w.L($"v_mov_b32_e32 {value}, 0");
            w.L($"v_cmp_gt_i32_e32 vcc, {left}, {first}");
            w.L($"s_and_saveexec_b64 {_saved}, vcc");
            w.L($"global_load_dword {value}, {at}, {w.Pointer("source")}{ProductWriter.Offset(offset)}");
            w.L($"s_mov_b64 exec, {_saved}");
            return value;
        }

        // The same with every lane on: past the row the block's first value is read, and 0 taken.
        private string ReadWithin(int v)
        {
            string index = w.V(), offset = w.V(), at = w.V(), read = w.V(), value = w.V(), inside = w.SPair(), bytes = w.V();
            w.L($"v_add_u32_e32 {index}, {v}, {_first}");
            w.L($"v_cmp_gt_u32_e64 {inside}, {_dim}, {index}");
            w.L($"v_mov_b32_e32 {bytes}, {4 * v}");
            w.L($"v_cndmask_b32_e64 {offset}, 0, {bytes}, {inside}");
            w.L($"v_add_u32_e32 {at}, {_source}, {offset}");
            w.L($"global_load_dword {read}, {at}, {w.Pointer("source")}");
            w.L($"v_cndmask_b32_e64 {value}, 0, {read}, {inside}");
            return value;
        }

        // ---- A block's bytes -----------------------------------------------------------------------------------------

        // Whether a word is written by one store: its address is a multiple of 4, or need not be.
        private bool WholeWords => _form.Unaligned || _form.Encoder.BlockBytes % 4 == 0;

        // The cache's address and a constant for the block's byte `offset`.
        private (string Cache, int Offset) Cached(int offset)
        {
            if (Math.Abs(offset - _reached) > GcnBlockEmitter.MostOffset)
            {
                string moved = w.SPair();
                w.L($"s_add_u32 {PairLo(moved)}, {PairLo(w.Pointer("cache"))}, {offset}");
                w.L($"s_addc_u32 {PairHi(moved)}, {PairHi(w.Pointer("cache"))}, 0");
                (_cache, _reached) = (moved, offset);
            }

            return (_cache, offset - _reached);
        }

        // Word e of the block to `at` + `offset`: of the last one the block's own bytes alone.
        private void StoreWord(int e, string value, string at, int offset)
        {
            if (_masked)
            {
                string index = w.V(), kept = w.V(), all = w.V();
                w.L($"v_add_u32_e32 {index}, {e}, {_word}");
                w.L($"v_cmp_eq_u32_e32 vcc, {_lastWord}, {index}");
                w.L($"v_mov_b32_e32 {kept}, {w.Scalar("lastmask")}");
                w.L($"v_mov_b32_e32 {all}, -1");
                w.L($"v_cndmask_b32_e32 {kept}, {all}, {kept}, vcc");
                w.L($"v_and_b32_e32 {kept}, {value}, {kept}");
                w.L($"v_cmp_ge_u32_e32 vcc, {_lastWord}, {index}");
                w.L($"s_and_saveexec_b64 {_saved}, vcc");
                Store("dword", kept, at, offset);
                w.L($"s_mov_b64 exec, {_saved}");
                return;
            }

            int bytes = Math.Min(4, _form.Encoder.BlockBytes - 4 * e);
            if (bytes == 4 && WholeWords)
            {
                Store("dword", value, at, offset);
                return;
            }

            for (int done = 0; done < bytes;)
            {
                bool two = bytes - done >= 2 && (_form.Unaligned || _form.Encoder.BlockBytes % 2 == 0);
                string part = value;
                if (done > 0)
                {
                    part = w.V();
                    w.L($"v_lshrrev_b32_e32 {part}, {8 * done}, {value}");
                }

                Store(two ? "short" : "byte", part, at, offset + done);
                done += two ? 2 : 1;
            }
        }

        private void Store(string width, string value, string at, int offset)
        {
            (string cache, offset) = Cached(offset);
            w.L($"global_store_{width} {at}, {value}, {cache}{ProductWriter.Offset(offset)}");
        }

        // The row's last word past its last block, zeros; and the kernel's end.
        private GcnKernelSource End()
        {
            int bytes = _form.Encoder.BlockBytes, piece = bytes % 2 == 0 ? 2 : 1;
            if (bytes % 4 != 0)
            {
                string left = w.S(), last = w.S(), zero = w.V();
                w.L($"s_mul_i32 {left}, {w.Scalar("chunks")}, {bytes}");
                w.L($"s_sub_u32 {left}, 0, {left}");
                w.L($"s_and_b32 {left}, {left}, 3                     ; the bytes from the row's last block to a word's end");
                w.L($"s_sub_u32 {last}, {w.Scalar("chunks")}, 1");
                w.L($"v_mov_b32_e32 {zero}, 0");
                for (int at = 0; at < 4 - piece; at += piece)
                {
                    string any = w.SPair();
                    w.L($"s_cmp_gt_u32 {left}, {at}");
                    w.L($"s_cselect_b64 {any}, -1, 0");
                    w.L($"v_cmp_eq_u32_e32 vcc, {last}, {_chunk}");
                    w.L($"s_and_b64 {any}, {any}, vcc");
                    w.L($"s_and_saveexec_b64 {_saved}, {any}");
                    Store(piece == 2 ? "short" : "byte", zero, _target, bytes + at);
                    w.L($"s_mov_b64 exec, {_saved}");
                }
            }

            w.L($"s_endpgm");
            return w.Source();
        }

        // ---- In loops ------------------------------------------------------------------------------------------------

        // Where results are that a body after theirs reads from a register.
        private readonly Dictionary<int, (string Register, BlockKind Kind, uint Most)> _left = [];

        // What the bodies' inputs are, by the number the emitter knows them by: an array's element, or a value of the block, and
        // how far it moves from pass to pass.
        private readonly List<(GcnLoopPlan.Held? Array, int First, int By)> _inputs = [];
        private readonly Dictionary<(GcnLoopPlan.Held?, int, int), int> _known = [];

        // The body being written: its passes, the register counting them, and what was worked out for this pass.
        private int _times, _stride;
        private string _pass = "", _lane = "";
        private readonly Dictionary<(string From, int By), string> _walked = [];

        public GcnKernelSource Loops(GcnLoopPlan plan)
        {
            _stride = 4 * _threads;
            _lane = w.V();
            w.L($"v_lshlrev_b32_e32 {_lane}, 2, {w.Tid}");
            _emitter.ReadInputs = Read;
            for (int b = 0; b < plan.Bodies.Count; b++)
            {
                WriteBody(plan, b);
            }

            return End();
        }

        private void WriteBody(GcnLoopPlan plan, int b)
        {
            var body = plan.Bodies[b];
            bool loop = body.Times > 1;

            // What the first pass takes from before the loop, in the registers the passes hand on.
            var carried = plan.CarriedInto(b);
            var handed = new string[carried.Count];
            Enter(1);
            if (carried.Count > 0)
            {
                var starts = new List<(int Which, GcnBlockNode Node)>();
                for (int c = 0; c < handed.Length; c++)
                {
                    bool truth = carried[c].Kind == BlockKind.Bool;
                    handed[c] = truth ? w.SPair() : w.V();
                    if (truth && carried[c].Initial is GcnLoopPlan.Number known)
                    {
                        w.L($"s_mov_b64 {handed[c]}, {(known.Bits[0] != 0 ? -1 : 0)}");
                    }
                    else
                    {
                        starts.Add((c, NodeOf(carried[c].Initial)));
                    }
                }

                _emitter.Write([.. starts.Select(s => s.Node)], (i, value) => Copy(handed[starts[i].Which], value, carried[starts[i].Which].Kind));
            }

            string again = w.NewLabel();
            if (loop)
            {
                _pass = w.S();
                w.L($"s_mov_b32 {_pass}, 0");
            }

            w.Label(again);
            Enter(body.Times);
            var nodes = new GcnBlockNode?[body.Length];
            var outputs = new List<GcnBlockNode>();
            var uses = new List<Action<string>>();
            var next = new string[handed.Length];
            for (int j = 0; j < body.Length; j++)
            {
                int position = j, step = body.Start + j;
                var x = plan.Steps[step];
                GcnBlockNode Operand(int o) =>
                    plan.InputOf(b, position, o) is { } input ? NodeOf(input)
                    : plan.Taken(b, position, o) is >= 0 and var c ? _emitter.Register(handed[c], carried[c].Kind, uint.MaxValue)
                    : nodes[plan.Own(b, position, o)]!;

                if (x.Op is GcnBlockLoops.Store or GcnBlockLoops.StoreEnd)
                {
                    int by = loop ? 4 * (plan.Steps[step + body.Length].Value - x.Value) : 0;
                    outputs.Add(Operand(0));
                    uses.Add(value =>
                    {
                        var (at, offset) = Walk(_target, by, 4 * x.Value);
                        StoreWord(x.Value, value, at, offset);
                    });
                    continue;
                }

                var node = nodes[j] = x.Op switch
                {
                    BlockOp.Value => InputNode(null, x.Value, loop ? plan.Steps[step + body.Length].Value - x.Value : 0, BlockKind.Float, uint.MaxValue),
                    BlockOp.Table => TableOf(plan.TablesOf(b, j), x, Operand(0)),
                    _ => Operation(x.Op, x.Kind, Operand),
                };

                // Everything the result goes to, as soon as it is there.
                var to = new List<Action<string>>();
                foreach (var (array, element) in plan.Into(step))
                {
                    array.Most = Math.Max(array.Most, node.Most);
                    int by = loop ? body.Length / array.By : 0;
                    to.Add(value =>
                    {
                        if (array.Kind == BlockKind.Bool)
                        {
                            string mask = value;
                            value = w.V();
                            w.L($"v_cndmask_b32_e64 {value}, 0, 1, {mask}");
                        }

                        var (at, offset) = Walk(_lane, by * array.Stride * _stride, array.WordOf(element) * _stride);
                        w.L($"ds_write_b32 {at}, {value}{ProductWriter.Offset(offset)}");
                    });
                }

                int leaves = step + (body.Times - 1) * body.Length;
                if (plan.Leaves(leaves))
                {
                    to.Add(value => _left[leaves] = (Own(value), x.Kind, node.Most));
                }

                for (int c = 0; c < handed.Length; c++)
                {
                    if (carried[c].Position == j)
                    {
                        int which = c;
                        to.Add(value => next[which] = Own(value));
                    }
                }

                if (to.Count > 0)
                {
                    outputs.Add(node);
                    uses.Add(value => to.ForEach(use => use(value)));
                }

                // A register the passes hand on is written at the pass's end: a result that is no more than it needs its own.
                string Own(string value)
                {
                    if (Array.IndexOf(handed, value) < 0)
                    {
                        return value;
                    }

                    string own = x.Kind == BlockKind.Bool ? w.SPair() : w.V();
                    Copy(own, value, x.Kind);
                    return own;
                }
            }

            _emitter.Write(outputs, (i, value) => uses[i](value), keepAll: body.Length <= LongBody);
            for (int c = 0; c < handed.Length; c++)
            {
                Copy(handed[c], next[c], carried[c].Kind);
            }

            if (loop)
            {
                w.L($"s_add_u32 {_pass}, {_pass}, 1");
                w.L($"s_cmp_lt_u32 {_pass}, {body.Times}");
                w.L($"s_cbranch_scc1 {again}");
            }
        }

        private void Enter(int times)
        {
            _times = times;
            _walked.Clear();
        }

        private void Copy(string to, string value, BlockKind kind) =>
            w.L(kind == BlockKind.Bool ? (FormattableString)$"s_mov_b64 {to}, {value}" : $"v_mov_b32_e32 {to}, {value}");

        // Where a pass is that starts at `from` + `offset` and moves on by `by` bytes: a register, never below zero, and a constant.
        private (string At, int Offset) Walk(string from, int by, int offset)
        {
            if (_times == 1 || by == 0)
            {
                return (from, offset);
            }

            if (!_walked.TryGetValue((from, by), out string? at))
            {
                string moved = w.S(), pass = _pass;
                if (by < 0)
                {
                    pass = w.S();
                    w.L($"s_sub_u32 {pass}, {_times - 1}, {_pass}");
                }

                at = w.V();
                w.L($"s_mul_i32 {moved}, {pass}, {Math.Abs(by)}");
                w.L($"v_add_u32_e32 {at}, {moved}, {from}");
                _walked[(from, by)] = at;
            }

            return (at, by < 0 ? offset + by * (_times - 1) : offset);
        }

        // ---- What a body reads ---------------------------------------------------------------------------------------

        private GcnBlockNode NodeOf(GcnLoopPlan.Input input)
        {
            switch (input)
            {
                case GcnLoopPlan.Number number:
                    return NumberOf(number);
                case GcnLoopPlan.Register(int step):
                    var (register, kind, most) = _left[step];
                    return _emitter.Register(register, kind, most);
                case GcnLoopPlan.Element(var array, int first, int by):
                    return InputNode(array, first, by, array.Kind, array.Most);
                case GcnLoopPlan.Again again:
                    return Operation(again.Op, again.Kind, o => NodeOf(again.Operands[o]));
                default:
                    throw new InvalidOperationException($"An input of another kind: {input}.");
            }
        }

        private GcnBlockNode InputNode(GcnLoopPlan.Held? array, int first, int by, BlockKind kind, uint most)
        {
            if (!_known.TryGetValue((array, first, by), out int id))
            {
                _known[(array, first, by)] = id = _inputs.Count;
                _inputs.Add((array, first, by));
            }

            return kind == BlockKind.Bool ? _emitter.Binary(BlockOp.Less, _emitter.Int(0), _emitter.Input(id, BlockKind.Int, 1)) : _emitter.Input(id, kind, most);
        }

        private GcnBlockNode Operation(BlockOp op, BlockKind kind, Func<int, GcnBlockNode> operand) => op switch
        {
            BlockOp.Select => _emitter.Select(operand(0), operand(1), operand(2), kind),
            BlockOp.ToFloat or BlockOp.AsFloat or BlockOp.HalfToFloat or BlockOp.AsInt or BlockOp.ToInt or BlockOp.ToHalf => _emitter.Unary(op, operand(0)),
            _ => _emitter.Binary(op, operand(0), operand(1)),
        };

        private GcnBlockNode TableOf(GcnLoopPlan.Number starts, GcnBlockLoops.Step x, GcnBlockNode index)
        {
            var table = _form.Encoder.Tables[x.Value];
            return Same(starts.Bits) ? _emitter.Table(x.Value, table, index) : _emitter.TableFrom(NumberOf(starts), index, table.Kind, uint.MaxValue);
        }

        private static bool Same(int[] bits) => bits.AsSpan().IndexOfAnyExcept(bits[0]) < 0;

        // A number that may change from pass to pass, on the scalar unit: a step a pass, or what it is from some passes on.
        private GcnBlockNode NumberOf(GcnLoopPlan.Number number)
        {
            int[] bits = number.Bits;
            if (Same(bits))
            {
                return number.Kind == BlockKind.Float ? _emitter.Float(BitConverter.Int32BitsToSingle(bits[0])) : _emitter.Int(bits[0]);
            }

            if (number.Kind == BlockKind.Bool)
            {
                throw new InvalidOperationException("A truth value that changes from pass to pass.");
            }

            int by = bits[1] - bits[0];
            bool even = true;
            uint most = 0;
            for (int k = 0; k < bits.Length; k++)
            {
                even &= bits[k] == bits[0] + k * by;
                most = Math.Max(most, (uint)bits[k]);
            }

            string value = w.S();
            if (even)
            {
                w.L($"s_mul_i32 {value}, {_pass}, {by}");
                if (bits[0] != 0)
                {
                    string sum = w.S();
                    w.L($"s_add_u32 {sum}, {value}, {bits[0]}");
                    value = sum;
                }
            }
            else
            {
                w.L($"s_mov_b32 {value}, {bits[0]}");
                for (int k = 1; k < bits.Length; k++)
                {
                    if (bits[k] != bits[k - 1])
                    {
                        string now = w.S();
                        w.L($"s_cmp_lt_u32 {_pass}, {k}");
                        w.L($"s_cselect_b32 {now}, {value}, {bits[k]}");
                        value = now;
                    }
                }
            }

            return _emitter.Register(value, number.Kind, most);
        }

        // Inputs that are read together, each to its register: elements of arrays, and the block's values, four in a row by one instruction.
        private string[] Read(int[] ids)
        {
            var registers = new string[ids.Length];
            var values = new List<(int First, int By, int Id)>();
            for (int i = 0; i < ids.Length; i++)
            {
                var (array, first, by) = _inputs[ids[i]];
                if (array is null)
                {
                    values.Add((first, by, i));
                    continue;
                }

                var (at, offset) = Walk(_lane, by * array.Stride * _stride, array.WordOf(first) * _stride);
                registers[i] = w.V();
                w.L($"ds_read_b32 {registers[i]}, {at}{ProductWriter.Offset(offset)}");
            }

            values.Sort();
            for (int i = 0; i < values.Count;)
            {
                var (first, by, _) = values[i];
                var (at, offset) = Walk(_source, 4 * by, 4 * first);
                if (_form.Ragged)
                {
                    var (index, more) = Walk(_first, by, first);
                    registers[values[i++].Id] = ReadInside(index, more, at, offset);
                    continue;
                }

                int run = 1;
                while (run < 4 && i + run < values.Count && values[i + run].First == first + run && values[i + run].By == by)
                {
                    run++;
                }

                int take = run == 4 ? 4 : run >= 2 ? 2 : 1, to = w.Range(take);
                (at, offset) = Near(at, offset);
                w.L($"global_load_dword{(take == 1 ? "" : Text($"x{take}"))} {(take == 1 ? Text($"%v{to}") : Text($"%v[{to}:{to + take - 1}]"))}, {at}, {w.Pointer("source")}{ProductWriter.Offset(offset)}");
                for (int k = 0; k < take; k++)
                {
                    registers[values[i++].Id] = Text($"%v{to + k}");
                }
            }

            return registers;
        }
    }
}
