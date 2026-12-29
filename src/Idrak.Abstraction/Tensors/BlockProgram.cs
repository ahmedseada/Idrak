// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Idrak.Abstraction;

/// <summary>What a value of a <see cref="BlockProgram"/> is: a 32-bit integer, a float32 or a truth value.</summary>
public enum BlockKind : byte
{
    /// <summary>A 32-bit integer (its arithmetic wraps; an operation that depends on the sign says how it reads it).</summary>
    Int,

    /// <summary>A float32.</summary>
    Float,

    /// <summary>A truth value (a comparison's result, a selection's condition).</summary>
    Bool,
}

/// <summary>
/// The operations of a <see cref="BlockProgram"/>. Float operations are each rounded to float32 on their own, to nearest
/// with ties to even and subnormals kept: a device must never fuse two of them, so every device gives the CPU's bits (a NaN
/// is a NaN; its payload is not part of the contract).
/// </summary>
public enum BlockOp : byte
{
    /// <summary>The constant <see cref="BlockInstruction.Value"/> (a float's bits for a float).</summary>
    Constant,

    /// <summary>The position in the block of the first value decoded, a multiple of <see cref="BlockProgram.Lanes"/>.</summary>
    Index,

    /// <summary>
    /// <see cref="BlockInstruction.Value"/> bytes (1, 2 or 4, little-endian, widened with zeros) of the block, from byte A + B
    /// (B always a constant), aligned to at least <see cref="BlockInstruction.Alignment"/> bytes in the stored rows.
    /// </summary>
    Load,

    /// <summary>Entry A of <see cref="BlockProgram.Tables"/>[<see cref="BlockInstruction.Value"/>].</summary>
    Table,

    /// <summary>A + B.</summary>
    Add,

    /// <summary>A − B.</summary>
    Subtract,

    /// <summary>A · B, its low 32 bits.</summary>
    Multiply,

    /// <summary>A and B, bit by bit.</summary>
    And,

    /// <summary>A or B, bit by bit.</summary>
    Or,

    /// <summary>A exclusive-or B, bit by bit.</summary>
    Xor,

    /// <summary>A shifted left by B (0 to 31).</summary>
    ShiftLeft,

    /// <summary>A shifted right by B (0 to 31), zeros coming in.</summary>
    ShiftRight,

    /// <summary>A shifted right by B (0 to 31), its sign coming in.</summary>
    ShiftRightSigned,

    /// <summary>Whether the integers A and B are equal.</summary>
    Equal,

    /// <summary>Whether the signed integer A is below B.</summary>
    Less,

    /// <summary>B where the truth value A holds, else C.</summary>
    Select,

    /// <summary>The signed integer A as the nearest float32.</summary>
    ToFloat,

    /// <summary>The integer A's bits read as a float32.</summary>
    AsFloat,

    /// <summary>The low 16 bits of A read as an IEEE half, widened exactly.</summary>
    HalfToFloat,

    /// <summary>A + B in float32, rounded.</summary>
    FloatAdd,

    /// <summary>A − B in float32, rounded.</summary>
    FloatSubtract,

    /// <summary>A · B in float32, rounded.</summary>
    FloatMultiply,

    /// <summary>A / B in float32, as the device divides (encoders only: a device may be a unit in the last place off).</summary>
    FloatDivide,

    /// <summary>Whether the float A is below B (false for a NaN).</summary>
    FloatLess,

    /// <summary>The float A's bits as an integer.</summary>
    AsInt,

    /// <summary>The float A rounded to the nearest integer, ties to even, saturated to 32 bits; a NaN gives 0.</summary>
    ToInt,

    /// <summary>The float A as the nearest IEEE half's 16 bits, ties to even.</summary>
    ToHalf,

    /// <summary>The float at position A of the block being encoded (an encoder's input; A always a constant).</summary>
    Value,
}

/// <summary>One instruction of a <see cref="BlockProgram"/>; its operands are earlier instructions, by position.</summary>
/// <param name="Op">The operation.</param>
/// <param name="Kind">What it gives.</param>
/// <param name="A">Its first operand, or −1.</param>
/// <param name="B">Its second operand, or −1.</param>
/// <param name="C">Its third operand, or −1.</param>
/// <param name="Value">A constant's bits, a load's bytes, a table's number; else 0.</param>
/// <param name="Alignment">The bytes a load's address is known to be a multiple of (1, 2 or 4); else 0.</param>
/// <param name="PerBlock">Whether it is the same for every value of a block (a scale), so a kernel computes it once a block.</param>
public readonly record struct BlockInstruction(BlockOp Op, BlockKind Kind, int A, int B, int C, int Value, int Alignment, bool PerBlock);

/// <summary>Constants a <see cref="BlockProgram"/> looks values up in (a grid, a non-linear code's values), as 32-bit words.</summary>
public sealed class BlockTable
{
    private readonly int[] _words;

    /// <summary>A table of integers.</summary>
    public BlockTable(ReadOnlySpan<int> values) => (_words, Kind) = (values.ToArray(), BlockKind.Int);

    /// <summary>A table of floats.</summary>
    public BlockTable(ReadOnlySpan<float> values) => (_words, Kind) = (MemoryMarshal.Cast<float, int>(values).ToArray(), BlockKind.Float);

    /// <summary>Whether the entries are integers or floats.</summary>
    public BlockKind Kind { get; }

    /// <summary>The entries (a float's bits for a table of floats).</summary>
    public ReadOnlySpan<int> Words => _words;

    // The largest entry, read without a sign: what a program knows of a value looked up.
    internal uint Largest
    {
        get
        {
            if (_largest is not { } largest)
            {
                largest = 0;
                foreach (int word in _words)
                {
                    largest = Math.Max(largest, (uint)word);
                }

                _largest = largest;
            }

            return largest;
        }
    }

    private uint? _largest;
}

// A program being made passed the length it may have (BlockBuilder.MostInstructions).
internal sealed class ProgramTooLongException : Exception;

/// <summary>Writes the value of a stored block at <paramref name="index"/> with <paramref name="block"/>'s operations.</summary>
/// <param name="block">The block's bytes and the operations.</param>
/// <param name="index">The value's position in the block (0 to its values less 1).</param>
/// <returns>The value, a float.</returns>
public delegate BlockValue BlockDecode(BlockBuilder block, BlockValue index);

/// <summary>Writes the values at <paramref name="index"/>, index + 1, ... of a stored block together, sharing what they share.</summary>
/// <param name="block">The block's bytes and the operations.</param>
/// <param name="index">The first value's position, a multiple of the lanes.</param>
/// <returns>As many floats as the program has lanes.</returns>
public delegate BlockValue[] BlockLaneDecode(BlockBuilder block, BlockValue index);

/// <summary>Writes a block's stored bytes from its values (<see cref="BlockBuilder.Value"/>), as 32-bit little-endian words.</summary>
/// <param name="block">The block's values and the operations.</param>
/// <returns>The block's bytes, four a word (the last word's spare high bytes zero).</returns>
public delegate BlockValue[] BlockEncode(BlockBuilder block);

/// <summary>
/// How a stored block gives its float32 values, described once and for every device: a short program of integer and float
/// operations on the block's bytes, with no loops. A type carries one (<see cref="ElementType.Decoder"/>), and each device
/// makes its own kernels from it (PTX, SPIR-V, GCN, the CPU's vectors), so a new type multiplies everywhere from its
/// definition alone. A type that is also written on devices (a key/value cache's) describes its encoding the same way
/// (<see cref="CreateEncoder"/>, <see cref="ElementType.Encoder"/>). Written with <see cref="Create"/> as C# arithmetic; the builder folds constants, shares repeated work
/// and simplifies positions it knows, so <see cref="Widen"/> turns the plain program into one that decodes several values at
/// a time. A device of another package translates it with <see cref="IBlockEmitter{T}"/>.
/// </summary>
/// <example>
/// <code>
/// // Blocks of 32 signed bytes after a float16 scale.
/// var decoder = BlockProgram.Create(32, 34, (b, i) =&gt; b.SByte(i + 2).ToFloat() * b.Half(0));
/// ElementTypes.Register(new ElementType { Name = "my_q8", Summary = "...", BlockSize = 32, BlockBits = 34 * 8, Decoder = decoder });
/// </code>
/// </example>
public sealed class BlockProgram
{
    // The most values of a joined block whose blocks are found from the position (Widen): rows are whole blocks, so a longer one
    // would fit next to none, and up to here a position's block follows from one 32-bit product (BlockBuilder.Locate).
    private const int MostJoinedValues = 1 << 15;

    private readonly BlockLaneDecode _body;
    private readonly BlockEncode? _encode;
    private readonly ConcurrentDictionary<int, BlockProgram> _widened = new();
    private readonly BlockInstruction[] _instructions;
    private readonly BlockTable[] _tables;
    private readonly int[] _outputs;
    private string? _signature;
    private BlockEvaluator? _evaluator;
    private volatile BlockRunner? _compiled;
    private volatile bool _compileTried, _shippedSought;
    private readonly Lock _compiling = new();
    private long _decoded;

    // Values a program decodes before its vector code is made (some milliseconds' work): fewer cost less interpreted.
    private const int CompileAfter = 1 << 18;

    // Whether this program's vector code decodes faster than `other` here: the best of a few runs each over the same blocks,
    // taken in turn.
    internal bool IsFasterThan(ElementDecoder other)
    {
        if (Compile() is not { } compiled)
        {
            return false;
        }

        int blocks = Math.Max(1, (1 << 13) / BlockValues);
        var bytes = new byte[checked(blocks * BlockBytes)];                // zeros would let a decoder skip work: any bytes
        new Random(1).NextBytes(bytes);
        var values = new float[blocks * BlockValues];
        long mine = long.MaxValue, theirs = long.MaxValue;
        for (int run = 0; run < 8; run++)
        {
            long start = Stopwatch.GetTimestamp();
            compiled.Run(bytes, values);
            long middle = Stopwatch.GetTimestamp();
            other(bytes, values);
            (mine, theirs) = (Math.Min(mine, middle - start), Math.Min(theirs, Stopwatch.GetTimestamp() - middle));
        }

        return mine < theirs;
    }

    // The same for an encoder against a type's own storing; false too where they do not store the same bytes.
    internal bool IsFasterThan(ElementEncoder other)
    {
        if (Compile() is not { } compiled)
        {
            return false;
        }

        int blocks = Math.Max(1, (1 << 13) / BlockValues);
        var random = new Random(1);
        var values = new float[blocks * BlockValues];
        for (int i = 0; i < values.Length; i++)
        {
            // Ordinary values, and among them the ends: large, small, zero and infinite ones.
            values[i] = (random.NextSingle() - 0.5f) * (i % 7 == 0 ? MathF.Pow(2f, random.Next(-140, 128)) : 2f);
            values[i] = (i % 97) switch { 0 => 0f, 1 => -0f, 2 => float.PositiveInfinity, _ => values[i] };
        }

        byte[] stored = new byte[checked(blocks * BlockBytes)], theirs = new byte[stored.Length];
        long mine = long.MaxValue, others = long.MaxValue;
        for (int run = 0; run < 8; run++)
        {
            long start = Stopwatch.GetTimestamp();
            compiled.Encode(values, stored);
            long middle = Stopwatch.GetTimestamp();
            other(values, theirs);
            (mine, others) = (Math.Min(mine, middle - start), Math.Min(others, Stopwatch.GetTimestamp() - middle));
        }

        return mine < others && stored.AsSpan().SequenceEqual(theirs);
    }

    // The program's vector code, made by the thread whose values reach the count that pays for it; null before, and where
    // there is none.
    private BlockRunner? Compiled(int values)
    {
        return _compileTried ? _compiled : Interlocked.Add(ref _decoded, values) >= CompileAfter || IsShipped() ? Compile() : null;
    }

    // Whether its vector code came with the library or an app: nothing to make, so it runs from the first values. Looked up once.
    private bool IsShipped()
    {
        if (_shippedSought)
        {
            return false;                                                  // the first look compiled it, or there is none
        }

        _shippedSought = true;
        return CompiledBlocks.Width > 0 && CompiledBlocks.Find(this, CompiledBlocks.Width) is not null;
    }

    private BlockRunner? Compile()
    {
        lock (_compiling)
        {
            if (!_compileTried)
            {
                _compiled = BlockRunner.TryCreate(this);
                _compileTried = true;
            }

            return _compiled;
        }
    }

    private BlockProgram(int values, int bytes, int lanes, BlockLaneDecode body, int? at, int joined = 1)
    {
        (BlockValues, BlockBytes, Lanes, _body, JoinedBlocks) = (values, bytes, lanes, body, joined);
        var builder = new BlockBuilder(values, bytes, lanes);
        var index = at is { } constant ? builder.Int(constant) : builder.IndexValue();
        _encode = null;
        var outputs = body(builder, index) ?? throw new ArgumentException("The program gave no values.", nameof(body));
        if (outputs.Length != lanes)
        {
            throw new ArgumentException($"The program gave {outputs.Length} values; {lanes} lanes need as many.", nameof(body));
        }

        (_instructions, _tables, _outputs) = builder.Finish(outputs);
    }

    /// <summary>
    /// The program decoding blocks of <paramref name="blockValues"/> values in <paramref name="blockBytes"/> bytes, one value at
    /// a time. A type of less than a byte a value describes the smallest whole bytes (int4: 2 values in 1 byte).
    /// </summary>
    /// <exception cref="ArgumentException">The program gives something else than a float.</exception>
    public static BlockProgram Create(int blockValues, int blockBytes, BlockDecode decode)
    {
        ArgumentNullException.ThrowIfNull(decode);
        return CreateLanes(blockValues, blockBytes, 1, (b, i) => [decode(b, i)]);
    }

    /// <summary>
    /// The program decoding <paramref name="lanes"/> values together, at positions that are multiples of
    /// <paramref name="lanes"/> (a power of two that divides <paramref name="blockValues"/>): what a type gives as its
    /// <see cref="ElementType.LaneDecoder"/> when it knows a faster way than its plain decoder widened.
    /// </summary>
    /// <exception cref="ArgumentException">The lanes do not divide the block, or the program gives another number of values or something else than floats.</exception>
    public static BlockProgram CreateLanes(int blockValues, int blockBytes, int lanes, BlockLaneDecode decode)
    {
        ArgumentNullException.ThrowIfNull(decode);
        ArgumentOutOfRangeException.ThrowIfLessThan(blockValues, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(blockBytes, 1);
        CheckLanes(lanes);
        if (blockValues % lanes != 0)
        {
            throw new ArgumentException($"{lanes} lanes do not divide a block of {blockValues} values.", nameof(lanes));
        }

        return new BlockProgram(blockValues, blockBytes, lanes, decode, null);
    }

    private BlockProgram(int values, int bytes, BlockEncode encode, int blocks, int most = int.MaxValue)
    {
        (BlockValues, BlockBytes, Lanes, _body, _encode, JoinedBlocks) = (checked(values * blocks), checked(bytes * blocks), (checked(bytes * blocks) + 3) / 4, null!, encode, blocks);
        var builder = new BlockBuilder(BlockValues, BlockBytes, encoding: true) { MostInstructions = most };
        var words = new BlockValue[Lanes];
        for (int b = 0; b < blocks; b++)
        {
            using (builder.Block(b * values))
            {
                var part = encode(builder);
                if (part is null || part.Length != (bytes + 3) / 4)
                {
                    throw new ArgumentException($"The encoder gave {part?.Length ?? 0} words; a block of {bytes} bytes takes {(bytes + 3) / 4}.", nameof(encode));
                }

                // The block's words at its byte: whole, or shifted across two words.
                int at = b * bytes, shift = 8 * (at & 3);
                for (int w = 0; w < part.Length; w++)
                {
                    int left = bytes - 4 * w;
                    var word = left < 4 ? part[w] & ((1 << (8 * left)) - 1) : part[w];
                    Join(ref words[(at >> 2) + w], shift == 0 ? word : word << shift);
                    if (shift != 0 && (at >> 2) + w + 1 < words.Length)
                    {
                        Join(ref words[(at >> 2) + w + 1], word >> (32 - shift));
                    }
                }
            }
        }

        (_instructions, _tables, _outputs) = builder.Finish(words, BlockKind.Int);

        static void Join(ref BlockValue word, BlockValue bits) => word = word.Builder is null ? bits : word | bits;
    }

    /// <summary>
    /// The program storing blocks of <paramref name="blockValues"/> values in <paramref name="blockBytes"/> bytes: its
    /// <see cref="Outputs"/> are the block's words. Its body may loop over the block's values in C# (the largest magnitude,
    /// say): the loop is written out.
    /// </summary>
    /// <exception cref="ArgumentException">It gives another number of words than the bytes take, or something else than integers.</exception>
    public static BlockProgram CreateEncoder(int blockValues, int blockBytes, BlockEncode encode)
    {
        ArgumentNullException.ThrowIfNull(encode);
        ArgumentOutOfRangeException.ThrowIfLessThan(blockValues, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(blockBytes, 1);
        return new BlockProgram(blockValues, blockBytes, encode, 1);
    }

    // The same, given up (ProgramTooLongException) at `most` instructions.
    internal static BlockProgram EncoderWithin(int blockValues, int blockBytes, BlockEncode encode, int most) => new(blockValues, blockBytes, encode, 1, most);

    /// <summary>Whether it stores values (<see cref="CreateEncoder"/>) rather than decoding them.</summary>
    public bool Encodes => _encode is not null;

    /// <summary>
    /// The encoder of <paramref name="blocks"/> blocks one after another as one block, its words whole: a cached row's, which a
    /// device writes a word at a time though a block's bytes end within one. Made once for each number.
    /// </summary>
    public BlockProgram Join(int blocks)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(blocks, 1);
        return !Encodes ? throw new InvalidOperationException("Only an encoder's blocks are joined; a decoder is widened.")
            : blocks == 1 ? this
            : _widened.GetOrAdd(blocks, static (count, program) => new BlockProgram(program.BlockValues, program.BlockBytes, program._encode!, count), this);
    }

    /// <summary>Values a block holds.</summary>
    public int BlockValues { get; }

    /// <summary>Bytes a block takes.</summary>
    public int BlockBytes { get; }

    /// <summary>
    /// Blocks of the program it was made from that one of this one's holds: 1, or as many as <see cref="Widen"/> or <see cref="Join"/>
    /// put together. Where a decoder joins several and still takes more than one step to a block (blocks of 3 values, 8 at a
    /// time: 24 values in 3 steps), which of them a value lies in follows from the position, so a kernel that writes the steps
    /// out one after another (<see cref="At"/>) leaves that arithmetic out.
    /// </summary>
    public int JoinedBlocks { get; }

    /// <summary>Values the program gives at a time (an encoder's words).</summary>
    public int Lanes { get; }

    /// <summary>The instructions, each after its operands.</summary>
    public ReadOnlySpan<BlockInstruction> Instructions => _instructions;

    /// <summary>The instructions giving the values, by position: <see cref="Lanes"/> of them.</summary>
    public ReadOnlySpan<int> Outputs => _outputs;

    /// <summary>The tables it reads.</summary>
    public IReadOnlyList<BlockTable> Tables => _tables;

    /// <summary>A text that is the same for two programs exactly when they are: what a device keeps its kernels under (never the type's name, which an app may register again).</summary>
    public string Signature => _signature ??= Sign();

    /// <summary>
    /// The program giving <paramref name="lanes"/> values at a time (a power of two): this one's values at each position, their
    /// shared work done once. Lanes that do not divide the block join the fewest blocks they do divide into one (int8 with 4
    /// lanes: blocks of 4 values in 4 bytes; blocks of 3 values with 8 lanes: 8 of them, 24 values), so the program's own
    /// <see cref="BlockValues"/> say what rows it takes: any row of whole blocks that the lanes divide too. Made once for each number.
    /// </summary>
    /// <exception cref="ArgumentException">The lanes are no power of two, below this program's, or would join blocks past 32,768 values.</exception>
    public BlockProgram Widen(int lanes)
    {
        CheckLanes(lanes);
        ThrowIfEncoder();
        if (lanes == Lanes)
        {
            return this;
        }

        if (!CanWiden(lanes))
        {
            throw new ArgumentException($"A program of {Lanes} lanes over blocks of {BlockValues} values does not widen to {lanes} lanes.", nameof(lanes));
        }

        return _widened.GetOrAdd(lanes, static (count, program) => program.WidenTo(count), this);
    }

    /// <summary>Whether <see cref="Widen"/> takes <paramref name="lanes"/>.</summary>
    public bool CanWiden(int lanes)
    {
        if (Encodes || lanes < Lanes || !System.Numerics.BitOperations.IsPow2(lanes))
        {
            return false;
        }

        long blocks = BlocksFor(lanes);
        return blocks == 1 || lanes % BlockValues == 0 || (blocks * BlockValues <= MostJoinedValues && blocks * BlockBytes <= int.MaxValue);
    }

    // The fewest blocks whose values a power of two divides: as many as it has factors of two that a block has not.
    private int BlocksFor(int lanes) => lanes / Math.Min(lanes, BlockValues & -BlockValues);

    private BlockProgram WidenTo(int lanes)
    {
        int blocks = BlocksFor(lanes), joined = checked(BlockValues * blocks);
        return new BlockProgram(joined, checked(BlockBytes * blocks), lanes, (b, index) =>
        {
            var values = new BlockValue[lanes];
            for (int i = 0; i < lanes; i += Lanes)
            {
                BlockBuilder.Restore block;
                BlockValue place;
                if (blocks == 1)
                {
                    (block, place) = (b.Block(0), index + i);
                }
                else if (b.Constant(index) is { } at)
                {
                    (block, place) = (b.Block((at + i) / BlockValues * BlockBytes), b.Int((at + i) % BlockValues));
                }
                else
                {
                    // The block a value lies in and its place there follow from the position.
                    (var start, place) = b.Locate(index + i, BlockValues, BlockBytes, joined - 1);
                    block = b.Block(start);
                }

                using (block)
                {
                    _body(b, place).CopyTo(values, i);
                }
            }

            return values;
        }, null, JoinedBlocks * blocks);
    }

    /// <summary>
    /// The program giving the values from the constant position <paramref name="first"/> (a multiple of <see cref="Lanes"/>):
    /// everything that follows from the position worked out, for a kernel that writes a block's values one after another.
    /// </summary>
    public BlockProgram At(int first)
    {
        ThrowIfEncoder();
        if (first < 0 || first >= BlockValues || first % Lanes != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(first), first, $"A position in a block of {BlockValues} values is a multiple of {Lanes} below it.");
        }

        return new BlockProgram(BlockValues, BlockBytes, Lanes, _body, first, JoinedBlocks);
    }

    /// <summary>Decodes <paramref name="destination"/>.Length values (whole blocks) from <paramref name="source"/> on the CPU, many at a time with vectors.</summary>
    /// <exception cref="ArgumentException">Not whole blocks, or too few bytes.</exception>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Decode(ReadOnlySpan<byte> source, Span<float> destination)
    {
        ThrowIfEncoder();
        int blocks = destination.Length / BlockValues;
        if (destination.Length % BlockValues != 0 || source.Length < (long)blocks * BlockBytes)
        {
            throw new ArgumentException($"{destination.Length} values from {source.Length} bytes are not whole blocks of {BlockValues} values in {BlockBytes} bytes.", nameof(destination));
        }

        // Interpreted until it has decoded enough to be worth compiling.
        if (Compiled(destination.Length) is { } compiled)
        {
            compiled.Run(source, destination);
            return;
        }

        (_evaluator ??= new BlockEvaluator(this)).Run(source, destination, blocks);
    }

    /// <summary>Encodes <paramref name="source"/> (whole blocks) into <paramref name="destination"/> on the CPU, many blocks at a time with vectors.</summary>
    /// <exception cref="ArgumentException">Not whole blocks, or too few bytes.</exception>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Encode(ReadOnlySpan<float> source, Span<byte> destination)
    {
        if (!Encodes)
        {
            throw new InvalidOperationException("The program decodes: it stores nothing.");
        }

        int blocks = source.Length / BlockValues;
        if (source.Length % BlockValues != 0 || destination.Length < (long)blocks * BlockBytes)
        {
            throw new ArgumentException($"{source.Length} values into {destination.Length} bytes are not whole blocks of {BlockValues} values in {BlockBytes} bytes.", nameof(source));
        }

        if (Compiled(source.Length) is { } compiled)
        {
            compiled.Encode(source, destination);
            return;
        }

        (_evaluator ??= new BlockEvaluator(this)).Run(source, destination, blocks);
    }

    private void ThrowIfEncoder()
    {
        if (Encodes)
        {
            throw new InvalidOperationException("The program encodes: it decodes nothing.");
        }
    }

    /// <summary>
    /// Translates the instructions that are the same for the whole block (<see cref="BlockInstruction.PerBlock"/>) with
    /// <paramref name="emitter"/>: once a block, before <see cref="EmitValues"/>, which reads them from what this returns.
    /// </summary>
    /// <returns>What the emitter gave for each instruction, by position (the others not set yet).</returns>
    public T[] EmitBlock<T>(IBlockEmitter<T> emitter)
    {
        ArgumentNullException.ThrowIfNull(emitter);
        var values = new T[_instructions.Length];
        Emit(emitter, values, perBlock: true);
        return values;
    }

    /// <summary>
    /// Translates the instructions that depend on the position, over the block's own <paramref name="block"/>
    /// (<see cref="EmitBlock"/>), and returns the values, one a lane. Called again for another position it leaves
    /// <paramref name="block"/> as it was.
    /// </summary>
    public T[] EmitValues<T>(IBlockEmitter<T> emitter, T[] block)
    {
        ArgumentNullException.ThrowIfNull(emitter);
        ArgumentNullException.ThrowIfNull(block);
        var values = (T[])block.Clone();
        Emit(emitter, values, perBlock: false);
        return Array.ConvertAll(_outputs, o => values[o]);
    }

    private void Emit<T>(IBlockEmitter<T> emitter, T[] values, bool perBlock)
    {
        for (int i = 0; i < _instructions.Length; i++)
        {
            var x = _instructions[i];
            if (x.PerBlock != perBlock)
            {
                continue;
            }

            values[i] = x.Op switch
            {
                BlockOp.Constant => x.Kind == BlockKind.Float ? emitter.Float(BitConverter.Int32BitsToSingle(x.Value)) : emitter.Int(x.Value),
                BlockOp.Index => emitter.Index(),
                BlockOp.Load => emitter.Load(values[x.A], _instructions[x.B].Value, x.Value, x.Alignment),
                BlockOp.Table => emitter.Table(x.Value, _tables[x.Value], values[x.A]),
                BlockOp.Select => emitter.Select(values[x.A], values[x.B], values[x.C], x.Kind),
                BlockOp.Value => emitter.Value(_instructions[x.A].Value),
                BlockOp.ToFloat or BlockOp.AsFloat or BlockOp.HalfToFloat or BlockOp.AsInt or BlockOp.ToInt or BlockOp.ToHalf => emitter.Unary(x.Op, values[x.A]),
                _ => emitter.Binary(x.Op, values[x.A], values[x.B]),
            };
        }
    }

    private static void CheckLanes(int lanes)
    {
        if (lanes < 1 || !System.Numerics.BitOperations.IsPow2(lanes))
        {
            throw new ArgumentException($"{lanes} lanes: a program gives a power of two values at a time.", nameof(lanes));
        }
    }

    private string Sign()
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> word = stackalloc byte[4];
        void Add(int value, Span<byte> buffer)
        {
            BinaryPrimitives.WriteInt32LittleEndian(buffer, value);
            hash.AppendData(buffer);
        }

        foreach (int value in (ReadOnlySpan<int>)[BlockValues, BlockBytes, Encodes ? -Lanes : Lanes, _instructions.Length, _tables.Length])
        {
            Add(value, word);
        }

        foreach (var x in _instructions)
        {
            foreach (int value in (ReadOnlySpan<int>)[(int)x.Op, (int)x.Kind, x.A, x.B, x.C, x.Value, x.Alignment])
            {
                Add(value, word);
            }
        }

        foreach (int output in _outputs)
        {
            Add(output, word);
        }

        foreach (var table in _tables)
        {
            Add(table.Words.Length, word);
            foreach (int entry in table.Words)
            {
                Add(entry, word);
            }
        }

        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    /// <inheritdoc />
    public override string ToString() => $"{BlockValues} values in {BlockBytes} bytes, {(Encodes ? "stored" : $"{Lanes} at a time")}: {_instructions.Length} instructions";
}

/// <summary>
/// Translates a <see cref="BlockProgram"/> into a device's own code, one call an instruction
/// (<see cref="BlockProgram.EmitBlock"/>, <see cref="BlockProgram.EmitValues"/>): what a GPU backend, the library's or
/// another package's, implements over its kernel language.
/// </summary>
/// <typeparam name="T">What the device names a value with: a register, an SSA id.</typeparam>
public interface IBlockEmitter<T>
{
    /// <summary>An integer constant.</summary>
    T Int(int value);

    /// <summary>A float constant.</summary>
    T Float(float value);

    /// <summary>The position in the block of the first value decoded (<see cref="BlockOp.Index"/>).</summary>
    T Index();

    /// <summary><paramref name="bytes"/> bytes of the block (1, 2 or 4) from byte <paramref name="offset"/> + <paramref name="constant"/>, widened with zeros; the address in the stored rows is a multiple of <paramref name="alignment"/>.</summary>
    T Load(T offset, int constant, int bytes, int alignment);

    /// <summary>Entry <paramref name="index"/> of the program's table <paramref name="number"/>.</summary>
    T Table(int number, BlockTable table, T index);

    /// <summary>An integer, comparison or float operation of two values.</summary>
    T Binary(BlockOp op, T a, T b);

    /// <summary>The value at position <paramref name="index"/> of the block an encoder stores (<see cref="BlockOp.Value"/>); a decoder has none.</summary>
    T Value(int index);

    /// <summary>A conversion of one value: <see cref="BlockOp.ToFloat"/>, <see cref="BlockOp.AsFloat"/>, <see cref="BlockOp.HalfToFloat"/>, <see cref="BlockOp.AsInt"/>, <see cref="BlockOp.ToInt"/> or <see cref="BlockOp.ToHalf"/>.</summary>
    T Unary(BlockOp op, T a);

    /// <summary><paramref name="a"/> where <paramref name="condition"/> holds, else <paramref name="b"/>, both of <paramref name="kind"/>.</summary>
    T Select(T condition, T a, T b, BlockKind kind);
}
