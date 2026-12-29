// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Models.Abstractions;

/// <summary>Turns stored blocks into float32 values: <paramref name="raw"/> holds values.Length / block values whole blocks.</summary>
/// <param name="raw">The stored bytes (at least as many blocks as <paramref name="values"/> receives).</param>
/// <param name="values">Where the values go.</param>
public delegate void GgufDequantizer(ReadOnlySpan<byte> raw, Span<float> values);

/// <summary>
/// A ggml tensor type: its name, its block (values and bytes) and how blocks become float32, and optionally how a block is
/// decoded and encoded as programs every device runs. Registered by type id in <see cref="GgufTypes"/>;
/// <see cref="GgufType.FromPrograms"/> makes one from its programs, <see cref="GgufType.Blockwise"/> from a function of one
/// block.
/// </summary>
public interface IGgufType
{
    /// <summary>Its name (Q4_0, Q6_K, …), as in llama.cpp.</summary>
    string Name { get; }

    /// <summary>Values per block (1 for plain number types).</summary>
    int BlockValues { get; }

    /// <summary>Stored bytes per block.</summary>
    int BlockBytes { get; }

    /// <summary>
    /// Dequantizes whole blocks: <paramref name="raw"/> holds values.Length / <see cref="BlockValues"/> blocks. Called once
    /// per tensor or per chunk of rows, with many blocks: a type splits the work across threads here, unless it says that it
    /// does not (<see cref="SplitsWork"/>), and reads the bytes with vector instructions where it can (a scalar tail for what
    /// is left), giving the values a value-by-value read gives.
    /// </summary>
    void Dequantize(ReadOnlySpan<byte> raw, Span<float> values);

    /// <summary>
    /// Whether <see cref="Dequantize"/> splits its blocks across the threads itself (true, the default): it is then called
    /// once with all of them. False: it reads them on the calling thread, and is called on ranges of blocks from several
    /// threads at once; a type that also has a <see cref="Decoder"/> is then read by whichever of the two is faster on the
    /// CPU (<see cref="ElementType.Decode"/>).
    /// </summary>
    bool SplitsWork => true;

    /// <summary>
    /// How a block gives its values, described once for every device (<see cref="ElementType.Decoder"/>), the values
    /// <see cref="Dequantize"/> gives bit for bit: with it the type's weights stay as stored on the GPUs too. Null (the
    /// default): on the CPU, and on a device whose registered kernel reads the type.
    /// </summary>
    BlockProgram? Decoder => null;

    /// <summary>How a block's values are stored (<see cref="ElementType.Encoder"/>): with it weights are saved in the type. Null (the default): it is only read.</summary>
    BlockProgram? Encoder => null;
}

/// <summary>Ggml tensor types made from their programs (<see cref="FromPrograms"/>) or from a function of one block (<see cref="Blockwise"/>).</summary>
public static class GgufType
{
    /// <summary>
    /// A type described by its programs alone: its blocks are <paramref name="decoder"/>'s, the CPU decodes them with it on
    /// every thread, and every device makes its kernels from it.
    /// </summary>
    /// <param name="name">Its name, as in llama.cpp.</param>
    /// <param name="decoder">How a block gives its values, one at a time (<see cref="BlockProgram.Create"/>).</param>
    /// <param name="encoder">How a block's values are stored (<see cref="BlockProgram.CreateEncoder"/>), or null for a type that is only read.</param>
    public static IGgufType FromPrograms(string name, BlockProgram decoder, BlockProgram? encoder = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        ArgumentNullException.ThrowIfNull(decoder);
        return new ProgramType(name, decoder, encoder);
    }

    private sealed class ProgramType(string name, BlockProgram decoder, BlockProgram? encoder) : IGgufType
    {
        private readonly ElementType _type = new()                          // what a part of the blocks is decoded with
        {
            Name = name, Summary = name, BlockSize = decoder.BlockValues, BlockBits = checked(decoder.BlockBytes * 8), Decoder = decoder,
        };

        public string Name => name;

        public int BlockValues => decoder.BlockValues;

        public int BlockBytes => decoder.BlockBytes;

        public BlockProgram Decoder => decoder;

        public BlockProgram? Encoder => encoder;

        public bool SplitsWork => false;

        public void Dequantize(ReadOnlySpan<byte> raw, Span<float> values) => _type.Decode(raw, values);

        public override string ToString() => name;
    }

    /// <summary>
    /// A type whose blocks <paramref name="block"/> dequantizes one at a time (one block of bytes into
    /// <paramref name="blockValues"/> values); a tensor's blocks are split across threads. With a <paramref name="decoder"/> (the
    /// same values bit for bit) the GPUs decode it too, with an <paramref name="encoder"/> weights are saved in it.
    /// </summary>
    public static IGgufType Blockwise(string name, int blockValues, int blockBytes, GgufDequantizer block, BlockProgram? decoder = null, BlockProgram? encoder = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        ArgumentNullException.ThrowIfNull(block);
        return new BlockwiseType(name, blockValues, blockBytes, block, decoder, encoder);
    }

    private sealed class BlockwiseType(string name, int blockValues, int blockBytes, GgufDequantizer block, BlockProgram? decoder, BlockProgram? encoder) : IGgufType
    {
        public BlockProgram? Decoder => decoder;

        public BlockProgram? Encoder => encoder;

        public string Name => name;

        public int BlockValues => blockValues;

        public int BlockBytes => blockBytes;

        public bool SplitsWork => false;

        public void Dequantize(ReadOnlySpan<byte> raw, Span<float> values)
        {
            int blocks = values.Length / blockValues;
            for (int b = 0; b < blocks; b++)
            {
                block(raw.Slice(checked(b * blockBytes), blockBytes), values.Slice(b * blockValues, blockValues));
            }
        }

        public override string ToString() => name;
    }
}

/// <summary>
/// The ggml tensor types GGUF files are read with, by type id. Idrak registers F32 (0), F16 (1), BF16 (30),
/// Q4_0 (2), Q4_1 (3), Q5_0 (6), Q5_1 (7), Q8_0 (8), Q2_K–Q6_K (10–14), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18),
/// IQ1_S (19), IQ4_NL (20), IQ3_S (21), IQ2_S (22), IQ4_XS (23), IQ1_M (29), TQ1_0 (34), TQ2_0 (35) and MXFP4 (39); add
/// others with <see cref="Register"/>. A tensor's type is looked up once per read, not per block.
/// </summary>
public static class GgufTypes
{
    private static readonly SlotTable<int, IGgufType> Registry = new(nameof(GgufTypes), Guard);

    // The built-in types are in: a registration now brings its element type along (the built-in ones' come with ElementTypes).
    private static readonly bool s_ready;

    static GgufTypes()
    {
        Overrides.AsLibraryDefaults(LibraryModelFormats.RegisterGgufTypes);   // the built-in types, on first use
        s_ready = true;
    }

    /// <summary>
    /// Registers the ggml type with id <paramref name="id"/>; under a built-in id it overrides the library's type, which
    /// stays behind it (see <see cref="SetPolicy"/>) until <see cref="Unregister"/>. This is the only registration it needs:
    /// its element type is made of it (with its <see cref="IGgufType.Decoder"/> and <see cref="IGgufType.Encoder"/>) and
    /// registered in <see cref="ElementTypes"/> under its lower-case name, so tensors of it stay as stored on every device
    /// that multiplies them, the GPUs among them when it has a decoder, and models are saved in it when it has an encoder; an
    /// element type the app registers under that name itself is used in its place.
    /// </summary>
    /// <exception cref="ArgumentException">A block of no values or bytes, or a program whose blocks are not the type's.</exception>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(int id, IGgufType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        if (type.BlockValues <= 0 || type.BlockBytes <= 0)
        {
            throw new ArgumentException($"{type.Name}: a block needs at least one value and one byte.", nameof(type));
        }

        foreach (var (program, encodes) in (ReadOnlySpan<(BlockProgram?, bool)>)[(type.Decoder, false), (type.Encoder, true)])
        {
            if (program is not null && (program.Encodes != encodes || program.BlockValues % type.BlockValues != 0
                || (long)program.BlockValues * type.BlockBytes != (long)program.BlockBytes * type.BlockValues))
            {
                throw new ArgumentException($"{type.Name}: {program} does not {(encodes ? "store" : "read")} its blocks of {type.BlockValues} values in {type.BlockBytes} bytes.", nameof(type));
            }
        }

        Registry.Register(id, type, System.Reflection.Assembly.GetCallingAssembly(), type.Name);
        if (s_ready)
        {
            GgufElementTypes.Added(id);
        }
    }

    /// <summary>
    /// Removes the app's type with id <paramref name="id"/> and the element type made of it (a built-in id gets the
    /// library's back); false when the app registered none.
    /// </summary>
    public static bool Unregister(int id)
    {
        if (!Registry.Unregister(id))
        {
            return false;
        }

        GgufElementTypes.Removed(id);
        return true;
    }

    /// <summary>The registered type ids.</summary>
    public static IReadOnlyCollection<int> Ids => [.. Registry.Keys.Order()];

    /// <summary>The type registered with id <paramref name="id"/>.</summary>
    public static IGgufType Get(int id) => Find(id)
        ?? throw new NotRegisteredException(nameof(GgufTypes), Text(id), Ids.Select(Text),
            $"No ggml type #{id} is registered ({string.Join(", ", Ids.Select(i => $"{Find(i)?.Name} ({i})"))}); add it with GgufTypes.Register.");

    /// <summary>The type registered with id <paramref name="id"/>, or null when there is none.</summary>
    public static IGgufType? Find(int id) => Registry.Find(id);

    // An id as a refusal names it (NotRegisteredException.Name and Registered).
    internal static string Text(int id) => id.ToString(System.Globalization.CultureInfo.InvariantCulture);

    /// <summary>The library's type with id <paramref name="id"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IGgufType? Default(int id) => Registry.Default(id);

    /// <summary>Who registered the type with id <paramref name="id"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(int id) => Registry.Origin(id);

    /// <summary>
    /// What happens when the app's dequantizer of type <paramref name="id"/> fails (<see cref="SlotPolicy.Throw"/> unless set:
    /// the error reaches the caller; <see cref="SlotPolicy.FallBack"/> retries on the library's). It falls back per call, when the app's type has the library's block sizes.
    /// </summary>
    public static void SetPolicy(int id, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate)
    {
        Registry.SetPolicy(id, policy, shadowRate);
        if (s_ready && Origin(id) is not (null or Overrides.Library))
        {
            GgufElementTypes.Added(id);                                     // whose values it gives may have changed (GuardedType.Decoder)
        }
    }

    // A type with other block sizes reads other bytes: the library's cannot stand in for it.
    private static IGgufType Guard(Slot slot, IGgufType app, IGgufType library) =>
        app.BlockValues != library.BlockValues || app.BlockBytes != library.BlockBytes ? app : new GuardedType(slot, app, library);

    private sealed class GuardedType(Slot slot, IGgufType app, IGgufType library) : IGgufType
    {
        public string Name => app.Name;

        public int BlockValues => app.BlockValues;

        public int BlockBytes => app.BlockBytes;

        // Shadowed, the values are the library's (Dequantize): no device decodes them with the app's program.
        public BlockProgram? Decoder => slot.Policy == SlotPolicy.Shadow ? null : app.Decoder;

        public BlockProgram? Encoder => app.Encoder;

        // One call a tensor, so a failure or a comparison counts once: the types' own ranges are split in here (GgufFile.Split).
        public void Dequantize(ReadOnlySpan<byte> raw, Span<float> values)
        {
            if (slot.Policy == SlotPolicy.Shadow)
            {
                var run = slot.Shadow();
                GgufFile.Split(library, raw, values);
                if (run is not null)
                {
                    run.Answered();
                    var other = new float[values.Length];
                    try
                    {
                        GgufFile.Split(app, raw, other);
                        run.Done(Comparisons.Difference(values, other, 1e-5f));
                    }
                    catch (Exception e) when (e is not OperationCanceledException)
                    {
                        run.Failed(e);
                    }
                }

                return;
            }

            try
            {
                GgufFile.Split(app, raw, values);
            }
            catch (Exception e) when (slot.Failed(e))
            {
                GgufFile.Split(library, raw, values);
            }
        }
    }
}
