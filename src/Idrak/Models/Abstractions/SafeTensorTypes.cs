// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Models.Abstractions;

/// <summary>What a safetensors file's tensors of a type are (<see cref="SafeTensorDType.Use"/>).</summary>
public enum SafeTensorUse
{
    /// <summary>Weights: read as float32 values, or kept as stored.</summary>
    Weight,

    /// <summary>Codes that are a weight only with a scale beside them (<see cref="SafeTensorScales"/>), as I8's; a buffer without one.</summary>
    ScaledWeight,

    /// <summary>Buffers beside the weights (position ids, masks): left out, never read as a weight.</summary>
    Buffer,
}

/// <summary>A safetensors dtype: the name a file's header gives (<c>"dtype": "BF16"</c>), the element type its bytes are, and what its tensors are.</summary>
/// <param name="Name">The dtype's name in the header, compared as it is written.</param>
/// <param name="Type">The element type the bytes are read and written with.</param>
/// <param name="Use">What tensors of it are.</param>
public sealed record SafeTensorDType(string Name, ElementType Type, SafeTensorUse Use) : IKind
{
    /// <inheritdoc />
    public string Summary => Use switch
    {
        SafeTensorUse.Buffer => $"{Type.Describe()}, buffers (left out)",
        SafeTensorUse.ScaledWeight => $"{Type.Describe()}, weights with a scale beside them",
        _ => $"{Type.Describe()}, weights",
    };
}

/// <summary>
/// The dtypes safetensors files are read and written with, by the name in the file's header. Idrak registers the weights'
/// F32, F16, BF16, F8_E4M3 and F8_E5M2, I8 (a weight with a scale beside it) and the buffers' I64, I32, I16, U64, U32, U16,
/// U8 and BOOL; add others with <see cref="Register"/>. Any other element type registered in <see cref="ElementTypes"/> (the
/// GGUF block formats among them) needs no registration here: its dtype is its own name in upper case (Q4_K). One
/// registration is enough for a type of one's own: its tensors then read as float32 through the type's decoder, stay as stored (or are mapped in place) on a device that multiplies
/// them when their rows are whole blocks, and a model is saved in it when the type has an encoder
/// (<see cref="SafeTensorsWriter"/>, <see cref="PretrainedModel.SaveHuggingFace(string, ElementType, SafeTensorType, IReadOnlyDictionary{string, Tensor}, Func{StoredTensor, float[]})"/>).
/// The header's shape is the tensor's own (values, not bytes or blocks), and its bytes are <see cref="ElementType.ByteCount"/> of it.
/// </summary>
/// <example>
/// <code>
/// SafeTensorTypes.Register("Q4_BLOCK32", new ElementType
/// {
///     Name = "q4_block32", Summary = "4-bit codes in blocks of 32 with a float32 scale", BlockSize = 32, BlockBits = 160,
///     ToFloat32 = Decode, FromFloat32 = Encode,
/// });
/// model.SaveHuggingFace("model-q4", ElementTypes.Find("q4_block32") ?? SafeTensorTypes.Get("Q4_BLOCK32").Type);
/// </code>
/// </example>
public static class SafeTensorTypes
{
    private static readonly KindTable<SafeTensorDType> Table = new(nameof(SafeTensorTypes), "Safetensors dtype", "add it with SafeTensorTypes.Register(dtype, elementType)",
        comparer: StringComparer.Ordinal, unguarded: "a type decides how stored bytes read: another type cannot stand in for it");

    static SafeTensorTypes()
    {
        foreach (var (name, type, use) in (ReadOnlySpan<(string, ElementType, SafeTensorUse)>)
                 [
                     ("F32", ElementType.Float32, SafeTensorUse.Weight), ("F16", ElementType.Float16, SafeTensorUse.Weight), ("BF16", ElementType.BFloat16, SafeTensorUse.Weight),
                     ("F8_E4M3", ElementType.Float8E4M3, SafeTensorUse.Weight), ("F8_E5M2", ElementType.Float8E5M2, SafeTensorUse.Weight),
                     ("I8", ElementType.Int8, SafeTensorUse.ScaledWeight),
                     ("I64", ElementType.Int64, SafeTensorUse.Buffer), ("I32", ElementType.Int32, SafeTensorUse.Buffer), ("I16", ElementType.Int16, SafeTensorUse.Buffer),
                     ("U64", ElementType.UInt64, SafeTensorUse.Buffer), ("U32", ElementType.UInt32, SafeTensorUse.Buffer), ("U16", ElementType.UInt16, SafeTensorUse.Buffer),
                     ("U8", ElementType.UInt8, SafeTensorUse.Buffer), ("BOOL", ElementType.Bool, SafeTensorUse.Buffer),
                 ])
        {
            Table.RegisterDefault(new SafeTensorDType(name, type, use));
        }
    }

    /// <summary>
    /// Registers <paramref name="type"/> as the dtype <paramref name="dtype"/> (over the library's of that name, which stays
    /// behind it until <see cref="Unregister"/>).
    /// </summary>
    /// <param name="dtype">The name in the file's header.</param>
    /// <param name="type">The element type: its decoder reads the tensors, its encoder (when it has one) writes them. Both are called from several threads at once, each with whole blocks.</param>
    /// <param name="use">What tensors of it are; when null, <see cref="SafeTensorUse.ScaledWeight"/> for an integer type (<see cref="ElementType.IsInteger"/>), else <see cref="SafeTensorUse.Weight"/>.</param>
    /// <exception cref="ArgumentException">A weight's type without a conversion to float32.</exception>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(string dtype, ElementType type, SafeTensorUse? use = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(dtype);
        ArgumentNullException.ThrowIfNull(type);
        var used = use ?? (type.IsInteger ? SafeTensorUse.ScaledWeight : SafeTensorUse.Weight);
        if (type.ToFloat32 is null && used != SafeTensorUse.Buffer)
        {
            throw new ArgumentException($"The element type {type.Name} has no conversion to float32 (ElementType.ToFloat32): its tensors cannot be read as weights.", nameof(type));
        }

        Table.Register(new SafeTensorDType(dtype, type, used), System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's dtype <paramref name="dtype"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string dtype) => Table.Unregister(dtype);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyList<string> Names => Table.Names;

    /// <summary>The registered dtypes, in the order of <see cref="Names"/>.</summary>
    public static IReadOnlyList<SafeTensorDType> All => Table.Kinds;

    /// <summary>The dtype registered as <paramref name="dtype"/>, else the one an element type of that name has (<see cref="ElementTypes"/>), or null.</summary>
    public static SafeTensorDType? Find(ReadOnlySpan<char> dtype) =>
        Table.Find(dtype) ?? (ElementTypes.Find(dtype) is { } type && dtype.Equals(type.Name, StringComparison.OrdinalIgnoreCase) ? OfElement(type) : null);

    /// <summary>The dtype <see cref="Find"/> gives for <paramref name="dtype"/>.</summary>
    /// <exception cref="NotRegisteredException">None is: the message names it, the registered ones and how to add one.</exception>
    public static SafeTensorDType Get(ReadOnlySpan<char> dtype) => Find(dtype) ?? Table.Get(dtype);

    // The dtype of an element type nobody registered here: its name in upper case, as the format's own are written.
    private static SafeTensorDType? OfElement(ElementType type) => type.ToFloat32 is null ? null
        : new SafeTensorDType(type.Name.ToUpperInvariant(), type, type.IsInteger ? SafeTensorUse.ScaledWeight : SafeTensorUse.Weight);

    /// <summary>
    /// The dtype tensors of <paramref name="type"/> are written under: the one registered with that very type, else with a
    /// type of its name and block (a type registered again, unless their decoders are known to differ), else its own name
    /// when it is registered in <see cref="ElementTypes"/>; null when none is.
    /// </summary>
    public static SafeTensorDType? For(ElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        SafeTensorDType? named = null;
        foreach (var dtype in Table.Kinds)
        {
            if (ReferenceEquals(dtype.Type, type))
            {
                return dtype;
            }

            if (named is null && WeightEncoding.ReadsAs(type, dtype.Type))
            {
                named = dtype;
            }
        }

        return named ?? (ElementTypes.Find(type.Name) is { } registered && WeightEncoding.ReadsAs(type, registered) ? OfElement(type) : null);
    }

    /// <summary>The library's dtype <paramref name="dtype"/>, whatever an app registered over it; null when the library has none.</summary>
    public static SafeTensorDType? Default(string dtype) => Table.Default(dtype);

    /// <summary>Who registered the dtype <paramref name="dtype"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string dtype) => Table.Origin(dtype);

    /// <summary>Each registered dtype as "name: summary", one per line.</summary>
    public static string Describe() => Table.Describe();

    // The refusal of a tensor whose dtype nobody registered.
    internal static NotRegisteredException Refused(string dtype, string tensor, string file) => new(nameof(SafeTensorTypes), dtype, Names,
        $"Tensor '{tensor}' in {file} has type {dtype}, which is not registered (registered: {Table.Listed()}); add it with SafeTensorTypes.Register(\"{dtype}\", elementType), "
        + "the element type its bytes are read with.");
}
