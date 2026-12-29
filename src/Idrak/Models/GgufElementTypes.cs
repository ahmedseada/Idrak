// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

// ggml's types as element types: each block type of the GGUF types (GgufTypes) registered in ElementTypes under its
// lower-case name (q4_0, q4_k, iq2_xxs, mxfp4, ...), its bits a value from its block, its scales where its layout has a
// plain description, and its widening to float32 through the GGUF type's own dequantizer. The library's come with the
// registry's first use; an app's (of any block, one value among them) with GgufTypes.Register, which needs no second
// registration, and go with GgufTypes.Unregister. The library's per-element ones (F32, F16, BF16) are the built-in types.
internal static class GgufElementTypes
{
    // The scales of the formats whose layout is a plain per-block (or per-sub-block) scale, as ggml lays them out.
    private static readonly Dictionary<string, BlockScales> Scales = new(StringComparer.OrdinalIgnoreCase)
    {
        ["Q4_0"] = new("float16", 1, false, "one scale d, then 32 4-bit values"),
        ["Q4_1"] = new("float16", 1, true, "a scale d and a minimum m, then 32 4-bit values"),
        ["Q5_0"] = new("float16", 1, false, "one scale d, the 32 fifth bits, then 32 4-bit values"),
        ["Q5_1"] = new("float16", 1, true, "a scale d and a minimum m, the 32 fifth bits, then 32 4-bit values"),
        ["Q8_0"] = new("float16", 1, false, "one scale d, then 32 8-bit values"),
        ["Q2_K"] = new("4-bit codes of float16 super-scales", 16, true, "16 sub-blocks of 16, each a 4-bit scale and minimum, scaled by d and dmin"),
        ["Q3_K"] = new("6-bit codes of a float16 super-scale", 16, false, "16 sub-blocks of 16, each a 6-bit scale, scaled by d"),
        ["Q4_K"] = new("6-bit codes of float16 super-scales", 8, true, "8 sub-blocks of 32, each a 6-bit scale and minimum, scaled by d and dmin"),
        ["Q5_K"] = new("6-bit codes of float16 super-scales", 8, true, "8 sub-blocks of 32, each a 6-bit scale and minimum, scaled by d and dmin"),
        ["Q6_K"] = new("8-bit codes of a float16 super-scale", 16, false, "16 sub-blocks of 16, each an 8-bit scale, scaled by d"),
        ["MXFP4"] = new("8-bit exponent (E8M0)", 1, false, "one shared power of two, then 32 FP4 (E2M1) values"),
    };

    // An app's GGUF type (or one a package added later) as an element type, and whether ElementTypes holds it.
    private sealed record Made(ElementType Type, bool Registered);

    private static readonly Lock Gate = new();
    private static readonly Dictionary<int, ElementType> Library = [];         // the library's, by GGUF type id
    private static readonly Dictionary<int, Made> Others = [];

    // The library's block types, once, on the first use of ElementTypes (which holds no lock of this class).
    public static void RegisterAll()
    {
        GgufCompiledDecoders.Register();                                    // their programs as vector code (GgufDecoders.g.cs)
        foreach (int id in GgufTypes.Ids)
        {
            if (GgufTypes.Default(id) is { BlockValues: > 1 } type)
            {
                var made = Of(id, type);
                lock (Gate)
                {
                    Library[id] = made;
                }

                ElementTypes.Register(made);
            }
        }
    }

    // The element type of a GGUF type: the one place one is made of the other.
    private static ElementType Of(int id, IGgufType type) => new()
    {
        Name = type.Name.ToLowerInvariant(),
        Summary = type.BlockValues == 1
            ? string.Create(CultureInfo.InvariantCulture, $"ggml {type.Name}: {type.BlockBytes} bytes a value (GGUF type {id})")
            : string.Create(CultureInfo.InvariantCulture, $"ggml {type.Name}: blocks of {type.BlockValues} values in {type.BlockBytes} bytes (GGUF type {id})"),
        BlockSize = type.BlockValues,
        BlockBits = checked(type.BlockBytes * 8),
        IsFloat = type.Name.StartsWith("MXFP", StringComparison.OrdinalIgnoreCase),
        IsSigned = true,
        Scales = ReferenceEquals(type, GgufTypes.Default(id)) ? Scales.GetValueOrDefault(type.Name) : null,   // an app's layout is its own
        Decoder = type.Decoder ?? GgufDecoders.Find(id, type),
        Encoder = type.Encoder ?? GgufEncoders.Find(id, type),
        QuickWriting = type.Encoder is null,                                    // the library's, where it has one; a type that gives its own is written by it
        ToFloat32 = type.Dequantize,
    };

    // GgufTypes registered a type as `id` (over another, perhaps): its element type takes its place in ElementTypes, unless
    // the name is one the app registered an element type under itself, or a built-in's that is not ggml's (int8, "f16").
    public static void Added(int id)
    {
        _ = ElementTypes.Names;                                                // the library's first, outside the lock
        lock (Gate)
        {
            Remove(id);
            if (GgufTypes.Find(id) is { } type)
            {
                Add(id, Of(id, type));
            }
        }
    }

    // GgufTypes removed the app's type `id`: so does ElementTypes, which gives the library's back, or another id's of the name.
    public static void Removed(int id)
    {
        _ = ElementTypes.Names;
        lock (Gate)
        {
            Remove(id);
        }
    }

    // What the tensors of GGUF type `id` are kept in as stored: the element type the app registered under its name when the
    // block is the same, else the one made of the GGUF type; null for the library's F32, F16 and BF16 (computed in float32)
    // and for an id nobody registered.
    public static ElementType? For(int id)
    {
        if (GgufTypes.Find(id) is not { } type)
        {
            return null;
        }

        _ = ElementTypes.Names;
        lock (Gate)
        {
            var made = Others.TryGetValue(id, out var other) ? other.Type : Library.GetValueOrDefault(id);
            return made is not null && ElementTypes.Find(made.Name) is { } found && IsApps(found, made.Name)
                && found.BlockSize == type.BlockValues && found.BlockBits == type.BlockBytes * 8 ? found : made;
        }
    }

    private static void Add(int id, ElementType made)
    {
        bool free = ElementTypes.Find(made.Name) is not { } found || IsOurs(found);
        if (free)
        {
            ElementTypes.Register(made);
        }

        Others[id] = new Made(made, free);
    }

    private static void Remove(int id)
    {
        if (!Others.Remove(id, out var old) || !old.Registered || !ReferenceEquals(ElementTypes.Find(old.Type.Name), old.Type))
        {
            return;                                                            // none, or the app's own is under the name now
        }

        ElementTypes.Unregister(old.Type.Name);
        foreach (var (other, made) in Others)
        {
            if (made.Type.Name.Equals(old.Type.Name, StringComparison.OrdinalIgnoreCase))
            {
                Add(other, made.Type);
                return;
            }
        }
    }

    // An element type made of a GGUF type, here.
    private static bool IsOurs(ElementType type) =>
        Library.Values.Any(t => ReferenceEquals(t, type)) || Others.Values.Any(m => ReferenceEquals(m.Type, type));

    // One the app registered itself under `name` (not found by a built-in's short name).
    private static bool IsApps(ElementType type, string name) =>
        !IsOurs(type) && type.Name.Equals(name, StringComparison.OrdinalIgnoreCase) && !ReferenceEquals(ElementTypes.Default(name), type);
}
