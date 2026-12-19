// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Nodes;

namespace Idrak.Datasets;

/// <summary>
/// How token files store their ids, and the record beside a token file (<c>tokens.bin.json</c>, format
/// <c>idrak-tokens/1</c>) that says it: <see cref="TokenFileWriter.Write"/> writes it, <see cref="TokenFileSource"/> reads
/// it, and a file without one is read with the type it is given. Ids are stored in one of the library's integer types of
/// whole bytes (<see cref="IdTypes"/>: uint8, int8, uint16, int16, uint32, int32, uint64, int64), little-endian; a record
/// may also say float32, as the token files written with float32 ids say it.
/// </summary>
public static class TokenFileRecord
{
    /// <summary>The record's format name.</summary>
    public const string Format = "idrak-tokens/1";

    /// <summary>The library's integer types of whole bytes ids are stored in, smallest first.</summary>
    public static IReadOnlyList<IElementType> IdTypes { get; } =
        [Idrak.Abstraction.Types.U8.Type, Idrak.Abstraction.Types.I8.Type, Idrak.Abstraction.Types.U16.Type, Idrak.Abstraction.Types.I16.Type, Idrak.Abstraction.Types.U32.Type, Idrak.Abstraction.Types.I32.Type, Idrak.Abstraction.Types.U64.Type, Idrak.Abstraction.Types.I64.Type];

    /// <summary>Where the record of <paramref name="tokenFile"/> is: beside it, its name with ".json" added.</summary>
    public static string PathOf(string tokenFile)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(tokenFile);
        return tokenFile + ".json";
    }

    /// <summary>Whether token files may store their ids in <paramref name="type"/>: an integer type of whole bytes, one value a unit.</summary>
    public static bool IsIdType(IElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        return LargestId(type) is not null;
    }

    /// <summary>The largest id <paramref name="type"/> holds, or null where it is not an id type (<see cref="IsIdType"/>).</summary>
    public static long? LargestId(IElementType type) => type.Native switch
    {
        NativeKind.UInt8 => byte.MaxValue,
        NativeKind.Int8 => sbyte.MaxValue,
        NativeKind.UInt16 => ushort.MaxValue,
        NativeKind.Int16 => short.MaxValue,
        NativeKind.UInt32 => uint.MaxValue,
        NativeKind.Int32 => int.MaxValue,
        NativeKind.UInt64 or NativeKind.Int64 => long.MaxValue,
        _ => null,
    };

    /// <summary>
    /// The id type the record beside <paramref name="tokenFile"/> says, or null when there is none (no file, or a .json of
    /// another format): one of <see cref="IdTypes"/>, or float32.
    /// </summary>
    /// <exception cref="InvalidDataException">The record is not JSON, or names no type or one ids are not stored in.</exception>
    public static IElementType? ReadType(string tokenFile)
    {
        string record = PathOf(tokenFile);
        if (!File.Exists(record))
        {
            return null;
        }

        JsonObject? json;
        try
        {
            json = JsonNode.Parse(File.ReadAllText(record)) as JsonObject;
        }
        catch (JsonException e)
        {
            throw new InvalidDataException($"{record}: the token file's record is not JSON ({e.Message}).", e);
        }

        if (json?["format"] is not JsonValue format || format.GetValueKind() != JsonValueKind.String || format.GetValue<string>() != Format)
        {
            return null;
        }

        if (json["type"] is not JsonValue type || type.GetValueKind() != JsonValueKind.String)
        {
            throw new InvalidDataException($"{record}: the record names no \"type\" (one of {IdTypeNames}).");
        }

        string named = type.GetValue<string>();
        if (named.Trim().Equals(Idrak.Abstraction.Types.F32.Type.Name, StringComparison.OrdinalIgnoreCase))
        {
            return Idrak.Abstraction.Types.F32.Type;                                              // float32 ids, as a float32 writer wrote them
        }

        try
        {
            return Parse(named);
        }
        catch (ArgumentException e)
        {
            throw new InvalidDataException($"{record}: {e.Message}", e);
        }
    }

    /// <summary>
    /// The id type <paramref name="text"/> names: one of <see cref="IdTypes"/> by its name, case ignored, or its short name
    /// (uint16, UInt16, u16; int32, i32), as the settings and the records name them.
    /// </summary>
    /// <exception cref="ArgumentException">No id type has that name (the message names those that are).</exception>
    public static IElementType Parse(string text)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var name = text.AsSpan().Trim();
        string? full = null;
        if (name.Length > 1 && (name[0] is 'u' or 'U' or 'i' or 'I') && int.TryParse(name[1..], System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int bits))
        {
            full = (name[0] is 'u' or 'U' ? "uint" : "int") + bits.ToString(System.Globalization.CultureInfo.InvariantCulture);   // u16: uint16
        }

        foreach (var type in IdTypes)
        {
            if (name.Equals(type.Name, StringComparison.OrdinalIgnoreCase) || full is not null && full.Equals(type.Name, StringComparison.Ordinal))
            {
                return type;
            }
        }

        throw new ArgumentException($"Token ids are stored in an integer type of whole bytes ({IdTypeNames}), not '{text}'.", nameof(text));
    }

    // The id types, smallest first, for messages.
    private static string IdTypeNames => string.Join(", ", IdTypes.Select(t => t.Name));
}

/// <summary>
/// Packed token ids for language-model pretraining, memory-mapped so files larger than memory work, cut into windows of
/// <see cref="Length"/> tokens: the features are tokens [s, s + length) and the targets the next tokens [s + 1, s + length
/// + 1), for window starts s = 0, stride, 2 x stride, .... The file stays mapped as stored; each window's ids are read
/// through their type as <see cref="ISampleSource"/> gives samples, as floats (exact up to 16,777,216), which a device
/// reads as int32 index words. A .npy file of one dimension is read with its own element type; a raw file with the type
/// its record says (<see cref="TokenFileRecord"/>, written beside it by <see cref="TokenFileWriter"/>), else the type it
/// is given: one of <see cref="TokenFileRecord.IdTypes"/>.
/// </summary>
/// <example>
/// <code>
/// using var tokens = new TokenFileSource("train.bin", length: 256);
/// var loader = new DataLoader(tokens, batchSize: 32, shuffle: true, seed: 1);
/// </code>
/// </example>
public sealed class TokenFileSource : ISampleSource, IDisposable
{
    private readonly MappedFile _file;
    private readonly IElementType _type;
    private readonly int _size;
    private readonly long _offset;
    private readonly int[] _shape;

    /// <summary>Maps <paramref name="path"/>.</summary>
    /// <param name="path">The token file: ids back to back, or a one-dimensional .npy array.</param>
    /// <param name="length">Tokens per window (the sequence length).</param>
    /// <param name="stride">Tokens between window starts; defaults to <paramref name="length"/> (windows do not overlap).</param>
    /// <param name="type">
    /// The ids' type in a raw file (<see cref="TokenFileRecord.IsIdType"/>): null to read it from the file's record
    /// (<see cref="TokenFileRecord"/>); given while the record says another, the file is refused naming both. A .npy file
    /// says its own.
    /// </param>
    /// <exception cref="ArgumentException"><paramref name="type"/> is not a type ids are stored in.</exception>
    /// <exception cref="InvalidDataException">
    /// A raw file with no record and no <paramref name="type"/>, a record and a <paramref name="type"/> that disagree, or a
    /// file that is not a whole number of ids or shorter than one window.
    /// </exception>
    public TokenFileSource(string path, int length, int? stride = null, IElementType? type = null)
    {
        if (type is not null && !TokenFileRecord.IsIdType(type))
        {
            throw new ArgumentException($"Token ids are stored in an integer type of whole bytes ({string.Join(", ", TokenFileRecord.IdTypes.Select(t => t.Name))}), not {type.Name}.", nameof(type));
        }

        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(length);
        Stride = stride ?? length;
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(Stride, nameof(stride));
        _file = new MappedFile(path);
        try
        {
            if (NpyHeader.IsNpy(_file.Bytes(0, (int)Math.Min(_file.Length, 6))))
            {
                var header = NpyHeader.Read(_file);
                if (header.Shape.Length != 1)
                {
                    throw new InvalidDataException($"{path}: token ids need a one-dimensional array, not [{string.Join(", ", header.Shape)}].");
                }

                (_type, _offset, TokenCount) = (header.Type, header.DataOffset, header.Shape[0]);
            }
            else
            {
                var recorded = TokenFileRecord.ReadType(path);
                if (recorded is not null && type is not null && recorded.Name != type.Name)
                {
                    throw new InvalidDataException($"{path}: its record says its ids are {recorded.Name}, but {type.Name} was given.");
                }

                _type = recorded ?? type ?? throw new InvalidDataException(
                    $"{path} has no record of its id type ({TokenFileRecord.PathOf(path)}, which idrak data tokens and TokenFileWriter write beside it): "
                    + "give the type (TokenFileSource's type, --token-type, a source's \"token_type\").");
                long width = _type.ByteCount(1);
                if (_file.Length % width != 0)
                {
                    throw new InvalidDataException($"{path}: {_file.Length} bytes is not a whole number of {_type.Name} token ids.");
                }

                TokenCount = _file.Length / width;
            }

            _size = checked((int)_type.ByteCount(1));

            if (TokenCount < length + 1)
            {
                throw new InvalidDataException($"{path} has {TokenCount} tokens; a window of {length} needs {length + 1}.");
            }
        }
        catch
        {
            _file.Dispose();
            throw;
        }

        Length = length;
        _shape = [length];
        Count = (int)Math.Min(int.MaxValue, (TokenCount - length - 1) / Stride + 1);
    }

    /// <summary>Tokens in the file.</summary>
    public long TokenCount { get; }

    /// <summary>Tokens per window.</summary>
    public int Length { get; }

    /// <summary>Tokens between window starts.</summary>
    public int Stride { get; }

    /// <summary>Windows: every start s with s + length + 1 tokens in the file.</summary>
    public int Count { get; }

    /// <summary>[length].</summary>
    public IReadOnlyList<int> FeatureShape => _shape;

    /// <summary>[length]: the next token at every position.</summary>
    public IReadOnlyList<int> TargetShape => _shape;

    /// <inheritdoc />
    public void Read(int index, Span<float> features, Span<float> targets)
    {
        if ((uint)index >= (uint)Count)
        {
            throw new ArgumentOutOfRangeException(nameof(index));
        }

        long start = _offset + (long)index * Stride * _size;
        _file.Values(start, _type, features[..Length]);
        _file.Values(start + _size, _type, targets[..Length]);
    }

    /// <summary>Unmaps the file.</summary>
    public void Dispose() => _file.Dispose();
}

/// <summary>
/// NumPy .npy arrays as samples, memory-mapped so large arrays are not loaded at once: the first dimension counts the
/// samples and the rest is each sample's shape (e.g. images [N, 28, 28] give features [28, 28]). The targets come from
/// a second file with as many samples: its values ([N] gives targets [1]), or one-hot rows when <c>classes</c> is given
/// and it holds class indices. Each array stays mapped as stored, in its own element type (<see cref="NpyHeader"/>: the
/// little-endian floats, integers and bools numpy saves), and each sample's values are read through it.
/// </summary>
public sealed class NpySource : ISampleSource, IDisposable
{
    private readonly MappedFile _features;
    private readonly MappedFile? _targets;
    private readonly NpyHeader _featureHeader;
    private readonly NpyHeader? _targetHeader;
    private readonly int[] _featureShape, _targetShape;
    private readonly int _featureSize, _targetSize;
    private readonly int? _classes;

    /// <summary>Maps the arrays.</summary>
    /// <param name="features">The features: [N, ...].</param>
    /// <param name="targets">The targets: [N] or [N, ...]; null for none (targets of shape [0]).</param>
    /// <param name="classes">Read [N] targets as class indices in [0, classes) and give one-hot rows.</param>
    public NpySource(string features, string? targets = null, int? classes = null)
    {
        _features = new MappedFile(features);
        try
        {
            _featureHeader = NpyHeader.Read(_features);
            if (_featureHeader.Shape.Length == 0)
            {
                throw new InvalidDataException($"{features} holds a single value, not samples.");
            }

            Count = _featureHeader.Shape[0];
            _featureShape = _featureHeader.Shape.Length == 1 ? [1] : _featureHeader.Shape[1..];
            if (targets is not null)
            {
                _targets = new MappedFile(targets);
                _targetHeader = NpyHeader.Read(_targets);
                if (_targetHeader.Shape.Length == 0 || _targetHeader.Shape[0] != Count)
                {
                    throw new InvalidDataException($"{targets} has [{string.Join(", ", _targetHeader.Shape)}]: not {Count} samples, as {features} has.");
                }

                if (classes is { } c)
                {
                    ArgumentOutOfRangeException.ThrowIfNegativeOrZero(c, nameof(classes));
                    if (_targetHeader.Shape.Length != 1)
                    {
                        throw new InvalidDataException($"{targets}: class indices need shape [N], not [{string.Join(", ", _targetHeader.Shape)}].");
                    }

                    _classes = c;
                }

                _targetShape = _classes is { } k ? [k] : _targetHeader.Shape.Length == 1 ? [1] : _targetHeader.Shape[1..];
            }
            else
            {
                _targetShape = [0];
            }
        }
        catch
        {
            Dispose();
            throw;
        }

        _featureSize = SampleSourceExtensions.Size(_featureShape);
        _targetSize = _classes is null ? SampleSourceExtensions.Size(_targetShape) : 1;
    }

    /// <summary>Samples: the first dimension of the arrays.</summary>
    public int Count { get; }

    /// <inheritdoc />
    public IReadOnlyList<int> FeatureShape => _featureShape;

    /// <inheritdoc />
    public IReadOnlyList<int> TargetShape => _targetShape;

    /// <inheritdoc />
    public void Read(int index, Span<float> features, Span<float> targets)
    {
        if ((uint)index >= (uint)Count)
        {
            throw new ArgumentOutOfRangeException(nameof(index));
        }

        _features.Values(_featureHeader.DataOffset + (long)index * _featureSize * _featureHeader.Type.ByteCount(1), _featureHeader.Type, features[.._featureSize]);
        if (_targets is null || _targetHeader is null)
        {
            return;
        }

        long at = _targetHeader.DataOffset + (long)index * _targetSize * _targetHeader.Type.ByteCount(1);
        if (_classes is not { } classes)
        {
            _targets.Values(at, _targetHeader.Type, targets[.._targetSize]);
            return;
        }

        Span<float> label = stackalloc float[1];
        _targets.Values(at, _targetHeader.Type, label);
        int c = (int)label[0];
        if (c != label[0] || (uint)c >= (uint)classes)
        {
            throw new InvalidDataException($"{_targets.Path}: target {label[0]} of sample {index} is not a class index in [0, {classes}).");
        }

        targets.Clear();
        targets[c] = 1f;
    }

    /// <summary>Unmaps the files.</summary>
    public void Dispose()
    {
        _features.Dispose();
        _targets?.Dispose();
    }
}
