// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Globalization;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Devices;
using Idrak.Abstraction.Diagnostics;
using Idrak.Abstraction.Formats;
using Idrak.Abstraction.Operations;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// A weight kept in its file's format: the stored bytes of a registered element type
/// (<see cref="ElementTypes"/>: a GGUF block format such as q4_k, or float8 / int8 codes with their scales) as one typed
/// storage, [columns, rows] as stored (each output's row of inputs), so a low-bit model takes about its file's size in
/// memory. The product (<see cref="Backend.StoredMatMul"/>) expands the weights a tile of outputs at a time inside the
/// kernel and multiplies them as the float32 weights would be: the same values and the same arithmetic as the weights
/// expanded at load, bit for bit, and so is the input's gradient. Frozen. Its stored bytes are in the device's memory
/// (<see cref="FromStored"/>), or read in place from a checkpoint's file mapping (<see cref="FromMapped"/>),
/// the file's own float32 rows among them.
/// </summary>
public sealed partial class StoredWeight : PackedWeight, IRecordable
{
    private Tensor _values;
    private Tensor? _scales, _zeros;
    private int _disposed;

    private StoredWeight(Tensor values, Tensor? scales, Tensor? zeros, StoredScales layout, int rows, int columns, int rowLength)
    {
        (_values, _scales, _zeros, Layout, Rows, Columns, RowLength) = (values, scales, zeros, layout, rows, columns, rowLength);
    }

    /// <summary>
    /// The weight [<paramref name="rows"/>, <paramref name="columns"/>] (inputs, outputs) from its stored bytes,
    /// <paramref name="stored"/>: <paramref name="columns"/> rows of <paramref name="rows"/> values of
    /// <paramref name="type"/> each (the file's [outputs, inputs] order), with their <paramref name="scaling"/> or none.
    /// </summary>
    /// <exception cref="ArgumentException">The type has no conversion to float32, a row is not whole blocks or bytes, the bytes or scales do not fit.</exception>
    public static StoredWeight FromStored(ElementType type, ReadOnlySpan<byte> stored, int rows, int columns, StoredScaling? scaling, Device device)
    {
        ArgumentNullException.ThrowIfNull(type);
        ArgumentNullException.ThrowIfNull(device);
        CheckRows(type, rows);
        long bytes = type.ByteCount((long)rows * columns);
        if (stored.Length != bytes)
        {
            throw new ArgumentException($"[{columns}, {rows}] {type.Name} values take {bytes} bytes; {stored.Length} given.", nameof(stored));
        }

        var layout = CheckScaling(scaling, rows, columns);
        Tensor? values = null;
        try
        {
            values = TensorScope.Untrack(Tensor.FromBytes(stored, type, [columns, rows], device));
            return WithScales(values, scaling, layout, rows, columns, device);
        }
        catch
        {
            values?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// <see cref="FromStored"/> of stored rows that <paramref name="read"/> gives a piece at a time, straight into the
    /// weight's own memory where the process reaches it (the CPU: one piece, the whole weight), else through one host buffer
    /// of about <see cref="ComputeResources.WeightPieceBytes"/>: so a large weight is never held twice while it is read.
    /// Null, with nothing kept, when <paramref name="read"/> refuses the first piece.
    /// </summary>
    /// <param name="type">The type the rows are stored in.</param>
    /// <param name="rows">The inputs: values a stored row holds.</param>
    /// <param name="columns">The outputs: stored rows.</param>
    /// <param name="scaling">The scales stored beside the values, or null.</param>
    /// <param name="device">Where the weight is created.</param>
    /// <param name="read">
    /// Writes stored rows [first, first + count) into the span it gets (its arguments: first, count, destination), in order
    /// from the first, and returns true; false when it cannot, which only the first piece may answer.
    /// </param>
    /// <exception cref="ArgumentException">As <see cref="FromStored"/>.</exception>
    /// <exception cref="System.IO.InvalidDataException">A piece after the first could not be read.</exception>
    public static StoredWeight? FromRows(ElementType type, int rows, int columns, StoredScaling? scaling, Device device, Func<int, int, Span<byte>, bool> read)
    {
        ArgumentNullException.ThrowIfNull(type);
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(read);
        CheckRows(type, rows);
        var layout = CheckScaling(scaling, rows, columns);
        Tensor? values = null;
        try
        {
            values = Tensor.Empty([columns, rows], device, type, track: false);
            if (!Fill(values, type.ByteCount(rows), columns, read))
            {
                values.Dispose();
                return null;
            }

            return WithScales(values, scaling, layout, rows, columns, device);
        }
        catch
        {
            values?.Dispose();
            throw;
        }
    }

    // The storage's rows of `rowBytes` bytes written by `read`: in place in host memory, else a piece of whole rows that
    // starts on a word at a time through one pooled buffer.
    private static bool Fill(Tensor values, long rowBytes, int count, Func<int, int, Span<byte>, bool> read)
    {
        var storage = values.Storage;
        if (count == 0 || rowBytes == 0)
        {
            return true;
        }

        // In host memory one piece is the whole weight (cut only where a span of bytes could not hold it).
        var host = storage.Evicted ? null : storage as IHostStorage;
        int multiple = sizeof(float) / (int)System.Numerics.BigInteger.GreatestCommonDivisor(rowBytes, sizeof(float));
        int piece = host is null ? ComputeResources.WeightPieceRows(rowBytes, count, multiple)
            : (int)Math.Min(count, Math.Max(1, (1L << 30) / checked(rowBytes * multiple)) * multiple);
        float[]? words = host is null ? ArrayPool<float>.Shared.Rent(checked((int)((Math.Min(piece, count) * rowBytes + sizeof(float) - 1) / sizeof(float)))) : null;
        try
        {
            for (int first = 0; first < count; first += piece)
            {
                int n = Math.Min(piece, count - first), length = checked((int)(n * rowBytes)), used = (length + sizeof(float) - 1) / sizeof(float);
                int offset = checked((int)(first * rowBytes / sizeof(float)));
                var target = words is null ? host!.HostMemory.Slice(offset, used) : words.AsSpan(0, used);
                var bytes = MemoryMarshal.AsBytes(target);
                bytes[length..].Clear();                                    // what the last word holds past the values
                if (!read(first, n, bytes[..length]))
                {
                    return first == 0 ? false : throw new System.IO.InvalidDataException($"Rows [{first}, {first + n}) of {count} {storage.ElementType.Name} rows could not be read after the rows before them.");
                }

                if (words is not null)
                {
                    values.Backend.UploadRange(target, storage, offset);
                }
            }
        }
        finally
        {
            if (words is not null)
            {
                ArrayPool<float>.Shared.Return(words);
            }
        }

        storage.Written();
        return true;
    }

    /// <summary>
    /// The weight [<paramref name="rows"/>, <paramref name="columns"/>] (inputs, outputs) read in place from
    /// <paramref name="mapping"/>: its stored bytes as <see cref="FromStored"/> takes them (the file's
    /// [outputs, inputs] rows of <paramref name="type"/>; float32 among the types), with their <paramref name="scaling"/> or
    /// none, on <paramref name="device"/>, whose kernels read the mapping where the file's pages lie
    /// (<see cref="IMappedStorageBackend"/>: the CPU), so the weights are not copied a second time into memory: the
    /// system's page cache holds them once. The products are <see cref="FromStored"/>'s bit for bit. The weight takes the
    /// mapping (closed when the weight is disposed, or at once when this throws); a copy taken of it later (a move to
    /// another device, an expansion to float32) is counted in <see cref="MappedWeights"/>.
    /// </summary>
    /// <exception cref="ArgumentException">The type has no conversion to float32, a row is not whole blocks or bytes, the mapping does not hold the values, the scales do not fit.</exception>
    /// <exception cref="NotSupportedException">The device does not read a mapping in place.</exception>
    public static StoredWeight FromMapped(ElementType type, FileMapping mapping, int rows, int columns, StoredScaling? scaling, Device device)
    {
        ArgumentNullException.ThrowIfNull(mapping);
        Tensor? values = null;
        try
        {
            ArgumentNullException.ThrowIfNull(type);
            ArgumentNullException.ThrowIfNull(device);
            CheckRows(type, rows);
            var layout = CheckScaling(scaling, rows, columns);
            if (device.Backend is not IMappedStorageBackend mapped)
            {
                throw new NotSupportedException($"{device} does not read a file's mapping in place: read the weight into its memory (FromStored).");
            }

            // The storage takes the mapping (it closes it when it throws too; closing twice does nothing).
            values = Tensor.OverStorage(mapped.MapStorage(mapping, type, (long)rows * columns), [columns, rows], device);
            return WithScales(values, scaling, layout, rows, columns, device);
        }
        catch
        {
            if (values is not null)
            {
                values.Dispose();                                           // its storage closes the mapping
            }
            else
            {
                mapping.Dispose();
            }

            throw;
        }
    }

    // Which scale each value takes: none without scaling, else the scaling's layout, checked to cover [columns, rows].
    private static StoredScales CheckScaling(StoredScaling? scaling, int rows, int columns)
    {
        var layout = scaling?.Layout ?? default;
        if (scaling is not null)
        {
            bool shaped = layout.HasScales && layout.BlockColumns > 0 && layout.ScaleColumns > 0;
            int needed = !shaped || columns == 0 || rows == 0 ? 0 : layout.IndexOf(columns - 1, rows - 1) + 1;
            if (!shaped || scaling.Scales.Length < needed || scaling.Zeros is { } z && z.Length != scaling.Scales.Length)
            {
                throw new ArgumentException($"{scaling.Scales.Length} scales in blocks of [{layout.BlockRows}, {layout.BlockColumns}] do not cover [{columns}, {rows}].", nameof(scaling));
            }
        }

        return layout;
    }

    // The weight over `values` with its scales and zero points made on the device (values disposed by the caller on failure).
    private static StoredWeight WithScales(Tensor values, StoredScaling? scaling, StoredScales layout, int rows, int columns, Device device)
    {
        Tensor? scales = null, zeros = null;
        try
        {
            scales = scaling is null ? null : Tensor.Persistent(scaling.Scales, [scaling.Scales.Length], device);
            zeros = scaling?.Zeros is { } zeroPoints ? Tensor.Persistent(zeroPoints, [zeroPoints.Length], device) : null;
            return new StoredWeight(values, scales, zeros, layout, rows, columns, rows);
        }
        catch
        {
            scales?.Dispose();
            zeros?.Dispose();
            throw;
        }
    }

    // A stored row of `rows` values must start on a byte (and a block) boundary, and the type must widen to float32.
    internal static void CheckRows(ElementType type, int rows)
    {
        if (type.ToFloat32 is null)
        {
            throw new ArgumentException($"The element type {type.Name} has no conversion to float32: its weights cannot be multiplied.", nameof(type));
        }

        if (rows % type.BlockSize != 0 || (long)rows / type.BlockSize * type.BlockBits % 8 != 0)
        {
            throw new ArgumentException($"A row of {rows} {type.Name} values is not whole blocks of {type.BlockSize} on a byte boundary.", nameof(rows));
        }
    }

    /// <summary>The element type the weights are stored in.</summary>
    public ElementType Type => _values.ElementType;

    /// <summary>The stored values [columns, <see cref="RowLength"/>] (outputs, inputs), of <see cref="Type"/>.</summary>
    public Tensor StoredValues => _values;

    /// <summary>The scales (<see cref="Layout"/>), or null.</summary>
    public Tensor? Scales => _scales;

    /// <summary>The zero points, one per scale, or null.</summary>
    public Tensor? Zeros => _zeros;

    /// <summary>Which scale each stored value takes.</summary>
    public StoredScales Layout { get; }

    /// <summary>
    /// Copies the stored bytes of rows [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) of
    /// <see cref="StoredValues"/> (each output's row of inputs) to the host: only those rows leave the device.
    /// </summary>
    /// <param name="first">The first stored row.</param>
    /// <param name="count">The rows.</param>
    /// <param name="destination">Exactly their bytes (<see cref="ElementType.ByteCount"/> of <see cref="Rows"/> values each).</param>
    public void ReadStoredRows(int first, int count, Span<byte> destination)
    {
        long rowBytes = Type.ByteCount(Rows), start = first * rowBytes;
        if (first < 0 || count < 0 || first > Columns - count || destination.Length != count * rowBytes)
        {
            throw new ArgumentOutOfRangeException(nameof(count), $"Rows [{first}, {first + (long)count}) of {Columns} rows of {rowBytes} bytes into {destination.Length} bytes.");
        }

        if (destination.IsEmpty)
        {
            return;
        }

        var storage = _values.Storage;
        if (Mapping is { } mapping)
        {
            mapping.Bytes(start, destination.Length).CopyTo(destination);
            return;
        }

        int offset = checked((int)(start / sizeof(float))), skip = (int)(start % sizeof(float));
        int used = checked((int)((skip + (long)destination.Length + sizeof(float) - 1) / sizeof(float)));
        if (storage is IHostStorage host && !storage.Evicted)
        {
            MemoryMarshal.AsBytes(host.HostMemory.Slice(offset, used)).Slice(skip, destination.Length).CopyTo(destination);
            return;
        }

        if (skip == 0 && destination.Length % sizeof(float) == 0)
        {
            Device.Backend.DownloadRange(storage, offset, MemoryMarshal.Cast<byte, float>(destination));
            return;
        }

        float[] words = ArrayPool<float>.Shared.Rent(used);
        try
        {
            Device.Backend.DownloadRange(storage, offset, words.AsSpan(0, used));
            MemoryMarshal.AsBytes(words.AsSpan(0, used)).Slice(skip, destination.Length).CopyTo(destination);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(words);
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// The outputs' stored rows widened on the host, each value as the products read it: from the memory they lie in where the
    /// host reaches it (its own, a file's mapping), else through one buffer of their stored bytes.
    /// </remarks>
    public override unsafe bool ReadColumns(int first, int count, Span<float> destination)
    {
        Devices.MatrixPieces.CheckColumns(Rows, Columns, first, count, destination.Length);
        if (destination.IsEmpty)
        {
            return true;
        }

        var storage = _values.Storage;
        long rowBytes = Type.ByteCount(Rows), start = first * rowBytes;
        int length = checked((int)(count * rowBytes));
        if (Mapping is { } mapping)
        {
            HostParallel.Decode(Type, mapping.Bytes(start, length), destination);
        }
        else if (storage is IHostStorage host && !storage.Evicted)
        {
            fixed (float* words = host.HostMemory)                          // a large weight's bytes are more than a span counts
            {
                HostParallel.Decode(Type, new ReadOnlySpan<byte>((byte*)words + start, length), destination);
            }
        }
        else
        {
            byte[] bytes = ArrayPool<byte>.Shared.Rent(length);
            try
            {
                ReadStoredRows(first, count, bytes.AsSpan(0, length));
                HostParallel.Decode(Type, bytes.AsSpan(0, length), destination);
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(bytes);
            }
        }

        if (_scales is not null)
        {
            // Only the scales of these rows leave the device.
            int from = Layout.IndexOf(first, 0), scales = Layout.IndexOf(first + count - 1, Rows - 1) + 1 - from;
            float[] values = ArrayPool<float>.Shared.Rent(2 * scales);
            try
            {
                Span<float> by = values.AsSpan(0, scales), zeros = _zeros is null ? default : values.AsSpan(scales, scales);
                _scales.CopyTo(by, from);
                _zeros?.CopyTo(zeros, from);
                Layout.Apply(destination, Rows, first, by, zeros, from);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(values);
            }
        }

        return true;
    }

    /// <summary>The scales, zero points and their layout on the host, or null for a weight stored without any.</summary>
    public StoredScaling? ReadScaling() => _scales is null ? null : new StoredScaling(_scales.ToArray(), _zeros?.ToArray(), Layout);

    /// <summary>
    /// The file mapping the stored values are read from in place (<see cref="FromMapped"/>), or null when
    /// they are in the device's memory.
    /// </summary>
    public FileMapping? Mapping => (_values.Storage as Devices.Cpu.MappedStorage)?.Mapping;

    /// <inheritdoc />
    public override string Name => Type.Name;

    /// <inheritdoc />
    public override int Rows { get; }

    /// <inheritdoc />
    public override int Columns { get; }

    /// <inheritdoc />
    public override long Bytes => _values.Storage.ByteLength + (_scales?.Storage.ByteLength ?? 0) + (_zeros?.Storage.ByteLength ?? 0);

    /// <inheritdoc />
    public override Device Device => _values.Device;

    /// <inheritdoc />
    public override string Description => Mapping is { } mapping ? $"{Type.Name} (read in place from {System.IO.Path.GetFileName(mapping.Path)})" : $"{Type.Name} (as stored)";

    /// <inheritdoc />
    public override string ShortName => Type.Name;

    /// <inheritdoc />
    public override Tensor Dequantize()
    {
        var w = Tensor.Empty([Rows, Columns], Device);
        DequantizeInto(w.Storage);
        return w;
    }

    /// <inheritdoc />
    public override void DequantizeInto(Storage destination)
    {
        if (RowLength == Rows)
        {
            Device.Backend.ExpandStored(_values.Storage, _scales?.Storage, _zeros?.Storage, destination, Columns, Rows, Layout);
            return;
        }

        using var whole = Tensor.Empty([RowLength, Columns], Device, track: false);
        Device.Backend.ExpandStored(_values.Storage, _scales?.Storage, _zeros?.Storage, whole.Storage, Columns, RowLength, Layout);
        Device.Backend.Copy(whole.Storage, destination, Rows * Columns);     // the inputs filled up are the last rows
    }

    /// <inheritdoc />
    public override IEnumerable<Tensor> Buffers()
    {
        yield return _values;
        if (_scales is not null)
        {
            yield return _scales;
        }

        if (_zeros is not null)
        {
            yield return _zeros;
        }
    }

    /// <inheritdoc />
    protected override void MoveTo(Device device, Func<Tensor, Device, Tensor> move)
    {
        _values = move(_values, device);
        _scales = _scales is null ? null : move(_scales, device);
        _zeros = _zeros is null ? null : move(_zeros, device);
    }

    /// <summary>
    /// input [..., <see cref="Rows"/>] · W: the device's stored product (expanded a tile at a time, the float32 product's
    /// bits), and with gradients recorded the input's gradient through <see cref="Backend.StoredMatMulTransposed"/>, a tile at
    /// a time too: training over a stored model never expands a whole matrix.
    /// </summary>
    public override Tensor MatMul(Tensor input)
    {
        ArgumentNullException.ThrowIfNull(input);
        input.ThrowIfDisposed();
        int k = Rows, n = Columns;
        if (input.Device != Device || input.Rank < 2 || input.Shape[^1] != k)
        {
            return input.MatMulExpanded(this);                              // refuses, naming the shapes
        }

        long start = Telemetry.Start(TelemetryLevel.Operations);
        var flat = input.Rank == 2 ? input : input.Reshape(-1, k);
        int m = flat.Shape[0];
        var y = Tensor.Empty([m, n], Device);
        using (var filled = Filled(flat))
        {
            Device.Backend.StoredMatMul((filled ?? flat).Storage, _values.Storage, _scales?.Storage, _zeros?.Storage, y.Storage, m, n, RowLength, Layout);
        }

        if (Tensor.WillRecord(flat))
        {
            RecordProduct(y, flat, m, n, k);
        }

        var result = input.Rank == 2 ? y : y.Reshape([.. input.Shape[..^1], n]);
        return Tensor.Traced("matmul_stored", result, start);
    }

    // The input's gradient, recorded apart so a call that records none makes no closure.
    private void RecordProduct(Tensor y, Tensor flat, int m, int n, int k) =>
        y.Record("matmul_stored", g =>                                      // dx += dy · Wᵀ
        {
            if (RowLength == k)
            {
                Device.Backend.StoredMatMulTransposed(g.Storage, _values.Storage, _scales?.Storage, _zeros?.Storage, flat.GradStorage(), m, n, k, Layout);
                return;
            }

            using var whole = Tensor.Empty([m, RowLength], Device, zeroed: true, track: false);
            Device.Backend.StoredMatMulTransposed(g.Storage, _values.Storage, _scales?.Storage, _zeros?.Storage, whole.Storage, m, n, RowLength, Layout);
            Device.Backend.Copy2D(whole.Storage, 0, RowLength, flat.GradStorage(), 0, k, m, k, accumulate: true);
        }, flat);

    /// <inheritdoc />
    public override void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        _values.Dispose();
        _scales?.Dispose();
        _zeros?.Dispose();
    }
}

/// <summary>
/// What a load did with the weights stored in a format of their own: how many matrices it kept as stored
/// (<see cref="StoredWeight"/>) and their bytes, how many it expanded to float32 and their bytes, the formats, and why it
/// expanded (the setting, a device without the format's product), for the load's report.
/// </summary>
/// <param name="Kept">Matrices kept as stored.</param>
/// <param name="KeptBytes">Their bytes in memory.</param>
/// <param name="Expanded">Matrices stored in such a format but expanded to float32.</param>
/// <param name="ExpandedBytes">Their bytes in memory (float32).</param>
/// <param name="Formats">The stored formats seen, by name.</param>
/// <param name="Why">Why some were expanded, or null.</param>
public sealed record StoredWeightsSummary(int Kept, long KeptBytes, int Expanded, long ExpandedBytes, IReadOnlyList<string> Formats, string? Why)
{
    /// <summary>"weights kept packed: 14 matrices (q8_0), 1.2 MB; 0 expanded to float32 (0 MB)", or "weights expanded: ..." when none was kept.</summary>
    public override string ToString()
    {
        string formats = Formats.Count == 0 ? "" : $" ({string.Join(", ", Formats)})";
        string kept = string.Create(CultureInfo.InvariantCulture, $"{Kept} matrices{formats}, {Megabytes(KeptBytes)}");
        string expanded = string.Create(CultureInfo.InvariantCulture, $"{Expanded} expanded to float32 ({Megabytes(ExpandedBytes)}){(Why is null ? "" : ": " + Why)}");
        return Kept > 0 ? $"weights kept packed: {kept}; {expanded}" : $"weights expanded: {expanded}{formats}";
    }

    private static string Megabytes(long bytes) => string.Create(CultureInfo.InvariantCulture, $"{bytes / 1e6:0.##} MB");
}

/// <summary>
/// The setting that keeps weights in their file's format: <see cref="EnvironmentVariable"/>
/// (IDRAK_KEEP_PACKED), on unless "0", "false", "off" or "no"; a load's option (<c>PretrainedOptions.KeepPacked</c>) wins.
/// Off, every weight is expanded to float32 at load (the same results, to check against).
/// </summary>
public static class WeightStorage
{
    /// <summary>The variable that turns keeping weights as stored off when "0", "false", "off" or "no": "IDRAK_KEEP_PACKED".</summary>
    public const string EnvironmentVariable = "IDRAK_KEEP_PACKED";

    /// <summary>Whether weights are kept in their file's format: on unless <see cref="EnvironmentVariable"/> turns it off.</summary>
    public static bool DefaultKeep => Environment.GetEnvironmentVariable(EnvironmentVariable)?.Trim().ToLowerInvariant() is not ("0" or "false" or "off" or "no");

    /// <summary>
    /// Whether <paramref name="backend"/> multiplies weights stored as <paramref name="type"/> with a kernel of its own
    /// (<see cref="BackendCapabilities.StoresAnyFormat"/>, <see cref="BackendCapabilities.StoredFormats"/>) or with one
    /// registered for the type (<see cref="Ops.StoredMatMul"/>, <see cref="Kernels.RegisteredFor"/>): where it does
    /// not, a load expands them to float32 (a product through the host fallback would copy the weights on every call).
    /// </summary>
    public static bool Multiplies(Backend backend, ElementType type)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(type);
        return type.ToFloat32 is not null && (Reads(backend.Capabilities, type) || TypeUses.Runs(type, backend, written: false, Ops.StoredMatMul));
    }

    /// <summary>
    /// Whether <paramref name="backend"/> looks rows of a table stored as <paramref name="type"/> up on the device itself
    /// (<see cref="Ops.StoredGather"/>): where it does not, an embedding keeps a table the device reads (float32, bfloat16),
    /// since a lookup through the host would copy the whole table every time.
    /// </summary>
    public static bool Gathers(Backend backend, ElementType type) => TypeUses.Runs(type, backend, written: false, Ops.StoredGather);

    // Whether the device's own kernels read `type`: they know a format by its name, so an app's type registered under a
    // built-in's name, with a layout of its own, is not the one they read.
    private static bool Reads(BackendCapabilities capabilities, ElementType type) =>
        capabilities.StoredFormats.Contains(type.Name) && (ElementTypes.Default(type.Name) is not { } known || ReferenceEquals(known, type));

    /// <summary>Publishes a load's <paramref name="summary"/> on <paramref name="device"/> to telemetry (<see cref="WeightsKept"/>, at <see cref="TelemetryLevel.Devices"/>).</summary>
    public static void Report(StoredWeightsSummary summary, Device device)
    {
        ArgumentNullException.ThrowIfNull(summary);
        ArgumentNullException.ThrowIfNull(device);
        if (Telemetry.IsEnabled(TelemetryLevel.Devices))
        {
            Telemetry.WeightsKept(new WeightsKept(device.ToString(), summary.Kept, summary.KeptBytes, summary.Expanded, summary.ExpandedBytes,
                string.Join(", ", summary.Formats), summary.Why));
        }
    }
}
