// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Types;

namespace Idrak.Models;

/// <summary>
/// A tensor a model's save writes (<see cref="SavedTensors.Write"/>): its checkpoint name and stored shape, the type a layer
/// holds it in now (a type of its own: kept as stored; float32: values, the masters a run trains), its values in the stored
/// layout and, for one kept as stored, its bytes in that layout.
/// </summary>
/// <param name="Name">The checkpoint name.</param>
/// <param name="Shape">The stored shape.</param>
/// <param name="Held">The type the model holds it in.</param>
/// <param name="Values">Its values in the stored layout, asked for as it is written.</param>
/// <param name="Stored">Its bytes as <paramref name="Held"/> stores them, in the stored layout (one kept as stored), asked for as it is written; null for float32 values.</param>
public readonly record struct SavedTensor(string Name, int[] Shape, IElementType Held, Func<float[]> Values, Func<byte[]>? Stored = null)
{
    /// <summary>A tensor of float32 values (a parameter a run trains, or one made new).</summary>
    public static SavedTensor Float32(string name, int[] shape, Func<float[]> values) => new(name, shape, F32.Type, values);

    /// <summary>
    /// A tensor a layer holds, laid out as its checkpoint stores it: its bytes as they lie when kept as stored, its values
    /// (read through its type) otherwise.
    /// </summary>
    public static SavedTensor Of(string name, int[] shape, Tensor tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        return new SavedTensor(name, shape, tensor.Type, tensor.ToArray, tensor.Type.Native == NativeKind.Float32 ? null : (Func<byte[]>)tensor.ToBytes);
    }

    /// <summary>
    /// A parameter a model trains (<see cref="StoredParameter"/>), in its stored layout: a float32 master as values (written
    /// back transposed where it is), one of a type of its own as its bytes.
    /// </summary>
    public static SavedTensor Of(StoredParameter parameter)
    {
        ArgumentNullException.ThrowIfNull(parameter);
        var tensor = parameter.Tensor;
        return new SavedTensor(parameter.Name, parameter.Stored, tensor.Type, () => parameter.Values(),
            tensor.Type.Native == NativeKind.Float32 || parameter.Transposed ? null : (Func<byte[]>)tensor.ToBytes);
    }

    /// <summary>
    /// The checkpoint's own tensor <paramref name="name"/>, untouched by the model: its bytes as stored, read now (the store
    /// may close before the save writes); values through its type where its format added an offset to them.
    /// </summary>
    public static SavedTensor FromCheckpoint(ITensorStore store, string name)
    {
        ArgumentNullException.ThrowIfNull(store);
        var type = store.TypeOf(name);
        var shape = store.ShapeOf(name);
        if (store.AddedOffset(name) != 0)
        {
            var values = store.Read(name);
            return new SavedTensor(name, shape, type, () => values);
        }

        var bytes = store.ReadStored(name);
        return new SavedTensor(name, shape, type, () => { var read = new float[shape.Aggregate(1, (a, b) => a * b)]; type.Read(bytes, read); return read; }, () => bytes);
    }
}

/// <summary>
/// How a model's save writes its tensors in the types <see cref="SavedTypes"/> chooses, for every family's save
/// (<see cref="PretrainedModel.SaveHuggingFace(string, PretrainedSaveOptions)"/>, a speech model's, a vocoder's, a line
/// recognizer's): a tensor kept as stored as its bytes, a float32 one in the type the checkpoint it was read from stores it
/// in (<see cref="SavedTypes.AsStored"/>) or as float32, a type safetensors does not hold refused before anything is written.
/// </summary>
public static class SavedTensors
{
    /// <summary>
    /// Writes <paramref name="tensors"/> as the safetensors file <paramref name="path"/> (written beside it first, then moved
    /// into place: a refused type leaves no file, and a model saved over its own folder replaces its file), each in the type
    /// <paramref name="types"/> chooses; the checkpoint the model was read from (<paramref name="source"/>, opened for the
    /// tensors' types and closed before writing; null, or giving null: none) names the types its float32 tensors are written
    /// back in. Returns what was written, each tensor with its type.
    /// </summary>
    /// <exception cref="NotSupportedException">A tensor's type is one safetensors does not hold, and <paramref name="types"/> is not <see cref="SavedTypes.Float32"/>.</exception>
    public static IReadOnlyList<SafeTensorsEntry> Write(string path, IReadOnlyList<SavedTensor> tensors, Func<ITensorStore?>? source, SavedTypes types,
        IReadOnlyDictionary<string, string>? metadata = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentNullException.ThrowIfNull(tensors);
        var entries = Entries(tensors, source, types);
        string staging = path + ".writing";
        try
        {
            SafeTensorsWriter.Write(staging, entries, metadata);
        }
        catch
        {
            File.Delete(staging);
            throw;
        }

        File.Move(staging, path, overwrite: true);
        return entries;
    }

    /// <summary>
    /// The entries <see cref="Write"/> writes: each tensor's type chosen (every refusal before any byte is written), the
    /// checkpoint opened once for the types of the float32 tensors kept as stored types ask for, and closed.
    /// </summary>
    /// <exception cref="NotSupportedException">A tensor's type is one safetensors does not hold, and <paramref name="types"/> is not <see cref="SavedTypes.Float32"/>.</exception>
    public static IReadOnlyList<SafeTensorsEntry> Entries(IReadOnlyList<SavedTensor> tensors, Func<ITensorStore?>? source, SavedTypes types)
    {
        ArgumentNullException.ThrowIfNull(tensors);
        var entries = new SafeTensorsEntry[tensors.Count];
        ITensorStore? store = null;
        bool opened = false;
        try
        {
            for (int t = 0; t < tensors.Count; t++)
            {
                var tensor = tensors[t];
                if (types == SavedTypes.Float32)
                {
                    entries[t] = new SafeTensorsEntry(tensor.Name, tensor.Shape, F32.Type, tensor.Values);
                }
                else if (tensor.Held.Native != NativeKind.Float32)
                {
                    var type = Holdable(tensor.Name, tensor.Held);                    // kept as stored: its own type
                    entries[t] = tensor.Stored is { } bytes ? new SafeTensorsEntry(tensor.Name, tensor.Shape, type, Stored: bytes)
                        : new SafeTensorsEntry(tensor.Name, tensor.Shape, type, tensor.Values);
                }
                else
                {
                    if (types == SavedTypes.AsStored && !opened)
                    {
                        opened = true;
                        store = source?.Invoke();
                    }

                    entries[t] = new SafeTensorsEntry(tensor.Name, tensor.Shape, TypeFor(store, tensor.Name, types), tensor.Values);
                }
            }
        }
        finally
        {
            store?.Dispose();
        }

        return entries;
    }

    /// <summary>
    /// The type a float32 tensor <paramref name="name"/> is written in: the type <paramref name="source"/> (the checkpoint the
    /// model was read from) stores it in, when <paramref name="types"/> keeps stored types and that is a type of its own;
    /// float32 otherwise.
    /// </summary>
    /// <exception cref="NotSupportedException">The checkpoint's type is one safetensors does not hold.</exception>
    public static IElementType TypeFor(ITensorStore? source, string name, SavedTypes types)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (types != SavedTypes.AsStored || source is null || !source.Contains(name))
        {
            return F32.Type;
        }

        var type = source.TypeOf(name);
        return type.Native == NativeKind.Float32 ? F32.Type : Holdable(name, type);
    }

    /// <summary><paramref name="type"/> when safetensors holds it; refused otherwise, naming the tensor and the way to write it anyway.</summary>
    /// <exception cref="NotSupportedException">Safetensors does not hold <paramref name="type"/>.</exception>
    public static IElementType Holdable(string name, IElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        return SafeTensorsReader.DtypeOf(type) is not null ? type
            : throw new NotSupportedException($"'{name}' is stored as {type.Name}, which safetensors does not hold (float64, float32, float16, bfloat16, float8, "
                + "integers and bool), and a stored value is never widened unasked: save with SavedTypes.Float32 to write every weight as float32 values.");
    }

    /// <summary>
    /// The checkpoint in <paramref name="folder"/> opened again through the library's format that opens it
    /// (<see cref="PretrainedModel.FormatOf"/>), for its tensors' types; null for no folder, or one that holds no checkpoint
    /// (a model being made).
    /// </summary>
    public static ITensorStore? OpenSource(string? folder)
    {
        if (folder is null)
        {
            return null;
        }

        try
        {
            return PretrainedModel.FormatOf(folder, null).Open(folder);
        }
        catch (Exception e) when (e is FileNotFoundException or DirectoryNotFoundException or InvalidDataException)
        {
            return null;
        }
    }

    /// <summary>
    /// The type most of <paramref name="written"/>'s values are in, by its name (PyTorch's for the float types: "float32",
    /// "bfloat16", "float16"), for a config's dtype; "float32" for none.
    /// </summary>
    public static string Dtype(IReadOnlyList<SafeTensorsEntry> written)
    {
        ArgumentNullException.ThrowIfNull(written);
        IElementType? most = null;
        long mostValues = -1;
        foreach (var entry in written)
        {
            long values = 0;
            foreach (var other in written)
            {
                if (Equals(other.Type.Description, entry.Type.Description))
                {
                    values += other.Shape.Aggregate(1L, (a, b) => a * b);
                }
            }

            if (values > mostValues)
            {
                (most, mostValues) = (entry.Type, values);
            }
        }

        return most?.Name ?? F32.Type.Name;
    }
}
