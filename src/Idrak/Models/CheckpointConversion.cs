// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Formats;
using Idrak.Abstraction.Generation;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>One tensor of a converted checkpoint (<see cref="CheckpointConversion"/>).</summary>
/// <param name="Name">Its name.</param>
/// <param name="Shape">Its shape.</param>
/// <param name="From">The type it was stored in, or null when the store does not say.</param>
/// <param name="To">The type it is written in: the one a rule gave, or <paramref name="From"/> where none did or that type cannot hold it.</param>
/// <param name="Asked">The type a rule gave, or null.</param>
public sealed record ConvertedTensor(string Name, IReadOnlyList<int> Shape, ElementType? From, ElementType To, ElementType? Asked);

/// <summary>
/// Writes a checkpoint again with other element types, a type for each part (<see cref="ITypePolicy"/>): read, encoded and
/// written tensor by tensor, a piece at a time, so a model of any size converts in little memory. No model is built and no
/// family has to be registered: names and shapes stay as they are, and what no rule names is copied byte for byte. Where a file
/// keeps a family's weights otherwise than its published checkpoints do (<see cref="IPublishedLayoutArchitecture"/>), they are
/// written as those have them.
/// </summary>
/// <example><code>
/// CheckpointConversion.Convert("model", "model-small", TypePolicies.Get("*=q8_0; experts=my_2bit"));
/// </code></example>
public static class CheckpointConversion
{
    /// <summary>
    /// Writes the checkpoint in <paramref name="source"/> to <paramref name="folder"/> (one safetensors file, with the config,
    /// tokenizer and template files beside it).
    /// </summary>
    /// <param name="source">A model folder, or another checkpoint a registered format opens (<see cref="CheckpointFormats"/>).</param>
    /// <param name="folder">The folder to write.</param>
    /// <param name="types">Gives each weight's type: asked with the tensor's name in the checkpoint and its role
    /// (<see cref="TypeRoles.OfStored"/>); null leaves the tensor as it is stored. A type takes matrices and stacks of matrices whose
    /// rows are whole blocks of it, and tables (<see cref="TypeRoles.Embedding"/>) with blocks that run across their rows.</param>
    /// <param name="written">Called after each tensor with the file's bytes so far and in all.</param>
    /// <returns>Every tensor of the file with the type it was in and the one it is in now.</returns>
    /// <exception cref="NotRegisteredException">A type is not registered, or has no safetensors dtype.</exception>
    /// <exception cref="NotSupportedException">Nothing writes a type, or it holds no weights; or the file keeps the model otherwise than its family's published checkpoints do and it cannot be turned back.</exception>
    public static IReadOnlyList<ConvertedTensor> Convert(string source, string folder, ITypePolicy types, Action<ConvertedTensor, long, long>? written = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(source);
        ArgumentException.ThrowIfNullOrWhiteSpace(folder);
        ArgumentNullException.ThrowIfNull(types);
        var format = CheckpointFormats.For(source);
        source = format.Prepare(source);
        using var store = format.Open(source);
        var raw = store as IRawTensorStore;
        var asked = new Dictionary<string, (ElementType? Type, bool Table)>(StringComparer.Ordinal);        // null: unchanged
        var refused = new Dictionary<string, ElementType>(StringComparer.Ordinal);                         // asked for, and no shape of that type
        var dtypes = new Dictionary<ElementType, SafeTensorDType>(ReferenceEqualityComparer.Instance);
        var tensors = new List<SavedTensor>();
        var layout = LayoutOf(source, store);
        layout?.CheckWritten(source);
        // What is written: the checkpoint's tensors, or, where it keeps them otherwise than the family's published ones do, those.
        var arranged = layout?.Arranged(store.Names.Select(name => SavedTensor.From(name, store, name)));
        foreach (var (name, shape, from) in arranged is null
            ? store.Names.Select(name => (name, store.ShapeOf(name), raw?.RawOf(name).Type.Type ?? (store as IStoredWeightStore)?.StoredTypeOf(name) ?? Plain(store.FormatOf(name))))
            : arranged.Where(t => t.Stored is null).Select(t => (t.Name, (int[])[.. t.Shape], t.StoredType ?? (store.Contains(t.Name) ? Plain(store.FormatOf(t.Name)) : null))))
        {
            string role = TypeRoles.OfStored(name);
            var type = types.TypeFor(new StoredUse(name, role, shape, Device.Cpu, from?.Name)) is { } named ? Find(named) : null;
            bool table = role == TypeRoles.Embedding;
            if (type is not null && from is not null && WeightEncoding.Same(from, type))
            {
                type = null;
            }

            if (type is not null && WeightEncoding.PlainFormat(type) is null)
            {
                if (!dtypes.TryGetValue(type, out var dtype))
                {
                    dtypes[type] = dtype = SafeTensorsWriter.DTypeOf(type);                                // refused before anything is written
                }

                if (!WeightEncoding.StoresNamed(type, shape, dtype.Use == SafeTensorUse.ScaledWeight || WeightEncoding.TakesRowScales(type), table))
                {
                    refused[name] = type;
                    type = null;
                }
            }

            asked[name] = (type, table);
        }

        tensors.AddRange(arranged ?? []);
        foreach (string name in arranged is not null ? [] : raw?.RawNames ?? [.. store.Names])
        {
            if (raw is null)
            {
                tensors.Add(SavedTensor.From(name, store, name));
            }
            else if (raw.RawOwner(name) is not { } owner || asked.GetValueOrDefault(owner).Type is null)
            {
                tensors.Add(new Original(raw, name, raw.RawOf(name)));             // a scale goes with its weight: copied with one that stays
            }
        }

        Directory.CreateDirectory(folder);
        string file = Path.Combine(folder, "model.safetensors"), temporary = file + ".writing";
        var converted = new List<ConvertedTensor>(tensors.Count);
        try
        {
            SafeTensorsWriter.Write(temporary, tensors, t => asked.GetValueOrDefault(t.Name), new Dictionary<string, string> { ["format"] = "pt" }, null, (tensor, type, done, all) =>
            {
                converted.Add(new ConvertedTensor(tensor.Name, tensor.Shape, tensor.StoredType, type, asked.GetValueOrDefault(tensor.Name).Type ?? refused.GetValueOrDefault(tensor.Name)));
                written?.Invoke(converted[^1], done, all);
            });
        }
        catch
        {
            File.Delete(temporary);
            throw;
        }

        File.Move(temporary, file, overwrite: true);
        // The config's description of quantized weights goes with them: it stays while any tensor it describes does.
        CopyBeside(source, folder, plain: converted.All(t => WeightEncoding.PlainFormat(t.To) is not null), layout?.Config);
        return converted;
    }

    // How the family's published checkpoints keep the model in `source`, when the file keeps it otherwise.
    private static PublishedLayout? LayoutOf(string source, ITensorStore store) =>
        Path.Combine(source, "config.json") is var path && File.Exists(path) && JsonNode.Parse(File.ReadAllText(path)) is JsonObject config
            ? PublishedLayout.For(config, store.Names.ToDictionary(name => name, name => (IReadOnlyList<int>)store.ShapeOf(name), StringComparer.Ordinal)) : null;

    /// <summary>
    /// The files beside a checkpoint's weights (config, tokenizer, template) copied to <paramref name="folder"/>;
    /// <paramref name="plain"/> leaves out the config's description of quantized weights, and <paramref name="config"/> is
    /// written in the place of the source's own when it is given.
    /// </summary>
    internal static void CopyBeside(string source, string folder, bool plain, JsonObject? config = null)
    {
        string target = Path.GetFullPath(folder), marker = Path.Combine(target, GgufModel.Marker);
        if (!string.Equals(Path.GetFullPath(source).TrimEnd('\\', '/'), target.TrimEnd('\\', '/'), OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
        {
            File.Delete(marker);                                       // the weights are the folder's own now, not a GGUF file's
        }

        foreach (string file in Directory.GetFiles(source))
        {
            string name = Path.GetFileName(file);
            bool metadata = name.EndsWith(".json", StringComparison.OrdinalIgnoreCase) && name is not ("model.safetensors.index.json" or GgufModel.Marker)
                || name.EndsWith(".jinja", StringComparison.OrdinalIgnoreCase) || name.EndsWith(".model", StringComparison.OrdinalIgnoreCase)
                || name is "merges.txt" or "vocab.txt";
            string destination = Path.Combine(target, name);
            if (metadata && !name.StartsWith("adapter_", StringComparison.Ordinal)
                && !string.Equals(Path.GetFullPath(file), destination, StringComparison.Ordinal))
            {
                File.Copy(file, destination, overwrite: true);
            }

            if (name == "config.json" && (config?.DeepClone() ?? (plain ? JsonNode.Parse(File.ReadAllText(file)) : null)) is JsonObject described
                && (plain && described.Remove("quantization_config") || config is not null))
            {
                File.WriteAllText(destination, described.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            }
        }
    }

    private static ElementType Find(string name) => ElementTypes.Find(name)
        ?? SafeTensorTypes.All.FirstOrDefault(d => d.Name.Equals(name, StringComparison.OrdinalIgnoreCase))?.Type ?? ElementTypes.Get(name);

    private static ElementType? Plain(WeightFormat? format) => format switch
    {
        WeightFormat.Float32 => ElementType.Float32,
        WeightFormat.Float16 => ElementType.Float16,
        WeightFormat.BFloat16 => ElementType.BFloat16,
        _ => null,
    };

    /// <summary>The tensor <paramref name="name"/> of <paramref name="store"/> to write again as it is there, or null when it does not hand out its bytes.</summary>
    internal static SavedTensor? Unchanged(ITensorStore store, string name) => store is IRawTensorStore raw && raw.RawNames.Contains(name) ? new Original(raw, name, raw.RawOf(name)) : null;

    // A tensor of a file as it is there: its bytes to copy, and the values the store gives it (with its scale) to encode.
    private sealed class Original(IRawTensorStore store, string name, (SafeTensorDType Type, IReadOnlyList<int> Shape) stored) : SavedTensor(name, stored.Shape)
    {
        private float[]? _read;

        internal override SafeTensorDType Stored => stored.Type;

        public override ElementType StoredType => stored.Type.Type;

        public override void ReadStoredRows(int first, int count, Span<byte> destination) => store.ReadRaw(Name, StoredType.ByteCount((long)first * Columns), destination);

        public override void ReadRows(int first, int count, Span<float> destination)
        {
            if (Shape.Count > 1 && store.ReadRows(Name, first, count, destination))
            {
                return;
            }

            _read ??= store.Read(Name);
            _read.AsSpan(checked(first * Columns), checked(count * Columns)).CopyTo(destination);
        }

        public override void Release() => _read = null;
    }
}
