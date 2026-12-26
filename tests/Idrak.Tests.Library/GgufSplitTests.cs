// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using Idrak;
using Idrak.Layers;
using Idrak.Models;

// A split GGUF model (llama.cpp's gguf-split: NAME-00001-of-0000N.gguf, each part its own tensors, the first one the
// metadata) read as one: its tensors and rows as the unsplit file's, bit for bit, whichever part opens it; the load, a
// mixture's experts, a converted copy and the measured plan as the unsplit file's; a missing or misnamed part refused.
internal abstract partial class Tests
{
    // gguf-split with --split-max-tensors: `source` written as parts of `perPart` tensors (the last the rest) named
    // PREFIX-0000i-of-0000n.gguf, the first with the source's metadata and gguf-split's keys, every other with those keys
    // alone (split.no and split.count as uint16, split.tensors.count as int32), each part's tensors at offsets of its own.
    private static string[] SplitGguf(string source, string prefix, int perPart)
    {
        static GgufMetadataEntry Typed(string key, uint type, ReadOnlySpan<byte> value)
        {
            var bytes = new byte[4 + value.Length];
            BinaryPrimitives.WriteUInt32LittleEndian(bytes, type);
            value.CopyTo(bytes.AsSpan(4));
            return new GgufMetadataEntry(key, bytes);
        }

        static GgufMetadataEntry U16(string key, int value)
        {
            Span<byte> v = stackalloc byte[2];
            BinaryPrimitives.WriteUInt16LittleEndian(v, checked((ushort)value));
            return Typed(key, 2, v);
        }

        static GgufMetadataEntry I32(string key, int value)
        {
            Span<byte> v = stackalloc byte[4];
            BinaryPrimitives.WriteInt32LittleEndian(v, value);
            return Typed(key, 5, v);
        }

        using var file = GgufFile.Open(source);
        var tensors = file.Tensors.Values.ToList();
        int count = (tensors.Count + perPart - 1) / perPart;
        var paths = new string[count];
        for (int i = 0; i < count; i++)
        {
            var mine = tensors.Skip(i * perPart).Take(perPart).Select(t => new GgufTensorEntry(t.Name, t.Dimensions, t.ElementType!, output =>
            {
                var bytes = new byte[t.ElementType!.ByteCount(t.Count)];
                file.ReadRange(bytes, t.Offset, t.Part);
                output.Write(bytes);
            })).ToList();
            var metadata = new List<GgufMetadataEntry>(i == 0 ? file.Entries() : []) { U16("split.no", i), U16("split.count", count), I32("split.tensors.count", tensors.Count) };
            paths[i] = GgufSplits.PartPath(prefix, i + 1, count);
            GgufWriter.Write(paths[i], metadata, mine);
        }

        return paths;
    }

    private static byte[] StoredBytes(GgufFile file, GgufTensorInfo t)
    {
        var bytes = new byte[t.ElementType!.ByteCount(t.Count)];
        file.ReadRange(bytes, t.Offset, t.Part);
        return bytes;
    }

    internal static void GgufSplitRead(Device device)
    {
        string cache = TempFolder();
        string folderBefore = WeightProbe.Folder;
        try
        {
            var families = Idrak.Text.Plugins.BuiltInFamilies.All;
            string source = Path.Combine(DataFolder(), "gguf", "tiny-qwen3-q8.gguf");
            string splitFolder = Path.Combine(cache, "split");
            Directory.CreateDirectory(splitFolder);
            // 24 tensors in parts of 10, 10 and 4: each part ends where a tensor ends, the matrices and norms of a layer apart.
            var parts = SplitGguf(source, Path.Combine(splitFolder, "tiny-qwen3-q8"), 10);
            Check(parts.Length == 3 && GgufSplits.TryName(parts[1], out _, out int no, out int count) && no == 2 && count == 3 && GgufSplits.FirstPartOf(parts[2]) == parts[0]
                  && !GgufSplits.TryName(source, out _, out _, out _) && GgufSplits.FirstPartOf(source) == source,
                $"gguf-split's naming: {string.Join(", ", parts.Select(Path.GetFileName))}");

            // Opened by any part: the first part's metadata, every tensor where its part holds it, its bytes and rows the
            // unsplit file's.
            using (var whole = GgufFile.Open(source))
            {
                foreach (string opened in parts)
                {
                    using var split = GgufFile.Open(opened);
                    bool same = split.Path == Path.GetFullPath(parts[0]) && split.Parts.SequenceEqual(parts.Select(Path.GetFullPath))
                        && split.Tensors.Count == whole.Tensors.Count && whole.Tensors.Keys.SequenceEqual(split.Tensors.Keys)
                        && whole.Metadata.Keys.All(k => split.Metadata.ContainsKey(k)) && split.Get("general.architecture", "") == whole.Get("general.architecture", "");
                    foreach (var t in whole.Tensors.Values)
                    {
                        var s = split.Tensors[t.Name];
                        same &= s.Type == t.Type && s.Dimensions.SequenceEqual(t.Dimensions) && StoredBytes(split, s).AsSpan().SequenceEqual(StoredBytes(whole, t))
                                && split.ReadStored(t.Name).AsSpan().SequenceEqual(whole.ReadStored(t.Name)) && split.Read(t.Name).AsSpan().SequenceEqual(whole.Read(t.Name));
                        if (t.Dimensions.Length == 2 && t.Dimensions[1] >= 3)
                        {
                            int rowBytes = (int)(t.ElementType!.ByteCount(t.Count) / t.Dimensions[1]);
                            byte[] a = new byte[2 * rowBytes], b = new byte[2 * rowBytes];
                            same &= split.ReadStoredRows(t.Name, 1, 2, a) && whole.ReadStoredRows(t.Name, 1, 2, b) && a.AsSpan().SequenceEqual(b);
                            using var mapped = split.MapStoredInnerRows(t.Name, 1, 2);
                            same &= mapped is not null && mapped.Bytes(0, checked((int)mapped.Length)).SequenceEqual(b);
                        }
                    }

                    Check(same, $"opened by {Path.GetFileName(opened)}: the model's {split.Tensors.Count} tensors in {split.Parts.Count} parts (part of each: {string.Join(",", split.Tensors.Values.Select(t => t.Part).Distinct())}), "
                                + "their bytes, rows, mapped rows and values the unsplit file's");
                }
            }

            // Loaded from any part or from the folder holding the parts: the unsplit file's projections and logits, bit for bit.
            float[] Logits(PretrainedModel m)
            {
                using var noGrad = Autograd.NoGrad();
                m.Network.Eval();
                using var input = Tensor.From([1f, 17f, 42f, 5f, 200f, 9f], [1, 6], device);
                using var logits = m.Network.Forward(input);
                return logits.ToArray();
            }

            List<byte[]> Projections(PretrainedModel m) => [.. Linears(m.Network).Where(l => l.TiedTo is null && l.Stored is not null).Select(l => l.Stored!.ToBytes())];
            PretrainedModel Load(string path, PretrainedOptions? options = null) =>
                PretrainedModel.Load(path, (options ?? new PretrainedOptions()) with { Device = device, Families = families });
            float[] wholeLogits;
            List<byte[]> wholeBytes;
            using (var whole = Load(GgufModel.Prepare(source, cache, families)))
            {
                (wholeLogits, wholeBytes) = (Logits(whole), Projections(whole));
            }

            Check(GgufModel.Prepare(parts[1], cache, families) == GgufModel.Prepare(parts[0], cache, families), "a split model is prepared once, by its first part, whichever part is given");
            foreach (string path in (string[])[GgufModel.Prepare(parts[2], cache, families), splitFolder])
            {
                using var split = Load(path);
                var bytes = Projections(split);
                Check(Logits(split).AsSpan().SequenceEqual(wholeLogits) && bytes.Count == wholeBytes.Count && bytes.Zip(wholeBytes).All(p => p.First.AsSpan().SequenceEqual(p.Second)),
                    $"loaded from {(path == splitFolder ? "the parts' folder" : "a part")}: the unsplit file's {bytes.Count} projections and its logits, bit for bit");
            }

            // A mixture of experts split across parts: its experts (read where they lie in their stacks) and logits the unsplit file's.
            string moeFloats = Path.Combine(cache, "tiny-moe.gguf"), moeTyped = Path.Combine(cache, "tiny-moe-q8.gguf");
            WriteTinyMoe(moeFloats, moeTyped);
            var moeParts = SplitGguf(moeTyped, Path.Combine(cache, "tiny-moe-split"), 7);
            using (var moeWhole = Load(GgufModel.Prepare(moeTyped, cache, families)))
            using (var moeSplit = Load(GgufModel.Prepare(moeParts[^1], cache, families)))
            {
                List<byte[]> Experts(PretrainedModel m) => [.. m.Network.Descendants().OfType<MixtureOfExperts>().SelectMany(x => x.Experts).SelectMany(e => (Linear[])[e.Gate!, e.Up, e.Down]).Select(l => l.Stored!.ToBytes())];
                var (a, b) = (Experts(moeWhole), Experts(moeSplit));
                Check(moeParts.Length > 2 && a.Count > 0 && a.Count == b.Count && a.Zip(b).All(p => p.First.AsSpan().SequenceEqual(p.Second)) && Logits(moeSplit).AsSpan().SequenceEqual(Logits(moeWhole)),
                    $"a mixture split in {moeParts.Length} parts: its {b.Count} experts' bytes and its logits the unsplit file's");
            }

            // A converted copy of the split model: one file (no gguf-split key), every tensor the unsplit model's copy's; its
            // key covers every part (a later part changed is another copy).
            string fromWhole = Path.Combine(cache, "whole-q4.gguf"), fromSplit = Path.Combine(cache, "split-q4.gguf");
            PretrainedModel.ConvertGguf(source, fromWhole, Idrak.Types.Q4_0.Type, families);
            PretrainedModel.ConvertGguf(parts[1], fromSplit, Idrak.Types.Q4_0.Type, families);
            using (var a = GgufFile.Open(fromWhole))
            using (var b = GgufFile.Open(fromSplit))
            {
                Check(b.Parts.Count == 1 && !b.Metadata.Keys.Any(k => k.StartsWith("split.", StringComparison.Ordinal)) && a.Tensors.Keys.SequenceEqual(b.Tensors.Keys)
                      && a.Tensors.Values.All(t => b.Tensors[t.Name].Type == t.Type && StoredBytes(b, b.Tensors[t.Name]).AsSpan().SequenceEqual(StoredBytes(a, t))),
                    "the split model's converted copy: one file, every tensor the unsplit model's copy's");
            }

            string KeyOf(string path)
            {
                using var file = GgufFile.Open(path);
                return ConvertedCopies.Key(file, Idrak.Types.Q4_0.Type, new WeightMixes.PureMix());
            }

            string before = KeyOf(parts[0]);
            File.SetLastWriteTimeUtc(parts[2], File.GetLastWriteTimeUtc(parts[2]).AddMinutes(1));
            Check(KeyOf(parts[1]) is var after && after != before && after.Contains(Path.GetFileName(parts[2]), StringComparison.Ordinal) && KeyOf(source) != before,
                "the converted copy's key covers every part: a later part changed is another copy");

            // The measured plan probes the split model as the unsplit one: on the CPU, the same types.
            WeightProbe.Folder = Path.Combine(cache, "weight-plans");
            var roles = TinyRoles();
            WeightMixes.MeasuredMix Measured() => new(roles)
            {
                Seconds = 600, Reference = Idrak.Types.Q8_0.Type, Tokens = 512, Band = 1, Device = device,
                Progress = ProgressReporters.Start("weight plan (test)", options: new ProgressOptions { Reporter = ProgressReporters.QuietReporter }),
            };
            var measured = new PretrainedOptions { Weights = Idrak.Types.Q4_0.Type };
            using (var whole = Load(GgufModel.Prepare(source, cache, families), measured with { WeightMix = Measured() }))
            using (var split = Load(GgufModel.Prepare(parts[0], cache, families), measured with { WeightMix = Measured() }))
            {
                var (a, b) = (Linears(whole.Network).Where(l => l.Stored is not null).Select(l => l.Stored!.Type.Name).ToList(), Linears(split.Network).Where(l => l.Stored is not null).Select(l => l.Stored!.Type.Name).ToList());
                Check(split.Notes.Any(n => n.StartsWith("measured weight plan made", StringComparison.Ordinal)) && (device.Type != DeviceType.Cpu || a.SequenceEqual(b)),
                    $"the measured plan on the split model: {string.Join(",", b)} (the unsplit file's {string.Join(",", a)}); {split.Notes.FirstOrDefault(n => n.StartsWith("measured weight plan", StringComparison.Ordinal))}");
            }

            // A part missing, or one that is not the part its name says: refused, naming it.
            string moved = parts[1] + ".away";
            File.Move(parts[1], moved);
            try
            {
                GgufFile.Open(parts[0]).Dispose();
                Check(false, "a split model with a part missing opened");
            }
            catch (FileNotFoundException e)
            {
                Check(e.Message.Contains(Path.GetFileName(parts[1]), StringComparison.Ordinal) && e.Message.Contains("missing", StringComparison.Ordinal), $"a missing part is named: {e.Message}");
            }

            File.Copy(parts[2], parts[1]);
            try
            {
                GgufFile.Open(parts[0]).Dispose();
                Check(false, "a split model with a part in another's place opened");
            }
            catch (InvalidDataException e)
            {
                Check(e.Message.Contains("part 3 of 3", StringComparison.Ordinal) && e.Message.Contains("part 2 of 3", StringComparison.Ordinal), $"a part in another's place is refused: {e.Message}");
            }

            string misnamed = Path.Combine(cache, "renamed.gguf");
            File.Copy(parts[0], misnamed);
            try
            {
                GgufFile.Open(misnamed).Dispose();
                Check(false, "a split model's part under another name opened");
            }
            catch (InvalidDataException e)
            {
                Check(e.Message.Contains("gguf-split", StringComparison.Ordinal), $"a part under another name is refused: {e.Message}");
            }
        }
        finally
        {
            WeightProbe.Folder = folderBefore;
            Directory.Delete(cache, recursive: true);
        }
    }
}
