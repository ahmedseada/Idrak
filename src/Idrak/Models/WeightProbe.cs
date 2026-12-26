// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Idrak.Layers;
using Idrak.Models.Abstractions;

namespace Idrak.Models;

/// <summary>
/// The measured weight plan (<see cref="WeightMixes.MeasuredMix"/>): measured for a source and a type asked, its
/// measurements kept in the cache folder's <c>weight-plans</c> as they are made (a small text file: its key, each group's
/// steps, then the plan once every group is measured), and read by every later load or conversion of the same source as
/// the same type: one that finds it incomplete resumes measuring, one that finds it complete takes the plan.
/// <para>
/// The probe loads the model with every matrix as the reference type (or as stored where that takes no more bits a
/// value), scores the calibration text's tokens once (the baseline loss), then writes each group of matrices alone as
/// each probed type by the load's own encoder (the bytes a load writes), scores again, and puts the reference's bytes
/// back. A group is one role's matrices over a band of consecutive layers (a dense projection's, or a mixture's experts'),
/// the token table, an untied head; the table and head go first, then the value, attention-output and down projections,
/// then the rest, each by layer. Once every group is measured, its harms (the loss's rise at each type) buy each group's
/// steps up, the most loss taken away a byte first, within the bytes the roles' types give those groups.
/// </para>
/// </summary>
internal static class WeightProbe
{
    /// <summary>The folder the plans are kept in: the cache folder's <c>weight-plans</c> (a test sets its own; null brings it back).</summary>
    [AllowNull]
    internal static string Folder
    {
        get => Volatile.Read(ref s_folder) ?? Path.Combine(ComputeResources.CacheFolder, "weight-plans");
        set => Volatile.Write(ref s_folder, value);
    }

    private static string? s_folder;

    // The probe's version: the fingerprint of its code and the encoder's (CpuCode), made once a process.
    private static readonly Lazy<string> s_code = new(() => Idrak.Abstraction.Devices.Cpu.CpuCode.Of(typeof(WeightProbe), typeof(DescribedEncoder)));

    // A matrix the probe writes: its name in the description, its shape [out, in], how its weight is read and replaced.
    private sealed record Member(string Name, int[] Shape, Func<Tensor> Get, Action<Tensor> Hold);

    // Matrices measured as one: the plan's keys (the members' names, or each layer's pattern of its experts), the role, the
    // first layer.
    private sealed record Group(string[] Keys, WeightRole Role, int Layer, Member[] Members)
    {
        public string Id => string.Join(";", Keys);

        public string Label => Keys.Length == 1 ? Keys[0] : $"{Keys[0]} and {Keys.Length - 1} more";
    }

    // A step of a group: a type, the group's bytes in it, the calibration loss's rise with the group in it.
    private readonly record struct Step(IElementType Type, long Bytes, double Harm);

    // A group's measurements: its keys, the bytes the roles' types give it, its steps (null: no probed type fits it).
    private sealed record Measured(string Id, long RolesBytes, Step[]? Steps);

    /// <summary>
    /// The mix a load of <paramref name="folder"/> (prepared from <paramref name="requested"/>) asked for
    /// <paramref name="asked"/> takes for <paramref name="mix"/>: every matrix the type for a type of the roles' bits or
    /// more; the roles' types where the probe is off or nothing can be written as the type; else the plan kept complete
    /// for this source and type, or the measurements kept resumed within this load's time (the plan once they are
    /// complete, else the roles' types). What happened goes into <paramref name="notes"/>.
    /// </summary>
    internal static IWeightMix Plan(WeightMixes.MeasuredMix mix, string requested, string folder, ICheckpointFormat format, IElementType asked, PretrainedOptions outer,
        List<string> notes)
    {
        var roles = mix.Roles;
        if (WeightMixes.BitsOf(asked) >= roles.BelowBits)
        {
            return new WeightMixes.PureMix();                              // a wider type: every matrix the type, as before
        }

        // A conversion was asked for: it measures every group unless bounded; a load at most a quarter of an hour.
        bool conversion = outer.WriteConvertedTo is not null;
        double seconds = mix.Seconds ?? (conversion ? double.PositiveInfinity : WeightMixes.LoadProbeSeconds);
        if (seconds <= 0)
        {
            notes.Add($"weight mix: the roles' types for {asked.Name} (the measured plan's probe is off: {WeightMixes.ProbeSecondsVariable} 0).");
            return roles;
        }

        string text = (mix.Text ?? (WeightMixes.ProbeTextFile is { } file ? File.ReadAllText(file) : WeightMixes.CalibrationText)).ReplaceLineEndings("\n");
        string identity;
        using (var store = format.Open(folder))
        {
            if (!store.Names.Any(n => store.ShapeOf(n) is { Length: 2 } shape && Fits(asked, shape[^1])))
            {
                notes.Add($"weight mix: the roles' types for {asked.Name} (no matrix's rows are whole groups of {asked.Name}'s blocks: nothing to measure).");
                return roles;
            }

            identity = Identity(folder, format);
        }

        string key = string.Create(CultureInfo.InvariantCulture,
            $"{identity}|{asked.Name}|{asked.Description.CpuFingerprint}|text {Hash(text)}|reference {mix.Reference.Name}|tokens {mix.Tokens}|band {mix.Band}|{roles.Key}|probe {s_code.Value}");
        string path = Path.Combine(Folder, $"{Path.GetFileName(requested.TrimEnd('/', '\\'))}-{asked.Name}-{Hash(key)[..16]}.plan");
        var (before, kept) = Read(path, key, roles);
        if (kept is not null)
        {
            notes.Add($"measured weight plan reused ({path}): {kept.Summary}.");
            return kept;
        }

        try
        {
            var (made, said) = Probe(mix, requested, folder, format, asked, outer, text, seconds, path, key, before);
            notes.Add(said);
            return (IWeightMix?)made ?? roles;
        }
        catch (Exception e) when (e is not (ArgumentException or OperationCanceledException or OutOfMemoryException))
        {
            // A probe that cannot run (its own load of the model short of a device's memory, say) leaves the roles' types:
            // the load goes on, what was measured before stays kept, and the next load measures again.
            notes.Add($"weight mix: the roles' types for {asked.Name} (the measured plan's probe failed: {e.Message}).");
            return roles;
        }
    }

    // Whether `type` writes rows of `columns` values as whole groups of its blocks (as CheckpointWeights.Kept asks).
    private static bool Fits(IElementType type, int columns) =>
        type.ForRow(columns) is { } fitted && fitted.ByteCount(2L * columns) == 2 * fitted.ByteCount(columns);

    // The source's identity: a GGUF file's path, size, time of change and a hash of its header and tensor index (a split
    // model's every part's); a model folder's files' names, sizes and times of change.
    private static string Identity(string folder, ICheckpointFormat format)
    {
        if (format is GgufCheckpointFormat)
        {
            using var file = GgufFile.Open(GgufModel.SourceOf(folder));
            return file.Identity();                                        // a split model's every part
        }

        var files = Directory.GetFiles(folder);
        Array.Sort(files, StringComparer.Ordinal);
        var identity = new StringBuilder(Path.GetFullPath(folder));
        foreach (string f in files)
        {
            var info = new FileInfo(f);
            identity.Append(CultureInfo.InvariantCulture, $"|{info.Name}:{info.Length}:{info.LastWriteTimeUtc.Ticks}");
        }

        return identity.ToString();
    }

    private static string Hash(string text) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(text)));

    // What is kept at `path` for `key`: the groups measured so far, and the plan where every group is (else null). Nothing
    // where there is no file, it is another key's, or it cannot be read.
    private static (List<Measured> Groups, WeightMixes.PlannedMix? Plan) Read(string path, string key, WeightMixes.RoleMix roles)
    {
        var groups = new List<Measured>();
        try
        {
            if (!File.Exists(path))
            {
                return (groups, null);
            }

            var lines = File.ReadAllLines(path);
            if (lines.Length == 0 || lines[0] != $"key {key}")
            {
                return (groups, null);
            }

            string? summary = null, plan = null;
            foreach (string line in lines.AsSpan(1))
            {
                if (line.StartsWith("group ", StringComparison.Ordinal) && line["group ".Length..].Split('\t') is [var id, var bytes, var steps])
                {
                    groups.Add(new Measured(id, long.Parse(bytes, NumberStyles.None, CultureInfo.InvariantCulture), steps == "unfit" ? null : [.. steps.Split(',').Select(ParseStep)]));
                }
                else if (line.StartsWith("summary ", StringComparison.Ordinal))
                {
                    summary = line["summary ".Length..];
                }
                else if (line.StartsWith("plan ", StringComparison.Ordinal))
                {
                    plan = line["plan ".Length..];
                }
            }

            return (groups, summary is not null && plan is not null
                ? new WeightMixes.PlannedMix(roles, plan.Length == 0 ? [] : WeightMixes.ParseTypes(plan, path), summary)
                : null);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or FormatException or OverflowException)
        {
            return ([], null);                                              // measured again
        }
    }

    // A step as kept: type:bytes:harm (the harm round-trip).
    private static Step ParseStep(string text) => text.Split(':') is [var type, var bytes, var harm]
        ? new Step(WeightMixes.Named(type, "a weight plan"), long.Parse(bytes, NumberStyles.None, CultureInfo.InvariantCulture), double.Parse(harm, NumberStyles.Float, CultureInfo.InvariantCulture))
        : throw new FormatException($"a weight plan's step '{text}'");

    // What is measured written beside `path` and moved over it once whole (after each group: a stopped probe keeps its work).
    private static void Write(string path, string key, List<Measured> groups, WeightMixes.PlannedMix? plan)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var lines = new List<string>(groups.Count + 3) { $"key {key}" };
        foreach (var g in groups)
        {
            lines.Add(string.Create(CultureInfo.InvariantCulture, $"group {g.Id}\t{g.RolesBytes}\t{(g.Steps is null ? "unfit" : string.Join(",", g.Steps.Select(s => $"{s.Type.Name}:{s.Bytes}:{s.Harm:R}")))}"));
        }

        if (plan is not null)
        {
            lines.Add($"summary {plan.Summary}");
            lines.Add($"plan {WeightMixes.PlannedMix.Text(plan.Plan)}");
        }

        string writing = $"{path}.writing-{Environment.ProcessId}";
        File.WriteAllLines(writing, lines);
        File.Move(writing, path, overwrite: true);
    }

    // The probe (the class's remarks), resuming `before`: the plan once every group is measured (else null), and what to
    // say of it. Its measurements are written to `path` after each group.
    private static (WeightMixes.PlannedMix? Plan, string Said) Probe(WeightMixes.MeasuredMix mix, string requested, string folder, ICheckpointFormat format,
        IElementType asked, PretrainedOptions outer, string text, double seconds, string path, string key, List<Measured> before)
    {
        var roles = mix.Roles;
        // The device a load would take: the mix's, else the load's own (a conversion builds on the CPU: the default device).
        var device = mix.Device ?? (outer.WriteConvertedTo is not null ? Idrak.Abstraction.Device.Default : outer.Device ?? Idrak.Abstraction.Device.Default);
        var watch = Stopwatch.StartNew();
        var reporter = mix.Progress ?? ProgressReporters.Start($"measured weight plan for {asked.Name}: the model as {mix.Reference.Name} on {device}", null, ProgressUnit.Elapsed);
        bool own = mix.Progress is null;
        string bound = double.IsPositiveInfinity(seconds) ? "every group" : string.Create(CultureInfo.InvariantCulture, $"{seconds:F0} s");
        try
        {
            using var model = PretrainedModel.Load(requested, new PretrainedOptions
            {
                Device = device, Families = outer.Families, Family = outer.Family, Format = outer.Format, Architecture = outer.Architecture, Tokenizer = outer.Tokenizer,
                Weights = mix.Reference, WeightMix = new WeightMixes.AtMostMix(), KeepsConvertedCopy = false, LazyLayers = false, AutoWeightsContext = 512,
            });
            double loaded = watch.Elapsed.TotalSeconds;
            var ids = (model.Tokenizer ?? throw new InvalidOperationException($"{requested}: the measured weight plan needs the model's tokenizer.")).Encode(text);
            int count = Math.Min(ids.Count, mix.Tokens);
            int window = Math.Min(Math.Min(512, count), model.MaxPositions);
            if (window < 4)
            {
                return (null, $"weight mix: the roles' types for {asked.Name} (the calibration text gives {count} tokens: too few to measure).");
            }

            int from = Math.Min(257, window / 2);
            int[] tokens = [.. ids.Take(count)];
            double Loss() => MeanLoss(model, tokens, window, from, model.Device);
            double baseline = Loss();
            var groups = Groups(model, mix.Band);
            // The type asked, then the ladder's wider types below the reference's bits.
            IElementType[] probed = [asked, .. roles.Ladder.Where(t => WeightMixes.BitsOf(t) > WeightMixes.BitsOf(asked) && WeightMixes.BitsOf(t) < WeightMixes.BitsOf(mix.Reference))];
            using var store = format.Open(folder);
            var architecture = model.Architecture;
            IElementType? StoredOf(string name) => architecture.TensorName($"{name}.weight") is { } stored && store.Contains(stored) ? store.TypeOf(stored) : null;

            // The groups measured before, in this load's order (what another grouping kept is not this one's).
            var measured = new List<Measured>();
            foreach (var group in groups)
            {
                if (before.FirstOrDefault(m => m.Id == group.Id) is { } done)
                {
                    measured.Add(done);
                }
            }

            int resumed = measured.Count, probes = 0;
            string current = "";
            reporter.NextStage($"measured weight plan for {asked.Name} on {device}", groups.Count, ProgressUnit.Items,
                string.Create(CultureInfo.InvariantCulture,
                    $"measured weight plan for {asked.Name}: the model as {mix.Reference.Name} loaded in {loaded:F1} s on {device} ({model.Placement}), its loss {baseline:F4} over {count} tokens{(resumed > 0 ? $"; {resumed} of {groups.Count} groups measured before" : "")}"));
            reporter.Advance(resumed);
            reporter.Detail = () => double.IsPositiveInfinity(seconds) ? $"{current}, {probes} probes" : string.Create(CultureInfo.InvariantCulture,
                $"{current}, {probes} probes, {Math.Max(0, seconds - watch.Elapsed.TotalSeconds):F0} s of this load's {seconds:F0} s left");
            foreach (var group in groups)
            {
                if (measured.Any(m => m.Id == group.Id))
                {
                    continue;
                }

                if (watch.Elapsed.TotalSeconds > seconds)
                {
                    break;                                                 // this load's time spent: the next resumes
                }

                current = group.Label;
                var steps = Measure(group, probed, asked, store, architecture, StoredOf, Loss, baseline, ref probes);
                long rolesBytes = 0;
                foreach (var member in group.Members)
                {
                    var stored = StoredOf(member.Name);
                    var type = roles.TypeOf(WeightMatrix.Of(member.Name, member.Shape, stored), asked) ?? asked;
                    long values = member.Shape.Aggregate(1L, (a, b) => a * b);
                    rolesBytes += (Fits(type, member.Shape[^1]) ? type.ForRow(member.Shape[^1])! : stored ?? member.Get().Type).ByteCount(values);
                }

                measured.Add(new Measured(group.Id, rolesBytes, steps));
                Write(path, key, measured, null);                          // kept as it goes: a stopped probe keeps its work
                reporter.Advance();
            }

            string textName = mix.Text is not null ? "the caller's calibration text" : WeightMixes.ProbeTextFile ?? "the library's weight-calibration.en.txt";
            string thisLoad = string.Create(CultureInfo.InvariantCulture, $"{measured.Count - resumed} in this load's {watch.Elapsed.TotalSeconds:F1} s on {device} ({probes} probes)");
            if (measured.Count < groups.Count)
            {
                string said = string.Create(CultureInfo.InvariantCulture,
                    $"weight plan for {asked.Name}: {measured.Count} of {groups.Count} groups measured ({thisLoad}; this load's time {bound}, {WeightMixes.ProbeSecondsVariable}), the roles mix used until every group is; the next -w load or conversion resumes ({path})");
                if (own)
                {
                    reporter.Finish(said);
                }

                return (null, said + ".");
            }

            // Every group measured: each from its first step, the steps of most loss taken away a byte bought within the
            // roles' bytes of the groups a probed type fits.
            var fit = measured.Where(m => m.Steps is { Length: > 0 }).ToList();
            long budget = fit.Sum(m => m.RolesBytes);
            var at = new int[fit.Count];
            long spent = fit.Sum(m => m.Steps![0].Bytes);
            while (true)
            {
                int bestGroup = -1, bestStep = -1;
                double bestRate = 0;
                for (int g = 0; g < fit.Count; g++)
                {
                    var steps = fit[g].Steps!;
                    for (int s = at[g] + 1; s < steps.Length; s++)
                    {
                        long more = steps[s].Bytes - steps[at[g]].Bytes;
                        double rate = (steps[at[g]].Harm - steps[s].Harm) / Math.Max(1, more);
                        if (more > 0 && spent + more <= budget && rate > bestRate)
                        {
                            (bestRate, bestGroup, bestStep) = (rate, g, s);
                        }
                    }
                }

                if (bestGroup < 0)
                {
                    break;
                }

                spent += fit[bestGroup].Steps![bestStep].Bytes - fit[bestGroup].Steps![at[bestGroup]].Bytes;
                at[bestGroup] = bestStep;
            }

            var plan = new List<(string Key, IElementType Type)>();
            for (int g = 0; g < fit.Count; g++)
            {
                foreach (string k in fit[g].Id.Split(';'))
                {
                    plan.Add((k, fit[g].Steps![at[g]].Type));
                }
            }

            int unfit = measured.Count - fit.Count;
            var summary = new StringBuilder(string.Create(CultureInfo.InvariantCulture,
                $"{groups.Count} groups measured for {asked.Name} ({thisLoad}{(resumed > 0 ? $", {resumed} before" : "")}; {string.Join(", ", probed.Select(t => t.Name))} against the model as {mix.Reference.Name}, {count} tokens of {textName})"));
            if (unfit > 0)
            {
                summary.Append(CultureInfo.InvariantCulture, $"; {unfit} whose matrices' rows are not whole groups of {asked.Name}'s blocks take the roles' types");
            }

            summary.Append(CultureInfo.InvariantCulture, $"; the measured groups' matrices {spent:N0} bytes within the roles' {budget:N0}");
            var made = new WeightMixes.PlannedMix(roles, plan, summary.ToString());
            Write(path, key, measured, made);
            if (own)
            {
                reporter.Finish(made.Summary);
            }

            return (made, $"measured weight plan made and kept ({path}): {made.Summary}.");
        }
        finally
        {
            if (own)
            {
                reporter.Dispose();
            }
        }
    }

    // A group's steps: each probed type its members all write as whole groups of its blocks (the type asked first), its
    // bytes and the loss's rise, the reference's bytes put back after each; then the members' own stored type, where they
    // share one held as stored, at no rise. Null where the type asked does not fit every member.
    private static Step[]? Measure(Group group, IElementType[] probed, IElementType asked, ITensorStore store, IPretrainedArchitecture architecture,
        Func<string, IElementType?> storedOf, Func<double> loss, double baseline, ref int probes)
    {
        var members = group.Members;
        if (!members.All(m => Fits(asked, m.Shape[^1])))
        {
            return null;
        }

        var held = members.Select(m => m.Get().Type).ToArray();
        double heldBits = held.Min(WeightMixes.BitsOf);
        var kept = members.Select(m => m.Get().ToBytes()).ToArray();
        var steps = new List<Step>();
        foreach (var type in probed)
        {
            if (WeightMixes.BitsOf(type) >= heldBits || !members.All(m => Fits(type, m.Shape[^1])))
            {
                continue;
            }

            var writer = new CheckpointWeights(store, architecture) { Writes = type };
            long bytes = 0;
            try
            {
                foreach (var member in members)
                {
                    var written = writer.ReadStored($"{member.Name}.weight", member.Shape, member.Get().Device)
                        ?? throw new InvalidOperationException($"{member.Name}: not read from the checkpoint to measure it as {type.Name}.");
                    bytes += written.Type.ByteCount(member.Shape.Aggregate(1L, (a, b) => a * b));
                    member.Hold(written);
                }

                steps.Add(new Step(type, bytes, loss() - baseline));
                probes++;
            }
            finally
            {
                for (int k = 0; k < members.Length; k++)
                {
                    members[k].Hold(Tensor.Stored(held[k], kept[k], members[k].Shape, members[k].Get().Device));
                }
            }
        }

        // Held as stored (a quantized checkpoint's own type): a step at no rise.
        if (held.All(t => t.Description == held[0].Description) && members.All(m => storedOf(m.Name)?.Description == held[0].Description)
            && WeightMixes.BitsOf(held[0]) >= WeightMixes.BitsOf(asked))
        {
            long bytes = members.Sum(m => held[0].ByteCount(m.Shape.Aggregate(1L, (a, b) => a * b)));
            steps.Add(new Step(held[0], bytes, 0));
        }

        return steps.Count > 0 ? [.. steps] : null;
    }

    // The groups (the class's remarks), in the order the probe takes them.
    private static List<Group> Groups(PretrainedModel model, int band)
    {
        // Each layer's part: a dense projection (its name the key) or a mixture's experts of one role (a pattern the key).
        var parts = new List<(string Part, int Layer, WeightRole Role, string Key, Member[] Members)>();
        void One(string part, int layer, WeightRole role, Linear? linear)
        {
            if (linear?.Stored is { } stored)
            {
                string name = string.Create(CultureInfo.InvariantCulture, $"layers.{layer}.{part}");
                parts.Add((part, layer, role, name, [new Member(name, [.. stored.Shape], () => linear.Stored!, linear.HoldStored)]));
            }
        }

        var blocks = model.Network.Descendants().OfType<DecoderBlock>().ToList();
        for (int i = 0; i < blocks.Count; i++)
        {
            if (blocks[i].Mixer is CausalSelfAttention attention)
            {
                One("attn.q", i, WeightRole.Query, attention.Query);
                One("attn.k", i, WeightRole.Key, attention.Key);
                One("attn.v", i, WeightRole.Value, attention.Value);
                One("attn.o", i, WeightRole.AttentionOutput, attention.Output);
            }

            if (blocks[i].FeedForward is FeedForward ffn)
            {
                One("mlp.gate", i, WeightRole.Gate, ffn.Gate);
                One("mlp.up", i, WeightRole.Up, ffn.Up);
                One("mlp.down", i, WeightRole.Down, ffn.Down);
            }
            else if (blocks[i].FeedForward is MixtureOfExperts mixture)
            {
                foreach (var (part, role) in new[] { ("gate", WeightRole.Gate), ("up", WeightRole.Up), ("down", WeightRole.Down) })
                {
                    var members = new List<Member>();
                    for (int j = 0; j < mixture.Experts.Count; j++)
                    {
                        var expert = mixture.Experts[j];
                        if ((part == "gate" ? expert.Gate : part == "up" ? expert.Up : expert.Down) is { Stored: { } stored } linear)
                        {
                            members.Add(new Member(string.Create(CultureInfo.InvariantCulture, $"layers.{i}.mlp.experts.{j}.{part}"), [.. stored.Shape], () => linear.Stored!, linear.HoldStored));
                        }
                    }

                    if (members.Count > 0)
                    {
                        parts.Add(($"mlp.experts.*.{part}", i, role, string.Create(CultureInfo.InvariantCulture, $"layers.{i}.mlp.experts.*.{part}"), [.. members]));
                    }
                }

                if (mixture.SharedExpert is { } shared)
                {
                    One("mlp.shared.gate", i, WeightRole.Gate, shared.Gate);
                    One("mlp.shared.up", i, WeightRole.Up, shared.Up);
                    One("mlp.shared.down", i, WeightRole.Down, shared.Down);
                }
            }
        }

        // Each part over each band of consecutive layers, one group.
        var groups = new List<Group>();
        var names = new List<string>();
        foreach (var p in parts)
        {
            if (!names.Contains(p.Part))
            {
                names.Add(p.Part);
            }
        }

        int width = Math.Max(1, band);
        foreach (string name in names)
        {
            var ofPart = parts.Where(p => p.Part == name).ToList();
            for (int first = 0; first < ofPart.Count;)
            {
                int last = first;
                while (last + 1 < ofPart.Count && ofPart[last + 1].Layer / width == ofPart[first].Layer / width)
                {
                    last++;
                }

                var inBand = ofPart.GetRange(first, last - first + 1);
                groups.Add(new Group([.. inBand.Select(p => p.Key)], inBand[0].Role, inBand[0].Layer, [.. inBand.SelectMany(p => p.Members)]));
                first = last + 1;
            }
        }

        var table = model.Network.Descendants().OfType<Embedding>().FirstOrDefault();
        if (table is not null && table.Weight.Storage.Typed)
        {
            groups.Add(new Group(["embed"], WeightRole.Table, -1, [new Member("embed", [.. table.Weight.Shape], () => table.Weight, table.HoldStored)]));
        }

        if (model.Network.Descendants().OfType<Linear>().FirstOrDefault(l => l.Name == "head" && l.TiedTo is null) is { Stored: { } headStored } head)
        {
            groups.Add(new Group(["head"], WeightRole.Head, -1, [new Member("head", [.. headStored.Shape], () => head.Stored!, head.HoldStored)]));
        }

        // The table and head, then the value, attention-output and down projections, then the rest, each by layer.
        static int Order(WeightRole role) => role switch
        {
            WeightRole.Table or WeightRole.Head => 0,
            WeightRole.Value or WeightRole.AttentionOutput or WeightRole.Down => 1,
            _ => 2,
        };

        return [.. groups.OrderBy(g => Order(g.Role)).ThenBy(g => g.Layer)];
    }

    // The mean negative log-likelihood of `ids` in windows of `window` tokens, each scored from its `from`-th token (as idrak
    // score measures it, no cache); a window that meets a shortage of the device's memory runs again with room made
    // (TextGenerator.WithRoom: the experts' caches, then fewer rows scored at a time, then layers to the host).
    private static double MeanLoss(PretrainedModel model, int[] ids, int window, int from, Device device)
    {
        var network = model.Network;
        var head = network[network.Count - 1];
        double sum = 0;
        int scored = 0;
        int scoredRows = Losses.TokenLogProbabilityRows;                  // fewer once a shortage asked, kept for the next window
        using var noGrad = Autograd.NoGrad();
        for (int start = 0; start + 1 < ids.Length; start += window)
        {
            int length = Math.Min(window, ids.Length - start);
            if (length <= from)
            {
                break;
            }

            int at = start;
            int[] targets = ids.AsSpan(start + from, length - from).ToArray();
            float[] logProbabilities = Generation.TextGenerator.WithRoom(network, device, length, "the weight-mix probe", rowsAtOnce =>
            {
                scoredRows = rowsAtOnce;
                using var scope = new TensorScope();                      // a failed try's tensors given back before the next
                var values = new float[length];
                for (int i = 0; i < length; i++)
                {
                    values[i] = ids[at + i];
                }

                var input = Tensor.From(values, [1, length], device);
                var hidden = network.ForwardFirst(input, network.Count - 1);
                var flat = hidden.Reshape(length, hidden.Shape[^1]);
                int[] rows = [.. Enumerable.Range(from - 1, length - from)];
                return Losses.TokenLogProbabilities(flat, head.Forward, rows, targets, rowsAtOnce);
            }, scoredRows, Generation.TextGenerator.LeastPiece(null));
            foreach (float logProbability in logProbabilities)
            {
                sum -= logProbability;
            }

            scored += targets.Length;
        }

        return sum / Math.Max(1, scored);
    }
}
