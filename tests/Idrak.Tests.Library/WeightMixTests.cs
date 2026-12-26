// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Layers;
using Idrak.Models;

// The weight mixes of a -w load (WeightMixes): the roles' types, the caller's types over a mix, the registry, the plan
// measured on a tiny model (its probe, its plan within the roles' bytes, the plan kept and read again, the time budget's
// fallback to the roles' types), the placements' counting of the mixed types and the converted copy's key.
internal abstract partial class Tests
{
    // The tiny model's types: rows of 64 and 128 values take the 32-value blocks of q4_0, q5_0 and q8_0.
    private static WeightMixes.RoleMix TinyRoles() =>
        new(6, Idrak.Types.Q8_0.Type, [WeightRole.Value, WeightRole.AttentionOutput, WeightRole.Down], [Idrak.Types.Q4_0.Type, Idrak.Types.Q5_0.Type, Idrak.Types.Q8_0.Type]);

    internal static void WeightMixRoles(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;                                                          // names and settings: once is enough
        }

        IElementType q2 = Idrak.Types.Q2_K.Type, q3 = Idrak.Types.Q3_K.Type, q4 = Idrak.Types.Q4_K.Type, q6 = Idrak.Types.Q6_K.Type, q8 = Idrak.Types.Q8_0.Type;
        var roles = new WeightMixes.RoleMix(4, q6, [WeightRole.Value, WeightRole.AttentionOutput, WeightRole.Down], [q2, q3, q4, Idrak.Types.Q5_K.Type, q6, q8]);
        WeightMatrix M(string name) => WeightMatrix.Of(name, [256, 256]);
        var cases = new (string Name, WeightRole Role, IElementType? Type)[]
        {
            ("embed", WeightRole.Table, q6), ("head", WeightRole.Head, q6), ("layers.0.attn.q", WeightRole.Query, null), ("layers.0.attn.k", WeightRole.Key, null),
            ("layers.0.attn.v", WeightRole.Value, q3), ("layers.0.attn.o", WeightRole.AttentionOutput, q3), ("layers.1.mlp.gate", WeightRole.Gate, null),
            ("layers.1.mlp.up", WeightRole.Up, null), ("layers.1.mlp.down", WeightRole.Down, q3), ("layers.2.mlp.experts.7.down", WeightRole.Down, q3),
            ("layers.2.mlp.shared.gate", WeightRole.Gate, null), ("layers.0.attn.gate", WeightRole.Other, null), ("layers.0.mixer.out_proj", WeightRole.Other, null),
        };
        foreach (var (name, role, type) in cases)
        {
            var matrix = M(name);
            Check(matrix.Role == role && roles.TypeOf(matrix, q2) == type && roles.TypeOf(matrix, q4) is null,
                $"{name}: the role {matrix.Role} (expected {role}), as q2_k {roles.TypeOf(matrix, q2)?.Name ?? "q2_k"} (expected {type?.Name ?? "q2_k"}), as q4_k the type asked");
        }

        Check(M("layers.2.mlp.experts.7.down").Layer == 2 && M("embed").Layer == -1 && WeightMatrix.Of("layers.3.attn.v.weight", [8, 8]).Name == "layers.3.attn.v",
            "a matrix's layer from its name, .weight left off");

        // The caller's types over a mix: a name before a pattern, a pattern before a role, a role before the mix.
        var over = WeightMixes.WithTypes(roles, WeightMixes.ParseTypes("layers.0.attn.q=q8_0; layers.2.mlp.experts.*.down=q4_k, down=q6_k", "test"));
        Check(over.TypeOf(M("layers.0.attn.q"), q2) == q8 && over.TypeOf(M("layers.2.mlp.experts.7.down"), q2) == q4 && over.TypeOf(M("layers.1.mlp.down"), q2) == q6
              && over.TypeOf(M("layers.0.attn.v"), q2) == q3 && over.TypeOf(M("layers.0.attn.k"), q2) is null && over.Key != roles.Key,
            "the caller's types: a name, then a pattern (a * any one part), then a role, then the roles' own");
        bool refused;
        try
        {
            WeightMixes.ParseTypes("down", "IDRAK_WEIGHT_TYPES");
            refused = false;
        }
        catch (ArgumentException e)
        {
            refused = e.Message.Contains("IDRAK_WEIGHT_TYPES", StringComparison.Ordinal) && e.Message.Contains("KEY=TYPE", StringComparison.Ordinal);
        }

        Check(refused, "an entry without its type is refused naming the setting");

        // The registry: the library's three by name (case ignored), a plug-in's first, an unknown name refused.
        var mine = new WeightMixes.PureMix();
        string? unknown = null;
        try
        {
            WeightMixes.Of("nowhere");
        }
        catch (NotSupportedException e)
        {
            unknown = e.Message;
        }

        Check(WeightMixes.BuiltIns.Select(m => m.Name).SequenceEqual([WeightMixes.Pure, WeightMixes.Roles, WeightMixes.Measured])
              && WeightMixes.Of("ROLES") is WeightMixes.RoleMix && WeightMixes.Of("measured") is WeightMixes.MeasuredMix && ReferenceEquals(WeightMixes.Of("pure", [mine]), mine)
              && unknown?.Contains("not registered", StringComparison.Ordinal) == true,
            $"the registry: {string.Join(", ", WeightMixes.BuiltIns.Select(m => m.Name))}; an unknown name: {unknown}");
        Check(Environment.GetEnvironmentVariable(WeightMixes.MixVariable) is { Length: > 0 } || WeightMixes.Default is WeightMixes.MeasuredMix,
            "the default mix is the measured plan");
        Check(Environment.GetEnvironmentVariable(WeightMixes.ProbeSecondsVariable) is { Length: > 0 } || new WeightMixes.MeasuredMix(roles).Seconds is null && WeightMixes.LoadProbeSeconds == 900,
            "the probe's time unset: a load's at most 900 s, a conversion's every group");
    }

    // tiny-llama.gguf (float32) written as q4_0 with the measured plan on `device`: the probe measures every group, the plan
    // stays within the roles' bytes and gives each group a probed type; the plan is kept and read again; another text is
    // another plan; the time budget spent leaves the roles' types, 0 measures nothing; the caller's types stay over the
    // plan; the placements count the plan's types; the converted copy's key holds the mix.
    internal static void WeightMixMeasured(Device device)
    {
        string cache = TempFolder();
        string folderBefore = WeightProbe.Folder;
        try
        {
            var families = Idrak.Text.Plugins.BuiltInFamilies.All;
            string source = Path.Combine(DataFolder(), "gguf", "tiny-llama.gguf");
            string folder = GgufModel.Prepare(source, cache, families);
            string plans = Path.Combine(cache, "weight-plans");
            WeightProbe.Folder = plans;
            IElementType q4 = Idrak.Types.Q4_0.Type, q5 = Idrak.Types.Q5_0.Type, q8 = Idrak.Types.Q8_0.Type;
            var roles = TinyRoles();
            WeightMixes.MeasuredMix Measured(double seconds = 600, string? text = null, int band = 1) => new(roles)
            {
                Seconds = seconds, Reference = q8, Tokens = 512, Band = band, Device = device, Text = text,
                Progress = ProgressReporters.Start("weight plan (test)", options: new ProgressOptions { Reporter = ProgressReporters.QuietReporter }),
            };
            PretrainedModel Load(IWeightMix mix, IElementType? weights = null) =>
                PretrainedModel.Load(folder, new PretrainedOptions { Device = device, Families = families, Weights = weights ?? q4, WeightMix = mix });
            // Each matrix by its name in the description: the blocks' projections, then the table.
            static List<(string Name, IElementType Type, long Bytes)> Types(PretrainedModel m)
            {
                var types = new List<(string, IElementType, long)>();
                var blocks = m.Network.Descendants().OfType<DecoderBlock>().ToList();
                for (int i = 0; i < blocks.Count; i++)
                {
                    var attention = (CausalSelfAttention)blocks[i].Mixer;
                    var ffn = (FeedForward)blocks[i].FeedForward;
                    foreach (var (part, linear) in new[] { ("attn.q", attention.Query), ("attn.k", attention.Key), ("attn.v", attention.Value), ("attn.o", attention.Output),
                                 ("mlp.gate", ffn.Gate!), ("mlp.up", ffn.Up), ("mlp.down", ffn.Down) })
                    {
                        types.Add(($"layers.{i}.{part}", linear.Stored!.Type, linear.Stored.ToBytes().Length));
                    }
                }

                var table = m.Network.Descendants().OfType<Embedding>().First();
                types.Add(("embed", table.Weight.Type, table.Weight.ToBytes().Length));
                return types;
            }

            string? Note(PretrainedModel m, string start) => m.Notes.FirstOrDefault(n => n.StartsWith(start, StringComparison.Ordinal));

            List<(string Name, IElementType Type, long Bytes)> roleTypes, planned;
            using (var byRoles = Load(roles))
            {
                roleTypes = Types(byRoles);
            }

            Check(roleTypes.Count == 15 && roleTypes.Count(t => t.Type == q8) == 1 && roleTypes.Count(t => t.Type == q5) == 6 && roleTypes.Count(t => t.Type == q4) == 8,
                $"the roles' types: the table q8_0, value, attention-output and down q5_0, the rest q4_0 ({string.Join(", ", roleTypes.Select(t => t.Type.Name))})");

            // Made: every group measured, a probed type each, within the roles' bytes.
            using (var made = Load(Measured()))
            {
                planned = Types(made);
                string note = Note(made, "measured weight plan made and kept") ?? string.Join(" | ", made.Notes);
                Check(note.Contains("15 groups measured for q4_0 (15 in this load's", StringComparison.Ordinal) && !note.Contains("roles mix used until", StringComparison.Ordinal)
                      && Directory.GetFiles(plans, "*.plan").Length == 1,
                    $"the first load measures every group and keeps its plan: {note}");
            }

            Check(planned.Count == roleTypes.Count && planned.All(t => t.Type == q4 || t.Type == q5) && planned.Sum(t => t.Bytes) <= roleTypes.Sum(t => t.Bytes),
                $"the plan: each group q4_0 or q5_0 ({string.Join(", ", planned.Select(t => t.Type.Name))}), {planned.Sum(t => t.Bytes)} bytes within the roles' {roleTypes.Sum(t => t.Bytes)}");

            // Read again: the same types, nothing measured.
            using (var reused = Load(Measured()))
            {
                var types = Types(reused);
                Check(Note(reused, "measured weight plan reused") is not null && Note(reused, "measured weight plan made") is null
                      && types.Select(t => t.Type.Name).SequenceEqual(planned.Select(t => t.Type.Name)),
                    $"a later load reads the plan kept: {Note(reused, "measured weight plan") ?? "no note"}");
            }

            // A probe stopped part way (its plan not made yet) is resumed by the next load: only the groups left are measured,
            // and on the CPU the plan is the one measured whole.
            string kept = Directory.GetFiles(plans, "*.plan").Single();
            File.WriteAllLines(kept, File.ReadAllLines(kept).Where(l => !l.StartsWith("summary ", StringComparison.Ordinal) && !l.StartsWith("plan ", StringComparison.Ordinal)).Take(1 + 7));
            using (var resumed = Load(Measured()))
            {
                string note = Note(resumed, "measured weight plan made and kept") ?? string.Join(" | ", resumed.Notes);
                Check(note.Contains("15 groups measured", StringComparison.Ordinal) && note.Contains("8 in this load's", StringComparison.Ordinal) && note.Contains("7 before", StringComparison.Ordinal)
                      && (device.Type != DeviceType.Cpu || Types(resumed).Select(t => t.Type.Name).SequenceEqual(planned.Select(t => t.Type.Name))),
                    $"a probe stopped part way is resumed, the groups left measured: {note}");
            }

            // Another calibration text is another plan's key.
            using (var other = Load(Measured(text: string.Concat(Enumerable.Repeat("The meeting moved to Thursday afternoon, after the quarterly review of the new booking system. ", 40)))))
            {
                Check(Note(other, "measured weight plan made and kept") is not null && Directory.GetFiles(plans, "*.plan").Length == 2,
                    $"another calibration text measures again: {Note(other, "measured weight plan") ?? "no note"}");
            }

            // The caller's types over the plan, read from the plan kept.
            using (var over = Load(WeightMixes.WithTypes(Measured(), [("layers.0.attn.q", q8), ("down", q8)])))
            {
                var types = Types(over);
                var plannedOf = planned.ToLookup(t => t.Name, t => t.Type.Name);
                Check(Note(over, "measured weight plan reused") is not null
                      && types.Where(t => t.Name.EndsWith(".down", StringComparison.Ordinal) || t.Name == "layers.0.attn.q").All(t => t.Type == q8)
                      && types.Where(t => !t.Name.EndsWith(".down", StringComparison.Ordinal) && t.Name != "layers.0.attn.q").All(t => plannedOf[t.Name].Contains(t.Type.Name)),
                    $"the caller's types stay over the plan: {string.Join(", ", types.Select(t => $"{t.Name} {t.Type.Name}"))}");
            }

            // A load's time spent before any group: the roles' types until every group is measured, the load saying so; the
            // next load resumes and makes the plan. 0: no probe.
            WeightProbe.Folder = Path.Combine(cache, "weight-plans-short");
            using (var spent = Load(Measured(seconds: 1e-6)))
            {
                string note = Note(spent, "weight plan for q4_0") ?? string.Join(" | ", spent.Notes);
                Check(note.Contains("0 of 15 groups measured", StringComparison.Ordinal) && note.Contains("the roles mix used until every group is; the next -w load or conversion resumes", StringComparison.Ordinal)
                      && Types(spent).Select(t => t.Type.Name).SequenceEqual(roleTypes.Select(t => t.Type.Name)),
                    $"a load's time spent: the roles' types until the plan is complete, said: {note}");
            }

            using (var after = Load(Measured()))
            {
                Check(Note(after, "measured weight plan made and kept")?.Contains("15 groups measured", StringComparison.Ordinal) == true,
                    $"the next load measures the rest and makes the plan: {Note(after, "measured weight plan") ?? string.Join(" | ", after.Notes)}");
            }

            WeightProbe.Folder = Path.Combine(cache, "weight-plans-off");
            using (var off = Load(Measured(seconds: 0)))
            {
                Check(Note(off, "weight mix: the roles' types for q4_0 (the measured plan's probe is off") is not null && !Directory.Exists(WeightProbe.Folder)
                      && Types(off).Select(t => t.Type.Name).SequenceEqual(roleTypes.Select(t => t.Type.Name)),
                    $"a budget of 0: the roles' types, no plan: {string.Join(" | ", off.Notes)}");
            }

            // A mixture's experts: one role's over each band of layers one group (both layers' in a band of two), the same type.
            WeightProbe.Folder = Path.Combine(cache, "weight-plans-moe");
            string moeFloats = Path.Combine(cache, "tiny-moe.gguf"), moeTyped = Path.Combine(cache, "tiny-moe-q8.gguf");
            WriteTinyMoe(moeFloats, moeTyped);
            using (var moe = PretrainedModel.Load(GgufModel.Prepare(moeFloats, cache, families),
                new PretrainedOptions { Device = device, Families = families, Weights = q4, WeightMix = Measured(band: 2) }))
            {
                string note = Note(moe, "measured weight plan made and kept") ?? string.Join(" | ", moe.Notes);
                var mixtures = moe.Network.Descendants().OfType<MixtureOfExperts>().ToList();
                string TypesOf(Func<FeedForward, Linear> part) => string.Join(",", mixtures.SelectMany(m => m.Experts).Select(e => part(e).Stored!.Type.Name).Distinct());
                Check(note.Contains("8 groups measured", StringComparison.Ordinal) && mixtures.Count == 2
                      && TypesOf(e => e.Gate!).Split(',').Length == 1 && TypesOf(e => e.Up).Split(',').Length == 1 && TypesOf(e => e.Down).Split(',').Length == 1,
                    $"a mixture's experts banded (gate {TypesOf(e => e.Gate!)}, up {TypesOf(e => e.Up)}, down {TypesOf(e => e.Down)}): {note}");
            }

            // A type of the roles' bits or more: every matrix the type, nothing measured.
            using (var wide = Load(Measured(), q8))
            {
                Check(Types(wide).All(t => t.Type == q8) && Note(wide, "measured weight plan") is null && Note(wide, "weight mix") is null, "a wide type: every matrix the type, nothing measured");
            }

            // The placements count each matrix as the mix holds it; the converted copy's key holds the mix.
            WeightProbe.Folder = plans;
            using var store = GgufModel.OpenTensors(folder, families);
            using var model = PretrainedModel.Load(folder, new PretrainedOptions { Device = device, Families = families });
            var architecture = model.Architecture;
            var held = HeldWeights.For(model.Spec, architecture, store, q4, roles);
            string Stored(string name) => architecture.TensorName($"{name}.weight")!;
            var f32 = Idrak.Abstraction.Types.F32.Type;
            Check(held.Of(Stored("layers.0.attn.v"), [32, 64], f32) == q5 && held.Of(Stored("layers.1.attn.q"), [64, 64], f32) == q4 && held.Of(Stored("embed"), [268, 64], f32) == q8
                  && held.Of(Stored("layers.0.attn_norm"), [64], f32) == f32 && HeldWeights.As(q4).Of(Stored("layers.0.attn.v"), [32, 64], f32) == q4,
                "the placements' count: each matrix as the roles hold it (v q5_0, q q4_0, the table q8_0), a vector as stored, no mix the type asked");
            using var file = GgufFile.Open(source);
            string pureKey = ConvertedCopies.Key(file, q4, new WeightMixes.PureMix()), rolesKey = ConvertedCopies.Key(file, q4, roles);
            Check(pureKey != rolesKey && rolesKey == ConvertedCopies.Key(file, q4, TinyRoles())
                  && ConvertedCopies.Key(file, q4, new WeightMixes.PlannedMix(roles, [("embed", q5)], "a")) != ConvertedCopies.Key(file, q4, new WeightMixes.PlannedMix(roles, [("embed", q4)], "a")),
                "the converted copy's key: another mix or another plan is another copy");
        }
        finally
        {
            WeightProbe.Folder = folderBefore;
            Directory.Delete(cache, recursive: true);
        }
    }
}
