// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Models;

/// <summary>
/// The role a weight matrix plays in a decoder, read from the name the decoder's description builds it under (the
/// library's own names: <c>embed</c>, <c>head</c>, <c>layers.N.attn.q</c> to <c>.o</c>, <c>layers.N.mlp.gate</c>,
/// <c>.up</c>, <c>.down</c>, an expert's <c>layers.N.mlp.experts.J.*</c>), never a family's.
/// </summary>
public enum WeightRole
{
    /// <summary>The token table (a tied head's weights too).</summary>
    Table,

    /// <summary>The output head (untied).</summary>
    Head,

    /// <summary>An attention's query projection.</summary>
    Query,

    /// <summary>An attention's key projection.</summary>
    Key,

    /// <summary>An attention's value projection.</summary>
    Value,

    /// <summary>An attention's output projection.</summary>
    AttentionOutput,

    /// <summary>A feed-forward's gate projection.</summary>
    Gate,

    /// <summary>A feed-forward's up projection.</summary>
    Up,

    /// <summary>A feed-forward's down projection.</summary>
    Down,

    /// <summary>Any other matrix (a linear attention's projections, an attention's output gate).</summary>
    Other,
}

/// <summary>A weight matrix a load writes as another type (<see cref="PretrainedOptions.Weights"/>).</summary>
/// <param name="Name">Its name in the decoder's description, without <c>.weight</c> (<c>layers.3.attn.v</c>).</param>
/// <param name="Role">Its role.</param>
/// <param name="Layer">Its layer, or −1 (the table, the head).</param>
/// <param name="Shape">Its shape, [out, in].</param>
/// <param name="Stored">The type its checkpoint stores it in, where known.</param>
public sealed record WeightMatrix(string Name, WeightRole Role, int Layer, IReadOnlyList<int> Shape, IElementType? Stored = null)
{
    /// <summary>The matrix named <paramref name="name"/> (a description's name, <c>.weight</c> at its end or not), stored as <paramref name="stored"/> where known.</summary>
    public static WeightMatrix Of(string name, IReadOnlyList<int> shape, IElementType? stored = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        string bare = name.EndsWith(".weight", StringComparison.Ordinal) ? name[..^".weight".Length] : name;
        var parts = bare.Split('.');
        int layer = parts is ["layers", var index, ..] && int.TryParse(index, NumberStyles.None, CultureInfo.InvariantCulture, out int at) ? at : -1;
        string last = parts[^1], parent = parts.Length >= 2 ? parts[^2] : "";
        var role = bare switch
        {
            "embed" => WeightRole.Table,
            "head" => WeightRole.Head,
            _ when parent == "attn" && last == "q" => WeightRole.Query,
            _ when parent == "attn" && last == "k" => WeightRole.Key,
            _ when parent == "attn" && last == "v" => WeightRole.Value,
            _ when parent == "attn" && last == "o" => WeightRole.AttentionOutput,
            _ when last == "gate" && parent != "attn" => WeightRole.Gate,
            _ when last == "up" => WeightRole.Up,
            _ when last == "down" => WeightRole.Down,
            _ => WeightRole.Other,
        };
        return new WeightMatrix(bare, role, layer, shape, stored);
    }
}

/// <summary>
/// How a load whose weights are written as another type (<see cref="PretrainedOptions.Weights"/>) gives each matrix its
/// type: the type asked for every one (<see cref="WeightMixes.Pure"/>), a mix of types by the matrices' roles
/// (<see cref="WeightMixes.Roles"/>), a plan measured on the model itself (<see cref="WeightMixes.Measured"/>), the
/// caller's own choices for named matrices or roles over any of them (<see cref="WeightMixes.WithTypes"/>). A matrix whose
/// rows are not whole groups of its type's blocks keeps its stored type, whatever the mix says. The library's mixes are
/// <see cref="WeightMixes.BuiltIns"/>; <see cref="WeightMixes.Of"/> finds one by name, among what plug-ins provide first.
/// </summary>
public interface IWeightMix
{
    /// <summary>The mix's name (<c>pure</c>, <c>roles</c>, with the caller's types after it).</summary>
    string Name { get; }

    /// <summary>What decides its choices, in a converted copy's key (ConvertedCopies): a changed mix converts again.</summary>
    string Key { get; }

    /// <summary>The type <paramref name="matrix"/> is written as when <paramref name="requested"/> is asked, or null: <paramref name="requested"/>.</summary>
    IElementType? TypeOf(WeightMatrix matrix, IElementType requested);
}

/// <summary>
/// The library's weight mixes and their settings (<see cref="BuiltIns"/>):
/// <list type="bullet">
/// <item><see cref="Pure"/>: every matrix the type asked.</item>
/// <item><see cref="Roles"/>: for a type of fewer bits a value than <see cref="RolesBelowBits"/>, the token table and the
/// head as <see cref="RolesTableType"/>, the roles of <see cref="RolesStepUp"/> one step up <see cref="Ladder"/>; the rest
/// (and every matrix of a wider type) the type asked.</item>
/// <item><see cref="Measured"/> (the default): for a type of fewer bits a value than the roles', a plan measured on the
/// model itself within the roles' bytes, the roles' types its base and its fallback (<see cref="MeasuredMix"/>); every
/// matrix of a wider type the type asked.</item>
/// </list>
/// <see cref="Default"/> names the mix a load takes when its options give none (<see cref="MixVariable"/>), with the
/// caller's types (<see cref="TypesVariable"/>) over it.
/// </summary>
public static class WeightMixes
{
    /// <summary>Every matrix the type asked.</summary>
    public const string Pure = "pure";

    /// <summary>The types by role (<see cref="RoleMix"/>).</summary>
    public const string Roles = "roles";

    /// <summary>The plan measured on the model (<see cref="MeasuredMix"/>).</summary>
    public const string Measured = "measured";

    /// <summary>The variable naming the default mix: "IDRAK_WEIGHT_MIX" (measured, roles or pure; default measured).</summary>
    public const string MixVariable = "IDRAK_WEIGHT_MIX";

    /// <summary>
    /// The variable of the caller's own types over the mix: "IDRAK_WEIGHT_TYPES", entries <c>KEY=TYPE</c> separated by
    /// <c>;</c> or <c>,</c>, a key a role's name (<c>table</c>, <c>head</c>, <c>query</c>, <c>key</c>, <c>value</c>,
    /// <c>attention_output</c>, <c>gate</c>, <c>up</c>, <c>down</c>, <c>other</c>) or a matrix's name in the description
    /// (<c>layers.3.mlp.down</c>; a <c>*</c> stands for any one part, <c>layers.3.mlp.experts.*.down</c> every expert's of
    /// a layer; a name wins over a role).
    /// </summary>
    public const string TypesVariable = "IDRAK_WEIGHT_TYPES";

    /// <summary>The variable of <see cref="RolesBelowBits"/>: "IDRAK_WEIGHT_MIX_BELOW_BITS".</summary>
    public const string BelowBitsVariable = "IDRAK_WEIGHT_MIX_BELOW_BITS";

    /// <summary>The variable of <see cref="RolesTableType"/>: "IDRAK_WEIGHT_MIX_TABLE".</summary>
    public const string TableVariable = "IDRAK_WEIGHT_MIX_TABLE";

    /// <summary>The variable of <see cref="RolesStepUp"/>: "IDRAK_WEIGHT_MIX_STEP_UP" (roles' names separated by commas).</summary>
    public const string StepUpVariable = "IDRAK_WEIGHT_MIX_STEP_UP";

    /// <summary>The variable of <see cref="Ladder"/>: "IDRAK_WEIGHT_LADDER" (types' names, fewest bits first, separated by commas).</summary>
    public const string LadderVariable = "IDRAK_WEIGHT_LADDER";

    /// <summary>The variable of <see cref="ProbeSeconds"/>: "IDRAK_WEIGHT_PROBE_SECONDS" (0: the roles' types, no probe).</summary>
    public const string ProbeSecondsVariable = "IDRAK_WEIGHT_PROBE_SECONDS";

    /// <summary>The variable of <see cref="ProbeReference"/>: "IDRAK_WEIGHT_PROBE_REFERENCE" (a built-in type's name).</summary>
    public const string ProbeReferenceVariable = "IDRAK_WEIGHT_PROBE_REFERENCE";

    /// <summary>The variable of <see cref="ProbeTokens"/>: "IDRAK_WEIGHT_PROBE_TOKENS".</summary>
    public const string ProbeTokensVariable = "IDRAK_WEIGHT_PROBE_TOKENS";

    /// <summary>The variable of <see cref="ProbeBand"/>: "IDRAK_WEIGHT_PROBE_BAND".</summary>
    public const string ProbeBandVariable = "IDRAK_WEIGHT_PROBE_BAND";

    /// <summary>The variable of <see cref="ProbeTextFile"/>: "IDRAK_WEIGHT_PROBE_TEXT" (a text file's path).</summary>
    public const string ProbeTextVariable = "IDRAK_WEIGHT_PROBE_TEXT";

    /// <summary>A type of fewer bits a value than this is mixed by <see cref="Roles"/> and <see cref="Measured"/> (IDRAK_WEIGHT_MIX_BELOW_BITS; default 4).</summary>
    public static double RolesBelowBits => Environment.GetEnvironmentVariable(BelowBitsVariable) is { Length: > 0 } text
        ? double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double bits) && bits >= 0 ? bits
            : throw new ArgumentException($"{BelowBitsVariable} '{text}': a count of bits a value, 0 or more.")
        : 4;

    /// <summary>The token table's and the head's type under <see cref="Roles"/> (IDRAK_WEIGHT_MIX_TABLE; default q6_k).</summary>
    public static IElementType RolesTableType => Named(Environment.GetEnvironmentVariable(TableVariable) is { Length: > 0 } text ? text : "q6_k", TableVariable);

    /// <summary>The roles <see cref="Roles"/> writes one step up <see cref="Ladder"/> (IDRAK_WEIGHT_MIX_STEP_UP; default value, attention_output, down).</summary>
    public static IReadOnlyList<WeightRole> RolesStepUp => Environment.GetEnvironmentVariable(StepUpVariable) is { Length: > 0 } text
        ? [.. text.Split([',', ';', ' '], StringSplitOptions.RemoveEmptyEntries).Select(r => RoleNamed(r, StepUpVariable))]
        : [WeightRole.Value, WeightRole.AttentionOutput, WeightRole.Down];

    /// <summary>The types a step up walks, fewest bits first (IDRAK_WEIGHT_LADDER; default q2_k, q3_k, q4_k, q5_k, q6_k, q8_0).</summary>
    public static IReadOnlyList<IElementType> Ladder => [.. (Environment.GetEnvironmentVariable(LadderVariable) is { Length: > 0 } text ? text : "q2_k,q3_k,q4_k,q5_k,q6_k,q8_0")
        .Split([',', ';', ' '], StringSplitOptions.RemoveEmptyEntries).Select(t => Named(t, LadderVariable))];

    /// <summary>
    /// The seconds the measured plan's probe may take a load (IDRAK_WEIGHT_PROBE_SECONDS), or null where it is not set: a
    /// load's probe then takes at most <see cref="LoadProbeSeconds"/>, a conversion's measures every group. What a probe
    /// has not reached by then the next one resumes; 0 measures nothing (the roles' types).
    /// </summary>
    public static double? ProbeSeconds => Environment.GetEnvironmentVariable(ProbeSecondsVariable) is { Length: > 0 } text
        ? double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double seconds) && seconds >= 0 ? seconds
            : throw new ArgumentException($"{ProbeSecondsVariable} '{text}': a count of seconds, 0 or more.")
        : null;

    /// <summary>The seconds a load's probe takes at most when nothing bounds it otherwise: 900, a quarter of an hour (a conversion's measures every group).</summary>
    public const double LoadProbeSeconds = 900;

    /// <summary>
    /// The type the probe's model holds its matrices in while each group is measured (IDRAK_WEIGHT_PROBE_REFERENCE; default
    /// q8_0): a matrix stored in no more bits a value is held as stored.
    /// </summary>
    public static IElementType ProbeReference => Named(Environment.GetEnvironmentVariable(ProbeReferenceVariable) is { Length: > 0 } text ? text : "q8_0", ProbeReferenceVariable);

    /// <summary>The calibration text's tokens the probe scores (IDRAK_WEIGHT_PROBE_TOKENS; default 1024).</summary>
    public static int ProbeTokens => Count(ProbeTokensVariable, 1024, 2);

    /// <summary>The consecutive layers a role's matrices (a dense projection's, a mixture's experts') are measured together over (IDRAK_WEIGHT_PROBE_BAND; default 4).</summary>
    public static int ProbeBand => Count(ProbeBandVariable, 4, 1);

    /// <summary>The calibration text's file (IDRAK_WEIGHT_PROBE_TEXT), or null: the library's own (<see cref="CalibrationText"/>).</summary>
    public static string? ProbeTextFile => Environment.GetEnvironmentVariable(ProbeTextVariable) is { Length: > 0 } text ? text : null;

    /// <summary>
    /// The library's calibration text (<c>weight-calibration.en.txt</c>, shipped in the library): everyday English prose of
    /// no single field (letters, a report, explainers, a newsletter, notes, release notes, travel tips), ours to ship.
    /// </summary>
    public static string CalibrationText => s_calibration.Value;

    private static readonly Lazy<string> s_calibration = new(() =>
    {
        using var stream = typeof(WeightMixes).Assembly.GetManifestResourceStream("Idrak.weight-calibration.en.txt")
            ?? throw new InvalidOperationException("The library's calibration text (weight-calibration.en.txt) is missing from Idrak.");
        using var reader = new StreamReader(stream, System.Text.Encoding.UTF8);
        return reader.ReadToEnd().ReplaceLineEndings("\n");                // the same text whatever a checkout does to its line ends
    });

    /// <summary>The library's mixes, each with the settings read now: <see cref="Pure"/>, <see cref="Roles"/>, <see cref="Measured"/>.</summary>
    public static IReadOnlyList<IWeightMix> BuiltIns
    {
        get
        {
            var roles = new RoleMix(RolesBelowBits, RolesTableType, RolesStepUp, Ladder);
            return [new PureMix(), roles, new MeasuredMix(roles)];
        }
    }

    /// <summary>The mix <paramref name="name"/> names: among <paramref name="provided"/> (what plug-ins provide) first, else <see cref="BuiltIns"/> (case ignored).</summary>
    /// <exception cref="NotSupportedException">No mix has that name: the message names those there are.</exception>
    public static IWeightMix Of(string name, IEnumerable<object>? provided = null) =>
        Idrak.Abstraction.Generation.LinearForms.Of(name, provided, BuiltIns, m => m.Name, "weight mix");

    /// <summary>The mix a load takes when its options give none: IDRAK_WEIGHT_MIX's (default measured), with IDRAK_WEIGHT_TYPES' types over it.</summary>
    public static IWeightMix Default
    {
        get
        {
            var mix = Of(Environment.GetEnvironmentVariable(MixVariable) is { Length: > 0 } text ? text : Measured);
            return Environment.GetEnvironmentVariable(TypesVariable) is { Length: > 0 } types ? WithTypes(mix, ParseTypes(types, TypesVariable)) : mix;
        }
    }

    /// <summary><paramref name="inner"/> with the caller's <paramref name="types"/> over it (a matrix's name, else its role, else the mix's own choice).</summary>
    public static IWeightMix WithTypes(IWeightMix inner, IReadOnlyList<(string Key, IElementType Type)> types)
    {
        ArgumentNullException.ThrowIfNull(inner);
        ArgumentNullException.ThrowIfNull(types);
        return types.Count == 0 ? inner : new OverrideMix(inner, types);
    }

    /// <summary>
    /// The caller's types of <paramref name="text"/> (<c>KEY=TYPE</c> entries separated by <c>;</c> or <c>,</c>; a key a
    /// role's name or a matrix's name in the description); <paramref name="where"/> names the setting in an error.
    /// </summary>
    public static IReadOnlyList<(string Key, IElementType Type)> ParseTypes(string text, string where)
    {
        ArgumentNullException.ThrowIfNull(text);
        var types = new List<(string, IElementType)>();
        foreach (string entry in text.Split([';', ','], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int at = entry.IndexOf('=', StringComparison.Ordinal);
            if (at <= 0 || at == entry.Length - 1)
            {
                throw new ArgumentException($"{where} '{entry}': give KEY=TYPE, a key a role ({string.Join(", ", Enum.GetValues<WeightRole>().Select(RoleName))}) or a matrix's name (layers.3.mlp.down).");
            }

            string key = entry[..at].Trim();
            types.Add((key.EndsWith(".weight", StringComparison.Ordinal) ? key[..^".weight".Length] : key, Named(entry[(at + 1)..].Trim(), where)));
        }

        return types;
    }

    /// <summary>A role's name in the settings (<c>attention_output</c> for <see cref="WeightRole.AttentionOutput"/>).</summary>
    public static string RoleName(WeightRole role) => role == WeightRole.AttentionOutput ? "attention_output" : role.ToString().ToLowerInvariant();

    // A count a setting gives (at least `least`), else `fallback`; refused naming the setting.
    private static int Count(string variable, int fallback, int least) => Environment.GetEnvironmentVariable(variable) is { Length: > 0 } text
        ? int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out int count) && count >= least ? count
            : throw new ArgumentException($"{variable} '{text}': a whole number, {least} or more.")
        : fallback;

    // The role a setting names (its name in any case), refused naming the setting.
    private static WeightRole RoleNamed(string text, string where)
    {
        foreach (var role in Enum.GetValues<WeightRole>())
        {
            if (RoleName(role).Equals(text.Trim(), StringComparison.OrdinalIgnoreCase))
            {
                return role;
            }
        }

        throw new ArgumentException($"{where} '{text}': no weight role has that name ({string.Join(", ", Enum.GetValues<WeightRole>().Select(RoleName))}).");
    }

    // The built-in type a setting names (its own name in any case), refused naming the setting.
    internal static IElementType Named(string text, string where)
    {
        foreach (var type in BuiltInTypes.All.Types)
        {
            if (type.Name.Equals(text.Trim(), StringComparison.OrdinalIgnoreCase))
            {
                return type;
            }
        }

        throw new ArgumentException($"{where} '{text}': no built-in type has that name.");
    }

    // A type's bits a value (its bytes for a block of its values).
    internal static double BitsOf(IElementType type)
    {
        long n = Math.Max(1, type.Description.UnitValues);
        return 8.0 * type.ByteCount(n) / n;
    }

    /// <summary>Every matrix the type asked.</summary>
    public sealed class PureMix : IWeightMix
    {
        /// <inheritdoc />
        public string Name => Pure;

        /// <inheritdoc />
        public string Key => Pure;

        /// <inheritdoc />
        public IElementType? TypeOf(WeightMatrix matrix, IElementType requested) => null;
    }

    /// <summary>
    /// The types by role, for a type asked of fewer bits a value than <paramref name="belowBits"/>: the token table and the
    /// head as <paramref name="tableType"/> (never fewer bits than asked), the roles of <paramref name="stepUp"/> the type
    /// after the one asked on <paramref name="ladder"/> (the one asked where it is not on the ladder, or is its last); every
    /// other matrix, and every matrix of a wider type asked, the type asked.
    /// </summary>
    public sealed class RoleMix(double belowBits, IElementType tableType, IReadOnlyList<WeightRole> stepUp, IReadOnlyList<IElementType> ladder) : IWeightMix
    {
        /// <summary>A type asked of fewer bits a value than this is mixed.</summary>
        public double BelowBits => belowBits;

        /// <summary>The token table's and the head's type.</summary>
        public IElementType TableType => tableType;

        /// <summary>The roles written one step up <see cref="Ladder"/>.</summary>
        public IReadOnlyList<WeightRole> StepUp => stepUp;

        /// <summary>The types a step up walks, fewest bits first.</summary>
        public IReadOnlyList<IElementType> Ladder => ladder;

        /// <inheritdoc />
        public string Name => Roles;

        /// <inheritdoc />
        public string Key => string.Create(CultureInfo.InvariantCulture,
            $"{Roles}(below {belowBits}, table {tableType.Name}, up {string.Join("+", stepUp.Select(RoleName))}, ladder {string.Join("+", ladder.Select(t => t.Name))})");

        /// <inheritdoc />
        public IElementType? TypeOf(WeightMatrix matrix, IElementType requested)
        {
            ArgumentNullException.ThrowIfNull(matrix);
            ArgumentNullException.ThrowIfNull(requested);
            if (BitsOf(requested) >= belowBits)
            {
                return null;
            }

            if (matrix.Role is WeightRole.Table or WeightRole.Head)
            {
                return BitsOf(tableType) > BitsOf(requested) ? tableType : null;
            }

            if (!stepUp.Contains(matrix.Role))
            {
                return null;
            }

            int at = -1;
            for (int i = 0; i < ladder.Count; i++)
            {
                if (ladder[i].Description == requested.Description)
                {
                    at = i;
                    break;
                }
            }

            return at >= 0 && at + 1 < ladder.Count ? ladder[at + 1] : null;
        }
    }

    /// <summary>
    /// The plan measured on the model itself, for a type asked of fewer bits a value than the roles' (<see cref="Roles"/>'s
    /// <see cref="RoleMix.BelowBits"/>; a wider type: every matrix the type asked). A load asked for such a type first
    /// measures, on a model holding every matrix as <see cref="Reference"/> (or as stored where that takes no more bits a
    /// value), how much each group of matrices raises the loss of a calibration text (<see cref="Text"/>, else
    /// <see cref="ProbeTextFile"/>, else <see cref="CalibrationText"/>; its first <see cref="Tokens"/> tokens) when written
    /// alone as each type of the roles' ladder from the one asked up to below its reference's bits. A group is one role's
    /// matrices over <see cref="Band"/> consecutive layers (a dense projection's, or the experts' of a mixture), the token
    /// table, an untied head. From every group at the type asked, the steps that take the most loss away a byte are then
    /// taken while the groups' bytes stay within what the roles' types give them, so the model is never larger than the
    /// roles' mix makes it; a group no probed type fits keeps the roles' types.
    /// <para>
    /// The plan is applied only once every group is measured. The measurements are kept in the cache folder's
    /// <c>weight-plans</c> as they are made, keyed by the source's identity, the type asked, the calibration text's hash,
    /// the probe's settings and its code (and the encoder's): a probe that stops at its time (<see cref="Seconds"/>) leaves
    /// the load the roles' types, and the next load or conversion of the same source as the same type resumes where it
    /// stopped; once complete, every later one reads the plan. So a measured plan never stands on part of its
    /// measurements. The probe runs on <see cref="Device"/>, else the load's device (a conversion's: the default device,
    /// as a load picks it), and shows its progress on <see cref="Progress"/>, else a reporter of its own (IDRAK_PROGRESS).
    /// A load that does not plan (a deferred one) takes the roles' types.
    /// </para>
    /// </summary>
    /// <param name="roles">The roles' mix: the plan's base and fallback, its bytes the plan's bound.</param>
    public sealed class MeasuredMix(RoleMix roles) : IWeightMix, IPlannedMix
    {
        /// <summary>The roles' mix: the plan's base and fallback, its bytes the plan's bound.</summary>
        public RoleMix Roles { get; } = roles ?? throw new ArgumentNullException(nameof(roles));

        /// <summary>
        /// The seconds the probe may take, its model's load included (default <see cref="ProbeSeconds"/>); null: at most
        /// <see cref="LoadProbeSeconds"/> a load, every group a conversion; 0 measures nothing. The next probe resumes.
        /// </summary>
        public double? Seconds { get; init; } = ProbeSeconds;

        /// <summary>The type the probe's model holds its matrices in (default <see cref="ProbeReference"/>); a matrix stored in no more bits a value is held as stored.</summary>
        public IElementType Reference { get; init; } = ProbeReference;

        /// <summary>The calibration text's tokens scored (default <see cref="ProbeTokens"/>).</summary>
        public int Tokens { get; init; } = ProbeTokens;

        /// <summary>The consecutive layers a role's matrices (a dense projection's, a mixture's experts') are measured together over (default <see cref="ProbeBand"/>).</summary>
        public int Band { get; init; } = ProbeBand;

        /// <summary>The calibration text itself; null: <see cref="ProbeTextFile"/>'s, else <see cref="CalibrationText"/>.</summary>
        public string? Text { get; init; }

        /// <summary>The device the probe runs on; null: the load's (a conversion's: <see cref="Idrak.Abstraction.Device.Default"/>).</summary>
        public Idrak.Abstraction.Device? Device { get; init; }

        /// <summary>Where the probe shows its progress; null: a reporter of its own (<see cref="Idrak.Abstraction.Diagnostics.ProgressReporters.Start"/>).</summary>
        public Idrak.Abstraction.Diagnostics.IProgressReporter? Progress { get; init; }

        /// <inheritdoc />
        public string Name => Measured;

        /// <inheritdoc />
        public string Key => $"{Measured}(not planned: {Roles.Key})";

        /// <inheritdoc />
        public IElementType? TypeOf(WeightMatrix matrix, IElementType requested) => Roles.TypeOf(matrix, requested);

        IWeightMix IPlannedMix.Planned(Func<MeasuredMix, IWeightMix> plan) => plan(this);
    }

    // A mix a load plans before it reads a weight (the measured mix, or the caller's types over one): `plan` makes the
    // measured mix's plan.
    internal interface IPlannedMix
    {
        IWeightMix Planned(Func<MeasuredMix, IWeightMix> plan);
    }

    // A measured plan: its groups' types over the roles' mix (the probe's groups as matrices' names, an expert group's with
    // a * for the expert), its key the plan's hash.
    internal sealed class PlannedMix(RoleMix roles, IReadOnlyList<(string Key, IElementType Type)> plan, string summary) : IWeightMix
    {
        private readonly IWeightMix _over = WithTypes(roles, plan);

        public string Name => Measured;

        public string Key { get; } = $"{Measured}(plan {Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(Text(plan))))[..16]}, {roles.Key})";

        // What the probe found and what it left to the roles' types, for the load's notes.
        public string Summary => summary;

        public IReadOnlyList<(string Key, IElementType Type)> Plan => plan;

        public IElementType? TypeOf(WeightMatrix matrix, IElementType requested) => _over.TypeOf(matrix, requested);

        // The plan as IDRAK_WEIGHT_TYPES writes it.
        internal static string Text(IReadOnlyList<(string Key, IElementType Type)> plan) => string.Join(";", plan.Select(p => $"{p.Key}={p.Type.Name}"));
    }

    // The probe's reference: a matrix stored in no more bits a value than the type asked kept as stored, any other the type.
    internal sealed class AtMostMix : IWeightMix
    {
        public string Name => "as stored, at most the reference";

        public string Key => Name;

        public IElementType? TypeOf(WeightMatrix matrix, IElementType requested) =>
            matrix.Stored is { } stored && BitsOf(stored) <= BitsOf(requested) ? stored : null;
    }

    // The caller's types over a mix: a matrix's own name first (a pattern's * any one part), then its role's, then the
    // mix's choice. The patterns' parts are split once.
    private sealed class OverrideMix : IWeightMix, IPlannedMix
    {
        private readonly IWeightMix _inner;
        private readonly IReadOnlyList<(string Key, IElementType Type)> _types;
        private readonly (string[] Parts, IElementType Type)[] _patterns;

        public OverrideMix(IWeightMix inner, IReadOnlyList<(string Key, IElementType Type)> types)
        {
            (_inner, _types) = (inner, types);
            _patterns = [.. types.Where(t => t.Key.Contains('*', StringComparison.Ordinal)).Select(t => (t.Key.Split('.'), t.Type))];
        }

        public string Name => $"{_inner.Name} with {_types.Count} type(s) given";

        public string Key => $"{_inner.Key}; {PlannedMix.Text(_types)}";

        public IElementType? TypeOf(WeightMatrix matrix, IElementType requested)
        {
            foreach (var (key, type) in _types)
            {
                if (key == matrix.Name)
                {
                    return type;
                }
            }

            if (_patterns.Length > 0)
            {
                var parts = matrix.Name.Split('.');
                foreach (var (pattern, type) in _patterns)
                {
                    if (Matches(pattern, parts))
                    {
                        return type;
                    }
                }
            }

            string role = RoleName(matrix.Role);
            foreach (var (key, type) in _types)
            {
                if (key.Equals(role, StringComparison.OrdinalIgnoreCase))
                {
                    return type;
                }
            }

            return _inner.TypeOf(matrix, requested);
        }

        // The caller's types stay over the planned mix.
        IWeightMix IPlannedMix.Planned(Func<MeasuredMix, IWeightMix> plan) =>
            _inner is IPlannedMix planned ? new OverrideMix(planned.Planned(plan), _types) : this;

        // Whether a name's parts are the pattern's, a * any one part.
        private static bool Matches(string[] pattern, string[] name)
        {
            if (pattern.Length != name.Length)
            {
                return false;
            }

            for (int i = 0; i < pattern.Length; i++)
            {
                if (pattern[i] != "*" && pattern[i] != name[i])
                {
                    return false;
                }
            }

            return true;
        }
    }
}
