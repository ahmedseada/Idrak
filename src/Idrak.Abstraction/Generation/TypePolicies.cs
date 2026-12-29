// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.IO.Enumeration;
using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// What a type policy is asked about (<see cref="ITypePolicy"/>): one thing a model keeps in memory, before it is made.
/// </summary>
/// <param name="Name">Its name: a weight's as the build names it ("layers.3.attn.q", "layers.3.mlp.experts.7.up", "embed", "head").</param>
/// <param name="Role">What it is for (<see cref="TypeRoles"/>: "attention", "mlp", "experts", "memory", "embed", "head", or an app's own).</param>
/// <param name="Shape">Its shape as used, [inputs, outputs] for a layer's weights and [ids, width] for a table.</param>
/// <param name="Device">Where it is made.</param>
/// <param name="Type">The format the build would keep it in with no policy, or null for float32 (or, for weights a file stores in a format of their own, that format).</param>
public sealed record StoredUse(string Name, string Role, IReadOnlyList<int> Shape, Device Device, string? Type);

/// <summary>The roles a decoder's build gives its weights (<see cref="StoredUse.Role"/>).</summary>
public static class TypeRoles
{
    /// <summary>The attention projections, and those of what a layer has in the place of attention (<see cref="DecoderSpec.SequenceMixer"/>): "attention".</summary>
    public const string Attention = "attention";

    /// <summary>The feed-forward projections (a shared expert's too): "mlp".</summary>
    public const string FeedForward = "mlp";

    /// <summary>A mixture of experts' experts: "experts".</summary>
    public const string Experts = "experts";

    /// <summary>The token table: "embed".</summary>
    public const string Embedding = "embed";

    /// <summary>The output head: "head". One tied to the token table is stored as the table is when only "embed" is named.</summary>
    public const string Head = "head";

    /// <summary>A layer's memory of the tokens themselves (<see cref="DecoderSpec.TokenMemory"/>), its table read by rows with it: "memory".</summary>
    public const string Memory = "memory";

    /// <summary>The role of the weight a decoder's build names <paramref name="name"/> ("layers.3.mlp.experts.7.up": "experts").</summary>
    public static string Of(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        return name.Contains(".experts.", StringComparison.Ordinal) ? Experts : name.Contains(".memory.", StringComparison.Ordinal) ? Memory
            : name.Contains(".attn", StringComparison.Ordinal) || name.Contains(".mixer.", StringComparison.Ordinal) ? Attention
            : name.StartsWith(Embedding, StringComparison.Ordinal) ? Embedding : name.StartsWith(Head, StringComparison.Ordinal) ? Head : FeedForward;
    }

    /// <summary>
    /// The role the name of a checkpoint's tensor tells, whatever family wrote it: a part of the name between its dots that ends
    /// in "experts", "embed", "embedding" or "embeddings" (or begins with "embed_"), "attn" or "attention", or "head". The last
    /// such part decides; any other name is "mlp". A rule by the tensor's own name says it exactly.
    /// </summary>
    public static string OfStored(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        string role = FeedForward;
        foreach (var part in name.AsSpan().Split('.'))
        {
            var word = name.AsSpan()[part];
            role = word.EndsWith("experts", StringComparison.Ordinal) ? Experts
                : word.StartsWith("embed_", StringComparison.Ordinal) || word.EndsWith("embed", StringComparison.Ordinal) || word.EndsWith("embedding", StringComparison.Ordinal)
                    || word.EndsWith("embeddings", StringComparison.Ordinal) ? Embedding
                : word.EndsWith("attn", StringComparison.Ordinal) || word.EndsWith("attention", StringComparison.Ordinal) ? Attention
                : word.EndsWith("head", StringComparison.Ordinal) ? Head : role;
        }

        return role;
    }
}

/// <summary>
/// Picks the type each thing a model keeps is stored in, per layer and per role, over the build's one format: a rule
/// text (<see cref="TypeRules"/>) or an app's own, registered in <see cref="TypePolicies"/> or given in the options.
/// </summary>
public interface ITypePolicy : IKind
{
    /// <summary>
    /// The format <paramref name="use"/> is stored in: a registered packed format or any element type by name
    /// (<see cref="PackedWeightFormats.Get"/>), "float32" for plain float weights, or null to leave it as the build would.
    /// </summary>
    string? TypeFor(StoredUse use);
}

/// <summary>
/// A type policy written as rules: "experts=int4_x32; embed=fp8; layers.0.*=float32; *.attn.q=float16". Each rule names a role
/// (<see cref="TypeRoles"/>) or a weight's name (with * and ?) and the type; the last rule that matches decides, so general
/// rules go first. A text with no "=" is one type for everything.
/// </summary>
public sealed class TypeRules : ITypePolicy
{
    private readonly (string Pattern, string Type)[] _rules;

    private TypeRules(string text, (string, string)[] rules) => (Text, _rules) = (text, rules);

    /// <summary>The rules' text.</summary>
    public string Text { get; }

    /// <inheritdoc />
    public string Name => "rules";

    /// <inheritdoc />
    public string Summary => Text;

    /// <summary>The rules in <paramref name="text"/> (separated by ; or ,), each type looked up now, so a name nobody registered fails before anything is read.</summary>
    /// <param name="text">The rules.</param>
    /// <param name="source">Where the text came from, as a refusal names it ("--weight-types").</param>
    /// <exception cref="ArgumentException">A rule is not "role or name = type".</exception>
    /// <exception cref="NotSupportedException">A type is not registered, or cannot be read or written (the message says what it lacks).</exception>
    public static TypeRules Parse(string text, string source = "the type rules")
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var rules = new List<(string, string)>();
        foreach (var part in text.Split([';', ','], StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries))
        {
            int equals = part.IndexOf('=', StringComparison.Ordinal);
            string pattern = equals < 0 ? "*" : part[..equals].Trim(), type = part[(equals + 1)..].Trim();
            if (pattern.Length == 0 || type.Length == 0)
            {
                throw new ArgumentException($"{source} '{text}': '{part}' is not a rule; write role=type or name=type (experts=int4; layers.0.*=float32), the last that matches decides.", nameof(text));
            }

            if (!IsFloat32(type))
            {
                try
                {
                    _ = PackedWeightFormats.Get(type);
                }
                catch (NotRegisteredException e)
                {
                    throw new NotRegisteredException(e.Registry, e.Name, PackedWeightFormats.Names, $"{source} '{text}': {e.Message}");
                }
                catch (NotSupportedException e)
                {
                    throw new NotSupportedException($"{source} '{text}': {e.Message}", e);
                }
            }

            rules.Add((pattern, type));
        }

        return rules.Count > 0 ? new TypeRules(text.Trim(), [.. rules]) : throw new ArgumentException($"{source} '{text}' has no rule.", nameof(text));
    }

    /// <inheritdoc />
    public string? TypeFor(StoredUse use)
    {
        ArgumentNullException.ThrowIfNull(use);
        for (int i = _rules.Length - 1; i >= 0; i--)
        {
            if (_rules[i].Pattern.Equals(use.Role, StringComparison.OrdinalIgnoreCase) || FileSystemName.MatchesSimpleExpression(_rules[i].Pattern, use.Name))
            {
                return _rules[i].Type;
            }
        }

        return null;
    }

    /// <summary>Whether <paramref name="type"/> names plain float32 (weights that are not packed).</summary>
    public static bool IsFloat32(string type) => ReferenceEquals(ElementTypes.Find(type), ElementType.Float32);

    /// <summary>The rules' text.</summary>
    public override string ToString() => Text;
}

/// <summary>
/// The type policies by name: what picks a type per layer and per role when one format for the whole model is not enough
/// (<see cref="ITypePolicy"/>). The library registers none, so every build keeps its one format; an app registers its own
/// (<see cref="Register"/>) and names it where a build takes a policy (the load's option, <see cref="EnvironmentVariable"/>), or
/// writes rules there instead (<see cref="TypeRules"/>).
/// </summary>
public static class TypePolicies
{
    /// <summary>The variable giving a policy's name or rules when an option does not: "IDRAK_WEIGHT_TYPES".</summary>
    public const string EnvironmentVariable = "IDRAK_WEIGHT_TYPES";

    private static readonly KindTable<ITypePolicy> Table = new(nameof(TypePolicies), "Type policy", "add it with TypePolicies.Register", comparer: StringComparer.OrdinalIgnoreCase,
        unguarded: "a policy decides how a model's weights are stored: falling back to another would store them otherwise than asked");

    /// <summary>Registers <paramref name="policy"/> under its <see cref="IKind.Name"/> (names ignore case).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(ITypePolicy policy) => Table.Register(policy, System.Reflection.Assembly.GetCallingAssembly());

    /// <summary>Removes the policy <paramref name="name"/>; false when none is registered.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names.</summary>
    public static IReadOnlyCollection<string> Names => Table.Names;

    /// <summary>Who registered the policy <paramref name="name"/>; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>
    /// The policy <paramref name="value"/> gives: a registered one's name, rules ("experts=int4; embed=fp8"), or one type for
    /// everything.
    /// </summary>
    /// <param name="value">The name or the rules.</param>
    /// <param name="source">Where it came from, as a refusal names it.</param>
    /// <exception cref="ArgumentException">A rule is not written as one.</exception>
    /// <exception cref="NotSupportedException">No policy, format or type of a name given is registered, or a type cannot be read or written.</exception>
    public static ITypePolicy Get(string value, string source = "the type policy")
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(value);
        return Table.Find(value.Trim()) ?? TypeRules.Parse(value, source);
    }

    /// <summary>The policy <see cref="EnvironmentVariable"/> gives, or null when it is not set.</summary>
    public static ITypePolicy? Default =>
        Environment.GetEnvironmentVariable(EnvironmentVariable) is { } value && !string.IsNullOrWhiteSpace(value) ? Get(value, EnvironmentVariable) : null;
}
