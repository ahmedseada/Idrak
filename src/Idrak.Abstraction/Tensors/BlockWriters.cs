// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.CompilerServices;

namespace Idrak.Abstraction;

/// <summary>
/// A method on the CPU that stores values in element types: it finds the bytes whose values come back nearest to the ones
/// given. A type may hold one of its own (<see cref="ElementType.Writer"/>); a general one, which works out what to do from
/// what a type says of itself (its block and its <see cref="ElementType.Decoder"/>) and so writes types it has never seen, is
/// registered by name in <see cref="BlockWriters"/>. <see cref="BlockWriter"/> makes one from a lambda.
/// </summary>
/// <remarks>
/// Each block's bytes follow from that block's values and weights alone, never from the blocks written with it: a save writes a
/// matrix by pieces, on every core, and the pieces must be the bytes of the whole. Called from several threads at once.
/// </remarks>
public interface IBlockWriter : IKind
{
    /// <summary>
    /// Whether it can write <paramref name="type"/>, by what the type says of itself: its name says nothing, as an app may
    /// register another type over it. The answer is kept for each type.
    /// </summary>
    bool Writes(ElementType type);

    /// <summary>Stores <paramref name="values"/> in <paramref name="type"/>.</summary>
    /// <param name="type">The type written: one it <see cref="Writes"/>.</param>
    /// <param name="values">The values, whole blocks. Any float: a NaN or an infinity must not spoil the values beside it.</param>
    /// <param name="weights">How much each value's error counts (none negative), as many as the values; empty when nothing is known of them.</param>
    /// <param name="effort">How hard to search: 0 for the first guess, 1 for the method's own steps, more for finer ones.</param>
    /// <param name="destination">The blocks' bytes: every one is written.</param>
    void Write(ElementType type, ReadOnlySpan<float> values, ReadOnlySpan<float> weights, int effort, Span<byte> destination);

    /// <summary>
    /// Why it cannot write <paramref name="type"/>, as the end of a sentence about the type ("its offset is ..."): what a refusal
    /// tells the user. Null for a type it <see cref="Writes"/>, or when it does not say.
    /// </summary>
    string? Refusal(ElementType type) => null;

    /// <summary>
    /// The program that writes the same bytes for <paramref name="type"/> on devices, without weights at
    /// <paramref name="effort"/>, so a device writes its caches there. Null (the default) when it has none: the CPU then writes
    /// the type for every device, counted and named.
    /// </summary>
    BlockProgram? Program(ElementType type, int effort) => null;
}

/// <summary>What a <see cref="BlockWriter"/> does: <see cref="IBlockWriter.Write"/>'s arguments.</summary>
/// <param name="type">The type written.</param>
/// <param name="values">The values, whole blocks.</param>
/// <param name="weights">How much each value's error counts, or empty.</param>
/// <param name="effort">How hard to search.</param>
/// <param name="destination">The blocks' bytes.</param>
public delegate void BlockWrite(ElementType type, ReadOnlySpan<float> values, ReadOnlySpan<float> weights, int effort, Span<byte> destination);

/// <summary>A method that stores values, from a delegate (<see cref="IBlockWriter"/>).</summary>
/// <param name="name">Its name: what <see cref="BlockWriters.Choice"/> calls it once registered, and what a report says wrote a type.</param>
/// <param name="summary">One line for listings.</param>
/// <param name="write">How it writes.</param>
/// <param name="writes">Which types it can write; every type when null.</param>
public sealed class BlockWriter(string name, string summary, BlockWrite write, Func<ElementType, bool>? writes = null) : IBlockWriter
{
    private readonly BlockWrite _write = write ?? throw new ArgumentNullException(nameof(write));

    /// <inheritdoc />
    public string Name => name;

    /// <inheritdoc />
    public string Summary => summary;

    /// <inheritdoc />
    public bool Writes(ElementType type) => writes?.Invoke(type) ?? true;

    /// <inheritdoc />
    public void Write(ElementType type, ReadOnlySpan<float> values, ReadOnlySpan<float> weights, int effort, Span<byte> destination) =>
        _write(type, values, weights, effort, destination);

    /// <summary>Its name.</summary>
    public override string ToString() => name;
}

/// <summary>
/// The general methods of storing values in element types (<see cref="IBlockWriter"/>), by name. How a type is written is the
/// type's own to say (<see cref="ElementType.Encoder"/>, <see cref="ElementType.Writer"/>, <see cref="ElementType.FromFloat32"/>);
/// one that says nothing is written by the method registered as <see cref="Generic"/> (the library's is a
/// <see cref="GeneralBlockWriter"/>), so models are saved, merged and converted in it and caches kept in it with nothing more to
/// declare. Before both comes what the user chose by name: <see cref="Choice"/> (IDRAK_BLOCK_WRITERS).
/// <para>
/// How hard a method searches follows from what a write is for. Weights stored to stay (saved, merged, converted, packed at
/// load) are written once and read for long: <see cref="Effort"/>. Caches, activations and optimizer state are written at every
/// step: <see cref="StepEffort"/>.
/// </para>
/// </summary>
public static class BlockWriters
{
    /// <summary>The variable naming the methods types are written with: "IDRAK_BLOCK_WRITERS" (<see cref="Choice"/>).</summary>
    public const string EnvironmentVariable = "IDRAK_BLOCK_WRITERS";

    /// <summary>The variable saying how hard the methods search for what is stored to stay: "IDRAK_BLOCK_EFFORT" (<see cref="Effort"/>).</summary>
    public const string EffortVariable = "IDRAK_BLOCK_EFFORT";

    /// <summary>The variable saying how hard they search for what is written at every step: "IDRAK_BLOCK_STEP_EFFORT" (<see cref="StepEffort"/>).</summary>
    public const string StepEffortVariable = "IDRAK_BLOCK_STEP_EFFORT";

    /// <summary>The variable bounding the programs devices write with: "IDRAK_BLOCK_PROGRAM_SIZE" (<see cref="ProgramSize"/>).</summary>
    public const string ProgramSizeVariable = "IDRAK_BLOCK_PROGRAM_SIZE";

    /// <summary>The name of the method that writes every type with no writing of its own: "generic".</summary>
    public const string Generic = "generic";

    /// <summary>The name that stands for no method in a choice: a type is then stored as it says itself, or not at all.</summary>
    public const string None = "none";

    private static readonly KindTable<IBlockWriter> Table = new(nameof(BlockWriters), "Block writer", "add it with BlockWriters.Register", comparer: StringComparer.OrdinalIgnoreCase,
        unguarded: "a method decides which bytes a weight is stored as: another would store others than asked");

    static BlockWriters() => Table.RegisterDefault(new GeneralBlockWriter());

    /// <summary>
    /// Registers <paramref name="writer"/> under its <see cref="IKind.Name"/> (names ignore case): one named
    /// <see cref="Generic"/> writes every type that does not say how it is written, any other is there to be chosen.
    /// </summary>
    /// <exception cref="ArgumentException">Its name is <see cref="None"/>, or holds a sign choices are written with.</exception>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IBlockWriter writer)
    {
        ArgumentNullException.ThrowIfNull(writer);
        if (None.Equals(writer.Name, StringComparison.OrdinalIgnoreCase) || writer.Name?.AsSpan().ContainsAny(';', '=') == true)
        {
            throw new ArgumentException($"A block writer cannot be named '{writer.Name}': '{None}' stands for no method, and ';' and '=' part the rules of {EnvironmentVariable}.", nameof(writer));
        }

        Table.Register(writer, System.Reflection.Assembly.GetCallingAssembly());
        Rules.Changed();
    }

    /// <summary>Removes the app's method <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name)
    {
        bool removed = Table.Unregister(name);
        Rules.Changed();
        return removed;
    }

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyList<string> Names => Table.Names;

    /// <summary>The method registered as <paramref name="name"/>.</summary>
    /// <exception cref="NotRegisteredException">None is.</exception>
    public static IBlockWriter Get(string name) => Table.Get(name);

    /// <summary>Who registered the method <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>Each registered method as "name: summary", one per line.</summary>
    public static string Describe() => Table.Describe();

    /// <summary>
    /// The method that writes <paramref name="type"/> now: the one chosen by name (<see cref="Choice"/>), else the type's own
    /// (<see cref="ElementType.Writer"/>), else the one registered as <see cref="Generic"/>. Null when the type's own program or
    /// conversion writes it, or nothing does (<see cref="ElementType.FromFloat32"/> is then null too).
    /// </summary>
    /// <param name="type">The type.</param>
    /// <param name="effort">How hard is searched, which a type with a quick form of its own goes by (<see cref="ElementType.QuickWriting"/>); <see cref="Effort"/> when null.</param>
    /// <exception cref="NotRegisteredException">The method chosen for it is not registered.</exception>
    /// <exception cref="NotSupportedException">The method chosen for this type by its name does not write it.</exception>
    public static IBlockWriter? For(ElementType type, int? effort = null)
    {
        ArgumentNullException.ThrowIfNull(type);
        ArgumentOutOfRangeException.ThrowIfNegative(effort ?? 0, nameof(effort));
        return type.WrittenBy(effort ?? Effort);
    }

    /// <summary>
    /// Why no values can be stored in <paramref name="type"/> now, as a sentence for a refusal ("it has no ..., and the 'generic'
    /// method cannot write it: ..."), or null when something writes it.
    /// </summary>
    public static string? Refusal(ElementType type)
    {
        ArgumentNullException.ThrowIfNull(type);
        if (type.FromFloat32 is not null)
        {
            return null;
        }

        const string Own = $"it has no {nameof(ElementType.Encoder)}, {nameof(ElementType.Writer)} or {nameof(ElementType.FromFloat32)}";
        return Rules.Now is { Text: { } text } rules && None.Equals(rules.For(type.Name) ?? rules.Every, StringComparison.OrdinalIgnoreCase)
            ? $"{Own}, and {nameof(BlockWriters)}.{nameof(Choice)} ({EnvironmentVariable}) is \"{text}\", which has no method write it."
            : Table.Find(Generic) is not { } generic ? $"{Own}, and no method is registered as '{Generic}' ({nameof(BlockWriters)})."
            : $"{Own}, and the '{generic.Name}' method cannot write it: {(generic.Refusal(type) ?? "it does not say why").TrimEnd('.')}.";
    }

    /// <summary>
    /// The methods chosen, or null to leave each type to itself: a method's name for every type it writes ("mine"), or for one
    /// type ("q4_k=mine"), several parted by semicolons. The method chosen comes before the type's own writing, on every device:
    /// one that makes no program for devices (<see cref="IBlockWriter.Program"/>) writes the type on the CPU for them all. A plain
    /// integer type's name stands for its scaled forms too
    /// ("int4=mine" for int4_x32: <see cref="ScaledTypes"/>). A choice for every type leaves the types that hold whole numbers or
    /// every float32 to themselves, as there is nothing to choose in storing one. "none" is no method: the type is stored as it
    /// says itself, or not at all. IDRAK_BLOCK_WRITERS unless set.
    /// </summary>
    /// <exception cref="ArgumentException">A rule is not written as one.</exception>
    /// <exception cref="NotRegisteredException">No method of a name given is registered.</exception>
    public static string? Choice
    {
        get => Rules.Now.Text;
        set
        {
            var rules = Rules.Parse(value, nameof(Choice));
            foreach (string name in rules.Methods)
            {
                _ = Table.Get(name);
            }

            Rules.Set(rules);
        }
    }

    /// <summary>
    /// How hard a method searches for the bytes of what is stored to stay (weights saved, merged, converted or packed at load), and
    /// wherever a call does not say: 0 for its first guess (the fastest), 1 for the method's own steps (the default), more for finer
    /// ones. IDRAK_BLOCK_EFFORT unless set.
    /// </summary>
    /// <exception cref="ArgumentException">The variable is not a whole number of 0 or more.</exception>
    public static int Effort
    {
        get => s_effort is >= 0 and int effort ? effort : s_effort = Whole(EffortVariable, 1, EffortMeaning);
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegative(value);
            s_effort = value;
        }
    }

    /// <summary>
    /// How hard a method searches for the bytes of what is written at every step: caches, activations, gradient codes and optimizer
    /// state. 0 (the default) for its first guess, which a device can run too (<see cref="IBlockWriter.Program"/>). A finer search
    /// makes a longer program: past <see cref="ProgramSize"/> the CPU writes the type for the device.
    /// IDRAK_BLOCK_STEP_EFFORT unless set.
    /// </summary>
    /// <exception cref="ArgumentException">The variable is not a whole number of 0 or more.</exception>
    public static int StepEffort
    {
        get => s_stepEffort is >= 0 and int effort ? effort : s_stepEffort = Whole(StepEffortVariable, 0, EffortMeaning);
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegative(value);
            s_stepEffort = value;
        }
    }

    /// <summary>
    /// The instructions a program made to write a type on devices may have (<see cref="IBlockWriter.Program"/>): a longer one is
    /// not made, and the CPU writes the type for the device, counted and named. 16384 by default, which every type takes whose
    /// values are not looked up several at a time; 0 for no such program. IDRAK_BLOCK_PROGRAM_SIZE unless set.
    /// </summary>
    /// <exception cref="ArgumentException">The variable is not a whole number of 0 or more.</exception>
    public static int ProgramSize
    {
        get => s_programSize is >= 0 and int size ? size : s_programSize = Whole(ProgramSizeVariable, 1 << 14, "the most instructions of a program devices write a type with, 0 for none.");
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegative(value);
            s_programSize = value;
        }
    }

    private const string EffortMeaning = "a whole number, 0 for a method's first guess, 1 for its own search, more for a finer one.";

    private static volatile int s_effort = -1, s_stepEffort = -1, s_programSize = -1;   // not read yet

    private static int Whole(string variable, int otherwise, string meaning) =>
        Environment.GetEnvironmentVariable(variable) is not { } text || string.IsNullOrWhiteSpace(text) ? otherwise
        : int.TryParse(text, NumberStyles.AllowLeadingWhite | NumberStyles.AllowTrailingWhite, CultureInfo.InvariantCulture, out int given) ? given
        : throw new ArgumentException($"{variable} is '{text}': {meaning}");

    // The method the user chose for `type`; `method` is null for "none". False when nothing was chosen for it.
    internal static bool Chosen(ElementType type, bool own, out IBlockWriter? method)
    {
        method = null;
        var rules = Rules.Now;
        if (rules.Text is null)
        {
            return false;
        }

        string? named = rules.For(type.Name) ?? (type.Codes is { } codes ? rules.For(codes.Name) : null);
        if (named is not null)
        {
            if (None.Equals(named, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }

            method = Table.Get(named);
            return method.Writes(type) ? true : throw new NotSupportedException($"The block writer '{method.Name}' was chosen for {type.Name}, which it does not write.");
        }

        // Whole numbers (ids, indices) and floats as wide as float32: one right way to store them, which the type says itself.
        if (rules.Every is null || own && (ScaledTypes.NeedsScale(type) || type is { IsFloat: true, BlockSize: 1, BlockBits: >= 32 }))
        {
            return false;
        }

        if (None.Equals(rules.Every, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        method = Table.Get(rules.Every) is var every && every.Writes(type) ? every : null;
        return method is not null;
    }

    // The method that writes a type with no writing of its own, or null where none is registered that can.
    internal static IBlockWriter? Default(ElementType type) => Table.Find(Generic) is { } generic && generic.Writes(type) ? generic : null;

    // The rules of Choice, apart from the registry: a type that says itself how it is stored asks them alone (ElementType),
    // without the registry's first use.
    internal sealed record Rules(string? Text, string? Every, Dictionary<string, string> ByType)
    {
        private static volatile Rules? s_now;
        private static int s_version;

        public static Rules Now => s_now ??= Parse(Environment.GetEnvironmentVariable(EnvironmentVariable), EnvironmentVariable);

        // Grows when a method or a rule changes: what a type found under another is looked up again.
        public static int Version => Volatile.Read(ref s_version);

        public static void Changed() => Interlocked.Increment(ref s_version);

        public static void Set(Rules rules)
        {
            s_now = rules;
            Changed();
        }

        // The methods named, "none" apart.
        public IEnumerable<string> Methods => ByType.Values.Append(Every ?? None).Where(n => !None.Equals(n, StringComparison.OrdinalIgnoreCase));

        public string? For(string type) => ByType.GetValueOrDefault(type);

        public static Rules Parse(string? text, string source)
        {
            var byType = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            if (string.IsNullOrWhiteSpace(text))
            {
                return new Rules(null, null, byType);
            }

            string? every = null;
            foreach (string rule in text.Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                int at = rule.IndexOf('=');
                string name = rule[(at + 1)..].Trim(), type = at < 0 ? "" : rule[..at].Trim();
                if (name.Length == 0 || at >= 0 && type.Length == 0)
                {
                    throw new ArgumentException($"{source}: '{rule}' is no rule: write a method's name for every type it writes, or type=method for one type, parted by semicolons.");
                }

                if (at < 0)
                {
                    every = name;
                }
                else
                {
                    byType[type] = byType[ElementTypes.FullName(type)] = name;   // "bf16" is bfloat16, unless an app calls a type so
                }
            }

            return new Rules(text.Trim(), every, byType);
        }
    }
}
