// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using Idrak.Abstraction.Generation;

namespace Idrak.Models.Abstractions;

/// <summary>
/// What a row table is opened for: a table a decoder's part reads by rows (<see cref="IDecoderPartBuilder.Table"/>), stored as
/// one matrix or several, each holding the rows that follow the one's before.
/// </summary>
/// <param name="Weights">Where the parts are read from.</param>
/// <param name="Name">The table's name: part i is "{Name}.{i}.weight" [<paramref name="PartRows"/>[i], <paramref name="Width"/>].</param>
/// <param name="PartRows">The rows of each part, in order.</param>
/// <param name="Width">Values per row.</param>
/// <param name="Type">The element type a policy names for the table (<see cref="ITypePolicy"/>, role "memory"), or null when none does.</param>
public sealed record RowTableRequest(IWeightSource Weights, string Name, IReadOnlyList<int> PartRows, int Width, string? Type)
{
    /// <summary>Part <paramref name="i"/>'s name.</summary>
    public string PartName(int i) => $"{Name}.{i.ToString(System.Globalization.CultureInfo.InvariantCulture)}.weight";
}

/// <summary>A way to hold the tables read by rows (<see cref="RowTables"/>).</summary>
public interface IRowTableKind : IKind
{
    /// <summary>The table <paramref name="request"/> describes.</summary>
    /// <exception cref="System.IO.InvalidDataException">The weights have not a part of it.</exception>
    IRowTable Open(RowTableRequest request);
}

/// <summary>
/// Where the tables a decoder reads a few rows a token of are held, by name (ignoring case): a table can be larger than every
/// other weight together, and no pass reads more than its tokens' rows. The library registers <see cref="File"/> (the rows
/// read from the checkpoint as they are asked for, in whatever type it stores them; the operating system's cache keeps what
/// was read), <see cref="Memory"/> (the table held in host memory, in the type a policy names, else the file's own) and
/// <see cref="Auto"/> (the default: in memory when a policy names a type its file does not store it in, else from the file). A build takes the way
/// from its options, else <see cref="EnvironmentVariable"/> (IDRAK_ROW_TABLES), else <see cref="Auto"/>; a name nobody
/// registered is refused with "not registered".
/// </summary>
public static class RowTables
{
    /// <summary>In memory when a type is named for the table that its file does not store it in, else from the file.</summary>
    public const string Auto = "auto";

    /// <summary>Rows read from the checkpoint as they are asked for.</summary>
    public const string File = "file";

    /// <summary>The table held in host memory.</summary>
    public const string Memory = "memory";

    /// <summary>The variable naming the way when an option does not: "IDRAK_ROW_TABLES".</summary>
    public const string EnvironmentVariable = "IDRAK_ROW_TABLES";

    private static readonly SlotTable<string, IRowTableKind> Table = new(nameof(RowTables), comparer: StringComparer.OrdinalIgnoreCase,
        unguarded: "a way decides how much memory a table takes and whether its file stays open: falling back to another would hold it otherwise than asked");

    static RowTables() => Overrides.AsLibraryDefaults(Models.RowTableKinds.RegisterAll);

    /// <summary>The way named by <see cref="EnvironmentVariable"/>, else <see cref="Auto"/>.</summary>
    public static string DefaultName => Environment.GetEnvironmentVariable(EnvironmentVariable) is { } name && name.Trim().Length > 0 ? name.Trim() : Auto;

    /// <summary>Registers <paramref name="kind"/> under its <see cref="IKind.Name"/> (over the library's of that name, which stays behind it).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(IRowTableKind kind)
    {
        ArgumentNullException.ThrowIfNull(kind);
        ArgumentException.ThrowIfNullOrWhiteSpace(kind.Name);
        Table.Register(kind.Name, kind, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's way <paramref name="name"/> (a library name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Table.Unregister(name);

    /// <summary>The registered names, in the order they were registered.</summary>
    public static IReadOnlyCollection<string> Names => Table.Keys;

    /// <summary>The way registered as <paramref name="name"/>, or null.</summary>
    public static IRowTableKind? Find(string name) => Table.Find(name);

    /// <summary>The way registered as <paramref name="name"/>.</summary>
    /// <exception cref="NotSupportedException">None is: the message names it and the registered ones.</exception>
    public static IRowTableKind Get(string name) => Table.Find(name)
        ?? throw new NotRegisteredException(nameof(RowTables), name, Table.Keys,
            $"Row table '{name}' is not registered (registered: {string.Join(", ", Table.Keys)}); add it with RowTables.Register.");

    /// <summary>The library's way <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static IRowTableKind? Default(string name) => Table.Default(name);

    /// <summary>Who registered the way <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Table.Origin(name);

    /// <summary>Each registered way as "name: summary", one per line.</summary>
    public static string Describe() => string.Join("\n", Table.Values.Select(k => $"{k.Name}: {k.Summary}"));
}
