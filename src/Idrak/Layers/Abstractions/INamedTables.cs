// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Generation;

namespace Idrak.Layers.Abstractions;

/// <summary>
/// A layer that reads tables by rows (<see cref="IRowTable"/>): they are not among its weights, so it names their stored parts here,
/// for what writes a model or counts what it stores.
/// </summary>
public interface INamedTables
{
    /// <summary>The parts its tables are stored in, in order.</summary>
    IEnumerable<NamedTablePart> NamedTables();
}

/// <summary>One stored part of a table read by rows: rows <paramref name="First"/> to <paramref name="First"/> + <paramref name="Rows"/> - 1 of it.</summary>
/// <param name="Name">The part's name in its layer ("table.3.weight").</param>
/// <param name="Table">The table.</param>
/// <param name="First">Its first row in the table.</param>
/// <param name="Rows">Its rows.</param>
public sealed record NamedTablePart(string Name, IRowTable Table, long First, int Rows);
