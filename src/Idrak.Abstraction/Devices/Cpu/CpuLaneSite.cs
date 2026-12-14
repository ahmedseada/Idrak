// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices.Cpu;

/// <summary>
/// An operation whose vector width the CPU measures (CpuBackend.ChosenLanes), declared once where it runs (CpuLaneSites):
/// its name (the machine's choices file names its choices by it) and the widths settled for it in this process, in
/// fixed arrays by its shape's size classes (the first class, then a row of the second's, made the first time a width of
/// that first class is settled), each with the vector paths, threads and generation it was settled for: another asks the
/// machine's record again. Nothing is looked up by name.
/// </summary>
/// <param name="name">Its name.</param>
/// <param name="seconds">The second class's places (64: a size class; 4096: two of them, 6 bits each).</param>
internal sealed class CpuLaneSite(string name, int seconds = 64)
{
    // The first class's places (SizeClass: 0 to 63).
    private const int Firsts = 64;

    private readonly LaneChoice?[]?[] _byFirst = new LaneChoice?[]?[Firsts];

    /// <summary>Its name.</summary>
    public string Name { get; } = name;

    // A settled width (or an open tie's code: CpuRetimes) and what it was settled for.
    private sealed record LaneChoice(int Value, CpuVectorPaths Vectors, int Threads, int Generation);

    /// <summary>The width settled for the classes under these vector paths, threads and generation.</summary>
    public bool TryGet(int first, int second, CpuVectorPaths vectors, int threads, int generation, out int value)
    {
        if ((uint)first < Firsts && Volatile.Read(ref _byFirst[first]) is { } row && (uint)second < (uint)row.Length
            && Volatile.Read(ref row[second]) is { } kept && kept.Vectors == vectors && kept.Threads == threads && kept.Generation == generation)
        {
            value = kept.Value;
            return true;
        }

        value = 0;
        return false;
    }

    /// <summary>Settles a width (or a tie's code) for the classes under these vector paths, threads and generation.</summary>
    public void Keep(int first, int second, CpuVectorPaths vectors, int threads, int generation, int value)
    {
        if ((uint)first >= Firsts || (uint)second >= (uint)seconds)
        {
            return;                                                        // past the arrays: the record answers each time
        }

        var row = Volatile.Read(ref _byFirst[first]) ?? Interlocked.CompareExchange(ref _byFirst[first], new LaneChoice?[seconds], null) ?? _byFirst[first]!;
        Volatile.Write(ref row[second], new LaneChoice(value, vectors, threads, generation));
    }
}
