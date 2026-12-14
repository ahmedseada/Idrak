// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;
using Idrak.Abstraction.Operations;

namespace Idrak.Abstraction.Devices;

/// <summary>
/// A set of the library's operations by their index (<see cref="Operation.Index"/>): a flag each, so a membership is a
/// read at the operation's own index (a device's own kernels, the operations whose inputs it reads as views).
/// </summary>
internal sealed class OperationSet : IReadOnlySet<Operation>
{
    private readonly bool[] _has;
    private readonly int _count;

    /// <summary>The set of the operations flagged in <paramref name="has"/> (by index).</summary>
    public OperationSet(bool[] has) => (_has, _count) = (has, has.Count(static o => o));

    /// <summary>The set of <paramref name="operations"/> (library operations).</summary>
    public static OperationSet Of(IEnumerable<Operation> operations)
    {
        var has = new bool[OperationIndex.Count];
        foreach (var operation in operations)
        {
            has[operation.Index] = true;
        }

        return new OperationSet(has);
    }

    /// <summary>No operation.</summary>
    public static OperationSet Empty { get; } = new(new bool[OperationIndex.Count]);

    public int Count => _count;

    /// <summary>Whether the operation at <paramref name="index"/> (a library operation's) is in the set.</summary>
    public bool Has(int index) => _has[index];

    public bool Contains(Operation item) => item is not null && (uint)item.Index < (uint)_has.Length && _has[item.Index];

    public IEnumerator<Operation> GetEnumerator()
    {
        foreach (var operation in Ops.All)
        {
            if (_has[operation.Index])
            {
                yield return operation;
            }
        }
    }

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    public bool IsProperSubsetOf(IEnumerable<Operation> other) => Others(other) is var set && set.Count > _count && IsSubsetOf(set);

    public bool IsProperSupersetOf(IEnumerable<Operation> other) => Others(other) is var set && set.Count < _count && IsSupersetOf(set);

    public bool IsSubsetOf(IEnumerable<Operation> other) => Others(other) is var set && this.All(set.Contains);

    public bool IsSupersetOf(IEnumerable<Operation> other) => other.All(Contains);

    public bool Overlaps(IEnumerable<Operation> other) => other.Any(Contains);

    public bool SetEquals(IEnumerable<Operation> other) => Others(other) is var set && set.Count == _count && set.All(Contains);

    // Another set's operations as one of these (each library operation once).
    private static OperationSet Others(IEnumerable<Operation> other) => other as OperationSet ?? Of(other.Where(o => o is not null && (uint)o.Index < OperationIndex.Count));
}
