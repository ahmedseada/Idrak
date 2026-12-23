// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections;

namespace Idrak.Data.Abstractions;

/// <summary>
/// A read-only collection of names in a fixed order whose <see cref="ICollection{T}.Contains"/> ignores case, so a caller's
/// <c>names.Contains(name)</c> (Enumerable.Contains goes through it) answers as a case-ignoring set does. Walked in order.
/// </summary>
internal sealed class CaselessNames(string[] names) : IReadOnlyCollection<string>, ICollection<string>
{
    public int Count => names.Length;

    public bool IsReadOnly => true;

    public bool Contains(string item)
    {
        foreach (string name in names)
        {
            if (string.Equals(name, item, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }

    public void CopyTo(string[] array, int arrayIndex) => names.CopyTo(array, arrayIndex);

    public IEnumerator<string> GetEnumerator() => ((IEnumerable<string>)names).GetEnumerator();

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

    void ICollection<string>.Add(string item) => throw new NotSupportedException("The names are read-only.");

    bool ICollection<string>.Remove(string item) => throw new NotSupportedException("The names are read-only.");

    void ICollection<string>.Clear() => throw new NotSupportedException("The names are read-only.");
}
