// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices;

/// <summary>
/// Declares, on a device's kernel (an override of a <see cref="Backend"/> NameKernel method), the storage parameters it
/// reads when they hold words other than float32's (<see cref="Storage.Typed"/> in a type whose words are not float32
/// values: a stored weight, index words, a typed cache): the kernel reads each such operand through its type, or takes its
/// own host path for a type it does not read. A storage parameter not declared reaches the kernel only as float32's words:
/// <see cref="Backend"/>'s operation sends an operand of other words to its host path (or its composed path) instead, so no
/// float32 kernel reads a stored operand's words as floats. Placed beside the kernel that reads the type, so a typed kernel
/// and its declaration go together. Without arguments every storage parameter is declared.
/// </summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = true)]
public sealed class ReadsStoredAttribute : Attribute
{
    /// <summary>Declares the storage parameters named <paramref name="operands"/> (all of them where none is named).</summary>
    /// <param name="operands">The parameters' names (<c>nameof</c> of each).</param>
    public ReadsStoredAttribute(params string[] operands) => Operands = operands;

    /// <summary>The storage parameters declared (empty: all of them).</summary>
    public IReadOnlyList<string> Operands { get; }
}
