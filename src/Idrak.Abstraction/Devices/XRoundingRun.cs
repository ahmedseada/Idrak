// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices;

/// <summary>
/// x as a kernel that writes it rounded it for a stored product (<see cref="Backend.XRoundingWriter"/>), beside the
/// product's own rounding of the same outputs: int8 digits a block of 32 values (<see cref="XForm.Int8Blocks"/>), each
/// block's scale its largest magnitude / 127, and where kept each chunk's code sum (d₁ + d₂ / 254 + … over the chunk); or
/// (<see cref="Form"/> <see cref="XForm.E2M1Blocks16"/>) E2M1 digits a block of 16 values: each value's 4-bit code a digit
/// in <paramref name="Codes"/>, each group's scale (a UE4M3 number) a digit in <paramref name="Scales"/> [digits, rows,
/// cols / 16], and each row's power of two in <paramref name="Sums"/> [rows].
/// </summary>
/// <param name="Name">The writer: its kernel and shape.</param>
/// <param name="Rows">x's rows.</param>
/// <param name="Cols">x's values a row (whole blocks of 32).</param>
/// <param name="Digits">The int8 digits a value.</param>
/// <param name="Chunk">The values a chunk's code sum covers, or 0 where none is kept.</param>
/// <param name="X">The outputs the writer wrote, [Rows, Cols].</param>
/// <param name="Codes">The writer's digits, [Digits, Rows, Cols].</param>
/// <param name="Scales">The writer's block scales, [Rows, Cols / 32].</param>
/// <param name="Sums">The writer's chunk sums, [Rows, Cols / Chunk] (empty where Chunk is 0).</param>
/// <param name="OwnCodes">The product's own rounding of <paramref name="X"/>: its digits, as <paramref name="Codes"/>.</param>
/// <param name="OwnScales">Its block scales, as <paramref name="Scales"/>.</param>
/// <param name="OwnSums">Its chunk sums, as <paramref name="Sums"/>.</param>
public sealed record XRoundingRun(string Name, int Rows, int Cols, int Digits, int Chunk, float[] X, sbyte[] Codes, float[] Scales, float[] Sums,
    sbyte[] OwnCodes, float[] OwnScales, float[] OwnSums)
{
    /// <summary>The form x is rounded to: <see cref="XForm.Int8Blocks"/> or <see cref="XForm.E2M1Blocks16"/>.</summary>
    public XForm Form { get; init; } = XForm.Int8Blocks;
}
