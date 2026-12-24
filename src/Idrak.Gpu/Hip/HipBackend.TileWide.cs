// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Hip;

// The prompt's wide tiles (GcnKernels.TileWide.cs): described_tile_pw (8 × 8 outputs a work-item, a block of 128 rows of
// x by 128 of W) and described_tile_pw4 (8 × 4, 128 by 64), lanes of the stored product beside described_tile and its
// pipelined forms at a prompt's rows (HipBackend.Described.cs, DescribedLanes) where the pipelined tiles read the type,
// the tuner choosing; their outputs are described_tile's bit for bit. IDRAK_HIP_HIDE's tile.wide and tile.wide4 leave
// each out. Each has a late form beside it (described_tile_pwl, described_tile_pwl4: W decoded after the step's products,
// its loads in flight under them; a pattern on whole words), the same bits; IDRAK_HIP_HIDE's tile.late leaves both out.
internal sealed unsafe partial class HipBackend
{
    /// <summary>Whether IDRAK_HIP_HIDE's "tile.wide" leaves the wide tile of 8 × 8 outputs a work-item out of the stored products' candidates (tests set it).</summary>
    internal static bool TileWideHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "tile.wide");

    /// <summary>Whether IDRAK_HIP_HIDE's "tile.wide4" leaves the wide tile of 8 × 4 outputs a work-item out of the stored products' candidates (tests set it).</summary>
    internal static bool TileWide4Hidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "tile.wide4");

    /// <summary>Whether IDRAK_HIP_HIDE's "tile.late" leaves the wide tiles' late forms (W decoded after the step's products) out of the stored products' candidates (tests set it).</summary>
    internal static bool TileLateHidden { get; set; } = HideNames(Environment.GetEnvironmentVariable(HideVariable), "tile.late");

    /// <summary>Whether the stored product of <paramref name="plan"/> at <paramref name="m"/> rows over rows of <paramref name="units"/> patterns is offered the wide tile (<paramref name="narrow"/>: its 8 × 4 form).</summary>
    internal static bool TileWideOffered(HipTypePlan plan, int m, int units, bool narrow, bool late = false) =>
        DescribedLanes(plan, m, units).Contains(late ? narrow ? DescribedTileWide4LateLane : DescribedTileWideLateLane : narrow ? DescribedTileWide4Lane : DescribedTileWideLane);

    // The block of a tiled lane: rows of W (grid x) and rows of x (grid y) it takes.
    private static (int Across, int Down) TileBlock(int lane) => lane switch
    {
        DescribedTileWideLane or DescribedTileWideLateLane => (GcnKernels.DescribedTileWideColumns(narrow: false), GcnKernels.DescribedTileWideRows),
        DescribedTileWide4Lane or DescribedTileWide4LateLane => (GcnKernels.DescribedTileWideColumns(narrow: true), GcnKernels.DescribedTileWideRows),
        _ => (GcnKernels.DescribedTile, GcnKernels.DescribedTile),
    };
}
