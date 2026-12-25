// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

// A route's family candidate decided against the route before its own choice is ranked (IDRAK_VULKAN_HIDE's route.first:
// the family's choice settled first, as before). A route among kernels (attention over many rows: the tiled kernel's
// widths, the cooperative lanes, and the decoding kernel) settled the decoding kernel's own choice first, every width and
// split of it timed over the route's own shape, before the route itself was timed. A prompt's attention runs grow with the
// prompt's square, and at 8192 rows that ranking took most of a fill while the route then kept the tiled kernel, every
// decoding variant several times slower. Now the family runs at its formula's choice (its own choice held: inside a timing
// nothing is measured) against the route's other candidates, a cold run each (the lesser of two); where it is past
// PruneMargin of the quickest of them, as the budget leaves a clearly slower candidate out of the full rounds, the route is
// measured without it and the family's own choice is never measured or kept: a later fill whose route picks the family
// measures it at its first use there.
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>
    /// Whether the route's family candidate <paramref name="family"/> (run by <paramref name="run"/> at its formula's choice)
    /// is past <see cref="PruneMargin"/> of the quickest of <paramref name="candidates"/>' others, each the lesser of two cold
    /// runs (a read of twice the L2 before each, where it fits), its own choice and every choice its runs ask held to what
    /// is known or the formula's. False with IDRAK_VULKAN_HIDE's route.first, where nothing is measured, and where the
    /// route has no other candidate. <paramref name="key"/>: the route's, for the log.
    /// </summary>
    private bool FamilyOutpaced(VulkanTuneKey key, ReadOnlySpan<int> candidates, int family, Action<int> run)
    {
        if (VulkanHide.Process.FamilyFirst || !CanTune || candidates.Length < 2 || candidates.IndexOf(family) < 0)
        {
            return false;
        }

        Storage? flush = null;
        bool timing = t_timing;
        try
        {
            long l2 = L2Bytes;
            if (FlushFits(l2))
            {
                try
                {
                    flush = Allocate((int)(2 * l2 / sizeof(float)), zeroed: true);
                }
                catch (Exception e) when (e is OutOfMemoryException or ResourceLimitExceededException)
                {
                    flush = null;                                          // warm runs
                }
            }

            t_timing = true;                                               // the runs' own choices held: nothing measured
            double Once(int c) => Math.Min(TimeRuns(c, 1, run, flush), TimeRuns(c, 1, run, flush));
            double quickest = double.MaxValue;
            foreach (int c in candidates)
            {
                if (c != family)
                {
                    quickest = Math.Min(quickest, Once(c));
                }
            }

            double own = Once(family);
            bool outpaced = own > PruneMargin * quickest;
            if (LogTuning)
            {
                Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"idrak tune {key.Op} {key.Variant} {key.A} {key.B} {key.C} {key.D} {key.E} {key.F} (route first: the decoding kernel at its formula's {own:0.###} ms, the quickest other {quickest:0.###} ms{(outpaced ? $": past {PruneMargin} of it, the route measured without it, its own choice left unmeasured" : ": within reach, its own choice settled first")})"));
            }

            return outpaced;
        }
        finally
        {
            t_timing = timing;
            flush?.Release();
        }
    }
}
