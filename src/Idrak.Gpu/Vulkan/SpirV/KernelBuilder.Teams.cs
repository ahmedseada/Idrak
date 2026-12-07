// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// Teams of a subgroup's invocations: a kernel whose rows each go to a team of consecutive invocations inside one subgroup
// (a power of two no larger than the device's smallest subgroup, as the reductions' butterfly) orders a team's
// workgroup-memory accesses by a subgroup barrier, not by one of the whole workgroup.
internal sealed partial class KernelBuilder
{
    /// <summary>
    /// subgroupBarrier(): every invocation of the subgroup waits here, and their workgroup-memory writes before it are visible
    /// to the subgroup after it (OpControlBarrier at subgroup scope). Only in control flow uniform across each subgroup.
    /// </summary>
    public void SubgroupBarrier() =>
        _m.Code(SpirvOp.ControlBarrier, _m.ConstantUInt(3), _m.ConstantUInt(3), _m.ConstantUInt(Ordering(0x108)));   // Subgroup, AcquireRelease | WorkgroupMemory

    /// <summary>
    /// The sum of <paramref name="value"/> over each team of <paramref name="team"/> consecutive invocations (a power of two
    /// no larger than the subgroup), returned to all of them: a xor butterfly over the pairs l and l + stride, the strides
    /// halving from half the team to 1 (one order whatever the subgroup size, as <see cref="ReduceSum"/>'s subgroup levels).
    /// Every invocation of a team takes part.
    /// </summary>
    public Val TeamSum(Val value, int team)
    {
        if (team <= 0 || (team & (team - 1)) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(team), team, "A power of two.");
        }

        var acc = Local(value);
        for (int stride = team / 2; stride > 0; stride /= 2)
        {
            acc.V = acc.V + SubgroupShuffleXor(acc.V, (uint)stride);
        }

        return acc.V;
    }
}
