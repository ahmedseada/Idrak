// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Diagnostics.Tracing;
using Idrak.Audio.Abstractions;

// What a call that should allocate nothing allocates: the types the runtime's allocation ticks name (one tick about every
// 100 KB allocated), so an allocation test's failure names the cause, on whatever machine it fails.
internal abstract partial class Tests
{
    // The rounds a live stage's blocks are counted in before its allocation is taken as per block.
    private const int StageRounds = 3;

    // The fresh blocks (and, counted from open, the new stages) AllocatedTypes is given for a live stage: enough for the
    // allocation ticks to name what a stage allocates at a few dozen bytes a block.
    private const int StageTypeBlocks = 4096;

    internal static string AllocatedTypes(Action call, long bytes = 4 << 20, int maxCalls = 200_000)
    {
        var (perCall, calls, types) = AllocationTicksOver(call, bytes, maxCalls);
        return $"{perCall:F1} bytes a call over {calls} calls; allocated: {types ?? "no allocation ticks arrived"}";
    }

    // The bytes a call allocates and the types the allocation ticks name over the calls (null when none arrived): calls
    // until `bytes` are allocated or `maxCalls` are made.
    private static (double PerCall, int Calls, string? Types) AllocationTicksOver(Action call, long bytes, int maxCalls)
    {
        using var ticks = new AllocationTicks();
        long start = GC.GetAllocatedBytesForCurrentThread();
        int calls = 0;
        while (calls < maxCalls && GC.GetAllocatedBytesForCurrentThread() - start < bytes)
        {
            call();
            calls++;
        }

        double perCall = (GC.GetAllocatedBytesForCurrentThread() - start) / (double)Math.Max(1, calls);
        for (int wait = 0; wait < 40 && ticks.Types.IsEmpty; wait++)
        {
            Thread.Sleep(50);                                                    // the events arrive on their own thread
        }

        Thread.Sleep(200);
        string? types = ticks.Types.IsEmpty ? null : string.Join(", ", ticks.Types.OrderByDescending(t => t.Value).Select(t => $"{t.Key} ({t.Value} ticks)"));
        return (perCall, calls, types);
    }

    // What a live stage allocates per block once open, told apart from a one-off: `warm` blocks go through the stage first,
    // then up to StageRounds rounds of `count` blocks are counted, each round on fresh blocks made before it is counted
    // (`block(k)` makes the stream's block k, so no block goes through the stage twice). The first round that allocates
    // nothing passes: a per-block allocation shows in every round, while a one-off (a method's tier-up, a path's first
    // run) does not repeat. Null when a round allocated nothing; else every round's bytes, then what AllocatedTypes names.
    internal static string? StageAllocations(IAudioStage stage, Func<int, AudioData> block, int warm, int count)
    {
        int next = 0;
        foreach (var fresh in FreshBlocks(block, ref next, warm))
        {
            stage.Process(fresh);
        }

        var rounds = new long[StageRounds];
        for (int r = 0; r < rounds.Length; r++)
        {
            var blocks = FreshBlocks(block, ref next, count);
            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int k = 0; k < blocks.Length; k++)
            {
                stage.Process(blocks[k]);
            }

            rounds[r] = GC.GetAllocatedBytesForCurrentThread() - before;
            if (rounds[r] == 0)
            {
                return null;
            }
        }

        // AllocatedTypes is handed blocks made before it starts counting, one fresh block a call: its calls allocate only
        // what the stage does, and the blocks' own arrays are made before its allocation ticks are listened to.
        var spare = FreshBlocks(block, ref next, StageTypeBlocks);
        return $"{RoundBytes(rounds)} bytes in its {StageRounds} rounds, each on fresh blocks ({StageTypes(stage, spare)})";
    }

    // StageAllocations counted from open, for a stage that keeps its memory in arrays made when opened: each round opens a
    // new stage (`open`, outside the count), counts `count` fresh blocks from its first block, then disposes it (outside
    // the count). A lazy allocation on a stage's first blocks shows in every round, while a one-off does not repeat. Null
    // when a round allocated nothing; else every round's bytes, then what the allocation ticks name over new stages' first
    // blocks, or that they name nothing, when the rounds' bytes are all that is known.
    internal static string? StageAllocationsFromOpen(Func<IAudioStage> open, Func<int, AudioData> block, int count)
    {
        int next = 0;
        var rounds = new long[StageRounds];
        for (int r = 0; r < rounds.Length; r++)
        {
            var blocks = FreshBlocks(block, ref next, count);
            using (var stage = open())
            {
                long before = GC.GetAllocatedBytesForCurrentThread();
                for (int k = 0; k < blocks.Length; k++)
                {
                    stage.Process(blocks[k]);
                }

                rounds[r] = GC.GetAllocatedBytesForCurrentThread() - before;
            }

            if (rounds[r] == 0)
            {
                return null;
            }
        }

        // New stages opened and fresh blocks made before AllocatedTypes counts and listens, each call one new stage's
        // first block: its calls allocate only what a stage does on its first block (a lazy start or a per-block cost).
        var stages = new IAudioStage[StageTypeBlocks];
        try
        {
            for (int s = 0; s < stages.Length; s++)
            {
                stages[s] = open();
            }

            var spare = FreshBlocks(block, ref next, StageTypeBlocks);
            var (perCall, calls, types) = FirstBlockTypes(stages, spare);
            string named = types is null
                ? $"the allocation ticks name nothing over {calls} new stages' first blocks ({perCall:F1} bytes each): the rounds' bytes are all that is known"
                : $"{perCall:F1} bytes a new stage's first block over {calls} new stages; allocated: {types}";
            return $"{RoundBytes(rounds)} bytes in its {StageRounds} rounds, each a new stage counted from its first block on fresh blocks ({named})";
        }
        finally
        {
            foreach (var stage in stages)
            {
                stage?.Dispose();
            }
        }
    }

    // Every round's bytes: "a, b and c".
    private static string RoundBytes(long[] rounds) => $"{string.Join(", ", rounds[..^1])} and {rounds[^1]}";

    // Blocks `next` on of the stream `block` makes, `count` of them, as new arrays.
    private static AudioData[] FreshBlocks(Func<int, AudioData> block, ref int next, int count)
    {
        var blocks = new AudioData[count];
        for (int k = 0; k < count; k++)
        {
            blocks[k] = block(next++);
        }

        return blocks;
    }

    // AllocatedTypes over a stage, each call one of `blocks` (made beforehand), at most one call a block.
    private static string StageTypes(IAudioStage stage, AudioData[] blocks)
    {
        int at = 0;
        return AllocatedTypes(() => stage.Process(blocks[at++]), maxCalls: blocks.Length);
    }

    // The allocation ticks over new stages' first blocks: call k gives `stages[k]` (opened beforehand) its first block,
    // `blocks[k]` (made beforehand), at most one call a stage.
    private static (double PerCall, int Calls, string? Types) FirstBlockTypes(IAudioStage[] stages, AudioData[] blocks)
    {
        int at = 0;
        return AllocationTicksOver(
            () =>
            {
                stages[at].Process(blocks[at]);
                at++;
            },
            4 << 20,
            stages.Length);
    }

    internal sealed class AllocationTicks : EventListener
    {
        public readonly ConcurrentDictionary<string, int> Types = new();

        protected override void OnEventSourceCreated(EventSource source)
        {
            if (source.Name == "Microsoft-Windows-DotNETRuntime")
            {
                EnableEvents(source, EventLevel.Verbose, (EventKeywords)0x1);  // GC keyword: GCAllocationTick
            }
        }

        protected override void OnEventWritten(EventWrittenEventArgs e)
        {
            if (e.EventName?.StartsWith("GCAllocationTick", StringComparison.Ordinal) != true || e.PayloadNames is null)
            {
                return;
            }

            int at = e.PayloadNames.IndexOf("TypeName");
            if (at >= 0 && e.Payload?[at] is string type)
            {
                Types.AddOrUpdate(type, 1, (_, n) => n + 1);
            }
        }
    }
}
