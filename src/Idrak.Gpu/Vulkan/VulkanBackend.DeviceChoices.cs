// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Gpu.Vulkan;

// The device's own measured choices kept in the tuning cache file (the descriptor mode and the batches, the storage
// memory, the kernel width, the workgroups' hand-off check), each at a slot of its own: read into an array by slot
// (CachedChoices), written back by slot (CacheChoices). A line's name is parsed into its slot; nothing is looked up by
// name.
internal sealed partial class VulkanBackend
{
    private const int PushSlot = 0, StorageSlot = 7, StorageTimingsSlot = 8, WidthSlots = 9;

    // The descriptor mode's batch choices: batch commands, in flight, batch µs, each for the pushed mode and for sets.
    private static int BatchCommandsSlot(bool pushed) => pushed ? 1 : 2;

    private static int InFlightSlot(bool pushed) => pushed ? 3 : 4;

    private static int BatchUsSlot(bool pushed) => pushed ? 5 : 6;

    // The width probe's choice for a formula width (a power of two) at log2 of it.
    private static int WidthSlot(int formula) => WidthSlots + System.Numerics.BitOperations.Log2((uint)formula);

    // The workgroups' hand-off check's verdict (VulkanBackend.HandOff.cs), after the widths' slots.
    private const int HandOffSlot = WidthSlots + 32;

    // The long-lived storages' memory (VulkanBackend.Placement.cs), after the hand-off check's.
    private const int LongLivedSlot = HandOffSlot + 1;

    private const int ChoiceSlots = LongLivedSlot + 1;

    // A slot's name in the file (after the device's TuningKey).
    private static string SlotName(int slot) => slot switch
    {
        PushSlot => PushKey,
        1 => "batch-commands/pushed",
        2 => "batch-commands/sets",
        3 => "in-flight/pushed",
        4 => "in-flight/sets",
        5 => "batch-us/pushed",
        6 => "batch-us/sets",
        StorageSlot => StorageKey,
        StorageTimingsSlot => StorageTimingsKey,
        HandOffSlot => HandOffKey,
        LongLivedSlot => LongLivedKey,
        _ => string.Create(CultureInfo.InvariantCulture, $"width4/{1 << (slot - WidthSlots)}"),
    };

    // The slot a file name parses to (its parts read in turn), or −1 for a name of another build.
    private static int SlotOf(ReadOnlySpan<char> name)
    {
        if (name.SequenceEqual(PushKey))
        {
            return PushSlot;
        }

        if (name.SequenceEqual(StorageKey))
        {
            return StorageSlot;
        }

        if (name.SequenceEqual(StorageTimingsKey))
        {
            return StorageTimingsSlot;
        }

        if (name.SequenceEqual(HandOffKey))
        {
            return HandOffSlot;
        }

        if (name.SequenceEqual(LongLivedKey))
        {
            return LongLivedSlot;
        }

        int slash = name.LastIndexOf('/');
        if (slash <= 0)
        {
            return -1;
        }

        ReadOnlySpan<char> head = name[..slash], tail = name[(slash + 1)..];
        if (head.SequenceEqual("width4"))
        {
            return int.TryParse(tail, NumberStyles.None, CultureInfo.InvariantCulture, out int formula) && formula > 0 && (formula & (formula - 1)) == 0
                ? WidthSlot(formula) : -1;
        }

        bool pushed = tail.SequenceEqual("pushed");
        if (!pushed && !tail.SequenceEqual("sets"))
        {
            return -1;
        }

        return head.SequenceEqual("batch-commands") ? BatchCommandsSlot(pushed)
            : head.SequenceEqual("in-flight") ? InFlightSlot(pushed)
            : head.SequenceEqual("batch-us") ? BatchUsSlot(pushed) : -1;
    }
}
