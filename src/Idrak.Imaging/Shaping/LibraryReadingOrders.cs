// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Imaging.Shaping;

/// <summary>
/// The reading orders by name, case ignored (<see cref="ReadingOrders"/>' names): <c>bidi</c> (<see cref="BidiReadingOrder"/>,
/// UAX #9) and <c>runs</c> (left-to-right runs reversed in a right-to-left line; its own inverse). An order of one's own
/// implements <see cref="IReadingOrder"/> and is handed over in a list, asked by its <see cref="IReadingOrder.Name"/>
/// before the library's; another name is not registered.
/// </summary>
public static class LibraryReadingOrders
{
    /// <summary>"bidi": the Unicode bidirectional algorithm.</summary>
    public static IReadingOrder Bidi { get; } = new BidiReadingOrder();

    /// <summary>"runs": left-to-right runs reversed in a right-to-left line (right-to-left runs in a left-to-right one).</summary>
    public static IReadingOrder Runs { get; } = new RunsReadingOrder();

    /// <summary>The library's orders' names.</summary>
    public static IReadOnlyList<string> Names { get; } = [ReadingOrders.Bidi, ReadingOrders.Runs];

    /// <summary>The order <paramref name="name"/> (case ignored): the first of <paramref name="own"/> of that name, else the library's.</summary>
    /// <exception cref="NotSupportedException">Neither has it: the message names both lists.</exception>
    public static IReadingOrder Of(string name, IReadOnlyList<IReadingOrder>? own = null) => Find(name, own)
        ?? throw new NotSupportedException($"The reading order '{name}' is not registered (the library's: {string.Join(", ", Names)}; handed over: "
                                           + $"{(own is null || own.Count == 0 ? "none" : string.Join(", ", own.Select(o => o.Name)))}).");

    /// <summary>The order <paramref name="name"/> (see <see cref="Of"/>), or null when neither list has it.</summary>
    public static IReadingOrder? Find(string name, IReadOnlyList<IReadingOrder>? own = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (own is not null)
        {
            foreach (var order in own)
            {
                if (order.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
                {
                    return order;
                }
            }
        }

        return name.Equals(ReadingOrders.Bidi, StringComparison.OrdinalIgnoreCase) ? Bidi
            : name.Equals(ReadingOrders.Runs, StringComparison.OrdinalIgnoreCase) ? Runs
            : null;
    }
}
