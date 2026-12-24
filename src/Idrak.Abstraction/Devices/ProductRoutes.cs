// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction.Devices;

/// <summary>
/// The route products of described weights take: each device's described lane (one lane that reads any type from its
/// description, <see cref="TypeDescription"/>), its variant at each shape measured once on the device. Each device records
/// what it chose for each shape (<see cref="Choices"/>), so a benchmark can say which variant ran.
/// </summary>
public static class ProductRoutes
{
    // Every choice recorded since the last ForgetChoices, in the order recorded: "device: product", the variant, and
    // whether it gives way to one recorded for the same product (KeptUnlessRecorded).
    private static readonly List<(string Product, string Lane, bool Weak)> s_choices = [];

    /// <summary>What each device chose: "device: product" to the variant it measured fastest.</summary>
    public static IReadOnlyDictionary<string, string> Choices
    {
        get
        {
            (string Product, string Lane, bool Weak)[] recorded;
            lock (s_choices)
            {
                recorded = [.. s_choices];
            }

            // Each product's last choice (a weak one only where none other is recorded): the records by product, then in
            // the order recorded, each product's run read once.
            var order = new int[recorded.Length];
            for (int i = 0; i < order.Length; i++)
            {
                order[i] = i;
            }

            Array.Sort(order, (x, y) => string.CompareOrdinal(recorded[x].Product, recorded[y].Product) is int c and not 0 ? c : x.CompareTo(y));
            var products = new List<string>();
            var lanes = new List<string>();
            for (int i = 0; i < order.Length;)
            {
                int end = i;
                string? lane = null, weak = null;
                for (; end < order.Length && recorded[order[end]].Product == recorded[order[i]].Product; end++)
                {
                    var (_, chosen, isWeak) = recorded[order[end]];
                    if (isWeak)
                    {
                        weak ??= chosen;
                    }
                    else
                    {
                        lane = chosen;
                    }
                }

                products.Add(recorded[order[i]].Product);
                lanes.Add(lane ?? weak!);
                i = end;
            }

            return OrderedNames<string>.FromSorted([.. products], [.. lanes]);   // the products in order, each once
        }
    }

    /// <summary>Records the variant <paramref name="device"/> chose for <paramref name="product"/> (a backend, once per shape).</summary>
    public static void Chose(string device, string product, string lane)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(product);
        ArgumentNullException.ThrowIfNull(lane);
        lock (s_choices)
        {
            s_choices.Add(($"{device}: {product}", lane, false));
        }
    }

    // Records a variant kept from the machine's measured choices, where no choice is recorded for the product (one measured
    // in this process keeps its times in the record).
    internal static void KeptUnlessRecorded(string device, string product, string lane)
    {
        lock (s_choices)
        {
            s_choices.Add(($"{device}: {product}", lane, true));
        }
    }

    /// <summary>Forgets the recorded choices (a benchmark between its rows, tests).</summary>
    public static void ForgetChoices()
    {
        lock (s_choices)
        {
            s_choices.Clear();
        }
    }
}
