// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Runtime.InteropServices;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Abstraction.Generation;

namespace Idrak.Abstraction.Devices;

/// <summary>
/// The work a model step runs, which the default device is chosen by (<see cref="DeviceProof.Fastest"/>): the stored
/// product of each step type (<see cref="Types"/>) at a decoding shape (one row) and at a prompt's rows
/// (<see cref="PromptRows"/>), on a weight as wide as the device and the machine make it (<see cref="Width"/>). A device's
/// proof runs it as it opens (its <see cref="Decode"/> and <see cref="Prompt"/> cases: agreeing with the CPU's, then timed
/// the device by its own clock, <see cref="IDeviceTiming"/>, the CPU by settled host rounds, <see cref="Faster.Own"/>), and
/// its record keeps each time with its shape. A step's score (<see cref="Score"/>) is the time a weight value costs a
/// prompt's rows prompted at once and as many rows decoded one at a time: a turn of a conversation prompts and generates
/// comparable numbers of tokens, so neither kind alone decides; each product's time is taken over its own weight's
/// values, so a device that measured a wider weight is read on the same footing.
/// </summary>
internal static class ModelStep
{
    /// <summary>A prompt's rows: the fewest positions a measured piece of a prompt's pass takes (<see cref="GenerationOptions.DefaultPrefillMinChunk"/>).</summary>
    internal const int PromptRows = GenerationOptions.DefaultPrefillMinChunk;

    /// <summary>The cases' operations in a proof and its record.</summary>
    internal const string Decode = "DecodeStep", Prompt = "PromptStep";

    /// <summary>The owner's tie rule: a score within 3 % of the least ties, and the tied are re-timed head to head.</summary>
    internal const double TieMargin = 0.97;

    // A weight's bytes over the largest cache a read of it passes through (the device's last, the machine's last level). A
    // decoding product reads its weight once a row, so its time is its memory's: four caches, so at most a quarter of it
    // could stay in a cache between two reads, even where a device measures its cache low (Vulkan's L2 probe, which does not
    // see all of it on some cards), and it is read from memory as a model's step reads its layers. A prompt's product reads
    // its weight once for all its rows, so its time is its arithmetic's: one cache, as wide as a model's layers (thousands
    // of values a row), which keeps its measurement short (four caches would make the tuning of the prompt's lanes, which
    // runs as the device opens, take far longer).
    private const int DecodeCaches = 4, PromptCaches = 1;

    // The largest share of the memory the device and the host report available the weight takes (each side holds one).
    private const int MemoryShare = 8;

    // A weight's sides are whole multiples of this many values (and of the type's unit), as a model's are (its heads times
    // their size, its feed-forward width: 1024, 2048, 3072, 4096, 6144, ...): a side off that grid times a device's lanes
    // for odd widths, which a model does not run (a float32 prompt at such a width runs lanes slower than at the grid's
    // widths around it, on CUDA and on Vulkan, so the score would rank devices by their odd-width lanes).
    private const int WidthGrain = 256;

    /// <summary>
    /// The step's types among <paramref name="types"/> (the types a device proves as it opens): each the device reads where
    /// it lives whose values are a weight's (<see cref="Weighted"/>), each asked through its description.
    /// </summary>
    internal static IEnumerable<IElementType> Types(Backend backend, IReadOnlyList<IElementType> types)
    {
        foreach (var type in types)
        {
            if (backend.Reads(type.Description) && Weighted(type.Description))
            {
                yield return type;
            }
        }
    }

    /// <summary>
    /// Whether values of <paramref name="description"/> are a weight's: they carry a fraction (a float or a table's code, or
    /// codes under a scale), where plain whole numbers hold indices, ids and masks.
    /// </summary>
    internal static bool Weighted(TypeDescription description) => description.Code.Kind != NumberKind.Integer || description.Scales is { Count: > 0 };

    /// <summary>
    /// The weight of the step's product of <paramref name="rows"/> rows of <paramref name="type"/> on
    /// <paramref name="backend"/>: n rows of k values, about square (each side a whole multiple of <see cref="WidthGrain"/>
    /// values, k of the type's unit too), its bytes a number of times
    /// the largest cache a read of it passes through (the device's last, <see cref="IDeviceTiming.LastCacheBytes"/>; the
    /// machine's last level, or its cores' L2 where it reports none): <see cref="DecodeCaches"/> for a decoding product (one
    /// row), <see cref="PromptCaches"/> for a prompt's; at most <see cref="MemoryShare"/>'s share of the memory the device
    /// and the host report available, and within one storage (int.MaxValue bytes).
    /// </summary>
    internal static (int N, int K) Width(Backend backend, IElementType type, int rows)
    {
        var cpu = CpuInfo.Current;
        long machine = cpu.L3 > 0 ? cpu.L3 : (long)cpu.L2 * Environment.ProcessorCount;
        long cache = Math.Max(machine, backend.DeviceTiming?.LastCacheBytes ?? 0);
        long bytes = (rows == 1 ? DecodeCaches : PromptCaches) * Math.Max(cache, 1);
        if (backend.AvailableMemory() is { } free && free > 0)
        {
            bytes = Math.Min(bytes, free / MemoryShare);
        }

        bytes = Math.Min(Math.Min(bytes, GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / MemoryShare), int.MaxValue);
        int unit = Math.Max(1, type.Description.UnitValues);
        long unitBytes = Math.Max(1, type.ByteCount(unit));
        long values = Math.Clamp(bytes / unitBytes, 1, int.MaxValue / unit) * unit;
        long grain = (long)unit / Gcd(unit, WidthGrain) * WidthGrain;
        int k = (int)Math.Min(Math.Max(grain, (long)Math.Sqrt(values) / grain * grain), int.MaxValue / WidthGrain);
        int n = (int)Math.Clamp(values / k / WidthGrain * WidthGrain, WidthGrain, int.MaxValue / k);
        return (n, k);
    }

    private static int Gcd(int a, int b) => b == 0 ? a : Gcd(b, a % b);

    /// <summary>
    /// <paramref name="count"/> values of <paramref name="type"/> stored, as words (written from seeded values in [-1, 1)
    /// where the type writes them, a unit's whole groups at a time; else seeded bytes).
    /// </summary>
    internal static int[] Words(IElementType type, long count, Random random)
    {
        long bytes = type.ByteCount(count);
        var words = new int[(bytes + 3) / 4];
        var stored = MemoryMarshal.AsBytes(words.AsSpan());
        if (type.Unwritable is not null)
        {
            random.NextBytes(stored[..(int)bytes]);
            return words;
        }

        int unit = Math.Max(1, type.Description.UnitValues);
        int chunk = Math.Max(1, (1 << 16) / unit) * unit;
        var values = new float[(int)Math.Min(chunk, count)];
        for (long at = 0; at < count; at += chunk)
        {
            int n = (int)Math.Min(chunk, count - at);
            for (int i = 0; i < n; i++)
            {
                values[i] = (float)(random.NextDouble() * 2 - 1);
            }

            type.Write(values.AsSpan(0, n), stored.Slice((int)type.ByteCount(at), (int)type.ByteCount(n)));
        }

        return words;
    }

    /// <summary>
    /// A step's score from its cases (a proof's, a record's: <see cref="Decode"/> and <see cref="Prompt"/> of each type,
    /// agreeing, timed, with their shapes): the device's, or with <paramref name="cpu"/> the CPU's, in ns a weight value,
    /// summed over the types: each prompt product's time over its weight's values, plus its rows times the decoding
    /// product's over its own. Null where no type's step is whole.
    /// </summary>
    internal static double? Score(IReadOnlyList<ProvedCase> steps, bool cpu)
    {
        double score = 0;
        bool any = false;
        foreach (var prompt in steps)
        {
            if (prompt.Operation != Prompt || Timed(prompt, cpu) is not { } p)
            {
                continue;
            }

            foreach (var decode in steps)
            {
                if (decode.Operation == Decode && decode.Type == prompt.Type && Timed(decode, cpu) is { } d)
                {
                    score += (p.Ms / p.Values + p.Rows * d.Ms / d.Values) * 1e6;
                    any = true;
                    break;
                }
            }
        }

        return any ? score : null;
    }

    // A step case's time (ms a call) on its side, its rows and its weight's values, from its shape ("rows x n x k"); null
    // where it did not agree, was not timed or has no shape.
    private static (double Ms, int Rows, double Values)? Timed(ProvedCase step, bool cpu) =>
        step.Outcome == ProofOutcome.Agrees && (cpu ? step.CpuMs : step.DeviceMs) is { } ms && ms > 0 && step.Shape?.Split('x') is [var m, var n, var k]
        && int.TryParse(m, NumberStyles.None, CultureInfo.InvariantCulture, out int rows) && long.TryParse(n, NumberStyles.None, CultureInfo.InvariantCulture, out long outputs)
        && long.TryParse(k, NumberStyles.None, CultureInfo.InvariantCulture, out long inputs) && outputs * inputs > 0
            ? (ms, rows, (double)outputs * inputs)
            : null;

    /// <summary>
    /// A model step on one backend, timed its own way (the default's head to head, <see cref="DeviceProof.Fastest"/>): the
    /// step types' products as the proof's cases make them (x, the weight from seeded values, y, each shape at its own
    /// <see cref="Width"/>), each shape's timer (<see cref="Faster.OwnTimer"/>: run once, settled); <see cref="Sample"/> one
    /// round of each, as a score.
    /// </summary>
    internal sealed class Timers : IDisposable
    {
        private readonly List<Storage> _made = [];
        private readonly (Faster.OwnTimer Decode, double DecodeValues, Faster.OwnTimer Prompt, double PromptValues)[] _steps;

        public Timers(Backend backend, IReadOnlyList<IElementType> types, int seed)
        {
            ArgumentNullException.ThrowIfNull(backend);
            var random = new Random(seed);
            var steps = new List<(Faster.OwnTimer, double, Faster.OwnTimer, double)>();
            try
            {
                foreach (var type in Types(backend, types))
                {
                    var (decode, decodeValues) = Product(backend, type, 1, random);
                    var (prompt, promptValues) = Product(backend, type, PromptRows, random);
                    steps.Add((decode, decodeValues, prompt, promptValues));
                }
            }
            catch
            {
                Dispose();
                throw;
            }

            _steps = [.. steps];
        }

        // The timer of the step's product of `rows` rows of `type` (its operands made here) and its weight's values.
        private (Faster.OwnTimer Timer, double Values) Product(Backend backend, IElementType type, int rows, Random random)
        {
            var (n, k) = Width(backend, type, rows);
            var xs = new float[rows * k];
            for (int i = 0; i < xs.Length; i++)
            {
                xs[i] = (float)(random.NextDouble() * 2 - 1);
            }

            var x = Keep(backend.Allocate(xs.Length, zeroed: false));
            backend.Upload(xs, x);
            var words = Words(type, (long)n * k, random);
            var weight = Keep(backend.Allocate(type, (long)n * k, zeroed: false));
            backend.Upload(MemoryMarshal.Cast<int, float>(words.AsSpan()), weight);
            var y = Keep(backend.Allocate(rows * n, zeroed: true));
            return (new Faster.OwnTimer(backend, () => backend.StoredMatMul(x, weight, y, rows, n, k)), (double)n * k);
        }

        /// <summary>Whether the backend runs any step type.</summary>
        public bool Any => _steps.Length > 0;

        /// <summary>Whether the device's own clock times every product (else the host's, as the CPU's).</summary>
        public bool Clocked => _steps.All(s => s.Decode.Clocked && s.Prompt.Clocked);

        /// <summary>One round of each step type's products, as a score (ns a weight value, <see cref="Score"/>).</summary>
        public double Sample()
        {
            double score = 0;
            foreach (var (decode, decodeValues, prompt, promptValues) in _steps)
            {
                score += (prompt.Round() / promptValues + PromptRows * decode.Round() / decodeValues) * 1e6;
            }

            return score;
        }

        private Storage Keep(Storage storage)
        {
            _made.Add(storage);
            return storage;
        }

        public void Dispose()
        {
            foreach (var storage in _made)
            {
                storage.Release();
            }

            _made.Clear();
        }
    }
}
