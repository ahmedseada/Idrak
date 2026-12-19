// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Diagnostics;

namespace Idrak.Text.Generation;

/// <summary>
/// The library's advisor for an <see cref="ImageReader"/> ("image reader"): from a measured read's figures, the pages that
/// fit together (<see cref="ImageReaderOptions.MaxBatch"/>) and a float16 attention cache when it fits more of them
/// (<see cref="ImageReaderOptions.CacheFormat"/>). A figure the device does not report decides nothing.
/// </summary>
internal sealed class ImageReaderAdvisor : ISettingAdvisor<ImageReader>
{
    /// <summary>The advisor's name: "image reader".</summary>
    public const string AdvisorName = "image reader";

    /// <summary>The one advisor (it holds nothing).</summary>
    public static ImageReaderAdvisor Instance { get; } = new();

    public string Name => AdvisorName;

    public string Summary => "an image reader: from a measured read, the pages that fit together and a float16 cache when it fits more";

    public IEnumerable<SettingSuggestion> Suggest(AdviceSituation situation, ImageReader reader)
    {
        ArgumentNullException.ThrowIfNull(situation);
        ArgumentNullException.ThrowIfNull(reader);
        var backend = situation.Device.Backend;
        if (situation.Measured is not { Items: > 0, PeakAbove: > 0 } measured || backend.Hardware.MemoryBytes is not { } total)
        {
            yield break;
        }

        // What a page takes (its cache, activations, the encoder's work), and the room beyond the headroom kept free.
        string device = situation.Device.ToString();
        var options = reader.Options;
        long perPage = Math.Max(1, measured.PeakAbove / measured.Items);
        long room = measured.Available - (long)(Math.Clamp(situation.Headroom, 0, 1) * total);
        int fit = room >= 0 ? 1 + (int)Math.Min(1024, room / perPage) : 0;
        if (fit >= 2 && options.MaxBatch != fit)
        {
            yield return Suggestion(nameof(ImageReaderOptions.MaxBatch), Text(fit),
                $"{fit} pages fit together (ImageReader.ReadBatch): about {Mb(perPage)} MB a page, {Mb(room)} MB free beyond the headroom", device);
        }

        if (room >= 0 && options.CacheLayout is null && options.CacheFormat == KeyValueFormat.Float32 && measured.Positions > 0)
        {
            long cache = ModelMemory.KeyValueCacheBytes(reader.Model.Spec, measured.Positions, KeyValueLayouts.For(KeyValueFormat.Float32));
            int fitHalf = 1 + (int)Math.Min(1024, room / Math.Max(1, perPage - cache / 2));
            if (fitHalf > fit)
            {
                yield return Suggestion(nameof(ImageReaderOptions.CacheFormat), nameof(KeyValueFormat.Float16),
                    $"half the cache's {Mb(cache)} MB a page: {fitHalf} pages fit together instead of {fit} (the answers can change)", device);
            }
        }
    }

    private static SettingSuggestion Suggestion(string option, string value, string reason, string device) =>
        new(nameof(ImageReaderOptions) + "." + option, value, reason, device, AdvisorName);

    private static string Text(int value) => value.ToString(CultureInfo.InvariantCulture);

    private static string Mb(long bytes) => (bytes / 1048576.0).ToString("F0", CultureInfo.InvariantCulture);
}
