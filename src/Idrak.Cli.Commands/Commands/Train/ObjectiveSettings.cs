// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Cli.Shared;
using Idrak.Vision;
using Idrak.Vision.Abstractions;

namespace Idrak.Cli.Commands.Train;

/// <summary>
/// A detector's objective as <c>idrak train --objective</c> writes it: "KEY=VALUE, ...", each key one setting of
/// <see cref="DetectionObjectiveOptions"/> (its matcher's, its losses' or its own); a key left out keeps its default.
/// </summary>
internal static class ObjectiveSettings
{
    // Each key with what it sets; the values are checked as they are read.
    private static readonly (string Key, Func<DetectionObjectiveOptions, string, DetectionObjectiveOptions> Set)[] Keys =
    [
        ("match-on", (o, v) => o with { MatchOn = Name<DetectionMatchBoxes>("match-on", v) }),
        ("positive", (o, v) => o with { Match = o.Match with { PositiveThreshold = Number("positive", v) } }),
        ("negative", (o, v) => o with { Match = o.Match with { NegativeThreshold = Number("negative", v) } }),
        ("low-quality", (o, v) => o with { Match = o.Match with { AllowLowQuality = Flag("low-quality", v) } }),
        ("candidates", (o, v) => o with { Match = o.Match with { Candidates = Count("candidates", v) } }),
        ("quality-share", (o, v) => o with { Match = o.Match with { QualityShare = Number("quality-share", v) } }),
        ("score-power", (o, v) => o with { Match = o.Match with { ScorePower = Number("score-power", v) } }),
        ("overlap-power", (o, v) => o with { Match = o.Match with { OverlapPower = Number("overlap-power", v) } }),
        ("center-inside", (o, v) => o with { Match = o.Match with { CenterInside = Flag("center-inside", v) } }),
        ("class-loss", (o, v) => o with
        {
            ClassLoss = VisionLosses.Names.FirstOrDefault(n => n.Equals(v, StringComparison.OrdinalIgnoreCase) && VisionLosses.Get(n).Target == VisionLossTarget.Classes)
                ?? throw new UsageException($"--objective class-loss={v}: use {string.Join(", ", VisionLosses.Names.Where(n => VisionLosses.Get(n).Target == VisionLossTarget.Classes))}."),
        }),
        ("class-alpha", (o, v) => o with { Losses = o.Losses with { Alpha = Number("class-alpha", v) } }),
        ("class-gamma", (o, v) => o with { Losses = o.Losses with { Gamma = Number("class-gamma", v) } }),
        ("box-weight", (o, v) => o with { BoxWeight = Weight("box-weight", v) }),
        ("class-weight", (o, v) => o with { ClassWeight = Weight("class-weight", v) }),
        ("objectness-weight", (o, v) => o with { ObjectnessWeight = Weight("objectness-weight", v) }),
        ("objectness-balance", (o, v) => o with { ObjectnessBalance = Name<ObjectnessBalance>("objectness-balance", v) }),
        ("objectness-alpha", (o, v) => o with { ObjectnessAlpha = Number("objectness-alpha", v) }),
        ("objectness-gamma", (o, v) => o with { ObjectnessGamma = Weight("objectness-gamma", v) }),
    ];

    /// <summary>Whether <paramref name="text"/> sets what only the "iou-threshold" matcher reads: it then means that one.</summary>
    public static bool ByThreshold(string? text) => (text ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
        .Any(part => part.Split('=')[0].TrimEnd().ToLowerInvariant() is "positive" or "negative" or "low-quality");

    /// <summary><paramref name="start"/> with the settings <paramref name="text"/> gives (null: none).</summary>
    /// <exception cref="UsageException">A key that is none, or a value it does not take.</exception>
    public static DetectionObjectiveOptions Read(string? text, DetectionObjectiveOptions start)
    {
        foreach (string part in (text ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int at = part.IndexOf('=');
            string key = at < 0 ? part : part[..at].Trim();
            var setting = Keys.FirstOrDefault(k => k.Key.Equals(key, StringComparison.OrdinalIgnoreCase));
            if (setting.Set is null || at < 0)
            {
                throw new UsageException($"--objective {part}: write KEY=VALUE, KEY one of {string.Join(", ", Keys.Select(k => k.Key))}.");
            }

            start = setting.Set(start, part[(at + 1)..].Trim());
        }

        return start.Match.NegativeThreshold <= start.Match.PositiveThreshold ? start
            : throw new UsageException($"--objective: negative ({start.Match.NegativeThreshold.ToString(CultureInfo.InvariantCulture)}) is at most positive ({start.Match.PositiveThreshold.ToString(CultureInfo.InvariantCulture)}).");
    }

    private static float Number(string key, string value) => float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out float v) && float.IsFinite(v) ? v
        : throw new UsageException($"--objective {key}={value}: a number is needed.");

    private static float Weight(string key, string value) => Number(key, value) is >= 0 and var v ? v : throw new UsageException($"--objective {key}={value}: a number of at least 0 is needed.");

    private static int Count(string key, string value) => int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) && v > 0 ? v
        : throw new UsageException($"--objective {key}={value}: a whole number of at least 1 is needed.");

    private static bool Flag(string key, string value) => value.ToLowerInvariant() switch
    {
        "true" or "yes" or "1" => true,
        "false" or "no" or "0" => false,
        _ => throw new UsageException($"--objective {key}={value}: true or false."),
    };

    private static T Name<T>(string key, string value) where T : struct, Enum => Enum.TryParse<T>(value, ignoreCase: true, out var v) && Enum.IsDefined(v) && !char.IsAsciiDigit(value[0]) ? v
        : throw new UsageException($"--objective {key}={value}: use {string.Join(", ", Enum.GetNames<T>()).ToLowerInvariant()}.");
}
