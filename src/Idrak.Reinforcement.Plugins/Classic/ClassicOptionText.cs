// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;

namespace Idrak.Reinforcement.Plugins.Classic;

// The classic kinds' options by key read from text (a run's EnvironmentOptions, the command line's --env-option): each
// kind's FromOptions is a switch over its own keys; these read one value, naming the kind, the key and what it takes.
internal static class ClassicOptionText
{
    public static int Whole(string kind, string key, string text, int min) =>
        int.TryParse(text.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int value) && value >= min
            ? value
            : throw new ArgumentException(string.Create(CultureInfo.InvariantCulture, $"The {kind} environment's option '{key}' is {text}: it takes a whole number of at least {min}."));

    public static double Real(string kind, string key, string text, double min = double.NegativeInfinity, double max = double.PositiveInfinity) =>
        double.TryParse(text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double value) && double.IsFinite(value) && value >= min && value <= max
            ? value
            : throw new ArgumentException(string.Create(CultureInfo.InvariantCulture,
                $"The {kind} environment's option '{key}' is {text}: it takes a finite number{(double.IsFinite(min) || double.IsFinite(max) ? $" from {min} to {max}" : "")}."));

    // Numbers separated by commas.
    public static double[] Reals(string kind, string key, string text, double min = double.NegativeInfinity)
    {
        var parts = text.Split(',', StringSplitOptions.TrimEntries);
        var values = new double[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            values[i] = Real(kind, key, parts[i], min);
        }

        return values;
    }

    public static bool Flag(string kind, string key, string text) =>
        text.Trim() switch
        {
            "1" => true,
            "0" => false,
            var t when bool.TryParse(t, out bool value) => value,
            _ => throw new ArgumentException($"The {kind} environment's option '{key}' is {text}: it takes true or false."),
        };

    // An option the kind does not take, refused naming those it does.
    public static ArgumentException Unknown(string kind, string key, string keys) =>
        new($"The {kind} environment does not take '{key}' (its options: {keys}).");

    // A value of blanks stands for the option's default.
    public static bool Blank(string text) => string.IsNullOrWhiteSpace(text);
}
