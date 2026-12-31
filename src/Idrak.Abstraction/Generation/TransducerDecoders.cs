// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Generation;

/// <summary>What a prediction network gives for one label a row (<see cref="ITransducerModel.Predict"/>).</summary>
/// <param name="Output">Its output, [rows, width], as the joint network reads it.</param>
/// <param name="States">Its states after the label, laid out as <see cref="ITransducerModel.Start"/> gives them.</param>
public readonly record struct TransducerPrediction(Tensor Output, IReadOnlyList<Tensor> States);

/// <summary>
/// The parts of a transducer (Graves 2012) a decoder runs: a prediction network that reads the labels written so far, one at
/// a time, from states of its own, and a joint network that scores, for one step of an encoder's output and one prediction,
/// the next label or the blank (go on to the next step), and with <see cref="Durations"/> also how many steps to go on. The
/// encoder is not among them: its output is what <see cref="TransducerDecoders"/> decodes.
/// <para>
/// Rows are sequences, or readings of one kept side by side: any number of them, a different one each call. The tensors a
/// call returns belong to the decoder, which releases them.
/// </para>
/// </summary>
public interface ITransducerModel
{
    /// <summary>The classes the joint network scores, the blank among them.</summary>
    int Classes { get; }

    /// <summary>The class that writes nothing.</summary>
    int Blank { get; }

    /// <summary>The label the prediction network reads before the first one: the blank unless it has one of its own.</summary>
    int StartLabel => Blank;

    /// <summary>
    /// How many encoder steps each duration class goes on, in the order the joint network scores them after the classes; empty
    /// for a transducer without durations (the blank goes on one step, a label none).
    /// </summary>
    IReadOnlyList<int> Durations => [];

    /// <summary>The prediction network's states before any label for <paramref name="rows"/> rows: each [rows, …], two-dimensional.</summary>
    IReadOnlyList<Tensor> Start(int rows);

    /// <summary>One label a row (<paramref name="labels"/>) through the prediction network from <paramref name="states"/>, which it does not write to.</summary>
    TransducerPrediction Predict(ReadOnlySpan<int> labels, IReadOnlyList<Tensor> states);

    /// <summary>
    /// The joint network's scores before any softmax, [rows, steps, <see cref="Classes"/> + <see cref="Durations"/>]: of
    /// <paramref name="encoded"/> [rows, steps, features], some of the encoder's steps for each row, each with the row's
    /// <paramref name="predicted"/> [rows, width].
    /// </summary>
    Tensor Join(Tensor encoded, Tensor predicted);
}

/// <summary>One reading of a sequence by a transducer: its labels, where each was written, and its log-probability.</summary>
/// <param name="Labels">The labels, in order.</param>
/// <param name="Steps">The encoder step each label was written at.</param>
/// <param name="Durations">The encoder steps each label goes on (0 for a transducer without durations).</param>
/// <param name="LabelLogProbabilities">The log-probability of each label where it was written.</param>
/// <param name="LogProbability">The log-probability of the path (its labels, blanks and durations) for "greedy"; summed over the paths the beam kept that read the same for "beam".</param>
public sealed record TransducerHypothesis(int[] Labels, int[] Steps, int[] Durations, float[] LabelLogProbabilities, float LogProbability);

/// <summary>What a transducer decoder is asked for.</summary>
public sealed record TransducerDecodeOptions
{
    /// <summary>
    /// The labels written at one encoder step before the decoder goes on to the next one whatever the network says (default
    /// 10): a network that would write for ever at one step ends.
    /// </summary>
    public int MaxSymbolsPerStep { get; init; } = 10;

    /// <summary>How many readings to return for each sequence, the most likely first (default 1; "greedy" has one).</summary>
    public int Results { get; init; } = 1;

    /// <summary>The readings a beam search keeps at each encoder step (default 4).</summary>
    public int BeamWidth { get; init; } = 4;

    /// <summary>The labels that extend each reading in a beam search: the most likely ones (null: one more than the beam).</summary>
    public int? TopClasses { get; init; }

    /// <summary>
    /// Orders a beam search's readings by their log-probability over their labels' count to this power (default 0: by the
    /// log-probability itself, which favours short readings; 1: by the average a label).
    /// </summary>
    public float LengthPenalty { get; init; }

    /// <summary>
    /// The encoder steps "greedy" scores ahead in one run of the joint network: steps that turn out blank cost no run of their
    /// own. 0 (the default) follows how many steps a label takes in what was decoded so far. The reading is the same.
    /// </summary>
    public int StepsAtOnce { get; init; }
}

/// <summary>A transducer decoder, registered by its <see cref="IKind.Name"/> in <see cref="TransducerDecoders"/>.</summary>
public interface ITransducerDecoder : IKind
{
    /// <summary>
    /// Reads <paramref name="encoded"/> [batch, steps, features], sequence n its first <paramref name="lengths"/>[n] steps, with
    /// <paramref name="model"/>: for each sequence its readings, the most likely first.
    /// </summary>
    IReadOnlyList<TransducerHypothesis>[] Decode(ITransducerModel model, Tensor encoded, IReadOnlyList<int> lengths, TransducerDecodeOptions options);
}

/// <summary>
/// The transducer decoders, by name: the library registers "greedy" (the most likely class at each step, and the most likely
/// duration) and "beam" (readings kept side by side a step at a time, the paths that read the same summed). Both take a
/// batch, whose sequences share every run of the networks, and give the step of every label. Register a decoder of your own (a
/// language model beside it) under a new name, or under a built-in name to replace it: the built-in stays behind it until
/// <see cref="Unregister"/>.
/// </summary>
public static class TransducerDecoders
{
    /// <summary>"greedy": the most likely class at each step.</summary>
    public const string Greedy = "greedy";

    /// <summary>"beam": a beam search, a step at a time.</summary>
    public const string Beam = "beam";

    private static readonly KindTable<ITransducerDecoder> Registry = BuiltIn();

    private static KindTable<ITransducerDecoder> BuiltIn()
    {
        var table = new KindTable<ITransducerDecoder>(nameof(TransducerDecoders), "Transducer decoder", "add it with TransducerDecoders.Register", Guard, StringComparer.Ordinal);
        table.RegisterDefault(new BuiltInDecoder(Greedy, "the most likely class at each step, and the most likely duration", TransducerDecoding.Greedy));
        table.RegisterDefault(new BuiltInDecoder(Beam, "a beam search a step at a time, the paths that read the same summed", TransducerDecoding.BeamSearch));
        return table;
    }

    /// <summary>Registers <paramref name="decoder"/> under its <see cref="IKind.Name"/>; under a built-in name it replaces the library's, which stays behind it (see <see cref="SetPolicy"/>).</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(ITransducerDecoder decoder) => Registry.Register(decoder, System.Reflection.Assembly.GetCallingAssembly());

    /// <summary>Removes the app's decoder <paramref name="name"/> (a built-in name gets the library's back); false when the app registered none.</summary>
    public static bool Unregister(string name) => Registry.Unregister(name);

    /// <summary>The registered decoder names.</summary>
    public static IReadOnlyCollection<string> Names => Registry.Names;

    /// <summary>The decoder <paramref name="name"/>; an app's, guarded by its <see cref="SetPolicy">policy</see>.</summary>
    /// <exception cref="NotRegisteredException">None is registered under the name.</exception>
    public static ITransducerDecoder Get(ReadOnlySpan<char> name) => Registry.Get(name);

    /// <summary>The library's decoder <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static ITransducerDecoder? Default(string name) => Registry.Default(name);

    /// <summary>Who registered the decoder <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Registry.Origin(name);

    /// <summary>
    /// What happens when the app's decoder <paramref name="name"/> fails (<see cref="SlotPolicy.Throw"/> unless set: the error
    /// reaches the caller; <see cref="SlotPolicy.FallBack"/> retries on the library's), or whether it only runs beside the
    /// library's (<see cref="SlotPolicy.Shadow"/>: the library's answers, the readings are compared).
    /// </summary>
    public static void SetPolicy(string name, SlotPolicy policy, double shadowRate = Slot.DefaultShadowRate) => Registry.SetPolicy(name, policy, shadowRate);

    /// <summary>
    /// Decodes a batch, <paramref name="encoded"/> [batch, steps, features] as the joint network reads the encoder's output
    /// (projected by the caller, once), with the decoder <paramref name="name"/>: sequence n reads its first
    /// <paramref name="lengths"/>[n] steps (all of them when null). One list of readings for each sequence. Nothing is recorded.
    /// </summary>
    /// <exception cref="ArgumentException">The shapes, the lengths, the model's classes or the options do not fit.</exception>
    public static IReadOnlyList<TransducerHypothesis>[] Decode(ITransducerModel model, Tensor encoded, IReadOnlyList<int>? lengths = null, string name = Greedy,
        TransducerDecodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(encoded);
        options ??= new();
        if (encoded.Rank != 3)
        {
            throw new ArgumentException($"Transducer decoding takes an encoder's output [batch, steps, features], not {Tensor.FormatShape(encoded.Shape)}.", nameof(encoded));
        }

        int batch = encoded.Shape[0], steps = encoded.Shape[1];
        if (lengths is not null && (lengths.Count != batch || lengths.Any(l => (uint)l > (uint)steps)))
        {
            throw new ArgumentException($"Transducer decoding needs a length in [0, {steps}] for each of the {batch} sequences.", nameof(lengths));
        }

        if ((uint)model.Blank >= (uint)model.Classes || model.Durations.Any(d => d < 0))
        {
            throw new ArgumentException($"A transducer's blank is among its {model.Classes} classes and its durations are not negative; got blank {model.Blank} and durations {string.Join(", ", model.Durations)}.", nameof(model));
        }

        if (options.MaxSymbolsPerStep < 1 || options.Results < 1 || options.BeamWidth < 1 || options.TopClasses is < 1 || options.StepsAtOnce < 0 || !float.IsFinite(options.LengthPenalty))
        {
            throw new ArgumentException($"Transducer decoding needs at least one label a step, result, beam entry and class; got {options}.", nameof(options));
        }

        using var noGrad = Autograd.NoGrad();
        return Get(name).Decode(model, encoded, lengths ?? [.. Enumerable.Repeat(steps, batch)], options);
    }

    private static ITransducerDecoder Guard(Slot slot, ITransducerDecoder app, ITransducerDecoder library) => new GuardedDecoder(slot, app, library);

    // A library decoder.
    private sealed class BuiltInDecoder(string name, string summary,
        Func<ITransducerModel, Tensor, IReadOnlyList<int>, TransducerDecodeOptions, IReadOnlyList<TransducerHypothesis>[]> decode) : ITransducerDecoder
    {
        public string Name => name;

        public string Summary => summary;

        public IReadOnlyList<TransducerHypothesis>[] Decode(ITransducerModel model, Tensor encoded, IReadOnlyList<int> lengths, TransducerDecodeOptions options) =>
            decode(model, encoded, lengths, options);
    }

    // An app's decoder under its policy: Throw and FallBack per call; Shadow answers with the library's and compares the labels.
    private sealed class GuardedDecoder(Slot slot, ITransducerDecoder app, ITransducerDecoder library) : ITransducerDecoder
    {
        public string Name => app.Name;

        public string Summary => app.Summary;

        public IReadOnlyList<TransducerHypothesis>[] Decode(ITransducerModel model, Tensor encoded, IReadOnlyList<int> lengths, TransducerDecodeOptions options) =>
            slot.Call(() => app.Decode(model, encoded, lengths, options), () => library.Decode(model, encoded, lengths, options), (a, b) =>
                Read(a) is var x && Read(b) is var y && x == y ? null : $"labels [{x}] and [{y}]");

        private static string Read(IReadOnlyList<TransducerHypothesis>[] readings) =>
            string.Join(" / ", readings.Select(r => string.Join(" | ", r.Select(h => string.Join(",", h.Labels)))));
    }
}
