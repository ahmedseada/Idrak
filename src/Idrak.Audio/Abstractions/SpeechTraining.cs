// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Audio.Abstractions;

/// <summary>How a trainable speech model runs a training pass (<see cref="ICtcSpeechModel.Logits"/>, a sequence model's logits).</summary>
public sealed record SpeechForwardOptions
{
    /// <summary>Keep only each block's output and recompute the rest in the backward pass (activation checkpointing).</summary>
    public bool Checkpointing { get; init; }
}

/// <summary>
/// A speech model the speech trainer (<c>SpeechTrainer</c>) trains and saves, whatever its objective: a family's
/// recognizer implements it (the IdrakAudio plug-in's tasks do), so a model made by <c>SpeechModels.Create</c>, trained,
/// and read back by <c>SpeechModels.Load</c> is one kind of object throughout. The trainer knows nothing of the layers:
/// the model's <see cref="Objective"/> (a <see cref="SpeechTrainingObjectives"/> name) gives the loss and the decoding.
/// </summary>
public interface ITrainableSpeechModel : ISpeechRecognizer
{
    /// <summary>The architecture name its folder's config.json gives.</summary>
    string Architecture { get; }

    /// <summary>The <see cref="SpeechTrainingObjectives"/> name it trains with ("ctc", "seq2seq").</summary>
    string Objective { get; }

    /// <summary>The trained layers (their parameters, and training or evaluation mode).</summary>
    Module Network { get; }

    /// <summary>How sound becomes the features the model reads ([frames, mels] per utterance, no padding to a segment).</summary>
    IAudioFeatureExtractor Features { get; }

    /// <summary>The labels of <paramref name="text"/> (token ids, special ones aside), as the model is trained to read it.</summary>
    int[] Labels(string text);

    /// <summary>The text of a sequence of labels.</summary>
    string Text(ReadOnlySpan<int> labels);

    /// <summary>
    /// Writes the model as a folder <c>SpeechModels.Load</c> reads (config.json, the weights as safetensors, the tokenizer
    /// and the family's other files), the trained weights as they are now.
    /// <paramref name="types"/> chooses the weights' types: <see cref="Idrak.Models.SavedTypes.AsStored"/> (the default)
    /// writes each in the type its checkpoint stores it in (the masters of a bfloat16 checkpoint rounded back to bfloat16),
    /// <see cref="Idrak.Models.SavedTypes.AsHeld"/> as the model holds it (the masters whole: what a run's checkpoints write,
    /// so a resumed run continues from the very values), <see cref="Idrak.Models.SavedTypes.Float32"/> every one as float32.
    /// </summary>
    void Save(string folder, Idrak.Models.SavedTypes types = Idrak.Models.SavedTypes.AsStored);
}

/// <summary>
/// What a speech training objective does for the trainer: which utterances it can train on, the loss of a batch, and the
/// labels it reads for evaluation. A model names its own
/// (<see cref="ITrainableSpeechModel.Objective"/>).
/// </summary>
public interface ISpeechTrainingObjective
{
    /// <summary>Its name.</summary>
    string Name { get; }

    /// <summary>Whether <paramref name="model"/> is one it trains (CTC: an <see cref="ICtcSpeechModel"/>).</summary>
    bool Trains(ITrainableSpeechModel model);

    /// <summary>Whether an utterance of <paramref name="frames"/> feature frames and these labels can be trained on.</summary>
    bool Accepts(ITrainableSpeechModel model, int frames, int[] labels);

    /// <summary>Why the utterances <see cref="Accepts"/> refuses are left out, for the run's note ("give fewer steps than their labels need").</summary>
    string Refused { get; }

    /// <summary>
    /// The mean loss of a batch: features [batch, frames, mels] on the model's device (each utterance's frames first, zeros
    /// after), each utterance's frames and labels. An utterance's loss is the same in any batch.
    /// </summary>
    Tensor Loss(ITrainableSpeechModel model, Tensor features, IReadOnlyList<int> frames, IReadOnlyList<int[]> labels, SpeechForwardOptions forward);

    /// <summary>Each utterance's labels as the model reads them (gradients off), for scoring against its transcript.</summary>
    IReadOnlyList<int[]> Decode(ITrainableSpeechModel model, Tensor features, IReadOnlyList<int> frames, string decoder, int beamWidth);
}

/// <summary>
/// The speech training objectives. The library's (Idrak.Audio): "ctc" (<see cref="Idrak.Audio.CtcObjective"/>:
/// PyTorch's CTC loss over an <see cref="ICtcSpeechModel"/>'s head, CtcDecoders for evaluation) and "seq2seq"
/// (<see cref="Idrak.Audio.Seq2SeqObjective"/>: an <see cref="ISequenceSpeechModel"/>'s decoder read with teacher forcing,
/// each utterance's mean token cross-entropy; greedy or beam generation for evaluation), picked by name (<see cref="Of"/>).
/// </summary>
public static class SpeechTrainingObjectives
{
    /// <summary>"ctc".</summary>
    public const string Ctc = "ctc";

    /// <summary>"seq2seq".</summary>
    public const string Seq2Seq = "seq2seq";

    private static readonly ISpeechTrainingObjective CtcObjective = new Idrak.Audio.CtcObjective();
    private static readonly ISpeechTrainingObjective Seq2SeqObjective = new Idrak.Audio.Seq2SeqObjective();

    /// <summary>The library's names, in order: ctc, seq2seq.</summary>
    public static IReadOnlyList<string> Names { get; } = Array.AsReadOnly([Ctc, Seq2Seq]);

    /// <summary>The library's speech training objective <paramref name="name"/> (ctc, seq2seq, case ignored).</summary>
    /// <exception cref="ArgumentException">Another name: not registered, the message naming the library's.</exception>
    public static ISpeechTrainingObjective Of(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        return string.Equals(name, Ctc, StringComparison.OrdinalIgnoreCase) ? CtcObjective
            : string.Equals(name, Seq2Seq, StringComparison.OrdinalIgnoreCase) ? Seq2SeqObjective
            : throw new ArgumentException($"The speech training objective '{name}' is not registered (the library's: {Ctc}, {Seq2Seq}).", nameof(name));
    }
}

/// <summary>
/// A speech recognizer with a CTC head, trained with the "ctc" objective (<see cref="Idrak.Audio.CtcObjective"/>): the
/// IdrakAudio plug-in's "ctc" task is one.
/// </summary>
public interface ICtcSpeechModel : ITrainableSpeechModel
{
    /// <inheritdoc />
    string ITrainableSpeechModel.Objective => SpeechTrainingObjectives.Ctc;

    /// <summary>The head's classes: the labels and the blank.</summary>
    int Classes { get; }

    /// <summary>The blank class.</summary>
    int Blank { get; }

    /// <summary>The steps the head gives for <paramref name="frames"/> feature frames (after the model's subsampling).</summary>
    int StepsFor(int frames);

    /// <summary>
    /// The head's logits for a batch of features [batch, frames, mels] on <see cref="ISpeechRecognizer.Device"/>, each
    /// utterance's frames first and zeros after them (<paramref name="frames"/> gives how many are its own): [batch, steps,
    /// classes], an utterance's steps past <see cref="StepsFor"/> of its frames not read. An utterance gives the same logits
    /// in any batch (its padding is not attended to).
    /// </summary>
    Tensor Logits(Tensor features, IReadOnlyList<int> frames, SpeechForwardOptions? options = null);
}

/// <summary>
/// A speech recognizer that reads the sound with an encoder and writes the text with a decoder attending to it, trained
/// with the "seq2seq" objective (<see cref="Idrak.Audio.Seq2SeqObjective"/>): the decoder reads the start token and an
/// utterance's labels and is taught each next label and then the end token. The IdrakAudio plug-in's "seq2seq" task is one.
/// </summary>
public interface ISequenceSpeechModel : ITrainableSpeechModel
{
    /// <inheritdoc />
    string ITrainableSpeechModel.Objective => SpeechTrainingObjectives.Seq2Seq;

    /// <summary>The decoder's vocabulary (the head's outputs): the labels and the start and end tokens.</summary>
    int Vocabulary { get; }

    /// <summary>The token the decoder starts from.</summary>
    int StartToken { get; }

    /// <summary>The token that ends a text.</summary>
    int EndToken { get; }

    /// <summary>The decoder's positions: the start token, the labels and the end token fit in them (labels at most this less 1).</summary>
    int MaxPositions { get; }

    /// <summary>The encoder's steps for <paramref name="frames"/> feature frames (each utterance's memory length).</summary>
    int StepsFor(int frames);

    /// <summary>
    /// The encoder's output for a batch of features [batch, frames, mels] on <see cref="ISpeechRecognizer.Device"/>, each
    /// utterance's frames first and zeros after them: [batch, steps, width], utterance n's first <see cref="StepsFor"/> of
    /// its frames its own (the same in any batch), the rest padding the decoder does not attend to.
    /// </summary>
    Tensor Encode(Tensor features, IReadOnlyList<int> frames, SpeechForwardOptions? options = null);

    /// <summary>
    /// The decoder's last hidden states (before the head) for <paramref name="tokens"/> [batch, length] (token ids as floats)
    /// over <paramref name="memory"/> [batch, steps, width], sequence n attending to its first <paramref name="steps"/>[n]
    /// memory positions: [batch, length, decoder width]. Each position sees the tokens up to it only.
    /// </summary>
    Tensor Hidden(Tensor tokens, Tensor memory, IReadOnlyList<int> steps);

    /// <summary>The head: hidden states [rows, decoder width] to logits [rows, <see cref="Vocabulary"/>].</summary>
    Tensor Head(Tensor hidden);

    /// <summary>
    /// The labels the decoder writes for one utterance's memory [1, steps, width] (its own steps, no padding), from the start
    /// token to the end token (neither returned): greedy for one beam, else a beam search of <paramref name="beams"/>.
    /// </summary>
    int[] Generate(Tensor memory, int beams, CancellationToken cancellationToken = default);
}
