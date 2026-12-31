// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Formats;

namespace Idrak.Audio.Abstractions;

/// <summary>
/// A network that turns sound codes into sound: a model writes a row of code indices for each short frame of time, one for
/// each of <see cref="Codebooks"/> tables, and this reads the rows back as samples. It is to codes what an
/// <see cref="IVocoder"/> is to a spectrogram. <see cref="SoundCodeDecoders.Decode"/> decodes a long sound in pieces and
/// <see cref="SoundCodeStream"/> one that is still being written, with memory that follows the piece.
/// </summary>
public interface ISoundCodeDecoder : IDisposable
{
    /// <summary>The family name it is registered under in <see cref="SoundCodeDecoders"/>.</summary>
    string Name { get; }

    /// <summary>The device it runs on.</summary>
    Device Device { get; }

    /// <summary>The rate of the sound it makes.</summary>
    int SampleRate { get; }

    /// <summary>The codes of a frame, one a table.</summary>
    int Codebooks => CodebookSizes.Count;

    /// <summary>Each table's codes: 0 to one less than its size.</summary>
    IReadOnlyList<int> CodebookSizes { get; }

    /// <summary>The samples a frame makes.</summary>
    int SamplesPerFrame { get; }

    /// <summary>The frames of a second of sound.</summary>
    double FrameRate => SampleRate / (double)SamplesPerFrame;

    /// <summary>
    /// The frames before a frame that its samples are made from: what a piece is decoded with, before it, to give the samples
    /// of a whole pass. A network that reads its whole past gives those a listener cannot tell apart, by its author's choice.
    /// </summary>
    int LeftContextFrames { get; }

    /// <summary>The frames after a frame that its samples are made from; 0 for a network that reads only the past, which speaks as soon as a frame is written.</summary>
    int RightContextFrames { get; }

    /// <summary>
    /// The sound of <paramref name="codes"/>, <see cref="Codebooks"/> for each frame, frame after frame: one channel at
    /// <see cref="SampleRate"/>, frames × <see cref="SamplesPerFrame"/> samples, in one pass.
    /// </summary>
    /// <exception cref="ArgumentException">Not whole frames, or a code outside its table.</exception>
    AudioData Decode(ReadOnlySpan<int> codes, CancellationToken cancellationToken = default);
}

/// <summary>What a sound code family reads a checkpoint from (<see cref="ISoundCodeFamily.Read"/>).</summary>
/// <param name="Config">The model's config.json.</param>
/// <param name="Tensors">The checkpoint's tensors by their stored names, open while reading (do not keep it).</param>
/// <param name="Folder">The model folder.</param>
/// <param name="Notes">Append anything approximated.</param>
public sealed record SoundCodeCheckpoint(JsonObject Config, ITensorStore Tensors, string Folder, List<string> Notes);

/// <summary>How a sound code decoder is loaded.</summary>
public sealed record SoundCodeLoadOptions
{
    /// <summary>The device it runs on; null: <see cref="Device.Default"/>.</summary>
    public Device? Device { get; init; }

    /// <summary>The family to read the folder with; null: the one config.json names ("architectures" or "model_type"), else the first registered that recognises it.</summary>
    public string? Family { get; init; }
}

/// <summary>A family of networks that turn sound codes into sound: how its checkpoints are recognised and read. Registered in <see cref="SoundCodeDecoders"/>.</summary>
public interface ISoundCodeFamily
{
    /// <summary>The name it is registered under.</summary>
    string Name { get; }

    /// <summary>Whether <paramref name="config"/> (a config.json naming no architecture) is one of its checkpoints.</summary>
    bool Recognizes(JsonObject config);

    /// <summary>Reads the checkpoint into a decoder on the options' device.</summary>
    /// <exception cref="InvalidDataException">A tensor or setting is missing or disagrees with the configuration.</exception>
    ISoundCodeDecoder Read(SoundCodeCheckpoint checkpoint, SoundCodeLoadOptions options);
}

/// <summary>
/// The networks that turn sound codes into sound, by family name (ordinal), beside the <see cref="Vocoders"/> for
/// spectrograms. The library registers none: codes mean something only to the trained network they were written for, so there
/// is no default to fall back to, and one that is not registered is refused naming this registry. The parts such a network is
/// built from are in the library: <see cref="Idrak.Layers.ResidualCodebooks"/> and <see cref="Idrak.Layers.SplitResidualCodebooks"/>
/// (the code tables), <see cref="Idrak.Layers.Snake"/> (the activation).
/// </summary>
public static class SoundCodeDecoders
{
    private static readonly SlotTable<string, ISoundCodeFamily> Registry = new(nameof(SoundCodeDecoders), comparer: StringComparer.Ordinal,
        unguarded: "codes mean something only to the network they were written for, so two registrations cannot be mixed");

    /// <summary>Registers <paramref name="family"/> under its <see cref="ISoundCodeFamily.Name"/>.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(ISoundCodeFamily family)
    {
        ArgumentNullException.ThrowIfNull(family);
        ArgumentException.ThrowIfNullOrEmpty(family.Name);
        Registry.Register(family.Name, family, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's family <paramref name="name"/>; false when the app registered none.</summary>
    public static bool Unregister(string name) => Registry.Unregister(name);

    /// <summary>The registered names.</summary>
    public static IReadOnlyCollection<string> Names => Registry.Keys;

    /// <summary>The family registered as <paramref name="name"/>, or null.</summary>
    public static ISoundCodeFamily? Find(string name) => Registry.Find(name);

    /// <summary>The family registered as <paramref name="name"/>.</summary>
    /// <exception cref="NotSupportedException">None is; the message names <see cref="Register"/>.</exception>
    public static ISoundCodeFamily Get(string name) => Registry.Find(name) ?? throw NotRegistered(name);

    /// <summary>The library's family <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static ISoundCodeFamily? Default(string name) => Registry.Default(name);

    /// <summary>Who registered the family <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Registry.Origin(name);

    /// <summary>
    /// Loads the decoder at <paramref name="path"/> (a folder with config.json and a checkpoint a registered
    /// <see cref="CheckpointFormats"/> format opens; often a folder within a speaking model's): through the options' family,
    /// the one config.json names, or the first registered that recognises config.json.
    /// </summary>
    /// <exception cref="FileNotFoundException">There is no config.json.</exception>
    /// <exception cref="NotSupportedException">No registered family reads it; the message names those registered.</exception>
    public static ISoundCodeDecoder Load(string path, SoundCodeLoadOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        options ??= new SoundCodeLoadOptions();
        var format = CheckpointFormats.For(path);
        string folder = format.Prepare(path);
        var config = ModelFolder.Config(folder);
        string? named = options.Family ?? ModelFolder.Architecture(config);
        var family = (named is null ? null : Registry.Find(named))
            ?? (options.Family is null ? Registry.Values.FirstOrDefault(f => f.Recognizes(config)) : null)
            ?? throw NotRegistered(named ?? $"for {folder}");
        using var tensors = format.Open(folder);
        return family.Read(new SoundCodeCheckpoint(config, tensors, Path.GetFullPath(folder), []), options);
    }

    /// <summary>
    /// The sound of <paramref name="codes"/> (<see cref="ISoundCodeDecoder.Codebooks"/> for each frame, frame after frame) in
    /// pieces of <paramref name="pieceSeconds"/>, each decoded with the frames around it that its samples are made from, so
    /// the device's memory follows the piece and not the sound. 0: one pass. A piece the device's memory cannot hold is halved.
    /// </summary>
    /// <exception cref="ArgumentException">Not whole frames, or a code outside its table.</exception>
    public static AudioData Decode(ISoundCodeDecoder decoder, ReadOnlySpan<int> codes, double pieceSeconds, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(decoder);
        ArgumentOutOfRangeException.ThrowIfNegative(pieceSeconds);
        int frames = Frames(decoder, codes);
        if (frames == 0 || pieceSeconds == 0)
        {
            return frames == 0 ? new AudioData([], 1, decoder.SampleRate) : Checked(decoder, codes, frames, cancellationToken);
        }

        int piece = (int)Math.Clamp(pieceSeconds * decoder.FrameRate, 1, frames);
        int k = decoder.Codebooks, each = decoder.SamplesPerFrame, left = decoder.LeftContextFrames, right = decoder.RightContextFrames;
        var samples = new float[checked(frames * each)];
        for (int start = 0; start < frames;)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int count = Math.Min(piece, frames - start), from = Math.Max(0, start - left), to = Math.Min(frames, start + count + right);
            try
            {
                Checked(decoder, codes[(from * k)..(to * k)], to - from, cancellationToken).Channel(0).Slice((start - from) * each, count * each).CopyTo(samples.AsSpan(start * each));
                start += count;
            }
            catch (ResourceLimitExceededException) when (count > 1)
            {
                piece = count / 2;                                               // short of device memory: smaller pieces, the same samples
            }
        }

        return new AudioData(samples, 1, decoder.SampleRate);
    }

    /// <summary>The frames <paramref name="codes"/> hold, every code in its table.</summary>
    internal static int Frames(ISoundCodeDecoder decoder, ReadOnlySpan<int> codes)
    {
        int k = decoder.Codebooks;
        if (codes.Length % k != 0)
        {
            throw new ArgumentException($"{codes.Length} codes are not whole frames of {k} (one for each code table of '{decoder.Name}').", nameof(codes));
        }

        for (int i = 0; i < codes.Length; i++)
        {
            if ((uint)codes[i] >= (uint)decoder.CodebookSizes[i % k])
            {
                throw new ArgumentException($"Code {codes[i]} of frame {i / k} is not in code table {i % k} of '{decoder.Name}', whose codes are 0 to {decoder.CodebookSizes[i % k] - 1}.", nameof(codes));
            }
        }

        return codes.Length / k;
    }

    /// <summary>One pass, its length checked: a piece is cut from it by frames.</summary>
    internal static AudioData Checked(ISoundCodeDecoder decoder, ReadOnlySpan<int> codes, int frames, CancellationToken cancellationToken)
    {
        var audio = decoder.Decode(codes, cancellationToken);
        return audio.Channels == 1 && audio.Length == frames * decoder.SamplesPerFrame && audio.SampleRate == decoder.SampleRate ? audio
            : throw new InvalidOperationException($"The sound code decoder '{decoder.Name}' made {audio.Length} samples in {audio.Channels} channel(s) at {audio.SampleRate} Hz of {frames} frames; "
                + $"it says {decoder.SamplesPerFrame} a frame, one channel, {decoder.SampleRate} Hz.");
    }

    internal static NotRegisteredException NotRegistered(string name) =>
        new(nameof(SoundCodeDecoders), name, Registry.Keys,
            $"Sound code decoder '{name}' is not registered (registered: {(Registry.Keys.Count == 0 ? "none" : string.Join(", ", Registry.Keys))}); "
            + "register it with SoundCodeDecoders.Register (a plug-in or the app that brings the trained network; the library has none of its own).");
}

/// <summary>
/// The sound of codes that are still being written: <see cref="Append"/> takes frames as a model writes them and gives the
/// samples that are ready, <see cref="Finish"/> the rest; joined they are the samples of
/// <see cref="SoundCodeDecoders.Decode"/>. It keeps the frames it still needs, no more, so its memory does not grow with the
/// sound. One sound at a time; <see cref="Finish"/> makes it ready for the next.
/// </summary>
public sealed class SoundCodeStream
{
    private readonly ISoundCodeDecoder _decoder;
    private readonly List<int> _codes = [];                                      // the context before the next frame, and the frames after it
    private readonly int _piece, _first;
    private int _context;                                                        // frames of _codes already made into sound
    private long _made;

    /// <summary>
    /// Decodes with <paramref name="decoder"/> (which stays the caller's) each time <paramref name="pieceFrames"/> frames are
    /// ready: small pieces are heard sooner and cost more, since each is decoded with the frames around it. The first piece may
    /// be smaller (<paramref name="firstPieceFrames"/>; null: like the others).
    /// </summary>
    public SoundCodeStream(ISoundCodeDecoder decoder, int pieceFrames, int? firstPieceFrames = null)
    {
        ArgumentNullException.ThrowIfNull(decoder);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(pieceFrames);
        if (firstPieceFrames is { } first)
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(first, nameof(firstPieceFrames));
        }

        (_decoder, _piece, _first) = (decoder, pieceFrames, firstPieceFrames ?? pieceFrames);
    }

    /// <summary>The frames made into sound so far.</summary>
    public long Frames => _made;

    /// <summary>Takes the next frames (<see cref="ISoundCodeDecoder.Codebooks"/> codes each) and gives the sound that is ready, or null when none is yet.</summary>
    /// <exception cref="ArgumentException">Not whole frames, or a code outside its table.</exception>
    public AudioData? Append(ReadOnlySpan<int> codes, CancellationToken cancellationToken = default)
    {
        SoundCodeDecoders.Frames(_decoder, codes);
        _codes.AddRange(codes);
        List<float>? samples = null;
        AudioData? one = null;
        while (Pending - _decoder.RightContextFrames >= Wanted)
        {
            var made = Make(Wanted, cancellationToken);
            if (one is null)
            {
                one = made;
                continue;
            }

            samples ??= [.. one.Samples];
            samples.AddRange(made.Samples);
        }

        return samples is null ? one : new AudioData([.. samples], 1, _decoder.SampleRate);
    }

    /// <summary>The sound of the frames that were waiting for others after them, or null when there are none; the next <see cref="Append"/> starts another sound.</summary>
    public AudioData? Finish(CancellationToken cancellationToken = default)
    {
        var rest = Pending > 0 ? Make(Pending, cancellationToken) : null;
        _codes.Clear();
        (_context, _made) = (0, 0);
        return rest;
    }

    private int Pending => _codes.Count / _decoder.Codebooks - _context;

    private int Wanted => _made == 0 ? _first : _piece;

    // The next `count` frames' samples, decoded with the frames around them; the frames no later one needs are dropped.
    private AudioData Make(int count, CancellationToken cancellationToken)
    {
        int k = _decoder.Codebooks, each = _decoder.SamplesPerFrame, to = Math.Min(_codes.Count / k, _context + count + _decoder.RightContextFrames);
        var audio = SoundCodeDecoders.Checked(_decoder, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_codes)[..(to * k)], to, cancellationToken);
        var samples = audio.Channel(0).Slice(_context * each, count * each).ToArray();
        _context += count;
        _made += count;
        int drop = Math.Max(0, _context - _decoder.LeftContextFrames);
        _codes.RemoveRange(0, drop * k);
        _context -= drop;
        return new AudioData(samples, 1, _decoder.SampleRate);
    }
}
