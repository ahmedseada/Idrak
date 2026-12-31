// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Formats;

namespace Idrak.Audio.Abstractions;

/// <summary>What a speaker encoder family reads a checkpoint from (<see cref="ISpeakerEncoderFamily.Read"/>).</summary>
/// <param name="Config">The model's config.json.</param>
/// <param name="Tensors">The checkpoint's tensors by their stored names, open while reading (do not keep it).</param>
/// <param name="Folder">The model folder.</param>
/// <param name="Notes">Append anything approximated.</param>
public sealed record SpeakerEncoderCheckpoint(JsonObject Config, ITensorStore Tensors, string Folder, List<string> Notes);

/// <summary>How a speaker encoder is loaded.</summary>
public sealed record SpeakerEncoderLoadOptions
{
    /// <summary>The device it runs on; null: <see cref="Device.Default"/>.</summary>
    public Device? Device { get; init; }

    /// <summary>The family to read the folder with; null: the one config.json names ("architectures" or "model_type"), else the first registered that recognises it.</summary>
    public string? Family { get; init; }
}

/// <summary>
/// A speaker encoder family: how its checkpoints are recognised and read into an <see cref="ISpeakerEncoder"/> that makes a
/// voice's embedding and converts no speech. Registered in <see cref="SpeakerEncoders"/>; an encoder that also converts is an
/// <see cref="IVoiceConverterFamily"/>.
/// </summary>
public interface ISpeakerEncoderFamily
{
    /// <summary>The name it is registered under (stored in voice.json, and what a synthesizer that takes its embeddings names).</summary>
    string Name { get; }

    /// <summary>Whether <paramref name="config"/> (a config.json naming no architecture) is one of its checkpoints.</summary>
    bool Recognizes(JsonObject config);

    /// <summary>Reads the checkpoint into an encoder on the options' device.</summary>
    /// <exception cref="InvalidDataException">A tensor or setting is missing or disagrees with the configuration.</exception>
    ISpeakerEncoder Read(SpeakerEncoderCheckpoint checkpoint, SpeakerEncoderLoadOptions options);
}

/// <summary>
/// The speaker encoder families, by name (ordinal): what makes the embedding of an installed voice. The library registers
/// none: a family is brought by a plug-in. Every voice converter is a speaker encoder too, so <see cref="Load"/> also reads
/// what a <see cref="VoiceConverters"/> family does. A checkpoint no family reads is refused naming both registries.
/// </summary>
public static class SpeakerEncoders
{
    private static readonly SlotTable<string, ISpeakerEncoderFamily> Registry = new(nameof(SpeakerEncoders), comparer: StringComparer.Ordinal,
        unguarded: "an encoder's embeddings are its own, so two registrations cannot be mixed");

    /// <summary>Registers <paramref name="family"/> under its <see cref="ISpeakerEncoderFamily.Name"/>.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]   // the caller is the registering assembly (its Origin)
    public static void Register(ISpeakerEncoderFamily family)
    {
        ArgumentNullException.ThrowIfNull(family);
        ArgumentException.ThrowIfNullOrEmpty(family.Name);
        Registry.Register(family.Name, family, System.Reflection.Assembly.GetCallingAssembly());
    }

    /// <summary>Removes the app's family <paramref name="name"/>; false when the app registered none.</summary>
    public static bool Unregister(string name) => Registry.Unregister(name);

    /// <summary>The registered names (the converters of <see cref="VoiceConverters"/> are not among them).</summary>
    public static IReadOnlyCollection<string> Names => Registry.Keys;

    /// <summary>The family registered as <paramref name="name"/>, or null.</summary>
    public static ISpeakerEncoderFamily? Find(string name) => Registry.Find(name);

    /// <summary>The family registered as <paramref name="name"/>.</summary>
    /// <exception cref="NotSupportedException">None is; the message names <see cref="Register"/>.</exception>
    public static ISpeakerEncoderFamily Get(string name) => Registry.Find(name) ?? throw NotRegistered(name);

    /// <summary>The library's family <paramref name="name"/>, whatever an app registered over it; null when the library has none.</summary>
    public static ISpeakerEncoderFamily? Default(string name) => Registry.Default(name);

    /// <summary>Who registered the family <paramref name="name"/>: <see cref="Overrides.Library"/> or the app's assembly; null when none is.</summary>
    public static string? Origin(string name) => Registry.Origin(name);

    /// <summary>
    /// Loads the encoder at <paramref name="path"/> (a folder with config.json and a checkpoint a registered
    /// <see cref="CheckpointFormats"/> format opens): through the options' family, the one config.json names, or the first
    /// registered that recognises config.json, the encoders' families before the <see cref="VoiceConverters"/>'.
    /// </summary>
    /// <exception cref="FileNotFoundException">There is no config.json.</exception>
    /// <exception cref="NotSupportedException">No registered family reads it; the message names those registered.</exception>
    public static ISpeakerEncoder Load(string path, SpeakerEncoderLoadOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        options ??= new SpeakerEncoderLoadOptions();
        var format = CheckpointFormats.For(path);
        string folder = format.Prepare(path);
        var config = ModelFolder.Config(folder);
        string? named = options.Family ?? ModelFolder.Architecture(config);
        var family = named is null ? null : Registry.Find(named);
        if (family is null && (named is null || VoiceConverters.Find(named) is null) && options.Family is null)
        {
            family = Registry.Values.FirstOrDefault(f => f.Recognizes(config));
        }

        if (family is null)
        {
            try
            {
                var converter = VoiceConverters.FamilyFor(config, options.Family, folder);
                using var stored = format.Open(folder);
                return converter.Read(new VoiceConverterCheckpoint(config, stored, Path.GetFullPath(folder), []), new VoiceConverterLoadOptions { Device = options.Device, Family = options.Family });
            }
            catch (NotRegisteredException e) when (e.Registry == nameof(VoiceConverters))
            {
                throw NotRegistered(named ?? $"for {folder}");
            }
        }

        using var tensors = format.Open(folder);
        return family.Read(new SpeakerEncoderCheckpoint(config, tensors, Path.GetFullPath(folder), []), options);
    }

    internal static NotRegisteredException NotRegistered(string name) =>
        new(nameof(SpeakerEncoders), name, Registry.Keys,
            $"Speaker encoder family '{name}' is not registered (registered: {(Registry.Keys.Count == 0 ? "none" : string.Join(", ", Registry.Keys))}; "
            + $"voice converters, which embed too: {(VoiceConverters.Names.Count == 0 ? "none" : string.Join(", ", VoiceConverters.Names))}); "
            + "register it with SpeakerEncoders.Register or VoiceConverters.Register (a plug-in or the app that brings the family; the library registers none), "
            + "or reference Idrak.Audio.Plugins and call AudioPlugins.RegisterAll().");
}
