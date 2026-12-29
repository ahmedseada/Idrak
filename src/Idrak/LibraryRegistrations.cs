// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Datasets;

[assembly: LibraryRegistrations(typeof(Idrak.LibraryRegistrations))]

namespace Idrak;

/// <summary>
/// What this assembly adds to the registries of Idrak.Abstraction, which cannot name it: the offloading hooks of its layers
/// (with the devices, which Idrak.Gpu registers right after) and the model sources loading a pretrained model asks
/// (folder, store, .gguf), the sample sources csv, tokens and npy, the loaded model's advisor ("pretrained model" in
/// <see cref="SettingAdvisors"/>), the 8-bit AdamW ("adamw8bit" in <see cref="OptimizerKinds"/>), and ggml's block formats
/// (q4_0, q4_k, ... in <see cref="ElementTypes"/>) and the parts decoders are made of (<see cref="SequenceMixers"/>,
/// <see cref="ResidualConnections"/>, <see cref="TokenMemories"/>, <see cref="KeySelectors"/>).
/// <c>LibraryDefaults.Ensure</c> (in Idrak.Abstraction) calls <see cref="RegisterFor"/> once per
/// registry, before that registry is first used, so an application pays only for the registries it uses. The registries
/// that live here (layer types, graph operations, network-builder steps, ONNX translators, checkpoint formats, GGUF
/// tables, pretrained families) register their built-ins themselves, on first use.
/// </summary>
internal sealed class LibraryRegistrations : ILibraryRegistrations
{
    private static readonly Dictionary<Type, Action> ByRegistry = new()
    {
        [typeof(DeviceProviders)] = Offloading.ConnectTensors,   // the GPU devices (Idrak.Gpu) are the ones that offload weights
        [typeof(ModelSources)] = Models.LibraryModelFormats.RegisterModelSources,
        [typeof(CheckpointFormats)] = Models.LibraryModelFormats.RegisterCheckpointFormats,   // safetensors folders, .gguf files
        [typeof(SampleSources)] = Datasets.LibrarySampleSources.RegisterAll,       // csv, tokens, npy (Idrak.Imaging adds images)
        [typeof(SettingAdvisors)] = () => SettingAdvisors.Register(new Models.PretrainedModelAdvisor()),   // a loaded model's weights
        [typeof(OptimizerKinds)] = () => OptimizerKinds.Register(new Optimizers.AdamW8BitKind()),        // after adamw and adam, before sgd
        [typeof(ElementTypes)] = Models.GgufElementTypes.RegisterAll,             // ggml's block formats
        [typeof(SequenceMixers)] = Layers.DecoderPartKinds.RegisterMixers,        // the parts of decoders: gated-delta
        [typeof(ResidualConnections)] = Layers.DecoderPartKinds.RegisterConnections,   // add, hyper
        [typeof(TokenMemories)] = Layers.DecoderPartKinds.RegisterMemories,       // hashed-ngrams
        [typeof(KeySelectors)] = Layers.DecoderPartKinds.RegisterSelectors,       // compressed-top-k
    };

    public void RegisterFor(Type registry)
    {
        if (ByRegistry.TryGetValue(registry, out var register))
        {
            register();
        }
    }
}
