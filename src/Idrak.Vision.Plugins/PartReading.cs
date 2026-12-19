// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Models;

namespace Idrak.Vision.Plugins;

// How a family's encoder reads one of its parts: the checkpoint as stored (a bfloat16 tower stays bfloat16, never
// widened), or, for a part its options train (VisionEncoderOptions.TrainedParts), read for training: float32 master
// copies the optimizer updates.
internal static class PartReading
{
    // The store the part `part` is built from.
    internal static ITensorStore For(ITensorStore store, VisionEncoderOptions? options, string part) =>
        options?.Trains(part) == true ? StoredWeights.ForTraining(store) : store;

    // Refuses to train or set `module` (a family's part) when it holds values as its checkpoint stores them.
    internal static void RequireTrainable(Module module, string family, string part)
    {
        if (StoredWeights.HoldsStored(module))
        {
            throw new InvalidOperationException($"{family}'s {part} holds its weights as the checkpoint stores them in this encoder, which take no gradient and no trained "
                + $"values; build the encoder with VisionEncoderOptions.TrainedParts naming the {part} to train it or load trained values.");
        }
    }
}
