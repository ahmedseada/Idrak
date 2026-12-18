// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Onnx.Abstractions;

/// <summary>
/// A module that writes itself into an ONNX graph. The export asks a module through it when the export was given no
/// translator of its own for that module (<see cref="OnnxExporter.Module{T}"/>, <see cref="OnnxExporter.Lambda"/>). Every
/// built-in layer implements it; a module of one's own may too, instead of a translator given to each export.
/// </summary>
public interface IOnnxExportable
{
    /// <summary>
    /// The module applied to <paramref name="input"/> (whose shape is known), as nodes of <paramref name="graph"/> (opset
    /// <see cref="OnnxGraph.Opset"/>); <paramref name="outputShape"/> is its measured output shape, -1 for the batch.
    /// Modules made of others translate those through <see cref="OnnxGraph.Module"/>.
    /// </summary>
    /// <exception cref="NotSupportedException">A setting of the module has no ONNX form (the message names it).</exception>
    OnnxValue ExportOnnx(OnnxGraph graph, OnnxValue input, IReadOnlyList<int> outputShape);
}
