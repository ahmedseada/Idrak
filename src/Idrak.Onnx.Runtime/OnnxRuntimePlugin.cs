// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Plugins;

[assembly: IdrakPlugin(typeof(Idrak.Onnx.Runtime.OnnxRuntimePlugin))]

namespace Idrak.Onnx.Runtime;

/// <summary>
/// ONNX Runtime as an <see cref="IOnnxRuntimeLoader"/>: an .onnx file's bytes to an <see cref="OnnxModule"/> on ONNX
/// Runtime's default execution provider (the CPU), as <see cref="OnnxModule.Load(byte[], Action{Microsoft.ML.OnnxRuntime.SessionOptions}?)"/>
/// with no options runs it. The idrak tool's <c>onnx check</c> compares Idrak's import with it.
/// </summary>
public sealed class OnnxRuntimeLoader : IOnnxRuntimeLoader
{
    /// <inheritdoc/>
    public Module Load(byte[] model) => OnnxModule.Load(model);
}

/// <summary>
/// This assembly's plug-in (<see cref="IdrakPluginAttribute"/>): it provides <see cref="OnnxRuntimeLoader"/>, which a host
/// that references the assembly, finds it next to itself or loads it (the idrak tool's <c>--plugin</c>) asks for.
/// </summary>
public sealed class OnnxRuntimePlugin : IIdrakPlugin
{
    /// <inheritdoc/>
    public IReadOnlyList<object> Provided { get; } = [new OnnxRuntimeLoader()];
}
