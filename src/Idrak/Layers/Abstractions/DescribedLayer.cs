// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;

namespace Idrak.Layers.Abstractions;

/// <summary>
/// A layer that describes itself as JSON: its "type" name first, then the settings that make it again (not its weights,
/// which are saved with the module's). A <see cref="GraphModule"/>'s description holds its layer nodes' descriptions, and
/// <see cref="GraphModule.FromJson"/> makes each built-in layer again from its own (a fixed switch over the library's
/// type names). Every built-in layer implements it.
/// </summary>
public interface IDescribedLayer
{
    /// <summary>The layer's description: {"type": its name, then its settings}.</summary>
    /// <exception cref="NotSupportedException">A setting of the layer the description cannot hold (the message names it).</exception>
    JsonObject Describe();
}
