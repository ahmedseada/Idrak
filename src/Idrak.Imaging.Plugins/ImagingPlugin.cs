// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Plugins;
using Idrak.Imaging.Plugins.Fonts;

[assembly: IdrakPlugin(typeof(Idrak.Imaging.Plugins.ImagingPlugin))]

namespace Idrak.Imaging.Plugins;

/// <summary>
/// This assembly's plug-in (<see cref="IdrakPluginAttribute"/>): it provides the WOFF font format (<see cref="WoffFormat"/>,
/// an <see cref="IFontFormat"/>) and writer (<see cref="WoffWriter"/>, an <see cref="IFontWriter"/>), which a host hands to
/// Idrak.Imaging's font reads and writes (FontFiles.Read's formats, FontFiles.Writer's and Save's own writers).
/// </summary>
public sealed class ImagingPlugin : IIdrakPlugin
{
    /// <inheritdoc/>
    public IReadOnlyList<object> Provided { get; } = [new WoffFormat(), new WoffWriter()];
}
