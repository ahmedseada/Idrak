// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using Idrak.Abstraction.Plugins;

namespace Idrak.Cli.Shared;

/// <summary>
/// Plug-in assemblies: those given with <c>-P/--plugin PATH</c> (and the config's "plugins" list), and Idrak's own
/// optional packages the tool does not reference (<see cref="Optional"/>). What their plug-ins provide
/// (<see cref="IdrakPlugins.Of"/>) is one list, in order, that a command walks for the contract it uses (onnx check: the
/// first <see cref="IOnnxRuntimeLoader"/>); nothing is registered or kept by a name.
/// </summary>
internal static class PluginAssemblies
{
    /// <summary>
    /// Idrak's own optional packages by their assembly names, in the order they are asked: ONNX Runtime
    /// (Idrak.Onnx.Runtime, which the tool does not reference: its native library is large). Each is found where the host
    /// references it or it lies next to the tool; one not found adds nothing.
    /// </summary>
    internal static readonly string[] Optional = ["Idrak.Onnx.Runtime"];

    /// <summary>What the plug-ins of the assemblies at <paramref name="paths"/> provide, in the order given (none: empty).</summary>
    /// <param name="paths">The assemblies' files.</param>
    /// <param name="loaded">Told each assembly loaded (a <c>--verbose</c> line).</param>
    /// <exception cref="UsageException">A file that does not exist, or an assembly that declares no plug-in.</exception>
    /// <exception cref="CommandUnavailableException">Assemblies cannot be loaded here (<see cref="ToolAssemblies.CanLoad"/>).</exception>
    internal static List<object> Load(IReadOnlyList<string> paths, Action<string>? loaded = null)
    {
        if (paths.Count == 0)
        {
            return [];
        }

        if (ToolAssemblies.CanLoad)
        {
            return FromFiles(paths, loaded);
        }

        throw ToolAssemblies.Refusal("--plugin");                          // a trimmed host: the loading code is not there
    }

    /// <summary>
    /// What the plug-ins of Idrak's own optional packages <paramref name="names"/> provide, in order: each found where the
    /// host references it (its dependencies) or as a file next to the tool; one not found adds nothing. Empty where
    /// assemblies cannot be loaded (<see cref="ToolAssemblies.CanLoad"/>).
    /// </summary>
    /// <param name="names">The packages' assembly names (<see cref="Optional"/>).</param>
    /// <param name="found">Told each package found (a <c>--verbose</c> line).</param>
    internal static List<object> Own(IReadOnlyList<string> names, Action<string>? found = null)
    {
        if (ToolAssemblies.CanLoad)
        {
            return Found(names, found);
        }

        return [];
    }

    [RequiresUnreferencedCode("Loads plug-in assemblies from files.")]
    [RequiresDynamicCode("Loads plug-in assemblies from files.")]
    private static List<object> FromFiles(IReadOnlyList<string> paths, Action<string>? loaded)
    {
        var provided = new List<object>();
        foreach (string path in paths)
        {
            string full = Path.GetFullPath(path);
            if (!File.Exists(full))
            {
                throw new UsageException($"Plug-in not found: {full}");
            }

            var items = IdrakPlugins.Of(Assembly.LoadFrom(full));
            if (items.Count == 0)
            {
                throw new UsageException($"{full} declares no plug-in: add [assembly: IdrakPlugin(typeof(YourPlugin))] with YourPlugin : IIdrakPlugin "
                                         + "(Idrak.Abstraction.Plugins), whose Provided lists what it provides.");
            }

            provided.AddRange(items);
            loaded?.Invoke($"plug-in loaded: {full} ({items.Count} provided)");
        }

        return provided;
    }

    [RequiresUnreferencedCode("Loads plug-in assemblies by name and from files.")]
    [RequiresDynamicCode("Loads plug-in assemblies by name and from files.")]
    private static List<object> Found(IReadOnlyList<string> names, Action<string>? found)
    {
        var provided = new List<object>();
        foreach (string name in names)
        {
            if (Find(name) is { } assembly)
            {
                var items = IdrakPlugins.Of(assembly);
                provided.AddRange(items);
                found?.Invoke($"plug-in found: {assembly.Location} ({items.Count} provided)");
            }
        }

        return provided;
    }

    // The package `name`: referenced by the host (its dependencies, loaded by name), else its file next to the tool; null
    // when neither.
    [RequiresUnreferencedCode("Loads an assembly from a file.")]
    private static Assembly? Find(string name)
    {
        try
        {
            return Assembly.Load(new AssemblyName(name));
        }
        catch (FileNotFoundException)
        {
            // Not among the host's dependencies.
        }

        string next = Path.Combine(AppContext.BaseDirectory, name + ".dll");
        return File.Exists(next) ? Assembly.LoadFrom(next) : null;
    }
}
