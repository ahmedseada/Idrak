// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics.CodeAnalysis;
using System.Reflection;

namespace Idrak.Abstraction.Plugins;

/// <summary>
/// What a plug-in assembly offers a host that loads it (the idrak tool's <c>--plugin</c>): the implementations it provides,
/// in order, each of a contract a command uses (an <see cref="IOnnxRuntimeLoader"/>, ...). The host walks what
/// every plug-in provides in order and asks each item whether it is the one it needs; nothing is registered or kept by a
/// name. The assembly declares each plug-in with <see cref="IdrakPluginAttribute"/>, and <see cref="IdrakPlugins.Of"/>
/// reads them.
/// </summary>
public interface IIdrakPlugin
{
    /// <summary>The implementations the plug-in provides, in the order a host asks them.</summary>
    IReadOnlyList<object> Provided { get; }
}

/// <summary>
/// Names one of an assembly's plug-ins: <c>[assembly: IdrakPlugin(typeof(MyPlugin))]</c>, where
/// <c>MyPlugin : IIdrakPlugin</c> has a public parameterless constructor. An assembly may name several; what they provide
/// comes in the attributes' order.
/// </summary>
/// <param name="plugin">The implementation of <see cref="IIdrakPlugin"/>.</param>
[AttributeUsage(AttributeTargets.Assembly, AllowMultiple = true)]
public sealed class IdrakPluginAttribute([DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicParameterlessConstructor)] Type plugin) : Attribute
{
    /// <summary>The implementation of <see cref="IIdrakPlugin"/>.</summary>
    [DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicParameterlessConstructor)]
    public Type Plugin { get; } = plugin;
}

/// <summary>What an assembly's plug-ins provide (<see cref="IdrakPluginAttribute"/>).</summary>
public static class IdrakPlugins
{
    /// <summary>
    /// What <paramref name="assembly"/>'s plug-ins provide: each plug-in its <see cref="IdrakPluginAttribute"/>s name made
    /// and its <see cref="IIdrakPlugin.Provided"/> taken, in the attributes' order. The attributes are read on each call
    /// (a host reads an assembly where it loads it, once), so nothing is kept. Empty when it declares none.
    /// </summary>
    /// <exception cref="InvalidOperationException">An attribute names a type that is not an <see cref="IIdrakPlugin"/>.</exception>
    public static IReadOnlyList<object> Of(Assembly assembly)
    {
        ArgumentNullException.ThrowIfNull(assembly);
        var provided = new List<object>();
        foreach (var declared in assembly.GetCustomAttributes<IdrakPluginAttribute>())
        {
            var plugin = Activator.CreateInstance(declared.Plugin) as IIdrakPlugin
                ?? throw new InvalidOperationException($"{assembly.GetName().Name}: [assembly: IdrakPlugin(typeof({declared.Plugin.FullName}))] names a type that is not an "
                                                       + $"{nameof(IIdrakPlugin)}.");
            provided.AddRange(plugin.Provided);
        }

        return provided;
    }
}
