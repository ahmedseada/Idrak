// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Text.Abstractions;

namespace Idrak.Cli.Shared;

/// <summary>
/// What the tool's coding commands hand to the coding tools (<c>CodingToolOptions</c>): the coding languages
/// Idrak.Text.Plugins brings (C#, TypeScript, Angular, Python, in that order) and the container sandbox
/// Idrak.Reinforcement.Plugins brings, beside the library's own "process".
/// </summary>
internal static class CodingChoices
{
    /// <summary>The languages <c>--languages</c> chooses among (all of them by default).</summary>
    public static IReadOnlyList<ICodingLanguage> Languages { get; } =
    [
        Idrak.Text.Plugins.CSharp.CSharpLanguagePlugin.Language, Idrak.Text.Plugins.TypeScript.TypeScriptLanguagePlugin.TypeScript,
        Idrak.Text.Plugins.TypeScript.TypeScriptLanguagePlugin.Angular, Idrak.Text.Plugins.Python.PythonLanguagePlugin.Language,
    ];

    /// <summary>The sandboxes <c>--sandbox</c> names one of, beside the library's "process": the container sandbox (Docker or Podman).</summary>
    public static IReadOnlyList<ICommandSandbox> Sandboxes { get; } = [new Idrak.Reinforcement.Plugins.Coding.ContainerSandbox()];
}
