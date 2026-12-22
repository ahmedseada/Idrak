// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Data.Abstractions;
using Idrak.Text.Abstractions;

namespace Idrak.Text.Plugins.CSharp;

/// <summary>
/// C# as a coding language (<see cref="CodingLanguages"/>: "csharp") for the coding agent and its tools: a workspace
/// with a solution or a project (<c>*.sln</c>, <c>*.slnx</c>, <c>*.csproj</c>) is C#; <c>run_command</c> may start
/// <c>dotnet</c>, its build and test runner, by default (as every language's defaults, the build and test runners only;
/// <c>CodingToolOptions.Commands</c> or IDRAK_AGENT_COMMANDS name others); the agent checks its work with
/// <c>dotnet build</c> and <c>dotnet test</c>; <c>bin</c>, <c>obj</c> and <c>.vs</c> are skipped; a coding task that
/// names no commands restores, builds and tests with dotnet. A coding run's task copies build on their own: beside them
/// it writes empty files of every name MSBuild, NuGet, the dotnet host and the compiler look for in the folders above a
/// project (<see cref="BoundaryFiles"/>), so none of a checkout's the run sits in reaches them. The C# task families of
/// <c>idrak data code</c> are <see cref="CSharpTaskFamilies"/>' "method-body" and "test-subject".
/// </summary>
public static class CSharpLanguagePlugin
{
    /// <summary>The language's name in <see cref="CodingLanguages"/>: "csharp".</summary>
    public const string LanguageName = "csharp";

    /// <summary>
    /// The files that end the search above a C# task's copy, each empty of settings: MSBuild's shared props, targets and
    /// response file, a solution's props and targets, NuGet's central package versions, the dotnet host's global.json (no
    /// SDK pinned, no test runner chosen) and an .editorconfig that is the root (no analyzer severities from above). NuGet's
    /// config is not among them: its files add up rather than end the search, and a machine's package sources stay.
    /// </summary>
    public static IReadOnlyList<CodingFile> BoundaryFiles { get; } =
    [
        new("Directory.Build.props", "<Project />\n"), new("Directory.Build.targets", "<Project />\n"), new("Directory.Build.rsp", ""),
        new("Directory.Solution.props", "<Project />\n"), new("Directory.Solution.targets", "<Project />\n"),
        new("Directory.Packages.props", "<Project />\n"), new("global.json", "{}\n"), new(".editorconfig", "root = true\n"),
    ];

    /// <summary>The language's profile.</summary>
    public static ICodingLanguage Language { get; } = new CodingLanguage(LanguageName, "C# (.NET): dotnet restores, builds and tests a solution or project")
    {
        Markers = ["*.sln", "*.slnx", "*.csproj"],
        Commands = ["dotnet"],
        PromptLines = ["C#: dotnet build, dotnet test"],
        ToolExamples = new CodingToolExamples
        {
            Folders = ["bin", "obj"], FileGlobs = ["*.cs"], SearchPatterns = [@"class \w+Service"], Commands = ["dotnet build", "dotnet test"], CommandLines = ["dotnet test --no-restore"],
        },
        IgnoredDirectories = ["bin", "obj", ".vs"],
        GitExcludes = ["bin/", "obj/"],
        Environment = new Dictionary<string, string>(StringComparer.Ordinal) { ["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1", ["DOTNET_NOLOGO"] = "1", ["DOTNET_SKIP_FIRST_TIME_EXPERIENCE"] = "1" },
        DefaultSetup = ["dotnet restore"],
        DefaultVerify = ["dotnet build --no-restore", "dotnet test --no-build"],
        BoundaryFiles = BoundaryFiles,
    };
}
