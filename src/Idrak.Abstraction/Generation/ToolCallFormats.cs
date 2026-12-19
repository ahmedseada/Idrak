// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;

namespace Idrak.Abstraction.Generation;

/// <summary>
/// Reads the tool calls a model writes in its answer, as the answer streams. <see cref="ChatOutputParser"/> takes the
/// reasoning in the template's think tags out first and feeds the rest here; one parser is made per reply (by the
/// template's format, <see cref="IToolCallFormat"/>), so it may keep state. Text that may still turn out to be part of a
/// call is held back until it can be decided; text that is not a call, or a call that does not parse, is answer text.
/// </summary>
public interface IToolCallParser
{
    /// <summary>
    /// Processes the next piece of the answer: what it adds to the answer text, to the reasoning (for formats with their
    /// own reasoning channel) and the calls it completes. The piece is read in place: a parser that holds text back
    /// copies what it holds, never the span itself.
    /// </summary>
    ChatDelta Feed(ReadOnlySpan<char> text);

    /// <summary>The end of the turn: the text held back, and the calls still open (a call may run to the end of the turn).</summary>
    ChatDelta Finish();
}

/// <summary>What a tool-call parser is made for: the chat template and the request's tools.</summary>
/// <param name="Template">The template the prompt was rendered with.</param>
/// <param name="Tools">The tools of the request (empty when none were given); parsers may read argument types from their schemas.</param>
/// <param name="ToolNames">The names a call may have; null accepts any name.</param>
public sealed record ToolCallContext(IChatTemplate Template, IReadOnlyList<ToolDefinition> Tools, IReadOnlyCollection<string>? ToolNames)
{
    /// <summary>Whether a call may name <paramref name="name"/> (any name when <see cref="ToolNames"/> is null).</summary>
    public bool Allows(string name) => ToolNames is null || ToolNames.Contains(name);

    /// <summary>The request's tool named <paramref name="name"/>, or null.</summary>
    public ToolDefinition? Tool(string name)
    {
        foreach (var tool in Tools)
        {
            if (tool.Name == name)
            {
                return tool;
            }
        }

        return null;
    }
}

/// <summary>
/// What a tool-call format's detector sees of a chat template (see <see cref="IToolCallFormat.Detect"/>).
/// </summary>
/// <param name="Source">The template's text (Jinja source), or null when the template is not text.</param>
/// <param name="Call">
/// The assistant turn rendered with one probe call (<see cref="FunctionName"/> with <see cref="ArgumentName"/> set to
/// <see cref="ArgumentValue"/>), from where it differs from the same turn with a plain answer to where they agree
/// again; null when the template renders no tool calls or could not be rendered.
/// </param>
public sealed record ToolCallProbe(string? Source, string? Call)
{
    /// <summary>The probe call's function name.</summary>
    public const string FunctionName = "ns_probe_function";

    /// <summary>The probe call's only argument.</summary>
    public const string ArgumentName = "ns_probe_argument";

    /// <summary>The probe argument's value (a string).</summary>
    public const string ArgumentValue = "ns-probe-value";

    /// <summary>Whether the rendered probe call contains <paramref name="text"/>, or, when there is none, the template's source does.</summary>
    public bool Shows(ReadOnlySpan<char> text) => (Call ?? Source).AsSpan().Contains(text, StringComparison.Ordinal);
}

/// <summary>
/// A tool-call format chat output is parsed in:
/// <see cref="Detect"/> says from a chat template (its source and a rendered probe call) whether the model writes calls
/// this way, and <c>Create</c> makes one reply's parser.
/// </summary>
public interface IToolCallFormat
{
    /// <summary>The format's name ("json", "pythonic", a family's own).</summary>
    string Name { get; }

    /// <summary>Whether the template <paramref name="probe"/> shows writes its calls in this format.</summary>
    bool Detect(ToolCallProbe probe);

    /// <summary>A parser of one reply's calls in this format.</summary>
    IToolCallParser Create(ToolCallContext context);
}

/// <summary>
/// The names of the library's tool-call formats chat output is parsed in (<see cref="IToolCallFormat"/>):
/// <list type="bullet"> <item>"json": JSON calls in the template's <see cref="ToolCallFormat"/> (tags, a bare answer, a
/// list); it takes any template.</item> <item>"pythonic": a Python list of calls,
/// <c>[get_weather(city="Paris"), now()]</c>.</item> </list> A family's own format is its plug-in's (Idrak.Text.Plugins
/// has "qwen3-coder", "mistral", "harmony" and "deepseek", each with its family, on <see cref="MarkedToolCallParser"/> and
/// <see cref="ToolCallText"/>), handed over to the chat templates (<see cref="ChatTemplateRequest.ToolCallFormats"/>): <see cref="Of"/>
/// gives one by its name, <see cref="Detect"/> the one a template writes in.
/// </summary>
public static class ToolCallFormats
{
    /// <summary>The library's formats, in the order <see cref="Detect"/> asks them after those handed over: pythonic, then json (which takes any template).</summary>
    public static IReadOnlyList<IToolCallFormat> Library { get; } = [new PythonicFormat(), new JsonFormat()];

    /// <summary>The format named <paramref name="name"/>: the first of <paramref name="formats"/> (handed over) with it, else the library's.</summary>
    /// <exception cref="NotSupportedException">No format of that name: the message names them.</exception>
    public static IToolCallFormat Of(string name, IReadOnlyList<IToolCallFormat>? formats = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        foreach (var format in (formats ?? []).Concat(Library))
        {
            if (format.Name == name)
            {
                return format;
            }
        }

        throw new NotSupportedException($"The tool-call format '{name}' is not registered (the library's: {Pythonic}, {Json}"
            + $"{((formats ?? []).Count > 0 ? $"; handed over: {string.Join(", ", formats!.Select(f => f.Name))}" : "")}); "
            + "a family's own format is handed over by its plug-in (Idrak.Text.Plugins: BuiltInFamilies.ToolCallFormats).");
    }

    /// <summary>
    /// The format a template writes its calls in, as <paramref name="probe"/> shows it: the first of
    /// <paramref name="formats"/> (handed over: a family's own), then of the library's, whose detector accepts it ("json"
    /// takes any).
    /// </summary>
    public static IToolCallFormat Detect(ToolCallProbe probe, IReadOnlyList<IToolCallFormat>? formats = null)
    {
        ArgumentNullException.ThrowIfNull(probe);
        foreach (var format in (formats ?? []).Concat(Library))
        {
            if (format.Detect(probe))
            {
                return format;
            }
        }

        return Library[^1];
    }

    /// <summary>JSON calls in the template's <see cref="ToolCallFormat"/>.</summary>
    public const string Json = "json";

    /// <summary>A Python list of calls.</summary>
    public const string Pythonic = "pythonic";
}

internal sealed class JsonFormat : IToolCallFormat
{
    public string Name => ToolCallFormats.Json;

    public bool Detect(ToolCallProbe probe) => true;

    public IToolCallParser Create(ToolCallContext context) => new JsonToolCallParser(context);
}

internal sealed class PythonicFormat : IToolCallFormat
{
    public string Name => ToolCallFormats.Pythonic;

    public bool Detect(ToolCallProbe probe) => probe.Call.AsSpan().Contains(ToolCallProbe.FunctionName + "(" + ToolCallProbe.ArgumentName + "=", StringComparison.Ordinal);

    public IToolCallParser Create(ToolCallContext context) => new PythonicToolCallParser(context);
}
