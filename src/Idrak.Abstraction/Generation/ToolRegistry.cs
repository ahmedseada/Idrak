// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Text.Json.Nodes;

namespace Idrak.Abstraction.Generation;

/// <summary>The outcome of one tool call.</summary>
/// <param name="Call">The call the model made.</param>
/// <param name="Content">The text returned to the model (the tool's result, or a JSON error object).</param>
/// <param name="Succeeded">False when the tool was unknown, not allowed, denied, given invalid arguments, timed out or threw.</param>
/// <param name="Error">What went wrong, or null.</param>
/// <param name="Duration">Time spent.</param>
public sealed record ToolResult(ToolCall Call, string Content, bool Succeeded, string? Error, TimeSpan Duration)
{
    /// <summary>The <c>tool</c> message that sends this result back to the model.</summary>
    public ChatMessage ToMessage() => new("tool", Content, ToolName: Call.Name);
}

/// <summary>
/// The tools a chat model may use: their definitions, shown to the model, and a way to run the calls the model makes.
/// Conversations, the inference engine's chat models, the ASP.NET Core chat endpoint, the MCP bridge and
/// <see cref="ChatTools.WithTools"/> all take one. <see cref="ToolRegistry"/> is the default (validation, allow rules,
/// approvals, a timeout); an application may supply its own.
/// </summary>
public interface IToolRegistry
{
    /// <summary>The definitions shown to the model.</summary>
    IReadOnlyList<ToolDefinition> Definitions { get; }

    /// <summary>
    /// Runs one call. A problem (an unknown tool, invalid arguments, a refusal, a timeout, an exception) gives a failed
    /// <see cref="ToolResult"/> whose content tells the model what went wrong, not an exception.
    /// </summary>
    Task<ToolResult> InvokeAsync(ToolCall call, CancellationToken cancellationToken = default);

    /// <summary>Runs the calls of one reply, returning results in call order.</summary>
    Task<IReadOnlyList<ToolResult>> InvokeAsync(IReadOnlyList<ToolCall> calls, CancellationToken cancellationToken = default);
}

/// <summary>
/// The default <see cref="IToolRegistry"/>: tools with their safety rules. Build with <see cref="Create"/>. Arguments
/// are validated against each tool's schema before it runs; problems go back to the model as an error it can correct.
/// </summary>
public sealed class ToolRegistry : IToolRegistry
{
    // The tools and the rules by tool name (ordinal), in the order added: a few, walked.
    private readonly (string Name, ITool Tool)[] _tools;
    private readonly (string Name, Func<JsonObject, bool> Allowed)[] _allow;
    private readonly (string Name, Func<ToolCall, CancellationToken, ValueTask<bool>> Approve)[] _approval;
    private readonly TimeSpan? _timeout;

    internal ToolRegistry(IReadOnlyList<(string Name, ITool Tool)> tools, IReadOnlyList<(string Name, Func<JsonObject, bool> Allowed)> allow,
        IReadOnlyList<(string Name, Func<ToolCall, CancellationToken, ValueTask<bool>> Approve)> approval, TimeSpan? timeout, bool parallel)
    {
        _tools = [.. tools];
        _allow = [.. allow];
        _approval = [.. approval];
        _timeout = timeout;
        Parallel = parallel;
        Definitions = [.. _tools.Select(t => t.Tool.Definition)];
    }

    // The value for `name` among `items` (ordinal), or the default; a null name is refused, as a table by name refuses it.
    internal static T? Named<T>(IReadOnlyList<(string Name, T Value)> items, string name)
        where T : class
    {
        ArgumentNullException.ThrowIfNull(name);
        for (int i = 0; i < items.Count; i++)
        {
            if (string.Equals(items[i].Name, name, StringComparison.Ordinal))
            {
                return items[i].Value;
            }
        }

        return null;
    }

    /// <summary>Starts a registry.</summary>
    public static ToolRegistryBuilder Create() => new();

    /// <summary>The definitions shown to the model, in the order the tools were added.</summary>
    public IReadOnlyList<ToolDefinition> Definitions { get; }

    /// <summary>Whether the calls of one reply run concurrently.</summary>
    public bool Parallel { get; }

    /// <summary>Validates, checks the rules for and runs one call.</summary>
    public async Task<ToolResult> InvokeAsync(ToolCall call, CancellationToken cancellationToken = default)
    {
        var clock = Stopwatch.StartNew();
        string? error = null;
        string content;
        var arguments = call.Arguments;
        try
        {
            var tool = Named(_tools, call.Name);
            if (tool is null)
            {
                error = $"unknown tool '{call.Name}'; available: {string.Join(", ", _tools.Select(t => t.Name))}";
            }
            else if (ToolSchema.Validate(tool.Definition.Parameters, arguments = ToolSchema.Coerce(tool.Definition.Parameters, call.Arguments)) is { } invalid)
            {
                error = invalid;                                         // after "true", "false" and numbers in strings were read as the schema asks
            }
            else if (Named(_allow, call.Name) is { } allowed && !allowed(arguments))
            {
                error = $"these arguments are not allowed for '{call.Name}'";
            }
            else if (Named(_approval, call.Name) is { } approve && !await approve(arguments == call.Arguments ? call : call with { Arguments = arguments }, cancellationToken).ConfigureAwait(false))
            {
                error = $"the call to '{call.Name}' was not approved";
            }

            if (error is null)
            {
                using var limit = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                if (_timeout is { } timeout)
                {
                    limit.CancelAfter(timeout);
                }

                try
                {
                    content = await tool!.InvokeAsync(arguments, limit.Token).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
                {
                    error = string.Create(System.Globalization.CultureInfo.InvariantCulture, $"'{call.Name}' timed out after {_timeout!.Value.TotalSeconds:0.###} s");   // read by the model
                    content = "";
                }
            }
            else
            {
                content = "";
            }
        }
        catch (ToolFailedException ex)
        {
            error = ex.Message;                                 // the tool's own words for the model (a refusal, a file not found)
            content = "";
        }
        catch (Exception ex) when (ex is not OperationCanceledException || !cancellationToken.IsCancellationRequested)
        {
            error = $"'{call.Name}' failed: {ex.Message}";
            content = "";
        }

        if (error is not null)
        {
            content = new JsonObject { ["error"] = error }.ToJsonString();
        }

        var result = new ToolResult(call, content, error is null, error, clock.Elapsed);
        if (Telemetry.IsEnabled(TelemetryLevel.Tools))
        {
            Telemetry.ToolCall(new ToolCallCompleted(call.Name, call.Arguments.ToJsonString(), result.Duration, result.Succeeded, error));
        }

        return result;
    }

    /// <summary>Runs several calls (concurrently when <see cref="Parallel"/>), returning results in call order.</summary>
    public async Task<IReadOnlyList<ToolResult>> InvokeAsync(IReadOnlyList<ToolCall> calls, CancellationToken cancellationToken = default)
    {
        if (Parallel)
        {
            return await Task.WhenAll(calls.Select(c => InvokeAsync(c, cancellationToken))).ConfigureAwait(false);
        }

        var results = new List<ToolResult>(calls.Count);
        foreach (var call in calls)
        {
            results.Add(await InvokeAsync(call, cancellationToken).ConfigureAwait(false));
        }

        return results;
    }
}

/// <summary>Collects tools and rules for a <see cref="ToolRegistry"/>. Nothing is restricted unless a rule is added.</summary>
public sealed class ToolRegistryBuilder
{
    // The tools and the rules by tool name (ordinal), in the order added: walked; a later rule for a name replaces the earlier.
    private readonly List<(string Name, ITool Tool)> _tools = [];
    private readonly List<(string Name, Func<JsonObject, bool> Allowed)> _allow = [];
    private readonly List<(string Name, Func<ToolCall, CancellationToken, ValueTask<bool>> Approve)> _approval = [];

    // `value` for `name` in `items`: in the place of an earlier one for that name, else after the rest.
    private static void Put<T>(List<(string Name, T Value)> items, string name, T value)
    {
        ArgumentNullException.ThrowIfNull(name);
        for (int i = 0; i < items.Count; i++)
        {
            if (string.Equals(items[i].Name, name, StringComparison.Ordinal))
            {
                items[i] = (name, value);
                return;
            }
        }

        items.Add((name, value));
    }
    private TimeSpan? _timeout;
    private bool _parallel;

    internal ToolRegistryBuilder()
    {
    }

    /// <summary>Adds a tool, under its definition's name.</summary>
    public ToolRegistryBuilder Add(ITool tool)
    {
        ArgumentNullException.ThrowIfNull(tool);
        if (ToolRegistry.Named(_tools, tool.Definition.Name) is not null)
        {
            throw new ArgumentException($"A tool named '{tool.Definition.Name}' was already added.", nameof(tool));
        }

        _tools.Add((tool.Definition.Name, tool));

        return this;
    }

    /// <summary>Adds several tools (for example those of an MCP server).</summary>
    public ToolRegistryBuilder Add(IEnumerable<ITool> tools)
    {
        foreach (var tool in tools)
        {
            Add(tool);
        }

        return this;
    }

    /// <summary>Adds a tool with an explicit JSON schema (<see cref="Tool.Create"/>).</summary>
    public ToolRegistryBuilder Add(string name, string description, JsonNode parameters, Func<JsonObject, CancellationToken, Task<string>> invoke) =>
        Add(Tool.Create(name, description, parameters, invoke));

    /// <summary>Adds a tool from a delegate (<see cref="Tool.FromDelegate"/>).</summary>
    [RequiresUnreferencedCode("See Tool.FromDelegate.")]
    [RequiresDynamicCode("See Tool.FromDelegate.")]
    public ToolRegistryBuilder Add(string name, string description, Delegate function) => Add(Tool.FromDelegate(name, description, function));

    /// <summary>Adds every method of <paramref name="instance"/> marked with <see cref="ToolAttribute"/> (static and instance methods).</summary>
    [RequiresUnreferencedCode("See Tool.FromDelegate.")]
    [RequiresDynamicCode("See Tool.FromDelegate.")]
    public ToolRegistryBuilder Add(object instance)
    {
        var methods = instance.GetType().GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static)
            .Select(m => (Method: m, Attribute: m.GetCustomAttribute<ToolAttribute>())).Where(m => m.Attribute is not null).ToList();
        if (methods.Count == 0)
        {
            throw new ArgumentException($"{instance.GetType().Name} has no methods marked [Tool].", nameof(instance));
        }

        foreach (var (method, attribute) in methods)
        {
            Add(Tool.FromMethod(attribute!.Name, attribute.Description, method, method.IsStatic ? null : instance));
        }

        return this;
    }

    /// <summary>Adds the [Tool] methods of a new <typeparamref name="T"/>.</summary>
    [RequiresUnreferencedCode("See Tool.FromDelegate.")]
    [RequiresDynamicCode("See Tool.FromDelegate.")]
    public ToolRegistryBuilder Add<T>() where T : new() => Add(new T());

    /// <summary>Runs <paramref name="name"/> only when <paramref name="allowed"/> accepts the arguments (for example an allowlist of URLs).</summary>
    public ToolRegistryBuilder Allow(string name, Func<JsonObject, bool> allowed)
    {
        Put(_allow, name, allowed);
        return this;
    }

    /// <summary>Asks <paramref name="approve"/> before every call of <paramref name="name"/>; a false answer sends an error back to the model.</summary>
    public ToolRegistryBuilder RequireApproval(string name, Func<ToolCall, CancellationToken, ValueTask<bool>> approve)
    {
        Put(_approval, name, approve);
        return this;
    }

    /// <summary>Cancels any tool call that runs longer than <paramref name="limit"/> (it becomes an error for the model).</summary>
    public ToolRegistryBuilder Timeout(TimeSpan limit)
    {
        _timeout = limit;
        return this;
    }

    /// <summary>Runs the calls of one reply concurrently instead of one after another.</summary>
    public ToolRegistryBuilder Parallel(bool parallel = true)
    {
        _parallel = parallel;
        return this;
    }

    /// <summary>Creates the registry; rules must name tools that were added.</summary>
    public ToolRegistry Build()
    {
        foreach (var name in _allow.Select(r => r.Name).Concat(_approval.Select(r => r.Name)).Where(n => ToolRegistry.Named(_tools, n) is null))
        {
            throw new InvalidOperationException($"A rule names '{name}', but no tool with that name was added.");
        }

        return new ToolRegistry(_tools, _allow, _approval, _timeout, _parallel);
    }
}
