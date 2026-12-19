// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Mcp.Diagnostics;

/// <summary>
/// Idrak.Mcp's profile probe, for a profile's options to hand over (<see cref="ProfileOptions.Added"/>): "mcp", what MCP
/// served and called during a run (requests by transport, method and tool, tool calls, sessions, refusals), from the
/// telemetry's MCP events, which wait for nothing.
/// </summary>
public static class McpProfiling
{
    /// <summary>The "mcp" probe.</summary>
    public static IProfileProbe Probe { get; } = new McpProbe();
}
