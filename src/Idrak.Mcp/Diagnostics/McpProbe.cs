// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Mcp.Abstractions;

namespace Idrak.Mcp.Diagnostics;

// "mcp": what MCP served and called during a run (the telemetry's McpEvent at TelemetryLevel.Mcp, which waits for
// nothing): requests by transport, method and tool (count, errors, p50, p99 and total time, bytes in and out), tool calls
// (finished, failed, cancelled, p50, p99), sessions, refusals by status and reason, cancellations a client sent. Its
// memory does not grow with the calls: each row keeps a log-scale histogram of fixed size for its percentiles.
internal sealed class McpProbe : IProfileProbe
{
    public string Name => "mcp";

    public string Summary => "the Model Context Protocol served and called: requests by method and tool (count, errors, p50, p99, bytes), tool calls, sessions, refusals";

    public bool Intrusive => false;

    public bool Supports(Device device) => true;

    public Action Begin(ProfileRun run)
    {
        var hook = new Sums();
        var subscription = Telemetry.Subscribe(hook);
        return () =>
        {
            subscription.Dispose();
            hook.Record(run);
        };
    }

    // Times in microseconds, 16 buckets an octave (each about 4.4 % wide): a percentile is read within that.
    internal sealed class Histogram
    {
        private const int PerOctave = 16, Buckets = 48 * PerOctave;
        private readonly long[] _counts = new long[Buckets];

        public long Count { get; private set; }

        public void Add(TimeSpan time)
        {
            double us = Math.Max(0, time.TotalMicroseconds);
            _counts[Math.Clamp((int)(Math.Log2(us + 1) * PerOctave), 0, Buckets - 1)]++;
            Count++;
        }

        /// <summary>The <paramref name="quantile"/> (0..1) in ms, from its bucket's middle.</summary>
        public double Quantile(double quantile)
        {
            if (Count == 0)
            {
                return 0;
            }

            long rank = Math.Max(1, (long)Math.Ceiling(quantile * Count)), seen = 0;
            for (int i = 0; i < Buckets; i++)
            {
                seen += _counts[i];
                if (seen >= rank)
                {
                    return (Math.Pow(2, (i + 0.5) / PerOctave) - 1) / 1000;
                }
            }

            return 0;
        }
    }

    private sealed class Row
    {
        public long Calls, Errors, Cancelled, BytesIn, BytesOut;
        public double Ms;
        public readonly Histogram Times = new();
    }

    private sealed class Sums : ITelemetryHook
    {
        private readonly Lock _gate = new();
        // The rows by request (transport, method, tool), by tool and by refusal, each in the order first seen, walked in
        // order (they are few: one per kind of request a run makes) under _gate.
        private readonly List<(string Transport, string Method, string Tool, Row Row)> _requests = [];
        private readonly List<(string Tool, Row Row)> _tools = [];
        private readonly List<(int Status, string Reason, long Count)> _refused = [];
        private readonly Histogram _all = new();
        private long _sessions, _closed, _cancelsSent, _sessionBytesIn, _sessionBytesOut;

        public TelemetryLevel Levels => TelemetryLevel.Mcp;

        public void OnMcp(in McpEvent e)
        {
            lock (_gate)
            {
                switch (e.Kind)
                {
                    case McpEventKind.RequestAnswered:
                    {
                        var row = RequestRow(e.Transport, e.Method ?? "", e.Tool ?? "");

                        row.Calls++;
                        row.Errors += e.Status >= 400 || e.Reason is not null ? 1 : 0;
                        row.BytesIn += e.BytesIn;
                        row.BytesOut += e.BytesOut;
                        row.Ms += e.Duration.TotalMilliseconds;
                        row.Times.Add(e.Duration);
                        _all.Add(e.Duration);
                        break;
                    }

                    case McpEventKind.ToolCallFinished or McpEventKind.ToolCallFailed or McpEventKind.ToolCallCancelled:
                    {
                        var row = ToolRow(e.Tool ?? "");

                        row.Calls++;
                        row.Errors += e.Kind == McpEventKind.ToolCallFailed ? 1 : 0;
                        row.Cancelled += e.Kind == McpEventKind.ToolCallCancelled ? 1 : 0;
                        row.Ms += e.Duration.TotalMilliseconds;
                        row.Times.Add(e.Duration);
                        break;
                    }

                    case McpEventKind.Refused:
                        Refused(e.Status, e.Reason ?? "");
                        break;
                    case McpEventKind.SessionOpened:
                        _sessions++;
                        break;
                    case McpEventKind.SessionClosed:
                        _closed++;
                        if (e.Transport != McpServerTransports.Http)
                        {
                            (_sessionBytesIn, _sessionBytesOut) = (_sessionBytesIn + e.BytesIn, _sessionBytesOut + e.BytesOut);
                        }

                        break;
                    case McpEventKind.CancelSent:
                        _cancelsSent++;
                        break;
                }
            }
        }

        // The row of a request kind, added in order the first time (under _gate).
        private Row RequestRow(string transport, string method, string tool)
        {
            foreach (var (t, m, k, row) in _requests)
            {
                if (string.Equals(t, transport, StringComparison.Ordinal) && string.Equals(m, method, StringComparison.Ordinal)
                    && string.Equals(k, tool, StringComparison.Ordinal))
                {
                    return row;
                }
            }

            var made = new Row();
            _requests.Add((transport, method, tool, made));
            return made;
        }

        // The row of a tool, added in order the first time (under _gate).
        private Row ToolRow(string tool)
        {
            foreach (var (t, row) in _tools)
            {
                if (string.Equals(t, tool, StringComparison.Ordinal))
                {
                    return row;
                }
            }

            var made = new Row();
            _tools.Add((tool, made));
            return made;
        }

        // A refusal counted with the others of its status and reason (under _gate).
        private void Refused(int status, string reason)
        {
            for (int i = 0; i < _refused.Count; i++)
            {
                if (_refused[i].Status == status && string.Equals(_refused[i].Reason, reason, StringComparison.Ordinal))
                {
                    _refused[i] = (status, reason, _refused[i].Count + 1);
                    return;
                }
            }

            _refused.Add((status, reason, 1));
        }

        public void Record(ProfileRun run)
        {
            lock (_gate)
            {
                if (_requests.Count == 0 && _tools.Count == 0 && _refused.Count == 0 && _sessions == 0 && _cancelsSent == 0)
                {
                    return;                                              // the run used no MCP: its report stays as it was
                }

                run.Record("mcp requests", _all.Count, "calls");
                run.Record("mcp request p50", _all.Quantile(0.5), "ms");
                run.Record("mcp request p99", _all.Quantile(0.99), "ms");
                run.Record("mcp request time", _requests.Sum(r => r.Row.Ms), "ms");
                run.Record("mcp bytes in", (_requests.Sum(r => r.Row.BytesIn) + _sessionBytesIn) / 1024.0, "KB");
                run.Record("mcp bytes out", (_requests.Sum(r => r.Row.BytesOut) + _sessionBytesOut) / 1024.0, "KB");
                run.Record("mcp tool calls", _tools.Sum(r => r.Row.Calls), "calls");
                run.Record("mcp sessions", _sessions);
                run.Record("mcp sessions closed", _closed);
                run.Record("mcp refused", _refused.Sum(r => r.Count), "calls");
                if (_cancelsSent > 0)
                {
                    run.Record("mcp cancels sent", _cancelsSent, "calls");
                }

                if (_requests.Count > 0)
                {
                    run.Add(new ProfileTable("mcp requests", ["transport", "method", "tool", "calls", "errors", "p50 ms", "p99 ms", "total ms", "B in", "B out"],
                        [.. _requests.OrderByDescending(r => r.Row.Ms).Select(r => (IReadOnlyList<string>)[r.Transport, r.Method, r.Tool, Text(r.Row.Calls),
                            Text(r.Row.Errors), Text(r.Row.Times.Quantile(0.5)), Text(r.Row.Times.Quantile(0.99)), Text(r.Row.Ms), Text(r.Row.BytesIn), Text(r.Row.BytesOut)])]));
                }

                if (_tools.Count > 0)
                {
                    run.Add(new ProfileTable("mcp tool calls", ["tool", "calls", "failed", "cancelled", "p50 ms", "p99 ms", "total ms"],
                        [.. _tools.OrderByDescending(t => t.Row.Ms).Select(t => (IReadOnlyList<string>)[t.Tool, Text(t.Row.Calls), Text(t.Row.Errors), Text(t.Row.Cancelled),
                            Text(t.Row.Times.Quantile(0.5)), Text(t.Row.Times.Quantile(0.99)), Text(t.Row.Ms)])]));
                }

                if (_refused.Count > 0)
                {
                    run.Add(new ProfileTable("mcp refused", ["status", "reason", "count"],
                        [.. _refused.OrderByDescending(r => r.Count).Select(r => (IReadOnlyList<string>)[Text(r.Status), r.Reason, Text(r.Count)])]));
                }
            }
        }

        private static string Text(double value) => value.ToString(value == Math.Floor(value) ? "0" : "0.###", CultureInfo.InvariantCulture);
    }
}
