// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Abstraction.Diagnostics;

namespace Idrak.Cli.Shared;

/// <summary>
/// What the devices said while a command ran (the library's telemetry at the devices' level: a device's failures, and its
/// notices, such as a setting naming a memory the device does not offer), collected from the command's start, before a
/// device opens, for the command's JSON (<c>device_events</c>): each different event once, in the order said.
/// </summary>
internal sealed class DeviceEvents : ITelemetryHook, IDisposable
{
    private readonly Lock _lock = new();
    private readonly List<(string Device, string? Operation, string Message, string? Hint)> _events = [];
    private readonly IDisposable _subscription;

    internal DeviceEvents() => _subscription = Telemetry.Subscribe(this);

    public TelemetryLevel Levels => TelemetryLevel.Devices;

    public void OnDeviceFailed(in DeviceFailed e)
    {
        var said = (e.Device, e.Operation, e.Message, e.Hint);
        lock (_lock)
        {
            if (!_events.Contains(said))
            {
                _events.Add(said);
            }
        }
    }

    /// <summary>The events as JSON (null for none).</summary>
    internal JsonArray? ToJson()
    {
        lock (_lock)
        {
            if (_events.Count == 0)
            {
                return null;
            }

            var array = new JsonArray();
            foreach (var (device, operation, message, hint) in _events)
            {
                var item = new JsonObject { ["device"] = device, ["message"] = message };
                if (operation is not null)
                {
                    item["operation"] = operation;
                }

                if (hint is not null)
                {
                    item["hint"] = hint;
                }

                array.Add((JsonNode)item);
            }

            return array;
        }
    }

    public void Dispose() => _subscription.Dispose();
}
