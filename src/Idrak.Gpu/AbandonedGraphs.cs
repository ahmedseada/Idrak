// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Abstraction.Devices;

namespace Idrak.Gpu;

/// <summary>
/// Recorded graphs nothing holds any more that were never disposed, with the blocks they own, from the collector's thread
/// (<see cref="IGraphCaptureBackend.AbandonGraph"/>) to the device's next safe point. Adding one takes no lock a device call
/// is made under, so the collector never waits for the device or for a recording.
/// </summary>
internal sealed class AbandonedGraphs
{
    private readonly Lock _lock = new();
    private List<(IntPtr Executable, IntPtr Graph, List<Storage> Owned)> _graphs = [];
    private volatile bool _any;

    /// <summary>Whether there is one: a quick test for the safe points, which come often and find none.</summary>
    public bool Any => _any;

    /// <summary>Notes a graph to be destroyed.</summary>
    public void Add(IntPtr executable, IntPtr graph, List<Storage> owned)
    {
        lock (_lock)
        {
            _graphs.Add((executable, graph, owned));
            _any = true;
        }
    }

    /// <summary>The graphs noted so far; they are the caller's to destroy.</summary>
    public List<(IntPtr Executable, IntPtr Graph, List<Storage> Owned)> Take()
    {
        lock (_lock)
        {
            var graphs = _graphs;
            _graphs = [];
            _any = false;
            return graphs;
        }
    }
}
