// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Abstraction;

/// <summary>
/// A module's tensors as they were before it moved to another device (<see cref="Move"/>), kept so that moving it back takes
/// them again instead of copying its values there. For weights that inference only reads and that move often: experts placed
/// apart, copied to the device when they are picked. The kept tensors hold their memory until the module is back or
/// <see cref="Dispose"/>; one whose copy was written into since (<see cref="Devices.Storage.Version"/>) is not taken again, its
/// values are copied back as they are now.
/// </summary>
public sealed class KeptTensors : IDisposable
{
    // The object whose Move runs on this thread: Module.MoveTensor asks it for each tensor, whatever layer moves it.
    [ThreadStatic]
    private static KeptTensors? s_moving;

    // By the copy that took its place: the tensor before the move, and the copy's version then.
    private readonly Dictionary<Tensor, (Tensor Before, int Version)> _before = new(ReferenceEqualityComparer.Instance);
    private bool _keep;
    private long _copied;

    /// <summary>The bytes the kept tensors hold.</summary>
    public long Bytes
    {
        get
        {
            long bytes = 0;
            foreach (var (before, _) in _before.Values)
            {
                bytes += (long)before.Storage.Length * sizeof(float);
            }

            return bytes;
        }
    }

    internal static KeptTensors? Moving => s_moving;

    /// <summary>
    /// Moves <paramref name="module"/> to <paramref name="device"/>: a tensor kept from there is taken again, any other is copied.
    /// With <paramref name="keep"/>, the tensors copied are kept where they were; else they are released, as
    /// <see cref="Module.To(Device)"/> releases them.
    /// </summary>
    /// <returns>The bytes copied (0 when every tensor was still there).</returns>
    public long Move(Module module, Device device, bool keep)
    {
        ArgumentNullException.ThrowIfNull(module);
        ArgumentNullException.ThrowIfNull(device);
        var outer = s_moving;
        (s_moving, _keep, _copied) = (this, keep, 0);
        try
        {
            module.To(device);
            return _copied;
        }
        finally
        {
            s_moving = outer;
        }
    }

    // The tensor `moved` was copied from, when it is on `device` and nothing was written into the copy since; the caller
    // releases the copy.
    internal Tensor? TakeBack(Tensor moved, Device device)
    {
        if (!_before.TryGetValue(moved, out var kept) || kept.Before.Device != device || kept.Version != moved.Storage.Version)
        {
            return null;
        }

        _before.Remove(moved);
        return kept.Before;
    }

    // `tensor` was copied to `moved`: whether it is kept (its owner does not release it). A copy moved on to a third device
    // keeps what it was itself copied from.
    internal bool Keep(Tensor tensor, Tensor moved)
    {
        _copied += (long)moved.Storage.Length * sizeof(float);
        if (_before.Remove(tensor, out var earlier))
        {
            if (earlier.Version == tensor.Storage.Version)
            {
                _before.Add(moved, (earlier.Before, moved.Storage.Version));
            }
            else
            {
                earlier.Before.Dispose();
            }

            return false;
        }

        if (_keep)
        {
            _before.Add(moved, (tensor, moved.Storage.Version));
        }

        return _keep;
    }

    /// <summary>Releases the kept tensors: the module stays where it is, and moving it back copies its values.</summary>
    public void Dispose()
    {
        foreach (var (before, _) in _before.Values)
        {
            before.Dispose();
        }

        _before.Clear();
    }
}
