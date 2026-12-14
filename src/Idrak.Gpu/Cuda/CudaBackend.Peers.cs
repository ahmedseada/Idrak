// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

// Copies between the devices of two ranks (plan 23, phase C5: the "nvlink" transport): device to device inside one card
// (two backends carved from it share its memory), a peer copy between two cards the driver lets reach each other (peer
// access enabled once per pair, remembered), and through host memory otherwise (Backend.CopyTo's own path).
internal sealed unsafe partial class CudaBackend : IPeerCopyBackend
{
    // Whether this device reaches each other device's memory, by the other's ordinal: 0 not asked yet, 1 it does (peer access
    // enabled), 2 it does not; one slot a device, made with the backend and written once each is asked.
    private readonly int[] _peers;

    bool IPeerCopyBackend.ReachesDirectly(Backend destination) =>
        destination is CudaBackend other && (other._deviceHandle == _deviceHandle || Peer(other));

    // Backend.CopyTo has checked the arguments and found the destination on another CUDA backend this one reaches.
    void IPeerCopyBackend.CopyToPeer(Storage source, Storage destination, int count)
    {
        var other = (CudaBackend)destination.Backend;
        other.Synchronize();                                       // the destination's queued work finishes before the copy writes
        using var operation = EnterOperation();                    // addresses read until the work is queued (the move guard)
        using var theirs = other.EnterOperation();
        MakeCurrent();
        using var use = UseStream();
        nuint bytes = (nuint)count * sizeof(float);
        if (other._deviceHandle == _deviceHandle)
        {
            Check(cuMemcpyDtoDAsync(P(destination), P(source), bytes, _stream), nameof(cuMemcpyDtoDAsync));
        }
        else
        {
            Check(cuMemcpyPeerAsync(P(destination), other._context, P(source), _context, bytes, _stream), nameof(cuMemcpyPeerAsync));
        }

        Check(cuStreamSynchronize(_stream), nameof(cuStreamSynchronize));
    }

    private bool Peer(CudaBackend other)
    {
        int known = Volatile.Read(ref _peers[other._ordinal]);
        if (known != 0)
        {
            return known == 1;
        }

        bool reaches = false;
        if (cuDeviceCanAccessPeer(out int can, _deviceHandle, other._deviceHandle) == 0 && can != 0)
        {
            MakeCurrent();
            int result = cuCtxEnablePeerAccess(other._context, 0);
            reaches = result == 0 || result == ErrorPeerAccessAlreadyEnabled;
        }

        Volatile.Write(ref _peers[other._ordinal], reaches ? 1 : 2);
        return reaches;
    }
}
