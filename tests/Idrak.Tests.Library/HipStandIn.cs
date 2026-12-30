// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Idrak.Gpu.Hip;

/// <summary>
/// The HIP runtime's calls answered in this process, on a machine without one: device memory is host memory, a module or a
/// function is a number, and a launch is counted and runs nothing. A backend on it goes through all of HIP's own code (the
/// pool, the choices and their timing, the kernels written and assembled, each launch's arguments packed and checked), so
/// what a call costs the host is measured here; what the kernels compute is the GCN interpreter's tests' part, and a real
/// device's. The entry points are the process's: used only where no runtime was loaded, and taken away again on dispose.
/// </summary>
internal sealed unsafe class HipStandIn : IDisposable
{
    private static readonly ulong Memory = 8UL << 30;                // what the made-up device reports, all of it free

    private static nint s_handles;                                        // the last stream, event, module or function made

    /// <summary>Kernels launched since the process started.</summary>
    public static long Launches { get; private set; }

    /// <summary>The backend of the made-up device, disposed with this.</summary>
    public HipBackend Backend { get; }

    /// <param name="architecture">The target the kernels are assembled for.</param>
    /// <exception cref="InvalidOperationException">A runtime is loaded: its entry points are never replaced.</exception>
    public HipStandIn(string architecture)
    {
        if (HipRuntime.LoadedFrom.Length > 0)
        {
            throw new InvalidOperationException($"the HIP runtime is loaded from {HipRuntime.LoadedFrom}");
        }

        HipRuntime.hipSetDevice = &SetDevice;
        HipRuntime.hipMalloc = &Malloc;
        HipRuntime.hipFree = &Free;
        HipRuntime.hipMemGetInfo = &MemGetInfo;
        HipRuntime.hipMemcpyAsync = &Memcpy;
        HipRuntime.hipMemcpy2DAsync = &Memcpy2D;
        HipRuntime.hipMemsetD32Async = &MemsetD32;
        HipRuntime.hipStreamCreate = &Create;
        HipRuntime.hipStreamSynchronize = &Done;
        HipRuntime.hipStreamDestroy = &Done;
        HipRuntime.hipModuleLoadData = &ModuleLoadData;
        HipRuntime.hipModuleGetFunction = &ModuleGetFunction;
        HipRuntime.hipModuleLaunchKernel = &LaunchKernel;
        HipRuntime.hipModuleUnload = &Done;
        HipRuntime.hipEventCreate = &Create;
        HipRuntime.hipEventRecord = &EventRecord;
        HipRuntime.hipEventSynchronize = &Done;
        HipRuntime.hipEventElapsedTime = &EventElapsedTime;
        HipRuntime.hipEventDestroy = &Done;
        var limits = new HipDeviceLimits
        {
            Name = "Counted stand-in",
            Architecture = architecture,
            TotalMemory = (long)Memory,
            ComputeUnits = 8,
            WarpSize = 64,
            MaxThreadsPerBlock = 1024,
            MaxBlockDimX = 1024,
            MaxGridDimX = 1 << 24,
            MaxGridDimY = 1 << 24,
            MaxGridDimZ = 1 << 24,
            SharedMemoryPerBlock = 65536,
            L2CacheBytes = 1 << 20,
            MemoryBusWidth = 128,
            Major = 9,
            Minor = 0,
            Integrated = true,
            PciAddress = "0000:00:00.0",
        };
        Backend = HipBackend.CreateSeparate(new HipBackend.HipDevice(0, limits, RuntimeVersion: 60_200_000, DriverVersion: 1), new SeparateBackendOptions("stand-in", MemoryLimit: null));
    }

    public void Dispose()
    {
        Backend.Dispose();
        HipRuntime.hipSetDevice = null;
        HipRuntime.hipMalloc = null;
        HipRuntime.hipFree = null;
        HipRuntime.hipMemGetInfo = null;
        HipRuntime.hipMemcpyAsync = null;
        HipRuntime.hipMemcpy2DAsync = null;
        HipRuntime.hipMemsetD32Async = null;
        HipRuntime.hipStreamCreate = null;
        HipRuntime.hipStreamSynchronize = null;
        HipRuntime.hipStreamDestroy = null;
        HipRuntime.hipModuleLoadData = null;
        HipRuntime.hipModuleGetFunction = null;
        HipRuntime.hipModuleLaunchKernel = null;
        HipRuntime.hipModuleUnload = null;
        HipRuntime.hipEventCreate = null;
        HipRuntime.hipEventRecord = null;
        HipRuntime.hipEventSynchronize = null;
        HipRuntime.hipEventElapsedTime = null;
        HipRuntime.hipEventDestroy = null;
    }

    [UnmanagedCallersOnly]
    private static int SetDevice(int device) => HipRuntime.Success;

    [UnmanagedCallersOnly]
    private static int Done(IntPtr handle) => HipRuntime.Success;

    [UnmanagedCallersOnly]
    private static int Create(IntPtr* handle)
    {
        *handle = ++s_handles;
        return HipRuntime.Success;
    }

    [UnmanagedCallersOnly]
    private static int Malloc(ulong* pointer, nuint bytes)
    {
        *pointer = (ulong)NativeMemory.Alloc(bytes);
        return HipRuntime.Success;
    }

    [UnmanagedCallersOnly]
    private static int Free(ulong pointer)
    {
        NativeMemory.Free((void*)pointer);
        return HipRuntime.Success;
    }

    [UnmanagedCallersOnly]
    private static int MemGetInfo(nuint* free, nuint* total)
    {
        *free = *total = (nuint)Memory;
        return HipRuntime.Success;
    }

    [UnmanagedCallersOnly]
    private static int Memcpy(void* destination, void* source, nuint bytes, int kind, IntPtr stream)
    {
        NativeMemory.Copy(source, destination, bytes);
        return HipRuntime.Success;
    }

    [UnmanagedCallersOnly]
    private static int Memcpy2D(void* destination, nuint destinationPitch, void* source, nuint sourcePitch, nuint width, nuint height, int kind, IntPtr stream)
    {
        for (nuint row = 0; row < height; row++)
        {
            NativeMemory.Copy((byte*)source + row * sourcePitch, (byte*)destination + row * destinationPitch, width);
        }

        return HipRuntime.Success;
    }

    [UnmanagedCallersOnly]
    private static int MemsetD32(ulong destination, int value, nuint count, IntPtr stream)
    {
        for (nuint i = 0; i < count; i++)
        {
            Unsafe.WriteUnaligned((int*)destination + i, value);
        }

        return HipRuntime.Success;
    }

    [UnmanagedCallersOnly]
    private static int ModuleLoadData(IntPtr* module, void* image)
    {
        *module = ++s_handles;
        return HipRuntime.Success;
    }

    [UnmanagedCallersOnly]
    private static int ModuleGetFunction(IntPtr* function, IntPtr module, byte* name)
    {
        *function = ++s_handles;
        return HipRuntime.Success;
    }

    [UnmanagedCallersOnly]
    private static int LaunchKernel(IntPtr function, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ, uint sharedMemory, IntPtr stream, void** parameters,
        void** extra)
    {
        Launches++;
        return HipRuntime.Success;
    }

    [UnmanagedCallersOnly]
    private static int EventRecord(IntPtr recorded, IntPtr stream) => HipRuntime.Success;

    // Every run takes as long as any other, so a measurement keeps its default.
    [UnmanagedCallersOnly]
    private static int EventElapsedTime(float* milliseconds, IntPtr start, IntPtr end)
    {
        *milliseconds = 1f;
        return HipRuntime.Success;
    }
}
