// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Reflection;
using System.Runtime.InteropServices;

namespace Idrak.Gpu.Cuda;

/// <summary>Thrown when a CUDA driver call or kernel fails (a <see cref="DeviceException"/>: reported to telemetry).</summary>
public sealed class CudaException(string message) : DeviceException("cuda", message);

/// <summary>
/// Bindings to the CUDA driver API. The driver ships with the NVIDIA display driver
/// (nvcuda.dll on Windows, libcuda.so.1 on Linux), so nothing beyond the NVIDIA driver is required:
/// no CUDA toolkit, cuBLAS, cuDNN or TensorFlow binaries.
/// </summary>
internal static unsafe partial class CudaDriver
{
    private const string Library = "cuda";

    static CudaDriver()
    {
        NativeLibrary.SetDllImportResolver(typeof(CudaDriver).Assembly, Resolve);
    }

    /// <summary>Loads the driver library; returns false (with a reason) when no NVIDIA driver is installed.</summary>
    public static bool TryLoad(out string reason)
    {
        foreach (var name in CandidateNames())
        {
            if (NativeLibrary.TryLoad(name, out var handle))
            {
                NativeLibrary.Free(handle);
                reason = "";
                return true;
            }
        }

        reason = CandidateNames().Length == 0 ? "CUDA is not used on this operating system"
            : $"the NVIDIA driver library ({string.Join(" / ", CandidateNames())}) was not found";
        return false;
    }

    private static IntPtr Resolve(string name, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (name != Library)
        {
            return IntPtr.Zero;
        }

        foreach (var candidate in CandidateNames())
        {
            if (NativeLibrary.TryLoad(candidate, assembly, searchPath, out var handle))
            {
                return handle;
            }
        }

        return IntPtr.Zero;
    }

    private static string[] CandidateNames() =>
        OperatingSystem.IsWindows() ? ["nvcuda.dll"] :
        OperatingSystem.IsLinux() ? ["libcuda.so.1", "libcuda.so"] :
        [];

    public static void Check(int result, string call)
    {
        if (result != 0)
        {
            throw new CudaException($"{call} failed: {Describe(result)}");
        }
    }

    // The driver's name for an error code, with the code.
    public static string Describe(int result)
    {
        string name = "CUDA_ERROR";
        if (cuGetErrorName(result, out var text) == 0 && text != null)
        {
            name = Marshal.PtrToStringAnsi((IntPtr)text) ?? name;
        }

        return $"{name} ({result})";
    }

    public const int ErrorOutOfMemory = 2;

    public const int JitErrorLogBuffer = 5;
    public const int JitErrorLogBufferSizeBytes = 6;

    public const int AttributeMultiprocessorCount = 16;
    public const int AttributeComputeCapabilityMajor = 75;
    public const int AttributeComputeCapabilityMinor = 76;

    [LibraryImport(Library)]
    public static partial int cuInit(uint flags);

    [LibraryImport(Library)]
    public static partial int cuDriverGetVersion(out int version);

    [LibraryImport(Library)]
    public static partial int cuDeviceGetCount(out int count);

    [LibraryImport(Library)]
    public static partial int cuDeviceGet(out int device, int ordinal);

    /// <summary>The device's 16-byte UUID (the same one Vulkan reports as deviceUUID for that card); needs only cuInit.</summary>
    [LibraryImport(Library)]
    public static partial int cuDeviceGetUuid(byte* uuid, int device);

    [LibraryImport(Library)]
    public static partial int cuDeviceGetName(byte* name, int length, int device);

    [LibraryImport(Library)]
    public static partial int cuDeviceGetAttribute(out int value, int attribute, int device);

    [LibraryImport(Library, EntryPoint = "cuDeviceTotalMem_v2")]
    public static partial int cuDeviceTotalMem(out nuint bytes, int device);

    [LibraryImport(Library, EntryPoint = "cuDevicePrimaryCtxRetain")]
    public static partial int cuDevicePrimaryCtxRetain(out IntPtr context, int device);

    // Gives back one retain of the device's primary context (a disposed separate backend's).
    [LibraryImport(Library, EntryPoint = "cuDevicePrimaryCtxRelease_v2")]
    public static partial int cuDevicePrimaryCtxRelease(int device);

    [LibraryImport(Library)]
    public static partial int cuModuleUnload(IntPtr module);

    [LibraryImport(Library)]
    public static partial int cuCtxSetCurrent(IntPtr context);

    [LibraryImport(Library)]
    public static partial int cuCtxGetCurrent(out IntPtr context);

    [LibraryImport(Library)]
    public static partial int cuCtxSynchronize();

    [LibraryImport(Library)]
    public static partial int cuModuleLoadDataEx(out IntPtr module, byte* image, uint numOptions, int* options, void** optionValues);

    [LibraryImport(Library)]
    public static partial int cuModuleLoadData(out IntPtr module, byte* image);

    // The driver's linker: PTX compiled into a cubin on the calling thread (several threads at once on one context).
    [LibraryImport(Library)]
    public static partial int cuLinkCreate_v2(uint numOptions, int* options, void** optionValues, out IntPtr state);

    [LibraryImport(Library)]
    public static partial int cuLinkAddData_v2(IntPtr state, int type, byte* data, nuint size, byte* name, uint numOptions, int* options, void** optionValues);

    [LibraryImport(Library)]
    public static partial int cuLinkComplete(IntPtr state, out IntPtr cubin, out nuint size);

    [LibraryImport(Library)]
    public static partial int cuLinkDestroy(IntPtr state);

    /// <summary>CU_JIT_INPUT_PTX: cuLinkAddData's input kind for PTX text.</summary>
    public const int JitInputPtx = 1;

    [LibraryImport(Library)]
    public static partial int cuModuleGetFunction(out IntPtr function, IntPtr module, byte* name);

    /// <summary>The offset and size of a kernel's parameter <paramref name="index"/>; CUDA_ERROR_INVALID_VALUE past its last (CUDA 12.4 drivers on).</summary>
    [LibraryImport(Library)]
    public static partial int cuFuncGetParamInfo(IntPtr function, nuint index, out nuint offset, out nuint size);

    public const int FunctionAttributeMaxDynamicSharedSizeBytes = 8;

    /// <summary>CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: the percent of each SM's L1 and shared memory a kernel prefers as shared memory (a hint).</summary>
    public const int FunctionAttributePreferredSharedMemoryCarveout = 9;

    [LibraryImport(Library)]
    public static partial int cuFuncSetAttribute(IntPtr function, int attribute, int value);

    /// <summary>CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: the static shared memory a kernel declares.</summary>
    public const int FunctionAttributeSharedSizeBytes = 1;

    [LibraryImport(Library)]
    public static partial int cuFuncGetAttribute(out int value, int attribute, IntPtr function);

    [LibraryImport(Library, EntryPoint = "cuMemAlloc_v2")]
    public static partial int cuMemAlloc(out ulong pointer, nuint bytes);

    [LibraryImport(Library, EntryPoint = "cuMemFree_v2")]
    public static partial int cuMemFree(ulong pointer);

    [LibraryImport(Library, EntryPoint = "cuMemGetInfo_v2")]
    public static partial int cuMemGetInfo(out nuint free, out nuint total);

    /// <summary>CU_LIMIT_STACK_SIZE: the stack of each CUDA thread, in bytes (cuCtxSetLimit).</summary>
    public const int LimitStackSize = 0;

    [LibraryImport(Library)]
    public static partial int cuCtxSetLimit(int limit, nuint value);

    [LibraryImport(Library)]
    public static partial int cuCtxGetLimit(out nuint value, int limit);

    /// <summary>CUmemAllocationProp: pinned device memory on one device (the fields cuMemGetAllocationGranularity reads).</summary>
    [StructLayout(LayoutKind.Explicit, Size = 32)]
    public struct MemAllocationProp
    {
        [FieldOffset(0)] public int Type;                                 // CU_MEM_ALLOCATION_TYPE_PINNED = 1
        [FieldOffset(4)] public int RequestedHandleTypes;
        [FieldOffset(8)] public int LocationType;                         // CU_MEM_LOCATION_TYPE_DEVICE = 1
        [FieldOffset(12)] public int LocationId;
    }

    [LibraryImport(Library)]
    public static partial int cuMemGetAllocationGranularity(out nuint granularity, in MemAllocationProp prop, int option);

    [LibraryImport(Library)]
    public static partial int cuMemHostAlloc(out IntPtr pointer, nuint bytes, uint flags);

    [LibraryImport(Library, EntryPoint = "cuMemHostGetDevicePointer_v2")]
    public static partial int cuMemHostGetDevicePointer(out ulong device, IntPtr host, uint flags);

    [LibraryImport(Library)]
    public static partial int cuMemFreeHost(IntPtr pointer);

    public const uint HostAllocPortable = 1, HostAllocDeviceMap = 2;

    [LibraryImport(Library, EntryPoint = "cuMemcpyHtoD_v2")]
    public static partial int cuMemcpyHtoD(ulong destination, void* source, nuint bytes);

    [LibraryImport(Library, EntryPoint = "cuMemcpyDtoH_v2")]
    public static partial int cuMemcpyDtoH(void* destination, ulong source, nuint bytes);

    [LibraryImport(Library, EntryPoint = "cuMemcpyDtoD_v2")]
    public static partial int cuMemcpyDtoD(ulong destination, ulong source, nuint bytes);

    /// <summary>Whether <paramref name="device"/> can reach <paramref name="peer"/>'s memory directly (1) or not (0).</summary>
    [LibraryImport(Library)]
    public static partial int cuDeviceCanAccessPeer(out int canAccess, int device, int peer);

    /// <summary>Lets the current context reach <paramref name="peerContext"/>'s memory (once per pair; again: <see cref="ErrorPeerAccessAlreadyEnabled"/>).</summary>
    [LibraryImport(Library)]
    public static partial int cuCtxEnablePeerAccess(IntPtr peerContext, uint flags);

    public const int ErrorPeerAccessAlreadyEnabled = 704;

    /// <summary>A copy between the memory of two contexts' devices, queued on a stream.</summary>
    [LibraryImport(Library)]
    public static partial int cuMemcpyPeerAsync(ulong destination, IntPtr destinationContext, ulong source, IntPtr sourceContext, nuint bytes, IntPtr stream);

    [LibraryImport(Library, EntryPoint = "cuMemsetD32_v2")]
    public static partial int cuMemsetD32(ulong destination, uint value, nuint count);

    [LibraryImport(Library)]
    public static partial int cuLaunchKernel(
        IntPtr function,
        uint gridX, uint gridY, uint gridZ,
        uint blockX, uint blockY, uint blockZ,
        uint sharedMemBytes, IntPtr stream, void** kernelParams, void** extra);

    /// <summary>A launch's settings for <see cref="cuLaunchKernelEx"/> (CUlaunchConfig): the grid, the block, its dynamic shared memory, the stream and the launch's attributes.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct LaunchConfig
    {
        public uint GridX, GridY, GridZ, BlockX, BlockY, BlockZ, SharedBytes;
        public IntPtr Stream;
        public LaunchAttribute* Attributes;
        public uint Count;
    }

    /// <summary>One launch attribute (CUlaunchAttribute: its id, then its value, a 64-byte union, at byte 8).</summary>
    [StructLayout(LayoutKind.Explicit, Size = 72)]
    public struct LaunchAttribute
    {
        [FieldOffset(0)]
        public int Id;

        [FieldOffset(8)]
        public int Value;
    }

    /// <summary>
    /// CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: the kernel may begin before the stream's kernel before it has
    /// ended (compute 9.0 and later); it reads nothing of that kernel's before griddepcontrol.wait.
    /// </summary>
    public const int LaunchAttributeProgrammaticStreamSerialization = 6;

    [LibraryImport(Library)]
    public static partial int cuLaunchKernelEx(LaunchConfig* config, IntPtr function, void** kernelParams, void** extra);

    /// <summary>
    /// A launch whose blocks are all resident at once (or the launch fails), so they may wait on each other: a grid
    /// barrier. The grid must fit what <see cref="cuOccupancyMaxActiveBlocksPerMultiprocessor"/> reports.
    /// </summary>
    [LibraryImport(Library)]
    public static partial int cuLaunchCooperativeKernel(
        IntPtr function,
        uint gridX, uint gridY, uint gridZ,
        uint blockX, uint blockY, uint blockZ,
        uint sharedMemBytes, IntPtr stream, void** kernelParams);

    /// <summary>How many blocks of <paramref name="blockSize"/> threads of a kernel one multiprocessor holds at once.</summary>
    [LibraryImport(Library)]
    public static partial int cuOccupancyMaxActiveBlocksPerMultiprocessor(out int blocks, IntPtr function, int blockSize, nuint dynamicSharedBytes);

    [LibraryImport(Library)]
    public static partial int cuGetErrorName(int error, out byte* text);

    // Streams, asynchronous copies and CUDA Graphs (stream capture).

    public const int StreamCaptureModeRelaxed = 2;

    [LibraryImport(Library)]
    public static partial int cuStreamCreate(out IntPtr stream, uint flags);

    [LibraryImport(Library, EntryPoint = "cuStreamDestroy_v2")]
    public static partial int cuStreamDestroy(IntPtr stream);

    [LibraryImport(Library)]
    public static partial int cuStreamSynchronize(IntPtr stream);

    [LibraryImport(Library)]
    public static partial int cuEventCreate(out IntPtr e, uint flags);

    [LibraryImport(Library)]
    public static partial int cuEventRecord(IntPtr e, IntPtr stream);

    /// <summary>Makes later work on <paramref name="stream"/> wait for <paramref name="e"/> (no host wait).</summary>
    [LibraryImport(Library)]
    public static partial int cuStreamWaitEvent(IntPtr stream, IntPtr e, uint flags);

    [LibraryImport(Library)]
    public static partial int cuEventSynchronize(IntPtr e);

    [LibraryImport(Library)]
    public static partial int cuEventElapsedTime(out float milliseconds, IntPtr start, IntPtr end);

    [LibraryImport(Library, EntryPoint = "cuEventDestroy_v2")]
    public static partial int cuEventDestroy(IntPtr e);

    public const uint EventDisableTiming = 2;

    /// <summary>0 when the event's work has completed, ErrorNotReady while it is pending.</summary>
    [LibraryImport(Library)]
    public static partial int cuEventQuery(IntPtr e);

    public const int ErrorNotReady = 600;

    [LibraryImport(Library, EntryPoint = "cuMemcpyHtoDAsync_v2")]
    public static partial int cuMemcpyHtoDAsync(ulong destination, void* source, nuint bytes, IntPtr stream);

    [LibraryImport(Library, EntryPoint = "cuMemcpyDtoHAsync_v2")]
    public static partial int cuMemcpyDtoHAsync(void* destination, ulong source, nuint bytes, IntPtr stream);

    /// <summary>A stream that does not wait for (or hold up) the legacy default stream.</summary>
    public const uint StreamNonBlocking = 1;

    [LibraryImport(Library)]
    public static partial int cuMemsetD32Async(ulong destination, uint value, nuint count, IntPtr stream);

    [LibraryImport(Library, EntryPoint = "cuMemcpyDtoDAsync_v2")]
    public static partial int cuMemcpyDtoDAsync(ulong destination, ulong source, nuint bytes, IntPtr stream);

    [LibraryImport(Library, EntryPoint = "cuStreamBeginCapture_v2")]
    public static partial int cuStreamBeginCapture(IntPtr stream, int mode);

    [LibraryImport(Library)]
    public static partial int cuStreamEndCapture(IntPtr stream, out IntPtr graph);

    [LibraryImport(Library)]
    public static partial int cuGraphInstantiateWithFlags(out IntPtr executable, IntPtr graph, ulong flags);

    [LibraryImport(Library)]
    public static partial int cuGraphLaunch(IntPtr executable, IntPtr stream);

    [LibraryImport(Library)]
    public static partial int cuGraphUpload(IntPtr executable, IntPtr stream);

    [LibraryImport(Library)]
    public static partial int cuGraphExecDestroy(IntPtr executable);

    [LibraryImport(Library)]
    public static partial int cuGraphDestroy(IntPtr graph);

    // The token loop's graph (CudaBackend.Loop.cs): a graph built node by node, its WHILE node's condition (a CUDA 12.3
    // driver), the recorded step as a child graph of the node's body, and the kernel that counts the steps down.

    [LibraryImport(Library)]
    public static partial int cuGraphCreate(out IntPtr graph, uint flags);

    [LibraryImport(Library)]
    public static partial int cuGraphGetNodes(IntPtr graph, IntPtr* nodes, nuint* count);

    [LibraryImport(Library)]
    public static partial int cuGraphConditionalHandleCreate(out ulong handle, IntPtr graph, IntPtr context, uint defaultLaunchValue, uint flags);

    [LibraryImport(Library)]
    public static partial int cuGraphAddNode_v2(out IntPtr node, IntPtr graph, IntPtr* dependencies, void* edges, nuint count, void* parameters);

    [LibraryImport(Library)]
    public static partial int cuGraphAddChildGraphNode(out IntPtr node, IntPtr graph, IntPtr* dependencies, nuint count, IntPtr child);

    [LibraryImport(Library)]
    public static partial int cuGraphAddKernelNode_v2(out IntPtr node, IntPtr graph, IntPtr* dependencies, nuint count, void* parameters);
}
