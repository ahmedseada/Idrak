// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using static Idrak.Gpu.Hip.HipRuntime;

namespace Idrak.Gpu.Hip;

/// <summary>
/// What a HIP device reports about itself, read once when the devices are probed. The kernels' block size and every
/// launch limit come from these values (<see cref="BlockSize"/>), never from the device's name; the architecture string
/// names the instruction-set target only.
/// </summary>
internal sealed record HipDeviceLimits
{
    /// <summary>The device's name as the runtime reports it.</summary>
    public required string Name { get; init; }

    /// <summary>The compiler target the runtime reports (gcnArchName, with its feature flags), or "" when not found.</summary>
    public required string Architecture { get; init; }

    public required long TotalMemory { get; init; }

    public required int ComputeUnits { get; init; }

    /// <summary>Lanes per wavefront: the hardware's SIMD width as reported (it differs between AMD generations).</summary>
    public required int WarpSize { get; init; }

    public required int MaxThreadsPerBlock { get; init; }

    public required int MaxBlockDimX { get; init; }

    public required int MaxGridDimX { get; init; }

    public required int MaxGridDimY { get; init; }

    /// <summary>Blocks a grid may have in z (a batch of products); 0 when the runtime does not say (one a launch then).</summary>
    public int MaxGridDimZ { get; init; }

    /// <summary>Shared memory (LDS) a block may use, in bytes.</summary>
    public required int SharedMemoryPerBlock { get; init; }

    public required int L2CacheBytes { get; init; }

    /// <summary>The compute units' peak clock the runtime reports (hipDeviceAttributeClockRate), in kHz; 0 when it reports none.</summary>
    public int ClockKhz { get; init; }

    public required int MemoryBusWidth { get; init; }

    public required int Major { get; init; }

    public required int Minor { get; init; }

    public required bool Integrated { get; init; }

    // What the device reports about reaching system memory (hipDeviceGetAttribute): 1 yes, 0 no, −1 where the runtime
    // gives no answer. Shown by `idrak devices -v` (DescribeHostAccess); CanMapHostMemory also decides whether HIP's
    // offloaded blocks have a second kind to measure (HipBackend.HostMemory.cs).

    /// <summary>Whether the device maps pinned host memory into its address space (hipDeviceAttributeCanMapHostMemory).</summary>
    public int CanMapHostMemory { get; init; } = -1;

    /// <summary>Whether a registered host pointer serves as the device's own (hipDeviceAttributeCanUseHostPointerForRegisteredMem).</summary>
    public int HostPointerForRegisteredMemory { get; init; } = -1;

    /// <summary>Whether the link between the device and the host supports native atomics (hipDeviceAttributeHostNativeAtomicSupported).</summary>
    public int HostNativeAtomics { get; init; } = -1;

    /// <summary>Whether the device reads pageable host memory without registering it (hipDeviceAttributePageableMemoryAccess).</summary>
    public int PageableMemoryAccess { get; init; } = -1;

    /// <summary>Whether that access goes through the host's page tables (hipDeviceAttributePageableMemoryAccessUsesHostPageTables).</summary>
    public int PageableMemoryUsesHostPageTables { get; init; } = -1;

    /// <summary>Whether the device allocates managed memory (hipDeviceAttributeManagedMemory).</summary>
    public int ManagedMemory { get; init; } = -1;

    /// <summary>Whether the host and the device may touch managed memory at once (hipDeviceAttributeConcurrentManagedAccess).</summary>
    public int ConcurrentManagedAccess { get; init; } = -1;

    /// <summary>Whether the host reaches managed memory directly, without migrating it (hipDeviceAttributeDirectManagedMemAccessFromHost).</summary>
    public int DirectManagedAccessFromHost { get; init; } = -1;

    /// <summary>"domain:bus:device" as reported (for a stable identity in caches), or "" when not reported.</summary>
    public required string PciAddress { get; init; }

    public Guid? Uuid { get; init; }

    /// <summary>
    /// The block size kernels run at: a quarter of the largest block (the CUDA rule), a power of two rounded down, and at
    /// least one wavefront.
    /// </summary>
    public int BlockSize
    {
        get
        {
            int largest = Math.Min(MaxThreadsPerBlock, MaxBlockDimX);
            int block = (int)BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, largest / 4));
            if (block > largest / 4)
            {
                block /= 2;                                                      // round down, not up
            }

            return Math.Max(block, WarpSize);
        }
    }

    /// <summary>
    /// Why the kernels cannot use these limits (values no device reports, such as a runtime that numbers its attributes
    /// differently), or null when they are usable. The kernels then stay off and every operation takes the host fallback.
    /// </summary>
    public string? Problem()
    {
        if (WarpSize <= 0 || WarpSize > 1024 || !BitOperations.IsPow2(WarpSize))
        {
            return $"the runtime reports a wavefront of {WarpSize} lanes";
        }

        if (MaxThreadsPerBlock < WarpSize || MaxThreadsPerBlock > 65536 || MaxBlockDimX < WarpSize)
        {
            return $"the runtime reports {MaxThreadsPerBlock} threads per block ({MaxBlockDimX} along x) with {WarpSize}-lane wavefronts";
        }

        if (SharedMemoryPerBlock < WarpSize * sizeof(float))
        {
            return $"the runtime reports {SharedMemoryPerBlock} bytes of shared memory per block";
        }

        if (MaxGridDimX <= 0 || MaxGridDimY <= 0)
        {
            return $"the runtime reports a grid of {MaxGridDimX} × {MaxGridDimY} blocks";
        }

        return null;
    }

    /// <summary>
    /// What the device reports about reaching system memory, for people: whether it is integrated (shares system memory
    /// with the host), maps host memory, takes a registered host pointer as its own, has the host's native atomics, reads
    /// pageable memory (through the host's page tables) and managed memory (with concurrent access, direct from the host).
    /// The attributes are separated by semicolons, so the line of facts they join (commas between facts) stays readable.
    /// </summary>
    public string DescribeHostAccess() =>
        $"integrated {(Integrated ? "yes" : "no")}; maps host memory {Answer(CanMapHostMemory)}; host pointer for registered memory {Answer(HostPointerForRegisteredMemory)}; "
        + $"host native atomics {Answer(HostNativeAtomics)}; pageable memory access {Answer(PageableMemoryAccess)} (through the host's page tables {Answer(PageableMemoryUsesHostPageTables)}); "
        + $"managed memory {Answer(ManagedMemory)} (concurrent access {Answer(ConcurrentManagedAccess)}; direct access from the host {Answer(DirectManagedAccessFromHost)})";

    // An attribute's answer: yes (1), no (0), not reported (−1), else the number the runtime gave.
    private static string Answer(int value) => value switch
    {
        1 => "yes",
        0 => "no",
        < 0 => "not reported",
        _ => value.ToString(System.Globalization.CultureInfo.InvariantCulture),
    };

    /// <summary>Reads device <paramref name="ordinal"/>'s limits (the runtime is loaded and initialized).</summary>
    public static unsafe HipDeviceLimits Read(int ordinal)
    {
        int device;
        Check(hipDeviceGet(&device, ordinal), nameof(hipDeviceGet));
        byte* name = stackalloc byte[256];
        name[0] = 0;
        Check(hipDeviceGetName(name, 256, device), nameof(hipDeviceGetName));
        nuint memory;
        Check(hipDeviceTotalMem(&memory, device), nameof(hipDeviceTotalMem));

        int Attribute(int attribute)
        {
            int value = 0;
            return hipDeviceGetAttribute(&value, attribute, ordinal) == Success ? value : 0;
        }

        int Reported(int attribute)
        {
            int value = 0;
            return hipDeviceGetAttribute(&value, attribute, ordinal) == Success ? value : -1;
        }

        Guid? uuid = null;
        if (hipDeviceGetUuid != null)
        {
            byte* bytes = stackalloc byte[16];
            if (hipDeviceGetUuid(bytes, device) == Success)
            {
                var id = new Guid(new ReadOnlySpan<byte>(bytes, 16));
                uuid = id == Guid.Empty ? null : id;
            }
        }

        int domain = Attribute(AttributePciDomainId), bus = Attribute(AttributePciBusId), slot = Attribute(AttributePciDeviceId);
        return new HipDeviceLimits
        {
            Name = Marshal.PtrToStringUTF8((IntPtr)name) ?? "",
            Architecture = ReadArchitecture(ordinal),
            TotalMemory = (long)memory,
            ComputeUnits = Attribute(AttributeMultiprocessorCount),
            WarpSize = Attribute(AttributeWarpSize),
            MaxThreadsPerBlock = Attribute(AttributeMaxThreadsPerBlock),
            MaxBlockDimX = Attribute(AttributeMaxBlockDimX),
            MaxGridDimX = Attribute(AttributeMaxGridDimX),
            MaxGridDimY = Attribute(AttributeMaxGridDimY),
            MaxGridDimZ = Attribute(AttributeMaxGridDimZ),
            SharedMemoryPerBlock = Attribute(AttributeMaxSharedMemoryPerBlock),
            L2CacheBytes = Attribute(AttributeL2CacheSize),
            ClockKhz = Math.Max(0, Attribute(AttributeClockRate)),
            MemoryBusWidth = Attribute(AttributeMemoryBusWidth),
            Major = Attribute(AttributeComputeCapabilityMajor),
            Minor = Attribute(AttributeComputeCapabilityMinor),
            Integrated = Attribute(AttributeIntegrated) != 0,
            CanMapHostMemory = Reported(AttributeCanMapHostMemory),
            HostPointerForRegisteredMemory = Reported(AttributeCanUseHostPointerForRegisteredMem),
            HostNativeAtomics = Reported(AttributeHostNativeAtomicSupported),
            PageableMemoryAccess = Reported(AttributePageableMemoryAccess),
            PageableMemoryUsesHostPageTables = Reported(AttributePageableMemoryAccessUsesHostPageTables),
            ManagedMemory = Reported(AttributeManagedMemory),
            ConcurrentManagedAccess = Reported(AttributeConcurrentManagedAccess),
            DirectManagedAccessFromHost = Reported(AttributeDirectManagedMemAccessFromHost),
            PciAddress = (domain | bus | slot) == 0 ? "" : $"{domain:x}:{bus:x}:{slot:x}",
            Uuid = uuid,
        };
    }

    // The device-properties struct is read into a buffer far larger than any release's struct, and the architecture
    // string is found by its content (see ArchitectureFrom): its offset moved when the struct grew (6.0, R0600).
    private static unsafe string ReadArchitecture(int ordinal)
    {
        var call = hipGetDevicePropertiesR0600 != null ? hipGetDevicePropertiesR0600 : hipGetDeviceProperties;
        if (call == null)
        {
            return "";
        }

        byte[] buffer = new byte[PropertiesBufferBytes];
        fixed (byte* p = buffer)
        {
            return call(p, ordinal) == Success ? ArchitectureFrom(buffer) : "";
        }
    }

    /// <summary>Bytes given to the device-properties call: several times the largest struct of any release (under 2 KiB).</summary>
    internal const int PropertiesBufferBytes = 16 * 1024;

    /// <summary>
    /// The compiler target in a device-properties struct: the first NUL-terminated string after the device name (the
    /// struct's first 256 bytes) that starts with the LLVM target prefix "gfx" and a digit, with its feature flags
    /// ("gfx90a:sramecc+:xnack-"); "" when there is none (the backend then compiles for the current device).
    /// </summary>
    internal static string ArchitectureFrom(ReadOnlySpan<byte> properties)
    {
        ReadOnlySpan<byte> prefix = "gfx"u8;
        for (int i = 256; i + prefix.Length < properties.Length; i += 4)          // the field follows 4-byte members
        {
            if (!properties[i..].StartsWith(prefix) || !char.IsAsciiDigit((char)properties[i + prefix.Length]) || properties[i - 1] != 0)
            {
                continue;
            }

            int end = i;
            while (end < properties.Length && end - i < 256 && properties[end] != 0)
            {
                end++;
            }

            string text = Encoding.ASCII.GetString(properties[i..end]);
            if (text.All(c => char.IsAsciiLetterOrDigit(c) || c is ':' or '+' or '-' or '_'))
            {
                return text;
            }
        }

        return "";
    }
}
