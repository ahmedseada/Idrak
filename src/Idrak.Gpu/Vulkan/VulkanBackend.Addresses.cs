// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Collections.Concurrent;
using System.Text;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// Storages read by address (VK_KHR_buffer_device_address, core in Vulkan 1.2). A dispatch binds a handful of storages, so
// an operation over many (a mixture's experts: one weight each, hundreds of them) would take a dispatch for each. Where the
// device reports addresses, one dispatch reads them all: it is cut by the rows of x, and each workgroup finds its rows'
// expert in the offsets and that expert's weight, scales, zero points and bias in a table of addresses (AddressTables). The
// storages behind the addresses are none of the dispatch's bindings, so it is told of them apart (DispatchReading), for the
// barriers, the host's waits and a recorded graph's blocks to count them.
//
// Every output is the same chain of fused multiply-adds either way, so the results are those of a dispatch an expert, bit
// for bit: the way every device without addresses takes, and any with IDRAK_VULKAN_ADDRESSES=0.
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>What a device reports of buffer addresses.</summary>
    /// <param name="Enabled">The feature is reported: enabled at device creation.</param>
    /// <param name="Extension">Enabled through VK_KHR_buffer_device_address (else as core Vulkan 1.2).</param>
    internal readonly record struct AddressSupport(bool Enabled, bool Extension);

    /// <summary>Tests: false makes backends created afterwards leave buffer addresses off; IDRAK_VULKAN_ADDRESSES=0 sets it
    /// for a process.</summary>
    internal static bool? AddressesOverride { get; set; } = Environment.GetEnvironmentVariable("IDRAK_VULKAN_ADDRESSES") is "0" or "false" ? false : null;

    private static readonly byte[] BufferDeviceAddressName = Encoding.ASCII.GetBytes(BufferDeviceAddressExtension + "\0");

    private readonly AddressSupport _addresses;

    // vkGetBufferDeviceAddress, or its extension's name for it; null without the feature.
    private readonly delegate* unmanaged<IntPtr, VkBufferDeviceAddressInfo*, ulong> _bufferAddress;

    // The storages behind the addresses of the command being recorded, reused under _gate like _commandBlocks.
    private VulkanBlock[] _addressedBlocks = [];

    // The tables of experts' addresses the dispatches read, and the kernels over float32 experts, by whether they are the
    // gated pairs' and the rows an invocation takes.
    private AddressTables? _expertTables;
    private readonly ConcurrentDictionary<(bool Gated, int Rows), VulkanKernel> _expertKernels = new();

    /// <summary>Whether kernels read storages by address on this device.</summary>
    internal bool Addresses => _addresses.Enabled;

    internal AddressTables ExpertTables => _expertTables ?? Interlocked.CompareExchange(ref _expertTables, new AddressTables(this), null) ?? _expertTables;

    // What the device reports, read before the device is created.
    private static AddressSupport ProbeAddresses(PhysicalDevice physical)
    {
        if (AddressesOverride == false)
        {
            return default;
        }

        uint instance = MakeVersion(1, 1);
        if (Exports(nameof(vkEnumerateInstanceVersion)) && vkEnumerateInstanceVersion(out uint loader) == Success)
        {
            instance = Math.Min(loader & ~0xFFFu, MakeVersion(1, 3));                // as the instance was created
        }

        bool core = Math.Min(physical.Properties.ApiVersion, instance) >= MakeVersion(1, 2);
        if (!core && !HasExtension(physical.Handle, BufferDeviceAddressExtension))
        {
            return default;
        }

        var addresses = new VkPhysicalDeviceBufferDeviceAddressFeatures { SType = StructurePhysicalDeviceBufferDeviceAddressFeatures };
        var features = new VkPhysicalDeviceFeatures2 { SType = StructurePhysicalDeviceFeatures2, PNext = &addresses };
        vkGetPhysicalDeviceFeatures2(physical.Handle, &features);
        return addresses.BufferDeviceAddress != 0 ? new AddressSupport(true, !core) : default;
    }

    // The address of a storage's buffer, asked once a block.
    private ulong AddressOf(Storage storage)
    {
        var block = BlockOf(storage);
        if (block.Address == 0)
        {
            var info = new VkBufferDeviceAddressInfo { SType = StructureBufferDeviceAddressInfo, Buffer = block.Buffer };
            block.Address = _bufferAddress(_device, &info);
        }

        return block.Address;
    }

    // Dispatch, over storages the kernel reads by address besides those it binds (null: an address it was given none for).
    private void DispatchReading(VulkanKernel kernel, uint groupsX, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> pushConstants, ReadOnlySpan<Storage?> reads)
    {
        if (storages.Length != kernel.Bindings || pushConstants.Length != kernel.PushConstantBytes)
        {
            throw new ArgumentException($"Vulkan kernel '{kernel.Name}' binds {kernel.Bindings} storages and takes {kernel.PushConstantBytes} bytes of push constants; {storages.Length} and {pushConstants.Length} given.", nameof(storages));
        }

        Enqueue(kernel, groupsX, 1, 1, storages, pushConstants, default, counts: null, countsOffset: 0, reads);
    }

    // The rows of x an invocation takes: as many as an expert has when they share the rows evenly (the host never learns the counts).
    private static int ExpertRowsTogether(int rows, int experts) =>
        (int)Math.Clamp(System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, rows / Math.Max(1, experts))), 1, VulkanKernels.ExpertRows);

    // One dispatch over experts of these four storages each (their addresses in the table's order), its workgroups the
    // `together` rows by the outputs; `push` after the rows, the first expert's place in the offsets and the experts' count.
    private void DispatchExperts(VulkanKernel kernel, Storage x, Storage offsets, Storage? tables, Storage y, ReadOnlySpan<Storage?> storages, int first, int rows, int n, int together,
        ReadOnlySpan<byte> push)
    {
        int count = storages.Length / VulkanKernels.ExpertAddresses;
        ulong[] addresses = ArrayPool<ulong>.Shared.Rent(storages.Length);
        Storage? table = null;
        try
        {
            for (int i = 0; i < storages.Length; i++)
            {
                addresses[i] = storages[i] is { } storage ? AddressOf(storage) : 0;
            }

            table = ExpertTables.Take(addresses.AsSpan(0, storages.Length), _capture is { } capture && capture.Thread == Environment.CurrentManagedThreadId, LiveGraphs > 0);
            Span<byte> b = stackalloc byte[64];
            new Push(b).I(rows).I(first).I(count);
            push.CopyTo(b[12..]);
            long groups = (long)((rows + together - 1) / together) * ((n + Width - 1) / Width);
            ReadOnlySpan<Storage> bound = tables is null ? [x, offsets, table, y] : [x, offsets, table, tables, y];
            DispatchReading(kernel, (uint)Math.Min(groups, Limits.MaxGroupsX), bound, b[..(12 + push.Length)], storages);
        }
        finally
        {
            table?.Release();
            ArrayPool<ulong>.Shared.Return(addresses);
        }
    }

    // The kernel of the float32 experts' products or gated pairs, made on first use.
    private VulkanKernel ExpertKernel(bool gated, int together) => _expertKernels.TryGetValue((gated, together), out var known) ? known
        : _expertKernels.GetOrAdd((gated, together), key =>
        {
            var k = VulkanKernels.Experts(Width, key.Rows, key.Gated);
            return new VulkanKernel(k.Words, k.Bindings, k.PushBytes, k.Name, k.Writes);
        });
}
