// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using Idrak.Abstraction.Operations;
using Idrak.Gpu.Abstractions;

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// A compute kernel for a Vulkan device (<see cref="Dispatch"/>): SPIR-V 1.3 words (Vulkan 1.1), entry point "main", its
/// local size in the module. Descriptor set 0 binding i is the i-th storage of a dispatch (a storage buffer of 32-bit
/// words); its scalars are one push-constant block of <see cref="PushConstantBytes"/> bytes. Each backend builds the
/// pipeline once, on the kernel's first dispatch there, and keeps it. <see cref="Writes"/> tells the runtime which
/// bindings the kernel stores into, so it orders a dispatch after earlier ones only where they touch the same storages.
/// The library's own kernels are generated in C#; a plug-in ships the words of its own (compiled from GLSL, say) and
/// dispatches them on any backend that dispatches Vulkan kernels (<see cref="IVulkanKernelDispatcher"/>).
/// </summary>
/// <example>
/// <code>
/// static readonly VulkanKernel Scale = new(ScaleWords, bindings: 3, pushConstantBytes: 8, "my_scale_rows", writes: 0b100);
///
/// Scale.Dispatch(backend, (uint)Math.Clamp((n + 63) / 64, 1, 65535), 1, 1, [rows, scales, output],
///     MemoryMarshal.AsBytes&lt;int&gt;([n, width]));
/// </code>
/// </example>
public sealed class VulkanKernel : IDeviceKernel
{
    /// <summary>The largest push-constant block a kernel may declare (the least every Vulkan device supports).</summary>
    public const int MaxPushConstantBytes = 128;

    /// <summary>The most storages a kernel binds (one bit each in <see cref="Writes"/>).</summary>
    public const int MaxBindings = 64;

    private const uint SpirvMagic = 0x07230203;

    /// <summary>A kernel from its SPIR-V words; <paramref name="writes"/> has bit i set when it writes binding i (all of them when null).</summary>
    public VulkanKernel(uint[] spirv, int bindings, int pushConstantBytes, string name = "kernel", ulong? writes = null)
        : this(spirv, bindings, pushConstantBytes, name, writes, facts: null)
    {
    }

    /// <summary>A kernel the library generated: its facts (workgroup width, subgroup operations) as its builder made them.</summary>
    internal VulkanKernel(SpirvKernel built)
        : this(built.Words, built.Bindings, built.PushBytes, built.Name, built.Writes, facts: (built.LocalSizeX, built.UsesSubgroups))
    {
        InfNanSpirv = built.InfNanWords;
        (RowLengthWord, RowShareWords) = (built.RowLengthWord, built.RowShareWords);
    }

    /// <summary>`kernel` with its pipeline requiring subgroups of <paramref name="requiredSubgroupSize"/> (its facts as they are).</summary>
    internal VulkanKernel(VulkanKernel kernel, int requiredSubgroupSize)
        : this(kernel.Spirv, kernel.Bindings, kernel.PushConstantBytes, kernel.Name, kernel.Writes, facts: (kernel.LocalSizeX, kernel.UsesSubgroups))
    {
        RequiredSubgroupSize = requiredSubgroupSize;
        InfNanSpirv = kernel.InfNanSpirv;
        (RowLengthWord, RowShareWords) = (kernel.RowLengthWord, kernel.RowShareWords);
    }

    /// <summary>
    /// A row kernel's row length among its push constants' 4-byte words, which a measurement's column part lowers; −1 where
    /// it declares none (a plug-in's own SPIR-V, any other kernel): SpirvKernel.RowLengthWord.
    /// </summary>
    internal int RowLengthWord { get; } = -1;

    /// <summary>The push words a column part lowers in proportion to the row length (bit i: word i): SpirvKernel.RowShareWords.</summary>
    internal uint RowShareWords { get; }

    // `facts`: the workgroup width and whether it uses subgroup operations as its builder made them; null: read from the
    // words once here (a plug-in's own SPIR-V).
    private VulkanKernel(uint[] spirv, int bindings, int pushConstantBytes, string name, ulong? writes, (int LocalSizeX, bool UsesSubgroups)? facts)
    {
        ArgumentNullException.ThrowIfNull(spirv);
        ArgumentNullException.ThrowIfNull(name);
        if (spirv.Length < 5 || spirv[0] != SpirvMagic)
        {
            throw new ArgumentException($"Vulkan kernel '{name}': not a SPIR-V module (no magic number).", nameof(spirv));
        }

        ArgumentOutOfRangeException.ThrowIfNegative(bindings);
        if (pushConstantBytes < 0 || pushConstantBytes > MaxPushConstantBytes || pushConstantBytes % 4 != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(pushConstantBytes), pushConstantBytes,
                $"Vulkan kernel '{name}': push constants are 4-byte members, at most {MaxPushConstantBytes} bytes.");
        }

        if (bindings > MaxBindings)
        {
            throw new ArgumentOutOfRangeException(nameof(bindings), bindings, $"Vulkan kernel '{name}': at most {MaxBindings} storages.");
        }

        Spirv = spirv;
        Bindings = bindings;
        Writes = writes ?? (bindings == MaxBindings ? ulong.MaxValue : (1UL << bindings) - 1);
        PushConstantBytes = pushConstantBytes;
        Name = name;
        Command = new VulkanRecordedCommand(name);
        (LocalSizeX, UsesSubgroups) = facts ?? (ReadLocalSizeX(spirv), DeclaresCapability(spirv, 61));
    }

    /// <summary>The module's words.</summary>
    public uint[] Spirv { get; }

    // The library's kernel with 32-bit floats' signed zeros, infinities and NaNs kept, as its builder made it (a device
    // that keeps them takes it); null for a plug-in's own SPIR-V (SpirvModule.WithInfNanPreserved adds them there).
    internal uint[]? InfNanSpirv { get; }

    /// <summary>The storage buffers it reads and writes (bindings 0 to Bindings - 1 of set 0).</summary>
    public int Bindings { get; }

    /// <summary>Bit i set when the kernel writes binding i; the others it only reads.</summary>
    public ulong Writes { get; }

    /// <summary>The size of its push-constant block (0: none).</summary>
    public int PushConstantBytes { get; }

    /// <summary>A name for messages.</summary>
    public string Name { get; }

    /// <summary>
    /// Queues the kernel on the Vulkan device <paramref name="backend"/> over groupsX × groupsY × groupsZ workgroups:
    /// binding i is <paramref name="storages"/>[i] (storages of that device), and <paramref name="pushConstants"/> fills
    /// the push-constant block (exactly <see cref="PushConstantBytes"/> bytes). It runs in order with the device's other
    /// work on the same storages; reading a storage back waits for it.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// <paramref name="backend"/> does not dispatch Vulkan kernels, or the storages or push constants do not match the kernel.
    /// </exception>
    public void Dispatch(Backend backend, uint groupsX, uint groupsY, uint groupsZ, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> pushConstants)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (backend is not IVulkanKernelDispatcher vulkan)
        {
            throw new ArgumentException($"Vulkan kernel '{Name}' runs on a Vulkan device, not on {backend.Name} ({backend.Kind}).", nameof(backend));
        }

        vulkan.Dispatch(this, groupsX, groupsY, groupsZ, storages, pushConstants);
    }

    /// <summary>
    /// <see cref="Dispatch"/> in the launch shape every device kernel takes (<see cref="IDeviceKernel"/>): grid is the
    /// workgroups, the storages among <paramref name="arguments"/> are the bindings in order (each at its start: a
    /// storage at an offset has no binding of its own), and the scalars fill the push-constant block in order (32-bit
    /// integers and floats four bytes, 64-bit integers eight, little-endian). The block size is the module's own (its
    /// local size), so blockX, blockY and blockZ are not read; a Vulkan kernel takes no dynamic shared memory.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// A storage at an offset, shared memory asked for, or the storages or scalars do not match the kernel.
    /// </exception>
    public void Launch(Backend backend, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ, ReadOnlySpan<KernelArgument> arguments, uint sharedBytes = 0)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (sharedBytes != 0)
        {
            throw new ArgumentException($"Vulkan kernel '{Name}': a Vulkan kernel declares its shared memory in the module; {sharedBytes} bytes asked for.", nameof(sharedBytes));
        }

        var bindings = new LaunchBindings();
        Span<Storage> storages = bindings;
        Span<byte> push = stackalloc byte[MaxPushConstantBytes];
        int count = 0, bytes = 0;
        foreach (var argument in arguments)
        {
            switch (argument.Kind)
            {
                case KernelArgumentKind.Pointer when argument.Offset == 0 && count < MaxBindings:
                    storages[count++] = argument.Storage!;
                    break;
                case KernelArgumentKind.Int32 or KernelArgumentKind.Float32 when bytes + 4 <= MaxPushConstantBytes:
                    BinaryPrimitives.WriteUInt32LittleEndian(push[bytes..], (uint)argument.Bits);
                    bytes += 4;
                    break;
                case KernelArgumentKind.Int64 when bytes + 8 <= MaxPushConstantBytes:
                    BinaryPrimitives.WriteUInt64LittleEndian(push[bytes..], argument.Bits);
                    bytes += 8;
                    break;
                default:
                    throw new ArgumentException($"Vulkan kernel '{Name}': argument {argument} has no place in its {MaxBindings} bindings and {MaxPushConstantBytes} "
                        + "bytes of push constants (a storage is bound at its start).", nameof(arguments));
            }
        }

        Dispatch(backend, gridX, gridY, gridZ, storages[..count], push[..bytes]);
    }

    // The bindings of one launch, on the stack.
    [InlineArray(MaxBindings)]
    private struct LaunchBindings
    {
        private Storage _first;
    }

    /// <summary>Its recorded commands' name and diagnostics (VulkanRecordedCommand), made with it.</summary>
    internal VulkanRecordedCommand Command { get; }

    /// <summary>The pipeline built for it on the backend that dispatched it last (looked up without a dictionary).</summary>
    internal object? LastPipeline;

    /// <summary>The pipeline each device built for it, at the device's ordinal (VulkanBackend.Dispatch.cs), null until one did.</summary>
    internal object?[]? Pipelines;

    /// <summary>The refusal each device holds for it, at the device's ordinal (VulkanBackend.Refusals.cs), null until one refused it.</summary>
    internal object?[]? Refusals;

    /// <summary>The sized variant chosen for it by the backend that chose last (VulkanBackend.SubgroupSize.cs).</summary>
    internal object? LastSized;

    /// <summary>The sized variant each device chose for it, at the device's ordinal (VulkanBackend.SubgroupSize.cs), null until one did.</summary>
    internal object?[]? Sized;

    /// <summary>Its variants requiring a subgroup size, at log2 of the size (the same on every device), each made when first run.</summary>
    internal VulkanKernel?[]? SizeVariants;

    /// <summary>The subgroup size its pipeline requires (VK_EXT_subgroup_size_control), or 0 for the device's default.</summary>
    internal int RequiredSubgroupSize { get; init; }

    /// <summary>Whether it is correct only at <see cref="RequiredSubgroupSize"/> (an emulation built for that size): a
    /// pipeline the driver refuses with that request is not retried without it (rule 87).</summary>
    internal bool SubgroupSizeFixed { get; init; }

    /// <summary>Whether its pipeline keeps the device's default subgroup size (no size is measured for it): a kernel whose
    /// result and speed do not depend on choosing one (the cooperative-matrix products).</summary>
    internal bool DefaultSubgroupSize { get; init; }

    /// <summary>Whether the module uses subgroup operations (declares the GroupNonUniform capability).</summary>
    internal bool UsesSubgroups { get; }

    /// <summary>The module's workgroup width (its LocalSize execution mode's x; 0 when it declares none).</summary>
    internal int LocalSizeX { get; }

    // Whether the module declares `capability` (OpCapability, which comes before every other instruction but the header).
    private static bool DeclaresCapability(uint[] words, uint capability)
    {
        for (int i = 5; i < words.Length;)
        {
            uint op = words[i] & 0xFFFF, count = words[i] >> 16;
            if (op != 17 || count == 0)
            {
                return false;                                                  // past the capabilities
            }

            if (count >= 2 && i + 1 < words.Length && words[i + 1] == capability)
            {
                return true;
            }

            i += (int)count;
        }

        return false;
    }

    // The x of the first OpExecutionMode LocalSize (opcode 16, mode 17), or 0.
    private static int ReadLocalSizeX(uint[] words)
    {
        for (int i = 5; i < words.Length;)
        {
            uint op = words[i] & 0xFFFF, count = words[i] >> 16;
            if (count == 0)
            {
                return 0;
            }

            if (op == 16 && count >= 4 && i + 3 < words.Length && words[i + 2] == 17)
            {
                return (int)words[i + 3];
            }

            i += (int)count;
        }

        return 0;
    }

    /// <inheritdoc />
    public override string ToString() => Name;
}
