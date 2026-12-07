// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// The Vulkan memory model's operations (SpirvModule.UseVulkanMemoryModel), for a kernel whose workgroups hand each other
// what they wrote in one dispatch, as CUDA's count of finished blocks: each workgroup's non-private stores, a barrier
// that makes them available at device scope, an atomic add on a counter; the workgroup that counts last reads what every
// other one wrote with non-private loads. Under this model a load or store takes part in the ordering barriers and
// atomics give only where it is non-private, so the kernel's workgroup memory is read and written non-private too and
// its workgroup barriers make their writes available and visible. A kernel that never declares the model emits none of
// this and keeps its words.
internal sealed partial class KernelBuilder
{
    // AcquireRelease | UniformMemory | MakeAvailable | MakeVisible: storage buffers, at the scope an operation gives.
    private const uint DeviceSemantics = 0x8 | 0x40 | 0x2000 | 0x4000;

    // MakeAvailable | MakeVisible: what a barrier adds to its semantics under the Vulkan memory model.
    private const uint AvailableVisible = 0x2000 | 0x4000;

    // The memory operand of a load or store that takes part in inter-invocation ordering.
    private const uint NonPrivatePointer = 0x20;

    // The block of an unsigned-word view of a binding (struct { uint data[]; }, stride 4) and its pointers, made with
    // the first view.
    private uint _wordPointer, _wordElement;

    /// <summary>
    /// Declares the Vulkan memory model for this kernel (<see cref="SpirvModule.UseVulkanMemoryModel"/>): before its first
    /// barrier or workgroup-memory access, so every one of them is written for it.
    /// </summary>
    public void DeviceOrdering() => _m.UseVulkanMemoryModel();

    /// <summary>Whether this kernel declared the Vulkan memory model (<see cref="DeviceOrdering"/>).</summary>
    public bool OrdersDevice => _m.VulkanMemoryModel;

    /// <summary>
    /// A barrier of the workgroup whose memory side is the device: every invocation waits here; the storage-buffer and
    /// workgroup-memory writes before it are made available at device scope, and what other workgroups made available
    /// there before an atomic this workgroup acquired is visible after it (Workgroup execution, Device memory,
    /// AcquireRelease | UniformMemory | WorkgroupMemory | MakeAvailable | MakeVisible). Uniform control flow only.
    /// </summary>
    public void DeviceBarrier()
    {
        RequireDeviceOrdering();
        _m.Code(SpirvOp.ControlBarrier, _m.ConstantUInt(2), _m.ConstantUInt(1), _m.ConstantUInt(DeviceSemantics | 0x100));
    }

    // A barrier's semantics as this kernel's memory model takes them: under the Vulkan model its writes made available
    // and its reads made visible at its own scope too.
    private uint Ordering(uint semantics) => _m.VulkanMemoryModel ? semantics | AvailableVisible : semantics;

    // Throws where the kernel has not declared the Vulkan memory model (its device-scope operations need it).
    internal void RequireDeviceOrdering()
    {
        if (!_m.VulkanMemoryModel)
        {
            throw new InvalidOperationException($"{_name}: device-scope ordering needs the Vulkan memory model (DeviceOrdering first).");
        }
    }

    // A load through `pointer` (workgroup memory, or a buffer read with Buf.Visible): non-private under the Vulkan memory
    // model, as it was under GLSL450 otherwise.
    internal uint OrderedLoad(uint type, uint pointer) =>
        _m.VulkanMemoryModel ? _m.Value(SpirvOp.Load, type, pointer, NonPrivatePointer) : _m.Value(SpirvOp.Load, type, pointer);

    // A store through `pointer`, as OrderedLoad's loads.
    internal void OrderedStore(uint pointer, uint value)
    {
        if (_m.VulkanMemoryModel)
        {
            _m.Code(SpirvOp.Store, pointer, value, NonPrivatePointer);
        }
        else
        {
            _m.Code(SpirvOp.Store, pointer, value);
        }
    }

    // A variable over binding `binding` read as unsigned 32-bit words (another view of the same storage: Aliased, as every
    // binding), for its atomics.
    internal uint WordView(int binding)
    {
        if (_wordPointer == 0)
        {
            uint word = TypeOf(ScalarKind.UInt);
            uint block = _m.TypeStruct(_m.TypeRuntimeArray(word));
            _m.Decorate(block, Decoration.Block);
            _m.MemberDecorate(block, 0, Decoration.Offset, 0);
            _m.Name(block, "UWords");
            _wordPointer = _m.TypePointer(StorageClass.StorageBuffer, block);
            _wordElement = _m.TypePointer(StorageClass.StorageBuffer, word);
        }

        uint variable = _m.GlobalVariable(_wordPointer, StorageClass.StorageBuffer);
        _m.Decorate(variable, Decoration.DescriptorSet, 0);
        _m.Decorate(variable, Decoration.Binding, (uint)binding);
        _m.Decorate(variable, Decoration.Aliased);
        _views.Add((variable, binding));
        return variable;
    }

    // OpAtomicIAdd on word `index` of a word view of binding `binding`, at device scope (DeviceSemantics): the word before.
    internal Val AtomicAdd(uint view, int binding, Val index, Val value)
    {
        RequireDeviceOrdering();
        if (index.Kind is not (ScalarKind.Int or ScalarKind.UInt))
        {
            throw new InvalidOperationException("SPIR-V kernel: buffer index must be an integer.");
        }

        Written(binding);
        uint pointer = _m.Value(SpirvOp.AccessChain, _wordElement, view, _m.ConstantInt(0), index.Id);
        uint word = TypeOf(ScalarKind.UInt);
        return new Val(this, _m.Value(SpirvOp.AtomicIAdd, word, pointer, _m.ConstantUInt(1), _m.ConstantUInt(DeviceSemantics), value.AsUInt().Id), ScalarKind.UInt);
    }
}
