// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text;
using Idrak.Gpu.Abstractions;
using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

// Plug-ins' own kernels (CudaKernel): each kernel's PTX text JIT-compiled once on this device and its entry resolved once,
// held by the kernel at this device's ordinal, then launched like the library's kernels (on the stream, through the stream
// gate, profiled under the kernel's name).
internal sealed unsafe partial class CudaBackend : IKernelLauncher<CudaKernel>
{
    private readonly object _pluginGate = new();

    // Queues a plug-in's kernel (its arguments already checked against its parameters).
    void IKernelLauncher<CudaKernel>.Launch(CudaKernel kernel, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ,
        ReadOnlySpan<KernelArgument> arguments, uint sharedBytes)
    {
        using var operation = EnterOperation();                            // addresses read until the work is queued (the move guard)
        long threads = (long)blockX * blockY * blockZ;
        if (threads > _limits.MaxThreadsPerBlock || (threads == 0 && gridX * (ulong)gridY * gridZ != 0))
        {
            throw new ArgumentOutOfRangeException(nameof(blockX),
                $"CUDA kernel '{kernel.Name}': blocks of {blockX} × {blockY} × {blockZ} threads; {Name} runs 1 to {_limits.MaxThreadsPerBlock} a block.");
        }

        if (gridX > int.MaxValue || gridY > (uint)_limits.MaxGridY || gridZ > (uint)_limits.MaxGridZ)
        {
            throw new ArgumentOutOfRangeException(nameof(gridX),
                $"CUDA kernel '{kernel.Name}': {gridX} × {gridY} × {gridZ} blocks exceed {Name}'s {int.MaxValue} × {_limits.MaxGridY} × {_limits.MaxGridZ}.");
        }

        int sharedLimit = Math.Max(_limits.SharedPerBlock, _limits.SharedPerBlockOptin);
        if (sharedBytes > sharedLimit)
        {
            throw new ArgumentOutOfRangeException(nameof(sharedBytes), sharedBytes,
                $"CUDA kernel '{kernel.Name}': {sharedBytes} bytes of shared memory; {Name} allows {sharedLimit} a block.");
        }

        Span<ulong> values = arguments.Length <= StackArguments ? stackalloc ulong[arguments.Length] : new ulong[arguments.Length];
        for (int i = 0; i < arguments.Length; i++)
        {
            values[i] = arguments[i].Kind == KernelArgumentKind.Pointer ? PluginPointer(kernel, i, arguments[i]) : arguments[i].Bits;
        }

        if (gridX == 0 || gridY == 0 || gridZ == 0)
        {
            return;
        }

        CudaFunction function = PluginFunction(kernel);
        if (sharedBytes > _limits.SharedPerBlock)
        {
            MakeCurrent();
            Check(cuFuncSetAttribute(function, FunctionAttributeMaxDynamicSharedSizeBytes, (int)sharedBytes), $"cuFuncSetAttribute({kernel.Name})");
        }

        LaunchGrid(new LaunchSettings(Shared: sharedBytes), function, gridX, gridY, gridZ, blockX, blockY, blockZ, values);
    }

    // The device address argument i stands for: a live storage of this device, at its offset.
    private ulong PluginPointer(CudaKernel kernel, int i, KernelArgument argument)
    {
        if (argument.Storage is not CudaStorage storage || !ReferenceEquals(storage.Backend, this))
        {
            throw new ArgumentException($"CUDA kernel '{kernel.Name}': storage argument {i} is not on {Name}.", "arguments");
        }

        if (storage.Pointer == 0)
        {
            throw new InvalidOperationException($"CUDA kernel '{kernel.Name}': storage argument {i} was evicted (Backend.Evict); restore it first.");
        }

        return storage.Pointer + (ulong)argument.Offset * sizeof(float);
    }

    // The kernel's function on this device: made on its first launch here (its module loaded, its entry resolved) and held
    // by the kernel at this device's ordinal. A separate backend of the same device (SeparateBackendOptions) makes its own
    // in the slot when it launches the kernel there.
    private CudaFunction PluginFunction(CudaKernel kernel)
    {
        var slots = Volatile.Read(ref kernel.Loaded);
        if (slots is not null && Volatile.Read(ref slots[_ordinal]) is { } last && ReferenceEquals(last.Owner, this))
        {
            return last.Function;
        }

        lock (_pluginGate)
        {
            slots ??= Interlocked.CompareExchange(ref kernel.Loaded, new CudaKernel.LoadedFunction?[DeviceCount], null) ?? kernel.Loaded!;
            if (Volatile.Read(ref slots[_ordinal]) is { } made && ReferenceEquals(made.Owner, this))
            {
                return made.Function;
            }

            MakeCurrent();
            var module = LoadModule(kernel.Ptx, $"the PTX of kernel '{kernel.Name}'");
            var function = CudaFunction.Of(module.Of(kernel.Entry), kernel.Entry, -1, dependent: false);
            Volatile.Write(ref slots[_ordinal], new CudaKernel.LoadedFunction(this, function));
            return function;
        }
    }
}
