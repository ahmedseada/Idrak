// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using static Idrak.Gpu.Cuda.CudaDriver;

namespace Idrak.Gpu.Cuda;

/// <summary>
/// A kernel of a loaded module, made once when its module loads and held by its owner (the backend's fields, a type's
/// plan, a module's slots): the driver's handle with what every launch reads of it, so a launch looks nothing up. Its
/// <see cref="Name"/>, its <see cref="Parameters"/> (a launch with another count would make the driver read past the
/// argument array), whether it is launched as a programmatic dependent (its module was loaded as one: every kernel waits
/// at griddepcontrol.wait for the kernels before it), and the times the profiler gives it (<see cref="CudaBackend"/>'s
/// IKernelProfiler).
/// </summary>
internal sealed unsafe class CudaFunction
{
    private CudaFunction(IntPtr handle, string name, int parameters, bool dependent) =>
        (Handle, Name, Parameters, Dependent) = (handle, name, parameters, dependent);

    /// <summary>The driver's handle.</summary>
    public IntPtr Handle { get; }

    /// <summary>The kernel's name, as its module declares it.</summary>
    public string Name { get; }

    /// <summary>The parameters the kernel declares; −1 where neither its maker nor the driver gives them (the launch then checks none).</summary>
    public int Parameters { get; }

    /// <summary>Whether the kernel is launched as a programmatic dependent (its module was loaded as one).</summary>
    public bool Dependent { get; }

    /// <summary>The handle, for the driver's calls (zero for none).</summary>
    public static implicit operator IntPtr(CudaFunction? function) => function?.Handle ?? IntPtr.Zero;

    /// <summary>
    /// Kernel <paramref name="name"/> of <paramref name="module"/>, with the <paramref name="parameters"/> its maker knows
    /// (−1: read from the driver); a CudaException where the module does not declare it.
    /// </summary>
    public static CudaFunction Of(IntPtr module, string name, int parameters, bool dependent)
    {
        byte[] bytes = System.Text.Encoding.ASCII.GetBytes(name + "\0");
        IntPtr function;
        fixed (byte* p = bytes)
        {
            Check(cuModuleGetFunction(out function, module, p), $"cuModuleGetFunction({name})");
        }

        return new CudaFunction(function, name, parameters >= 0 ? parameters : DeclaredParameters(function), dependent);
    }

    // The parameters `function` declares, as the driver reports them (its parameters' offsets, asked one past another
    // until the driver has none), or −1 where the driver cannot say (before CUDA 12.4).
    private static int DeclaredParameters(IntPtr function)
    {
        try
        {
            int count = 0;
            while (cuFuncGetParamInfo(function, (nuint)count, out _, out _) == 0)
            {
                count++;
            }

            return count;
        }
        catch (EntryPointNotFoundException)
        {
            return -1;
        }
    }

    // ------------------------------------------------------------------ the profiler's times (IKernelProfiler)

    /// <summary>Launches timed since the profile started.</summary>
    internal long ProfiledCalls;

    /// <summary>Their time, in Stopwatch ticks.</summary>
    internal long ProfiledTicks;

    /// <summary>Their floating-point operations, where the launch gave them.</summary>
    internal double ProfiledFlops;

    /// <summary>Whether this kernel is in the profile's list yet.</summary>
    internal bool Profiled;

    // Whether the kernel's first launch was taken (1) toward its backend's reserve floor: lazy loading defers the kernel's
    // allocation in the driver to it (CudaBackend's LaunchStaged).
    internal int FirstLaunch;
}
