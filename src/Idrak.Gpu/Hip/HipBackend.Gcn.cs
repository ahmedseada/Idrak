// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Runtime.InteropServices;
using System.Text;
using Idrak.Gpu.Abstractions;
using static Idrak.Gpu.Hip.HipRuntime;

namespace Idrak.Gpu.Hip;

// GCN code objects Idrak wrote, loaded and launched on this device (plan 35's gate): the code object is written for the
// target the device reports, in the formats IDRAK_HIP_CODE_OBJECT gives (5, then 4), each tried until the runtime takes
// one; a launch passes the kernel arguments as one buffer laid out as the code object's metadata says. The operations'
// kernels are one code object of every kernel (HipBackend.Kernels.cs), launched through the same LaunchGcn.
internal sealed unsafe partial class HipBackend
{
    /// <summary>
    /// A GCN kernel loaded on this device: its module and function, the target and the code object format the runtime
    /// took, and its arguments as the code object's metadata declares them (each at its offset, of its size, and the
    /// bytes a launch passes). <see cref="Dispose"/> unloads the module when the function owns it (<see cref="LoadGcn(Func{IGcnTarget, GcnKernelCode})"/>);
    /// a function of the kernel set (<see cref="GcnKernelSet"/>) shares the set's module, which the set unloads.
    /// </summary>
    internal sealed class GcnFunction : IDisposable
    {
        private readonly HipBackend _backend;
        private IntPtr _module;
        private GCHandle _image;                                                  // the loaded image, pinned while its module lives

        internal GcnFunction(HipBackend backend, IntPtr module, IntPtr handle, GCHandle image, string name, GcnIsaVersion target, int format, int argumentBytes, string refused,
            IReadOnlyList<GcnArgument>? arguments = null, int block = 0)
        {
            _backend = backend;
            _module = module;
            _image = image;
            Handle = handle;
            Name = name;
            Target = target;
            Format = format;
            ArgumentBytes = argumentBytes;
            Refused = refused;
            Arguments = arguments ?? [];
            Block = block;
        }

        /// <summary>A function of a module another owner unloads (the kernel set's), with its layout from the metadata.</summary>
        internal GcnFunction(HipBackend backend, IntPtr handle, GcnKernelLayout layout, GcnIsaVersion target, int format)
            : this(backend, IntPtr.Zero, handle, default, layout.Name, target, format, layout.ArgumentBytes, "", layout.Arguments, layout.Block)
        {
        }

        /// <summary>The block the kernel runs in, as its metadata declares it (0 when the function was loaded without it).</summary>
        public int Block { get; }

        /// <summary>The entry its unlabelled launches add to in the profile that timed it last (HipBackend.LaunchTimed; under the profile's lock).</summary>
        internal ProfileEntry? Profiled;

        /// <summary>The arguments the metadata declares, by offset (empty when the function was loaded without them).</summary>
        public IReadOnlyList<GcnArgument> Arguments { get; }

        /// <summary>The kernel's name.</summary>
        public string Name { get; }

        /// <summary>The target the code object was written for (the device's reported one).</summary>
        public GcnIsaVersion Target { get; }

        /// <summary>The code object format the runtime loaded.</summary>
        public int Format { get; }

        /// <summary>Bytes of kernel arguments a launch passes.</summary>
        public int ArgumentBytes { get; }

        /// <summary>The formats the runtime refused before this one, with its errors; empty when the first one loaded.</summary>
        public string Refused { get; }

        internal IntPtr Handle { get; private set; }

        public void Dispose()
        {
            if (_module != IntPtr.Zero)
            {
                _backend.Bind();                                                 // also from the backend's own dispose
                if (!_backend._streamDestroyed)
                {
                    _backend.WaitStream();                                       // launches queued earlier still run its code
                }

                if (hipModuleUnload != null)
                {
                    Check(hipModuleUnload(_module), nameof(hipModuleUnload));
                }

                _module = IntPtr.Zero;
                Handle = IntPtr.Zero;
                _image.Free();
            }
        }
    }

    /// <summary>The runtime's version as it reports it (major · 10⁷ + minor · 10⁵ + patch).</summary>
    internal int RuntimeVersion => _device.RuntimeVersion;

    /// <summary>The driver's version as the runtime reports it.</summary>
    internal int DriverVersion => _device.DriverVersion;

    /// <summary>
    /// Writes the kernel <paramref name="kernel"/> makes for this device's family into a code object for the target the
    /// device reports, and loads it: format by format as IDRAK_HIP_CODE_OBJECT gives them (newest first), the next when
    /// the runtime refuses one (to load it, or to find the kernel in it).
    /// </summary>
    /// <exception cref="HipException">
    /// The device reports no target Idrak reads, no family handles it, or the runtime refused every format; the
    /// message names the target, each format tried with the runtime's error, and the runtime.
    /// </exception>
    internal GcnFunction LoadGcn(Func<IGcnTarget, GcnKernelCode> kernel)
    {
        ArgumentNullException.ThrowIfNull(kernel);
        var (isa, target) = GcnTarget();
        var code = kernel(target);
        int[] formats = GcnCodeObject.FormatsFromEnvironment();
        var refused = new StringBuilder();
        MakeCurrent();
        foreach (int format in formats)
        {
            if (TryLoadKernel(GcnCodeObject.Write(target, isa, format, [code]), code.Name, isa, format, GcnCodeObject.KernargBytes(code), code.Arguments,
                code.RequiredWorkgroupSize?.X ?? code.MaxFlatWorkgroupSize, refused, out var loaded, out string error))
            {
                return loaded;
            }

            refused.Append(refused.Length > 0 ? "; " : "").Append($"format {format}: {error}");
        }

        throw Unloaded(isa, code.Name, refused);
    }

    /// <summary>
    /// <see cref="LoadGcn(Func{IGcnTarget, GcnKernelCode})"/> of a kernel written at a load (a stored type's: its described
    /// lanes, its gains' passes, its fused tiles, its operands' kernels), its code object kept in the kernel cache (<see
    /// cref="HipKernelCache.ForWritten"/>): keyed by its GCN text, the format, the target the device reports, the device,
    /// the runtime and driver versions and the library's version, so a kernel is assembled once and read back at every
    /// later load. A kept object whose metadata does not declare the kernel alone (<see cref="KeptLayout"/>), or that the
    /// runtime refuses, is deleted and the kernel assembled again; one assembled here is kept once the runtime loads it.
    /// </summary>
    internal GcnFunction LoadGcn(GcnKernelSource source)
    {
        ArgumentNullException.ThrowIfNull(source);
        long start = System.Diagnostics.Stopwatch.GetTimestamp();
        var (isa, target) = GcnTarget();
        string reported = DeviceLimits.Architecture, device = $"{DeviceLimits.Name} {DeviceLimits.Uuid}", versions = $"runtime {RuntimeVersion}, driver {DriverVersion}";
        int[] formats = GcnCodeObject.FormatsFromEnvironment();
        GcnKernelCode? code = null;
        var refused = new StringBuilder();
        MakeCurrent();
        foreach (int format in formats)
        {
            string key = HipKernelCache.KeyOf([source], [$"format={format}"], isa.ToString(), device, versions);
            if (_writtenCache.Load(key, reported) is { } kept)
            {
                if (KeptLayout(kept, source.Name) is { } layout
                    && TryLoadKernel(kept, layout.Name, isa, format, layout.ArgumentBytes, layout.Arguments, layout.Block, refused, out var read, out _))
                {
                    ReportWrittenLoaded(read, fromCache: true, System.Diagnostics.Stopwatch.GetElapsedTime(start), kept.Length);
                    return read;
                }

                _writtenCache.Delete(key, reported);                           // a kept object that does not read or load: made again
            }

            if (_writtenCache.LastRefusal is { } stale)
            {
                refused.Append(refused.Length > 0 ? "; " : "").Append("the kept code object: ").Append(stale);
            }

            long assembling = System.Diagnostics.Stopwatch.GetTimestamp();
            if (code is null)
            {
                using var asm = new GcnAssembler(target, isa);
                code = asm.AssembleKernel(source.Text);
            }

            byte[] image = GcnCodeObject.Write(target, isa, format, [code]);
            Interlocked.Add(ref _writtenAssemblyTicks, System.Diagnostics.Stopwatch.GetTimestamp() - assembling);
            if (TryLoadKernel(image, code.Name, isa, format, GcnCodeObject.KernargBytes(code), code.Arguments, code.RequiredWorkgroupSize?.X ?? code.MaxFlatWorkgroupSize,
                refused, out var loaded, out string error))
            {
                _writtenCache.Store(key, reported, image);
                ReportWrittenLoaded(loaded, fromCache: false, System.Diagnostics.Stopwatch.GetElapsedTime(start), image.Length);
                return loaded;
            }

            refused.Append(refused.Length > 0 ? "; " : "").Append($"format {format}: {error}");
        }

        throw Unloaded(isa, source.Name, refused);
    }

    // The kernels a load writes, kept one code object a kernel (HipKernelCache.ForWritten).
    private readonly HipKernelCache _writtenCache = HipKernelCache.ForWritten(HipKernelCache.DefaultFolder());

    // The time this backend spent assembling the kernels a load writes (LoadGcn of a source; none where all were kept).
    private long _writtenAssemblyTicks;

    /// <summary>The time this backend has spent assembling the kernels a load writes (none where every one was read back from the kernel cache).</summary>
    internal TimeSpan WrittenAssembly => System.Diagnostics.Stopwatch.GetElapsedTime(0, Volatile.Read(ref _writtenAssemblyTicks));

    /// <summary>
    /// The layout of a kept code object's one kernel, where its metadata reads and declares <paramref name="name"/> alone,
    /// else null (the object is then assembled again).
    /// </summary>
    internal static GcnKernelLayout? KeptLayout(byte[] image, string name)
    {
        try
        {
            return GcnCodeObject.ReadKernels(image) is [var layout] && string.Equals(layout.Name, name, StringComparison.Ordinal) ? layout : null;
        }
        catch (Exception e) when (e is InvalidDataException or OverflowException)
        {
            return null;
        }
    }

    // The target this device reports, and the family that writes for it.
    private (GcnIsaVersion Isa, IGcnTarget Target) GcnTarget()
    {
        string reported = DeviceLimits.Architecture;
        if (!GcnIsaVersion.TryParse(reported, out var isa))
        {
            throw new HipException($"{Name} reports the GCN target '{reported}' (gcnArchName), which is not a target string Idrak reads: no GCN code can be written for it.");
        }

        try
        {
            return (isa, GcnTargets.For(reported));
        }
        catch (NotSupportedException e)
        {
            throw new HipException($"No GCN code can be written for {Name}: {e.Message}");
        }
    }

    // One code object's load and its kernel's lookup: the function (owning its module and its pinned image), or false with
    // the runtime's error (the module unloaded, the image freed).
    private bool TryLoadKernel(byte[] code, string kernel, GcnIsaVersion isa, int format, int argumentBytes, IReadOnlyList<GcnArgument> arguments, int block, StringBuilder refused,
        out GcnFunction loaded, out string error)
    {
        byte[] name = Encoding.UTF8.GetBytes(kernel + "\0");
        var image = GCHandle.Alloc(code, GCHandleType.Pinned);
        IntPtr module = IntPtr.Zero, function = IntPtr.Zero;
        long freeBefore = DriverFree();                                   // the code object's load, toward the reserve's floor
        int result = hipModuleLoadData(&module, (void*)image.AddrOfPinnedObject());
        string call = nameof(hipModuleLoadData);
        if (result == Success)
        {
            DriverTook(freeBefore, 0);
            fixed (byte* p = name)
            {
                result = hipModuleGetFunction(&function, module, p);
            }

            call = nameof(hipModuleGetFunction);
        }

        if (result == Success)
        {
            loaded = new GcnFunction(this, module, function, image, kernel, isa, format, argumentBytes, refused.ToString(), arguments, block);
            lock (_ownedFunctions)
            {
                _ownedFunctions.Add(loaded);                                     // unloaded by the dispose if its owner has not
            }

            error = "";
            return true;
        }

        if (module != IntPtr.Zero && hipModuleUnload != null)
        {
            hipModuleUnload(module);
        }

        image.Free();
        loaded = null!;
        error = $"{call} failed with {Describe(result)}";
        return false;
    }

    // The error of a kernel no format loaded.
    private HipException Unloaded(GcnIsaVersion isa, string kernel, StringBuilder refused) =>
        new($"The HIP runtime refused Idrak's GCN code object for {isa} ({kernel}) in every format tried: {refused}. "
            + $"HIP runtime {FormatVersion(RuntimeVersion)} (driver {DriverVersion}) from {(LoadedFrom.Length > 0 ? LoadedFrom : "the system's search")}; "
            + "IDRAK_HIP_CODE_OBJECT chooses the formats tried (5, 4 or auto).");

    /// <summary>
    /// Queues <paramref name="function"/> on this device's stream in <paramref name="blocks"/> blocks of
    /// <paramref name="blockSize"/> work-items, its kernel arguments packed in <paramref name="arguments"/> as its metadata lays
    /// them out (each at its offset, of its size). They go through hipModuleLaunchKernel's <c>extra</c>, as one buffer
    /// with its size: HIP's documented form for a module's kernel (the runtime reads each argument from the buffer at
    /// the offset the code object's metadata gives, and copies them before the call returns).
    /// </summary>
    internal void LaunchGcn(GcnFunction function, uint blocks, uint blockSize, ReadOnlySpan<byte> arguments) => LaunchGcn(function, blocks, 1, blockSize, arguments);

    /// <summary>
    /// <see cref="LaunchGcn(GcnFunction, uint, uint, ReadOnlySpan{byte})"/> over a grid of <paramref name="blocks"/> ×
    /// <paramref name="blocksY"/> blocks (a block is one high).
    /// </summary>
    internal void LaunchGcn(GcnFunction function, uint blocks, uint blocksY, uint blockSize, ReadOnlySpan<byte> arguments) =>
        LaunchGcn(function, blocks, blocksY, 1, blockSize, arguments);

    /// <summary>
    /// <see cref="LaunchGcn(GcnFunction, uint, uint, ReadOnlySpan{byte})"/> over a grid of <paramref name="blocks"/> ×
    /// <paramref name="blocksY"/> × <paramref name="blocksZ"/> blocks (a block is one high and one deep; z within what the
    /// device reports, one when it reports nothing).
    /// </summary>
    internal void LaunchGcn(GcnFunction function, uint blocks, uint blocksY, uint blocksZ, uint blockSize, ReadOnlySpan<byte> arguments)
    {
        ArgumentNullException.ThrowIfNull(function);
        if (function.Handle == IntPtr.Zero)
        {
            throw new ObjectDisposedException(function.Name);
        }

        if (arguments.Length != function.ArgumentBytes)
        {
            throw new ArgumentException($"{function.Name} takes {function.ArgumentBytes} bytes of kernel arguments, not {arguments.Length}.", nameof(arguments));
        }

        if (blocks == 0 || blocks > (uint)DeviceLimits.MaxGridDimX || blocksY == 0 || blocksY > (uint)DeviceLimits.MaxGridDimY || blockSize == 0 || blockSize > (uint)DeviceLimits.MaxBlockDimX)
        {
            throw new ArgumentOutOfRangeException(nameof(blocks), $"{function.Name}: {blocks} × {blocksY} blocks of {blockSize}; the device takes 1 to {DeviceLimits.MaxGridDimX} × "
                + $"{DeviceLimits.MaxGridDimY} blocks of 1 to {DeviceLimits.MaxBlockDimX}.");
        }

        if (blocksZ == 0 || blocksZ > (uint)Math.Max(1, DeviceLimits.MaxGridDimZ))
        {
            throw new ArgumentOutOfRangeException(nameof(blocksZ), $"{function.Name}: {blocksZ} blocks in z; the device takes 1 to {Math.Max(1, DeviceLimits.MaxGridDimZ)}.");
        }

        MakeCurrent();
        nuint size = (nuint)arguments.Length;
        fixed (byte* p = arguments)
        {
            void** extra = stackalloc void*[5];
            extra[0] = (void*)LaunchParamBufferPointer;
            extra[1] = p;
            extra[2] = (void*)LaunchParamBufferSize;
            extra[3] = &size;
            extra[4] = (void*)LaunchParamEnd;
            Launch(function, blocks, blocksY, blocksZ, blockSize, extra);              // timed while a profile runs (HipBackend.Profile.cs)
        }
    }

    /// <summary>Fills the first <paramref name="n"/> floats of <paramref name="y"/> with <paramref name="value"/> through GCN's <c>fill_f32</c> (loaded by <see cref="LoadGcn(Func{IGcnTarget, GcnKernelCode})"/> from <see cref="GcnKernels.Fill"/>).</summary>
    internal void FillGcn(GcnFunction fill, Storage y, int n, float value)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(n);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(n, Math.Min(y.Length, GcnKernels.FillMostElements));
        if (n == 0)
        {
            return;
        }

        Span<byte> arguments = stackalloc byte[GcnKernels.FillArgumentBytes];
        GcnKernels.PackFill(arguments, P(y), value, (uint)n);
        LaunchGcn(fill, (uint)((n + GcnKernels.FillBlock - 1) / GcnKernels.FillBlock), GcnKernels.FillBlock, arguments);
    }
}
