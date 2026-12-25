// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Gpu.Abstractions;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

// The queue: commands (dispatches, copies, fills) are recorded into the current batch's command buffer; a batch is
// submitted when the host needs its results, before it waits, or when it grows long. Each batch has a fence, its command
// buffer and (without push descriptors) its descriptor pools, recycled when the fence signals. Batches are numbered: a
// block remembers the last batch that used it, and the host reads or writes a block only after that batch has finished.
//
// Barriers only where commands depend on each other: the commands recorded since the last barrier form a span (numbered,
// across batches); a block remembers the span in which a command last wrote it and last read it. A command gets a barrier
// first when it reads or writes a block written in the current span (read after write, write after write) or writes a
// block read in it (write after read); otherwise it may run alongside the commands before it.
internal sealed unsafe partial class VulkanBackend : IVulkanKernelDispatcher
{
    // Guards the queue, the batches and the pipelines (the pool has its own lock: Return runs on any thread).
    private readonly Lock _gate = new();

    private ulong _commandPool;
    private ulong _pipelineCache;
    private Batch _batch = null!;
    private readonly Queue<Batch> _inFlight = new();
    private readonly Stack<Batch> _free = new();

    // The number of the batch being recorded, and of the last batch known to have finished.
    private ulong _recording = 1;
    private ulong _completed;

    // Commands per batch before it is submitted on its own, and batches submitted but not waited for, at most: measured
    // when the backend starts (VulkanBackend.Tuning.cs; the measurement sets its own while it runs).
    private int _maxBatchCommands = 1;

    // The host time (Stopwatch ticks) a batch is recorded for before it is submitted in part, the rest recorded into the next
    // while the device runs it: 1 / SubmitShare times a submission's measured cost (VulkanBackend.Tuning.cs), so the parts'
    // submissions take at most that share of the host's time; 0 where it is not measured or IDRAK_VULKAN_HIDE=parts.
    private long _batchTicks;

    // IDRAK_VULKAN_BARRIERS=all: a barrier before every command, not only where a storage is shared (diagnostics: when
    // results change with it, a dependency was missed).
    private static readonly bool s_barrierEveryCommand = Environment.GetEnvironmentVariable("IDRAK_VULKAN_BARRIERS") == "all";

    // IDRAK_VULKAN_BARRIER_KERNELS=a,b: a barrier before every command of these kernels ("copy" and "fill" for copies
    // and fills); IDRAK_VULKAN_KERNEL_LOG=FILE: the names of the commands recorded, once each (diagnostics: which
    // command needs a dependency the bookkeeping missed).

    private static readonly string? s_kernelLog = Environment.GetEnvironmentVariable("IDRAK_VULKAN_KERNEL_LOG") is { Length: > 0 } log ? log : null;


    // IDRAK_VULKAN_CHECK_NAN=1 (diagnostics, slow): after every kernel, wait for it and read back the storages it writes;
    // a NaN or +∞ there is reported on the error output with the kernel, its width and reductions, the storage, the
    // index and the push constants, the first CheckNanReports of them (the first names the kernel that made it: every
    // earlier kernel's outputs were finite). -∞ is left out (masks hold it).
    internal static bool CheckNan { get; set; } = Environment.GetEnvironmentVariable("IDRAK_VULKAN_CHECK_NAN") is "1" or "true";

    private const int CheckNanReports = 12;

    private static int s_nanReports;

    // Whether this device said the check is on (once, so a run with nothing to report shows it ran).
    private int _nanCheckShown;

    private void CheckWrittenFinite(VulkanKernel kernel, uint groupsX, uint groupsY, uint groupsZ, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> push)
    {
        if (Interlocked.Exchange(ref _nanCheckShown, 1) == 0)
        {
            Console.Error.WriteLine($"IDRAK_VULKAN_CHECK_NAN: {Name}: checking what every kernel writes (no recorded graphs)");
        }

        if (Capturing || Volatile.Read(ref s_nanReports) >= CheckNanReports)
        {
            return;
        }

        for (int i = 0; i < storages.Length; i++)
        {
            if ((kernel.Writes & (1UL << i)) == 0 || storages[i].Length <= 0)
            {
                continue;
            }

            var values = new float[storages[i].Length];
            Download(storages[i], values);
            int at = Array.FindIndex(values, v => float.IsNaN(v) || float.IsPositiveInfinity(v));
            if (at < 0)
            {
                continue;
            }

            int count = values.Count(v => float.IsNaN(v) || float.IsPositiveInfinity(v));
            var words = new int[push.Length / 4];
            for (int w = 0; w < words.Length; w++)
            {
                words[w] = BitConverter.ToInt32(push.Slice(4 * w, 4));
            }

            if (Interlocked.Increment(ref s_nanReports) <= CheckNanReports)
            {
                Console.Error.WriteLine(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"IDRAK_VULKAN_CHECK_NAN: {Name}: kernel '{kernel.Name}' (local size {kernel.LocalSizeX}, {(kernel.UsesSubgroups ? "subgroups" : "no subgroups")}, groups {groupsX} x {groupsY} x {groupsZ}) wrote {values[at]} at index {at} of storage {i} ({count} of {values.Length} values not finite); push constants as ints: [{string.Join(", ", words)}]"));
            }
        }
    }

    private static void LogCommand(VulkanRecordedCommand command)
    {
        if (s_kernelLog is not null && command.FirstLogged())
        {
            File.AppendAllText(s_kernelLog, command.Name + Environment.NewLine);
        }
    }
    private int _maxInFlight = 1;

    // A descriptor pool holds as many sets as a batch has commands, each as wide as a kernel may bind (the device's
    // maxPerStageDescriptorStorageBuffers, at most VulkanKernel.MaxBindings), so one pool always serves a whole batch.
    private DescriptorPool BatchPool()
    {
        uint sets = (uint)Math.Max(_maxBatchCommands, 1);
        uint wide = Math.Max(Math.Min(_physical.Properties.MaxPerStageDescriptorStorageBuffers, (uint)VulkanKernel.MaxBindings), 1);
        return NewPool(sets, (uint)Math.Min((ulong)sets * wide, uint.MaxValue));
    }

    // The span of commands since the last barrier (see the top of the file).
    private ulong _span = 1;

    // The pipeline bound in the command buffer being recorded (0: none yet).
    private ulong _boundPipeline;

    // The blocks of the command being recorded (reused: dispatches allocate nothing).
    private readonly VulkanBlock[] _commandBlocks = new VulkanBlock[VulkanKernel.MaxBindings + 1];      // and an indirect dispatch's counts

    // The descriptors of the command being recorded, reused under _gate like _commandBlocks: a kernel binds up to
    // MaxBindings storages (a plug-in decides how many), too many for the stack on every dispatch.
    private readonly VkDescriptorBufferInfo[] _descriptorBuffers = new VkDescriptorBufferInfo[VulkanKernel.MaxBindings];
    private readonly VkWriteDescriptorSet[] _descriptorWrites = new VkWriteDescriptorSet[VulkanKernel.MaxBindings];

    // The pipelines this device built, in the order built (each kernel holds its own at this device's ordinal:
    // VulkanKernel.Pipelines); the descriptor set layouts by [pushed][bindings], and the pipeline layouts by
    // [pushed][bindings][push constant words], each made the first time it is needed (0 until then).
    private readonly List<Pipeline> _pipelines = [];
    private readonly ulong[,] _setLayouts = new ulong[2, VulkanKernel.MaxBindings + 1];
    private readonly ulong[]?[,] _pipelineLayouts = new ulong[]?[2, VulkanKernel.MaxBindings + 1];

    /// <summary>Kernels dispatched (for tests and diagnostics).</summary>
    internal long Dispatches;

    /// <summary>Batches submitted to the queue (for tests and diagnostics).</summary>
    internal long Submissions;

    /// <summary>Barriers recorded between commands (for tests and diagnostics).</summary>
    internal long Barriers;

    /// <summary>When set, counts the dispatches by kernel name (for tests and diagnostics).</summary>
    internal Action<string>? DispatchedKernel;

    private sealed class Batch
    {
        public IntPtr Commands;
        public ulong Fence;
        public readonly List<DescriptorPool> Pools = [];
        public int Pool;                                                       // the pool sets come from now
        public ulong Number;
        public bool Recording;
        public long Begun;                                                     // when its first command was recorded (Stopwatch ticks)
        public int Count;
        public string Last = "";                                               // the last command recorded by name (a lost device names it)
        public bool ProfileTimed;                                              // its first timestamp written (IDRAK_VULKAN_PROFILE)
        public readonly List<ProfiledCommand> Profiled = [];                   // its commands, for the trace's lines
        public int Kind;                                                       // the work it holds (VulkanBackend.BatchTime.cs: 0 a prompt's pass, 1 other)
        public bool Clocked;                                                   // its first timestamp of the bound's clock written
        public bool Measured;                                                  // a measurement recorded into it (its time teaches no cap)
    }

    // What a batch's last command is called when it replayed a recorded graph.
    private const string ReplayedGraph = "a recorded graph";

    private sealed class DescriptorPool(ulong handle, uint sets, uint descriptors)
    {
        public readonly ulong Handle = handle;
        public readonly uint SetCapacity = sets;
        public readonly uint Capacity = descriptors;
        public uint Sets = sets;
        public uint Descriptors = descriptors;
    }

    private sealed record Pipeline(ulong Handle, ulong Layout, VulkanBackend Owner)
    {
        /// <summary>Whether it was destroyed before the device (the runtime measurement's, VulkanBackend.Tuning.cs).</summary>
        public bool Destroyed { get; set; }

        /// <summary>The name of the kernel it was built for (tests and diagnostics).</summary>
        public string Kernel { get; init; } = "";
    }

    /// <summary>The kernels this device built pipelines for, by name, in the order built (tests: the same pipelines whichever way they were built).</summary>
    internal IReadOnlyList<string> BuiltKernelsForTests
    {
        get
        {
            lock (_gate)
            {
                return [.. _pipelines.Select(p => p.Kernel)];
            }
        }
    }

    // A plug-in's kernel (VulkanKernel.Dispatch): every storage bound whole.
    void IVulkanKernelDispatcher.Dispatch(VulkanKernel kernel, uint groupsX, uint groupsY, uint groupsZ, ReadOnlySpan<Storage> storages,
        ReadOnlySpan<byte> pushConstants) => Dispatch(kernel, groupsX, groupsY, groupsZ, storages, pushConstants);

    /// <summary>
    /// Queues <paramref name="kernel"/> over groupsX × groupsY × groupsZ workgroups: binding i of descriptor set 0 is
    /// <paramref name="storages"/>[i]; <paramref name="pushConstants"/> fills its push-constant block (exactly
    /// <see cref="VulkanKernel.PushConstantBytes"/> bytes). Dispatches run in the order queued wherever they share a
    /// storage one of them writes (<see cref="VulkanKernel.Writes"/>), and may overlap where they do not; reading a storage
    /// (<see cref="Backend.Download"/>) waits for the dispatches that use it. With <paramref name="windows"/>, binding i
    /// is the window of storage i starting at byte windows[i] (a multiple of minStorageBufferOffsetAlignment) and at most
    /// <see cref="MaxStorageBytes"/> long (VulkanBackend.LargeStorage.cs); without, every storage is bound whole.
    /// </summary>
    public void Dispatch(VulkanKernel kernel, uint groupsX, uint groupsY, uint groupsZ, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> pushConstants,
        ReadOnlySpan<long> windows = default)
    {
        ArgumentNullException.ThrowIfNull(kernel);
        if (storages.Length != kernel.Bindings)
        {
            throw new ArgumentException($"Vulkan kernel '{kernel.Name}' binds {kernel.Bindings} storages; {storages.Length} given.", nameof(storages));
        }

        if (pushConstants.Length != kernel.PushConstantBytes)
        {
            throw new ArgumentException($"Vulkan kernel '{kernel.Name}' takes {kernel.PushConstantBytes} bytes of push constants; {pushConstants.Length} given.", nameof(pushConstants));
        }

        ref readonly var p = ref _physical.Properties;
        if (groupsX > p.MaxComputeWorkGroupCountX || groupsY > p.MaxComputeWorkGroupCountY || groupsZ > p.MaxComputeWorkGroupCountZ)
        {
            throw new ArgumentOutOfRangeException(nameof(groupsX),
                $"Vulkan kernel '{kernel.Name}': {groupsX} × {groupsY} × {groupsZ} workgroups exceed {Name}'s {p.MaxComputeWorkGroupCountX} × {p.MaxComputeWorkGroupCountY} × {p.MaxComputeWorkGroupCountZ}.");
        }

        if (groupsX == 0 || groupsY == 0 || groupsZ == 0)
        {
            return;
        }

        Enqueue(kernel, groupsX, groupsY, groupsZ, storages, pushConstants, windows, counts: null, countsOffset: 0);
    }

    /// <summary>
    /// Queues <paramref name="kernel"/> as <see cref="Dispatch"/> does, over the workgroup counts the device reads when it
    /// runs: three uint32 (x, y, z) at byte <paramref name="countsOffset"/> of <paramref name="counts"/> (a multiple of 4),
    /// written by work queued before (vkCmdDispatchIndirect). A count of zero dispatches nothing. Each count must stay
    /// within the device's maxComputeWorkGroupCount; the kernel that writes them clamps them.
    /// </summary>
    internal void DispatchIndirect(VulkanKernel kernel, Storage counts, long countsOffset, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> pushConstants)
    {
        ArgumentNullException.ThrowIfNull(kernel);
        ArgumentNullException.ThrowIfNull(counts);
        if (storages.Length != kernel.Bindings || pushConstants.Length != kernel.PushConstantBytes)
        {
            throw new ArgumentException($"Vulkan kernel '{kernel.Name}' binds {kernel.Bindings} storages and takes {kernel.PushConstantBytes} bytes of push constants; {storages.Length} and {pushConstants.Length} given.");
        }

        if (countsOffset < 0 || countsOffset % 4 != 0 || countsOffset + 12 > 4L * counts.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(countsOffset), $"Vulkan kernel '{kernel.Name}': the counts at byte {countsOffset} are not three words within {4L * counts.Length} bytes.");
        }

        Enqueue(kernel, 0, 0, 0, storages, pushConstants, default, counts, countsOffset);
    }

    // Records a dispatch (Dispatch, DispatchIndirect): the counts' block, when indirect, joins the command's blocks as one
    // it reads, so a barrier orders it after the command that wrote the counts. Its pipeline is asked for before the gate
    // is taken, so a first dispatch's build holds no other thread's dispatches (PipelineOf); inside a measurement's
    // collection on this thread (PrebuildCandidates, KernelTuning.cs) the kernel is only noted, nothing recorded.
    private void Enqueue(VulkanKernel kernel, uint groupsX, uint groupsY, uint groupsZ, ReadOnlySpan<Storage> storages, ReadOnlySpan<byte> pushConstants,
        ReadOnlySpan<long> windows, Storage? counts, long countsOffset)
    {
        if (_collected is { } collect && CollectingHere)
        {
            if (!collect.Contains(kernel))
            {
                collect.Add(kernel);
            }

            return;
        }

        int bindings = kernel.Bindings;
        _ = PipelineOf(kernel);                                                // built outside the gate where missing
        lock (_gate)
        {
            var pipeline = PipelineOf(kernel);                                 // (built again only where it was destroyed meanwhile)
            var blocks = _commandBlocks.AsSpan(0, bindings + (counts is null ? 0 : 1));
            if (counts is not null)
            {
                blocks[bindings] = BlockOf(counts);
            }

            fixed (VkDescriptorBufferInfo* buffers = _descriptorBuffers)
            fixed (VkWriteDescriptorSet* writes = _descriptorWrites)
            try
            {
                for (int i = 0; i < bindings; i++)
                {
                    blocks[i] = BlockOf(storages[i]);
                    long bytes = BlockBytes(storages[i].Length), offset = 0;
                    if (i < windows.Length)
                    {
                        offset = windows[i];
                        bytes = WindowBytes(bytes, offset);
                    }

                    if (bytes > MaxStorageBytes || bytes <= 0)
                    {
                        throw new ArgumentException(
                            $"Vulkan kernel '{kernel.Name}': storage {i} holds {bytes:N0} bytes, more than {Name} binds ({MaxStorageBytes:N0}); use the host fallback for it.", nameof(storages));
                    }

                    buffers[i] = new VkDescriptorBufferInfo { Buffer = blocks[i].Buffer, Offset = (ulong)offset, Range = (ulong)bytes };
                    writes[i] = new VkWriteDescriptorSet
                    {
                        SType = StructureWriteDescriptorSet,
                        DestinationBinding = (uint)i,
                        DescriptorCount = 1,
                        DescriptorType = DescriptorStorageBuffer,
                        BufferInfo = &buffers[i],
                    };
                }

                var commands = Record(blocks, kernel.Writes, kernel.Command);
                int profiled = ProfileBefore(commands);                        // IDRAK_VULKAN_PROFILE_COMMANDS: timed alone
                if (_boundPipeline != pipeline.Handle)
                {
                    vkCmdBindPipeline(commands, PipelineBindPointCompute, pipeline.Handle);
                    _boundPipeline = pipeline.Handle;
                }

                if (bindings > 0)
                {
                    if (_usePush)
                    {
                        _pushDescriptorSet(commands, PipelineBindPointCompute, pipeline.Layout, 0, (uint)bindings, writes);
                    }
                    else
                    {
                        ulong set = AllocateSet(SetLayout(bindings), (uint)bindings);
                        for (int i = 0; i < bindings; i++)
                        {
                            writes[i].DestinationSet = set;
                        }

                        vkUpdateDescriptorSets(_device, (uint)bindings, writes, 0, null);
                        vkCmdBindDescriptorSets(commands, PipelineBindPointCompute, pipeline.Layout, 0, 1, &set, 0, null);
                    }
                }

                if (pushConstants.Length > 0)
                {
                    fixed (byte* values = pushConstants)
                    {
                        vkCmdPushConstants(commands, pipeline.Layout, ShaderStageCompute, 0, (uint)pushConstants.Length, values);
                    }
                }

                if (counts is null)
                {
                    vkCmdDispatch(commands, groupsX, groupsY, groupsZ);
                }
                else
                {
                    vkCmdDispatchIndirect(commands, blocks[bindings].Buffer, (ulong)countsOffset);
                }

                ProfileAfter(commands, profiled, kernel.Name, groupsX, groupsY, groupsZ);
            }
            finally
            {
                blocks.Clear();                                                // no blocks kept alive past the call
            }

            Dispatches++;
            DispatchedKernel?.Invoke(kernel.Name);
            Recorded();
            if (CheckNan)
            {
                CheckWrittenFinite(kernel, groupsX, groupsY, groupsZ, storages, pushConstants);
            }
        }
    }

    private void StartQueue()
    {
        var poolInfo = new VkCommandPoolCreateInfo
        {
            SType = StructureCommandPoolCreateInfo,
            Flags = CommandPoolResetCommandBuffer,
            QueueFamilyIndex = _physical.QueueFamily,
        };
        Check(vkCreateCommandPool(_device, &poolInfo, null, out _commandPool), nameof(vkCreateCommandPool));
        CreatePipelineCache();                                             // from the kept file where it is this device's (VulkanBackend.PipelineCache.cs)
        _batch = NewBatch();
    }

    private void StopQueue()
    {
        foreach (var batch in _free.Append(_batch))
        {
            vkDestroyFence(_device, batch.Fence, null);
            foreach (var pool in batch.Pools)
            {
                vkDestroyDescriptorPool(_device, pool.Handle, null);
            }
        }

        _free.Clear();
        vkDestroyCommandPool(_device, _commandPool, null);                    // frees the command buffers
        foreach (var pipeline in _pipelines)
        {
            if (!pipeline.Destroyed)
            {
                vkDestroyPipeline(_device, pipeline.Handle, null);
            }
        }

        foreach (var layouts in _pipelineLayouts)
        {
            foreach (ulong layout in layouts ?? [])
            {
                if (layout != 0)
                {
                    vkDestroyPipelineLayout(_device, layout, null);
                }
            }
        }

        foreach (ulong layout in _setLayouts)
        {
            if (layout != 0)
            {
                vkDestroyDescriptorSetLayout(_device, layout, null);
            }
        }

        vkDestroyPipelineCache(_device, _pipelineCache, null);
        _pipelines.Clear();
        Array.Clear(_pipelineLayouts);
        Array.Clear(_setLayouts);
    }

    private Batch NewBatch()
    {
        var batch = new Batch();
        var allocate = new VkCommandBufferAllocateInfo
        {
            SType = StructureCommandBufferAllocateInfo,
            CommandPool = _commandPool,
            Level = CommandBufferLevelPrimary,
            CommandBufferCount = 1,
        };
        IntPtr commands;
        Check(vkAllocateCommandBuffers(_device, &allocate, &commands), nameof(vkAllocateCommandBuffers));
        batch.Commands = commands;
        var fenceInfo = new VkFenceCreateInfo { SType = StructureFenceCreateInfo };
        Check(vkCreateFence(_device, &fenceInfo, null, out batch.Fence), nameof(vkCreateFence));
        return batch;
    }

    // Makes, up front, the batches the queue cycles through (the one recorded, those in flight, the one retired as the
    // next is submitted), each with a descriptor pool when dispatches allocate sets: recording dispatches then
    // allocates nothing once the device runs.
    private void PrepareBatches()
    {
        lock (_gate)
        {
            _free.EnsureCapacity(_maxInFlight + 2);
            _inFlight.EnsureCapacity(_maxInFlight + 2);
            for (int i = _free.Count + _inFlight.Count + 1; i < _maxInFlight + 2; i++)
            {
                _free.Push(NewBatch());
            }

            if (!_usePush)
            {
                foreach (var batch in _free.Append(_batch))
                {
                    if (batch.Pools.Count == 0)
                    {
                        batch.Pools.Add(BatchPool());
                    }
                }
            }
        }
    }

    // The current batch's command buffer, begun if needed, for a command that uses `blocks` (bit i of `writes` set when
    // it writes blocks[i]): a barrier first when it depends on a command of the current span (the barrier then waits
    // for every earlier command, in this batch or an earlier one, and makes its writes visible); the blocks are marked.
    private IntPtr Record(ReadOnlySpan<VulkanBlock> blocks, ulong writes, VulkanRecordedCommand? command = null, bool forceBarrier = false)
    {
        var batch = _batch;
        if (!batch.Recording)
        {
            var begin = new VkCommandBufferBeginInfo { SType = StructureCommandBufferBeginInfo, Flags = CommandBufferOneTimeSubmit };
            Check(vkBeginCommandBuffer(batch.Commands, &begin), nameof(vkBeginCommandBuffer));
            batch.Recording = true;
            batch.Begun = System.Diagnostics.Stopwatch.GetTimestamp();
            batch.Number = _recording;
            batch.Last = "";
            _boundPipeline = 0;
            ProfileBatchBegun(batch);                                          // IDRAK_VULKAN_PROFILE: its first timestamp
            BatchClockBegun(batch);                                            // the device time bound's (VulkanBackend.BatchTime.cs)
        }

        bool hazard = forceBarrier;
        for (int i = 0; i < blocks.Length; i++)
        {
            var block = blocks[i];
            hazard |= block.WrittenIn == _span || ((writes >> i & 1) != 0 && block.ReadIn == _span);
        }

        hazard |= s_barrierEveryCommand && blocks.Length > 0;
        hazard |= command is { Barrier: true } && blocks.Length > 0;
        if (command is not null)
        {
            LogCommand(command);
            batch.Last = command.Name;
        }

        if (hazard)
        {
            var barrier = new VkMemoryBarrier
            {
                SType = StructureMemoryBarrier,
                SourceAccessMask = AccessShaderWrite | AccessTransferWrite,
                // An indirect dispatch's counts are read before its shader runs (the draw-indirect stage).
                DestinationAccessMask = AccessShaderRead | AccessShaderWrite | AccessTransferRead | AccessTransferWrite | AccessIndirectCommandRead,
            };
            vkCmdPipelineBarrier(batch.Commands, StageComputeShader | StageTransfer, StageComputeShader | StageTransfer | StageDrawIndirect, 0, 1, &barrier, 0, null, 0, null);
            _span++;
            Barriers++;
        }

        for (int i = 0; i < blocks.Length; i++)
        {
            var block = blocks[i];
            if ((writes >> i & 1) != 0)
            {
                block.WrittenIn = _span;
            }
            else
            {
                block.ReadIn = _span;
            }

            block.LastUse = _recording;
        }

        if (_capture is { } capture && ReferenceEquals(batch, capture.Batch))
        {
            CaptureBlocks(capture, blocks);                                    // a graph is recorded (VulkanBackend.Graphs.cs)
        }

        return batch.Commands;
    }

    // After a command: a long batch goes to the device now, so it starts working while more is recorded; and so does a batch
    // recorded for as long as a part is (_batchTicks: a prompt's pass, its products long on the device and many on the host,
    // runs while the host records the rest instead of after it), and one holding as much device work as a batch may
    // (PastBatchCap: VulkanBackend.BatchTime.cs). Not a recorded graph's (it is replayed whole).
    private void Recorded()
    {
        if (++_batch.Count >= _maxBatchCommands
            || _batchTicks > 0 && _capture is null && System.Diagnostics.Stopwatch.GetTimestamp() - _batch.Begun >= _batchTicks
            || PastBatchCap(_batch))
        {
            Submit();
        }
    }

    // Copies bytes between blocks in queue order.
    private void RecordCopy(VulkanBlock source, long sourceOffset, VulkanBlock destination, long destinationOffset, long bytes)
    {
        _commandBlocks[0] = source;
        _commandBlocks[1] = destination;
        var commands = Record(_commandBlocks.AsSpan(0, 2), writes: 0b10, VulkanRecordedCommand.Copy);
        _commandBlocks.AsSpan(0, 2).Clear();
        int profiled = ProfileBefore(commands);
        var region = new VkBufferCopy { SourceOffset = (ulong)sourceOffset, DestinationOffset = (ulong)destinationOffset, Size = (ulong)bytes };
        vkCmdCopyBuffer(commands, source.Buffer, destination.Buffer, 1, &region);
        ProfileAfter(commands, profiled, "copy", (uint)Math.Min(bytes, uint.MaxValue), 1, 1);
        Recorded();
    }

    // Zeros a block in queue order.
    private void RecordFill(VulkanBlock block)
    {
        // Always after a barrier when queued work may still use the block. The span bookkeeping already orders a fill
        // after the commands it knows of, but on one vendor's driver training that zeros recycled
        // blocks went wrong unless a barrier preceded the fill (synchronization validation finds no hazard in the same
        // commands on Mesa's software driver). Fills are rare (a zeroed allocation of a busy block), so it costs little.
        var commands = Record(new ReadOnlySpan<VulkanBlock>(in block), writes: 1, VulkanRecordedCommand.Fill, forceBarrier: block.LastUse > _completed);
        int profiled = ProfileBefore(commands);
        vkCmdFillBuffer(commands, block.Buffer, 0, WholeSize, 0);
        ProfileAfter(commands, profiled, "fill", 1, 1, 1);
        Recorded();
    }

    // Submits the current batch (when it has commands), ending it with a barrier that makes its writes visible to the
    // host once its fence signals.
    private void Submit()
    {
        var batch = _batch;
        if (_capture is { } capture && ReferenceEquals(batch, capture.Batch))
        {
            ContinueCapture(capture);                                          // a recorded graph is not submitted
            return;
        }

        if (!batch.Recording)
        {
            return;
        }

        ProfileBatchEnds(batch);                                               // IDRAK_VULKAN_PROFILE: its last timestamp
        BatchClockEnds(batch);                                                 // the device time bound's
        var barrier = new VkMemoryBarrier
        {
            SType = StructureMemoryBarrier,
            SourceAccessMask = AccessShaderWrite | AccessTransferWrite,
            DestinationAccessMask = AccessHostRead | AccessHostWrite,
        };
        vkCmdPipelineBarrier(batch.Commands, StageComputeShader | StageTransfer, StageHost, 0, 1, &barrier, 0, null, 0, null);
        Check(vkEndCommandBuffer(batch.Commands), nameof(vkEndCommandBuffer));
        IntPtr commands = batch.Commands;
        var submit = new VkSubmitInfo { SType = StructureSubmitInfo, CommandBufferCount = 1, CommandBuffers = &commands };
        CheckWork(vkQueueSubmit(_queue, 1, &submit, batch.Fence), nameof(vkQueueSubmit), batch);
        _inFlight.Enqueue(batch);
        Submissions++;
        _recording++;
        _batch = _free.Count > 0 ? _free.Pop() : NewBatch();
        if (_inFlight.Count > _maxInFlight)
        {
            Retire(_inFlight.Dequeue());
        }
    }

    // Waits for the submitted batches numbered up to `number`.
    private void WaitUntil(ulong number)
    {
        while (_inFlight.Count > 0 && _inFlight.Peek().Number <= number)
        {
            Retire(_inFlight.Dequeue());
        }
    }

    // Retires the submitted batches the device has finished (their fences signaled), in order, without waiting: what the
    // idle give-back reads before it frees a block (VulkanBackend.PoolIdle.cs). Under the gate.
    private void RetireFinished()
    {
        while (_inFlight.Count > 0 && vkGetFenceStatus(_device, _inFlight.Peek().Fence) == Success)
        {
            Retire(_inFlight.Dequeue());
        }
    }

    // Submits everything recorded and waits for all of it.
    private void SubmitAndWait()
    {
        Submit();
        WaitUntil(ulong.MaxValue);
        (_stagingFilled, _stagingHalf, _stagingPending) = (0, 0, false);   // every batched staging copy has run (VulkanBackend.cs)
        (_stagingHalfUse[0], _stagingHalfUse[1]) = (0, 0);
    }

    // Waits until batch `use` (a block's LastUse once) has run, submitting it first when it is the one being recorded.
    private void WaitForUse(ulong use)
    {
        if (use <= _completed)
        {
            return;
        }

        if (use == _recording)
        {
            Submit();
        }

        WaitUntil(use);
    }

    // Waits until the work using `block` has finished, so the host may read or write it.
    private void WaitFor(VulkanBlock block)
    {
        if (block.LastUse <= _completed)
        {
            return;
        }

        if (block.LastUse == _recording)
        {
            Submit();
        }

        WaitUntil(block.LastUse);
    }

    // Waits for a submitted batch, then makes it ready to record again.
    private void Retire(Batch batch)
    {
        ulong fence = batch.Fence;
        long waited = s_profileFile is null ? 0 : System.Diagnostics.Stopwatch.GetTimestamp();
        CheckWork(vkWaitForFences(_device, 1, &fence, 1, ulong.MaxValue), nameof(vkWaitForFences), batch);
        if (s_profileFile is not null)
        {
            ProfileRetired(batch, System.Diagnostics.Stopwatch.GetTimestamp() - waited);
        }

        BatchClockRetired(batch);                                              // its device time: its kind's cap follows it
        WorkDone();                                                            // the device's work, for a measurement's warm-up

        Check(vkResetFences(_device, 1, &fence), nameof(vkResetFences));
        foreach (var pool in batch.Pools)
        {
            Check(vkResetDescriptorPool(_device, pool.Handle, 0), nameof(vkResetDescriptorPool));
            (pool.Sets, pool.Descriptors) = (pool.SetCapacity, pool.Capacity);
        }

        Check(vkResetCommandBuffer(batch.Commands, 0), nameof(vkResetCommandBuffer));
        (batch.Pool, batch.Recording, batch.Count) = (0, false, 0);
        _completed = Math.Max(_completed, batch.Number);
        _free.Push(batch);
    }

    // The result of submitting or waiting for `batch`: a lost device names the batch's work (its last command) and the
    // ways around it (VulkanDriver.DeviceLostMessage); any other failure as Check reports it.
    private void CheckWork(int result, string call, Batch batch)
    {
        if (result == ErrorDeviceLost)
        {
            throw new VulkanException(DeviceLostMessage(call, Name, batch.Count, batch.Last));
        }

        Check(result, call);
    }

    // A descriptor set for this batch, from its pools (pools are counted here, so allocation never fails for lack of room).
    private ulong AllocateSet(ulong layout, uint descriptors)
    {
        var batch = _batch;
        while (true)
        {
            if (batch.Pool == batch.Pools.Count)
            {
                batch.Pools.Add(BatchPool());
            }

            var pool = batch.Pools[batch.Pool];
            if (pool.Sets == 0 || pool.Descriptors < descriptors)
            {
                batch.Pool++;
                continue;
            }

            var info = new VkDescriptorSetAllocateInfo
            {
                SType = StructureDescriptorSetAllocateInfo,
                DescriptorPool = pool.Handle,
                DescriptorSetCount = 1,
                SetLayouts = &layout,
            };
            ulong set;
            Check(vkAllocateDescriptorSets(_device, &info, &set), nameof(vkAllocateDescriptorSets));
            pool.Sets--;
            pool.Descriptors -= descriptors;
            return set;
        }
    }

    private DescriptorPool NewPool(uint sets, uint descriptors)
    {
        var size = new VkDescriptorPoolSize { Type = DescriptorStorageBuffer, DescriptorCount = descriptors };
        var info = new VkDescriptorPoolCreateInfo
        {
            SType = StructureDescriptorPoolCreateInfo,
            MaxSets = sets,
            PoolSizeCount = 1,
            PoolSizes = &size,
        };
        Check(vkCreateDescriptorPool(_device, &info, null, out ulong pool), nameof(vkCreateDescriptorPool));
        return new DescriptorPool(pool, sets, descriptors);
    }

    // The descriptor set layout of `bindings` storage buffers (bindings 0 to bindings - 1), made once per descriptor mode.
    private ulong SetLayout(int bindings)
    {
        ulong layout = _setLayouts[_usePush ? 1 : 0, bindings];
        if (layout != 0)
        {
            return layout;
        }

        var entries = new VkDescriptorSetLayoutBinding[Math.Max(bindings, 1)];
        for (int i = 0; i < bindings; i++)
        {
            entries[i] = new VkDescriptorSetLayoutBinding
            {
                Binding = (uint)i,
                DescriptorType = DescriptorStorageBuffer,
                DescriptorCount = 1,
                StageFlags = ShaderStageCompute,
            };
        }

        fixed (VkDescriptorSetLayoutBinding* e = entries)
        {
            var info = new VkDescriptorSetLayoutCreateInfo
            {
                SType = StructureDescriptorSetLayoutCreateInfo,
                Flags = _usePush ? DescriptorSetLayoutPushDescriptor : 0,
                BindingCount = (uint)bindings,
                Bindings = e,
            };
            Check(vkCreateDescriptorSetLayout(_device, &info, null, out layout), nameof(vkCreateDescriptorSetLayout));
        }

        _setLayouts[_usePush ? 1 : 0, bindings] = layout;
        return layout;
    }

    // The pipeline of `kernel` on this device, built on its first dispatch. The build is split so it holds no other
    // thread's dispatches: its layouts are made under _gate (they and the pipelines' list are the gate's), its shader
    // module and pipeline outside it (vkCreateShaderModule and vkCreateComputePipelines take only the device and this
    // backend's pipeline cache, which the driver synchronizes itself; the refusal ladder's state is behind _refusing),
    // and the pipeline published under _gate again: where two threads raced to build it, the first published is kept and
    // the other's destroyed (it was never recorded). A caller holding _gate (a probe, or a dispatch whose pipeline was
    // destroyed since it asked) builds it under the gate, as before. `asked`: who asked for it, for the queue's trace (null:
    // the caller's frames). A kernel being built ahead of its prompt's measurement (VulkanBackend.PromptAhead.cs) is waited
    // for, not built again, outside the gate; `ahead`: the build ahead itself.
    private Pipeline PipelineOf(VulkanKernel kernel, string? asked = null, bool ahead = false)
    {
        if (Built(kernel) is { } known)
        {
            return known;
        }

        if (!ahead && WaitBuildAhead(kernel) && Built(kernel) is { } builtAhead)
        {
            return builtAhead;
        }

        ThrowIfRefused(kernel);                                                // asked once per process (VulkanBackend.Refusals.cs)
        long started = System.Diagnostics.Stopwatch.GetTimestamp();            // the build's time, for the queue's trace
        ref readonly var p = ref _physical.Properties;
        if (kernel.Bindings > p.MaxPerStageDescriptorStorageBuffers)
        {
            throw new VulkanException($"Vulkan kernel '{kernel.Name}' binds {kernel.Bindings} storages; {Name} allows {p.MaxPerStageDescriptorStorageBuffers}.");
        }

        if (kernel.PushConstantBytes > p.MaxPushConstantsSize)
        {
            throw new VulkanException($"Vulkan kernel '{kernel.Name}' takes {kernel.PushConstantBytes} bytes of push constants; {Name} allows {p.MaxPushConstantsSize}.");
        }

        ulong layout;
        lock (_gate)
        {
            if (Built(kernel) is { } raced)
            {
                return raced;                                                  // another thread built it meanwhile
            }

            layout = PipelineLayout(kernel);
        }

        ulong module;
        // The library's kernels as their builder made them; a plug-in's own SPIR-V with the mode added.
        uint[] words = !Limits.InfNanPreserve ? kernel.Spirv : kernel.InfNanSpirv ?? SpirvModule.WithInfNanPreserved(kernel.Spirv);
        fixed (uint* code = words)
        {
            var info = new VkShaderModuleCreateInfo { SType = StructureShaderModuleCreateInfo, CodeSize = (nuint)words.Length * sizeof(uint), Code = code };
            int result = vkCreateShaderModule(_device, &info, null, out module);
            if (result != Success)
            {
                throw Refuse(kernel, $"vkCreateShaderModule: {VulkanDriver.Describe(result)}");
            }
        }

        ulong handle;
        try
        {
            handle = BuildPipeline(kernel, module, layout);                    // the ladder: VulkanBackend.Refusals.cs
        }
        finally
        {
            vkDestroyShaderModule(_device, module, null);
        }

        Pipeline pipeline;
        lock (_gate)
        {
            if (Built(kernel) is { } first)
            {
                vkDestroyPipeline(_device, handle, null);                      // another thread's came first: never recorded
                return first;
            }

            pipeline = new Pipeline(handle, layout, this) { Kernel = kernel.Name };
            _pipelines.Add(pipeline);
            var slots = Volatile.Read(ref kernel.Pipelines) ?? Interlocked.CompareExchange(ref kernel.Pipelines, new object?[DeviceCount], null) ?? kernel.Pipelines!;
            slots[_ordinal] = pipeline;
            kernel.LastPipeline = pipeline;
        }

        ProfilePipeline(kernel, started, asked);                               // IDRAK_VULKAN_PROFILE: which kernel built a pipeline, when, asked by whom
        return pipeline;
    }

    // The pipeline of `kernel` this device built and has not destroyed, or null (looked up without a lock).
    private Pipeline? Built(VulkanKernel kernel)
    {
        if (kernel.LastPipeline is Pipeline last && ReferenceEquals(last.Owner, this) && !last.Destroyed)
        {
            return last;
        }

        if (Volatile.Read(ref kernel.Pipelines) is { } slots && slots[_ordinal] is Pipeline mine && ReferenceEquals(mine.Owner, this) && !mine.Destroyed)
        {
            kernel.LastPipeline = mine;
            return mine;
        }

        return null;
    }

    // The pipeline layout of `kernel`'s bindings and push constants, made the first time. Under _gate.
    private ulong PipelineLayout(VulkanKernel kernel)
    {
        ref readonly var p = ref _physical.Properties;
        var layouts = _pipelineLayouts[_usePush ? 1 : 0, kernel.Bindings] ??= new ulong[(int)(p.MaxPushConstantsSize / 4) + 1];
        ulong layout = layouts[kernel.PushConstantBytes / 4];
        if (layout == 0)
        {
            ulong setLayout = SetLayout(kernel.Bindings);
            var range = new VkPushConstantRange { StageFlags = ShaderStageCompute, Offset = 0, Size = (uint)kernel.PushConstantBytes };
            var info = new VkPipelineLayoutCreateInfo
            {
                SType = StructurePipelineLayoutCreateInfo,
                SetLayoutCount = 1,
                SetLayouts = &setLayout,
                PushConstantRangeCount = kernel.PushConstantBytes > 0 ? 1u : 0u,
                PushConstantRanges = &range,
            };
            Check(vkCreatePipelineLayout(_device, &info, null, out layout), nameof(vkCreatePipelineLayout));
            layouts[kernel.PushConstantBytes / 4] = layout;
        }

        return layout;
    }
}
