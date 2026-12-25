// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Gpu.Vulkan;

// A model's stored types' prompt kernels built ahead of their first prompt's measurement (IDRAK_VULKAN_HIDE's
// prebuild.load: built only inside the measurements, as before). A prompt product's measurement builds its candidates'
// pipelines side by side before their first runs (PrebuildCandidates) and waits for the slowest: on a first run the
// type's tile and matrix kernels, compiled by the driver, held the first prompt's measurement for as long as its
// longest pipeline took. A prompt's candidates follow from the type, the device's features and the weight's k (and its n
// for the covering lane: AddPrompt and RunPrompt), not from the prompt's rows, so a stored weight placed on the device
// (Backend.StoredPlaced: a checkpoint's weight, rank 2) says what its first prompt will ask for. Each type and k's
// candidates' kernels, as a measurement's first runs will run them (none measured or chosen yet: each kernel as it is),
// are built on the thread pool while the model loads and the first measurements run. A build ahead is the device's
// pipeline build alone (the driver's compile, the pipeline cache's): nothing runs on the device, so no measurement's
// timings move. A measurement asking for a kernel still being built ahead waits for that build (PipelineOf), as it
// waits for its own. Not inside a span that holds the measurements (a device's proof: its shapes are no model's), nor
// where nothing is measured (IDRAK_AUTOTUNE=0: the first candidate runs, built at its first dispatch).
internal sealed unsafe partial class VulkanBackend
{
    /// <summary>
    /// Whether a stored weight placed here builds its type's prompt kernels ahead (IDRAK_VULKAN_HIDE's prebuild.load:
    /// <see cref="VulkanHide.LoadBuildsHidden"/>, built only inside the measurements); tests set it.
    /// </summary>
    internal static bool BuildsAhead { get; set; } = !VulkanHide.Process.LoadBuildsHidden;

    // The types and k whose prompt kernels were sent to be built ahead, once each, and their builds; the kernels being
    // built ahead now and each build's end; and how many pipelines were built ahead (tests).
    private readonly List<(TypeDescription Description, int K)> _aheadShapes = [];
    private readonly List<Task> _aheadTasks = [];
    private readonly List<(VulkanKernel Kernel, Task Built)> _buildingAhead = [];
    private long _builtAhead;

    /// <summary>How many pipelines this backend built ahead of their prompt's measurement (tests).</summary>
    internal long PipelinesBuiltAhead => Interlocked.Read(ref _builtAhead);

    internal override void StoredPlaced(Storage stored, ReadOnlySpan<int> shape)
    {
        if (!BuildsAhead || !Autotune || shape.Length != 2 || shape[0] <= 0 || shape[1] <= 0 || stored.Description is not { } description || MeasurementsHeld)
        {
            return;
        }

        int n = shape[0], k = shape[1];
        lock (_aheadShapes)
        {
            foreach (var (made, madeK) in _aheadShapes)
            {
                if (madeK == k && Equals(made, description))
                {
                    return;
                }
            }

            _aheadShapes.Add((description, k));
            _aheadTasks.Add(Task.Run(() => BuildAhead(description, n, k)));
        }
    }

    /// <summary>Waits for every build ahead sent so far (tests: what a prompt then finds built).</summary>
    internal void WaitBuildsAheadForTests()
    {
        Task[] sent;
        lock (_aheadShapes)
        {
            sent = [.. _aheadTasks];
        }

        Task.WaitAll(sent);
    }

    // The prompt candidates' kernels of `description` at k (and n), those not built nor refused here, built side by side.
    private void BuildAhead(TypeDescription description, int n, int k)
    {
        var mine = new List<(VulkanKernel Kernel, TaskCompletionSource Done)>();
        using (DeviceException.Handled())
        {
            if (PromptOf(description) is not { Any: true } kernels)
            {
                return;
            }

            Span<int> candidates = stackalloc int[PromptLanesMost];
            int count = AddPrompt(kernels, k, candidates);
            if (count < 2)
            {
                return;                                                    // one lane: nothing measured, built at its dispatch
            }

            lock (_buildingAhead)
            {
                for (int i = 0; i < count; i++)
                {
                    if (PromptLaneKernel(LaneOf(candidates[i]), kernels, n, k) is { } kernel && Built(kernel) is null && RefusalOf(kernel) is null
                        && !mine.Exists(m => ReferenceEquals(m.Kernel, kernel)) && !_buildingAhead.Exists(b => ReferenceEquals(b.Kernel, kernel)))
                    {
                        var done = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                        mine.Add((kernel, done));
                        _buildingAhead.Add((kernel, done.Task));
                    }
                }
            }
        }

        string asked = $"built ahead of its prompt's measurement: a stored weight of {k} columns placed";
        Parallel.ForEach(mine, new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, ComputeResources.MaxCpuThreads) }, build =>
        {
            try
            {
                using var quiet = DeviceException.Handled();
                _ = PipelineOf(build.Kernel, asked, ahead: true);
                Interlocked.Increment(ref _builtAhead);
            }
            catch (Exception e) when (e is not OutOfMemoryException)
            {
                // refused (kept: its first run says so) or not buildable here (its first run says so)
            }
            finally
            {
                lock (_buildingAhead)
                {
                    _buildingAhead.RemoveAll(b => ReferenceEquals(b.Kernel, build.Kernel));
                }

                build.Done.SetResult();
            }
        });
    }

    // Waits for `kernel`'s build ahead where one is under way (PipelineOf, before it builds the kernel itself), not where
    // this thread holds the gate (the build publishes under it). True where one was waited for.
    private bool WaitBuildAhead(VulkanKernel kernel)
    {
        if (_gate.IsHeldByCurrentThread)
        {
            return false;
        }

        Task? building = null;
        lock (_buildingAhead)
        {
            foreach (var (made, built) in _buildingAhead)
            {
                if (ReferenceEquals(made, kernel))
                {
                    building = built;
                    break;
                }
            }
        }

        building?.Wait();
        return building is not null;
    }

    // The kernel prompt lane `lane` dispatches over the stored weight (RunPrompt's: its tile, matrix or term kernel; the
    // covering lane's by whether the weight's n rows end on a 16-byte word), as a measurement's first run asks for it;
    // null for the few-row rows lane (the decoding step's kernels) and a lane whose kernel this backend does not make.
    // The passes that make x's digits or terms and sum the k splits are small: left to the measurement's own builds.
    private static VulkanKernel? PromptLaneKernel(int lane, PromptKernels kernels, int n, int k)
    {
        if (StagedTileOf(lane) is >= 0 and var tile)
        {
            return (uint)tile < (uint)kernels.TermsStaged.Length ? kernels.TermsStaged[tile] : null;
        }

        if ((uint)(lane - DotTileLane) < (uint)kernels.DotTiles.Length)
        {
            return kernels.DotTiles[lane - DotTileLane];
        }

        if (lane is Coop2CoverLane or Coop2CoverTallLane)
        {
            bool whole = kernels.Reader is { } reader && (long)n * (k / reader.PatternValues) * reader.PatternBytes % 16 == 0;
            return lane == Coop2CoverLane ? whole ? kernels.Coop2Cover : kernels.Coop2Quads : whole ? kernels.Coop2CoverTall : kernels.Coop2QuadsTall;
        }

        return lane switch
        {
            S8Lane => kernels.S8,
            Coop2Lane => kernels.Coop2,
            Coop2TallLane => kernels.Coop2Tall,
            Coop2HalfLane => kernels.Coop2Half,
            Coop2PipedLane => kernels.Coop2Piped,
            Coop2PipedTallLane => kernels.Coop2PipedTall,
            Coop2QuadsLane => kernels.Coop2Quads,
            Coop2QuadsTallLane => kernels.Coop2QuadsTall,
            Coop2WideLane => kernels.Coop2Wide,
            Coop2HalfPipedLane => kernels.Coop2HalfPiped,
            PromptTermLane => kernels.Terms,
            Coop2TermLane => kernels.Coop2Terms,
            _ when (uint)(lane - DecodeTileLane) < (uint)kernels.DecodeTiles.Length => kernels.DecodeTiles[lane - DecodeTileLane],
            _ when (uint)(lane - PromptTileLane) < (uint)kernels.Tiles.Length => kernels.Tiles[lane - PromptTileLane],
            _ => null,
        };
    }
}
