// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak;
using Idrak.Abstraction.Devices.Cpu;
using Idrak.Layers;
using Idrak.Models;
using Idrak.Models.Abstractions;

// A checkpoint loaded onto a device whose memory is not the host's: its weights made there a bounded piece at a time
// (CheckpointWeights.ReadOnto, Tensor.Stored's pieces), never a whole host array of a tensor (its stored bytes, its float32
// values, their transpose) left to the collector, played on a test device of plain arrays (PieceBackend).
internal abstract partial class Tests
{
    internal static void TypesDeviceLoadPieces(Device device)
    {
        CpuOnly(device);
        // Qwen3-shaped, its weights past a piece (Tensor.PieceValues): the table 4096 x 512 and the feed-forward's 512 <-> 4096
        // projections two pieces each, the attention's one.
        var spec = new DecoderSpec
        {
            Vocabulary = 4096, Dim = 512, Layers = 4, Heads = 8, KvHeads = 4, HeadDim = 64, FfDim = 4096, MaxPositions = 256,
            Rope = new RopeSettings(10000f), NormEpsilon = 1e-6f, QkNorm = true, TieEmbeddings = true,
        };
        string folder = WriteChatModel(spec);                              // float32 as stored, the values of seed 91
        var backend = PieceBackend.Instance;
        try
        {
            long values = (long)spec.Vocabulary * spec.Dim + spec.Layers * ((long)spec.Dim * spec.Heads * spec.HeadDim * 2
                + 2L * spec.Dim * spec.KvHeads * spec.HeadDim + 3L * spec.Dim * spec.FfDim);
            long float32 = 4 * values;

            // The reference: the network built on the CPU from the same values, its weights [in, out] as a device computes them.
            using var reference = spec.Build(new RandomWeights(91), new DecoderBuildOptions { Device = Device.Cpu });
            var referenceLinears = Linears(reference).Where(l => l.TiedTo is null).ToList();
            var referenceTable = reference.Children().OfType<Embedding>().Single().Weight;

            // Float32 values on the device: the transposed weights through a scratch on the device, then with no room reported
            // for it, transposed on the host; each weight's bits the reference's.
            foreach (long room in new[] { 1L << 40, 0L })
            {
                backend.Reset(room);
                long host = HostBytesOf(backend, () => Load(folder, Idrak.Abstraction.Types.F32.Type), out var model);
                using (model)
                {
                    var linears = Linears(model.Network).Where(l => l.TiedTo is null).ToList();
                    bool same = linears.Count == referenceLinears.Count && linears.Zip(referenceLinears).All(p => p.First.Stored is null && SameBits(p.First.Weight, p.Second.Weight));
                    var table = model.Network.Children().OfType<Embedding>().Single().Weight;
                    Check(same && SameBits(table, referenceTable) && table.Device == PieceDevice,
                        $"room {room}: every float32 weight on the device as the reference's, bit for bit ({linears.Count} projections and the table)");
                    Check(room > 0 ? backend.Permutes == linears.Count : backend.Permutes == 0,
                        $"room {room}: {backend.Permutes} weights laid out on the device (the transposed through its scratch only where it has room)");
                    Check(host < float32 / 4, $"room {room}: {host:N0} bytes made on the host for a model of {float32:N0} float32 bytes (under a quarter)");
                    Console.WriteLine($"  float32 on the device, room {room}: {host / 1048576.0:F1} MiB made on the host for {float32 / 1048576.0:F1} MiB of float32 weights, "
                        + $"{backend.RangeUploads} piece uploads, {backend.Permutes} laid out on the device");
                }
            }

            // Written as bfloat16 by its encoder, a piece at a time onto the device: the bytes the CPU's load keeps.
            backend.Reset(1L << 40);
            long written = HostBytesOf(backend, () => Load(folder, Idrak.Abstraction.Types.BF16.Type), out var typed);
            using (typed)
            using (var cpu = PretrainedModel.Load(folder, new PretrainedOptions
                   {
                       Device = Device.Cpu, Families = Idrak.Text.Plugins.BuiltInFamilies.All, Weights = Idrak.Abstraction.Types.BF16.Type, LazyLayers = false,
                   }))
            {
                var onDevice = Linears(typed.Network).Where(l => l.TiedTo is null).ToList();
                var onCpu = Linears(cpu.Network).Where(l => l.TiedTo is null).ToList();
                bool same = onDevice.Count == onCpu.Count && onDevice.Zip(onCpu).All(p => p.First.Stored is { } a && p.Second.Stored is { } b
                    && a.Type == Idrak.Abstraction.Types.BF16.Type && a.ToBytes().AsSpan().SequenceEqual(b.ToBytes()));
                var tableDevice = typed.Network.Children().OfType<Embedding>().Single().Weight;
                var tableCpu = cpu.Network.Children().OfType<Embedding>().Single().Weight;
                Check(same && tableDevice.ToBytes().AsSpan().SequenceEqual(tableCpu.ToBytes()), "written as bfloat16 on the device: the CPU's bytes, every projection and the table");
                Check(backend.RangeUploads > onDevice.Count && written < float32 / 8,
                    $"{written:N0} bytes made on the host for {float32 / 2:N0} bfloat16 bytes, {backend.RangeUploads} piece uploads");
                Console.WriteLine($"  bfloat16 written on the device: {written / 1048576.0:F1} MiB made on the host for {float32 / 2 / 1048576.0:F1} MiB of weights, {backend.RangeUploads} piece uploads");
            }
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }

        static PretrainedModel Load(string folder, IElementType weights) => PretrainedModel.Load(folder, new PretrainedOptions
        {
            Device = PieceDevice, Families = Idrak.Text.Plugins.BuiltInFamilies.All, Weights = weights, LazyLayers = false,
            AutoWeightsBudget = 1L << 40,                                  // every layer placed on the device, whatever room it reports
        });
    }

    // The bytes the host made while `load` ran (every thread's, the device's own arrays taken off).
    private static long HostBytesOf(PieceBackend backend, Func<PretrainedModel> load, out PretrainedModel model)
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        long device = backend.DeviceBytes, before = GC.GetTotalAllocatedBytes(precise: true);
        model = load();
        return GC.GetTotalAllocatedBytes(precise: true) - before - (backend.DeviceBytes - device);
    }

    // The test device: one, pieces:0, reached by name only.
    private static readonly Device PieceDevice = new PieceDevices().Devices[0];

    private sealed class PieceDevices : IDeviceKind
    {
        private Device[]? _devices;

        public string Name => "pieces";

        public string Display => "Pieces";

        public string Summary => "a test device of plain arrays: its uploads by range and its permute its own, every other operation the host fallback";

        public DeviceType Type => DeviceType.Other;

        public IReadOnlyList<Device> Devices => _devices ??= [new Device(this, new PieceFound())];

        public string? UnavailableReason => null;

        public string? Fix => null;

        public string Why => "A test device: counts what a load uploads and lays out on it.";
    }

    private sealed class PieceFound : IFoundDevice
    {
        public int Ordinal => 0;

        public string Name => PieceBackend.Instance.Name;

        public DeviceType Type => DeviceType.Other;

        public Guid? Uuid => null;

        public long? MemoryBytes => null;

        public string? Driver => null;

        public bool Listed => false;

        public string? Note => "test backend (plain arrays): by name only";

        public bool IsOpen => true;

        public Backend Open() => PieceBackend.Instance;

        public Backend? OpenSeparate(SeparateBackendOptions options) => null;
    }

    // A device whose memory is plain arrays (not the host's), which counts its own allocations, its uploads by range and
    // its permutes, and reports the room it is given.
    internal sealed class PieceBackend : Backend, IMemoryReport
    {
        public static readonly PieceBackend Instance = new();

        private readonly MemoryAccountant _memory = new(() => (long?)null, "pieces:0");
        private long _room, _deviceBytes;
        private int _rangeUploads, _permutes;

        public override BackendCapabilities Capabilities { get; } = CpuBackend.Instance.Capabilities with { SpanAttentionHeadDim = 0 };

        public override string Kind => "pieces";

        public override string Name => "pieces (plain arrays, uploads by range)";

        public long DeviceBytes => Interlocked.Read(ref _deviceBytes);

        public int RangeUploads => Volatile.Read(ref _rangeUploads);

        public int Permutes => Volatile.Read(ref _permutes);

        // The room it reports from now on, its counts cleared.
        public void Reset(long room) => (_room, _rangeUploads, _permutes) = (room, 0, 0);

        long? IMemoryReport.ReportAvailableMemory() => _room;

        // Every stored type kept here, as a device whose kernels read it keeps them (its products of them would go through
        // the host fallback; a load test runs none): else a placement sends their layers to the CPU.
        public override bool Reads(TypeDescription description) => true;

        long? IMemoryReport.ReportFreeMemory() => null;

        public override Storage Allocate(int length, bool zeroed)
        {
            _memory.Allocated(length * 4L);
            Interlocked.Add(ref _deviceBytes, length * 4L);
            return new MinimalStorage(this, new float[length], length);
        }

        public override void Return(Storage storage)
        {
            _memory.Returned(storage.Length * 4L);
            _memory.Freed(storage.Length * 4L);
        }

        protected override void Detach(Storage storage) => ((MinimalStorage)storage).Data = null!;

        protected override void Attach(Storage storage, Storage fresh) => ((MinimalStorage)storage).Data = ((MinimalStorage)fresh).Data;

        public override MemoryUsage GetMemoryUsage() => _memory.Usage;

        public override void ReleaseCachedMemory()
        {
        }

        public override void Upload(ReadOnlySpan<float> source, Storage destination) => source.CopyTo(((MinimalStorage)destination).Data);

        public override void UploadRange(ReadOnlySpan<float> source, Storage destination, int offset)
        {
            Interlocked.Increment(ref _rangeUploads);
            source.CopyTo(((MinimalStorage)destination).Data.AsSpan(offset));
        }

        public override void Download(Storage source, Span<float> destination) => ((MinimalStorage)source).Data.AsSpan(0, destination.Length).CopyTo(destination);

        public override void DownloadRange(Storage source, int offset, Span<float> destination) =>
            ((MinimalStorage)source).Data.AsSpan(offset, destination.Length).CopyTo(destination);

        // A permute of float32 words on the arrays themselves (y (+)= x at Σ c_k · inStrides[k]), rank 2 at most here.
        public override void PermuteKernel(Storage x, Storage y, ReadOnlySpan<int> outShape, ReadOnlySpan<int> inStrides, bool accumulate)
        {
            if (outShape.Length != 2)
            {
                base.PermuteKernel(x, y, outShape, inStrides, accumulate);
                return;
            }

            Interlocked.Increment(ref _permutes);
            var (from, into) = (((MinimalStorage)x).Data, ((MinimalStorage)y).Data);
            for (int i = 0; i < outShape[0]; i++)
            {
                for (int j = 0; j < outShape[1]; j++)
                {
                    float value = from[i * inStrides[0] + j * inStrides[1]];
                    into[i * outShape[1] + j] = accumulate ? into[i * outShape[1] + j] + value : value;
                }
            }
        }

        public override void Synchronize()
        {
        }
    }
}
