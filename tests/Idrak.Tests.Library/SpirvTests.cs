// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using Idrak;
using Idrak.Gpu.Vulkan;

// The generated SPIR-V kernels: each builds, keeps the Vulkan contract (bindings, push constants ≤ 128 bytes), and passes
// the Khronos validator (spirv-val --target-env vulkan1.1) when it is installed. No Vulkan device is needed. The
// cooperative_matrix2 kernels of the float32 term lanes (built only for devices that report them) are validated the same
// way, at several invocation counts and depths. IDRAK_SPIRV_VAL names a validator other than spirv-val on PATH.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] SpirvGroup =
    [
        ("spirv: every Vulkan kernel builds at every workgroup width, with and without subgroup reductions, keeps the contract and passes spirv-val (when installed)", SpirvKernelsValidate),
        ("spirv: no driver rounds a kernel its own way: every fma and every float division decorated NoContraction, every sum fed a product directly too, and in every row kernel every float operation (its row's bits fixed by its length alone), at every width, with and without subgroup reductions; integer arithmetic never", SpirvKernelsRoundTheirOwn),
        ("spirv: the float32 product on cooperative_matrix2, the cooperative_matrix2 term lane of a float32 weight (the KHR term lane refusing it), the float32 cache's cooperative_matrix2 prompt attention, the float32 product's few-rows lane and its cooperative_matrix2 lane staged ahead, and the KHR term lane staged ahead, with their x-terms passes, at several invocation counts, depths and shapes, keep the contract and pass spirv-val (when installed)", SpirvCoopKernelsValidate),
    ];

    // Instructions of `opcode` in a module (with `operand` as their first operand when given).
    internal static int CountInstructions(uint[] words, uint opcode, uint? operand = null)
    {
        int count = 0;
        for (int i = 5; i < words.Length;)
        {
            uint length = words[i] >> 16;
            if ((words[i] & 0xFFFF) == opcode && (operand is null || length > 1 && words[i + 1] == operand))
            {
                count++;
            }

            i += (int)Math.Max(1, length);
        }

        return count;
    }

    // The validator: IDRAK_SPIRV_VAL, else spirv-val on PATH, else null.
    internal static string? SpirvValidator() =>
        Environment.GetEnvironmentVariable("IDRAK_SPIRV_VAL") is { Length: > 0 } named && File.Exists(named) ? named : FindOnPath("spirv-val");

    internal static void SpirvCoopKernelsValidate(Device device)
    {
        _ = device;
        Check(!VulkanKernels.CoopShapeUsable(new VulkanKernels.CoopShape(16, 16, 4)) && !VulkanKernels.CoopShapeUsable(new VulkanKernels.CoopShape(64, 16, 16)),
            "shapes the KHR kernels do not tile are refused");
        Check(Throws<ArgumentOutOfRangeException>(() => VulkanKernels.Coop(new VulkanKernels.CoopSpec(64, 24))), "a depth of no whole blocks of 16 is refused");

        // The float32 product on cooperative_matrix2 (each operand staged as its words, its terms made in registers).
        var specs = new[] { 32, 64, 128, 256 }.SelectMany(t => VulkanKernels.CoopDepths.Select(d => new VulkanKernels.CoopSpec(t, d))).ToList();
        var kernels = specs.Select(s => (Spec: s, Kernel: VulkanKernels.Coop(s))).ToList();
        foreach (var (spec, kernel) in kernels)
        {
            Check(kernel.Name == spec.Name && kernel.LocalSize == spec.Threads, $"{kernel.Name}: local size {kernel.LocalSize}");
            Check(kernel.SharedBytes <= (spec.Depth == 32 ? 35 : 28) << 10, $"{kernel.Name}: {kernel.SharedBytes} bytes of workgroup memory");
            Check(kernel.PushBytes is > 0 and <= 128 && kernel.Bindings == 3,
                $"{kernel.Name}: {kernel.Bindings} bindings, {kernel.PushBytes} push-constant bytes");
            Check(kernel.Writes == 1UL << (kernel.Bindings - 1), $"{kernel.Name}: writes {kernel.Writes:X}");
        }

        // The term lanes of a float32 weight: the KHR lane refuses it (its matrices take W only as stored); the
        // cooperative_matrix2 lane (W staged as its words, its terms made in registers) at invocations a device may report,
        // each depth, an expert's rows too.
        var terms = new List<SpirvKernel>();
        if (VulkanTypePlan.Of(Idrak.Abstraction.Types.F32.Type.Description).Plan is { } floats && VulkanKernels.TermFormOf(floats) is { } form)
        {
            Check(form.WTerms == 3, $"float32: {form.WTerms} terms of W");
            Check(Throws<ArgumentOutOfRangeException>(() => VulkanKernels.PromptTerms(new TermSpec(form, new VulkanKernels.CoopShape(16, 16, 16), 128, 32))),
                "the KHR term lane takes no float32 weight");
            foreach (int threads in new[] { 64, 128, 256 })
            {
                foreach (int depth in VulkanKernels.CoopDepths)
                {
                    foreach (bool grouped in new[] { false, true })
                    {
                        var spec = new Coop2TermSpec(form, threads, depth, grouped);
                        var kernel = VulkanKernels.PromptTerms2(spec);
                        Check(kernel.Name == spec.Name && kernel.LocalSize == threads && kernel.Bindings == (grouped ? 4 : 3) && kernel.PushBytes is > 0 and <= 128
                            && kernel.Writes == 1UL << 2, $"{kernel.Name}: local size {kernel.LocalSize}, {kernel.Bindings} bindings, {kernel.PushBytes} push-constant bytes, writes {kernel.Writes:X}");
                        terms.Add(kernel);
                    }
                }
            }
        }

        // The float32 cache's prompt attention on cooperative_matrix2 (the cache's words as stored, its terms in registers),
        // each head-size class.
        foreach (int dim in VulkanKernels.FloatCoopDims)
        {
            foreach (int threads in new[] { 64, 128, 256 })
            {
                var kernel = VulkanKernels.FloatCoop(dim, threads);
                Check(kernel.LocalSize == threads && kernel.Bindings == 5 && kernel.PushBytes is > 0 and <= 128 && kernel.Writes == 1UL << 4 && kernel.SharedBytes <= 24 << 10,
                    $"{kernel.Name}: local size {kernel.LocalSize}, {kernel.Bindings} bindings, {kernel.PushBytes} push-constant bytes, writes {kernel.Writes:X}, {kernel.SharedBytes} bytes of workgroup memory");
                terms.Add(kernel);
            }
        }

        // The float32 product's few-rows lane: every width, columns, loads, layout of b and load width.
        foreach (int width in new[] { 64, 128, 256, 512, 1024 })
        {
            foreach (int columns in VulkanKernels.MatRowsColumns)
            {
                foreach (bool transB in new[] { false, true })
                {
                    foreach (bool vector in new[] { false, true })
                    {
                        foreach (int loads in VulkanKernels.MatRowsLoads)
                        {
                            var kernel = VulkanKernels.MatMulRows(width, columns, loads, transB, vector);
                            Check(kernel.LocalSize == width && kernel.Bindings == 3 && kernel.PushBytes == 28 && kernel.Writes == 1UL << 2
                                && kernel.SharedBytes == VulkanKernels.MatRowsShared(width, columns, loads, transB),
                                $"{kernel.Name} at {width}: local size {kernel.LocalSize}, {kernel.Bindings} bindings, {kernel.PushBytes} push-constant bytes, writes {kernel.Writes:X}, {kernel.SharedBytes} bytes of workgroup memory");
                            terms.Add(kernel);
                        }
                    }
                }
            }
        }

        // The float32 product's cooperative_matrix2 lane staged ahead, at invocations a device may report, each tile and layout
        // of b, and its x-terms pass.
        foreach (int threads in new[] { 64, 128, 256 })
        {
            foreach (var (rows, depth) in VulkanKernels.Coop2StagedTiles)
            {
                foreach (bool transB in new[] { false, true })
                {
                    var kernel = VulkanKernels.Coop2Staged(threads, rows, depth, transB);
                    Check(kernel.LocalSize == threads && kernel.Bindings == 3 && kernel.PushBytes == 20 && kernel.Writes == 1UL << 2
                        && kernel.SharedBytes == VulkanKernels.Coop2StagedSharedBytes(rows, depth),
                        $"{kernel.Name}: local size {kernel.LocalSize}, {kernel.Bindings} bindings, {kernel.PushBytes} push-constant bytes, writes {kernel.Writes:X}, {kernel.SharedBytes} bytes of workgroup memory");
                    terms.Add(kernel);
                }
            }
        }

        var floatTerms = VulkanKernels.Coop2XTerms(256);
        Check(floatTerms.Bindings == 2 && floatTerms.PushBytes == 12 && floatTerms.Writes == 0b10UL, $"{floatTerms.Name}: {floatTerms.Bindings} bindings, {floatTerms.PushBytes} push-constant bytes, writes {floatTerms.Writes:X}");
        Check(Throws<ArgumentOutOfRangeException>(() => VulkanKernels.Coop2Staged(128, 48, 16, false)) && Throws<ArgumentOutOfRangeException>(() => VulkanKernels.Coop2Staged(128, 64, 24, false)),
            "the staged cooperative_matrix2 lane takes its tiles' rows and steps of whole blocks alone");
        terms.Add(floatTerms);

        // The KHR term lane staged ahead of float16 and bfloat16 codes, in shapes the kernels tile, and its x-terms pass.
        foreach (var type in new Idrak.Abstraction.IElementType[] { Idrak.Abstraction.Types.F16.Type, Idrak.Abstraction.Types.BF16.Type })
        {
            Check(VulkanTypePlan.Of(type.Description).Plan is { } plan && VulkanKernels.TermFormOf(plan) is { WTerms: 1 }, $"{type.Name}: no KHR term form");
            var half = VulkanKernels.TermFormOf(VulkanTypePlan.Of(type.Description).Plan!)!.Value;
            foreach (var shape in new[] { new VulkanKernels.CoopShape(16, 16, 16), new VulkanKernels.CoopShape(16, 8, 16), new VulkanKernels.CoopShape(16, 16, 32) })
            {
                foreach (var (rows, columns, depth) in VulkanKernels.TermsStagedTiles)
                {
                    Check(VulkanKernels.TermsStagedShapeTiles(shape, rows, columns), $"{shape} does not tile {rows} x {columns}");
                    var kernel = VulkanKernels.PromptTermsStaged(new TermSpec(half, shape, 128, depth), rows, columns);
                    int bindings = half.Half ? 4 : 3;
                    Check(kernel.LocalSize == 128 && kernel.Bindings == bindings && kernel.PushBytes == 16 && kernel.Writes == 1UL << (bindings - 1)
                        && kernel.SharedBytes == VulkanKernels.TermsStagedSharedBytes(half, rows, columns, depth),
                        $"{kernel.Name}: local size {kernel.LocalSize}, {kernel.Bindings} bindings, {kernel.PushBytes} push-constant bytes, writes {kernel.Writes:X}, {kernel.SharedBytes} bytes of workgroup memory");
                    terms.Add(kernel);
                }
            }

            var pass = VulkanKernels.PromptXTerms(half, 256);
            Check(pass.Bindings == (half.Half ? 3 : 2) && pass.PushBytes == 12 && pass.Writes == (half.Half ? 0b110UL : 0b10UL),
                $"{pass.Name}: {pass.Bindings} bindings, {pass.PushBytes} push-constant bytes, writes {pass.Writes:X}");
            Check(Throws<ArgumentOutOfRangeException>(() => VulkanKernels.PromptTermsStaged(new TermSpec(half, new VulkanKernels.CoopShape(16, 16, 16), 128, 16), 64, 64))
                && Throws<ArgumentOutOfRangeException>(() => VulkanKernels.PromptTermsStaged(new TermSpec(half, new VulkanKernels.CoopShape(16, 16, 16), 128, 128), 64, 64))
                && Throws<ArgumentOutOfRangeException>(() => VulkanKernels.PromptTermsStaged(new TermSpec(half, new VulkanKernels.CoopShape(32, 16, 16), 128, 32), 32, 64)),
                "the staged term lane takes steps of 32 or 64 values alone, and tiles its shape divides");
            terms.Add(pass);
        }

        Check(terms.Count > 0, "no float32 term form");
        ValidateWithSpirvVal([.. kernels.Select(e => (e.Kernel, $"{e.Kernel.Name}.spv")), .. terms.Select(t => (t, $"{t.Name}.spv"))]);
    }

    internal static void SpirvKernelsValidate(Device device)
    {
        // Every width a device may be given: powers of two from MinWidth to MaxWidth.
        var widths = Enumerable.Range(0, 16).Select(i => 1 << i).Where(w => w >= VulkanKernels.MinWidth && w <= VulkanKernels.MaxWidth).ToArray();
        // The sampler's slices hold at least their least room's distinct scores at every width (top-k up to it takes each
        // slice to its full depth; a top-k past the depth takes the pre-filter, in less room than it).
        foreach (int w in widths)
        {
            Check(VulkanKernels.SliceDepth(w) >= VulkanKernels.MinSliceCandidates, $"the sampler's slice depth at width {w}: {VulkanKernels.SliceDepth(w)}");
        }

        var kernels = CatalogKernels(widths);
        Check(kernels.Count > 40 * widths.Length, $"only {kernels.Count} kernels");
        foreach (var (width, kernel, _) in kernels)
        {
            Check(kernel.SharedBytes <= VulkanKernels.SharedBytesBound(width),
                $"{kernel.Name} at width {width}: {kernel.SharedBytes} bytes of workgroup memory, over the bound {VulkanKernels.SharedBytesBound(width)}");
            Check(kernel.Words.Length > 5 && kernel.Words[0] == 0x07230203 && kernel.Words[1] == SpirvModule.Version, $"{kernel.Name}: bad header");
            Check(kernel.PushBytes is >= 0 and <= 128 && kernel.PushBytes % 4 == 0, $"{kernel.Name}: {kernel.PushBytes} push-constant bytes");
            Check(kernel.Bindings == kernel.BindingNames.Length && kernel.Bindings > 0, $"{kernel.Name}: {kernel.Bindings} bindings");
            Check(kernel.LocalSize > 0 && kernel.LocalSize <= width, $"{kernel.Name}: local size {kernel.LocalSize} at width {width}");
        }

        // SignedZeroInfNanPreserve added once (capability 4466, execution mode 4461 for 32-bit floats), and not twice.
        foreach (var (_, kernel, _) in kernels.Where((_, i) => i % 97 == 0))
        {
            var preserved = SpirvModule.WithInfNanPreserved(kernel.Words);
            Check(CountInstructions(preserved, 17, 4466) == 1 && CountInstructions(preserved, 16) == CountInstructions(kernel.Words, 16) + 1
                && CountInstructions(preserved, 10) == CountInstructions(kernel.Words, 10) + 1 && preserved.Length == kernel.Words.Length + 2 + 4 + 7,
                $"{kernel.Name}: SignedZeroInfNanPreserve declared {CountInstructions(preserved, 17, 4466)} times");
            Check(ReferenceEquals(SpirvModule.WithInfNanPreserved(preserved), preserved), $"{kernel.Name}: SignedZeroInfNanPreserve added twice");
            Check(kernel.InfNanWords is { } made && made.SequenceEqual(preserved), $"{kernel.Name}: the builder's SignedZeroInfNanPreserve form differs from the module with it added");
        }

        // Same words on a second build (deterministic generation).
        Check(VulkanKernels.Unary(Idrak.Abstraction.Devices.UnaryOp.Gelu).Words.SequenceEqual(
            VulkanKernels.Building(VulkanKernels.MaxWidth, 0, VulkanKernels.UnaryKernels[(int)Idrak.Abstraction.Devices.UnaryOp.Gelu].Build).Words), "a second build");

        // Every row kernel's push layout describes its column part (KernelBuilder.PushRowLength: a measurement's parts of
        // each row's columns, VulkanBackend.MeasureRows), the wide and narrow twins alike; the rope's rotated half a share.
        var twins = new List<(VulkanKernelSpec Wide, VulkanKernelSpec Narrow)>();
        for (int place = 0; place < VulkanKernels.RowKernelsWide.Length; place++)
        {
            twins.Add(VulkanKernels.Row(place));
        }

        twins.Add((VulkanKernels.RmsNormRopeKernel, VulkanKernels.RmsNormRopeNarrowKernel));
        twins.Add((VulkanKernels.RmsNormRopePairKernel, VulkanKernels.RmsNormRopePairNarrowKernel));
        twins.Add((VulkanKernels.LayerNormBackwardKernels[0], VulkanKernels.LayerNormBackwardKernels[1]));
        foreach (var (wideSpec, narrowSpec) in twins)
        {
            var (wide, narrow) = (wideSpec.Built(VulkanKernels.MaxWidth, 0), narrowSpec.Built(VulkanKernels.MaxWidth, 0));
            Check(wide.RowLengthWord >= 0 && wide.RowLengthWord == narrow.RowLengthWord && wide.RowShareWords == narrow.RowShareWords
                  && wide.PushNames[wide.RowLengthWord].EndsWith(":int", StringComparison.Ordinal),
                $"{wide.Name}: its row length declared for column parts (word {wide.RowLengthWord}, its narrow twin's {narrow.RowLengthWord})");
            bool rope = wide.Name.StartsWith("rms_norm_rope", StringComparison.Ordinal);
            Check(rope ? wide.RowShareWords != 0 && wide.PushNames[System.Numerics.BitOperations.TrailingZeroCount(wide.RowShareWords)] == "half:int" : wide.RowShareWords == 0,
                $"{wide.Name}: {(rope ? "its rotated half a share of the row" : "no share of the row")} ({wide.RowShareWords})");
        }

        ValidateWithSpirvVal(kernels.Select(e => (e.Kernel, $"{e.Kernel.Name}_w{e.Width}{(e.Butterfly > 0 ? $"_b{e.Butterfly}" : "")}.spv")).ToList());
    }

    // Every catalog kernel at every width: each with its reductions through workgroup memory alone and finished by subgroup
    // butterflies (a small subgroup's and a common one's), the float16 key/value cache's kernels and the stored rows' cache
    // kernels (bfloat16 rows, int8 rows: their writes, spans and decoding), each form likewise.
    internal static List<(int Width, SpirvKernel Kernel, int Butterfly)> CatalogKernels(int[] widths)
    {
        var kernels = VulkanKernels.All.SelectMany(spec => widths.SelectMany(w => new[] { 0, 8, 32 }
            .Select(butterfly => (Width: w, Kernel: spec.Built(w, butterfly), Butterfly: butterfly)))).ToList();
        kernels.AddRange(Enumerable.Range(0, VulkanKernels.HalfForms).SelectMany(form => widths.SelectMany(w => new[] { 0, 8, 32 }
            .Select(butterfly => (Width: w, Kernel: VulkanKernels.Half((VulkanKernels.HalfForm)form, w, butterfly), Butterfly: butterfly)))));
        kernels.AddRange(Enumerable.Range(0, VulkanKernels.StoredForms).SelectMany(form => widths.SelectMany(w => new[] { 0, 8, 32 }
            .Select(butterfly => (Width: w, Kernel: VulkanKernels.Stored((VulkanKernels.StoredForm)form, w, butterfly), Butterfly: butterfly)))));
        return kernels;
    }

    // Where a driver may round a kernel its own way, every catalog kernel decides (NoContraction, 42): every fma
    // (GLSL.std.450's Fma: OpExtInst 12, instruction 50) and every float division (OpFDiv, 136) decorated; every sum or
    // difference (OpFAdd 129, OpFSub 131) fed an undecorated product (OpFMul 133) directly decorated; and in every row
    // kernel (one that pushes its row length: SpirvKernel.RowLengthWord) every float operation (those, OpFRem 140 and OpFMod
    // 141). Integer arithmetic (OpIAdd 128, OpIMul 132) never. A driver compiles each kernel apart and may fuse, split or
    // reorder an undecorated one in one kernel and not in another, so a row would round differently at another width or
    // through another path.
    internal static void SpirvKernelsRoundTheirOwn(Device device)
    {
        if (!FirstRun(nameof(SpirvKernelsRoundTheirOwn)))
        {
            return;
        }

        _ = device;
        var widths = Enumerable.Range(0, 16).Select(i => 1 << i).Where(w => w >= VulkanKernels.MinWidth && w <= VulkanKernels.MaxWidth).ToArray();
        var kernels = CatalogKernels(widths);
        uint[] floats = [129, 131, 133, 136, 140, 141];
        long fmas = 0, divisions = 0, fed = 0, rowOperations = 0, integers = 0, misses = 0;
        int rowKernels = 0;
        var missed = new List<string>();
        foreach (var (width, kernel, butterfly) in kernels)
        {
            var words = kernel.Words;
            var decorated = new HashSet<uint>();
            var products = new HashSet<uint>();
            for (int i = 5; i < words.Length; i += (int)Math.Max(1, words[i] >> 16))
            {
                uint opcode = words[i] & 0xFFFF, length = words[i] >> 16;
                if (opcode == 71 && length >= 3 && words[i + 2] == 42)
                {
                    decorated.Add(words[i + 1]);
                }
                else if (opcode == 133 && length >= 5)
                {
                    products.Add(words[i + 2]);
                }
            }

            bool row = kernel.RowLengthWord >= 0;
            rowKernels += row ? 1 : 0;
            for (int i = 5; i < words.Length; i += (int)Math.Max(1, words[i] >> 16))
            {
                uint opcode = words[i] & 0xFFFF, length = words[i] >> 16;
                if (length < 3)
                {
                    continue;
                }

                uint result = words[i + 2];
                bool rounded = decorated.Contains(result);
                string? broken = null;
                if (opcode == 12 && length >= 5 && words[i + 4] == 50)
                {
                    fmas++;
                    broken = rounded ? null : "an fma";
                }
                else if (opcode == 136)
                {
                    divisions++;
                    broken = rounded ? null : "a division";
                }
                else if (opcode is 129 or 131 && length >= 5 && words.AsSpan(i + 3, 2).ToArray().Any(o => products.Contains(o) && !decorated.Contains(o)))
                {
                    fed++;
                    broken = rounded ? null : "a sum fed a product";
                }
                else if (opcode is 128 or 132)
                {
                    integers++;
                    broken = rounded ? "integer arithmetic decorated" : null;
                }

                if (row && floats.Contains(opcode))
                {
                    rowOperations++;
                    broken ??= rounded ? null : $"a row kernel's float operation (opcode {opcode})";
                }

                if (broken is not null)
                {
                    misses++;
                    if (missed.Count < 10)
                    {
                        missed.Add($"{kernel.Name} at width {width}{(butterfly > 0 ? $", butterfly {butterfly}" : "")}: %{result}, {broken}");
                    }
                }
            }
        }

        Check(misses == 0, $"{misses} float operations left to the driver: {string.Join("; ", missed)}");
        Check(fmas > 100 && divisions > 100 && fed > 0 && rowKernels > 10 && rowOperations > 1_000 && integers > 1_000,
            $"the walk read {fmas} fma, {divisions} divisions, {fed} sums fed a product, {rowOperations} float operations of {rowKernels} row kernels and {integers} integer ones over {kernels.Count} kernels");
        Console.WriteLine($"    {kernels.Count} kernels: {fmas} fma, {divisions} divisions, {fed} sums fed a product and {rowOperations} float operations of {rowKernels} row kernels rounded as written; {integers} integer operations left as they are");
    }

    // Runs spirv-val --target-env vulkan1.1 on every kernel, and vulkan1.2 on it with SignedZeroInfNanPreserve (skipped
    // when it is not installed).
    internal static void ValidateWithSpirvVal(List<(SpirvKernel Kernel, string File)> kernels)
    {
        if (SpirvValidator() is not { } validator)
        {
            Console.WriteLine("    (spirv-val not found on PATH: validation skipped)");
            return;
        }

        string folder = Path.Combine(Path.GetTempPath(), $"idrak-spirv-{Environment.ProcessId}");
        Directory.CreateDirectory(folder);
        try
        {
            var failures = new List<string>();
            int memoryModel = 0;
            Parallel.ForEach(kernels, entry =>
            {
                string file = Path.Combine(folder, entry.File);
                var (passed, output) = Validate(file, entry.Kernel.Words);
                if (!passed && output.Contains("VulkanMemoryModel capability must also be declared", StringComparison.Ordinal))
                {
                    // Newer validators require the Vulkan memory model with cooperative matrices (and stop there); the
                    // kernels declare the GLSL450 model, which drivers accept. The rest of the module is validated with
                    // the Vulkan memory model declared instead.
                    (passed, output) = Validate(file, WithVulkanMemoryModel(entry.Kernel.Words));
                    Interlocked.Increment(ref memoryModel);
                }

                // As a device that keeps ±∞ and NaN builds it (SignedZeroInfNanPreserve: core in Vulkan 1.2).
                if (passed)
                {
                    var preserved = SpirvModule.WithInfNanPreserved(entry.Kernel.Words);
                    (passed, output) = Validate(file, preserved, "vulkan1.2");
                    if (!passed && output.Contains("VulkanMemoryModel capability must also be declared", StringComparison.Ordinal))
                    {
                        (passed, output) = Validate(file, WithVulkanMemoryModel(preserved), "vulkan1.2");
                    }

                    output = passed ? output : $"with SignedZeroInfNanPreserve: {output}";
                }

                if (!passed)
                {
                    lock (failures)
                    {
                        failures.Add($"{entry.File}: {output.Trim()}");
                    }
                }
            });
            if (memoryModel > 0)
            {
                Console.WriteLine($"    ({validator} requires the Vulkan memory model with cooperative matrices: {memoryModel} kernels validated with it declared)");
            }

            Check(failures.Count == 0, $"spirv-val rejected {failures.Count} kernel(s):\n{string.Join("\n", failures)}");
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // Runs the validator on one module: whether it passed, and what it said.
    internal static (bool Passed, string Output) Validate(string file, uint[] words, string target = "vulkan1.1")
    {
        WriteSpirv(file, words);
        var start = new ProcessStartInfo(SpirvValidator()!, ["--target-env", target, file]) { RedirectStandardError = true, RedirectStandardOutput = true };
        using var process = Process.Start(start)!;
        string output = process.StandardError.ReadToEnd() + process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        return (process.ExitCode == 0, output);
    }

    // The module with the Vulkan memory model declared (capability VulkanMemoryModel, SPV_KHR_vulkan_memory_model,
    // OpMemoryModel Logical Vulkan) in place of GLSL450.
    internal static uint[] WithVulkanMemoryModel(uint[] words)
    {
        var result = new List<uint>(words[..5]) { 2u << 16 | 17, 5345 };       // OpCapability VulkanMemoryModel
        bool extended = false;
        for (int i = 5; i < words.Length;)
        {
            int length = (int)Math.Max(1, words[i] >> 16);
            uint opcode = words[i] & 0xFFFF;
            if (!extended && opcode is 10 or 11 or 14)                          // the first OpExtension, OpExtInstImport or OpMemoryModel
            {
                var name = System.Text.Encoding.ASCII.GetBytes("SPV_KHR_vulkan_memory_model\0\0\0\0\0");
                int count = (27 + 4) / 4;                                       // the name and its terminating zero, in words
                result.Add((uint)(count + 1) << 16 | 10);
                for (int w = 0; w < count; w++)
                {
                    result.Add(BitConverter.ToUInt32(name, 4 * w));
                }

                extended = true;
            }

            var instruction = words[i..(i + length)];
            if (opcode == 14)
            {
                instruction[2] = 3;                                             // Vulkan
            }

            result.AddRange(instruction);
            i += length;
        }

        return [.. result];
    }

    /// <summary>Writes every Vulkan kernel (the cooperative-matrix product in one shape, the float16 cache's at the widest width) to folder/name.spv, and their contracts (bindings, push constants) to kernels.txt.</summary>
    public static int DumpSpirv(string folder)
    {
        Directory.CreateDirectory(folder);
        var lines = new List<string>();
        foreach (var spec in VulkanKernels.All.OrderBy(spec => spec.Name, StringComparer.Ordinal))
        {
            var kernel = spec.Built(VulkanKernels.MaxWidth, 0);
            WriteSpirv(Path.Combine(folder, spec.Name + ".spv"), kernel.Words);
            lines.Add(kernel.ToString());
        }

        // The float32 product on cooperative_matrix2 at 64 invocations (devices build it at the invocations they report).
        var coop = VulkanKernels.Coop(new VulkanKernels.CoopSpec(64));
        WriteSpirv(Path.Combine(folder, coop.Name + ".spv"), coop.Words);
        lines.Add(coop.ToString());

        // The float16 key/value cache's kernels, each form at the widest width, and its cooperative lane in the common
        // 16 × 16 × 16 shape at each head-size class, the float32 cache's cooperative_matrix2 prompt lane at 64
        // invocations, and the float16 cache's cooperative_matrix2 lane at 128.
        for (int form = 0; form < VulkanKernels.HalfForms; form++)
        {
            var half = VulkanKernels.Half((VulkanKernels.HalfForm)form, VulkanKernels.MaxWidth);
            WriteSpirv(Path.Combine(folder, half.Name + ".spv"), half.Words);
            lines.Add(half.ToString());
        }

        foreach (int dim in VulkanKernels.HalfCoopDims)
        {
            var half = VulkanKernels.HalfCoop(new VulkanKernels.CoopShape(16, 16, 16), dim, 128);
            WriteSpirv(Path.Combine(folder, half.Name + ".spv"), half.Words);
            lines.Add(half.ToString());
        }

        foreach (int dim in VulkanKernels.FloatCoopDims)
        {
            var half = VulkanKernels.FloatCoop(dim, 64);
            WriteSpirv(Path.Combine(folder, half.Name + ".spv"), half.Words);
            lines.Add(half.ToString());
        }

        foreach (int dim in VulkanKernels.HalfCoopDims)
        {
            var half = VulkanKernels.HalfCoop2(dim, 128);
            WriteSpirv(Path.Combine(folder, half.Name + ".spv"), half.Words);
            lines.Add(half.ToString());
        }

        File.WriteAllLines(Path.Combine(folder, "kernels.txt"), lines);
        Console.WriteLine($"Wrote {lines.Count} SPIR-V kernels to {folder}");
        return 0;
    }

    internal static void WriteSpirv(string path, uint[] words)
    {
        var bytes = new byte[words.Length * 4];
        Buffer.BlockCopy(words, 0, bytes, 0, bytes.Length);              // little-endian words, as spirv-val reads them
        File.WriteAllBytes(path, bytes);
    }

    internal static string? FindOnPath(string tool) =>
        (Environment.GetEnvironmentVariable("PATH") ?? "").Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries)
        .SelectMany(d => new[] { Path.Combine(d, tool), Path.Combine(d, tool + ".exe") })
        .FirstOrDefault(File.Exists);
}
