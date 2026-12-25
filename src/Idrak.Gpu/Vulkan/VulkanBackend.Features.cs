// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using static Idrak.Gpu.Vulkan.VulkanDriver;

namespace Idrak.Gpu.Vulkan;

/// <summary>
/// The optional device features the kernels may use, one bit each (an IDRAK_VULKAN_HIDE name each:
/// <see cref="VulkanHide.Names"/>). A bit is set where the device reports the feature at the Vulkan version the backend
/// runs as (core there, or its extension listed); a kernel that needs a feature is generated only where its bit is set,
/// and the path without it stays.
/// </summary>
[Flags]
internal enum VulkanFeatures : ulong
{
    /// <summary>None.</summary>
    None = 0,

    /// <summary>8-bit integers in storage buffers (storageBuffer8BitAccess: Vulkan 1.2, or VK_KHR_8bit_storage).</summary>
    Storage8 = 1 << 0,

    /// <summary>16-bit values in storage buffers (storageBuffer16BitAccess: Vulkan 1.1).</summary>
    Storage16 = 1 << 1,

    /// <summary>8-bit integer arithmetic (shaderInt8: Vulkan 1.2, or VK_KHR_shader_float16_int8).</summary>
    Int8 = 1 << 2,

    /// <summary>16-bit integer arithmetic (shaderInt16).</summary>
    Int16 = 1 << 3,

    /// <summary>64-bit integer arithmetic (shaderInt64).</summary>
    Int64 = 1 << 4,

    /// <summary>16-bit float arithmetic (shaderFloat16: Vulkan 1.2, or VK_KHR_shader_float16_int8).</summary>
    Float16 = 1 << 5,

    /// <summary>64-bit float arithmetic (shaderFloat64).</summary>
    Float64 = 1 << 6,

    /// <summary>Integer dot products (shaderIntegerDotProduct: Vulkan 1.3, or VK_KHR_shader_integer_dot_product).</summary>
    Dot = 1 << 7,

    /// <summary>The bfloat16 type in shaders (VK_KHR_shader_bfloat16's shaderBFloat16Type).</summary>
    BFloat16 = 1 << 8,

    /// <summary>The e4m3 and e5m2 types in shaders (VK_EXT_shader_float8's shaderFloat8).</summary>
    Float8 = 1 << 9,

    /// <summary>KHR cooperative matrices of float16 operands (a reported shape).</summary>
    CoopF16 = 1 << 10,

    /// <summary>KHR cooperative matrices of 8-bit integer operands (a reported shape; Int8 too).</summary>
    CoopS8 = 1 << 11,

    /// <summary>KHR cooperative matrices of bfloat16 operands (a reported shape and shaderBFloat16CooperativeMatrix).</summary>
    CoopBF16 = 1 << 12,

    /// <summary>KHR cooperative matrices of e4m3 or e5m2 operands (a reported shape and shaderFloat8CooperativeMatrix).</summary>
    CoopFp8 = 1 << 13,

    /// <summary>NV cooperative_matrix2: workgroup scope, flexible shapes, reductions, conversions, per-element operations.</summary>
    Coop2 = 1 << 14,

    /// <summary>Subgroup operations in compute (basic and shuffle): reductions finish in subgroups.</summary>
    Subgroups = 1 << 15,

    /// <summary>Subgroup size control (Vulkan 1.3, or VK_EXT_subgroup_size_control) for compute.</summary>
    SizeControl = 1 << 16,

    /// <summary>Round-to-nearest-even as a 16-bit float mode (shaderRoundingModeRTEFloat16: float controls).</summary>
    Rte16 = 1 << 17,

    /// <summary>Signed zeros, infinities and NaNs kept for 32-bit floats (shaderSignedZeroInfNanPreserveFloat32).</summary>
    InfNan = 1 << 18,

    /// <summary>Timestamps on the compute queue (its timestampValidBits).</summary>
    Timestamps = 1 << 19,

    /// <summary>Pushed descriptors (VK_KHR_push_descriptor).</summary>
    Push = 1 << 20,

    /// <summary>Recorded graphs (secondary command buffers: every device has them; a name to turn them off).</summary>
    Graphs = 1 << 21,

    /// <summary>Workgroup memory with an explicit layout (VK_KHR_workgroup_memory_explicit_layout).</summary>
    Layout = 1 << 22,

    /// <summary>
    /// The Vulkan memory model at device scope (vulkanMemoryModel and vulkanMemoryModelDeviceScope: Vulkan 1.2, or
    /// VK_KHR_vulkan_memory_model): workgroups of one dispatch ordering their storage-buffer accesses with each other.
    /// </summary>
    MemoryModel = 1 << 23,

    /// <summary>
    /// Decoding attention's block lane (VulkanBackend.Blocks.cs: the row's last workgroup merging its blocks), taken with
    /// <see cref="MemoryModel"/> (every device has it; a name to turn it off).
    /// </summary>
    AttentionBlocks = 1 << 24,

    /// <summary>
    /// The float32 product's few-rows lane (VulkanKernels.MatRows.cs: the workgroup staging b for a few rows' chains), a
    /// measured candidate of the product's (every device has it; a name to turn it off).
    /// </summary>
    FloatRows = 1 << 25,

    /// <summary>
    /// The KHR term lane staged ahead (VulkanKernels.TermsStaged.cs: x's terms made once a product, each step's loads in
    /// flight while the matrices run over the one before), a measured prompt lane beside the term lane, taken with its
    /// matrices' kind (every device has it; a name to turn it off).
    /// </summary>
    StagedTerms = 1 << 26,

    /// <summary>
    /// Batches submitted in parts as a pass is recorded (VulkanBackend.Dispatch.cs: a batch recorded for a measured time goes to
    /// the device while the rest is recorded): every device has it; a name to keep a pass in one batch.
    /// </summary>
    SubmitParts = 1 << 27,

    /// <summary>
    /// The float32 product's cooperative_matrix2 lane staged ahead (VulkanKernels.Coop2Staged.cs: x's terms made once a
    /// product, each step's loads in flight while the matrices run over the one before), a measured candidate beside that
    /// lane, taken with cooperative_matrix2 and bfloat16 matrices (every device has it; a name to turn it off).
    /// </summary>
    Coop2Staged = 1 << 28,

    /// <summary>
    /// The prompt products' cooperative_matrix2 float16 lane (VulkanKernels.Coop2Half.cs: B the codes' int8s as float16s, made
    /// in registers; x as float16 terms; the block's factors once a pattern block), a measured candidate beside the int8 lanes,
    /// taken with cooperative_matrix2 and float16 (every device has it; a name to turn it off).
    /// </summary>
    Coop2Half = 1 << 29,

    /// <summary>
    /// The prompt products' cooperative_matrix2 lanes staged ahead (VulkanKernels.Coop2Piped.cs: the int8 and float16 lanes'
    /// bits, each step's loads in flight while the matrices run over the step before), measured candidates beside the lanes
    /// they stage (every device has them; a name to turn them off).
    /// </summary>
    Coop2Piped = 1 << 30,

    /// <summary>
    /// The prompt products' cooperative_matrix2 int8 lanes over codes that are their own int8s as stored (VulkanReader.CodeBytes:
    /// the lanes' own kernels, staged ahead or not, W's codes read as int8s by the per-element read as for any other int8
    /// reading), measured candidates beside the int8-matrix lane and the float16 lanes, taken with cooperative_matrix2 (every
    /// device has them; a name to turn them off).
    /// </summary>
    Coop2Bytes = 1u << 31,

    /// <summary>
    /// The prompt products' cooperative_matrix2 int8 lanes staged ahead by 16-byte loads (VulkanKernels.Coop2Piped.cs,
    /// <see cref="Coop2Spec.Quads"/>: the staged int8 lanes' bits; x's digits and W's words read 16 bytes at a time where they
    /// start on 16 bytes), measured candidates beside the lanes they stage, taken with them (every device has them; a name to
    /// turn them off).
    /// </summary>
    Coop2Quads = 1UL << 32,

    /// <summary>
    /// The float16 cache's heads' pass by a team of a subgroup's lanes a head (VulkanKernels.NormRopeHeadsTeams' float16
    /// form, VulkanBackend.Fused.cs), measured candidates beside its workgroup a head, taken with subgroup shuffles (every
    /// device has them; a name to turn them off).
    /// </summary>
    HalfHeads = 1UL << 33,

    /// <summary>
    /// The decoding step's residual and norm pass (the rows lane's addNorm variant, VulkanKernels.DescribedRows) with its
    /// last workgroup's row held in registers (one round of loads) and reduced through subgroups where reported: the same
    /// bits (every device has it; a name to turn it off: its row read twice, reduced through workgroup memory).
    /// </summary>
    AddNormHeld = 1UL << 34,

    /// <summary>
    /// The covering form of the prompt products' cooperative_matrix2 int8 lanes staged ahead by 16-byte loads
    /// (VulkanKernels.Coop2Piped.cs, <see cref="Coop2Spec.Covering"/>: a pattern block that is not whole 16-byte words read by
    /// the 16-byte words that cover it, its words realigned in registers; the staged int8 lanes' bits), measured candidates
    /// beside the lanes they stage, taken with those by 16-byte loads (every device has them; a name to turn them off).
    /// </summary>
    Coop2Cover = 1UL << 35,

    /// <summary>
    /// The decoding products' rows lane in its factored form (VulkanKernels.DescribedRows, factored: each chunk's sums of the
    /// values before their factors and of x, its scales' and minimums' products applied once a chunk; its own bits, held to
    /// the float64 bound), measured candidates beside the rows lane at each place, alone and in the grouped, gated and
    /// residual-norm passes (every device has them; a name to turn them off).
    /// </summary>
    FactoredRows = 1UL << 36,

    /// <summary>
    /// The wide form of the prompt products' cooperative_matrix2 int8 lane staged ahead by 16-byte loads (VulkanKernels.Coop2Piped.cs,
    /// <see cref="Coop2Spec.ColumnTiles"/> 2: two tiles of x's rows by two of W's, x in one stage; the staged int8 lanes' bits),
    /// a measured candidate beside them where its workgroup memory and the device's reserve fit (every device has it; a name to
    /// turn it off).
    /// </summary>
    Coop2Wide = 1UL << 37,
}

/// <summary>The extensions the features' probe reads the device's listing for (each bit one name of <see cref="VulkanFeatureSet.ExtensionNames"/>).</summary>
[Flags]
internal enum VulkanExtensions : uint
{
    None = 0,
    Storage8 = 1 << 0,
    Float16Int8 = 1 << 1,
    IntegerDot = 1 << 2,
    SizeControl = 1 << 3,
    FloatControls = 1 << 4,
    Cooperative = 1 << 5,
    Cooperative2 = 1 << 6,
    BFloat16 = 1 << 7,
    Float8 = 1 << 8,
    Push = 1 << 9,
    Layout = 1 << 10,
    MemoryBudget = 1 << 11,
    PciBusInfo = 1 << 12,
    MemoryModel = 1 << 13,
    PipelineExecutable = 1 << 14,
}

/// <summary>
/// What a device offers of the optional features (<see cref="VulkanFeatures"/>), as reported (read once when the devices
/// are probed: <see cref="Probe"/>) or as a backend enables them (<see cref="Lower"/>: at a lower Vulkan version, less what
/// IDRAK_VULKAN_HIDE names). With them the facts the features' kernels are shaped by: the cooperative-matrix shapes of
/// every kind, the NV cooperative_matrix2 limits and flexible shapes, which integer dot products the device accelerates,
/// whole subgroups, and the compute queue's timestamps.
/// </summary>
internal sealed record VulkanFeatureSet
{
    /// <summary>The extensions' names, in <see cref="VulkanExtensions"/>' bit order.</summary>
    internal static readonly string[] ExtensionNames =
    [
        Storage8BitExtension, ShaderFloat16Int8Extension, IntegerDotProductExtension, SubgroupSizeControlExtension, FloatControlsExtension,
        CooperativeMatrixExtension, CooperativeMatrix2Extension, BFloat16Extension, Float8Extension, PushDescriptorExtension,
        WorkgroupLayoutExtension, MemoryBudgetExtension, PciBusInfoExtension, MemoryModelExtension, PipelineExecutableExtension,
    ];

    /// <summary>Every cooperative-matrix bit.</summary>
    public const VulkanFeatures Cooperative = VulkanFeatures.CoopF16 | VulkanFeatures.CoopS8 | VulkanFeatures.CoopBF16 | VulkanFeatures.CoopFp8 | VulkanFeatures.Coop2;

    /// <summary>The features usable (as reported, or as enabled).</summary>
    public VulkanFeatures Features { get; init; }

    /// <summary>The Vulkan version the features are taken at: the device's and the instance's, lowered by IDRAK_VULKAN_HIDE's api=.</summary>
    public uint ApiVersion { get; init; }

    /// <summary>The device's own Vulkan version.</summary>
    public uint DeviceApiVersion { get; init; }

    /// <summary>The instance's Vulkan version (the highest the backend asks for: 1.3).</summary>
    public uint InstanceApiVersion { get; init; }

    /// <summary>The extensions the device lists (of those the probe reads).</summary>
    public VulkanExtensions Listed { get; init; }

    /// <summary>Every KHR cooperative-matrix shape the device reports (all kinds and scopes; none without the extension).</summary>
    public VkCooperativeMatrixProperties[] Shapes { get; init; } = [];

    /// <summary>The NV cooperative_matrix2 flexible shapes (none without it).</summary>
    public VkCooperativeMatrixFlexibleDimensionsProperties[] FlexibleShapes { get; init; } = [];

    /// <summary>NV cooperative_matrix2's limits: the largest workgroup of a workgroup-scope matrix, the largest flexible dimension, the shared memory it reserves.</summary>
    public (uint MaxWorkgroup, uint MaxDimension, uint ReservedShared) Coop2Limits { get; init; }

    /// <summary>The NV cooperative_matrix2 features reported (workgroup scope, flexible dimensions, reductions, conversions, per-element operations, tensor addressing, block loads: bits 0 to 6).</summary>
    public uint Coop2Parts { get; init; }

    /// <summary>The 4×8-bit packed dot products the device accelerates: bit 0 unsigned, bit 1 signed, bit 2 mixed signedness.</summary>
    public uint DotAccelerated { get; init; }

    /// <summary>Whether sized pipelines may also require whole subgroups (computeFullSubgroups).</summary>
    public bool FullSubgroups { get; init; }

    /// <summary>The explicit layout's parts reported (bit 0 scalar block layout, bit 1 8-bit access, bit 2 16-bit access).</summary>
    public uint LayoutParts { get; init; }

    /// <summary>The compute queue's valid timestamp bits (0: none).</summary>
    public uint TimestampValidBits { get; init; }

    /// <summary>Nanoseconds a timestamp tick.</summary>
    public float TimestampPeriod { get; init; }

    /// <summary>What IDRAK_VULKAN_HIDE took away ("no dot, as Vulkan 1.1"), or null.</summary>
    public string? Lowered { get; init; }

    /// <summary>IDRAK_VULKAN_HIDE's "plain": every optional feature off, at Vulkan 1.1 (the floor every kernel must run on).</summary>
    public bool Plain { get; init; }

    /// <summary>Whether every feature of <paramref name="features"/> is here.</summary>
    public bool Has(VulkanFeatures features) => (Features & features) == features;

    /// <summary>The features' names, as IDRAK_VULKAN_HIDE takes them ("none" where there are none).</summary>
    public static string NamesOf(VulkanFeatures features)
    {
        var names = new List<string>();
        foreach (var (name, bits) in VulkanHide.Names)
        {
            if (bits != Cooperative && System.Numerics.BitOperations.PopCount((ulong)bits) == 1 && (features & bits) != 0)
            {
                names.Add(name);
            }
        }

        return names.Count == 0 ? "none" : string.Join(", ", names);
    }

    /// <summary>A Vulkan version as text: "1.3".</summary>
    public static string Dotted(uint version) => string.Create(CultureInfo.InvariantCulture, $"{version >> 22}.{(version >> 12) & 0x3FF}");

    /// <summary>
    /// The features usable at Vulkan <paramref name="api"/> with the extensions <paramref name="listed"/> (a feature core
    /// above <paramref name="api"/> needs its extension listed): the bits of <paramref name="supported"/> that are.
    /// </summary>
    internal static VulkanFeatures AvailableAt(VulkanFeatures supported, uint api, VulkanExtensions listed)
    {
        bool v12 = api >= MakeVersion(1, 2), v13 = api >= MakeVersion(1, 3);
        bool Listed(VulkanExtensions e) => (listed & e) != 0;
        var available = VulkanFeatures.Storage16 | VulkanFeatures.Int16 | VulkanFeatures.Int64 | VulkanFeatures.Float64 | VulkanFeatures.Subgroups
                        | VulkanFeatures.Timestamps | VulkanFeatures.Graphs | VulkanFeatures.AttentionBlocks | VulkanFeatures.FloatRows | VulkanFeatures.StagedTerms
                        | VulkanFeatures.SubmitParts | VulkanFeatures.Coop2Staged | VulkanFeatures.Coop2Half | VulkanFeatures.Coop2Piped | VulkanFeatures.Coop2Bytes
                        | VulkanFeatures.Coop2Quads | VulkanFeatures.HalfHeads | VulkanFeatures.AddNormHeld | VulkanFeatures.Coop2Cover | VulkanFeatures.FactoredRows | VulkanFeatures.Coop2Wide;
        available |= v12 || Listed(VulkanExtensions.Storage8) ? VulkanFeatures.Storage8 : 0;
        available |= v12 || Listed(VulkanExtensions.Float16Int8) ? VulkanFeatures.Int8 | VulkanFeatures.Float16 : 0;
        available |= v13 || Listed(VulkanExtensions.IntegerDot) ? VulkanFeatures.Dot : 0;
        available |= v13 || Listed(VulkanExtensions.SizeControl) ? VulkanFeatures.SizeControl : 0;
        available |= v12 || Listed(VulkanExtensions.FloatControls) ? VulkanFeatures.Rte16 | VulkanFeatures.InfNan : 0;
        available |= Listed(VulkanExtensions.Cooperative) ? VulkanFeatures.CoopF16 | VulkanFeatures.CoopS8 : 0;
        available |= Listed(VulkanExtensions.Cooperative) && Listed(VulkanExtensions.Cooperative2) ? VulkanFeatures.Coop2 : 0;
        available |= Listed(VulkanExtensions.BFloat16) ? VulkanFeatures.BFloat16 : 0;
        available |= Listed(VulkanExtensions.BFloat16) && Listed(VulkanExtensions.Cooperative) ? VulkanFeatures.CoopBF16 : 0;
        available |= Listed(VulkanExtensions.Float8) ? VulkanFeatures.Float8 : 0;
        available |= Listed(VulkanExtensions.Float8) && Listed(VulkanExtensions.Cooperative) ? VulkanFeatures.CoopFp8 : 0;
        available |= Listed(VulkanExtensions.Push) ? VulkanFeatures.Push : 0;
        available |= Listed(VulkanExtensions.Layout) ? VulkanFeatures.Layout : 0;
        available |= v12 || Listed(VulkanExtensions.MemoryModel) ? VulkanFeatures.MemoryModel : 0;
        return Consistent(supported & available);
    }

    // The features less those whose own needs are gone: a cooperative kind without its element type, float8 without
    // float16.
    private static VulkanFeatures Consistent(VulkanFeatures f)
    {
        if ((f & VulkanFeatures.Float16) == 0)
        {
            f &= ~(VulkanFeatures.CoopF16 | VulkanFeatures.Float8 | VulkanFeatures.CoopFp8);
        }

        if ((f & VulkanFeatures.Int8) == 0)
        {
            f &= ~VulkanFeatures.CoopS8;
        }

        if ((f & VulkanFeatures.BFloat16) == 0)
        {
            f &= ~VulkanFeatures.CoopBF16;
        }

        if ((f & VulkanFeatures.Float8) == 0)
        {
            f &= ~VulkanFeatures.CoopFp8;
        }

        return f;
    }

    /// <summary>
    /// These features as a backend enables them, lowered as <paramref name="hide"/> says (IDRAK_VULKAN_HIDE: a lower
    /// Vulkan version, plain, feature names) and less <paramref name="alsoHidden"/> (tests' own switches): so the paths a
    /// lower device or driver takes run, and are proven, on this one.
    /// </summary>
    public VulkanFeatureSet Lower(VulkanHide hide, VulkanFeatures alsoHidden = VulkanFeatures.None)
    {
        uint api = hide.Plain ? Math.Min(ApiVersion, MakeVersion(1, 1)) : hide.Api is uint lower ? Math.Min(ApiVersion, lower) : ApiVersion;
        var features = AvailableAt(Features, api, Listed) & ~hide.Hidden & ~alsoHidden;
        if (hide.Plain)
        {
            features &= VulkanFeatures.Graphs;                             // the floor: no optional feature (recorded graphs are core)
        }

        features = Consistent(features);
        return this with
        {
            Features = features,
            ApiVersion = api,
            Shapes = (features & Cooperative) != 0 ? Shapes : [],
            FlexibleShapes = (features & VulkanFeatures.Coop2) != 0 ? FlexibleShapes : [],
            DotAccelerated = (features & VulkanFeatures.Dot) != 0 ? DotAccelerated : 0,
            Lowered = hide.Said,
            Plain = hide.Plain,
        };
    }

    /// <summary>One line for the kernel paths and listings: the version, the SPIR-V the modules declare, the features and what IDRAK_VULKAN_HIDE took.</summary>
    public string Describe() =>
        string.Create(CultureInfo.InvariantCulture, $"Vulkan {Dotted(ApiVersion)} (the device's {Dotted(DeviceApiVersion)}, the instance's {Dotted(InstanceApiVersion)}), SPIR-V {SpirvModule.Version >> 16}.{(SpirvModule.Version >> 8) & 0xFF}; features: {NamesOf(Features)}")
        + (DotAccelerated != 0 ? "; 4x8-bit packed dot accelerated: " + string.Join(", ", new[] { (2u, "signed"), (1u, "unsigned"), (4u, "mixed") }
            .Where(a => (DotAccelerated & a.Item1) != 0).Select(a => a.Item2)) : "")
        + (Lowered is { } lowered ? $" ({VulkanHide.Variable}: {lowered})" : "");

    /// <summary>
    /// Reads what device <paramref name="physical"/> offers (one features chain and one properties chain, every structure in
    /// them valid for the device's and the instance's versions and its extensions), its compute queue family
    /// <paramref name="family"/>'s timestamps and, with the extension, its cooperative-matrix shapes.
    /// </summary>
    public static unsafe VulkanFeatureSet Probe(IntPtr physical, in VkPhysicalDeviceProperties properties, uint instanceVersion, uint family)
    {
        var listed = ListedExtensions(physical);
        bool Listed(VulkanExtensions e) => (listed & e) != 0;
        uint api = Math.Min(properties.ApiVersion, instanceVersion);
        bool v12 = api >= MakeVersion(1, 2), v13 = api >= MakeVersion(1, 3);

        // Features.
        var storage16 = new VkPhysicalDevice16BitStorageFeatures { SType = StructurePhysicalDevice16BitStorageFeatures };
        var storage8 = new VkPhysicalDevice8BitStorageFeatures { SType = StructurePhysicalDevice8BitStorageFeatures };
        var float16 = new VkPhysicalDeviceShaderFloat16Int8Features { SType = StructurePhysicalDeviceShaderFloat16Int8Features };
        var dot = new VkPhysicalDeviceShaderIntegerDotProductFeatures { SType = StructurePhysicalDeviceShaderIntegerDotProductFeatures };
        var sizes = new VkPhysicalDeviceSubgroupSizeControlFeatures { SType = StructurePhysicalDeviceSubgroupSizeControlFeatures };
        var coop = new VkPhysicalDeviceCooperativeMatrixFeatures { SType = StructurePhysicalDeviceCooperativeMatrixFeatures };
        var coop2 = new VkPhysicalDeviceCooperativeMatrix2Features { SType = StructurePhysicalDeviceCooperativeMatrix2Features };
        var brain = new VkPhysicalDeviceShaderBFloat16Features { SType = StructurePhysicalDeviceShaderBFloat16Features };
        var float8 = new VkPhysicalDeviceShaderFloat8Features { SType = StructurePhysicalDeviceShaderFloat8Features };
        var layout = new VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeatures { SType = StructurePhysicalDeviceWorkgroupMemoryExplicitLayoutFeatures };
        var memoryModel = new VkPhysicalDeviceVulkanMemoryModelFeatures { SType = StructurePhysicalDeviceVulkanMemoryModelFeatures };
        void* chain = &storage16;
        if (v12 || Listed(VulkanExtensions.Storage8))
        {
            storage8.PNext = chain;
            chain = &storage8;
        }

        if (v12 || Listed(VulkanExtensions.Float16Int8))
        {
            float16.PNext = chain;
            chain = &float16;
        }

        if (v13 || Listed(VulkanExtensions.IntegerDot))
        {
            dot.PNext = chain;
            chain = &dot;
        }

        if (v13 || Listed(VulkanExtensions.SizeControl))
        {
            sizes.PNext = chain;
            chain = &sizes;
        }

        if (Listed(VulkanExtensions.Cooperative))
        {
            coop.PNext = chain;
            chain = &coop;
        }

        if (Listed(VulkanExtensions.Cooperative2))
        {
            coop2.PNext = chain;
            chain = &coop2;
        }

        if (Listed(VulkanExtensions.BFloat16))
        {
            brain.PNext = chain;
            chain = &brain;
        }

        if (Listed(VulkanExtensions.Float8))
        {
            float8.PNext = chain;
            chain = &float8;
        }

        if (Listed(VulkanExtensions.Layout))
        {
            layout.PNext = chain;
            chain = &layout;
        }

        if (v12 || Listed(VulkanExtensions.MemoryModel))
        {
            memoryModel.PNext = chain;
            chain = &memoryModel;
        }

        var all = new VkPhysicalDeviceFeatures2 { SType = StructurePhysicalDeviceFeatures2, PNext = chain };
        vkGetPhysicalDeviceFeatures2(physical, &all);

        // Properties.
        var dotProperties = new VkPhysicalDeviceShaderIntegerDotProductProperties { SType = StructurePhysicalDeviceShaderIntegerDotProductProperties };
        var coop2Properties = new VkPhysicalDeviceCooperativeMatrix2Properties { SType = StructurePhysicalDeviceCooperativeMatrix2Properties };
        var coopStages = new VkPhysicalDeviceCooperativeMatrixProperties { SType = StructurePhysicalDeviceCooperativeMatrixProperties };
        var floats = new VkPhysicalDeviceFloatControlsProperties { SType = StructurePhysicalDeviceFloatControlsProperties };
        var subgroup = new VkPhysicalDeviceSubgroupProperties { SType = StructurePhysicalDeviceSubgroupProperties };
        var sizeProperties = new VkPhysicalDeviceSubgroupSizeControlProperties { SType = StructurePhysicalDeviceSubgroupSizeControlProperties };
        void* properties2 = &subgroup;
        if (v13 || Listed(VulkanExtensions.IntegerDot))
        {
            dotProperties.PNext = properties2;
            properties2 = &dotProperties;
        }

        if (Listed(VulkanExtensions.Cooperative2))
        {
            coop2Properties.PNext = properties2;
            properties2 = &coop2Properties;
        }

        if (Listed(VulkanExtensions.Cooperative))
        {
            coopStages.PNext = properties2;
            properties2 = &coopStages;
        }

        if (v12 || Listed(VulkanExtensions.FloatControls))
        {
            floats.PNext = properties2;
            properties2 = &floats;
        }

        if (v13 || Listed(VulkanExtensions.SizeControl))
        {
            sizeProperties.PNext = properties2;
            properties2 = &sizeProperties;
        }

        var read = new VkPhysicalDeviceProperties2 { SType = StructurePhysicalDeviceProperties2, PNext = properties2 };
        vkGetPhysicalDeviceProperties2(physical, &read);

        bool computeSubgroups = (subgroup.SupportedStages & ShaderStageCompute) != 0;
        bool coopCompute = (coopStages.CooperativeMatrixSupportedStages & ShaderStageCompute) != 0 && coop.CooperativeMatrix != 0;
        var shapes = coopCompute ? ReportedShapes(physical) : [];
        var flexible = coopCompute && coop2.FlexibleDimensions != 0 ? FlexibleShapesOf(physical) : [];
        bool Kind(uint component) => shapes.Any(s => s.AType == component && s.BType == component);
        var f = VulkanFeatures.None;
        f |= storage16.StorageBuffer16BitAccess != 0 ? VulkanFeatures.Storage16 : 0;
        f |= storage8.StorageBuffer8BitAccess != 0 ? VulkanFeatures.Storage8 : 0;
        f |= float16.ShaderInt8 != 0 ? VulkanFeatures.Int8 : 0;
        f |= float16.ShaderFloat16 != 0 ? VulkanFeatures.Float16 : 0;
        f |= all.Features[41] != 0 ? VulkanFeatures.Int16 : 0;                          // shaderInt16
        f |= all.Features[40] != 0 ? VulkanFeatures.Int64 : 0;                          // shaderInt64
        f |= all.Features[39] != 0 ? VulkanFeatures.Float64 : 0;                        // shaderFloat64
        f |= dot.ShaderIntegerDotProduct != 0 ? VulkanFeatures.Dot : 0;
        f |= brain.ShaderBFloat16Type != 0 ? VulkanFeatures.BFloat16 : 0;
        f |= float8.ShaderFloat8 != 0 ? VulkanFeatures.Float8 : 0;
        f |= Kind(ComponentFloat16) ? VulkanFeatures.CoopF16 : 0;
        f |= Kind(ComponentSInt8) || Kind(ComponentUInt8) ? VulkanFeatures.CoopS8 : 0;
        f |= Kind(ComponentBFloat16) && brain.ShaderBFloat16CooperativeMatrix != 0 ? VulkanFeatures.CoopBF16 : 0;
        f |= (Kind(ComponentFloat8E4M3) || Kind(ComponentFloat8E5M2)) && float8.ShaderFloat8CooperativeMatrix != 0 ? VulkanFeatures.CoopFp8 : 0;
        f |= coopCompute && coop2.WorkgroupScope != 0 && coop2.FlexibleDimensions != 0 ? VulkanFeatures.Coop2 : 0;
        f |= computeSubgroups && (subgroup.SupportedOperations & (VulkanDeviceFacts.SubgroupBasic | VulkanDeviceFacts.SubgroupShuffle))
            == (VulkanDeviceFacts.SubgroupBasic | VulkanDeviceFacts.SubgroupShuffle) ? VulkanFeatures.Subgroups : 0;
        f |= sizes.SubgroupSizeControl != 0 && (sizeProperties.RequiredSubgroupSizeStages & ShaderStageCompute) != 0
             && sizeProperties.MinSubgroupSize > 0 && sizeProperties.MaxSubgroupSize >= sizeProperties.MinSubgroupSize ? VulkanFeatures.SizeControl : 0;
        f |= floats.RoundingModeRteFloat16 != 0 ? VulkanFeatures.Rte16 : 0;
        f |= floats.SignedZeroInfNanPreserveFloat32 != 0 ? VulkanFeatures.InfNan : 0;
        f |= Listed(VulkanExtensions.Push) ? VulkanFeatures.Push : 0;
        f |= VulkanFeatures.Graphs | VulkanFeatures.AttentionBlocks | VulkanFeatures.FloatRows | VulkanFeatures.StagedTerms | VulkanFeatures.SubmitParts
             | VulkanFeatures.Coop2Staged | VulkanFeatures.Coop2Half | VulkanFeatures.Coop2Piped | VulkanFeatures.Coop2Bytes | VulkanFeatures.Coop2Quads
             | VulkanFeatures.HalfHeads | VulkanFeatures.AddNormHeld | VulkanFeatures.Coop2Cover | VulkanFeatures.FactoredRows | VulkanFeatures.Coop2Wide;
        f |= layout.WorkgroupMemoryExplicitLayout != 0 ? VulkanFeatures.Layout : 0;
        f |= memoryModel.VulkanMemoryModel != 0 && memoryModel.VulkanMemoryModelDeviceScope != 0 ? VulkanFeatures.MemoryModel : 0;

        uint validBits = 0;
        uint count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, ref count, null);
        if (family < count)
        {
            var families = new VkQueueFamilyProperties[count];
            fixed (VkQueueFamilyProperties* p = families)
            {
                vkGetPhysicalDeviceQueueFamilyProperties(physical, ref count, p);
            }

            validBits = families[family].TimestampValidBits;
        }

        float period = properties.TimestampPeriod;
        f |= validBits > 0 && period > 0 ? VulkanFeatures.Timestamps : 0;
        uint accelerated = (dotProperties.Accelerated[3] != 0 ? 1u : 0) | (dotProperties.Accelerated[4] != 0 ? 2u : 0) | (dotProperties.Accelerated[5] != 0 ? 4u : 0);
        uint coop2Parts = coop2.WorkgroupScope | coop2.FlexibleDimensions << 1 | coop2.Reductions << 2 | coop2.Conversions << 3 | coop2.PerElementOperations << 4
                          | coop2.TensorAddressing << 5 | coop2.BlockLoads << 6;
        return new VulkanFeatureSet
        {
            Features = AvailableAt(f, api, listed),
            ApiVersion = api,
            DeviceApiVersion = properties.ApiVersion,
            InstanceApiVersion = instanceVersion,
            Listed = listed,
            Shapes = shapes,
            FlexibleShapes = flexible,
            Coop2Limits = (coop2Properties.WorkgroupScopeMaxWorkgroupSize, coop2Properties.FlexibleDimensionsMaxDimension, coop2Properties.WorkgroupScopeReservedSharedMemory),
            Coop2Parts = coop2Parts,
            DotAccelerated = (f & VulkanFeatures.Dot) != 0 ? accelerated : 0,
            FullSubgroups = sizes.ComputeFullSubgroups != 0,
            LayoutParts = (layout.ScalarBlockLayout != 0 ? 1u : 0) | (layout.Layout8BitAccess != 0 ? 2u : 0) | (layout.Layout16BitAccess != 0 ? 4u : 0),
            TimestampValidBits = validBits,
            TimestampPeriod = period,
        };
    }

    // The extensions of ExtensionNames the device lists (its listing walked once: the driver's names are the input).
    private static unsafe VulkanExtensions ListedExtensions(IntPtr physical)
    {
        uint count = 0;
        if (vkEnumerateDeviceExtensionProperties(physical, null, ref count, null) != Success || count == 0)
        {
            return VulkanExtensions.None;
        }

        var properties = new VkExtensionProperties[count];
        var listed = VulkanExtensions.None;
        fixed (VkExtensionProperties* p = properties)
        {
            if (vkEnumerateDeviceExtensionProperties(physical, null, ref count, p) is not (Success or Incomplete))
            {
                return VulkanExtensions.None;
            }

            for (int i = 0; i < (int)count; i++)
            {
                var name = new ReadOnlySpan<byte>(p[i].ExtensionName, 256);
                name = name[..Math.Max(0, name.IndexOf((byte)0))];
                for (int e = 0; e < ExtensionBytes.Length; e++)
                {
                    if (name.SequenceEqual(ExtensionBytes[e]))
                    {
                        listed |= (VulkanExtensions)(1u << e);
                    }
                }
            }
        }

        return listed;
    }

    // ExtensionNames as the driver writes them (ASCII), made once.
    private static readonly byte[][] ExtensionBytes = [.. ExtensionNames.Select(Encoding.ASCII.GetBytes)];

    // The KHR cooperative-matrix shapes the device lists (vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR).
    private static unsafe VkCooperativeMatrixProperties[] ReportedShapes(IntPtr physical)
    {
        delegate* unmanaged<IntPtr, uint*, VkCooperativeMatrixProperties*, int> list;
        fixed (byte* name = "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR\0"u8)
        {
            list = (delegate* unmanaged<IntPtr, uint*, VkCooperativeMatrixProperties*, int>)vkGetInstanceProcAddr(VulkanBackend.Instance, name);
        }

        uint count = 0;
        if (list == null || list(physical, &count, null) != Success || count == 0)
        {
            return [];
        }

        var shapes = new VkCooperativeMatrixProperties[count];
        for (int i = 0; i < shapes.Length; i++)
        {
            shapes[i].SType = StructureCooperativeMatrixProperties;
        }

        fixed (VkCooperativeMatrixProperties* p = shapes)
        {
            if (list(physical, &count, p) is not (Success or Incomplete))
            {
                return [];
            }
        }

        return shapes[..(int)Math.Min(count, (uint)shapes.Length)];
    }

    // The NV cooperative_matrix2 flexible shapes (vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV).
    private static unsafe VkCooperativeMatrixFlexibleDimensionsProperties[] FlexibleShapesOf(IntPtr physical)
    {
        delegate* unmanaged<IntPtr, uint*, VkCooperativeMatrixFlexibleDimensionsProperties*, int> list;
        fixed (byte* name = "vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV\0"u8)
        {
            list = (delegate* unmanaged<IntPtr, uint*, VkCooperativeMatrixFlexibleDimensionsProperties*, int>)vkGetInstanceProcAddr(VulkanBackend.Instance, name);
        }

        uint count = 0;
        if (list == null || list(physical, &count, null) != Success || count == 0)
        {
            return [];
        }

        var shapes = new VkCooperativeMatrixFlexibleDimensionsProperties[count];
        for (int i = 0; i < shapes.Length; i++)
        {
            shapes[i].SType = StructureCooperativeMatrixFlexibleDimensionsProperties;
        }

        fixed (VkCooperativeMatrixFlexibleDimensionsProperties* p = shapes)
        {
            if (list(physical, &count, p) is not (Success or Incomplete))
            {
                return [];
            }
        }

        return shapes[..(int)Math.Min(count, (uint)shapes.Length)];
    }

    /// <summary>
    /// Creates the logical device of <paramref name="physical"/> with one queue (<paramref name="queue"/>) and these
    /// features enabled: each feature's structure in the chain and its extension where the version does not make it
    /// core; VK_EXT_memory_budget too where <paramref name="memoryBudget"/>.
    /// </summary>
    public unsafe IntPtr CreateDevice(IntPtr physical, VkDeviceQueueCreateInfo* queue, bool memoryBudget, bool fullSubgroups, bool pipelineStats = false)
    {
        bool v12 = ApiVersion >= MakeVersion(1, 2), v13 = ApiVersion >= MakeVersion(1, 3);
        var extensions = VulkanExtensions.None;
        var storage16 = new VkPhysicalDevice16BitStorageFeatures { SType = StructurePhysicalDevice16BitStorageFeatures, StorageBuffer16BitAccess = 1 };
        var storage8 = new VkPhysicalDevice8BitStorageFeatures { SType = StructurePhysicalDevice8BitStorageFeatures, StorageBuffer8BitAccess = 1 };
        var float16 = new VkPhysicalDeviceShaderFloat16Int8Features
        {
            SType = StructurePhysicalDeviceShaderFloat16Int8Features,
            ShaderFloat16 = Has(VulkanFeatures.Float16) ? 1u : 0,
            ShaderInt8 = Has(VulkanFeatures.Int8) ? 1u : 0,
        };
        var dot = new VkPhysicalDeviceShaderIntegerDotProductFeatures { SType = StructurePhysicalDeviceShaderIntegerDotProductFeatures, ShaderIntegerDotProduct = 1 };
        var sizes = new VkPhysicalDeviceSubgroupSizeControlFeatures
        {
            SType = StructurePhysicalDeviceSubgroupSizeControlFeatures,
            SubgroupSizeControl = 1,
            ComputeFullSubgroups = fullSubgroups ? 1u : 0,
        };
        var coop = new VkPhysicalDeviceCooperativeMatrixFeatures { SType = StructurePhysicalDeviceCooperativeMatrixFeatures, CooperativeMatrix = 1 };
        var coop2 = new VkPhysicalDeviceCooperativeMatrix2Features
        {
            SType = StructurePhysicalDeviceCooperativeMatrix2Features,
            WorkgroupScope = Coop2Parts & 1,
            FlexibleDimensions = (Coop2Parts >> 1) & 1,
            Reductions = (Coop2Parts >> 2) & 1,
            Conversions = (Coop2Parts >> 3) & 1,
            PerElementOperations = (Coop2Parts >> 4) & 1,
            TensorAddressing = (Coop2Parts >> 5) & 1,
            BlockLoads = (Coop2Parts >> 6) & 1,
        };
        var brain = new VkPhysicalDeviceShaderBFloat16Features
        {
            SType = StructurePhysicalDeviceShaderBFloat16Features,
            ShaderBFloat16Type = 1,
            ShaderBFloat16CooperativeMatrix = Has(VulkanFeatures.CoopBF16) ? 1u : 0,
        };
        var float8 = new VkPhysicalDeviceShaderFloat8Features
        {
            SType = StructurePhysicalDeviceShaderFloat8Features,
            ShaderFloat8 = 1,
            ShaderFloat8CooperativeMatrix = Has(VulkanFeatures.CoopFp8) ? 1u : 0,
        };
        var layout = new VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeatures
        {
            SType = StructurePhysicalDeviceWorkgroupMemoryExplicitLayoutFeatures,
            WorkgroupMemoryExplicitLayout = 1,
            ScalarBlockLayout = LayoutParts & 1,
            Layout8BitAccess = (LayoutParts >> 1) & 1,
            Layout16BitAccess = (LayoutParts >> 2) & 1,
        };
        var memoryModel = new VkPhysicalDeviceVulkanMemoryModelFeatures
        {
            SType = StructurePhysicalDeviceVulkanMemoryModelFeatures,
            VulkanMemoryModel = 1,
            VulkanMemoryModelDeviceScope = 1,
        };

        void* chain = null;
        void Link<T>(ref T structure, bool wanted, VulkanExtensions extension, bool core) where T : unmanaged
        {
            if (!wanted)
            {
                return;
            }

            fixed (T* s = &structure)
            {
                ((VkPhysicalDeviceFeatures2*)s)->PNext = chain;               // every structure starts with sType, pNext
                chain = s;
            }

            if (!core)
            {
                extensions |= extension;
            }
        }

        Link(ref storage16, Has(VulkanFeatures.Storage16), VulkanExtensions.None, core: true);
        Link(ref storage8, Has(VulkanFeatures.Storage8), VulkanExtensions.Storage8, v12);
        Link(ref float16, (Features & (VulkanFeatures.Float16 | VulkanFeatures.Int8)) != 0, VulkanExtensions.Float16Int8, v12);
        Link(ref dot, Has(VulkanFeatures.Dot), VulkanExtensions.IntegerDot, v13);
        Link(ref sizes, Has(VulkanFeatures.SizeControl), VulkanExtensions.SizeControl, v13);
        Link(ref coop, (Features & Cooperative) != 0, VulkanExtensions.Cooperative, core: false);
        Link(ref coop2, Has(VulkanFeatures.Coop2), VulkanExtensions.Cooperative2, core: false);
        Link(ref brain, Has(VulkanFeatures.BFloat16), VulkanExtensions.BFloat16, core: false);
        Link(ref float8, Has(VulkanFeatures.Float8), VulkanExtensions.Float8, core: false);
        Link(ref layout, Has(VulkanFeatures.Layout), VulkanExtensions.Layout, core: false);
        Link(ref memoryModel, Has(VulkanFeatures.MemoryModel), VulkanExtensions.MemoryModel, v12);
        extensions |= Has(VulkanFeatures.Push) ? VulkanExtensions.Push : 0;
        extensions |= !v12 && (Features & (VulkanFeatures.Rte16 | VulkanFeatures.InfNan)) != 0 ? VulkanExtensions.FloatControls : 0;
        extensions |= memoryBudget ? VulkanExtensions.MemoryBudget : 0;
        var executables = new VkPhysicalDevicePipelineExecutablePropertiesFeatures { SType = StructurePhysicalDevicePipelineExecutablePropertiesFeatures, PipelineExecutableInfo = 1 };
        Link(ref executables, pipelineStats, VulkanExtensions.PipelineExecutable, core: false);   // diagnostics (VulkanBackend.PipelineStats.cs)

        var core10 = new VkPhysicalDeviceFeatures2 { SType = StructurePhysicalDeviceFeatures2, PNext = chain };
        core10.Features[41] = Has(VulkanFeatures.Int16) ? 1u : 0;           // shaderInt16
        core10.Features[40] = Has(VulkanFeatures.Int64) ? 1u : 0;           // shaderInt64
        core10.Features[39] = Has(VulkanFeatures.Float64) ? 1u : 0;         // shaderFloat64

        // The extensions' names, nul-terminated, one block.
        var names = new List<byte>();
        var starts = new List<int>();
        for (int e = 0; e < ExtensionNames.Length; e++)
        {
            if ((extensions & (VulkanExtensions)(1u << e)) != 0)
            {
                starts.Add(names.Count);
                names.AddRange(Encoding.ASCII.GetBytes(ExtensionNames[e]));
                names.Add(0);
            }
        }

        byte[] block = [.. names, 0];
        fixed (byte* text = block)
        {
            byte** pointers = stackalloc byte*[Math.Max(1, starts.Count)];
            for (int i = 0; i < starts.Count; i++)
            {
                pointers[i] = text + starts[i];
            }

            var info = new VkDeviceCreateInfo
            {
                SType = StructureDeviceCreateInfo,
                PNext = &core10,
                QueueCreateInfoCount = 1,
                QueueCreateInfos = queue,
                EnabledExtensionCount = (uint)starts.Count,
                EnabledExtensionNames = pointers,
            };
            Check(vkCreateDevice(physical, &info, null, out IntPtr device), nameof(vkCreateDevice));
            return device;
        }
    }
}
