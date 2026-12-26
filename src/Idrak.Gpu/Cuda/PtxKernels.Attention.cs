// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Numerics;
using System.Text;

namespace Idrak.Gpu.Cuda;

// The attention lanes over the key/value caches, generated for one head size: decoding over a float32 or float16 cache
// on the SIMT cores (a block a cache head's query rows and a split of its positions, every key and value read once for
// all of them), decoding over a float16 cache on the tensor cores (mma m16n8k16 f16 -> f32, its splits combined by a
// second kernel or inside a cluster through distributed shared memory), and prompts on the tensor cores over a float16
// cache (float16 operands) or a float32 cache (each operand split into three bfloat16 terms, exactly). The float16
// cache's writes come with them; the cache is only ever read as stored (head sizes these lanes do not take, and the
// paths that need more than causal ranges, attend through PtxKernels.SpansHalf.cs). The existing kernels (attention_decode_f32,
// attention_flash4_f32) stay as the lanes these are measured against and the fallbacks where a device lacks a feature.
internal static partial class PtxKernels
{
    /// <summary>Largest head size the attention lanes take (a multiple of 32: a lane's share of a row on the SIMT cores).</summary>
    public const int AttentionMaxDim = 256;

    /// <summary>Largest head size the attention lanes' tensor-core kernels take (their fragments held in registers).</summary>
    public const int AttentionMmaMaxDim = 128;

    /// <summary>Query rows of one cache head a decoding block takes (more rows: more blocks along the grid's x).</summary>
    public const int AttentionDecodeRows = 8;

    /// <summary>Query rows of one cache head a prompt block takes (an m16 tile).</summary>
    public const int AttentionPromptRows = 16;

    /// <summary>Threads of an attention lane's block: four warps.</summary>
    public const int AttentionThreads = 128;

    /// <summary>Cluster sizes the decoding lane's combine in distributed shared memory is generated for (1: one block, no cluster).</summary>
    public static readonly int[] AttentionClusters = [1, 2, 4, 8];

    /// <summary>A kernel of an attention module: its name, the parameters it declares and its slot in the module's kernels.</summary>
    internal readonly record struct AttentionKernel(string Name, int Parameters, int Slot);

    // Slots of the plain module (SIMT, any device): the split kernels by cache form (0 float32, 1 float16); the direct
    // kernels by form; the combine; the float16 cache's write.
    internal const int SimtPartSlot = 0, SimtDirectSlot = 2, CombineSlot = 4, HalfWriteSlot = 5, PlainSlots = 6;

    internal static int SimtDirect(int form) => SimtDirectSlot + form;

    // Slots of the tensor-core module: the float16 cache's split kernel; its direct (cluster 1) and cluster kernels by
    // cluster index; the prompt kernels over a float16 and a float32 cache.
    internal const int MmaPartSlot = 0, MmaClusterSlot = 1, PromptHalfSlot = 5, PromptFloatSlot = 6, TensorSlots = 7;

    internal static int MmaCluster(int cluster) => MmaClusterSlot + cluster;

    /// <summary>Whether the attention lanes take head size <paramref name="dim"/> (the SIMT kernels: whole warps of a row).</summary>
    public static bool AttentionTakes(int dim) => dim > 0 && dim % 32 == 0 && dim <= AttentionMaxDim;

    /// <summary>
    /// The decoding lane's split and direct kernels over a cache of stored rows (their module's slots), then the tensor-core
    /// lane's over int8 rows (their module's: AttentionStoredTensor).
    /// </summary>
    internal const int StoredPartSlot = 0, StoredDirectSlot = 1, StoredTensorPartSlot = 2, StoredTensorDirectSlot = 3, StoredSlots = 4;

    /// <summary>
    /// Whether the tensor-core decoding lane takes int8 rows of <paramref name="scales"/> at head size <paramref name="dim"/>:
    /// a multiple of 32 up to the tensor-core kernels' largest, the scales one a row or one a group of a multiple of 16 values
    /// (a tile's 16 dimensions of one group).
    /// </summary>
    internal static bool StoredTensorTakes(int dim, CodeScales scales) =>
        dim > 0 && dim % 32 == 0 && dim <= AttentionMmaMaxDim && (scales.Group == 0 || scales.Group % 16 == 0 && dim % scales.Group == 0);

    /// <summary>
    /// The tensor-core decoding lane over a cache of int8 rows of <paramref name="scales"/> (PtxKernels.CodeScales), head size
    /// <paramref name="dim"/>: the float16 cache's tensor-core kernel (MmaDecode) over the codes widened to float16 in
    /// registers, each group's scales applied as the SIMT lane applies them; its split kernel and its direct one (one block a
    /// cache head's rows), the splits combined by the plain module's combine. Null where <paramref name="features"/> lack mma
    /// f16 or movmatrix, or StoredTensorTakes does not take the rows. It declares PTX 7.8 and sm_80.
    /// <paramref name="kernels"/>: what it declares.
    /// </summary>
    internal static string? AttentionStoredTensor(PtxHeader header, int dim, CodeScales scales, CudaFeatures features, List<AttentionKernel> kernels)
    {
        const CudaFeatures needs = CudaFeatures.MoveMatrix | CudaFeatures.MmaHalf;
        if (!StoredTensorTakes(dim, scales) || (features & needs) != needs)
        {
            return null;
        }

        var sb = new StringBuilder();
        sb.AppendLine($".version {header.Version("7.8")}");
        sb.AppendLine($".target {header.Target("sm_80")}");
        sb.AppendLine(".address_size 64");
        kernels.Add(MmaDecode(sb, dim, 0, part: true, StoredTensorPartSlot, scales));
        kernels.Add(MmaDecode(sb, dim, AttentionClusters[0], part: false, StoredTensorDirectSlot, scales));
        return sb.ToString();
    }

    /// <summary>
    /// The SIMT decoding lane over a cache of stored rows read as <paramref name="read"/> (bfloat16 values, or int8 codes after
    /// their scales: <paramref name="scales"/>) for head size <paramref name="dim"/> (PTX 6.0, sm_50): the split kernel and
    /// the direct one, as the plain module's over float32 and float16 caches; the splits are combined by the plain module's
    /// combine. <paramref name="kernels"/>: what it declares. Null where a lane's dimensions (dim / 32 of them) would cross
    /// a group of the scales.
    /// </summary>
    internal static string? AttentionStored(PtxHeader header, int dim, StoredRead read, List<AttentionKernel> kernels, CodeScales scales = default)
    {
        if (read == StoredRead.Codes8 && !SimtTakes(dim, scales))
        {
            return null;
        }

        int form = read switch
        {
            StoredRead.Brain16 => 2,
            StoredRead.Codes8 => 3,
            _ => throw new ArgumentOutOfRangeException(nameof(read), read, "The SIMT decoding lane reads bfloat16 rows and int8 rows."),
        };
        var sb = new StringBuilder();
        sb.AppendLine($".version {header.Version("6.0")}");
        sb.AppendLine($".target {header.Target("sm_50")}");
        sb.AppendLine(".address_size 64");
        kernels.Add(SimtDecode(sb, dim, form, part: true, StoredPartSlot, scales));
        kernels.Add(SimtDecode(sb, dim, form, part: false, StoredDirectSlot, scales));
        return sb.ToString();
    }

    /// <summary>Whether the SIMT lane takes int8 rows of <paramref name="scales"/> at head size <paramref name="dim"/>: a lane's dim / 32 dimensions within one group.</summary>
    internal static bool SimtTakes(int dim, CodeScales scales) => scales.Group == 0 || scales.Group % (dim / 32) == 0;

    /// <summary>
    /// The plain module of head size <paramref name="dim"/> (PTX 6.0, sm_50: any device): SIMT decoding over either cache
    /// form, the splits' combine, and the float16 cache's write. <paramref name="kernels"/>: what it declares.
    /// </summary>
    public static string AttentionPlain(PtxHeader header, int dim, List<AttentionKernel> kernels)
    {
        var sb = new StringBuilder();
        sb.AppendLine($".version {header.Version("6.0")}");
        sb.AppendLine($".target {header.Target("sm_50")}");
        sb.AppendLine(".address_size 64");
        for (int form = 0; form < 2; form++)
        {
            kernels.Add(SimtDecode(sb, dim, form, part: true, SimtPartSlot + form));
            kernels.Add(SimtDecode(sb, dim, form, part: false, SimtDirect(form)));
        }

        kernels.Add(Combine(sb, dim, CombineSlot));

        kernels.Add(HalfWrite(sb, dim));
        return sb.ToString();
    }

    /// <summary>
    /// The tensor-core module of head size <paramref name="dim"/>, with the kernels <paramref name="features"/> allow
    /// (mma f16 and movmatrix: the float16 cache's decoding in one block or in splits and its prompts; mma bf16: prompts
    /// over a float32 cache), or null where none is (or the head size is past the tensor-core kernels'). It declares PTX
    /// 7.8 and sm_80. The decoding combine in a cluster is a module of its own (<see cref="AttentionClustered"/>), so a
    /// driver or device that refuses it leaves these.
    /// </summary>
    public static string? AttentionTensor(PtxHeader header, int dim, CudaFeatures features, List<AttentionKernel> kernels)
    {
        bool moves = (features & CudaFeatures.MoveMatrix) != 0;
        bool half = moves && (features & CudaFeatures.MmaHalf) != 0, brain = moves && (features & CudaFeatures.MmaBFloat16) != 0;
        if (dim % 32 != 0 || dim > AttentionMmaMaxDim || !(half || brain))
        {
            return null;
        }

        var sb = new StringBuilder();
        sb.AppendLine($".version {header.Version("7.8")}");
        sb.AppendLine($".target {header.Target("sm_80")}");
        sb.AppendLine(".address_size 64");
        if (half)
        {
            kernels.Add(MmaDecode(sb, dim, 0, part: true, MmaPartSlot));
            kernels.Add(MmaDecode(sb, dim, AttentionClusters[0], part: false, MmaCluster(0)));

            kernels.Add(Prompt(sb, dim, half: true));
        }

        if (brain)
        {
            kernels.Add(Prompt(sb, dim, half: false));
        }

        return sb.ToString();
    }

    /// <summary>
    /// The float16 cache's decoding on the tensor cores with its splits combined in a cluster of 2, 4 or 8 through
    /// distributed shared memory, head size <paramref name="dim"/>, where <paramref name="features"/> have mma f16,
    /// movmatrix and clusters (<see cref="CudaFeatures.Clusters"/>: barrier.cluster's release and acquire, PTX 8.0), else
    /// null. It declares PTX 8.0 and sm_90.
    /// </summary>
    public static string? AttentionClustered(PtxHeader header, int dim, CudaFeatures features, List<AttentionKernel> kernels)
    {
        const CudaFeatures needs = CudaFeatures.MoveMatrix | CudaFeatures.MmaHalf | CudaFeatures.Clusters;
        if (dim % 32 != 0 || dim > AttentionMmaMaxDim || (features & needs) != needs)
        {
            return null;
        }

        var sb = new StringBuilder();
        sb.AppendLine($".version {header.Version("8.0")}");
        sb.AppendLine($".target {header.Target("sm_90")}");
        sb.AppendLine(".address_size 64");
        for (int c = 1; c < AttentionClusters.Length; c++)
        {
            kernels.Add(MmaDecode(sb, dim, AttentionClusters[c], part: false, MmaCluster(c)));
        }

        return sb.ToString();
    }

    // ------------------------------------------------------------------ text helpers

    // A kernel's text, line by line (every number written invariantly).
    private sealed class AttentionText
    {
        private readonly StringBuilder _b;

        public AttentionText(StringBuilder b) => _b = b;

        public void L(FormattableString line) => _b.Append("    ").AppendLine(line.ToString(CultureInfo.InvariantCulture));

        public void Raw(string text) => _b.Append(text);
    }

    // The kernel's head: entry, parameters (pointers, then scalars, then p_n) and the registers every lane kernel uses.
    private static int AttentionHead(StringBuilder sb, string name, string[] pointers, (string Type, string Name)[] scalars, int threads, int cluster,
        string registers)
    {
        sb.AppendLine(CultureInfo.InvariantCulture, $".visible .entry {name}(");
        AppendParameters(sb, pointers, scalars);
        sb.AppendLine(")");
        if (threads > 0)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $".maxntid {threads}, 1, 1");
        }

        if (cluster > 1)
        {
            sb.AppendLine(".explicitcluster");
            sb.AppendLine(CultureInfo.InvariantCulture, $".reqnctapercluster 1, {cluster}, 1");
        }

        sb.AppendLine(EntryOpen());
        sb.AppendLine("    .reg .pred %p<48>;");
        sb.AppendLine("    .reg .f32 %f<64>;");
        sb.AppendLine("    .reg .b32 %r<64>;");
        sb.AppendLine("    .reg .b64 %rd<32>;");
        sb.AppendLine("    .reg .b16 %h<24>;");
        sb.AppendLine(registers);
        return pointers.Length + scalars.Length + 1;
    }

    // Loads every pointer parameter as a global address %b_{name}.
    private static void AttentionPointers(AttentionText t, string[] pointers)
    {
        foreach (var p in pointers)
        {
            t.L($".reg .u64 %b_{p};");
            t.L($"ld.param.u64 %b_{p}, [p_{p}];");
            t.L($"cvta.to.global.u64 %b_{p}, %b_{p};");
        }
    }

    // `count` elements of a cache row from byte address `address` into float registers `target`0.. (the float16 form
    // widened in registers), in the widest loads the elements' alignment allows (a lane's share starts at a multiple of
    // its own size). `scratch` names b32 registers for the float16 words.
    private static void LoadRow(AttentionText t, string target, int first, int count, bool half, string address, string scratch, bool cached = true)
    {
        string nc = cached ? ".nc" : "";
        if (!half)
        {
            int width = count % 4 == 0 ? 4 : count % 2 == 0 ? 2 : 1;
            for (int e = 0; e < count; e += width)
            {
                string regs = string.Join(", ", Enumerable.Range(e, width).Select(i => string.Create(CultureInfo.InvariantCulture, $"%{target}{first + i}")));
                string vector = width == 1 ? "" : string.Create(CultureInfo.InvariantCulture, $".v{width}");
                t.L($"ld.global{nc}{vector}.f32 {(width == 1 ? regs : "{" + regs + "}")}, [{address}+{4 * e}];");
            }

            return;
        }

        if (count % 2 != 0)
        {
            for (int e = 0; e < count; e++)
            {
                t.L($"ld.global{nc}.b16 %h0, [{address}+{2 * e}];");
                t.L($"cvt.f32.f16 %{target}{first + e}, %h0;");
            }

            return;
        }

        int words = count / 2, w = words % 4 == 0 ? 4 : words % 2 == 0 ? 2 : 1;
        for (int e = 0; e < words; e += w)
        {
            string regs = string.Join(", ", Enumerable.Range(e, w).Select(i => string.Create(CultureInfo.InvariantCulture, $"%{scratch}{i}")));
            string vector = w == 1 ? "" : string.Create(CultureInfo.InvariantCulture, $".v{w}");
            t.L($"ld.global{nc}{vector}.b32 {(w == 1 ? regs : "{" + regs + "}")}, [{address}+{4 * e}];");
        }

        for (int e = 0; e < words; e++)
        {
            t.L($"mov.b32 {{%h0, %h1}}, %{scratch}{e};");
            t.L($"cvt.f32.f16 %{target}{first + 2 * e}, %h0;");
            t.L($"cvt.f32.f16 %{target}{first + 2 * e + 1}, %h1;");
        }
    }

    // `value` = e^(value · 1): 2^(value · log2 e), as every attention kernel's softmax takes it.
    private static void Exp(AttentionText t, string target, string value)
    {
        t.L($"mul.f32 {target}, {value}, {Log2E};");
        t.L($"ex2.approx.ftz.f32 {target}, {target};");
    }

    // A row's output y = o / l at flat place `flat` (32 consecutive places a warp, from a multiple of 32).
    private static void WriteOutput(AttentionText t, string o, string l, string flat)
    {
        t.L($"rcp.rn.f32 %f60, {l};");
        t.L($"mul.f32 %f61, {o}, %f60;");
        t.L($"mul.wide.u32 %rd30, {flat}, 4;");
        t.L($"add.u64 %rd30, %rd30, %b_out;");
        t.L($"st.global.f32 [%rd30], %f61;");
    }

    // `count` elements of a cache row of `form` (0 float32, 1 float16, 2 bfloat16, 3 int8 codes) from byte address `address`
    // into float registers `target`0..: float32 and float16 as LoadRow; bfloat16 its 16-bit words widened as bfloat16's
    // (the bits a float32's high half); int8 codes sign-extended, each a float (the row's scale applied by the caller).
    private static void LoadRowForm(AttentionText t, string target, int first, int count, int form, string address, string scratch)
    {
        if (form < 2)
        {
            LoadRow(t, target, first, count, form == 1, address, scratch);
            return;
        }

        if (form == 2)
        {
            if (count % 2 != 0)
            {
                for (int e = 0; e < count; e++)
                {
                    t.L($"ld.global.nc.b16 %h0, [{address}+{2 * e}];");
                    t.L($"cvt.u32.u16 %r56, %h0;");
                    t.L($"shl.b32 %r56, %r56, 16;");
                    t.L($"mov.b32 %{target}{first + e}, %r56;");
                }

                return;
            }

            int words = count / 2, w = words % 4 == 0 ? 4 : words % 2 == 0 ? 2 : 1;
            for (int e = 0; e < words; e += w)
            {
                string regs = string.Join(", ", Enumerable.Range(e, w).Select(i => string.Create(CultureInfo.InvariantCulture, $"%{scratch}{i}")));
                string vector = w == 1 ? "" : string.Create(CultureInfo.InvariantCulture, $".v{w}");
                t.L($"ld.global.nc{vector}.b32 {(w == 1 ? regs : "{" + regs + "}")}, [{address}+{4 * e}];");
            }

            for (int e = 0; e < words; e++)
            {
                t.L($"shl.b32 %r56, %{scratch}{e}, 16;");
                t.L($"mov.b32 %{target}{first + 2 * e}, %r56;");
                t.L($"and.b32 %r56, %{scratch}{e}, 0xFFFF0000;");
                t.L($"mov.b32 %{target}{first + 2 * e + 1}, %r56;");
            }

            return;
        }

        // int8 codes: a lane's share starts 4 + lane · count bytes into the row (aligned to its own size up to a word).
        if (count == 1)
        {
            t.L($"ld.global.nc.s8 %r56, [{address}];");
            t.L($"cvt.rn.f32.s32 %{target}{first}, %r56;");
            return;
        }

        if (count == 2)
        {
            t.L($"ld.global.nc.b16 %h0, [{address}];");
            t.L($"cvt.u32.u16 %r57, %h0;");
            for (int b = 0; b < 2; b++)
            {
                t.L($"bfe.s32 %r56, %r57, {8 * b}, 8;");
                t.L($"cvt.rn.f32.s32 %{target}{first + b}, %r56;");
            }

            return;
        }

        for (int word = 0; word < count / 4; word++)
        {
            t.L($"ld.global.nc.b32 %{scratch}{word}, [{address}+{4 * word}];");
        }

        for (int e = 0; e < count; e++)
        {
            t.L($"bfe.s32 %r56, %{scratch}{e / 4}, {8 * (e % 4)}, 8;");
            t.L($"cvt.rn.f32.s32 %{target}{first + e}, %r56;");
        }
    }

    // ------------------------------------------------------------------ SIMT decoding

    // Decoding attention on the SIMT cores over a float32 (form 0) or float16 (form 1) cache: block (x, y) takes the query
    // rows r0 .. r0 + 7 of cache head x / zb (zb = ⌈rows per head / 8⌉, r0 = 8 · (x % zb)) over split y's positions. Row
    // i's last position is min(pos + i % steps, cap − 1) and its first the window's start; the splits share the rows'
    // range in equal chunks. Warp w takes positions w, w + 4, ...; lane l holds dimensions [l · E, l · E + E), E = dim / 32;
    // every key and value is read once for the block's rows, each row's score summed over the lanes by butterflies, then
    // the running maximum, sum and weighted values (online softmax), masked positions skipped. The four warps' partials
    // are combined through shared memory, then each warp writes 32 consecutive outputs of a row a turn: `part`, a split's
    // part (max, sum, o[dim]) at out[(row · splits + y) · (dim + 2)], else y = o / sum (one split).
    //
    // Forms 2 and 3 (AttentionStored): a cache of bfloat16 rows, or of int8 rows (their scales, then their codes: `scales`):
    // a lane's codes widened in registers, each position's key scale applied once to its score after the butterflies (one
    // scale a row) or to each lane's share before them (a scale a group: the lane's dimensions' group's), and its value
    // scale (the lane's group's) to its weight (the codes then added as they are).
    private static AttentionKernel SimtDecode(StringBuilder sb, int dim, int form, bool part, int slot, CodeScales scales = default)
    {
        const int Rows = AttentionDecodeRows;
        int e = dim / 32, turn = e <= 4 ? 4 : 2;
        bool codes = form == 3, grouped = codes && scales.Group != 0;
        string name = string.Create(CultureInfo.InvariantCulture,
            $"attn_simt_{form switch { 0 => "f", 1 => "h", 2 => "b", _ => "q" }}{(codes ? scales.Tag : "")}{(part ? "_part" : "_y0")}_d{dim}");
        string[] pointers = ["q", "keys", "values", "pos", "out"];
        (string, string)[] scalars = [("u32", "rph"), ("u32", "steps"), ("u32", "cap"), ("f32", "scale"), ("u32", "window"), ("f32", "softcap")];
        string registers = string.Create(CultureInfo.InvariantCulture, $"""
                .reg .f32 %q<{Rows * e}>;
                .reg .f32 %o<{Rows * e}>;
                .reg .f32 %m<{Rows}>;
                .reg .f32 %l<{Rows}>;
                .reg .b32 %lim<{Rows}>;
                .reg .b32 %st<{Rows}>;
                .reg .f32 %k<{turn * e}>;
                .reg .f32 %v<{turn * e}>;
                .reg .f32 %sc<{turn}>;
                .reg .f32 %ks<{turn}>;
                .reg .f32 %vs<{turn}>;
                .reg .b32 %w<8>;
                .shared .align 16 .f32 {name}_ml[{4 * Rows * 2}];
                .shared .align 16 .f32 {name}_o[{4 * Rows * dim}];
            """);
        int parameters = AttentionHead(sb, name, pointers, scalars, AttentionThreads, 0, registers);
        var t = new AttentionText(sb);
        AttentionPointers(t, pointers);
        int bytes = form switch { 0 => 4, 1 or 2 => 2, _ => 1 }, rowBytes = codes ? scales.RowBytes(dim) : dim * bytes;
        t.L($"ld.param.u32 %r3, [p_rph];");
        t.L($"ld.param.u32 %r9, [p_steps];");
        t.L($"ld.param.u32 %r10, [p_cap];");
        t.L($"ld.param.u32 %r11, [p_window];");
        t.L($"ld.param.f32 %f0, [p_scale];");
        t.L($"ld.param.f32 %f1, [p_softcap];");
        t.L($"mov.u32 %r0, %tid.x;");
        t.L($"and.b32 %r1, %r0, 31;");
        t.L($"shr.u32 %r2, %r0, 5;");
        t.L($"add.u32 %r4, %r3, {Rows - 1};");
        t.L($"shr.u32 %r4, %r4, 3;");
        t.L($"mov.u32 %r5, %ctaid.x;");
        t.L($"div.u32 %r6, %r5, %r4;");
        t.L($"rem.u32 %r7, %r5, %r4;");
        t.L($"shl.b32 %r7, %r7, 3;");
        t.L($"sub.u32 %r8, %r3, %r7;");
        t.L($"min.u32 %r8, %r8, {Rows};");
        t.L($"mov.u32 %r12, %nctaid.y;");
        t.L($"mov.u32 %r13, %ctaid.y;");
        t.L($"ld.global.f32 %f2, [%b_pos];");
        t.L($"cvt.rzi.u32.f32 %r14, %f2;");
        t.L($"sub.u32 %r15, %r10, 1;");
        t.L($"mov.u32 %r16, 0;");
        t.L($"mov.u32 %r17, 0xFFFFFFFF;");
        for (int g = 0; g < Rows; g++)
        {
            t.L($"add.u32 %r18, %r7, {g};");
            t.L($"rem.u32 %r18, %r18, %r9;");
            t.L($"add.u32 %r18, %r18, %r14;");
            t.L($"min.u32 %r18, %r18, %r15;");
            t.L($"add.u32 %lim{g}, %r18, 1;");
            t.Raw(WindowStartPtx(string.Create(CultureInfo.InvariantCulture, $"%st{g}"), string.Create(CultureInfo.InvariantCulture, $"%lim{g}"), "%r11", "%p0") + "\n");
            t.L($"setp.lt.u32 %p1, {g}, %r8;");
            t.L($"@%p1 max.u32 %r16, %r16, %lim{g};");
            t.L($"@%p1 min.u32 %r17, %r17, %st{g};");
        }

        // The split's chunk of the rows' range.
        t.L($"sub.u32 %r19, %r16, %r17;");
        t.L($"add.u32 %r19, %r19, %r12;");
        t.L($"sub.u32 %r19, %r19, 1;");
        t.L($"div.u32 %r19, %r19, %r12;");
        t.L($"mad.lo.u32 %r20, %r13, %r19, %r17;");
        t.L($"add.u32 %r21, %r20, %r19;");
        t.L($"min.u32 %r21, %r21, %r16;");
        t.L($"mul.lo.u32 %r22, %r6, %r10;");
        t.L($"mad.lo.u32 %r23, %r6, %r3, %r7;");
        // q rows (scaled), zero past the block's rows.
        t.L($"mul.lo.u32 %r24, %r1, {e};");
        for (int g = 0; g < Rows; g++)
        {
            for (int i = 0; i < e; i++)
            {
                t.L($"mov.f32 %q{g * e + i}, 0f00000000;");
                t.L($"mov.f32 %o{g * e + i}, 0f00000000;");
            }

            t.L($"mov.f32 %m{g}, {NegInf};");
            t.L($"mov.f32 %l{g}, 0f00000000;");
            t.L($"setp.ge.u32 %p1, {g}, %r8;");
            t.L($"@%p1 bra QL{g};");
            t.L($"add.u32 %r25, %r23, {g};");
            t.L($"mad.lo.u32 %r25, %r25, {dim}, %r24;");
            t.L($"mul.wide.u32 %rd1, %r25, 4;");
            t.L($"add.u64 %rd1, %rd1, %b_q;");
            LoadRow(t, "q", g * e, e, false, "%rd1", "w", cached: false);
            for (int i = 0; i < e; i++)
            {
                t.L($"mul.f32 %q{g * e + i}, %q{g * e + i}, %f0;");
            }

            t.L($"QL{g}:");
        }

        t.L($"setp.gt.f32 %p2, %f1, 0f00000000;");
        // A turn: positions p + 4u (u < turn) of the warp, every key and value load issued before any is used; each row's
        // scores of the turn at once into its running maximum, sum and values (a turn's position past the split's end, the
        // row's limit or before its window's start counts as -inf: nothing).
        t.L($"mul.wide.u32 %rd2, %r24, {bytes};");
        if (codes)
        {
            t.L($"add.u64 %rd2, %rd2, {scales.CodesAt(dim)};");           // the codes after the row's scales
            // The lane's group's scale (its dimensions' first's): byte (lane · e / G) · the scale's bytes of a row (0: one
            // scale a row).
            if (grouped)
            {
                t.L($"shr.u32 %r60, %r24, {BitOperations.Log2((uint)scales.Group)};");
                t.L($"mul.wide.u32 %rd13, %r60, {scales.ScaleBytes};");
            }
            else
            {
                t.L($"mov.u64 %rd13, 0;");
            }
        }

        t.L($"add.u32 %r26, %r20, %r2;");
        t.L($"SL:");
        t.L($"setp.ge.u32 %p3, %r26, %r21;");
        t.L($"@%p3 bra SL_END;");
        for (int u = 0; u < turn; u++)
        {
            t.L($"add.u32 %r27, %r26, {4 * u};");
            t.L($"setp.lt.u32 %p{20 + u}, %r27, %r21;");
            t.L($"selp.b32 %r27, %r27, %r26, %p{20 + u};");
            t.L($"add.u32 %r27, %r27, %r22;");
            t.L($"mul.wide.u32 %rd10, %r27, {rowBytes};");
            t.L($"add.u64 %rd3, %rd10, %rd2;");
            t.L($"add.u64 %rd4, %rd3, %b_keys;");
            t.L($"add.u64 %rd5, %rd3, %b_values;");
            if (codes)
            {
                t.L($"add.u64 %rd11, %rd10, %b_keys;");
                t.L($"add.u64 %rd12, %rd10, %b_values;");
                t.L($"add.u64 %rd11, %rd11, %rd13;");
                t.L($"add.u64 %rd12, %rd12, %rd13;");
                if (scales.Half)
                {
                    t.L($"ld.global.nc.b16 %h20, [%rd11];");
                    t.L($"ld.global.nc.b16 %h21, [%rd12];");
                    t.L($"cvt.f32.f16 %ks{u}, %h20;");
                    t.L($"cvt.f32.f16 %vs{u}, %h21;");
                }
                else
                {
                    t.L($"ld.global.nc.f32 %ks{u}, [%rd11];");
                    t.L($"ld.global.nc.f32 %vs{u}, [%rd12];");
                }
            }

            LoadRowForm(t, "k", u * e, e, form, "%rd4", "w");
            LoadRowForm(t, "v", u * e, e, form, "%rd5", "w");
        }

        for (int g = 0; g < Rows; g++)
        {
            t.L($"setp.ge.u32 %p4, {g}, %r8;");
            t.L($"@%p4 bra SL_NEXT;");
            for (int u = 0; u < turn; u++)
            {
                t.L($"mul.f32 %sc{u}, %q{g * e}, %k{u * e};");
                for (int i = 1; i < e; i++)
                {
                    t.L($"fma.rn.f32 %sc{u}, %q{g * e + i}, %k{u * e + i}, %sc{u};");
                }

                if (grouped)
                {
                    t.L($"mul.f32 %sc{u}, %sc{u}, %ks{u};");                   // the lane's group's key scale
                }
            }

            foreach (int lanes in new[] { 16, 8, 4, 2, 1 })
            {
                for (int u = 0; u < turn; u++)
                {
                    t.L($"shfl.sync.bfly.b32 %f4, %sc{u}, {lanes}, 31, 0xffffffff;");
                    t.L($"add.f32 %sc{u}, %sc{u}, %f4;");
                }
            }

            if (codes && !grouped)
            {
                for (int u = 0; u < turn; u++)
                {
                    t.L($"mul.f32 %sc{u}, %sc{u}, %ks{u};");                   // the key's scale, once
                }
            }

            t.L($"mov.f32 %f5, %m{g};");
            for (int u = 0; u < turn; u++)
            {
                t.Raw(SoftcapPtx(string.Create(CultureInfo.InvariantCulture, $"%sc{u}"), "%f1", "%p2", "%f4") + "\n");
                t.L($"add.u32 %r27, %r26, {4 * u};");
                t.L($"setp.lt.u32 %p5, %r27, %lim{g};");
                t.L($"setp.ge.and.u32 %p5, %r27, %st{g}, %p5;");
                t.L($"and.pred %p5, %p5, %p{20 + u};");
                t.L($"selp.f32 %sc{u}, %sc{u}, {NegInf}, %p5;");
                t.L($"max.f32 %f5, %f5, %sc{u};");
            }

            t.L($"setp.eq.f32 %p5, %f5, {NegInf};");
            t.L($"@%p5 bra SK{g};");
            t.L($"sub.f32 %f6, %m{g}, %f5;");
            Exp(t, "%f6", "%f6");
            t.L($"mul.f32 %l{g}, %l{g}, %f6;");
            for (int i = 0; i < e; i++)
            {
                t.L($"mul.f32 %o{g * e + i}, %o{g * e + i}, %f6;");
            }

            for (int u = 0; u < turn; u++)
            {
                t.L($"sub.f32 %f7, %sc{u}, %f5;");
                Exp(t, "%f7", "%f7");
                t.L($"add.f32 %l{g}, %l{g}, %f7;");
                string weight = "%f7";
                if (codes)
                {
                    t.L($"mul.f32 %f40, %f7, %vs{u};");                         // the value's scale, in its weight
                    weight = "%f40";
                }

                for (int i = 0; i < e; i++)
                {
                    t.L($"fma.rn.f32 %o{g * e + i}, {weight}, %v{u * e + i}, %o{g * e + i};");
                }
            }

            t.L($"mov.f32 %m{g}, %f5;");
            t.L($"SK{g}:");
        }

        t.L($"SL_NEXT:");
        t.L($"add.u32 %r26, %r26, {4 * turn};");
        t.L($"bra SL;");
        t.L($"SL_END:");
        WarpPartials(t, name, dim, e, Rows, "%r2", "%r1", (g, i) => string.Create(CultureInfo.InvariantCulture, $"%o{g * e + i}"),
            g => string.Create(CultureInfo.InvariantCulture, $"%m{g}"), g => string.Create(CultureInfo.InvariantCulture, $"%l{g}"), packed: true);
        BlockRows(t, name, dim, Rows, "%r8", "%r23", part);
        sb.AppendLine("DONE:");
        sb.AppendLine("    ret;");
        sb.AppendLine("}");
        return new AttentionKernel(name, parameters, slot);
    }

    // The warp's partials into shared memory: (max, sum) of each of `rows` rows by lane 0 at {name}_ml[(warp · rows + g) · 2],
    // its values at {name}_o[(warp · rows + g) · dim + d]: `packed` lane l's dimensions [l · e, l · e + e) (value(g, i)),
    // else the m16n8 fragment's (value(g, j): n-block j / 2, dimension 8 · (j / 2) + 2 · c + j % 2, c = lane % 4, row g =
    // lane / 4 given by the caller as each lane's own). Then a barrier.
    private static void WarpPartials(AttentionText t, string name, int dim, int e, int rows, string warp, string lane, Func<int, int, string> value,
        Func<int, string> max, Func<int, string> sum, bool packed)
    {
        t.L($"mov.u32 %r40, {name}_ml;");
        t.L($"mov.u32 %r41, {name}_o;");
        t.L($"setp.eq.u32 %p6, {lane}, 0;");
        for (int g = 0; g < rows; g++)
        {
            t.L($"mad.lo.u32 %r42, {warp}, {rows}, {g};");
            t.L($"shl.b32 %r43, %r42, 3;");
            t.L($"add.u32 %r43, %r43, %r40;");
            t.L($"@%p6 st.shared.v2.f32 [%r43], {{{max(g)}, {sum(g)}}};");
            t.L($"mul.lo.u32 %r43, %r42, {dim};");
            t.L($"mad.lo.u32 %r43, {lane}, {e}, %r43;");
            t.L($"shl.b32 %r43, %r43, 2;");
            t.L($"add.u32 %r43, %r43, %r41;");
            for (int i = 0; i < e; i++)
            {
                t.L($"st.shared.f32 [%r43+{4 * i}], {value(g, i)};");
            }
        }

        _ = packed;
        t.L($"bar.sync 0;");
    }

    // The block's rows from its four warps' partials (WarpPartials' layout): items (row g < nrows, 32 dimensions c) a warp
    // at a time, each lane one dimension: M = the warps' largest max (none: -inf, nothing), the sum and value rescaled by
    // e^(max − M). `part`: the split's part at out[(row · splits + y) · (dim + 2)] = (M, sum, o[dim]); else y = o / sum at
    // out[row · dim + d]. Rows from `firstRow` (the block's first query row).
    private static void BlockRows(AttentionText t, string name, int dim, int rows, string nrows, string firstRow, bool part)
    {
        int chunks = dim / 32;
        t.L($"mul.lo.u32 %r44, {nrows}, {chunks};");
        t.L($"mov.u32 %r45, %tid.x;");
        t.L($"shr.u32 %r45, %r45, 5;");
        t.L($"mov.u32 %r46, %tid.x;");
        t.L($"and.b32 %r46, %r46, 31;");
        t.L($"BR:");
        t.L($"setp.ge.u32 %p7, %r45, %r44;");
        t.L($"@%p7 bra BR_END;");
        t.L($"div.u32 %r47, %r45, {chunks};");
        t.L($"rem.u32 %r48, %r45, {chunks};");
        t.L($"shl.b32 %r48, %r48, 5;");
        t.L($"add.u32 %r48, %r48, %r46;");
        t.L($"mov.f32 %f10, {NegInf};");
        for (int w = 0; w < 4; w++)
        {
            t.L($"add.u32 %r49, %r47, {w * rows};");
            t.L($"shl.b32 %r49, %r49, 3;");
            t.L($"add.u32 %r49, %r49, %r40;");
            t.L($"ld.shared.v2.f32 {{%f{20 + 2 * w}, %f{21 + 2 * w}}}, [%r49];");
            t.L($"max.f32 %f10, %f10, %f{20 + 2 * w};");
        }

        t.L($"setp.eq.f32 %p8, %f10, {NegInf};");
        t.L($"mov.f32 %f11, 0f00000000;");
        t.L($"mov.f32 %f12, 0f00000000;");
        for (int w = 0; w < 4; w++)
        {
            t.L($"sub.f32 %f13, %f{20 + 2 * w}, %f10;");
            Exp(t, "%f13", "%f13");
            t.L($"@%p8 mov.f32 %f13, 0f00000000;");
            t.L($"fma.rn.f32 %f11, %f{21 + 2 * w}, %f13, %f11;");
            t.L($"add.u32 %r49, %r47, {w * rows};");
            t.L($"mad.lo.u32 %r49, %r49, {dim}, %r48;");
            t.L($"shl.b32 %r49, %r49, 2;");
            t.L($"add.u32 %r49, %r49, %r41;");
            t.L($"ld.shared.f32 %f14, [%r49];");
            t.L($"fma.rn.f32 %f12, %f14, %f13, %f12;");
        }

        t.L($"add.u32 %r50, {firstRow}, %r47;");
        if (part)
        {
            t.L($"mov.u32 %r51, %nctaid.y;");
            t.L($"mov.u32 %r52, %ctaid.y;");
            t.L($"mad.lo.u32 %r53, %r50, %r51, %r52;");
            t.L($"mul.lo.u32 %r53, %r53, {dim + 2};");
            t.L($"mul.wide.u32 %rd30, %r53, 4;");
            t.L($"add.u64 %rd30, %rd30, %b_out;");
            t.L($"setp.eq.u32 %p9, %r48, 0;");
            t.L($"@%p9 st.global.v2.f32 [%rd30], {{%f10, %f11}};");
            t.L($"mul.wide.u32 %rd31, %r48, 4;");
            t.L($"add.u64 %rd31, %rd31, %rd30;");
            t.L($"st.global.f32 [%rd31+8], %f12;");
        }
        else
        {
            t.L($"mad.lo.u32 %r51, %r50, {dim}, %r48;");
            WriteOutput(t, "%f12", "%f11", "%r51");
        }

        t.L($"add.u32 %r45, %r45, 4;");
        t.L($"bra BR;");
        t.L($"BR_END:");
        _ = name;
    }

    // ------------------------------------------------------------------ the splits' combine

    // Decoding attention's splits combined (the part kernels' outputs): block x the query row, thread d its dimension
    // (whole warps of a row): in split order the running maximum M, sum and value rescaled as each part comes (a part of
    // no position, max -inf, adds nothing), y = o / sum.
    private static AttentionKernel Combine(StringBuilder sb, int dim, int slot)
    {
        string name = string.Create(CultureInfo.InvariantCulture, $"attn_combine_y0_d{dim}");
        string[] pointers = ["part", "out"];
        (string, string)[] scalars = [("u32", "splits")];
        int parameters = AttentionHead(sb, name, pointers, scalars, dim, 0, "");
        var t = new AttentionText(sb);
        AttentionPointers(t, pointers);
        t.L($"ld.param.u32 %r0, [p_splits];");
        t.L($"mov.u32 %r1, %ctaid.x;");
        t.L($"mov.u32 %r2, %tid.x;");
        t.L($"mul.lo.u32 %r3, %r1, %r0;");
        t.L($"mul.lo.u32 %r3, %r3, {dim + 2};");
        t.L($"mul.wide.u32 %rd1, %r3, 4;");
        t.L($"add.u64 %rd1, %rd1, %b_part;");
        t.L($"mul.wide.u32 %rd2, %r2, 4;");
        t.L($"add.u64 %rd2, %rd2, %rd1;");
        t.L($"mov.f32 %f0, {NegInf};");
        t.L($"mov.f32 %f1, 0f00000000;");
        t.L($"mov.f32 %f2, 0f00000000;");
        t.L($"mov.u32 %r4, 0;");
        t.L($"CL:");
        t.L($"setp.ge.u32 %p0, %r4, %r0;");
        t.L($"@%p0 bra CL_END;");
        t.L($"ld.global.v2.f32 {{%f3, %f4}}, [%rd1];");
        t.L($"ld.global.f32 %f5, [%rd2+8];");
        t.L($"setp.eq.f32 %p1, %f3, {NegInf};");
        t.L($"@%p1 bra CL_NEXT;");
        t.L($"max.f32 %f6, %f0, %f3;");
        t.L($"sub.f32 %f7, %f0, %f6;");
        Exp(t, "%f7", "%f7");
        t.L($"sub.f32 %f8, %f3, %f6;");
        Exp(t, "%f8", "%f8");
        t.L($"mul.f32 %f1, %f1, %f7;");
        t.L($"fma.rn.f32 %f1, %f4, %f8, %f1;");
        t.L($"mul.f32 %f2, %f2, %f7;");
        t.L($"fma.rn.f32 %f2, %f5, %f8, %f2;");
        t.L($"mov.f32 %f0, %f6;");
        t.L($"CL_NEXT:");
        t.L($"add.u64 %rd1, %rd1, {4 * (dim + 2)};");
        t.L($"add.u64 %rd2, %rd2, {4 * (dim + 2)};");
        t.L($"add.u32 %r4, %r4, 1;");
        t.L($"bra CL;");
        t.L($"CL_END:");
        t.L($"mad.lo.u32 %r5, %r1, {dim}, %r2;");
        WriteOutput(t, "%f2", "%f1", "%r5");
        sb.AppendLine("    ret;");
        sb.AppendLine("}");
        return new AttentionKernel(name, parameters, slot);
    }

    // ------------------------------------------------------------------ the float16 cache's write

    // Keys and values [heads, steps, dim] (float32) rounded to float16 into the caches [heads, cap, dim / 2 words] at slots
    // pos + s (past the capacity: not written): thread i a pair of values, the keys' pairs first, then the values'.
    private static AttentionKernel HalfWrite(StringBuilder sb, int dim)
    {
        string name = string.Create(CultureInfo.InvariantCulture, $"kv_write_h_d{dim}");
        string[] pointers = ["keys", "values", "ckeys", "cvalues", "pos"];
        (string, string)[] scalars = [("u32", "heads"), ("u32", "steps"), ("u32", "cap")];
        int parameters = AttentionHead(sb, name, pointers, scalars, 0, 0, "");
        var t = new AttentionText(sb);
        AttentionPointers(t, pointers);
        int pairs = dim / 2;
        t.L($"ld.param.u32 %r0, [p_heads];");
        t.L($"ld.param.u32 %r1, [p_steps];");
        t.L($"ld.param.u32 %r2, [p_cap];");
        t.L($"ld.param.u32 %r3, [p_n];");
        t.L($"mov.u32 %r4, %ctaid.x;");
        t.L($"mov.u32 %r5, %ntid.x;");
        t.L($"mov.u32 %r6, %tid.x;");
        t.L($"mad.lo.u32 %r4, %r4, %r5, %r6;");
        t.L($"setp.ge.u32 %p0, %r4, %r3;");
        t.L($"@%p0 bra DONE;");
        t.L($"shr.u32 %r7, %r3, 1;");
        t.L($"setp.ge.u32 %p1, %r4, %r7;");
        t.L($"@%p1 sub.u32 %r4, %r4, %r7;");
        t.L($"selp.b64 %rd1, %b_values, %b_keys, %p1;");
        t.L($"selp.b64 %rd2, %b_cvalues, %b_ckeys, %p1;");
        t.L($"rem.u32 %r8, %r4, {pairs};");
        t.L($"div.u32 %r9, %r4, {pairs};");
        t.L($"rem.u32 %r10, %r9, %r1;");
        t.L($"div.u32 %r11, %r9, %r1;");
        t.L($"ld.global.f32 %f0, [%b_pos];");
        t.L($"cvt.rzi.u32.f32 %r12, %f0;");
        t.L($"add.u32 %r12, %r12, %r10;");
        t.L($"setp.ge.u32 %p2, %r12, %r2;");
        t.L($"@%p2 bra DONE;");
        t.L($"mul.wide.u32 %rd3, %r4, 8;");
        t.L($"add.u64 %rd3, %rd3, %rd1;");
        t.L($"ld.global.v2.f32 {{%f1, %f2}}, [%rd3];");
        t.L($"cvt.rn.f16.f32 %h0, %f1;");
        t.L($"cvt.rn.f16.f32 %h1, %f2;");
        t.L($"mov.b32 %r13, {{%h0, %h1}};");
        t.L($"mad.lo.u32 %r14, %r11, %r2, %r12;");
        t.L($"mad.lo.u32 %r14, %r14, {pairs}, %r8;");
        t.L($"mul.wide.u32 %rd4, %r14, 4;");
        t.L($"add.u64 %rd4, %rd4, %rd2;");
        t.L($"st.global.b32 [%rd4], %r13;");
        sb.AppendLine("DONE:");
        sb.AppendLine("    ret;");
        sb.AppendLine("}");
        return new AttentionKernel(name, parameters, HalfWriteSlot);
    }

    // ------------------------------------------------------------------ tensor cores: fragments

    // hi, lo = x0, x1 as two float16 terms each (hi = x rounded, lo = the rest rounded): the low half of each word x0's.
    private static void SplitHalf(AttentionText t, string x0, string x1, string hi, string lo)
    {
        t.L($"cvt.rn.f16x2.f32 {hi}, {x1}, {x0};");
        t.L($"mov.b32 {{%h2, %h3}}, {hi};");
        t.L($"cvt.f32.f16 %f56, %h2;");
        t.L($"cvt.f32.f16 %f57, %h3;");
        t.L($"sub.f32 %f56, {x0}, %f56;");
        t.L($"sub.f32 %f57, {x1}, %f57;");
        t.L($"cvt.rn.f16x2.f32 {lo}, %f57, %f56;");
    }

    // h, m, l = x0, x1 as three bfloat16 terms each, exactly (8 + 8 + 8 bits: a float32's 24): each term the rest rounded.
    private static void SplitBrain(AttentionText t, string x0, string x1, string h, string m, string l)
    {
        t.L($"cvt.rn.bf16x2.f32 {h}, {x1}, {x0};");
        t.L($"shl.b32 %r60, {h}, 16;");
        t.L($"and.b32 %r61, {h}, 0xFFFF0000;");
        t.L($"mov.b32 %f56, %r60;");
        t.L($"mov.b32 %f57, %r61;");
        t.L($"sub.f32 %f56, {x0}, %f56;");
        t.L($"sub.f32 %f57, {x1}, %f57;");
        t.L($"cvt.rn.bf16x2.f32 {m}, %f57, %f56;");
        t.L($"shl.b32 %r60, {m}, 16;");
        t.L($"and.b32 %r61, {m}, 0xFFFF0000;");
        t.L($"mov.b32 %f58, %r60;");
        t.L($"mov.b32 %f59, %r61;");
        t.L($"sub.f32 %f56, %f56, %f58;");
        t.L($"sub.f32 %f57, %f57, %f59;");
        t.L($"cvt.rn.bf16x2.f32 {l}, %f57, %f56;");
    }

    // A word of four int8 codes as two float16 pairs, exactly: lo = (code 0, code 1), hi = (code 2, code 3), each a register's
    // low half then its high half. Each byte's sign bit flipped (code + 128, 0 .. 255) is put as the low byte of a float16
    // of exponent 1024's (0x64XX = 1024 + it) by a byte permute, then 1152 subtracted (MmaDecode's codes; %cflip, %chigh
    // and %cbias its constants, %cw1 its scratch).
    private static void WidenCodes(AttentionText t, string word, string lo, string hi)
    {
        t.L($"xor.b32 %cw1, {word}, %cflip;");
        t.L($"prmt.b32 {lo}, %cw1, %chigh, 0x4140;");
        t.L($"prmt.b32 {hi}, %cw1, %chigh, 0x4342;");
        t.L($"sub.f16x2 {lo}, {lo}, %cbias;");
        t.L($"sub.f16x2 {hi}, {hi}, %cbias;");
    }

    // Group `g`'s scale of the int8 row at byte address `address` into `target` (a float16 scale widened), under
    // `predicate` where one is given (the target then keeps its value where it is false).
    private static void CodeScale(AttentionText t, CodeScales scales, string target, string address, int g, string? predicate)
    {
        string on = predicate is null ? "" : "@" + predicate + " ";
        if (scales.Half)
        {
            t.L($"{on}ld.global.nc.b16 %h20, [{address}+{2 * g}];");
            t.L($"{on}cvt.f32.f16 {target}, %h20;");
        }
        else
        {
            t.L($"{on}ld.global.nc.f32 {target}, [{address}+{4 * g}];");
        }
    }

    // The scales of the lane's four score columns (positions pb + 8h + 2c, + 1 for h = 0, 1, each within the split's last
    // r34) of the rows of `rowBytes` from `rows` (the head's first): every group's into `prefix`{4g + i}, i = 2h + j; with `norms`, each
    // times its group's (`norms`{g}).
    private static void CodeScalesAt(AttentionText t, CodeScales scales, int groups, int rowBytes, string prefix, string rows, string? norms)
    {
        for (int h = 0; h < 2; h++)
        {
            for (int j = 0; j < 2; j++)
            {
                int i = 2 * h + j;
                t.L($"shl.b32 %r50, %r31, 1;");
                t.L($"add.u32 %r50, %r50, %r26;");
                t.L($"add.u32 %r50, %r50, {8 * h + j};");
                t.L($"min.u32 %r50, %r50, %r34;");
                t.L($"mul.wide.u32 %rd20, %r50, {rowBytes};");
                t.L($"add.u64 %rd20, %rd20, {rows};");
                for (int g = 0; g < groups; g++)
                {
                    string target = string.Create(CultureInfo.InvariantCulture, $"{prefix}{4 * g + i}");
                    CodeScale(t, scales, target, "%rd20", g, null);
                    if (norms is not null)
                    {
                        t.L($"mul.f32 {target}, {target}, {norms}{g};");
                    }
                }
            }
        }
    }

    private static void Mma(AttentionText t, bool half, string d, string a0, string a1, string a2, string a3, string b0, string b1, string? c = null)
    {
        string kind = half ? "f16.f16" : "bf16.bf16";
        t.L($"mma.sync.aligned.m16n8k16.row.col.f32.{kind}.f32 {d}, {{{a0}, {a1}, {a2}, {a3}}}, {{{b0}, {b1}}}, {c ?? d};");
    }

    // ------------------------------------------------------------------ tensor cores: decoding over a float16 cache

    // Decoding attention on the tensor cores over a float16 cache (K2's structure): block (x, y) takes the query rows r0 ..
    // r0 + 7 of cache head x / zb (as the SIMT kernel) as rows 0-7 of an m16 tile (rows 8-15 zero), over split y's chunk
    // (the rows' range in equal chunks, rounded up to the block's turn of 64 positions); warp w takes 16 positions from
    // 16 · w a turn of 64. S = Q Kᵀ by mma m16n8k16 f16 -> f32, Q (scaled) the A operand in 2 float16 terms, K read
    // straight as B (a position's two dimensions a 32-bit word); online softmax in float32, a row's four lanes by
    // butterflies; P = e^(S − m) in 2 float16 terms is the A operand of O = P V as the C fragment stands; V the B operand,
    // its 8x8 blocks transposed in registers by movmatrix. The warps' partials through shared memory (BlockRows' layout),
    // then: cluster 0 (`part`) the split's part; cluster 1 y written by the block; cluster c > 1 the splits of a cache head
    // are one cluster (grid y = c), each block's combined rows left in its shared memory and combined by the cluster's
    // blocks through distributed shared memory (mapa, ld.shared::cluster) between cluster barriers, y written.
    //
    // `codes` (AttentionStoredTensor): a cache of int8 rows (their scales, one a row or one a group of 16 or 32 values, then
    // the codes: KeyValueLayouts' int8 rows) on the same tensor cores. A lane's four codes of a tile are one 32-bit word,
    // widened to float16 in registers (WidenCodes: each code exactly), so a tile's k is taken in the order the words hold
    // its dimensions: a lane's B words (k 2c, 2c + 1 and 2c + 8, 2c + 9) are dimensions 16t + 4c .. + 3, and Q's A words the
    // same dimensions (the sum over a tile's 16 the same). The key scales: a group's tiles summed apart, each position's
    // scale of the group times that sum added to its score (one group: the score times the row's scale). The value scales:
    // a group's output blocks take the weights times each position's scale of the group (the weights' sum l without it), as
    // the SIMT lane applies them; each group's scales first brought under the split's largest one's power of two (2^-E:
    // each weight within [0, 2), as a float16 cache's weights, so its two float16 terms keep their precision whatever the
    // values' magnitude) and the split's o multiplied by 2^E after its loop, both exact. V's words of two 8-dimension blocks
    // are one load (dimensions 16m + 4c .. + 3: blocks 2m's columns 2c, 2c + 1 and 2m + 1's), so O's block n holds
    // dimensions 16 · (n / 2) + 2 · (n mod 2) + 4c, + 1, written to their place.
    private static AttentionKernel MmaDecode(StringBuilder sb, int dim, int cluster, bool part, int slot, CodeScales? codes = null)
    {
        const int Rows = AttentionDecodeRows;
        bool coded = codes is not null;
        var cs = codes.GetValueOrDefault();
        int tiles = dim / 16, blocks = dim / 8, rowBytes = coded ? cs.RowBytes(dim) : 2 * dim, codesAt = coded ? cs.CodesAt(dim) : 0;
        int groups = coded ? cs.Groups(dim) : 1, groupTiles = tiles / groups, groupBlocks = blocks / groups;
        string name = string.Create(CultureInfo.InvariantCulture, $"attn_mma_{(coded ? "q" + cs.Tag : "h")}{(part ? "_part" : $"_c{cluster}_y0")}_d{dim}");
        string[] pointers = ["q", "keys", "values", "pos", "out"];
        (string, string)[] scalars = [("u32", "rph"), ("u32", "steps"), ("u32", "cap"), ("f32", "scale")];
        string registers = string.Create(CultureInfo.InvariantCulture, $"""
                .reg .b32 %qh<{2 * tiles}>;
                .reg .b32 %ql<{2 * tiles}>;
                .reg .f32 %o<{4 * blocks}>;
                .reg .f32 %s<8>;
                .reg .b32 %kw<{4 * tiles}>;
                .reg .b32 %vw<{2 * blocks}>;
                .reg .b32 %vt<2>;
                .reg .b32 %zero;
                .reg .b32 %ph<2>;
                .reg .b32 %pl<2>;
                .reg .f32 %pr<4>;
                .shared .align 16 .f32 {name}_ml[{4 * Rows * 2}];
                .shared .align 16 .f32 {name}_o[{4 * Rows * dim}];
            """) + (cluster > 1 ? string.Create(CultureInfo.InvariantCulture, $"\n    .shared .align 16 .f32 {name}_bp[{Rows * (dim + 2)}];") : "")
            + (coded ? string.Create(CultureInfo.InvariantCulture, $"""

                .reg .f32 %ksc<{4 * groups}>;
                .reg .f32 %vsc<{4 * groups}>;
                .reg .f32 %vnorm<{groups}>;
                .reg .f32 %vback<{groups}>;
                .reg .f32 %ta<4>;
                .reg .f32 %pg<4>;
                .reg .b32 %cw<2>;
                .reg .b32 %cflip;
                .reg .b32 %chigh;
                .reg .b32 %cbias;
            """) : "");
        int parameters = AttentionHead(sb, name, pointers, scalars, AttentionThreads, cluster, registers);
        var t = new AttentionText(sb);
        AttentionPointers(t, pointers);
        t.L($"mov.b32 %zero, 0;");
        t.L($"ld.param.u32 %r3, [p_rph];");
        t.L($"ld.param.u32 %r9, [p_steps];");
        t.L($"ld.param.u32 %r10, [p_cap];");
        t.L($"ld.param.f32 %f0, [p_scale];");
        t.L($"mov.u32 %r0, %tid.x;");
        t.L($"and.b32 %r1, %r0, 31;");
        t.L($"shr.u32 %r2, %r0, 5;");
        t.L($"shr.u32 %r30, %r1, 2;");                                        // g: the lane's tile row
        t.L($"and.b32 %r31, %r1, 3;");                                        // c
        t.L($"add.u32 %r4, %r3, {Rows - 1};");
        t.L($"shr.u32 %r4, %r4, 3;");
        t.L($"mov.u32 %r5, %ctaid.x;");
        t.L($"div.u32 %r6, %r5, %r4;");
        t.L($"rem.u32 %r7, %r5, %r4;");
        t.L($"shl.b32 %r7, %r7, 3;");
        t.L($"sub.u32 %r8, %r3, %r7;");
        t.L($"min.u32 %r8, %r8, {Rows};");
        t.L($"mov.u32 %r12, %nctaid.y;");
        t.L($"mov.u32 %r13, %ctaid.y;");
        t.L($"ld.global.f32 %f2, [%b_pos];");
        t.L($"cvt.rzi.u32.f32 %r14, %f2;");
        t.L($"sub.u32 %r15, %r10, 1;");
        // The lane's row limit (0 past the block's rows) and the block's largest.
        t.L($"add.u32 %r18, %r7, %r30;");
        t.L($"rem.u32 %r18, %r18, %r9;");
        t.L($"add.u32 %r18, %r18, %r14;");
        t.L($"min.u32 %r18, %r18, %r15;");
        t.L($"add.u32 %r32, %r18, 1;");
        t.L($"setp.lt.u32 %p10, %r30, %r8;");
        t.L($"selp.b32 %r32, %r32, 0, %p10;");
        t.L($"mov.u32 %r16, %r32;");
        foreach (int lanes in new[] { 16, 8, 4, 2, 1 })
        {
            t.L($"shfl.sync.bfly.b32 %r17, %r16, {lanes}, 31, 0xffffffff;");
            t.L($"max.u32 %r16, %r16, %r17;");
        }

        t.L($"add.u32 %r19, %r16, %r12;");
        t.L($"sub.u32 %r19, %r19, 1;");
        t.L($"div.u32 %r19, %r19, %r12;");
        t.L($"add.u32 %r19, %r19, 63;");
        t.L($"and.b32 %r19, %r19, 0xFFFFFFC0;");
        t.L($"mul.lo.u32 %r20, %r13, %r19;");
        t.L($"add.u32 %r21, %r20, %r19;");
        t.L($"min.u32 %r21, %r21, %r16;");
        t.L($"mul.lo.u32 %r22, %r6, %r10;");
        t.L($"mad.lo.u32 %r23, %r6, %r3, %r7;");
        // Q fragments: dims 16t + 2c, +1 (a0) and 16t + 8 + 2c, +1 (a2) of the lane's row, scaled, 2 float16 terms (codes:
        // dims 16t + 4c, +1 and 16t + 4c + 2, +3, the order a word of codes holds them).
        t.L($"add.u32 %r24, %r23, %r30;");
        t.L($"mul.lo.u32 %r24, %r24, {dim};");
        t.L($"shl.b32 %r25, %r31, {(coded ? 2 : 1)};");
        t.L($"add.u32 %r24, %r24, %r25;");
        t.L($"mul.wide.u32 %rd1, %r24, 4;");
        t.L($"add.u64 %rd1, %rd1, %b_q;");
        for (int k = 0; k < tiles; k++)
        {
            t.L($"mov.f32 %f3, 0f00000000;");
            t.L($"mov.f32 %f4, 0f00000000;");
            t.L($"mov.f32 %f5, 0f00000000;");
            t.L($"mov.f32 %f6, 0f00000000;");
            if (coded)
            {
                t.L($"@%p10 ld.global.v4.f32 {{%f3, %f4, %f5, %f6}}, [%rd1+{64 * k}];");
            }
            else
            {
                t.L($"@%p10 ld.global.v2.f32 {{%f3, %f4}}, [%rd1+{64 * k}];");
                t.L($"@%p10 ld.global.v2.f32 {{%f5, %f6}}, [%rd1+{64 * k + 32}];");
            }

            for (int i = 3; i <= 6; i++)
            {
                t.L($"mul.f32 %f{i}, %f{i}, %f0;");
            }

            SplitHalf(t, "%f3", "%f4", string.Create(CultureInfo.InvariantCulture, $"%qh{2 * k}"), string.Create(CultureInfo.InvariantCulture, $"%ql{2 * k}"));
            SplitHalf(t, "%f5", "%f6", string.Create(CultureInfo.InvariantCulture, $"%qh{2 * k + 1}"), string.Create(CultureInfo.InvariantCulture, $"%ql{2 * k + 1}"));
        }

        for (int j = 0; j < 4 * blocks; j++)
        {
            t.L($"mov.f32 %o{j}, 0f00000000;");
        }

        t.L($"mov.f32 %f8, {F(-1e30f)};");                                     // m (finite: a row with no position keeps it, nothing NaN)
        t.L($"mov.f32 %f9, 0f00000000;");                                      // l
        // Lane byte offsets: K words 8t + c (b0) and 8t + 4 + c (b1) of a row; V words 4n + c.
        t.L($"mul.wide.u32 %rd2, %r31, 4;");
        t.L($"mul.wide.u32 %rd3, %r22, {rowBytes};");
        t.L($"add.u64 %rd4, %rd3, %b_keys;");
        t.L($"add.u64 %rd5, %rd3, %b_values;");
        if (coded)
        {
            t.L($"mov.b32 %cflip, 0x80808080;");
            t.L($"mov.b32 %chigh, 0x64646464;");
            t.L($"mov.b32 %cbias, 0x64806480;");                              // float16 1152, twice
            // Each group's largest value scale over the split (positions r20 + 32i + lane, the warp's by shuffles; every
            // warp the same): %vnorm its power of two's inverse 2^-E, %vback 2^E (0 where every scale is 0: o is 0).
            for (int g = 0; g < groups; g++)
            {
                t.L($"mov.f32 %vback{g}, 0f00000000;");
            }

            t.L($"mov.u32 %r53, %r20;");
            t.L($"VM:");
            t.L($"setp.ge.u32 %p20, %r53, %r21;");
            t.L($"@%p20 bra.uni VM_END;");
            t.L($"add.u32 %r54, %r53, %r1;");
            t.L($"setp.lt.u32 %p21, %r54, %r21;");
            t.L($"mul.wide.u32 %rd23, %r54, {rowBytes};");
            t.L($"add.u64 %rd23, %rd23, %rd5;");
            for (int g = 0; g < groups; g++)
            {
                t.L($"mov.f32 %pg0, 0f00000000;");
                CodeScale(t, cs, "%pg0", "%rd23", g, "%p21");
                t.L($"abs.f32 %pg0, %pg0;");
                t.L($"max.f32 %vback{g}, %vback{g}, %pg0;");
            }

            t.L($"add.u32 %r53, %r53, 32;");
            t.L($"bra.uni VM;");
            t.L($"VM_END:");
            for (int g = 0; g < groups; g++)
            {
                foreach (int lanes in new[] { 16, 8, 4, 2, 1 })
                {
                    t.L($"shfl.sync.bfly.b32 %pg0, %vback{g}, {lanes}, 31, 0xffffffff;");
                    t.L($"max.f32 %vback{g}, %vback{g}, %pg0;");
                }

                t.L($"mov.b32 %r54, %vback{g};");
                t.L($"and.b32 %r54, %r54, 0x7F800000;");
                t.L($"mov.b32 %vback{g}, %r54;");
                t.L($"sub.u32 %r54, 0x7F000000, %r54;");
                t.L($"mov.b32 %vnorm{g}, %r54;");
            }
        }

        t.L($"shl.b32 %r33, %r2, 4;");
        t.L($"add.u32 %r26, %r20, %r33;");
        t.L($"ML:");
        t.L($"setp.ge.u32 %p3, %r26, %r21;");
        t.L($"@%p3 bra ML_END;");
        t.L($"sub.u32 %r34, %r21, 1;");
        for (int h = 0; h < 2; h++)
        {
            t.L($"add.u32 %r35, %r26, {8 * h};");
            t.L($"add.u32 %r35, %r35, %r30;");
            t.L($"min.u32 %r35, %r35, %r34;");
            t.L($"mul.wide.u32 %rd6, %r35, {rowBytes};");
            t.L($"add.u64 %rd6, %rd6, %rd4;");
            t.L($"add.u64 %rd6, %rd6, %rd2;");
            for (int k = 0; k < tiles; k++)
            {
                string b0 = string.Create(CultureInfo.InvariantCulture, $"%kw{h * 2 * tiles + 2 * k}"), b1 = string.Create(CultureInfo.InvariantCulture, $"%kw{h * 2 * tiles + 2 * k + 1}");
                if (coded)
                {
                    t.L($"ld.global.nc.b32 %cw0, [%rd6+{codesAt + 16 * k}];");
                    WidenCodes(t, "%cw0", b0, b1);
                }
                else
                {
                    t.L($"ld.global.nc.b32 {b0}, [%rd6+{32 * k}];");
                    t.L($"ld.global.nc.b32 {b1}, [%rd6+{32 * k + 16}];");
                }
            }
        }

        // (codes: the key scales of the lane's score columns, positions pb + 8h + 2c, + 1, each within the split's last)
        if (coded)
        {
            CodeScalesAt(t, cs, groups, rowBytes, "%ksc", "%rd4", null);
        }

        for (int h = 0; h < 2; h++)
        {
            t.L($"add.u32 %r35, %r26, {8 * h};");
            t.L($"add.u32 %r35, %r35, %r30;");
            t.L($"min.u32 %r35, %r35, %r34;");
            t.L($"mul.wide.u32 %rd7, %r35, {rowBytes};");
            t.L($"add.u64 %rd7, %rd7, %rd5;");
            t.L($"add.u64 %rd7, %rd7, %rd2;");
            if (coded)
            {
                // A word of codes a tile: blocks 2m's columns 2c, 2c + 1 and 2m + 1's (dimensions 16m + 4c .. + 3).
                for (int m = 0; m < tiles; m++)
                {
                    t.L($"ld.global.nc.b32 %cw0, [%rd7+{codesAt + 16 * m}];");
                    WidenCodes(t, "%cw0", string.Create(CultureInfo.InvariantCulture, $"%vw{2 * (2 * m) + h}"),
                        string.Create(CultureInfo.InvariantCulture, $"%vw{2 * (2 * m + 1) + h}"));
                }
            }
            else
            {
                for (int n = 0; n < blocks; n++)
                {
                    t.L($"ld.global.nc.b32 %vw{2 * n + h}, [%rd7+{16 * n}];");
                }
            }
        }

        for (int h = 0; h < 2; h++)
        {
            for (int j = 0; j < 4; j++)
            {
                t.L($"mov.f32 %s{4 * h + j}, 0f00000000;");
            }

            // (codes: a group's tiles into a sum of their own, added to the scores times each position's key scale of the
            // group; one group: the scores times the row's scale below)
            for (int g = 0; g < groups; g++)
            {
                bool own = groups > 1;
                if (own)
                {
                    for (int j = 0; j < 4; j++)
                    {
                        t.L($"mov.f32 %ta{j}, 0f00000000;");
                    }
                }

                string d = own ? "{%ta0, %ta1, %ta2, %ta3}" : string.Create(CultureInfo.InvariantCulture, $"{{%s{4 * h}, %s{4 * h + 1}, %s{4 * h + 2}, %s{4 * h + 3}}}");
                for (int k = g * groupTiles; k < (g + 1) * groupTiles; k++)
                {
                    string b0 = string.Create(CultureInfo.InvariantCulture, $"%kw{h * 2 * tiles + 2 * k}"), b1 = string.Create(CultureInfo.InvariantCulture, $"%kw{h * 2 * tiles + 2 * k + 1}");
                    Mma(t, true, d, string.Create(CultureInfo.InvariantCulture, $"%qh{2 * k}"), "%zero", string.Create(CultureInfo.InvariantCulture, $"%qh{2 * k + 1}"), "%zero", b0, b1);
                    Mma(t, true, d, string.Create(CultureInfo.InvariantCulture, $"%ql{2 * k}"), "%zero", string.Create(CultureInfo.InvariantCulture, $"%ql{2 * k + 1}"), "%zero", b0, b1);
                }

                if (own)
                {
                    t.L($"fma.rn.f32 %s{4 * h}, %ta0, %ksc{4 * g + 2 * h}, %s{4 * h};");
                    t.L($"fma.rn.f32 %s{4 * h + 1}, %ta1, %ksc{4 * g + 2 * h + 1}, %s{4 * h + 1};");
                }
            }
        }

        if (coded)
        {
            if (groups == 1)
            {
                foreach (var (s, i) in new[] { ("%s0", 0), ("%s1", 1), ("%s4", 2), ("%s5", 3) })
                {
                    t.L($"mul.f32 {s}, {s}, %ksc{i};");                         // the row's key scale, once
                }
            }

            // The value scales of the same positions, each under its group's power of two.
            CodeScalesAt(t, cs, groups, rowBytes, "%vsc", "%rd5", "%vnorm");
        }

        // The lane's four scores: positions pb + 2c, +1 (s0, s1) and pb + 8 + 2c, +1 (s4, s5), masked past the split's end or the row's limit.
        string[] score = ["%s0", "%s1", "%s4", "%s5"];
        int[] offset = [0, 1, 8, 9];
        t.L($"shl.b32 %r36, %r31, 1;");
        t.L($"add.u32 %r36, %r36, %r26;");
        t.L($"min.u32 %r37, %r21, %r32;");
        t.L($"mov.f32 %f10, %f8;");
        for (int i = 0; i < 4; i++)
        {
            t.L($"add.u32 %r38, %r36, {offset[i]};");
            t.L($"setp.lt.u32 %p{11 + i}, %r38, %r37;");
            t.L($"selp.f32 {score[i]}, {score[i]}, {F(-1e30f)}, %p{11 + i};");
            t.L($"max.f32 %f10, %f10, {score[i]};");
        }

        foreach (int lanes in new[] { 1, 2 })
        {
            t.L($"shfl.sync.bfly.b32 %f11, %f10, {lanes}, 31, 0xffffffff;");
            t.L($"max.f32 %f10, %f10, %f11;");
        }

        t.L($"sub.f32 %f12, %f8, %f10;");
        Exp(t, "%f12", "%f12");
        t.L($"mov.f32 %f13, 0f00000000;");
        for (int i = 0; i < 4; i++)
        {
            t.L($"sub.f32 %pr{i}, {score[i]}, %f10;");
            Exp(t, string.Create(CultureInfo.InvariantCulture, $"%pr{i}"), string.Create(CultureInfo.InvariantCulture, $"%pr{i}"));
            t.L($"selp.f32 %pr{i}, %pr{i}, 0f00000000, %p{11 + i};");
            t.L($"add.f32 %f13, %f13, %pr{i};");
        }

        foreach (int lanes in new[] { 1, 2 })
        {
            t.L($"shfl.sync.bfly.b32 %f11, %f13, {lanes}, 31, 0xffffffff;");
            t.L($"add.f32 %f13, %f13, %f11;");
        }

        t.L($"fma.rn.f32 %f9, %f9, %f12, %f13;");
        t.L($"mov.f32 %f8, %f10;");
        // (codes: a group's blocks take the weights times each position's value scale of the group, the sum l without it)
        for (int g = 0; g < groups; g++)
        {
            string[] w = coded ? ["%pg0", "%pg1", "%pg2", "%pg3"] : ["%pr0", "%pr1", "%pr2", "%pr3"];
            if (coded)
            {
                for (int i = 0; i < 4; i++)
                {
                    t.L($"mul.f32 %pg{i}, %pr{i}, %vsc{4 * g + i};");
                }
            }

            SplitHalf(t, w[0], w[1], "%ph0", "%pl0");
            SplitHalf(t, w[2], w[3], "%ph1", "%pl1");
            for (int n = g * groupBlocks; n < (g + 1) * groupBlocks; n++)
            {
                t.L($"mul.f32 %o{4 * n}, %o{4 * n}, %f12;");
                t.L($"mul.f32 %o{4 * n + 1}, %o{4 * n + 1}, %f12;");
                t.L($"movmatrix.sync.aligned.m8n8.trans.b16 %vt0, %vw{2 * n};");
                t.L($"movmatrix.sync.aligned.m8n8.trans.b16 %vt1, %vw{2 * n + 1};");
                string d = string.Create(CultureInfo.InvariantCulture, $"{{%o{4 * n}, %o{4 * n + 1}, %o{4 * n + 2}, %o{4 * n + 3}}}");
                Mma(t, true, d, "%ph0", "%zero", "%ph1", "%zero", "%vt0", "%vt1");
                Mma(t, true, d, "%pl0", "%zero", "%pl1", "%zero", "%vt0", "%vt1");
            }
        }

        t.L($"add.u32 %r26, %r26, 64;");
        t.L($"bra ML;");
        t.L($"ML_END:");
        if (coded)
        {
            for (int n = 0; n < blocks; n++)
            {
                t.L($"mul.f32 %o{4 * n}, %o{4 * n}, %vback{n / groupBlocks};");     // (the value scales' powers of two back)
                t.L($"mul.f32 %o{4 * n + 1}, %o{4 * n + 1}, %vback{n / groupBlocks};");
            }
        }

        // The warps' partials: lane (g, c) holds row g's dimensions 8n + 2c, +1 (codes: 16 · (n / 2) + 2 · (n mod 2) + 4c, + 1).
        t.L($"mov.u32 %r40, {name}_ml;");
        t.L($"mov.u32 %r41, {name}_o;");
        t.L($"setp.eq.u32 %p6, %r31, 0;");
        t.L($"mad.lo.u32 %r42, %r2, {Rows}, %r30;");
        t.L($"shl.b32 %r43, %r42, 3;");
        t.L($"add.u32 %r43, %r43, %r40;");
        t.L($"@%p6 st.shared.v2.f32 [%r43], {{%f8, %f9}};");
        t.L($"mul.lo.u32 %r43, %r42, {dim};");
        t.L($"shl.b32 %r44, %r31, {(coded ? 2 : 1)};");
        t.L($"add.u32 %r43, %r43, %r44;");
        t.L($"shl.b32 %r43, %r43, 2;");
        t.L($"add.u32 %r43, %r43, %r41;");
        for (int n = 0; n < blocks; n++)
        {
            int at = coded ? 64 * (n / 2) + 8 * (n % 2) : 32 * n;
            t.L($"st.shared.v2.f32 [%r43+{at}], {{%o{4 * n}, %o{4 * n + 1}}};");
        }

        t.L($"bar.sync 0;");
        if (cluster <= 1)
        {
            BlockRows(t, name, dim, Rows, "%r8", "%r23", part);
        }
        else
        {
            ClusterRows(t, name, dim, Rows, cluster);
        }

        sb.AppendLine("DONE:");
        sb.AppendLine("    ret;");
        sb.AppendLine("}");
        return new AttentionKernel(name, parameters, slot);
    }

    // The block's rows (BlockRows' sums) left in its shared memory at {name}_bp[g · (dim + 2)] = (M, sum, o[dim]), then
    // the cluster's blocks (the splits of the cache head) combine them through distributed shared memory: block rank r
    // takes items (row, 32 dimensions) r, r + c, ..., a warp each, every block's (M, sum, o) read where it lies, in split
    // order; y = o / sum. Cluster barriers before the reads and after them (no block's shared memory is left while another
    // reads it).
    private static void ClusterRows(AttentionText t, string name, int dim, int rows, int cluster)
    {
        int chunks = dim / 32;
        // Every row of the tile (rows past the block's have no position: M -1e30, sum 0).
        t.L($"mov.u32 %r39, {name}_bp;");
        t.L($"mov.u32 %r45, %tid.x;");
        t.L($"BP:");
        t.L($"setp.ge.u32 %p7, %r45, {rows * dim};");
        t.L($"@%p7 bra BP_END;");
        t.L($"div.u32 %r47, %r45, {dim};");
        t.L($"rem.u32 %r48, %r45, {dim};");
        t.L($"mov.f32 %f10, {NegInf};");
        for (int w = 0; w < 4; w++)
        {
            t.L($"add.u32 %r49, %r47, {w * rows};");
            t.L($"shl.b32 %r49, %r49, 3;");
            t.L($"add.u32 %r49, %r49, %r40;");
            t.L($"ld.shared.v2.f32 {{%f{20 + 2 * w}, %f{21 + 2 * w}}}, [%r49];");
            t.L($"max.f32 %f10, %f10, %f{20 + 2 * w};");
        }

        t.L($"mov.f32 %f11, 0f00000000;");
        t.L($"mov.f32 %f12, 0f00000000;");
        for (int w = 0; w < 4; w++)
        {
            t.L($"sub.f32 %f13, %f{20 + 2 * w}, %f10;");
            Exp(t, "%f13", "%f13");
            t.L($"fma.rn.f32 %f11, %f{21 + 2 * w}, %f13, %f11;");
            t.L($"add.u32 %r49, %r47, {w * rows};");
            t.L($"mad.lo.u32 %r49, %r49, {dim}, %r48;");
            t.L($"shl.b32 %r49, %r49, 2;");
            t.L($"add.u32 %r49, %r49, %r41;");
            t.L($"ld.shared.f32 %f14, [%r49];");
            t.L($"fma.rn.f32 %f12, %f14, %f13, %f12;");
        }

        t.L($"mul.lo.u32 %r50, %r47, {dim + 2};");
        t.L($"shl.b32 %r50, %r50, 2;");
        t.L($"add.u32 %r50, %r50, %r39;");
        t.L($"setp.eq.u32 %p9, %r48, 0;");
        t.L($"@%p9 st.shared.v2.f32 [%r50], {{%f10, %f11}};");
        t.L($"shl.b32 %r51, %r48, 2;");
        t.L($"add.u32 %r51, %r51, %r50;");
        t.L($"st.shared.f32 [%r51+8], %f12;");
        t.L($"add.u32 %r45, %r45, {AttentionThreads};");
        t.L($"bra BP;");
        t.L($"BP_END:");
        t.L($"barrier.cluster.arrive.release.aligned;");
        t.L($"barrier.cluster.wait.acquire.aligned;");
        t.L($"mov.u32 %r52, %cluster_ctarank;");
        t.L($"mul.lo.u32 %r44, %r8, {chunks};");
        t.L($"mov.u32 %r45, %tid.x;");
        t.L($"shr.u32 %r45, %r45, 5;");
        t.L($"mad.lo.u32 %r45, %r45, {cluster}, %r52;");
        t.L($"mov.u32 %r46, %tid.x;");
        t.L($"and.b32 %r46, %r46, 31;");
        t.L($"CR:");
        t.L($"setp.ge.u32 %p7, %r45, %r44;");
        t.L($"@%p7 bra CR_END;");
        t.L($"div.u32 %r47, %r45, {chunks};");
        t.L($"rem.u32 %r48, %r45, {chunks};");
        t.L($"shl.b32 %r48, %r48, 5;");
        t.L($"add.u32 %r48, %r48, %r46;");
        t.L($"mul.lo.u32 %r50, %r47, {dim + 2};");
        t.L($"shl.b32 %r50, %r50, 2;");
        t.L($"add.u32 %r50, %r50, %r39;");
        t.L($"shl.b32 %r51, %r48, 2;");
        t.L($"add.u32 %r51, %r51, %r50;");
        t.L($"add.u32 %r51, %r51, 8;");
        t.L($"mov.f32 %f10, {NegInf};");
        t.L($"mov.f32 %f11, 0f00000000;");
        t.L($"mov.f32 %f12, 0f00000000;");
        for (int s = 0; s < cluster; s++)
        {
            t.L($"mapa.shared::cluster.u32 %r53, %r50, {s};");
            t.L($"mapa.shared::cluster.u32 %r54, %r51, {s};");
            t.L($"ld.shared::cluster.v2.f32 {{%f15, %f16}}, [%r53];");
            t.L($"ld.shared::cluster.f32 %f17, [%r54];");
            t.L($"max.f32 %f18, %f10, %f15;");
            t.L($"sub.f32 %f19, %f10, %f18;");
            Exp(t, "%f19", "%f19");
            t.L($"sub.f32 %f20, %f15, %f18;");
            Exp(t, "%f20", "%f20");
            t.L($"mul.f32 %f11, %f11, %f19;");
            t.L($"fma.rn.f32 %f11, %f16, %f20, %f11;");
            t.L($"mul.f32 %f12, %f12, %f19;");
            t.L($"fma.rn.f32 %f12, %f17, %f20, %f12;");
            t.L($"mov.f32 %f10, %f18;");
        }

        t.L($"add.u32 %r55, %r23, %r47;");
        t.L($"mad.lo.u32 %r56, %r55, {dim}, %r48;");
        WriteOutput(t, "%f12", "%f11", "%r56");
        t.L($"add.u32 %r45, %r45, {4 * cluster};");
        t.L($"bra CR;");
        t.L($"CR_END:");
        t.L($"barrier.cluster.arrive.release.aligned;");
        t.L($"barrier.cluster.wait.acquire.aligned;");
    }

    // ------------------------------------------------------------------ tensor cores: prompts

    // Prompt attention on the tensor cores (K3's structure): block (x, y) takes query rows 16x .. 16x + 15 of cache head y
    // (rows i of a head: query head i / steps at step i % steps, its causal limit pos + i % steps + 1) as an m16 tile, lane
    // (g, c) rows g and g + 8; warp w takes the keys 16 positions from 16 · w a turn of 64, up to the tile's last limit.
    // S = Q Kᵀ, online softmax per row, P the A operand of O = P V as the C fragment stands, V's 8x8 blocks by movmatrix.
    // `half`: the cache float16, Q and P in 2 float16 terms (mma f16, K and V read straight); else the cache float32,
    // every operand (Q, the stored K and V as read, P) split into 3 bfloat16 terms exactly, each product's 6 term
    // products down to 2^-16 of the largest (mm, lh, hl, mh, hm, hh) by mma bf16 into a fresh accumulator added in
    // float32 after. The warps' partials combined through shared memory; y [heads, rph, dim] = o / sum.
    private static AttentionKernel Prompt(StringBuilder sb, int dim, bool half)
    {
        const int Rows = AttentionPromptRows;
        int tiles = dim / 16, blocks = dim / 8, terms = half ? 2 : 3;
        string name = string.Create(CultureInfo.InvariantCulture, $"attn_prompt_{(half ? "h" : "f")}_d{dim}");
        string[] pointers = ["q", "keys", "values", "pos", "out"];
        (string, string)[] scalars = [("u32", "rph"), ("u32", "steps"), ("u32", "cap"), ("f32", "scale")];
        string registers = string.Create(CultureInfo.InvariantCulture, $"""
                .reg .b32 %qa<{4 * tiles * terms}>;
                .reg .f32 %o<{4 * blocks}>;
                .reg .f32 %s<8>;
                .reg .f32 %acc<4>;
                .reg .b32 %kb<{2 * terms}>;
                .reg .b32 %vb<{2 * terms}>;
                .reg .b32 %pa<{4 * terms}>;
                .reg .f32 %pr<8>;
                .shared .align 16 .f32 {name}_ml[{4 * Rows * 2}];
                .shared .align 16 .f32 {name}_o[{4 * Rows * (dim + 4)}];
            """);
        int parameters = AttentionHead(sb, name, pointers, scalars, AttentionThreads, 0, registers);
        var t = new AttentionText(sb);
        AttentionPointers(t, pointers);
        int bytes = half ? 2 : 4;
        t.L($"ld.param.u32 %r3, [p_rph];");
        t.L($"ld.param.u32 %r9, [p_steps];");
        t.L($"ld.param.u32 %r10, [p_cap];");
        t.L($"ld.param.f32 %f0, [p_scale];");
        t.L($"mov.u32 %r0, %tid.x;");
        t.L($"and.b32 %r1, %r0, 31;");
        t.L($"shr.u32 %r2, %r0, 5;");
        t.L($"shr.u32 %r30, %r1, 2;");
        t.L($"and.b32 %r31, %r1, 3;");
        t.L($"mov.u32 %r5, %ctaid.x;");
        t.L($"shl.b32 %r7, %r5, 4;");                                         // the tile's first row
        t.L($"mov.u32 %r6, %ctaid.y;");                                       // the cache head
        t.L($"ld.global.f32 %f2, [%b_pos];");
        t.L($"cvt.rzi.u32.f32 %r14, %f2;");
        t.L($"sub.u32 %r15, %r10, 1;");
        // The lane's rows a = r0 + g, b = r0 + g + 8: their limits (0 past the head's rows), and the tile's last.
        for (int r = 0; r < 2; r++)
        {
            t.L($"add.u32 %r18, %r7, %r30;");
            t.L($"add.u32 %r18, %r18, {8 * r};");
            t.L($"setp.lt.u32 %p{10 + r}, %r18, %r3;");
            t.L($"rem.u32 %r18, %r18, %r9;");
            t.L($"add.u32 %r18, %r18, %r14;");
            t.L($"min.u32 %r18, %r18, %r15;");
            t.L($"add.u32 %r{32 + r}, %r18, 1;");
            t.L($"selp.b32 %r{32 + r}, %r{32 + r}, 0, %p{10 + r};");
        }

        t.L($"max.u32 %r16, %r32, %r33;");
        foreach (int lanes in new[] { 16, 8, 4, 2, 1 })
        {
            t.L($"shfl.sync.bfly.b32 %r17, %r16, {lanes}, 31, 0xffffffff;");
            t.L($"max.u32 %r16, %r16, %r17;");
        }

        t.L($"mul.lo.u32 %r22, %r6, %r10;");
        t.L($"mul.lo.u32 %r23, %r6, %r3;");
        // Q fragments: a0 row a dims 16t + 2c, a1 row b, a2 row a dims 16t + 8 + 2c, a3 row b; scaled, in terms.
        t.L($"shl.b32 %r25, %r31, 1;");
        for (int r = 0; r < 2; r++)
        {
            t.L($"add.u32 %r24, %r23, %r7;");
            t.L($"add.u32 %r24, %r24, %r30;");
            t.L($"add.u32 %r24, %r24, {8 * r};");
            t.L($"mad.lo.u32 %r24, %r24, {dim}, %r25;");
            t.L($"mul.wide.u32 %rd{1 + r}, %r24, 4;");
            t.L($"add.u64 %rd{1 + r}, %rd{1 + r}, %b_q;");
        }

        for (int k = 0; k < tiles; k++)
        {
            for (int j = 0; j < 4; j++)
            {
                int r = j % 2, part = j / 2;
                t.L($"mov.f32 %f3, 0f00000000;");
                t.L($"mov.f32 %f4, 0f00000000;");
                t.L($"@%p{10 + r} ld.global.v2.f32 {{%f3, %f4}}, [%rd{1 + r}+{64 * k + 32 * part}];");
                t.L($"mul.f32 %f3, %f3, %f0;");
                t.L($"mul.f32 %f4, %f4, %f0;");
                int at = (4 * k + j) * terms;
                if (half)
                {
                    SplitHalf(t, "%f3", "%f4", string.Create(CultureInfo.InvariantCulture, $"%qa{at}"), string.Create(CultureInfo.InvariantCulture, $"%qa{at + 1}"));
                }
                else
                {
                    SplitBrain(t, "%f3", "%f4", string.Create(CultureInfo.InvariantCulture, $"%qa{at}"), string.Create(CultureInfo.InvariantCulture, $"%qa{at + 1}"),
                        string.Create(CultureInfo.InvariantCulture, $"%qa{at + 2}"));
                }
            }
        }

        for (int j = 0; j < 4 * blocks; j++)
        {
            t.L($"mov.f32 %o{j}, 0f00000000;");
        }

        t.L($"mov.f32 %f8, {F(-1e30f)};");
        t.L($"mov.f32 %f9, 0f00000000;");
        t.L($"mov.f32 %f28, {F(-1e30f)};");
        t.L($"mov.f32 %f29, 0f00000000;");
        t.L($"mul.wide.u32 %rd3, %r22, {dim * bytes};");
        t.L($"add.u64 %rd4, %rd3, %b_keys;");
        t.L($"add.u64 %rd5, %rd3, %b_values;");
        t.L($"shl.b32 %r26, %r2, 4;");
        t.L($"sub.u32 %r34, %r16, 1;");
        t.L($"PL:");
        t.L($"setp.ge.u32 %p3, %r26, %r16;");
        t.L($"@%p3 bra PL_END;");
        // S for positions pb + 8h + g (the B operand's columns), each lane's words or float pairs of its position's row.
        for (int h = 0; h < 2; h++)
        {
            for (int j = 0; j < 4; j++)
            {
                t.L($"mov.f32 %s{4 * h + j}, 0f00000000;");
            }

            t.L($"add.u32 %r35, %r26, {8 * h};");
            t.L($"add.u32 %r35, %r35, %r30;");
            t.L($"min.u32 %r35, %r35, %r34;");
            t.L($"mul.wide.u32 %rd6, %r35, {dim * bytes};");
            t.L($"add.u64 %rd6, %rd6, %rd4;");
            t.L($"mul.wide.u32 %rd8, %r31, {(half ? 4 : 8)};");
            t.L($"add.u64 %rd6, %rd6, %rd8;");
            string d = string.Create(CultureInfo.InvariantCulture, $"{{%s{4 * h}, %s{4 * h + 1}, %s{4 * h + 2}, %s{4 * h + 3}}}");
            for (int k = 0; k < tiles; k++)
            {
                string[] a = [.. Enumerable.Range(0, 4 * terms).Select(i => string.Create(CultureInfo.InvariantCulture, $"%qa{4 * k * terms + i}"))];
                if (half)
                {
                    t.L($"ld.global.nc.b32 %kb0, [%rd6+{32 * k}];");
                    t.L($"ld.global.nc.b32 %kb1, [%rd6+{32 * k + 16}];");
                    Mma(t, true, d, a[0], a[2], a[4], a[6], "%kb0", "%kb1");
                    Mma(t, true, d, a[1], a[3], a[5], a[7], "%kb0", "%kb1");
                }
                else
                {
                    t.L($"ld.global.nc.v2.f32 {{%f40, %f41}}, [%rd6+{64 * k}];");
                    t.L($"ld.global.nc.v2.f32 {{%f42, %f43}}, [%rd6+{64 * k + 32}];");
                    SplitBrain(t, "%f40", "%f41", "%kb0", "%kb1", "%kb2");
                    SplitBrain(t, "%f42", "%f43", "%kb3", "%kb4", "%kb5");
                    SixTerms(t, d, a, "%kb", "%kb");
                }
            }
        }

        // Row a's scores s0, s1, s4, s5; row b's s2, s3, s6, s7 (positions pb + 2c, +1, pb + 8 + 2c, +1).
        string[][] score = [["%s0", "%s1", "%s4", "%s5"], ["%s2", "%s3", "%s6", "%s7"]];
        int[] offset = [0, 1, 8, 9];
        t.L($"shl.b32 %r36, %r31, 1;");
        t.L($"add.u32 %r36, %r36, %r26;");
        for (int r = 0; r < 2; r++)
        {
            string m = r == 0 ? "%f8" : "%f28", l = r == 0 ? "%f9" : "%f29";
            t.L($"mov.f32 %f10, {m};");
            for (int i = 0; i < 4; i++)
            {
                t.L($"add.u32 %r38, %r36, {offset[i]};");
                t.L($"setp.lt.u32 %p{12 + 4 * r + i}, %r38, %r{32 + r};");
                t.L($"selp.f32 {score[r][i]}, {score[r][i]}, {F(-1e30f)}, %p{12 + 4 * r + i};");
                t.L($"max.f32 %f10, %f10, {score[r][i]};");
            }

            foreach (int lanes in new[] { 1, 2 })
            {
                t.L($"shfl.sync.bfly.b32 %f11, %f10, {lanes}, 31, 0xffffffff;");
                t.L($"max.f32 %f10, %f10, %f11;");
            }

            t.L($"sub.f32 %f{30 + r}, {m}, %f10;");
            Exp(t, string.Create(CultureInfo.InvariantCulture, $"%f{30 + r}"), string.Create(CultureInfo.InvariantCulture, $"%f{30 + r}"));
            t.L($"mov.f32 %f13, 0f00000000;");
            for (int i = 0; i < 4; i++)
            {
                string p = string.Create(CultureInfo.InvariantCulture, $"%pr{4 * r + i}");
                t.L($"sub.f32 {p}, {score[r][i]}, %f10;");
                Exp(t, p, p);
                t.L($"selp.f32 {p}, {p}, 0f00000000, %p{12 + 4 * r + i};");
                t.L($"add.f32 %f13, %f13, {p};");
            }

            foreach (int lanes in new[] { 1, 2 })
            {
                t.L($"shfl.sync.bfly.b32 %f11, %f13, {lanes}, 31, 0xffffffff;");
                t.L($"add.f32 %f13, %f13, %f11;");
            }

            t.L($"fma.rn.f32 {l}, {l}, %f{30 + r}, %f13;");
            t.L($"mov.f32 {m}, %f10;");
        }

        // P as A: a0 row a (pr0, pr1), a1 row b (pr4, pr5), a2 row a (pr2, pr3), a3 row b (pr6, pr7).
        (int X0, int X1)[] pairs = [(0, 1), (4, 5), (2, 3), (6, 7)];
        for (int j = 0; j < 4; j++)
        {
            string x0 = string.Create(CultureInfo.InvariantCulture, $"%pr{pairs[j].X0}"), x1 = string.Create(CultureInfo.InvariantCulture, $"%pr{pairs[j].X1}");
            if (half)
            {
                SplitHalf(t, x0, x1, string.Create(CultureInfo.InvariantCulture, $"%pa{2 * j}"), string.Create(CultureInfo.InvariantCulture, $"%pa{2 * j + 1}"));
            }
            else
            {
                SplitBrain(t, x0, x1, string.Create(CultureInfo.InvariantCulture, $"%pa{3 * j}"), string.Create(CultureInfo.InvariantCulture, $"%pa{3 * j + 1}"),
                    string.Create(CultureInfo.InvariantCulture, $"%pa{3 * j + 2}"));
            }
        }

        string[] pa = [.. Enumerable.Range(0, 4 * terms).Select(i => string.Create(CultureInfo.InvariantCulture, $"%pa{i}"))];
        // V rows pb + g (b0) and pb + 8 + g (b1): the lane's dims 8n + 2c, +1, transposed by movmatrix.
        for (int h = 0; h < 2; h++)
        {
            t.L($"add.u32 %r35, %r26, {8 * h};");
            t.L($"add.u32 %r35, %r35, %r30;");
            t.L($"min.u32 %r35, %r35, %r34;");
            t.L($"mul.wide.u32 %rd{9 + h}, %r35, {dim * bytes};");
            t.L($"add.u64 %rd{9 + h}, %rd{9 + h}, %rd5;");
            t.L($"mul.wide.u32 %rd8, %r31, {(half ? 4 : 8)};");
            t.L($"add.u64 %rd{9 + h}, %rd{9 + h}, %rd8;");
        }

        for (int n = 0; n < blocks; n++)
        {
            t.L($"mul.f32 %o{4 * n}, %o{4 * n}, %f30;");
            t.L($"mul.f32 %o{4 * n + 1}, %o{4 * n + 1}, %f30;");
            t.L($"mul.f32 %o{4 * n + 2}, %o{4 * n + 2}, %f31;");
            t.L($"mul.f32 %o{4 * n + 3}, %o{4 * n + 3}, %f31;");
            string d = string.Create(CultureInfo.InvariantCulture, $"{{%o{4 * n}, %o{4 * n + 1}, %o{4 * n + 2}, %o{4 * n + 3}}}");
            if (half)
            {
                t.L($"ld.global.nc.b32 %vb0, [%rd9+{16 * n}];");
                t.L($"ld.global.nc.b32 %vb1, [%rd10+{16 * n}];");
                t.L($"movmatrix.sync.aligned.m8n8.trans.b16 %vb0, %vb0;");
                t.L($"movmatrix.sync.aligned.m8n8.trans.b16 %vb1, %vb1;");
                Mma(t, true, d, pa[0], pa[2], pa[4], pa[6], "%vb0", "%vb1");
                Mma(t, true, d, pa[1], pa[3], pa[5], pa[7], "%vb0", "%vb1");
            }
            else
            {
                t.L($"ld.global.nc.v2.f32 {{%f40, %f41}}, [%rd9+{32 * n}];");
                t.L($"ld.global.nc.v2.f32 {{%f42, %f43}}, [%rd10+{32 * n}];");
                SplitBrain(t, "%f40", "%f41", "%vb0", "%vb1", "%vb2");
                SplitBrain(t, "%f42", "%f43", "%vb3", "%vb4", "%vb5");
                for (int i = 0; i < 6; i++)
                {
                    t.L($"movmatrix.sync.aligned.m8n8.trans.b16 %vb{i}, %vb{i};");
                }

                SixTerms(t, d, pa, "%vb", "%vb");
            }
        }

        t.L($"add.u32 %r26, %r26, 64;");
        t.L($"bra PL;");
        t.L($"PL_END:");
        // The warps' partials: rows g (a) and g + 8 (b), dims 8n + 2c, +1; rows padded by 4 floats.
        int stride = dim + 4;
        t.L($"mov.u32 %r40, {name}_ml;");
        t.L($"mov.u32 %r41, {name}_o;");
        t.L($"setp.eq.u32 %p6, %r31, 0;");
        for (int r = 0; r < 2; r++)
        {
            t.L($"mad.lo.u32 %r42, %r2, {Rows}, %r30;");
            t.L($"add.u32 %r42, %r42, {8 * r};");
            t.L($"shl.b32 %r43, %r42, 3;");
            t.L($"add.u32 %r43, %r43, %r40;");
            t.L($"@%p6 st.shared.v2.f32 [%r43], {{{(r == 0 ? "%f8, %f9" : "%f28, %f29")}}};");
            t.L($"mul.lo.u32 %r43, %r42, {stride};");
            t.L($"shl.b32 %r44, %r31, 1;");
            t.L($"add.u32 %r43, %r43, %r44;");
            t.L($"shl.b32 %r43, %r43, 2;");
            t.L($"add.u32 %r43, %r43, %r41;");
            for (int n = 0; n < blocks; n++)
            {
                t.L($"st.shared.v2.f32 [%r43+{32 * n}], {{%o{4 * n + 2 * r}, %o{4 * n + 2 * r + 1}}};");
            }
        }

        t.L($"bar.sync 0;");
        // y: items (row r, 4 dims) a thread at a time.
        t.L($"mov.u32 %r45, %tid.x;");
        t.L($"PY:");
        t.L($"setp.ge.u32 %p7, %r45, {Rows * dim / 4};");
        t.L($"@%p7 bra PY_END;");
        t.L($"div.u32 %r47, %r45, {dim / 4};");
        t.L($"rem.u32 %r48, %r45, {dim / 4};");
        t.L($"add.u32 %r49, %r7, %r47;");
        t.L($"setp.ge.u32 %p8, %r49, %r3;");
        t.L($"@%p8 bra PY_NEXT;");
        t.L($"mov.f32 %f10, {NegInf};");
        for (int w = 0; w < 4; w++)
        {
            t.L($"add.u32 %r50, %r47, {w * Rows};");
            t.L($"shl.b32 %r50, %r50, 3;");
            t.L($"add.u32 %r50, %r50, %r40;");
            t.L($"ld.shared.v2.f32 {{%f{20 + 2 * w}, %f{21 + 2 * w}}}, [%r50];");
            t.L($"max.f32 %f10, %f10, %f{20 + 2 * w};");
        }

        t.L($"mov.f32 %f11, 0f00000000;");
        for (int i = 0; i < 4; i++)
        {
            t.L($"mov.f32 %f{32 + i}, 0f00000000;");
        }

        for (int w = 0; w < 4; w++)
        {
            t.L($"sub.f32 %f13, %f{20 + 2 * w}, %f10;");
            Exp(t, "%f13", "%f13");
            t.L($"fma.rn.f32 %f11, %f{21 + 2 * w}, %f13, %f11;");
            t.L($"add.u32 %r50, %r47, {w * Rows};");
            t.L($"mul.lo.u32 %r50, %r50, {stride};");
            t.L($"shl.b32 %r51, %r48, 2;");
            t.L($"add.u32 %r50, %r50, %r51;");
            t.L($"shl.b32 %r50, %r50, 2;");
            t.L($"add.u32 %r50, %r50, %r41;");
            t.L($"ld.shared.v4.f32 {{%f36, %f37, %f38, %f39}}, [%r50];");
            for (int i = 0; i < 4; i++)
            {
                t.L($"fma.rn.f32 %f{32 + i}, %f{36 + i}, %f13, %f{32 + i};");
            }
        }

        t.L($"rcp.rn.f32 %f11, %f11;");
        for (int i = 0; i < 4; i++)
        {
            t.L($"mul.f32 %f{32 + i}, %f{32 + i}, %f11;");
        }

        t.L($"add.u32 %r52, %r23, %r49;");
        t.L($"mul.lo.u32 %r52, %r52, {dim};");
        t.L($"shl.b32 %r53, %r48, 2;");
        t.L($"add.u32 %r52, %r52, %r53;");
        t.L($"mul.wide.u32 %rd11, %r52, 4;");
        t.L($"add.u64 %rd11, %rd11, %b_out;");
        t.L($"st.global.v4.f32 [%rd11], {{%f32, %f33, %f34, %f35}};");
        t.L($"PY_NEXT:");
        t.L($"add.u32 %r45, %r45, {AttentionThreads};");
        t.L($"bra PY;");
        t.L($"PY_END:");
        sb.AppendLine("    ret;");
        sb.AppendLine("}");
        return new AttentionKernel(name, parameters, half ? PromptHalfSlot : PromptFloatSlot);
    }

    // d += A·B over three bfloat16 terms each (A: a[4 · 3], a fragment register j's terms at 3j .. 3j + 2; B: b0's terms
    // {b}0-2, b1's {b}3-5): the 6 term products down to 2^-16 of the largest, smallest first, into a fresh accumulator,
    // then added to d in float32.
    private static void SixTerms(AttentionText t, string d, string[] a, string b, string unused)
    {
        _ = unused;
        for (int j = 0; j < 4; j++)
        {
            t.L($"mov.f32 %acc{j}, 0f00000000;");
        }

        const string acc = "{%acc0, %acc1, %acc2, %acc3}";
        // (A term, B term): m·m, l·h, h·l, m·h, h·m, h·h.
        (int A, int B)[] order = [(1, 1), (2, 0), (0, 2), (1, 0), (0, 1), (0, 0)];
        foreach (var (ta, tb) in order)
        {
            Mma(t, false, acc, a[ta], a[3 + ta], a[6 + ta], a[9 + ta], string.Create(CultureInfo.InvariantCulture, $"{b}{tb}"),
                string.Create(CultureInfo.InvariantCulture, $"{b}{3 + tb}"));
        }

        string[] targets = d.Trim('{', '}').Split(", ");
        for (int j = 0; j < 4; j++)
        {
            t.L($"add.f32 {targets[j]}, {targets[j]}, %acc{j};");
        }
    }
}
