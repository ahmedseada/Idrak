# HIP (AMD GPUs: the graphics driver on Windows, ROCm's runtime on Linux)

The HIP backend (`hip:0`, `hip:1`, …) needs no SDK, as CUDA needs no CUDA Toolkit:
only the HIP runtime the graphics driver installs (Windows) or ROCm's runtime library (Linux). Its kernels are Idrak's
own GCN code, written in C# and assembled by Idrak. Memory, uploads, downloads,
copies and fills run on the GPU, and so do the row operations (RMS norm with and without gain, layer norm fused, its
training forward and gradients, softmax, log-softmax, the scaled masked softmax, log-softmax top-k) and the element-wise
ones (the activations, add, sub, mul, max, min, affine, axpy, multiply-add, the row-vector add), the matrix products
(float32 in every transposition with beta, batches and a bias; few rows for decoding; int8, int4, bfloat16 and float16
weights; their expansions and bfloat16 packing), attention (decoding and the tiled form over float32, bfloat16 and int8
key/value caches, attention over key ranges with grouped heads and its strided form, the int8 cache's scores and
weighted values), the shape operations (the cache writes, the decoder mask, the gathers, permutes, the adding
strided copy) and decoding's (the fused packed products: gated, of one input, a gate/up pair, with the residual addition
and norms; float32 products of one input; attention over rows of different lengths and over packed sequences; the
arg-max, class matches, rotary embeddings, the norm and rotation of queries and keys and of the attention heads into
their layouts and cache, the sampler with the CPU's seeded draws, repetition penalties, one-hot rows, the token history;
powers, clamps, selection, leaky ReLU, inverse square roots, GELU after a bias, the gated activations) on Idrak's GCN
kernels; every other operation (training's other kernels, ...) still runs on the CPU
through the host fallback until its kernel lands. On a machine without HIP nothing changes: the device list shows `hip:-` with the
reason, and every other backend works as before.

### The kernels and their cache

On the first operation that needs them, Idrak assembles every GCN kernel for the target the GPU reports (its
`gcnArchName`, such as `gfx90c`) into one code object, keeps it in the kernel cache (`IDRAK_CACHE/hip/kernels`, or
`~/.cache/idrak/hip/kernels`) and loads it once; later runs read it from the cache. The cache key hashes every kernel's
text, the target, the device, the code object format and the runtime, driver and library versions: there is no compiler
version, because Idrak is the compiler, so a new library build assembles again. A cached file the runtime refuses, or
whose metadata does not read, is deleted and assembled again. The load is reported once to the telemetry
(`KernelsLoaded`: from the cache or assembled, the time, the kernels and the bytes), so `--verbose` shows the cold
assembly apart from the warm load.

Weights and key/value caches kept in a type's own blocks (a GGUF block format, or any element type an app describes with
a `Decoder`, and an `Encoder` where values are written) are computed on as stored: Idrak writes the kernels for a type at
run time from its description, once for each program and shape, and keeps them in the kernel cache as a plug-in's.
Products give the bits the expanded weights would. A type whose description takes more registers than the GPU has, even
one value at a time, is refused before it is kept: a load makes it float32 and its summary says so. These kernels are
proven by Idrak's GCN interpreter alone so far; the test groups `block programs` and `keep packed` run them on a GPU
(`IDRAK_DEVICES=hip:0 IDRAK_FILTER="block programs|keep packed"`).

The kernels are unavailable, and every operation takes the host fallback, when `IDRAK_HIP_KERNELS=0` turns them off,
when the GPU reports a target no registered GCN family handles (the reason names it: "not registered"; gfx9, gfx10 and
gfx11 are built in), or when the runtime refuses the code object in every format. The
reason shows in `idrak kernels -d hip:0`, `idrak devices`, the host fallbacks' `--verbose` lines and the HIP device test.

What the backend needs at run time (nothing at build time):

| | Linux | Windows |
|---|---|---|
| Runtime (memory, copies, launches) | `libamdhip64.so` from ROCm's runtime | `amdhip64_6.dll` (or `amdhip64_7.dll`, `amdhip64.dll`), installed by the AMD graphics driver |
| Where it is looked for | the loader's search path, then `$ROCM_PATH/lib`, then `/opt/rocm/lib` | the DLL search path (the driver's runtime); no SDK folder |

### A plug-in's own kernels, in GCN

A plug-in can ship HIP kernels of its own, as it ships PTX for CUDA (`CudaKernel`) and SPIR-V for Vulkan
(`VulkanKernel`): `GcnKernel` (`Idrak.Gpu.Hip`) takes GCN text in the syntax of Idrak's own kernels (`GcnKernels*.cs`):
virtual registers (`%v12` a vector register, `%s3` a scalar one, `%s[0:3]` a range), the instructions of AMD's GCN
reference, and before them the directives `.kernel name`, `.arg name, bytes, global|value[, offset]` (one a kernel
argument, in order; a `global` buffer pointer is 8 bytes), `.reqd_workgroup_size x, y, z` or `.max_flat_workgroup_size n`
(256 when neither), `.lds bytes`, and the values the hardware loads (`.user_sgpr kernarg_segment_ptr` puts the kernel
arguments' address in `s[0:1]`, `.system_sgpr workgroup_id_x` the block's index in `s2`; the work-item's index is in
`v0`). Idrak's assembler gives the registers, the waits and the wait states, as `ptxas` does for PTX.

```csharp
const string ScaleText = """
    .kernel my_scale
    .arg x, 8, global
    .arg y, 8, global
    .arg scale, 4, value
    .arg n, 4, value
    .reqd_workgroup_size 256, 1, 1
    .user_sgpr kernarg_segment_ptr
    .system_sgpr workgroup_id_x
      s_load_dwordx4 %s[0:3], s[0:1], 0x0          ; x, y
      s_load_dwordx2 %s[4:5], s[0:1], 0x10         ; scale, n
      s_lshl_b32 %s6, s2, 8                        ; the block's first element
      v_add_u32_e32 %v0, %s6, v0                   ; this work-item's element
      v_cmp_gt_u32_e32 vcc, %s5, %v0
      s_and_saveexec_b64 %s[8:9], vcc              ; the work-items below n
      s_cbranch_execz .Ldone
      v_lshlrev_b32_e32 %v1, 2, %v0
      global_load_dword %v2, %v1, %s[0:1]
      v_mul_f32_e32 %v3, %s4, %v2
      global_store_dword %v1, %v3, %s[2:3]
    .Ldone:
      s_endpgm
    """;
static readonly GcnKernel Scale = new(ScaleText, "my_scale");

Kernels.Register(MyOps.Scale, "hip", (b, x, y, scale, n) => Scale.Launch(b, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, [x, y, scale, n]),
    b => GcnKernel.UnavailableReason(b) is null);
```

- **Arguments.** Read from the `.arg` lines (`Parameters`: `p` a storage, `w` a 4-byte value that takes an `int` or a
  `float`, `l` an 8-byte value that takes a `long`), and each launch is checked against them: a wrong count or kind is
  refused naming the kernel and the argument. The block must be the one the text declares, the grid within what the
  GPU reports, the dynamic shared memory (`sharedBytes`) within the GPU's after the text's `.lds`.
- **Assembled once, cached.** The first launch on a GPU assembles the text for the target it reports, writes a code
  object and loads it; the module stays loaded and the function is looked up once. The code object is kept in the
  kernel cache under a key of its own (the text, the target, the device, the code object format and the runtime,
  driver and library versions), so a later run loads it without assembling. The load is reported once to the telemetry
  (`KernelsLoaded`, "plug-in GCN kernel …", from the cache or assembled).
- **Errors.** Declarations that do not read are refused when the kernel is made; text that does not assemble for the
  GPU's target raises `HipException` at its first launch, with the line and column. A GPU whose target no registered
  GCN family handles gives `GcnKernel.UnavailableReason`, so the requirement above runs the operation's default kernel.
- **Profiling and telemetry.** Each launch is timed under the kernel's name while a profile runs, and a launch the
  runtime refuses reaches the telemetry, as Idrak's own kernels do. `IDRAK_HIP_KERNELS=0` turns off Idrak's kernels,
  not a plug-in's (as CUDA always runs a plug-in's PTX).

## 1. Install

### Linux (ROCm's runtime)

Install ROCm's runtime for your distribution and GPU from AMD's ROCm installation guide (the `amdgpu-install` package,
or the distribution's ROCm packages), then give your user access to the GPU and log in again:

```bash
sudo usermod -aG render,video "$USER"
rocminfo | grep -E "Name:|Compute Unit|Wavefront"          # the GPU, its gfx target, compute units, wavefront size
ls /opt/rocm/lib/libamdhip64.so*
```

ROCm supports a list of GPUs per release; a GPU outside it reports no devices.

### Windows (the graphics driver)

Install a current AMD Adrenalin or PRO graphics driver; it installs the HIP runtime. Nothing else is needed.

## 2. Devices

```bash
dotnet run -c Release --project tests/Idrak.Tests -- --list-devices
```

Expected: a `hip:0` row with the GPU's name, memory, compute units, gfx target, wavefront width and HIP version,
"yes" in the plain-run column, and the note "not the default device (IDRAK_HIP_DEFAULT=1 to prefer it)". A `hip:-` row
gives the reason when no device was found (runtime missing, no supported GPU, no permission).

## 3. Tests

Linux:

```bash
IDRAK_DEVICES=hip:0 IDRAK_FILTER=hip dotnet run -c Release --project tests/Idrak.Tests -- --progress --failures-only --failures-file test-output/hip-fails.txt
```

Windows (PowerShell):

```powershell
$env:IDRAK_DEVICES="hip:0"; $env:IDRAK_FILTER="hip"; dotnet run -c Release --project tests\Idrak.Tests -- --progress --failures-only --failures-file test-output\hip-fails.txt
Remove-Item Env:IDRAK_DEVICES, Env:IDRAK_FILTER
```

The HIP device test prints "hip:0: kernels loaded" or "unavailable (reason)", and compares every operation against the
CPU: the row, element-wise, product, attention and shape operations on the GPU's kernels (none of them may take the host
fallback while the kernels are loaded), the rest through the host fallback. A run whose kernels did not load is reported as a skip, not a pass. On a
failure, send the failures file and the run again with `IDRAK_TRACE=1`.

## 4. Profiling, verbose output, benches and telemetry

`hip:0` takes the same diagnostics as the other GPUs:

- **Profiler.** The backend times its kernels (`IKernelProfiler`) as CUDA's does: while a profile runs, each GCN launch
  is timed on the GPU between two HIP events (created once and reused), by the kernel's name, or by a label with its
  floating-point operations: the row kernels as "kernel rows x cols", the attention kernels as "kernel rows x positions x
  head" (the positions the cache's capacity or the key rows: an upper bound) and the element-wise and shape ones as
  "kernel n", each with
  its floating-point operations, so the report gives their rate. `idrak profile MODEL -d hip:0` lists the kernels of one
  decoding step, and `--profile` with `IDRAK_PROFILE_PROBES=kernels` adds them to any command's report. Operations still
  on the host fallback show in its table, not the kernels'. A runtime without the event functions times nothing, and the
  telemetry says which functions it lacks.
- **Verbose.** `--verbose` (or `IDRAK_VERBOSE=1`) prints, on the error stream, the kernel set's load (from the cache or
  assembled, its time and size), the first host fallback of each operation (with the reason when the kernels are
  unavailable), and each device failure once: a code object the runtime refused
  (each format tried with its error), a launch it refused (the kernel and its grid), a profile that cannot time.
- **Telemetry.** The same events reach every hook at `TelemetryLevel.Devices` (`KernelsLoaded`, `DeviceFailed`,
  `HostFallback`), as on Vulkan.
- **Bench.** `--bench-hip [launch|copies|fill|rows|pointwise|products|attention|shapes|decoding|training|convolution|stored]` in the test runner times the launch cost of `fill_f32`
  (its code object loaded, cold and again; a launch over one float, queued, with a wait, and on the device; a launch
  over a large buffer), uploads, downloads and copies on the device, fill bandwidth (`fill_f32` beside the runtime's own
  fill), the kernel set (assembled cold, then read from a cache warm), each row and element-wise kernel, the products
  (float32, few-row, packed few-row with the k splits each took, the expansions and bfloat16 packing), attention
  (decoding over each cache format, the tiled form, key ranges, the int8 cache's products), the shape operations and
  decoding's (the fused packed products, float32 products of one input, attention over rows and packed sequences, the
  rows of decoding with the heads' norm and rotation and the sampler's three paths, the element-wise operations with
  parameters), training's (the backward passes, SGD, Adam, fused AdamW, dropout, the sums and the attention gradients)
  and convolution's (the patches, the composed and depthwise convolutions, pooling, interpolation, CTC and the recurrent
  steps), and weights and caches kept as stored beside float32's (every registered type with a decoder, or those
  `IDRAK_BENCH_HIP_TYPES` names) (its first call, then warm: GB/s and GFLOP/s), each first call apart from the warm ones, each section ending with the host
  fallbacks it took (none expected). The large buffer is a sixteenth of the memory the GPU has free (at most 256 MB), or
  `IDRAK_BENCH_HIP_MB`; `IDRAK_BENCH_HIP_REPEATS` sets the warm calls (default 20). Without a HIP device it prints one
  line saying why. `idrak bench -d hip:0` and `idrak report --bench -d hip:0` run their benchmarks on `hip:0` as on any
  device.

Windows (PowerShell), every output under `test-output\`:

```powershell
cd D:\Projects\Idrak
dotnet build -c Release tests\Idrak.Tests
dotnet run -c Release --no-build --project tests\Idrak.Tests -- --bench-hip > test-output\bench-hip.txt
dotnet run -c Release --no-build --project src\Idrak.Cli -- kernels -d hip:0 > test-output\kernels-hip.txt
dotnet run -c Release --no-build --project src\Idrak.Cli -- kernels dump gcn -o test-output\kernels
dotnet run -c Release --no-build --project src\Idrak.Cli -- profile Qwen/Qwen3-0.6B -d hip:0 > test-output\profile-hip.txt
$env:IDRAK_PROFILE_OUT="test-output\profile-hip-run.txt"; $env:IDRAK_PROFILE_PROBES="kernels,operations"
dotnet run -c Release --no-build --project src\Idrak.Cli -- run Qwen/Qwen3-0.6B "Hello" -d hip:0 --profile --verbose 2> test-output\verbose-hip.txt
Remove-Item Env:IDRAK_PROFILE_OUT, Env:IDRAK_PROFILE_PROBES
dotnet run -c Release --no-build --project src\Idrak.Cli -- bench -d hip:0 > test-output\kernel-bench-hip.txt
```

## Settings

| Variable | Meaning |
|----------|---------|
| `IDRAK_HIP_DEFAULT=1` | Prefer a HIP device as `Device.Default` (after CUDA, before Vulkan). |
| `IDRAK_DISABLE_HIP=1` | Do not look for HIP devices. |
| `IDRAK_HIP_RUNTIME` | A HIP runtime (a file name or path) tried before the graphics driver's. |
| `IDRAK_HIP_WAIT=block` | Waits use the runtime's blocking synchronize instead of polling. |
| `IDRAK_HIP_KERNELS=0` | HIP's GCN kernels stay off: every operation through the host fallback (to compare or isolate a kernel). A plug-in's `GcnKernel` still runs. |
| `IDRAK_HIP_KERNEL_CACHE` | `0` keeps no assembled kernel set or plug-in kernel (assembled at every start); a folder keeps them there (default `IDRAK_CACHE/hip/kernels`, `~/.cache/idrak/hip/kernels`), for this build of the library alone: another one assembles its own. The `.keys` file beside them keeps what was worked out for the stored types' kernels, so a later start does not write them again; deleting it only makes the next start slower. |
| `IDRAK_HIP_POINTWISE_BLOCKS` | Blocks of 256 an element-wise launch may take per compute unit the GPU reports (default 8); each kernel's grid-stride loop takes the rest. |
| `IDRAK_HIP_GEMV_SPLITS` | The k splits of the packed few-row products (decoding through int8, int4, bfloat16 and float16 weights): a positive count, which then is the only one tried; by default measured on the GPU per shape (with the rows of k a step, see `IDRAK_HIP_GEMV_DEPTH`) and kept per GPU, driver and build in the cache folder's `tuning/hip/` (`IDRAK_AUTOTUNE=0`: never measured; `IDRAK_TUNING_CACHE=0`: not kept), and until measured about two blocks a compute unit the GPU reports, a power of two, at most min(64, k / 64). The splits' sums are added in split order (see `IDRAK_HIP_FINISH`). |
| `IDRAK_HIP_GEMV_DEPTH` | Rows of k a step of the packed few-row products: `4` or `8` (given, the only one tried; by default measured on the GPU per shape with the k splits, `4` until then), eight weight words in flight and each input row read by one scalar load. Both give the same bits; `--bench-hip products` times each with every k split count, so the faster one can be set. |
| `IDRAK_HIP_ATTENTION_SPLIT` | Key positions one split of an attention row takes (rounded up to a multiple of 256; default 512; `0` turns splits off): few rows over many keys split them over blocks (at most 64 splits, 4,096 blocks), merged in split order. |
| `IDRAK_HIP_ATTENTION_ROWS` | Query rows of a head one block of the tiled attention takes (2, 4 or 8: they share each tile of keys and values, read once for them all; `0` or `1`: a block a row). By default the most the GPU's reported shared memory per block allows. The tiled form serves many rows (a prompt, training) with heads up to 256; few rows over a long cache split it instead. |
| `IDRAK_HIP_FINISH` | How split sums and the fused decoding kernels' tails are finished: `block` (default) by the launch's last block, which a completion counter names (the counter only signals; the parts are still added in split order, and it resets itself), so a product with its splits, the residual addition and norm after a product, a gate/up pair, a split attention row and a greedy sampling step each take one launch; `launch` by a second kernel, as before. Both give the same bits; which is faster depends on the device and the shape. |
| `IDRAK_HIP_STORED_LANES` | Values the kernels over stored types decode at a time, at most (a power of two). These kernels are written at run time from a type's own description (`ElementType.Decoder`, and `Encoder` where values are written), so weights and caches of any described type stay as stored; an app's own kernel for a type still comes first. By default the choice follows from the type's program and, for products, is measured on the GPU per shape; it is lowered where a row's length, its scales or the GPU's registers ask for it. The bits are the same for every value. |
| `IDRAK_HIP_STORED_DEPTH` | The part of a sum the tiled products over stored types decode into the block's shared memory at a time (16 to 128, rounded up to a power of two; by default 64, or 32 where the GPU reports little shared memory). |
| `IDRAK_HIP_STORED_ROWS` | Rows up to which a product over stored types decodes as it multiplies (default 16); more rows go through tiles decoded once for 64 of them. `0`: always tiles, except where the few-row float32 product's order of sums is followed. |
| `IDRAK_HIP_STORED_STRAIGHT` | The operations of the longest encoder a cache of a stored type is written with in one straight pass. An encoder is a program without loops, thousands of operations for a block of 256 values; one that repeats itself runs as loops, their code a tenth as long or less, with the block's values in the block's shared memory between them. By default that is done where the loops come to at most a third of the operations. `0`: always loops; a very large number: never. Both write the same bytes. |
| `IDRAK_HIP_UNALIGNED=0` | The kernels over stored types read and write memory only at the alignment the type's blocks give, a word in bytes where it needs to be: for a GPU or driver that refuses accesses that start on any byte (AMD's drivers allow them). Slower, the same bits. |
| `IDRAK_HIP_CODE_OBJECT` | The code object version (5 or 4) Idrak writes the GCN kernels in, when the runtime needs one. |
