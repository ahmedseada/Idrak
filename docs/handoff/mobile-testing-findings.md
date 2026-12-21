# Findings: phone and second-PC testing of Idrak (branch `mobile-testing`, 2026-12-20 to 2026-12-22)

This file reports what the testing session found and fixed after `docs/handoff/mobile-testing.md` was written. Read
it with the handoff, whose rules (section 5) still hold. Personal and network details (addresses, host keys, key
paths, machine names) are not here; the owner gives them in the session's prompt.

## 1. Where things stand

- `mobile-testing` = `migration` at `e742617d` + the handoff commit `731148b6` + the **five commits** in section 2 + this
  file. `migration` has not moved since `e742617d`, so no merge back is needed yet.
- **To land on `migration`**: the five commits in section 2, in order. Each one was built (0 warnings, 0 errors) and
  proven on the devices named. This file is a handoff note and may stay on `mobile-testing` only.
- **The owner's plan changed during the session:**
  - The **owner's main phone** (Snapdragon 8+ Gen 1, asimddp and i8mm) was tested instead of the MediaTek phone.
  - The **MediaTek phone and the tablet were dropped for this session** ("forget the medtek and the tablet"). The
    NEON-only check on the tablet is still pending; ask the owner before starting it.
  - The owner then asked for the **same full suite on a second PC**, a Windows laptop: on its CPU, then on its GPUs.
    It has an x64 CPU with AVX2, FMA and AVX-VNNI; an NVIDIA laptop card (`cuda:0`, also seen as `vulkan:0`); an Intel
    integrated GPU on shared system memory (`vulkan:1`); and no HIP runtime.
  - After the CUDA suite the owner said **"finish the whole cuda suite then stop"**, so the full suites on `vulkan:0`
    and `vulkan:1` were **not run** (section 4).

## 2. The commits (all pushed to `mobile-testing`)

| Commit | Parent | Files | What failed | What fixed it | Proven |
|---|---|---|---|---|---|
| `eed72a807d9d2e33b52cf63ee1ecb27af56cc2c6` | `731148b6` | `tests/Idrak.Tests.Library/SpanAttentionTests.cs` (+14) | `attention spans: the fastest path …` on the main phone and the PC: the test expected the fused path while the gradient was on | The test was stale against `94891c07` (the composed path uses the recording operations whenever autograd records). It now checks the fused softmax under `NoGrad`, and with the gradient on checks the recording `Softmax` (no `ScaleMaskSoftmax`, no `AttentionSpans`) within 1e-4 | main phone 8/8 |
| `2167e42310bf227fd70d70bd8edb5bde1c0af714` | `eed72a80` | `tests/Idrak.Tests/CliModelsTests.cs` (+97 −2) | `pretrained: a model loaded deferred …` on ARM (every `IDRAK_CPU_VECTORS` path), and on x64 only with `scalar`: logits differ from the direct load's by about 7e-7 | **Owner's decision: "Test within tolerance".** Every tensor must still equal the direct load's bit for bit, in its stored layout. Logits must agree within 1e-5 relative, and a failure names the tensor, its storage kind and its layout. The cause is in section 3a | main phone 3 × 3 runs; PC auto and scalar |
| `02b2c751f978742e0b406a51bb39d5bd13643d12` | `2167e423` | `tests/Idrak.Tests.Library/AudioPlaybackTests.cs` (+48 −12) | `audio playback …` once under full-suite load on the phone: "the playing thread allocated 296 bytes over 46 steady takes" | **Owner's decision: "Measure warm".** The voice is streamed twice: the first stream warms every path, including the thread pool; the second is measured for zero bytes on every take. A failure names the takes during which the thread pool grew | main phone 3/3; PC |
| `35c3eaad104e783f4c4bcb41c879e45fbc34113f` | `02b2c751` | `tests/Idrak.Tests/ClusterSimTests.cs` (+13 −4) | `cluster: cli cluster init …` on the PC, whose shell sets `NO_COLOR=1` | **Owner's decision: "Check both ways".** With `NO_COLOR` set, the test checks the CLI's documented rule (no colour even with `--color always`); unset, it checks the colours as before | PC, `NO_COLOR` set and unset |
| `d54537f61351d43a9f8a8a2d5a8f3b367b2efc01` | `35c3eaad` | `src/Idrak.Gpu/Vulkan/SpirV/KernelBuilder.cs`, `src/Idrak.Gpu/Vulkan/VulkanKernels.Rows.cs` (+44 −10) | `vulkan reductions: a row's sums have one order fixed by its length …` on `vulkan:1` (Intel): RMS norm with a gain gave other bits at workgroup width 128 than at 64 (1,434 of 4,100 values, 1 ulp). Once that was fixed, the training layer norm at width 256 (4 of 200) | **Owner's decision: "Fix now".** Intel's driver compiles each width on its own and contracted multiplies and divisions into fused operations differently at each width. Every `Fma` and every float division is now decorated `NoContraction`, and the held RMS norms round their scale and output separately (`NormScale`, `NormWrite`, as the composed path does). Same bits on any driver; drivers that never contracted are unchanged | PC, `vulkan:0` and `vulkan:1`: the 6 order tests, 74 row outputs bit for bit in 10 configurations on each |

## 3. Open points, each with the owner's decision

### a. The CPU's float32 as-stored product depends on tuning (owner chose the test tolerance)

- On the CPU (`StoredFloat32`), a float32 weight loaded directly stays in its stored `[out, in]` layout. A deferred load
  binds it transposed `[in, out]`.
- For as-stored float32 rows, the CPU's product chooses **by measurement** between two candidates. One is the float32
  product (lane 12), which gives `MatMul`'s bits. The other is the described float32 lanes (lane 11 and its 128-bit
  twins), which sum in their own order.
- The phone's tuner chose lane 187 (the NEON narrow described lane) for the down projection's `6x128->64`. x64 with
  AVX2 chose lane 12. So the logits differ by the lane the tuner picked, which breaks the handoff's rule "results never
  depend on tuning" for float32 weights on the CPU.
- The owner chose to keep the lanes and accept the difference in the test (commit `2167e423`). The library is
  unchanged. The other options offered were to always take the product for float32 rows, or to make the described
  lanes sum in the product's order.

### b. HIP held (owner: "Hold for HIP")

- The 12 `gcn kernels:` tests fail on every machine: the main phone, the PC's CPU pass and its CUDA pass. The `hip cache`
  test also fails on the PC's CPU pass (Windows).
- The cause of the `gcn kernels:` failures is the test harness, not the kernels. `RowsOnCpu`, in
  `tests/Idrak.Tests.Library/Gcn/`, gives int32 index buffers float32 storages on the CPU side.
- Not touched, as the handoff says: these wait for the HIP phase.

### c. Failures only inside proot on the phone (environment; no change made)

- `cluster: a receive waiting on shared memory is woken directly by the reader thread …` and `cluster: shared memory
  between two processes wakes in far less than a timer tick …`. The idle-gap wake took 2.2 to 2.6 ms against a timer
  tick of about 1.1 ms; it failed 3 of 3 runs.
  - The doorbell is a UDP loopback wake. Measured with a separate script, its median wake was about 0.17 ms in Termux
    directly and about 0.7 ms inside proot, which traps every system call (ptrace). A 1 ms sleep was the same in both.
  - So these tests need a real Linux, not proot. They pass on the PC.
- `plugins: csharp: on a C# solution …`. VSTest fails with "Could not find 'dotnet' host for the 'ARM64'
  architecture" inside proot, even with `DOTNET_ROOT=/usr/lib/dotnet` and
  `/etc/dotnet/install_location_arm64=/usr/lib/dotnet`. It passes on the PC.

### d. `device proof` on a cold CUDA tuning folder takes hours (not profiled; owner: finish the suite and stop)

- `device proof: a device proves itself as it opens …` runs the full proof on a real device: every case, all 46
  element types, on up to 4 shapes each. On the CPU pass it proves the minimal test device, so it ends in a second
  there.
- On `cuda:0` with a new tuning folder it took about 3 hours in all. A first try was stopped, because the whole run's
  time limit was too short; the second try reused the first try's measurements.
- It was never hung: the runner's watchdog counts each proved case as a step, and new tuning entries kept arriving.
  By the run's end the tuning file held about 26,000 entries. For one type, 37 product shapes became 1,575 size measurements (every
  lane, then every size place's candidates).
- During a sampled stretch, CUDA sat idle while the test process kept about 1.7 CPU cores busy. That points at the
  driver compiling each new kernel variant before it can be measured.
- The test's own comment expects "minutes when both are cold". Whether this is a slowdown in the library or this
  driver compiling slowly is **not known**, because it was not profiled. It is the owner's call whether to profile it.
  Meanwhile, a run that reuses a warm CUDA tuning folder avoids it.

### e. Not run

- The full suite with `IDRAK_DEVICES=vulkan:0` and with `IDRAK_DEVICES=vulkan:1`, stopped by the owner.
  - The Vulkan groups (`vulkan`, `vulkan reductions`, `vulkan product order`, …) run from the CPU pass on every Vulkan
    device. In the PC's CPU suite at `02b2c751` they all passed on both Vulkan devices, except `vulkan reductions: a
    row's sums …` on `vulkan:1`.
  - After `d54537f6`, the `vulkan reductions` and `vulkan product order` groups were rerun and pass on both (6 of 6).
    The `vulkan` group was not rerun after the fix.
- The MediaTek phone and the tablet.
- The main phone's clone is at `02b2c751`. The two later commits change a test's colour check and Vulkan code only, so
  nothing the phone's CPU runs.

## 4. Results

### Main phone (Snapdragon 8+ Gen 1; Android 16; Termux + proot Ubuntu 26.04.1; .NET 10.0.115)

- `idrak devices` lists the CPU only: 4-wide SIMD, 126 of 135 kernels, 44 of 44 types read. It showed 6 or 7 threads,
  as Android brings cores online.
  - There is no CUDA (no `libcuda.so`), no HIP, and no Vulkan, because proot Ubuntu has no Vulkan loader
    (`libvulkan.so.1`).
  - Vulkan there would need the loader plus Mesa's Turnip, which the handoff forbids.
- Build in Release: 0 warnings, 0 errors.
- Smoke set (the handoff's groups, in batches of at most about 40): 203 passed, 1 failed (`gcn kernels: routing`,
  held).
- **Full suite on the CPU at `731148b6`: 1,451 passed, 101 failed, 38 skipped.** The 101 failures:
  - 12 `gcn kernels:` (held; 3b);
  - 83 document and font tests, which failed only because the samples were missing (below);
  - attention spans (fixed by `eed72a80`), the deferred load (`2167e423`) and audio playback (`02b2c751`);
  - 2 `cluster:` wake tests and `plugins: csharp`, which fail only inside proot (3c).
- At `02b2c751`, with the document samples in place: the document and font groups give **117 passed, 0 failed, 3
  skipped**. The 3 skips are `documents real`, which needs a folder of real PDFs. The three fixed tests pass again.
  - So on the main phone only the 12 held `gcn kernels:` tests and the 3 proot-only tests remain.

### Second PC (Windows laptop)

- **CPU, full suite at `02b2c751`** (document samples set, `NO_COLOR=1` in the shell): **1,553 passed, 15 failed, 22
  skipped.** The 15 failures:
  - 12 `gcn kernels:` and `hip cache` (held);
  - `vulkan reductions: a row's sums …` on `vulkan:1` (fixed by `d54537f6`);
  - `cluster: cli cluster init …` (fixed by `35c3eaad`).
- **`cuda:0`, full suite at `d54537f6`: 1,296 passed, 12 failed, 282 skipped.**
  - The 12 failures are all `gcn kernels:` (held).
  - The 282 skips:
    - 263 tests run on the CPU pass only;
    - 16 Vulkan tests, which are checked from the CPU's pass;
    - `kv float16`, whose binding range is Vulkan's;
    - `cli dev`, whose reference reader is Microsoft's;
    - `bert real` and `t5 real`, which wait for the owner's `tools/bert/make_tiny_bert.py --real` and
      `tools/t5/make_tiny_t5.py --real`.
  - Nothing new failed on CUDA.

## 5. The document samples

- The document and font tests need generated samples (`tools/documents/make_fixtures.py`).
- The owner's main PC pushed them to the **orphan branch `documents-samples`**:
  - commit `ba437e0b175d9a907d13ae74fb48fb10d33fd9fa`;
  - `samples/` (1,107 files) and `large/` (1,008 files);
  - made from `migration`'s `tools/documents` with the pinned `requirements.txt`;
  - `.gitattributes` holds `* -text`, so every file keeps its manifest's bytes.
- **Never commit to it.**
- On a PC: `git fetch origin documents-samples`, then `git worktree add <path> origin/documents-samples` (detached), and
  set `IDRAK_DOCUMENTS_SAMPLES=<path>/samples`. The workload and bench tests read `<path>/large` beside it.
- On a phone: `git clone --branch documents-samples --single-branch --depth 1 <repo> /root/idrak-documents-samples`
  inside Ubuntu, then set `IDRAK_DOCUMENTS_SAMPLES=/root/idrak-documents-samples/samples`.

## 6. How the runs were made

- Each run had its own `IDRAK_TUNING_CACHE`, and its own `IDRAK_VULKAN_TUNING_CACHE` where Vulkan could open, under
  `test-output/`.
- Every run used `IDRAK_TIMEOUT=1200` and `--progress --failures-file test-output/<…>`, with an empty stdin and a time
  limit. Long runs were detached and logged.
- The second PC's CUDA run: `IDRAK_DEVICES=cuda:0`, with `NO_COLOR` unset and `IDRAK_DOCUMENTS_SAMPLES` set.
- **Give a full GPU suite a long time limit.** With a cold tuning folder, `device proof` alone took hours (3d). The
  runner's per-test watchdog doesn't catch this, because each proved case counts as a step.
- The phone runs used the handoff's command shape. The full suite ran detached from Termux with `setsid nohup
  proot-distro login ubuntu -- … &`, its log was read in short SSH calls, and the wake lock was held throughout.
