# Handoff: Android phone testing of Idrak (branch `mobile-testing`)

This document is for a session that continues the **Android phone testing** of Idrak. It holds the current state of
the work, the phones, how to reach and set them up, what to run, the rules the work follows, and how to report.

Personal and network details (the phones' Wi-Fi addresses, SSH host keys, key paths) are **not** in this file; the
owner gives them in the session's prompt.

## 1. Where the work stands (2026-12-20)

- **Branch `migration`** holds all current work. `main` is not touched and nothing is merged into it.
  **This branch, `mobile-testing`, starts from `migration` at `e742617d`** and adds only this document.
- **The device rewrite is done** for the CPU, CUDA and Vulkan. HIP comes last, and the owner has no AMD card yet.
- **The registry wipe is repaired.** The wipe left 594 throwing "not on the new design yet" stubs in the library, plus
  more in the apps and samples. All are gone: none is left in `src`, `apps` or `samples`.
- **The tests the wipe deleted are back.** Every choice by name or by format is restored in one of the owner's two
  allowed forms (section 5).
- **Full-suite inventory, 2026-12-19/20, on the owner's PC**, with tuning on and a fresh tuning folder:

  | Run | Result |
  |---|---|
  | `tests/Idrak.Tests` on cpu | 1,551 passed, 17 failed, 21 skipped (16 min) |
  | `tests/Idrak.Tests` on cuda:0 | 1,280 passed, 28 failed |
  | `tests/Idrak.Tests` on vulkan:0 | 1,288 passed, 19 failed, 1 hung |
  | `tests/Idrak.Maui.Tests` on cpu | 113 of 113 |
  | `samples/Idrak.Samples.ArabicOcr.Tests` on cpu | 14 of 14 |

  - Every failure except **12 HIP tests** (the `gcn kernels:` group and the `hip cache` test, which wait for the HIP
    phase) is fixed on `migration`.
  - A confirming rerun of every one of those tests passed on its device: cpu 4/4, cuda:0 16/16, vulkan:0 21 passed and
    3 skipped by design.
- **The phones were last tested on 2026-11-21**, before most of the rewrite. Nothing since has run on ARM.

## 2. What this session does

1. Reach the primary test phone (section 3) and bring its clone up to this branch (section 4).
2. Build `tests/Idrak.Tests` in Release on the phone.
3. Run a **targeted CPU smoke set** first (section 6).
4. Then run the **full suite on the phone's CPU** once, as the inventory for ARM, and collect every failure.
5. Fix each failure **in the library**, never by loosening a test, unless the test is wrong. A wrong test needs its
   evidence in the commit message, for example a float64 reference.
6. Commit each fix to this branch and push it. Report each commit (section 8). The coordinating session on the PC
   reviews each commit and lands it on `migration`.
7. Only after the primary phone is clean: the tablet (the NEON-only check), then the Snapdragon phone, but only when
   the owner says so.

The phones test **the CPU only** for now. Vulkan on the phones comes later, when the owner asks. **Never install Turnip
(Mesa)** on them.

## 3. The phones

| | Primary test phone ("phone 2") | Tablet ("device 3") | Owner's main phone ("phone 1") |
|---|---|---|---|
| SoC | MediaTek Helio G99 (MT6789) | Snapdragon 680 (SM6225) | Snapdragon 8+ Gen 1 (SM8475) |
| Cores | 2 × Cortex-A76, 6 × Cortex-A55 | 4 × Cortex-A73, 4 × Cortex-A53 | 1 × X2, 3 × A710, 4 × A510 |
| ISA reported | asimddp (DotProd), **no i8mm**, no SVE | **base NEON only**: no DotProd, no i8mm, no SVE, no LSE atomics (Armv8.0) | asimddp and **i8mm**, no SVE |
| Use | always beside the owner's PC; test here first | the real-chip check of the NEON-only path | tested **only when the owner says** (in daily use) |
| Android | 16 | 12 (5.6 GB RAM + 4.2 GB swap) | — |

Together they cover the CPU kernels' three ARM paths: NEON only, DotProd, and DotProd with i8mm.

### Access

- The phones run **Termux** with `sshd` on **port 8022**, and an **Ubuntu 26.04.1** inside `proot-distro` 5.3.0.
- **The owner must have Termux open with `sshd` running and `termux-wake-lock` on.** Ask them when a phone doesn't
  answer. `pkill sshd` stops it.
- Login is by an SSH key the owner set up for the phones. On a new machine, make a key (`ssh-keygen -t ed25519`) and
  ask the owner to add its public key to the phone's `~/.ssh/authorized_keys` in Termux.
- Command shape: Ubuntu runs inside proot, and a non-interactive bash doesn't read `.bashrc`, so pass the GC setting on
  the command. Without it, the build fails trying to reserve 256 GiB.

  ```sh
  ssh -i <key> -o BatchMode=yes -p 8022 <phone address> \
    "proot-distro login ubuntu -- env DOTNET_GCRegionRange=0x800000000 bash -c 'cd ~/Idrak && <command>'"
  ```

  The `/proc/self/fd` warnings from proot are harmless.

### Known trouble

- On 2026-11-21, Termux's `sshd` died during long, heavy work once the owner had left: "closed by remote host", then
  "connection refused". Likely causes are Android's background kill or the Android 12+ phantom-process killer.
- Settings the owner was given: the battery set to *Unrestricted* or *manage manually*, and on Android 14+, Developer
  options → *Disable child process restrictions*.
- **Run anything long detached** inside Ubuntu, so a dropped SSH connection doesn't kill it. Use `nohup setsid … &`,
  output to a log under `~/Idrak/test-output/`. Then read the log in later, short SSH calls; never keep one connection
  open for hours.

## 4. Bringing a phone's clone up to date

The clones were made with `git clone --branch migration --single-branch --depth 1` into `~/Idrak` (inside Ubuntu). To
take this branch and its latest commits:

```sh
cd ~/Idrak
git remote set-branches --add origin mobile-testing
git fetch --depth 1 origin mobile-testing
git checkout -B mobile-testing origin/mobile-testing
git log -1 --format='%H %s'
```

- After each later push, run `git fetch --depth 1 origin mobile-testing` again, then
  `git reset --hard origin/mobile-testing`. **Only on the phone's own clone**, and only while it has no local changes.
- When the coordinator tells you `migration` moved, merge it into this branch on your working machine (not on the
  phone), push, then fetch on the phone.
- .NET: `dotnet-sdk-10.0` 10.0.115 from Ubuntu's packages is installed in each phone's Ubuntu.

## 5. Rules (the owner's; they hold for this session)

**General**

- **Ignore the repository's `CLAUDE.md`**: the owner switched it off. The rules here replace it.
- Work on **this branch**. Never push `main`, never force-push, never `git stash`, never rewrite pushed commits.
- Commit messages go in a file and are committed with `git commit -F <file>`. They end with the attribution lines your
  own session gives you.
- Commit messages and code comments **cite no short-run timings or card figures**. They name CUDA, Vulkan or the CPU,
  never "the GPU".
- Never print a token, password or credential. Never read anything outside this repository that the owner didn't point
  you to. Keep the owner's personal details out of commits, docs and requests to outside services.
- Use they/them for the owner.
- Answer the owner first. Ask ambiguous instructions in one line. Judge objections part by part; don't flip to
  agreement.
- Report what changed, concisely. Fix found issues at once; never keep a "found, not fixed" list.

**Library design**

- Element types go through `IElementType` / `TypeDescription`. **No type names in code.**
- **No widening of stored values in memory**, only in registers, and **no narrowing of weights**. Inference keeps a
  checkpoint's own type; training keeps a float32 master of what it trains. Readers keep each tensor's stored type.
  Token ids are int32 index words.
- Results never depend on tuning. A change that alters the summation order or the rounding of x must pass a float64
  reference plus perplexity.
- **Card-agnostic**: nothing tuned for one chip. Choices are measured at run time.
- New device features sit behind an `IDRAK_CPU_HIDE` / `IDRAK_CUDA_HIDE` / `IDRAK_VULKAN_HIDE` name, with a fallback. A
  candidate that never wins on any measured shape is removed, because every candidate costs first-run time.
- **Tie rule**: every tie within 3 % is re-timed head to head in the real step, and the faster wins.
- **No-dictionary rule, the whole library (`src`)**:
  - **Forbidden**: associative containers (Dictionary, HashSet, ConcurrentDictionary, Frozen*, Sorted*,
    ConditionalWeakTable); search by name, key or content; fill-on-miss memos; anything keyed by type; text patching
    of generated PTX or SPIR-V; `[ThreadStatic]`.
  - **Allowed**: fields on the owner; lists walked in order; fixed arrays at a computed position (an index, a size
    class with 8 per power of two, a device ordinal); neighbour links.
  - **Exceptions**: the per-machine tuning-choices record; a writer or reader mapping its own ids (SPIR-V, ONNX,
    safetensors metadata); tokenizer vocabulary and merges; the tokenizer trainer's counts; a file format's named keys.
  - **Choosing by name or by format** takes one of two forms: (1) a fixed switch over a package's own built-in names,
    case ignored; or (2) a list the caller hands over, walked in order, each item asked whether it is the one. Anything
    else fails with "not registered".
  - Existing containers are removed later, in their own phase. **No fix may add one.**

**Runs**

- **Tuning stays on.** Never set `IDRAK_AUTOTUNE=0`.
- **Never use the default tuning folders.** Every run sets `IDRAK_TUNING_CACHE` (and `IDRAK_VULKAN_TUNING_CACHE`) to its
  own folder under `test-output/`.
- **Use the repository's own build.** Never a globally installed `idrak` tool.
- **Narrow test runs by default**: a filter naming the code changed, at most about 40 tests a run. The full suite is
  allowed when really needed (the ARM inventory in section 2 is such a case), never as a routine check.
- Every process gets an empty stdin and a time limit. Long runs are detached and logged.
- All output goes under `test-output/` (git ignores it).

## 6. What to run on a phone

**Build:**

```sh
dotnet build -c Release tests/Idrak.Tests -nodeReuse:false -p:UseSharedCompilation=false
```

0 warnings and 0 errors are expected. On 2026-11-21 the first build took about 24 min on the MediaTek and about 7 min
on the Snapdragon.

**Test runner:**

```sh
IDRAK_DEVICES=cpu IDRAK_TUNING_CACHE=$PWD/test-output/phone/tuning IDRAK_TIMEOUT=1200 IDRAK_FILTER='<filter>' \
  dotnet run -c Release --no-build --project tests/Idrak.Tests -- --progress --failures-file test-output/phone/fails.txt
```

- Use `--list` (with the same `IDRAK_FILTER`) to see what a filter selects before running it.
- `IDRAK_FILTER` takes texts split at `|`; a test runs if its name contains one of them, case ignored.

**Smoke set first** (the CPU kernels and what they feed): the groups `typed operands`, `matmul`, `cpu tuning`,
`stored layers`, `kv stored`, `index words`, `tokenizer`, `engine`, `gguf`, `moe placement`, `fill-in-middle`. Run them
in batches of at most about 40.

**Then the full suite on the CPU**, detached, with its own tuning folder, `--progress --failures-file`. On the PC it
took 16 min; expect a few hours on the MediaTek. Check the log in short SSH calls.

**The CPU's paths on these chips**, worth naming in reports:

- `IDRAK_CPU_VECTORS` (auto, native, portable, scalar) chooses the kernels' vector paths.
- The tablet has no DotProd, so the int8 dot paths must fall back to plain NEON there with the same results.
- The i8mm paths run only on the Snapdragon phone.

## 7. Speed, if the owner asks

`idrak bench` from the repository's own CLI build (`src/Idrak.Cli`), with the library's settings as environment
variables, `--save` and `--compare`. Measure the speed only after the tests pass, and report every round. On the PC,
the llama.cpp b12751 reference is the yardstick; on the phones, compare against the phone's own earlier runs.

## 8. Reporting each fix

For every commit pushed to `mobile-testing`, give:

- its full hash and parent;
- `git show --stat`;
- a clean `git status`;
- what failed (the test's name and message, and the phone);
- what fixed it;
- which tests now pass, and on which phone.

The coordinator lands each commit on `migration` and tells you when to merge `migration` back into this branch.

## 9. What comes after the phones (not this session's work unless asked)

1. The speed list. It includes the tensor-core and cooperative-matrix lanes for the stored KV cache, a token-major
   attention output, the mapped-font first-line time, the CPU memory pool's caching of sizes that are never reused, and
   the per-step syncs of PPO on Vulkan.
2. The library-wide dictionary removal.
3. HIP, last.
