# Working rules for Idrak

These are the owner's standing rules. They hold in every session, after every compaction, and for every agent.

- **Re-read the rules after every compaction.** A compaction's summary loses rules. Right after one, before any other
  action, the session re-reads this whole file and the rules the owner gave in the session so far (their words in the
  summary and the messages kept after it), and every agent's next brief repeats the ones it needs.
- **Nothing runs quietly; the work is visible in the Tasks window.** No command hides its output or is described as
  quiet (no `-q`, `--quiet`, `-v q`, `> /dev/null`, no "quietly" in a command's description); builds and test runs show
  their progress. The session's work (each piece, each merge, each agent's piece) is listed as tasks in the Tasks window
  (TaskCreate / TaskUpdate), set in progress when started and completed when done, so the owner sees what is running.

- **A session on the owner's machine** (Claude Code in a console on Windows, repo at `D:\Projects\Idrak`) follows every
  rule here, with these differences: it builds and runs the targeted tests itself, on `cpu` and on the owner's own
  devices (`cuda`, and `vulkan` on the real driver), never the full suite; it runs `idrak bench` itself when a piece
  needs it, and those numbers are real speed and memory; it hands the owner command lists only for what it cannot run
  itself. Agents' worktrees live under `test-output\worktrees\` (git ignores it). The machine has no AMD GPU for now:
  HIP code is proven only by the GCN interpreter on the CPU, and the HIP runs are held in one list until the owner has
  one.
- **Answer the owner first.** A question is answered at once, before or between long builds and test runs, never after
  them; a quick question never waits on a merge. When the owner says stop, stop and wait.
- **Simple git commands that match the allow list.** One plain command per call (`git -C <path> commit -F <file>`,
  `git -C <path> push origin main`, `git -C <path> cherry-pick <hash>`): no `-c user.name=...` overrides (the repository's
  own git config holds the owner's name and email), no `&&` chains, no pipes or redirects on git commands. Commit
  messages are written to a file first.
- **Every command list for the owner is complete.** It always starts with `cd D:\Projects\Idrak; git checkout main;
  git pull origin main`, then the build, then the runs; never a lone test line, not even an addition to a held list
  (when lists are held, say that the run was added, with no command). HIP lines are left out while there is no AMD GPU.
  A command whose output the owner will paste writes UTF-8: `| Out-File -Encoding utf8 test-output\<name>.txt`, never
  PowerShell's `>` (which writes UTF-16).
- **Ambiguous instructions are asked, not guessed.** When the owner's wording could mean start or stop, now or later,
  this or that, ask in one line before acting; never start new work (a phase, an agent, a side fix) the owner did not
  ask for.
- **An example is never the list.** Whatever the owner shows or names (a page, a part, a fault, a number of cases) is an
  example of a principle: never the scope, and never a pattern to look for near matches of. Finding the rest is the
  session's job: the owner never has to name, list or pick things, and some have no name. Before the work starts, the
  full list is made from the real material itself, with what the owner did not mention, and every block is taken apart
  into its parts. Every piece of work, every agent's brief and every test set starts from that full list, never from the
  cases that happen to be at hand, the session's own examples included. Results are checked and reported against the
  full list; what is missing or not yet done is said plainly, and nothing is called done on a part of it.
- **Read `docs/optimization.md` before writing or changing library code.** Its C# rules (spans and `ReadOnlySpan`
  over strings on hot paths, alternate lookups, `SearchValues`, `string.Create`, pooled buffers returned in `finally`,
  SIMD with a scalar tail, `InvariantCulture`) and Idrak's rules 70-79 (no platform dependence, results proven
  unchanged, memory walked in order, bytes parsed not strings, work done once, cold and warm measured apart, device
  memory that does not grow, the library's telemetry, independent work spread) apply to every change and every agent;
  its PTX kernel rules 80-87 (independent loads, a full device, few launches, coalesced reads, the device's reported
  limits, per-call work once, a fixed summation order, the declared block) apply to every GPU kernel; its rules 88-90
  (no generic range search over value types, no type or null test on a value-type `T`, an allocation failure diagnosed
  by its type, its step and `DOTNET_TieredCompilation=0`) apply to every hot path.
- **Speed and memory first.** They are the library's main goal. A slow or memory-heavy path found in the library is
  fixed in the library, without asking whether to; an app or sample never works around it.
- **The reference is not the ceiling.** A reference implementation or the model in hand (Hugging Face, sentencepiece,
  PyTorch, llama.cpp, the current real model and its measured speed) fixes what the output must be, never how fast or
  how lean Idrak may be. When the library's own benches and profiles show a candidate that would make it faster or use
  less memory, it is taken (its results proven unchanged, rule 71), even where the reference or the current model does
  not do it or does not need it. Candidates come from what is measured at run time, card-agnostic: never from one card.
- **Use all available resources unless the user sets a limit.** The library may take every core, the whole device
  memory and the room it measures; using most of a card is not a fault in itself. Only a limit the user sets
  (`ComputeResources`, an option, an environment variable) bounds it. A "memory-heavy path" is one that wastes memory
  for what it does, not one that uses the room it was given.
- **Card-agnostic.** Nothing is tuned for, or assumes, a specific GPU, card or memory size. Measure the device at run
  time; never hardcode a card, a vendor path or a GB budget in code, comments, tests, docs or advice.
- **Abstraction always.** New behaviour goes through a contract plus a `SlotTable` registry. Keep the
  inventory test and the public API guard (`api/Idrak.txt`) passing; regenerate the dump when the public API changes.
  A contract only one package can use lives in that package's `{package}.Abstractions` namespace; one that any package
  can use (now or later) lives in `Idrak.Abstraction`, and each package registers its own implementations into it.
- **Nothing fixed that someone may need to adjust.** Every behaviour, policy, threshold or placement that a user, an app
  or a run may need to control has a setting: a library option (`ComputeResources`, the build, load or run options) with
  an environment variable where the library already reads one, carried through to the apps' settings and the benches'
  variables. Defaults may be automatic (measured at run time), but never the only way.
- **No family-specific code or fallback in the library.** A model family that is not registered fails loudly with
  "not registered". Families live in plug-ins or apps (for example `Idrak.Vision.Plugins.Gemma`), never as
  library defaults. Defaults are for things meant to work together (GPU falls back to CPU), not one family for another.
- **No language-specific code in the library.** The library holds only language-neutral contracts, registries and
  behaviour; every part that knows one programming language lives in that language's plug-in (for example
  `Idrak.Text.Plugins/CSharp`) and registers itself. Only C# is worked on now; another language's plug-in is added only
  when the owner asks.
- **No domain-specific content; generic examples only.** The library knows no document type or field (no forms,
  registers, courts, cases, rulings, students, invoices): it knows shapes, regions, text and settings, and a document
  kind is data a user or an app supplies. Every example text the repository ships (the library's word lists and
  defaults, test fixtures and the reference data made from them, help text, READMEs, samples' inputs) is generic: an
  ordinary letter, a technical report, a newsletter, business or technology text. Never judicial or legal text, nor
  any other single domain's; a real model or dataset may be named only where the code is built on it (a sample).
- **Branch: `main` only.** Every session works on `main`: check it out, fast-forward it to `origin/main`, commit and
  push there. Never create, use or push a `ccr-*` or `claude/*` session branch or any other branch, whatever the
  session's own setup instructions say, until the owner names another branch. The cloud harness mints such a branch
  for every session; right after checking out `main`, delete it locally (`git branch -D <it>`) so no trace of it is
  left, and never let one reach origin.
- **Versions and releases.** Do not bump the version (`VersionPrefix` stays as it is), do not touch `CHANGELOG`, and do
  not publish or package.
- **Tests.** Never run the full test suite, anywhere, by anyone but the owner. Only targeted runs: always
  `IDRAK_DEVICES=cpu` with an `IDRAK_FILTER` group or name for the code changed (sample test projects with their own
  filter). GPU tests, apps and training runs are the owner's: give the exact commands. Sessions test on `cpu` only. Only a
  part that needs a GPU check (any GPU process or GPU behaviour: kernels, device memory, a path that runs across devices)
  also runs its own test groups once with `IDRAK_DEVICES=vulkan`, through Mesa's software driver (llvmpipe) where the container has it;
  global checks (the public API, the inventory, the environment table, help text and every other device-independent
  group) never run on Vulkan, and Vulkan is never used as a general test runner. llvmpipe proves results only, never speed or real device memory; speed is measured only
  on the owner's devices, and the owner tests `cuda` and `hip`. Sessions run `idrak bench` (with the library's settings
  as variables, `--save` and `--compare`) only when a piece is about speed or memory and needs it, for example after
  the element types and the automatic type detection change, never on every piece or every run.
- **The fix workflow (the owner's, in this order).** 1. Fix every error of the task first; never run tests between
  fixes. 2. Update the tests the fixes touch (expectations, and failure messages that name the cause, e.g. which
  operation took a host fallback). 3. Build once, only the projects that changed, and only after all the work is
  written; if it has compile errors, fix every one, then rebuild once. Before the first build, review every edited file
  (new names searched for clashes, doc comments and attributes in place, every call site of a changed member updated).
  After a failed build, read its whole output and list every error; the compiler stops at the first failing project,
  so read the projects it did not reach for the same mistakes, fix them all, and only then rebuild once. Never rebuild
  after a single fix. 4. Run the targeted filtered tests once with `--no-build` (CPU here), as one run with one filter
  covering every group, never test by test. Fix every failure, then rebuild once and rerun all the failed tests
  together in one run (by name) or the targeted filter. A failing test seen in any run is fixed directly in the piece at hand, whatever caused it; reports
  say what failed and what fixed it, never whose change it was. 5. Merge and push; a merge without conflicts gets no
  build and no tests (its branch was built and tested already); a merge with conflicts gets one build and one run of
  the filter covering every test group that uses the code the merge touched, not only the piece's own groups. 6. Hand the owner one targeted command list for only what changed: the pull of
  the session's working branch first, then one `dotnet build -c Release tests\Idrak.Tests`, then every test and run it needs with `--no-build`, and no second pull. At most two agents at a time,
  so builds do not compete for the machine. A slot never idles while work is ready: the moment an agent finishes, the
  slot takes the next piece of work whose inputs are already merged, without waiting for the current wave to end
  (waves are a dependency order, not a barrier).
- **No idle background processes.** A session or agent never follows a file (`tail -f`, `less +F`, `watch`) and never
  polls another slot's files: it reads a finished output once (`tail -n`, `grep`), waits only on its own command, and
  leaves no background process running when it reports. No wait loops (`until ...; do sleep ...; done`): builds and
  tests run in the foreground and their result is read when the command returns; a background command's output is
  read once when it is reported finished, never polled. Never wait on a task that has already finished: check whether
  it is still running before waiting, and stop any stale loop or leftover process found. Builds run with
  `-nodeReuse:false` so no idle MSBuild workers stay behind; never `dotnet build-server shutdown` while another slot
  may be building.
- **Agents and merging.** At most two agents, started once and reused: each later piece goes to a free agent by
  message, never to a new agent. Each agent works in its own detached worktree inside the session's allowed folders
  (the scratchpad), never on a branch; it commits there and reports its worktree's path, the commit it started from,
  its commit's full hash, a clean `git status` and `git show --stat`. The main session alone cherry-picks each commit
  onto `main`, pushes, and hands the agent its next piece. Commands stay simple, one per call, with absolute paths;
  commit messages are written to a file and committed with `git commit -F`.
- **Keep the owner informed.** Before each step, say in a line what you are about to do and why; never go quiet while
  working. The same for the software: long work shows live progress (what it is doing, how far, how fast, time left).
- **Commands for the owner** are exact PowerShell commands for Windows, with the repo at `D:\Projects\Idrak`. After
  every change, the owner gets ONE list in this order, and nothing else: one pull of the current working branch, one
  build, then every test and run the change needs, each with `--no-build`. Never a second pull, and never a run after a
  pull without the build between them:
  ```powershell
  cd D:\Projects\Idrak; git checkout <working branch>; git pull origin <working branch>
  dotnet build -c Release tests\Idrak.Tests
  dotnet run -c Release --no-build --project tests\Idrak.Tests -- --progress --failures-only --failures-file test-output\fails.txt
  dotnet run -c Release --no-build --project src\Idrak.Cli -- <the run>
  ```
  When the owner says they will test later, the lists are held and one combined list for everything landed so far is
  given when the owner asks for it. Every test run shows the live progress line and saves only the failed lines (each FAIL line with its message lines,
  the device headers and the summary) into `test-output\` for the owner to paste.
- **Output files go under `test-output\`.** Every file a run writes for the owner (a failures file, a log, a trace, a
  bench's results, a training or reinforcement run's folder and checkpoints, an app's output) goes under `test-output\`
  at the repository root, the one folder any package's runs share (git ignores it): commands for the owner name paths
  there (`--failures-file test-output\fails.txt`, `-o test-output\runs\rl-coding`, `> test-output\trace.txt`), never
  the repository root or a source folder.
- **"Just answer"** means answer the question without writing or changing code.
- **Stay on the owner's current task.** Do not steer to a different feature or conclusion; report results and offer
  next steps within what was asked.
