// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak;
using Idrak.Generation;
using Idrak.Models;
using Idrak.Text;
using BenchFill = global::Idrak.Cli.Commands.Measure.BenchFill;
using BenchSettle = global::Idrak.Cli.Commands.Measure.BenchSettle;
using BenchTiming = global::Idrak.Cli.Commands.Measure.BenchTiming;

// The idrak tool's Measure and Retrieval groups (bench, eval, perplexity, profile, check, tuning show, rag ...), run
// in-process through CommandLine.Run on the tiny fixture model and texts made here; speeds are not checked, only the
// output's shape.
internal abstract partial class DesktopTests : Tests
{
    private static readonly (string Name, Action<Device> Run)[] CliMeasureGroup =
    [
        ("cli measure: every command has help with an example and its environment; short forms are its own", d => { CpuOnly(d); CliMeasureHelp(); }),
        ("cli measure: bench without a model runs the kernel benchmarks (JSON shape, cold and warm apart, the cold call's compiling, --save and --compare)", CliBenchKernels),
        ("cli measure: bench warm-up settles on a fake clock: the first call apart with the JIT's share of it, rounds until they agree and nothing compiles, the median", d => { CpuOnly(d); CliBenchSettle(); }),
        ("cli measure: bench usage errors exit with 2", d => { CpuOnly(d); CliBenchErrors(); }),
        ("cli measure: bench with a model records its fill (the most runs, a whole generation every N runs of the prompt alone, the runs it added, whether it stopped on runs that changed no open choice): the defaults, --fill-rounds, --fill-full-every and --fill-stall's variable, the stall rule", d => { CpuOnly(d); CliBenchFill(); }),
        ("cli measure: tuning show reads the CPU, CUDA and Vulkan caches; --reset clears one", d => { CpuOnly(d); CliTuningShow(); }),
        ("cli measure: profile --pass prompt holds the KV cache a generator of the model makes for its window (TextGenerator.ChosenCacheLayout: auto the precision gate's choice over the attention layers), the cache bench and run take, and names it", d => { CpuOnly(d); CliProfileCache(); }),
    ];

    private static readonly (string Name, Action<Device> Run)[] CliRetrievalGroup =
    [
        ("cli retrieval: rag index, search and eval with keywords", d => { CpuOnly(d); CliRagKeywords(); }),
    ];

    private static string MeasureModel => TestData("gguf/tiny-llama-hf");

    // Runs idrak with a cache and config of its own; returns the exit code and both outputs.
    private static (int Code, string Output, string Error) MeasureIdrak(string cache, params string[] args)
    {
        var output = new StringWriter();
        var error = new StringWriter();
        int code = global::Idrak.Cli.CommandLine.Run([.. args, "--cache", cache, "--config", Path.Combine(cache, "no-config.json")], output, error);
        return (code, output.ToString(), error.ToString());
    }

    private static JsonObject IdrakJson(string cache, params string[] args)
    {
        var (code, output, error) = MeasureIdrak(cache, [.. args, "-j"]);
        Check(code == 0, $"idrak {string.Join(' ', args)} exited with {code}: {error}{output}");
        return JsonNode.Parse(output) as JsonObject ?? throw new Exception($"not one JSON object: {output}");
    }

    private static string MeasureTemp()
    {
        string folder = Path.Combine(Path.GetTempPath(), "idrak-cli-measure-" + Guid.NewGuid().ToString("N")[..8]);
        Directory.CreateDirectory(folder);
        return folder;
    }

    private static void CliMeasureHelp()
    {
        string cache = MeasureTemp();
        try
        {
            var group = global::Idrak.Cli.Commands.MeasureCommands.All.Concat(global::Idrak.Cli.Commands.RetrievalCommands.All).ToList();
            Check(group.Count == 11, $"11 commands, got {group.Count}");
            foreach (var command in group)
            {
                var (code, output, _) = MeasureIdrak(cache, ["help", .. command.Name.Split(' ')]);
                Check(code == 0 && output.Contains("Examples:") && output.Contains("Environment (idrak help env for all):") && output.Contains($"idrak {command.Name}"), $"help {command.Name}: {output}");
                foreach (var (shortForm, longForm) in command.ShortForms)
                {
                    Check(!global::Idrak.Cli.CommandContext.CommonShortForms.ContainsKey(shortForm), $"{command.Name}: {shortForm} is a common short form");
                    Check(command.ValueOptions.Contains(longForm) || command.Flags.Contains(longForm), $"{command.Name}: {shortForm} names unknown {longForm}");
                }
            }

            Check(MeasureIdrak(cache, "b", "--help").Output.Contains("idrak bench"), "the alias b selects bench");
        }
        finally
        {
            Directory.Delete(cache, true);
        }
    }

    // The profile's prompt pass against a generator of the same model: one layout. A context made from auto itself holds
    // float32 (no layers to judge), which the profile once ran while bench and run held the gate's choice.
    private static void CliProfileCache()
    {
        string cache = MeasureTemp();
        try
        {
            const int Prompt = 8;
            var json = IdrakJson(cache, "profile", MeasureModel, "--pass", "prompt", "--prompt-tokens", "8", "-d", "cpu");
            using var model = PretrainedModel.Load(MeasureModel, new PretrainedOptions { Device = Device.Cpu, Families = Idrak.Text.Plugins.BuiltInFamilies.All });
            // The profile's window: the prompt, its timed pass and four more (ProfileCommand).
            var chosen = model.CreateGenerator(Idrak.Abstraction.Generation.KeyValueLayouts.DefaultLayout, Prompt + 1 + 4).ChosenCacheLayout;
            string expected = Idrak.Abstraction.Generation.KeyValueLayouts.NameOf(chosen);
            Check(expected != "auto" && (string?)json["kv"] == expected, $"the profile's KV cache {(string?)json["kv"]}, a generator's for its window {expected}");
        }
        finally
        {
            Directory.Delete(cache, true);
        }
    }

    private static void CliBenchKernels(Device device)
    {
        string cache = MeasureTemp();
        try
        {
            var json = IdrakJson(cache, "bench", "--small", "-n", "1", "-d", device.ToString());
            Check((string?)json["kind"] == "kernels" && (string?)json["device"] == device.ToString(), json.ToJsonString());
            Check((string?)json["timing"] == BenchTiming.Method && (string?)json["settings"]!["statistic"] == "median"
                  && (double)json["settings"]!["warmup"]!["budget_ms"]! == 2000 && (int)json["settings"]!["warmup"]!["rounds"]! == 3,
                $"the timing method and the default warm-up are recorded: {json["settings"]?.ToJsonString()}");
            var results = json["results"]!.AsArray();
            Check(results.Count == 2 + 2, $"2 matmul and 2 attention results (float32, two sizes and two cache lengths), got {results.Count}");
            foreach (var r in results)
            {
                Check(r!["name"] is not null && (double)r["value"]! > 0 && r["unit"] is not null, $"result {r.ToJsonString()}");
                Check((double?)r["cold"] > 0 && (int?)r["warmup_calls"] >= 0 && (int?)r["warmup_calls"] <= BenchSettle.Default.MaxCalls && r["settled"] is not null,
                    $"each kernel result has its first call (cold) apart, its warm-up calls and whether it settled: {r.ToJsonString()}");
                Check((double?)r["cold_jit_ms"] >= 0 && (long?)r["cold_jit_methods"] >= 0,
                    $"each kernel result has the JIT's share of its first call (ms and methods): {r.ToJsonString()}");
            }

            JsonObject? capped = null;
            WithEnvironment(new Dictionary<string, string?> { [BenchSettle.CallsVariable] = "3" },
                () => capped = IdrakJson(cache, "bench", "--small", "-n", "1", "--kernels", "matmul", "-d", device.ToString()));
            Check((int)capped!["settings"]!["warmup"]!["max_calls"]! == 3 && capped["results"]!.AsArray().All(r => (int)r!["warmup_calls"]! <= 3),
                $"{BenchSettle.CallsVariable}=3 caps the warm-up: {capped.ToJsonString()}");

            string[] matmul = ["bench", "--small", "-n", "1", "--kernels", "matmul", "--warmup", "100ms", "-d", device.ToString()];
            var (code, text, _) = MeasureIdrak(cache, [.. matmul, "-v"]);
            Check(code == 0 && text.Contains("matmul 128x128x128 float32") && text.Contains("GFLOP/s") && text.Contains("Cold") && text.Contains("median"), text);
            Check(System.Text.RegularExpressions.Regex.IsMatch(text, @" warm, [0-9.]+ cold \([0-9.]+ ms of it compiling \d+ methods\); (not )?settled after \d+ warm-up calls"),
                $"-v: each measurement's line names the JIT's share of its first call: {text}");

            // --save keeps the method; --compare against it compares warm with warm and cold with cold, and against
            // results saved before the method was recorded (no "timing", no cold values) it says the method changed.
            IdrakJson(cache, [.. matmul, "--save", "kernels"]);
            var compared = IdrakJson(cache, [.. matmul, "--compare", "kernels"]);
            var rows = compared["compare"]!["results"]!.AsArray();
            Check(rows.Count == 2 && (bool)compared["compare"]!["same_timing"]! && rows.All(r => (double?)r!["saved_cold"] > 0 && r["cold_change"] is not null),
                $"compared with the same method, cold values included: {compared["compare"]!.ToJsonString()}");
            string savedPath = Path.Combine(cache, "bench", "kernels.json");
            var old = JsonNode.Parse(File.ReadAllText(savedPath))!.AsObject();
            old.Remove("timing");
            foreach (var r in old["results"]!.AsArray())
            {
                r!.AsObject().Remove("cold");
                r.AsObject().Remove("cold_jit_ms");
                r.AsObject().Remove("cold_jit_methods");
            }

            File.WriteAllText(Path.Combine(cache, "bench", "old.json"), old.ToJsonString());
            var (oldCode, oldText, _) = MeasureIdrak(cache, [.. matmul, "--compare", "old"]);
            Check(oldCode == 0 && oldText.Contains("was timed another way") && oldText.Contains("mean-after-one-warmup") && oldText.Contains("Against 'old'"),
                $"results saved before the timing method still compare, with a note: {oldText}");
        }
        finally
        {
            Directory.Delete(cache, true);
        }
    }

    // The kernel benchmarks' timing on a fake clock (µs ticks) and a fake JIT count: the first call is the cold one;
    // warm-up rounds of at least 1 ms run while the JIT keeps compiling and until three rounds' medians agree; the
    // timed calls' median ignores an outlier a mean would not.
    private static void CliBenchSettle()
    {
        long now = 0, compiled = 0;
        int call = 0, drains = 0, betweens = 0;
        void Run()
        {
            int i = call++;
            now += i == 0 ? 5000 : i <= 40 ? 300 : i % 7 == 0 ? 1000 : 100;    // cold, unoptimized, then optimized with an outlier every 7th call
            if (i < 45)
            {
                compiled++;                                                  // the JIT is still compiling
            }
        }

        var settle = new BenchSettle(0.05, 3, TimeSpan.FromMilliseconds(1), TimeSpan.FromSeconds(1), 10_000);
        var time = BenchTiming.Measure(Run, () => drains++, 9, settle, () => betweens++, () => now, 1e6, () => compiled, () => TimeSpan.FromMilliseconds(compiled * 0.5));
        Check(time.ColdMicros == 5000, $"the first call apart: {time.ColdMicros} µs, expected 5000");
        Check(time.ColdJitMethods == 1 && time.ColdJitMilliseconds == 0.5,
            $"the JIT's share of the first call (one method, 0.5 ms): {time.ColdJitMethods} methods, {time.ColdJitMilliseconds} ms");
        Check(time.Settled && time.WarmupCalls == 63, $"settled once three rounds agree and the JIT is quiet (call 63): settled {time.Settled}, {time.WarmupCalls} calls");
        Check(time.Micros == 100, $"the median of the timed calls (one 1000 µs outlier among 9): {time.Micros} µs, expected 100");
        Check(drains == 2 * (1 + 63 + 9) && betweens == 1 + 63 + 9, $"every call drained before and after, with the reset before it: {drains} drains, {betweens} resets");

        // A JIT that never goes quiet: the call limit, then the time budget, stop the warm-up unsettled.
        now = 0;
        call = 1;
        int busy = 0;
        var limited = BenchTiming.Measure(Run, () => { }, 3, settle with { MaxCalls = 50 }, null, () => now, 1e6, () => busy++);
        Check(!limited.Settled && limited.WarmupCalls == 50, $"stopped at the call limit: settled {limited.Settled}, {limited.WarmupCalls} calls");
        call = 1;
        long start = now;
        var budgeted = BenchTiming.Measure(Run, () => { }, 3, settle with { Budget = TimeSpan.FromMilliseconds(100) }, null, () => now, 1e6, () => busy++);
        Check(!budgeted.Settled && now - start is >= 100_000 and < 106_000, $"stopped at the budget: settled {budgeted.Settled}, {now - start} µs");
        var none = BenchTiming.Measure(Run, () => { }, 3, settle with { Budget = TimeSpan.Zero }, null, () => now, 1e6, () => compiled);
        Check(none.WarmupCalls == 0 && !none.Settled, $"a zero budget: no warm-up beyond the cold call ({none.WarmupCalls})");

        Check(BenchTiming.Agree([300, 100, 104, 103], 3, 0.05) && !BenchTiming.Agree([100, 106], 2, 0.05) && !BenchTiming.Agree([100, 100], 3, 0.05),
            "rounds agree when the last ones lie within the tolerance of the smallest, and only when there are enough");
        Check(BenchTiming.Median([5, 1, 3]) == 3 && BenchTiming.Median([4, 1, 3, 2]) == 2.5 && BenchTiming.Median([]) == 0, "median");
    }

    private static void CliBenchErrors()
    {
        string cache = MeasureTemp();
        try
        {
            Check(MeasureIdrak(cache, "bench", "--kernels", "nope").Code == 2, "unknown kernel");
            Check(MeasureIdrak(cache, "bench", "--compare", "missing").Error.Contains("No saved results"), "missing saved results");
            Check(MeasureIdrak(cache, "bench", MeasureModel, "--small").Code == 2, "--small with a model");
            Check(MeasureIdrak(cache, "bench", "-d", "cpu", "--devices", "cpu").Code == 2, "--device with --devices");
            Check(MeasureIdrak(cache, "bench", "--save", "../x", "--small", "--kernels", "matmul").Code == 2, "a path as a name");
            Check(MeasureIdrak(cache, "bench", "--settle", "0").Code == 2, "--settle 0");
            Check(MeasureIdrak(cache, "bench", "--warmup", "soon").Code == 2, "--warmup without a duration");
            Check(MeasureIdrak(cache, "bench", "--settle-rounds", "0").Code == 2, "--settle-rounds 0");
            Check(MeasureIdrak(cache, "bench", MeasureModel, "--warmup", "1s").Code == 2, "--warmup with a model");
            Check(MeasureIdrak(cache, "bench", "--fill-rounds", "5").Error.Contains("--fill-rounds", StringComparison.Ordinal), "--fill-rounds without a model");
            var full = MeasureIdrak(cache, "bench", MeasureModel, "-n", "1", "--tokens", "2", "--prompt-tokens", "4", "--fill-full-every", "0");
            Check(full.Code == 2 && full.Error.Contains("--fill-full-every", StringComparison.Ordinal), $"--fill-full-every 0: {full.Code} {full.Error}");
            (int Code, string Output, string Error) bad = (0, "", "");
            WithEnvironment(new Dictionary<string, string?> { [BenchSettle.SettleVariable] = "lots" }, () => bad = MeasureIdrak(cache, "bench", "--kernels", "matmul"));
            Check(bad.Code == 2 && bad.Error.Contains(BenchSettle.SettleVariable), $"a bad {BenchSettle.SettleVariable} is a usage error naming it: {bad.Code} {bad.Error}");
        }
        finally
        {
            Directory.Delete(cache, true);
        }
    }

    private static void CliBenchFill()
    {
        string cache = MeasureTemp();
        try
        {
            string[] bench = ["bench", MeasureModel, "-n", "1", "--tokens", "2", "--prompt-tokens", "4", "-d", "cpu"];
            var fill = IdrakJson(cache, bench)["settings"]!["fill"]!;
            Check((int)fill["rounds"]! == BenchFill.Default.Rounds && (int)fill["full_every"]! == BenchFill.Default.FullEvery && (int)fill["runs"]! >= 0
                  && (int)fill["stall"]! == BenchFill.Default.Stall && fill["stalled"] is not null
                  && (int)fill["prompt_alone"]! <= (int)fill["runs"]!, $"the defaults recorded, with the runs the fill added: {fill.ToJsonString()}");

            // The fill stops once Stall runs in a row left the open choices as they were; any change starts the count again.
            var stall = new global::Idrak.Cli.Commands.Measure.FillStall(3);
            string[] stuck = ["a decoding step's tie: 0 of 4 chunks taken"], moving = ["a prompt's tie: 1 of 8 chunks taken"], moved = ["a prompt's tie: 2 of 8 chunks taken"];
            bool[] stops = [stall.Round(moving), stall.Round(moved), stall.Round(stuck), stall.Round(stuck), stall.Round(stuck), stall.Round(stuck)];
            var never = new global::Idrak.Cli.Commands.Measure.FillStall(0);
            bool neverStops = Enumerable.Range(0, 10).Any(_ => never.Round(stuck));
            Check(stops.SequenceEqual([false, false, false, false, false, true]) && !neverStops,
                $"stopped on the third run in a row that changed nothing ({string.Join(", ", stops)}); 0 never stops ({neverStops})");

            JsonObject? set = null;
            WithEnvironment(new Dictionary<string, string?> { [BenchFill.FullEveryVariable] = "4", [BenchFill.RoundsVariable] = "9", [BenchFill.StallVariable] = "5" },
                () => set = IdrakJson(cache, [.. bench, "--fill-rounds", "7"]));
            var given = set!["settings"]!["fill"]!;
            Check((int)given["rounds"]! == 7 && (int)given["full_every"]! == 4 && (int)given["stall"]! == 5 && (int)given["runs"]! <= 7,
                $"--fill-rounds wins over {BenchFill.RoundsVariable}; {BenchFill.FullEveryVariable} sets the other: {given.ToJsonString()}");

            (int Code, string Output, string Error) bad = (0, "", "");
            WithEnvironment(new Dictionary<string, string?> { [BenchFill.RoundsVariable] = "lots" }, () => bad = MeasureIdrak(cache, bench));
            Check(bad.Code == 2 && bad.Error.Contains(BenchFill.RoundsVariable, StringComparison.Ordinal), $"a bad {BenchFill.RoundsVariable} is a usage error naming it: {bad.Code} {bad.Error}");
        }
        finally
        {
            Directory.Delete(cache, true);
        }
    }

    private static void CliTuningShow()
    {
        if (Environment.GetEnvironmentVariable("IDRAK_TUNING_CACHE") is not null || Environment.GetEnvironmentVariable("IDRAK_CPU_TUNING_FILE") is not null
            || Environment.GetEnvironmentVariable("IDRAK_VULKAN_TUNING_CACHE") is not null)
        {
            return;                                                          // the caches are elsewhere; this test writes its own
        }

        string cache = MeasureTemp();
        try
        {
            Directory.CreateDirectory(Path.Combine(cache, "tuning", "cuda"));
            File.WriteAllText(Path.Combine(cache, "tuning", "cuda", "gpu.txt"),
                "idrak-tuning 6\ndevice: Test GPU; compute 9.0\ndriver: CUDA 13000\nlibrary: 0.2\nGemvSplits 0 1 2048 1024 0 0 0 = 16\nMatMul 1 2 3 4 5 6 7 = 2\n"
                + "idrak-tuning 6\ndevice: Test GPU; compute 9.0\ndriver: CUDA 13000\nlibrary: 0.1\nGemvSplits 0 1 2048 1024 0 0 0 = 8\n");
            Directory.CreateDirectory(Path.Combine(cache, "vulkan"));
            File.WriteAllText(Path.Combine(cache, "vulkan", "tuning.tsv"),
                "dev/drv/1/ac/push-descriptors\t1\tTest Vulkan\nkernels/dev/drv/1/ac/w64/subgroups/v1/Gemv 0 1 768 256 0 0 0\t3\tTest Vulkan\n");
            Directory.CreateDirectory(Path.Combine(cache, "tuning", "cpu"));
            File.WriteAllText(Path.Combine(cache, "tuning", "cpu", "choices-0123456789ABCDEF.txt"),
                "idrak-cpu-choices 1\nTest CPU; 8 threads; X64; .NET 10; avx2 fma\nlanes Softmax 2^3x2^10 Native\tWide256\nlanes MatMul 2^4x2^650 Native\tWide512\n");
            var json = IdrakJson(cache, "tuning", "show");
            var caches = json["caches"]!.AsArray().ToDictionary(c => (string)c!["backend"]!, c => c!["choices"]!.AsArray());
            Check(caches["cpu"].Count == 2 && caches["cuda"].Count == 3 && caches["vulkan"].Count == 2, json.ToJsonString());
            Check(caches["cuda"].Any(c => (string?)c!["value"] == "8" && ((string)c["device"]!).Contains("library 0.1")), $"each build's section with its own: {caches["cuda"].ToJsonString()}");
            Check(caches["cpu"].Any(c => (string?)c!["choice"] == "lanes Softmax 2^3x2^10 Native" && (string?)c["value"] == "Wide256" && ((string)c["device"]!).Contains("Test CPU")),
                caches["cpu"].ToJsonString());
            Check(caches["cuda"].Any(c => (string?)c!["choice"] == "GemvSplits 0 1 2048 1024 0 0 0" && (string?)c["value"] == "16" && ((string)c["device"]!).Contains("Test GPU")), caches["cuda"].ToJsonString());
            Check(caches["vulkan"].Any(c => (string?)c!["choice"] == "kernel w64/subgroups/v1/Gemv 0 1 768 256 0 0 0" && (string?)c["value"] == "3"), caches["vulkan"].ToJsonString());
            var vulkanOnly = IdrakJson(cache, "tuning", "show", "--backend", "vulkan");
            Check(vulkanOnly["caches"]!.AsArray().Count == 1, "--backend filters");

            var reset = IdrakJson(cache, "tuning", "show", "--reset", "--backend", "cuda");
            Check(!File.Exists(Path.Combine(cache, "tuning", "cuda", "gpu.txt")) && File.Exists(Path.Combine(cache, "vulkan", "tuning.tsv"))
                && reset["caches"]![0]!["deleted"]!.AsArray().Count == 1, reset.ToJsonString());
            var cpuReset = IdrakJson(cache, "tuning", "show", "--reset", "--backend", "cpu");
            Check(Directory.GetFiles(Path.Combine(cache, "tuning", "cpu")).Length == 0 && cpuReset["caches"]![0]!["deleted"]!.AsArray().Count == 1, cpuReset.ToJsonString());
            Check(MeasureIdrak(cache, "tuning", "show", "--backend", "tpu").Code == 2, "unknown backend");
        }
        finally
        {
            Directory.Delete(cache, true);
        }
    }

    // Three small documents about towns, written in a folder of the test.
    private static string CliDocuments(string cache)
    {
        string docs = Path.Combine(cache, "docs");
        Directory.CreateDirectory(Path.Combine(docs, "towns"));
        foreach (var town in Towns)
        {
            File.WriteAllText(Path.Combine(docs, "towns", town.Id + ".md"), $"# {town.Id}\n\n{town.Text}\n");
        }

        File.WriteAllText(Path.Combine(docs, "skip.bin"), "not text");
        return docs;
    }

    private static void CliRagKeywords()
    {
        string cache = MeasureTemp();
        try
        {
            string docs = CliDocuments(cache), index = Path.Combine(cache, "towns.idx");
            var built = IdrakJson(cache, "rag", "index", docs, "-o", index, "--chunk", "8", "--overlap", "2");
            Check((int)built["documents"]! == 3 && (int)built["chunks"]! > 3 && !(bool)built["vectors"]!, built.ToJsonString());
            Check(MeasureIdrak(cache, "rag", "index", docs, "-o", index).Code == 2, "an existing index needs --force");

            var found = IdrakJson(cache, "rag", "search", "harbour fishing port", "--index", index, "--top", "2");
            Check((string?)found["hits"]![0]!["document"] == "towns/corin.md" && found["hits"]!.AsArray().Count == 2, found.ToJsonString());
            var (code, text, _) = MeasureIdrak(cache, "rag", "search", "hill", "--index", index);
            Check(code == 0 && text.Contains("towns/belle.md"), text);

            string questions = Path.Combine(cache, "questions.jsonl");
            File.WriteAllLines(questions,
            [
                """{"question": "Which town has a busy harbour?", "document": "corin.md"}""",
                """{"question": "Where are summers hot and dry?", "passage": "belle are HOT and dry"}""",
            ]);
            var quality = IdrakJson(cache, "rag", "eval", "--index", index, "--questions", questions, "--top", "3");
            Check((int)quality["questions"]! == 2 && (double)quality["hit_rate"]! == 1 && (double)quality["mrr"]! > 0.5, quality.ToJsonString());
            Check(MeasureIdrak(cache, "rag", "search", "x", "--index", Path.Combine(cache, "none.idx")).Code == 2, "a missing index");
        }
        finally
        {
            Directory.Delete(cache, true);
        }
    }
}
