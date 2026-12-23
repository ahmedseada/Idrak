// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Idrak.Data.Abstractions;

namespace Idrak.Data.Code;

/// <summary>What a code extraction wrote: its folder, its manifest and the counts in it.</summary>
/// <param name="Output">The output folder.</param>
/// <param name="ManifestPath">Its <c>manifest.json</c>.</param>
/// <param name="Manifest">The manifest as written.</param>
public sealed record CodeExtraction(string Output, string ManifestPath, JsonObject Manifest)
{
    /// <summary>Rows written (every family's, after the row filters).</summary>
    public long Rows => (long?)Manifest["totals"]?["rows"] ?? 0;

    /// <summary>Drafts the families proposed.</summary>
    public long Drafts => (long?)Manifest["totals"]?["drafts"] ?? 0;

    /// <summary>Task folders written, each proven by the verifier.</summary>
    public long Tasks => (long?)Manifest["totals"]?["tasks"] ?? 0;

    /// <summary>Drafts written unproven (no verifier).</summary>
    public long Unproven => (long?)Manifest["totals"]?["unproven"] ?? 0;

    /// <summary>Drafts rejected (the verifier's reason, or the layout's).</summary>
    public long Rejected => (long?)Manifest["totals"]?["rejected"] ?? 0;

    /// <summary>Why the run stopped early ("max tasks", "max time"), or null when it read everything.</summary>
    public string? Stopped => (string?)Manifest["stopped"];
}

/// <summary>
/// Turns a repository or project into data (plan 36, <c>idrak data code</c>): it walks the source once (rule 72; files are
/// told apart by their bytes, rule 74), runs the chosen task families whose languages match the
/// files', writes their rows through the row filters and their drafts as task folders, and writes
/// <c>manifest.json</c>: the families, the counts asked, kept and rejected with the reasons, and the time.
/// </summary>
/// <remarks>
/// Under the output folder: <c>rows/{family}.jsonl</c>; <c>tasks/{family}/{id}/</c> for the drafts the verifier proved
/// (<see cref="TaskVerifiers"/>: the check fails on the workspace and passes with the solution); <c>drafts/{family}/{id}/</c>,
/// marked <c>"proven": false</c>, when no verifier is chosen (never under <c>tasks</c>); the proof's output of each
/// rejected draft under <c>rejected/{family}/{id}.txt</c>. A task folder is the coding tasks' layout: <c>task.json</c>
/// (prompt, language, the source as its base, setup, verify, environment, tags), <c>workspace/</c>, <c>verify/</c>,
/// <c>solution/</c> (the source's own files when the draft names none).
/// </remarks>
/// <param name="options">The run's settings; null for the defaults.</param>
public sealed class CodeExtractor(CodeExtractorOptions? options = null)
{
    // The library's language-neutral family.
    private static readonly FileTextFamily FileText = new();

    /// <summary>The run's settings.</summary>
    public CodeExtractorOptions Options { get; } = options ?? new CodeExtractorOptions();

    /// <summary>
    /// Task families of one's own (a language plug-in's, such as Idrak.Text.Plugins' C# families), asked by name
    /// (<see cref="CodeExtractorOptions.Families"/>) before the library's "file-text" (<see cref="FileTextFamily"/>); with
    /// no names, the library's and every one of these run, in that order.
    /// </summary>
    public IReadOnlyList<ITaskFamily> AvailableFamilies { get; init; } = [];

    /// <summary>
    /// Verifiers of one's own (Idrak.Reinforcement.Plugins' "coding"), asked by name (<see cref="CodeExtractorOptions.Verifier"/>);
    /// with no name, the first of them; none handed over, or "none": the drafts are written unproven.
    /// </summary>
    public IReadOnlyList<ITaskVerifier> AvailableVerifiers { get; init; } = [];

    /// <summary>The row filters every family's rows pass through, in order; empty (the default): none.</summary>
    public IReadOnlyList<IRowFilter> RowFilters { get; init; } = [];

    /// <summary>The families a run of <paramref name="names"/> (null: all) runs: each by name, the handed-over ones first, then the library's.</summary>
    /// <exception cref="NotSupportedException">A name that is neither: not registered.</exception>
    public IReadOnlyList<ITaskFamily> FamiliesFor(IReadOnlyList<string>? names)
    {
        if (names is null)
        {
            var all = new List<ITaskFamily> { FileText };
            foreach (var family in AvailableFamilies)
            {
                if (!family.Name.Equals(FileTextFamily.FamilyName, StringComparison.OrdinalIgnoreCase))
                {
                    all.Add(family);
                }
                else
                {
                    all[0] = family;                                          // one's own under the library's name takes its place
                }
            }

            return all;
        }

        return [.. names.Distinct(StringComparer.OrdinalIgnoreCase).Select(FamilyNamed)];
    }

    /// <summary>The verifier of the name <paramref name="name"/> (null: the first handed over; "none": no verifier).</summary>
    /// <exception cref="NotSupportedException">A name none handed over has: not registered.</exception>
    public ITaskVerifier? VerifierFor(string? name)
    {
        if (name is null)
        {
            return AvailableVerifiers.Count > 0 ? AvailableVerifiers[0] : null;
        }

        if (name.Trim().Equals(TaskVerifiers.None, StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        foreach (var verifier in AvailableVerifiers)
        {
            if (verifier.Name.Equals(name.Trim(), StringComparison.OrdinalIgnoreCase))
            {
                return verifier;
            }
        }

        throw new NotSupportedException($"The task verifier '{name}' is not registered (handed over: {(AvailableVerifiers.Count == 0 ? "none" : string.Join(", ", AvailableVerifiers.Select(v => v.Name)))}; "
                                        + $"or {TaskVerifiers.None}).");
    }

    // A family by name: one handed over first, then the library's file-text.
    private ITaskFamily FamilyNamed(string name)
    {
        foreach (var family in AvailableFamilies)
        {
            if (family.Name.Equals(name.Trim(), StringComparison.OrdinalIgnoreCase))
            {
                return family;
            }
        }

        return name.Trim().Equals(FileTextFamily.FamilyName, StringComparison.OrdinalIgnoreCase) ? FileText
            : throw new NotSupportedException($"The task family '{name}' is not registered (the library's: {FileTextFamily.FamilyName}"
                                              + $"{(AvailableFamilies.Count > 0 ? $"; handed over: {string.Join(", ", AvailableFamilies.Select(f => f.Name))}" : "")}).");
    }

    /// <summary>Where the run shows what it does (the walk, each family's rows and drafts: how far, how fast, time left); null for nowhere.</summary>
    public IProgressReporter? Progress { get; init; }

    // The bytes of a file's start read to tell a binary file (a zero byte in them, as git tells one).
    private const int SniffBytes = 8000;

    /// <summary>
    /// The files of <paramref name="source"/> as a run walks them: in name order (ordinal), folders after the files of their
    /// parent; folders in <paramref name="skippedFolders"/> (by name, ignoring case; null: the source's read options') and
    /// links to folders not entered; binary files (a zero byte in the first 8,000) and files over <paramref name="maxFileBytes"/>
    /// (null: the source's read options' largest document) left out.
    /// </summary>
    public static IReadOnlyList<CodeSourceFile> Walk(CodeSource source, IReadOnlyCollection<string>? skippedFolders = null, long? maxFileBytes = null) =>
        Walk(source, skippedFolders, maxFileBytes, excluded: null, skipped: null);

    private static List<CodeSourceFile> Walk(CodeSource source, IReadOnlyCollection<string>? skippedFolders, long? maxFileBytes, string? excluded, ReasonCounts? skipped)
    {
        ArgumentNullException.ThrowIfNull(source);
        string root = Path.GetFullPath(source.Root);
        if (!Directory.Exists(root))
        {
            throw new DirectoryNotFoundException($"The source '{source.Root}' is not a folder.");
        }

        var folders = skippedFolders ?? source.ReadOptions.SkippedFolders;             // walked, case ignored
        long largest = maxFileBytes ?? source.ReadOptions.MaxDocumentBytes;
        var files = new List<CodeSourceFile>();
        var head = new byte[SniffBytes];
        var pending = new Stack<string>();
        pending.Push(root);
        while (pending.Count > 0)
        {
            string folder = pending.Pop();
            string[] entries;
            string[] children;
            try
            {
                entries = Directory.GetFiles(folder);
                children = Directory.GetDirectories(folder);
            }
            catch (Exception e) when (e is UnauthorizedAccessException or IOException)
            {
                Count(skipped, "a folder that could not be read");
                continue;
            }

            Array.Sort(entries, StringComparer.Ordinal);
            foreach (string path in entries)
            {
                var info = new FileInfo(path);
                if (info.Length > largest)
                {
                    Count(skipped, string.Create(CultureInfo.InvariantCulture, $"larger than {largest} bytes"));
                    continue;
                }

                if (IsBinary(path, head))
                {
                    Count(skipped, "binary (a zero byte in its first 8,000)");
                    continue;
                }

                string relative = Path.GetRelativePath(root, path).Replace('\\', '/');
                files.Add(new CodeSourceFile(relative, DataFiles.LanguageOf(path), info.Length));
            }

            Array.Sort(children, StringComparer.Ordinal);
            for (int i = children.Length - 1; i >= 0; i--)                 // pushed in reverse: walked in name order
            {
                string child = children[i];
                if (Skipped(folders, Path.GetFileName(child)) || new DirectoryInfo(child).LinkTarget is not null
                    || (excluded is not null && Path.GetFullPath(child).Equals(excluded, StringComparison.OrdinalIgnoreCase)))
                {
                    continue;
                }

                pending.Push(child);
            }
        }

        return files;
    }

    // A zero byte in the file's first bytes: a binary file. The bytes are read, never decoded (rule 74).
    private static bool IsBinary(string path, byte[] head)
    {
        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1, FileOptions.SequentialScan);
            int read = stream.ReadAtLeast(head, head.Length, throwOnEndOfStream: false);
            return head.AsSpan(0, read).Contains((byte)0);
        }
        catch (Exception e) when (e is UnauthorizedAccessException or IOException)
        {
            return true;
        }
    }

    // Whether `name` is one of the skipped folders' names (case ignored).
    private static bool Skipped(IReadOnlyCollection<string> folders, string name)
    {
        foreach (string folder in folders)
        {
            if (string.Equals(folder, name, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }

    private static void Count(ReasonCounts? counts, string reason)
    {
        if (counts is not null)
        {
            lock (counts)
            {
                counts.Add(reason);
            }
        }
    }

    /// <summary>
    /// Runs the extraction of <paramref name="source"/> into <paramref name="output"/> (created; files of an earlier run there
    /// are replaced as they are written) and writes its manifest.
    /// </summary>
    /// <exception cref="NotSupportedException">A family or verifier that is not registered, or a row format that cannot be written.</exception>
    public async Task<CodeExtraction> RunAsync(CodeSource source, string output, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentException.ThrowIfNullOrWhiteSpace(output);
        var options = Options;
        output = Path.GetFullPath(output);
        string root = Path.GetFullPath(source.Root);

        // Everything named is checked before any work: the families, the verifier, the formats.
        var families = FamiliesFor(options.Families);
        var verifier = VerifierFor(options.Verifier);
        foreach (string format in options.Formats)
        {
            var known = DataFiles.FormatNamed(format);
            if (!known.Name.Equals(nameof(DataFormat.JsonLines), StringComparison.OrdinalIgnoreCase))
            {
                throw new NotSupportedException($"Rows are written as {nameof(DataFormat.JsonLines)}; the data format '{known.Name}' is read only in Idrak.Data, so a code extraction cannot write it.");
            }
        }

        var started = DateTimeOffset.UtcNow;
        var clock = Stopwatch.StartNew();
        Directory.CreateDirectory(output);
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        string? stopped = null;
        if (options.MaxTime is { } limit)
        {
            stop.CancelAfter(limit);
        }

        // The walk, once, for every family.
        var progress = Progress;
        progress?.NextStage($"walking {root}", null, ProgressUnit.Items, keepLine: false);
        var skippedFiles = new ReasonCounts();
        string? inside = output.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase) ? output : null;
        var files = Walk(source, options.SkippedFolders, options.MaxFileBytes, inside, skippedFiles);
        progress?.Report(files.Count);

        var filters = RowFilters.ToList();
        using var run = new CodeRun();                                         // the families' views of the files, for this run only
        var state = new RunState(options.MaxTasks);
        var reports = new JsonArray();
        var byLanguages = new List<(string Key, IReadOnlyList<CodeSourceFile> Files)>();   // one list per language set, walked (case ignored)
        foreach (var family in families)
        {
            var report = new FamilyReport(family);
            reports.Add((JsonNode)report.Json);
            if (stopped is null && stop.IsCancellationRequested)
            {
                stopped = cancellationToken.IsCancellationRequested ? null : StopReason(options, state);
            }

            if (stopped is not null)
            {
                report.Skip($"not run: the run stopped ({stopped})");
                report.Finish();
                continue;
            }

            if (family.NeedsHistory && source.History is null)
            {
                report.Skip("not run: it needs the repository's history, and this source has none");
                report.Finish();
                continue;
            }

            string key = string.Join(",", family.Languages.Order(StringComparer.OrdinalIgnoreCase));
            int known = byLanguages.FindIndex(b => string.Equals(b.Key, key, StringComparison.OrdinalIgnoreCase));
            IReadOnlyList<CodeSourceFile> mine;
            if (known >= 0)
            {
                mine = byLanguages[known].Files;
            }
            else
            {
                mine = family.Languages.Count == 0 ? files
                    : [.. files.Where(f => f.Language is not null && family.Languages.Contains(f.Language, StringComparer.OrdinalIgnoreCase))];
                byLanguages.Add((key, mine));
            }

            report.Files = mine.Count;
            var familySource = source with { Root = root, Files = mine, Run = run };
            try
            {
                await WriteRowsAsync(family, familySource, output, filters, report, progress, stop.Token).ConfigureAwait(false);
                await WriteDraftsAsync(family, familySource, output, verifier, report, state, progress, stop, stop.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
            {
                stopped = StopReason(options, state);
            }

            report.Finish();
        }

        run.Dispose();                                                         // the run's views dropped before the manifest
        cancellationToken.ThrowIfCancellationRequested();
        stopped ??= state.Full ? "max tasks" : null;
        TryDelete(Path.Combine(output, ".staging"));
        TryDelete(Path.Combine(output, ".work"));
        progress?.Finish();

        var manifest = new JsonObject
        {
            ["source"] = root,
            ["output"] = output,
            ["started"] = started.ToString("O", CultureInfo.InvariantCulture),
            ["finished"] = DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture),
            ["seconds"] = Math.Round(clock.Elapsed.TotalSeconds, 3),
            ["stopped"] = stopped,
            ["verifier"] = verifier?.Name,
            ["options"] = OptionsJson(options),
            ["files"] = new JsonObject
            {
                ["walked"] = files.Count,
                ["skipped"] = skippedFiles.Json(),
                ["languages"] = LanguageCounts(files),
            },
            ["rowFilters"] = new JsonArray([.. filters.Select(f => (JsonNode)f.Name)]),
            ["families"] = reports,
            ["totals"] = new JsonObject
            {
                ["rows"] = Sum(reports, "rows", "written"),
                ["drafts"] = Sum(reports, "drafts", "asked"),
                ["tasks"] = Sum(reports, "drafts", "tasks"),
                ["unproven"] = Sum(reports, "drafts", "unproven"),
                ["rejected"] = reports.Sum(r => ((JsonObject?)r!["drafts"]!["rejected"])?.Sum(p => (long?)p.Value ?? 0) ?? 0),
            },
            ["splits"] = "not made in this run: group splits and the leakage check are plan 36's G2 (the split settings are recorded above)",
        };
        string manifestPath = Path.Combine(output, "manifest.json");
        await File.WriteAllTextAsync(manifestPath, manifest.ToJsonString(new JsonSerializerOptions { WriteIndented = true }) + "\n", cancellationToken).ConfigureAwait(false);
        return new CodeExtraction(output, manifestPath, manifest);
    }

    private static string StopReason(CodeExtractorOptions options, RunState state) => state.Full ? "max tasks"
        : string.Create(CultureInfo.InvariantCulture, $"max time ({options.MaxTime?.TotalSeconds:0.###} s)");

    private static long Sum(JsonArray reports, string part, string field) => reports.Sum(r => (long?)r![part]![field] ?? 0);

    // The walked files by language: the languages sorted (ordinal), each run of one counted.
    private static JsonObject LanguageCounts(List<CodeSourceFile> files)
    {
        var languages = files.Where(f => f.Language is not null).Select(f => f.Language!).ToArray();
        Array.Sort(languages, StringComparer.Ordinal);
        var json = new JsonObject();
        for (int i = 0; i < languages.Length;)
        {
            int j = i;
            while (j < languages.Length && string.Equals(languages[j], languages[i], StringComparison.Ordinal))
            {
                j++;
            }

            json[languages[i]] = (long)(j - i);
            i = j;
        }

        return json;
    }

    // Counts by reason (why a file was skipped, a row or a draft rejected): the reasons in the order first counted, walked
    // (a few at most), written sorted by name (ordinal).
    private sealed class ReasonCounts
    {
        private readonly List<(string Reason, long Count)> _counts = [];

        public void Add(string reason)
        {
            for (int i = 0; i < _counts.Count; i++)
            {
                if (string.Equals(_counts[i].Reason, reason, StringComparison.Ordinal))
                {
                    _counts[i] = (reason, _counts[i].Count + 1);
                    return;
                }
            }

            _counts.Add((reason, 1));
        }

        public long Sum()
        {
            long sum = 0;
            foreach (var (_, count) in _counts)
            {
                sum += count;
            }

            return sum;
        }

        public JsonObject Json()
        {
            var json = new JsonObject();
            foreach (var (reason, count) in _counts.OrderBy(c => c.Reason, StringComparer.Ordinal))
            {
                json[reason] = count;
            }

            return json;
        }
    }

    private static JsonObject OptionsJson(CodeExtractorOptions o) => new()
    {
        ["families"] = o.Families is null ? (JsonNode)"all" : new JsonArray([.. o.Families.Select(f => (JsonNode)f)]),
        ["skippedFolders"] = o.SkippedFolders is null ? null : new JsonArray([.. o.SkippedFolders.Select(f => (JsonNode)f)]),
        ["maxFileBytes"] = o.MaxFileBytes,
        ["dedupe"] = o.DedupeThreshold,
        ["seed"] = o.Seed,
        ["splitBy"] = o.SplitBy,
        ["evalFraction"] = o.EvalFraction,
        ["evalGroups"] = new JsonArray([.. o.EvalGroups.Select(g => (JsonNode)g)]),
        ["maxTasks"] = o.MaxTasks,
        ["maxTime"] = o.MaxTime?.TotalSeconds,
        ["formats"] = new JsonArray([.. o.Formats.Select(f => (JsonNode)f)]),
        ["concurrency"] = o.EffectiveConcurrency,
        ["verifier"] = o.Verifier,
        ["moveWait"] = o.MoveWait.TotalSeconds,
    };

    // ------------------------------------------------------------------ rows

    // The family's rows through the row filters into rows/{family}.jsonl (the file made only when a row is written). The
    // rows come as an async stream and the filters read an enumerable: a bounded hand-over joins them, so a repository's
    // rows are never all held at once.
    private async Task WriteRowsAsync(ITaskFamily family, CodeSource source, string output, List<IRowFilter> filters, FamilyReport report,
        IProgressReporter? progress, CancellationToken cancellationToken)
    {
        progress?.NextStage($"{family.Name}: rows", source.Files.Count, ProgressUnit.Items, keepLine: false);
        using var handOver = new BlockingCollection<JsonObject>(boundedCapacity: 64);
        var context = new RowFilterContext { Threshold = Options.DedupeThreshold, Rejected = (_, why) => report.RowRejected(why) };
        string path = Path.Combine(output, "rows", SafeName(family.Name) + ".jsonl");
        TryDeleteFile(path);
        var writer = Task.Run(() =>
        {
            IEnumerable<JsonObject> rows = handOver.GetConsumingEnumerable(cancellationToken);
            foreach (var filter in filters)
            {
                rows = filter.Apply(rows, context);
            }

            StreamWriter? file = null;
            try
            {
                foreach (var row in rows)
                {
                    if (file is null)
                    {
                        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                        file = new StreamWriter(path, append: false, new UTF8Encoding(false));
                    }

                    file.Write(row.ToJsonString());
                    file.Write('\n');
                    report.RowWritten();
                }
            }
            finally
            {
                file?.Dispose();
            }
        }, cancellationToken);
        try
        {
            await foreach (var row in family.RowsAsync(source, cancellationToken).ConfigureAwait(false))
            {
                handOver.Add(row, cancellationToken);
                report.RowAsked();
                progress?.Advance();
            }
        }
        finally
        {
            handOver.CompleteAdding();
            await writer.ConfigureAwait(false);
        }

        if (report.RowsWritten > 0)
        {
            report.RowsPath = Path.GetRelativePath(output, path).Replace('\\', '/');
        }
    }

    // ------------------------------------------------------------------ drafts

    // The draft ids used (case ignored): the latest in a batch walked in order, the others in runs sorted (case ignored) and
    // searched by halving (run r holds 2^r batches, or none). A full batch is sorted and merged, with the full runs below the
    // first empty one, into that one: each id moves once for each run it climbs, so a repository's hundreds of thousands of
    // drafts take no insert into one long sorted list each.
    private sealed class UsedIds
    {
        private const int Batch = 16;
        private readonly string[] _batch = new string[Batch];
        private int _batched;
        private string[]?[] _runs = [];
        private int _full;                                                     // bit r: run r holds its 2^r batches

        // Adds `id`; false where it is used already.
        public bool Add(string id)
        {
            if (Holds(id))
            {
                return false;
            }

            _batch[_batched++] = id;
            if (_batched == Batch)
            {
                Merge();
            }

            return true;
        }

        private bool Holds(string id)
        {
            for (int i = 0; i < _batched; i++)
            {
                if (string.Equals(_batch[i], id, StringComparison.OrdinalIgnoreCase))
                {
                    return true;
                }
            }

            for (int r = 0; r < _runs.Length; r++)
            {
                if ((_full & (1 << r)) != 0 && Array.BinarySearch(_runs[r]!, id, StringComparer.OrdinalIgnoreCase) >= 0)
                {
                    return true;
                }
            }

            return false;
        }

        private void Merge()
        {
            Array.Sort(_batch, StringComparer.OrdinalIgnoreCase);
            int target = System.Numerics.BitOperations.TrailingZeroCount(~_full);
            if (target >= _runs.Length)
            {
                Array.Resize(ref _runs, target + 1);
            }

            var ids = _runs[target] ??= new string[Batch << target];
            _batch.CopyTo(ids, 0);
            int length = Batch;
            for (int r = 0; r < target; r++)                                   // merged from the back: the ids so far first, run r's after
            {
                var run = _runs[r]!;
                int a = length - 1, b = run.Length - 1, w = length + run.Length - 1;
                for (; b >= 0; w--)
                {
                    ids[w] = a >= 0 && StringComparer.OrdinalIgnoreCase.Compare(ids[a], run[b]) > 0 ? ids[a--] : run[b--];
                }

                length += run.Length;
            }

            _full = (_full & ~((1 << target) - 1)) | (1 << target);
            Array.Clear(_batch);
            _batched = 0;
        }
    }

    private async Task WriteDraftsAsync(ITaskFamily family, CodeSource source, string output, ITaskVerifier? verifier, FamilyReport report, RunState state,
        IProgressReporter? progress, CancellationTokenSource stop, CancellationToken cancellationToken)
    {
        progress?.NextStage($"{family.Name}: {(verifier is null ? "drafts (unproven: no verifier)" : $"tasks (proven by {verifier.Name})")}", Options.MaxTasks, ProgressUnit.Items, keepLine: false);
        if (progress is not null)
        {
            progress.Detail = () => report.Line;
        }

        var ids = new UsedIds();
        var parallel = new ParallelOptions { MaxDegreeOfParallelism = Options.EffectiveConcurrency, CancellationToken = cancellationToken };
        await Parallel.ForEachAsync(family.DraftAsync(source, cancellationToken), parallel, async (draft, token) =>
        {
            report.DraftAsked();
            string id;
            lock (ids)
            {
                id = SafeName(draft.Id);
                for (int n = 2; !ids.Add(id); n++)
                {
                    id = string.Create(CultureInfo.InvariantCulture, $"{SafeName(draft.Id)}-{n}");
                }
            }

            if (draft.Workspace.Any(f => f.Delete))
            {
                report.Rejected("the workspace removes a file (a task folder's workspace only writes files)");
                return;
            }

            if (!state.TryReserve())
            {
                await stop.CancelAsync().ConfigureAwait(false);
                return;
            }

            string folder = SafeName(draft.Family.Length > 0 ? draft.Family : report.Name);
            string staging = Path.Combine(output, ".staging", folder, id);
            bool kept = false;
            try
            {
                TryDelete(staging);
                WriteTaskFolder(staging, draft, source, proven: verifier is not null);
                if (verifier is null)
                {
                    await MoveAsync(staging, Path.Combine(output, "drafts", folder, id), Options.MoveWait, token).ConfigureAwait(false);
                    report.Unproven();
                    kept = true;
                    return;
                }

                string work = Path.Combine(output, ".work", folder, id);
                TryDelete(work);
                TaskProof proof;
                try
                {
                    proof = await verifier.ProveAsync(staging, work, token).ConfigureAwait(false);
                }
                catch (Exception e) when (e is not OperationCanceledException)
                {
                    proof = new TaskProof(false, false, $"the verifier failed: {e.GetType().Name}: {e.Message}");
                    report.Rejected($"the verifier failed ({e.GetType().Name})");
                    WriteRejected(output, folder, id, proof);
                    return;
                }
                finally
                {
                    TryDelete(work);
                }

                if (proof.Proven)
                {
                    await MoveAsync(staging, Path.Combine(output, "tasks", folder, id), Options.MoveWait, token).ConfigureAwait(false);
                    report.Kept();
                    kept = true;
                }
                else
                {
                    report.Rejected(proof.Reason!);
                    WriteRejected(output, folder, id, proof);
                }
            }
            finally
            {
                if (!kept)
                {
                    state.Release();
                }

                TryDelete(staging);
                progress?.Advance();
            }
        }).ConfigureAwait(false);
    }

    private static void WriteRejected(string output, string family, string id, TaskProof proof)
    {
        string path = Path.Combine(output, "rejected", family, id + ".txt");
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, $"{proof.Reason}\n\n{proof.Output}");
    }

    // The task's folder in the coding tasks' layout: task.json, workspace/, verify/, solution/.
    private static void WriteTaskFolder(string folder, TaskDraft draft, CodeSource source, bool proven)
    {
        Directory.CreateDirectory(folder);
        WriteFiles(Path.Combine(folder, "workspace"), draft.Workspace);
        WriteFiles(Path.Combine(folder, "verify"), draft.Verify);
        var solution = draft.Solution.Count > 0 ? draft.Solution
            : [.. draft.Workspace.Select(f => Path.Combine(source.Root, f.Path)).Where(File.Exists)
                .Select(p => new CodeFile(Path.GetRelativePath(source.Root, p).Replace('\\', '/'), File.ReadAllBytes(p)))];
        WriteFiles(Path.Combine(folder, "solution"), solution);
        var environment = new JsonObject();
        foreach (var (name, value) in draft.Environment.OrderBy(p => p.Key, StringComparer.Ordinal))
        {
            environment[name] = value;
        }

        var task = new JsonObject
        {
            ["id"] = draft.Id,
            ["family"] = draft.Family,
            ["prompt"] = draft.Prompt,
            ["language"] = draft.Language ?? source.Languages.FirstOrDefault(),
            ["base"] = Path.GetFullPath(source.Root),
            ["setup"] = new JsonArray([.. draft.Setup.Select(c => (JsonNode)c)]),
            ["verify"] = new JsonArray([.. draft.VerifyCommands.Select(c => (JsonNode)c)]),
            ["environment"] = environment,
            ["tags"] = new JsonArray([.. draft.Tags.Select(t => (JsonNode)t)]),
            ["provenance"] = new JsonObject
            {
                ["path"] = draft.Provenance.Path, ["commit"] = draft.Provenance.Commit, ["test"] = draft.Provenance.Test, ["group"] = draft.Provenance.Group,
            },
            ["proven"] = proven,
        };
        File.WriteAllText(Path.Combine(folder, "task.json"), task.ToJsonString(new JsonSerializerOptions { WriteIndented = true }) + "\n");
    }

    private static void WriteFiles(string folder, IReadOnlyList<CodeFile> files)
    {
        foreach (var file in files.Where(f => !f.Delete))
        {
            string path = Path.GetFullPath(Path.Combine(folder, file.Path));
            if (!path.StartsWith(Path.GetFullPath(folder) + Path.DirectorySeparatorChar, StringComparison.Ordinal))
            {
                throw new InvalidDataException($"The task file '{file.Path}' is outside its folder.");
            }

            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            using var stream = File.Create(path);
            stream.Write(file.Bytes.Span);
        }
    }

    // Moves the staged folder `from` into its place `to`. Another process may hold a file just written in it (on Windows a
    // real-time scanner or an indexer opens it, and the move is refused): the move is tried again after a pause, doubled each
    // time up to a quarter second, until `wait` has passed (CodeExtractorOptions.MoveWait); then it fails naming the folder,
    // the attempts and the cause. A folder that is not there is not tried again.
    internal static async Task MoveAsync(string from, string to, TimeSpan wait, CancellationToken cancellationToken)
    {
        TryDelete(to);
        Directory.CreateDirectory(Path.GetDirectoryName(to)!);
        var clock = Stopwatch.StartNew();
        int attempts = 0, pause = 10;
        while (true)
        {
            attempts++;
            try
            {
                Directory.Move(from, to);
                return;
            }
            catch (Exception e) when (e is UnauthorizedAccessException or IOException and not DirectoryNotFoundException and not FileNotFoundException)
            {
                var left = wait - clock.Elapsed;
                if (left <= TimeSpan.Zero)
                {
                    throw new IOException(string.Create(CultureInfo.InvariantCulture,
                        $"The staged folder '{from}' could not be moved to '{to}' in {attempts} attempt{(attempts == 1 ? "" : "s")} over {clock.Elapsed.TotalSeconds:0.##} s: held by another process (a file in it still open, such as a scanner's; {CodeExtractorOptions.MoveWaitVariable} or --move-wait waits longer). {e.Message}"), e);
                }

                await Task.Delay(TimeSpan.FromMilliseconds(Math.Min(pause, Math.Max(1, left.TotalMilliseconds))), cancellationToken).ConfigureAwait(false);
                pause = Math.Min(pause * 2, 250);
            }
        }
    }

    private static void TryDelete(string folder)
    {
        try
        {
            if (Directory.Exists(folder))
            {
                Directory.Delete(folder, recursive: true);
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // Left for the next run (a file a process still holds): it replaces what it writes.
        }
    }

    private static void TryDeleteFile(string path)
    {
        if (File.Exists(path))
        {
            File.Delete(path);
        }
    }

    /// <summary>A name made safe for a folder: letters, digits, '.', '-' and '_' kept, others as '-', at most 120 characters (a hash of the rest after that).</summary>
    public static string SafeName(string name)
    {
        ArgumentNullException.ThrowIfNull(name);
        var text = new StringBuilder(name.Length);
        foreach (char c in name)
        {
            text.Append(char.IsAsciiLetterOrDigit(c) || c is '.' or '-' or '_' ? c : '-');
        }

        string safe = text.ToString().Trim('-', '.');
        if (safe.Length == 0)
        {
            safe = "task";
        }

        if (safe.Length > 120)
        {
            uint hash = 2166136261;
            foreach (char c in name)
            {
                hash = (hash ^ c) * 16777619;
            }

            safe = string.Create(CultureInfo.InvariantCulture, $"{safe[..110]}-{hash:x8}");
        }

        return safe;
    }

    // The budget of tasks (and unproven drafts) a run keeps, shared by the families' parallel proofs.
    private sealed class RunState(int? maxTasks)
    {
        private int _reserved;

        public bool Full => maxTasks is { } max && Volatile.Read(ref _reserved) >= max;

        public bool TryReserve()
        {
            if (maxTasks is not { } max)
            {
                return true;
            }

            while (true)
            {
                int now = Volatile.Read(ref _reserved);
                if (now >= max)
                {
                    return false;
                }

                if (Interlocked.CompareExchange(ref _reserved, now + 1, now) == now)
                {
                    return true;
                }
            }
        }

        public void Release()
        {
            if (maxTasks is not null)
            {
                Interlocked.Decrement(ref _reserved);
            }
        }
    }

    // One family's part of the manifest, counted from parallel proofs.
    private sealed class FamilyReport(ITaskFamily family)
    {
        private readonly Lock _gate = new();
        private readonly ReasonCounts _rowsRejected = new(), _rejected = new();
        private long _rowsAsked, _rowsWritten, _drafts, _tasks, _unproven;

        public string Name => family.Name;

        public JsonObject Json { get; } = new() { ["name"] = family.Name, ["languages"] = new JsonArray([.. family.Languages.Select(l => (JsonNode)l)]) };

        public int Files { get; set; }

        public string? RowsPath { get; set; }

        public long RowsWritten => Interlocked.Read(ref _rowsWritten);

        public string Line
        {
            get
            {
                long rejected;
                lock (_gate)
                {
                    rejected = _rejected.Sum();
                }

                return string.Create(CultureInfo.InvariantCulture, $"{Interlocked.Read(ref _tasks)} kept, {Interlocked.Read(ref _unproven)} unproven, {rejected} rejected");
            }
        }

        public void Skip(string why) => Json["skipped"] = why;

        public void RowAsked() => Interlocked.Increment(ref _rowsAsked);

        public void RowWritten() => Interlocked.Increment(ref _rowsWritten);

        public void RowRejected(string why)
        {
            lock (_gate)
            {
                _rowsRejected.Add(why);
            }
        }

        public void DraftAsked() => Interlocked.Increment(ref _drafts);

        public void Kept() => Interlocked.Increment(ref _tasks);

        public void Unproven() => Interlocked.Increment(ref _unproven);

        public void Rejected(string why)
        {
            lock (_gate)
            {
                _rejected.Add(why);
            }
        }

        public void Finish()
        {
            lock (_gate)
            {
                Fill();
            }
        }

        private void Fill()
        {
            Json["files"] = Files;
            Json["rows"] = new JsonObject { ["asked"] = _rowsAsked, ["written"] = _rowsWritten, ["rejected"] = _rowsRejected.Json(), ["path"] = RowsPath };
            Json["drafts"] = new JsonObject { ["asked"] = _drafts, ["tasks"] = _tasks, ["unproven"] = _unproven, ["rejected"] = _rejected.Json() };
        }
    }
}
