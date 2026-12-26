// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;
using System.Globalization;
using System.Reflection;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;


namespace Idrak.Cli;

/// <summary>
/// What a command runs with: its parsed options and positional arguments, the common options (device, plug-ins, JSON
/// output, verbosity, cache folder), the config file, and output helpers that print text or, with <c>--json</c>, one
/// JSON document.
/// </summary>
internal sealed class CommandContext : IDisposable
{
    // Options every command accepts; the value-taking ones are listed for the parser.
    internal static readonly string[] CommonValueOptions =
        ["--device", "--plugin", "--cache", "--config", "--log", "--threads", "--seed", "--format", "--columns", "--output", "--color", "--timeout", "--lang", "--lang-render"];
    internal static readonly string[] CommonFlags = ["--json", "--quiet", "--verbose", "--help", "--offline", "--plain", "--profile"];

    /// <summary>Short forms every command accepts (plans/done/idrak-cli.md, "Short forms").</summary>
    internal static readonly IReadOnlyDictionary<string, string> CommonShortForms = ShortFormTable.Of(("-h", "--help"), ("-d", "--device"), ("-j", "--json"), ("-q", "--quiet"), ("-v", "--verbose"), ("-P", "--plugin"), ("-C", "--config"), ("-O", "--output"));

    // Indented, and without escaping characters such as '+' that are safe outside HTML.
    internal static readonly JsonSerializerOptions JsonOutput = new() { WriteIndented = true, Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    /// <summary>One JSON document per line (JSON Lines rows printed or written), with the same escaping as <see cref="JsonOutput"/>.</summary>
    internal static readonly JsonSerializerOptions JsonLine = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    // The characters that put a CSV table cell in quotes.
    private static readonly SearchValues<char> CsvQuoted = SearchValues.Create(",\"\n");

    // The options given with their values, in the order given (a later value of an option wins), and the flags given:
    // a few, walked.
    private readonly IReadOnlyList<(string Name, string Value)> _options;
    private readonly IReadOnlyCollection<string> _flags;
    private Device? _device;
    private TextWriter? _log;
    private List<object>? _plugins;
    private IReadOnlyList<object>? _provided;

    private TextWriter? _outputFile;
    private readonly Shared.DeviceEvents? _events;
    private CancellationTokenSource? _timeoutSource;

    internal CommandContext(Command command, IReadOnlyList<string> positional, IReadOnlyList<(string Name, string Value)> options, IReadOnlyCollection<string> flags,
        TextWriter output, TextWriter error, CommandHost? host = null, CancellationToken cancellation = default)
    {
        Host = host ?? CommandHost.Console;
        Cancellation = cancellation;
        Command = command;
        Positional = positional;
        _options = options;
        _flags = flags;
        Output = output;
        ConsoleOutput = output;
        ErrorOutput = error;
        Config = CliConfig.Load(Option("--config"));
        // A token stored by idrak login github: the library reads GITHUB_TOKEN, so it is passed on for this process.
        if (Environment.GetEnvironmentVariable("GITHUB_TOKEN") is null && Config.Root["tokens"]?["github"] is JsonValue github && github.TryGetValue(out string? token))
        {
            Environment.SetEnvironmentVariable("GITHUB_TOKEN", token);
        }

        Format = Option("--format") is { } own && command.OwnFormats.Contains(own, StringComparer.Ordinal)
            ? (flags.Contains("--json") ? OutputFormat.Json : OutputFormat.Text)
            : ParseFormat(Option("--format") ?? (flags.Contains("--json") ? "json" : "text"));
        Timeout = Option("--timeout") is { } timeout ? ParseDuration(timeout, "--timeout") : null;
        if (Option("--color") is { } color && color is not ("auto" or "always" or "never"))
        {
            throw new UsageException($"--color takes auto, always or never, not '{color}'.");
        }

        if (Option("--threads") is not null)
        {
            int threads = IntOption("--threads", 0);
            ComputeResources.MaxCpuThreads = threads > 0 ? threads : throw new UsageException("--threads needs a number above 0.");
        }

        if (Option("--output") is { } file)
        {
            Directory.CreateDirectory(System.IO.Path.GetDirectoryName(System.IO.Path.GetFullPath(file))!);
            _outputFile = new StreamWriter(file, append: false) { AutoFlush = true };
            Output = _outputFile;
        }
        if (Option("--log") is { } log)
        {
            Directory.CreateDirectory(System.IO.Path.GetDirectoryName(System.IO.Path.GetFullPath(log))!);
            _log = new StreamWriter(log, append: false) { AutoFlush = true };
        }

        // What the devices say from here on (before the command opens one), for the JSON result's device_events.
        _events = Json || _log is not null ? new Shared.DeviceEvents() : null;
    }

    public Command Command { get; }

    /// <summary>The arguments that are not options, in order.</summary>
    public IReadOnlyList<string> Positional { get; }

    /// <summary>Where the command's main output goes: the console, or the file <c>--output</c> (<c>-O</c>) names.</summary>
    public TextWriter Output { get; }

    /// <summary>The output the tool was started with (the console), even with <c>--output</c>: for questions and progress.</summary>
    public TextWriter ConsoleOutput { get; }

    public TextWriter ErrorOutput { get; }

    /// <summary>The settings' suggestions this command has shown, each once however many times it trains.</summary>
    internal Idrak.Cli.Commands.Cluster.ShownSuggestions SuggestionsShown { get; } = new();

    public CliConfig Config { get; }

    public bool Json => Format == OutputFormat.Json;

    /// <summary>The output format: <c>--format text|json|csv|md</c> (<c>--json</c> is the short way to json).</summary>
    public OutputFormat Format { get; }

    /// <summary><c>--offline</c>: use only what is cached; a download is an error naming the missing file.</summary>
    public bool Offline => Flag("--offline");

    /// <summary><c>--plain</c>: no Unicode box or progress characters (screen readers, old terminals, logs).</summary>
    public bool Plain => Flag("--plain");

    /// <summary><c>--seed N</c>: one seed for sampling, shuffling and initialization; null when not given.</summary>
    public int? Seed => Option("--seed") is null ? null : IntOption("--seed", 0);

    /// <summary><c>--threads N</c> (already applied to <see cref="ComputeResources.MaxCpuThreads"/>); null when not given.</summary>
    public int? Threads => Option("--threads") is null ? null : IntOption("--threads", 0);

    /// <summary><c>--color auto|always|never</c> (default auto; <c>NO_COLOR</c> still wins).</summary>
    public string ColorMode => Option("--color") ?? "auto";

    /// <summary><c>--timeout DURATION</c> ("30s", "5m", "1h30m", "250ms", or seconds); null when not given.</summary>
    public TimeSpan? Timeout { get; }

    /// <summary>
    /// Cancelled when <c>--timeout</c> runs out or the host stops the command (<see cref="Cancellation"/>, an app's Stop);
    /// never otherwise: pass it to downloads, server calls and long runs. <see cref="Stopped"/> tells the host's stop apart.
    /// </summary>
    public CancellationToken TimeoutToken => Timeout is { } t ? (_timeoutSource ??= Limited(t)).Token : Cancellation;

    // The time limit, linked to the host's stop.
    private CancellationTokenSource Limited(TimeSpan limit)
    {
        var source = CancellationTokenSource.CreateLinkedTokenSource(Cancellation);
        source.CancelAfter(limit);
        return source;
    }

    /// <summary>The process the command runs in: what it allows (<see cref="Require"/>), its input and its progress lines.</summary>
    public CommandHost Host { get; }

    /// <summary>Cancelled when the host stops the command (as Ctrl+C would); part of <see cref="TimeoutToken"/>.</summary>
    public CancellationToken Cancellation { get; }

    /// <summary>Whether the host stopped the command (rather than <c>--timeout</c> running out).</summary>
    public bool Stopped => Cancellation.IsCancellationRequested;

    /// <summary>
    /// Goes on when the host allows <paramref name="needs"/>; otherwise refuses the command, naming <paramref name="reason"/>
    /// (what asked for it: "--dashboard serves the run's page").
    /// </summary>
    /// <exception cref="CommandUnavailableException">The host does not allow it.</exception>
    public void Require(CommandNeeds needs, string reason)
    {
        if (Host.Refusal(Command.Name, needs, reason) is { } refusal)
        {
            throw new CommandUnavailableException(refusal);
        }
    }

    /// <summary>A duration: "30s", "5m", "1h30m", "250ms", "2d", a number of seconds, or hh:mm:ss.</summary>
    public static TimeSpan ParseDuration(string text, string option)
    {
        if (double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double seconds) && seconds >= 0)
        {
            return TimeSpan.FromSeconds(seconds);
        }

        var match = System.Text.RegularExpressions.Regex.Match(text, @"^(?:(\d+(?:\.\d+)?)d)?(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)s)?(?:(\d+)ms)?$");
        if (text.Length > 0 && match.Success)
        {
            double Part(int i) => match.Groups[i].Success ? double.Parse(match.Groups[i].Value, CultureInfo.InvariantCulture) : 0;
            return TimeSpan.FromDays(Part(1)) + TimeSpan.FromHours(Part(2)) + TimeSpan.FromMinutes(Part(3)) + TimeSpan.FromSeconds(Part(4)) + TimeSpan.FromMilliseconds(Part(5));
        }

        return TimeSpan.TryParse(text, CultureInfo.InvariantCulture, out var span) && span >= TimeSpan.Zero ? span
            : throw new UsageException($"{option} needs a duration such as 30s, 5m or 1h30m, not '{text}'.");
    }

    private static OutputFormat ParseFormat(string text) => text switch
    {
        "text" => OutputFormat.Text,
        "json" => OutputFormat.Json,
        "csv" => OutputFormat.Csv,
        "md" or "markdown" => OutputFormat.Markdown,
        _ => throw new UsageException($"--format takes text, json, csv or md, not '{text}'."),
    };

    public bool Quiet => Flag("--quiet");

    public bool Verbose => Flag("--verbose") || Shared.VerboseLines.Requested();

    /// <summary>
    /// The cache folder: <c>--cache</c>, the config, or the library's (<see cref="ComputeResources.CacheFolder"/>:
    /// <c>IDRAK_CACHE</c>, or <c>~/.cache/idrak</c>).
    /// </summary>
    public string CacheFolder => Option("--cache") ?? Config.Get("cache") ?? ComputeResources.CacheFolder;

    /// <summary>
    /// The device from <c>--device</c> or the config, else <see cref="Device.Default"/>, the default's reason a verbose line
    /// (<see cref="Detail"/>: which device was picked, how, and what proving it took).
    /// </summary>
    public Device Device => _device ??= (Option("--device") ?? Config.Get("device")) is { } name ? Commands.Health.Machine.Named(name) : DefaultDevice();

    // Device.Default, said with its reason on a verbose run.
    private Device DefaultDevice()
    {
        var device = Device.Default;
        Detail(Shared.Messages.T("default device: {0}", $"{device} ({Commands.Health.Machine.DefaultWhy})"));
        return device;
    }

    /// <summary>Whether <paramref name="flag"/> was given.</summary>
    public bool Flag(string flag) => _flags.Contains(flag, StringComparer.Ordinal);

    /// <summary>The last value given for <paramref name="option"/>, or null.</summary>
    public string? Option(string option)
    {
        for (int i = _options.Count - 1; i >= 0; i--)
        {
            if (string.Equals(_options[i].Name, option, StringComparison.Ordinal))
            {
                return _options[i].Value;                                  // the last one given
            }
        }

        return null;
    }

    /// <summary>Every value given for a repeatable option.</summary>
    public IReadOnlyList<string> Options(string option) => [.. _options.Where(o => string.Equals(o.Name, option, StringComparison.Ordinal)).Select(o => o.Value)];

    /// <summary>An integer option, or <paramref name="fallback"/> when absent.</summary>
    public int IntOption(string option, int fallback) => Option(option) is not { } text ? fallback
        : int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value) ? value
        : throw new UsageException($"{option} needs a whole number, not '{text}'.");

    /// <summary>The positional argument at <paramref name="index"/>, or a usage error naming it.</summary>
    public string Argument(int index, string name) => index < Positional.Count ? Positional[index] : throw new UsageException($"Missing {name}.");

    /// <summary>A line of text (not printed with <c>--quiet</c> or <c>--json</c>).</summary>
    public void Write(string line)
    {
        Log(line);
        if (!Quiet && Format is OutputFormat.Text or OutputFormat.Markdown)
        {
            Output.WriteLine(line);
        }
    }

    /// <summary>A line only with <c>--verbose</c>.</summary>
    public void Detail(string line)
    {
        Log(line);
        if (Verbose && !Json)
        {
            Output.WriteLine(line);
        }
    }

    /// <summary>An error line on the error output (always printed).</summary>
    public void Error(string line)
    {
        Log(line);
        ErrorOutput.WriteLine(line);
    }

    /// <summary>
    /// A line for the <c>--log FILE</c> file only (which also receives every <see cref="Write"/>, <see cref="Detail"/>,
    /// <see cref="Error"/>, <see cref="Table"/> and <see cref="WriteJson"/> line, whatever <c>--quiet</c> and
    /// <c>--verbose</c> say); nothing without <c>--log</c>.
    /// </summary>
    public void Log(string line) => _log?.WriteLine(line);

    /// <summary>Closes the <c>--log</c> file.</summary>
    public void Dispose()
    {
        _events?.Dispose();
        _log?.Dispose();
        _log = null;
        _outputFile?.Dispose();
        _outputFile = null;
        _timeoutSource?.Dispose();
    }

    /// <summary>A table with aligned columns (text mode).</summary>
    public void Table(IReadOnlyList<string> headers, IEnumerable<IReadOnlyList<string>> rows)
    {
        if ((Quiet || Json) && _log is null)
        {
            return;
        }

        var all = rows.ToList();
        if (Option("--columns") is { } spec)
        {
            int[] kept = ChosenColumns(spec, headers);
            headers = [.. kept.Select(i => headers[i])];
            all = [.. all.Select(r => (IReadOnlyList<string>)[.. kept.Select(i => i < r.Count ? r[i] : "")])];
        }

        if (Format is OutputFormat.Csv or OutputFormat.Markdown)
        {
            string Csv(string cell) => cell.AsSpan().ContainsAny(CsvQuoted) ? $"\"{cell.Replace("\"", "\"\"", StringComparison.Ordinal)}\"" : cell;
            string Md(string cell) => cell.Replace("|", "\\|", StringComparison.Ordinal);
            var lines = Format == OutputFormat.Csv
                ? all.Prepend(headers).Select(r => string.Join(',', r.Select(Csv)))
                : all.Select(r => $"| {string.Join(" | ", r.Select(Md))} |").Prepend($"|{string.Concat(headers.Select(_ => "---|"))}").Prepend($"| {string.Join(" | ", headers.Select(Md))} |");
            foreach (string line in lines)
            {
                Log(line);
                if (!Quiet)
                {
                    Output.WriteLine(line);
                }
            }

            return;
        }

        var widths = headers.Select((h, i) => Math.Max(h.Length, all.Count == 0 ? 0 : all.Max(r => i < r.Count ? r[i].Length : 0))).ToArray();
        string Line(IReadOnlyList<string> cells) => string.Join("  ", cells.Select((c, i) => i == cells.Count - 1 ? c : c.PadRight(widths[i]))).TrimEnd();
        foreach (string line in all.Select(Line).Prepend(string.Join("  ", widths.Select(w => new string('-', w)))).Prepend(Line(headers)))
        {
            Log(line);
            if (!Quiet && !Json)
            {
                Output.WriteLine(line);
            }
        }
    }

    // --columns A,B,…: the indices of the table's columns kept, in the order named. A column is named by its header
    // (case, spaces, hyphens and underscores ignored), by a start of one header only, or by its number from 1; a name
    // that matches no column or several is a usage error listing the columns.
    internal static int[] ChosenColumns(string spec, IReadOnlyList<string> headers)
    {
        static string Key(string text) => string.Concat(text.Where(c => c is not (' ' or '-' or '_'))).ToLowerInvariant();
        string[] keys = [.. headers.Select(Key)];
        string Choices() => string.Join(", ", headers.Select((h, i) => $"{i + 1} {h}"));
        var kept = new List<int>();
        foreach (string name in spec.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            string key = Key(name);
            int found = int.TryParse(name, NumberStyles.None, CultureInfo.InvariantCulture, out int number) && number >= 1 && number <= headers.Count ? number - 1
                : Array.IndexOf(keys, key);
            if (found < 0 && key.Length > 0)
            {
                int[] starts = [.. Enumerable.Range(0, keys.Length).Where(i => keys[i].StartsWith(key, StringComparison.Ordinal))];
                if (starts.Length > 1)
                {
                    throw new UsageException($"--columns: '{name}' starts several columns ({string.Join(", ", starts.Select(i => headers[i]))}); the columns are {Choices()}.");
                }

                found = starts.Length == 1 ? starts[0] : -1;
            }

            if (found < 0)
            {
                throw new UsageException($"--columns: no column '{name}'; the columns are {Choices()}.");
            }

            kept.Add(found);
        }

        if (kept.Count == 0)
        {
            throw new UsageException($"--columns names no column; the columns are {Choices()}.");
        }

        return [.. kept];
    }

    /// <summary>
    /// Name and value pairs (a model's facts, a run's figures, the versions): aligned lines in text ("Family  Llama..."),
    /// a two-column table with <c>--format csv</c> or <c>md</c>, nothing with <c>--json</c> (the command's document holds them).
    /// </summary>
    public void Fields(IEnumerable<(string Name, string Value)> fields, string nameHeader = "Field", string valueHeader = "Value")
    {
        var list = fields.ToList();
        if (Format is OutputFormat.Csv or OutputFormat.Markdown)
        {
            Table([nameHeader, valueHeader], list.Select(f => (IReadOnlyList<string>)[f.Name, f.Value]));
            return;
        }

        int width = list.Count == 0 ? 0 : list.Max(f => f.Name.Length);
        foreach (var (name, value) in list)
        {
            Write($"{name.PadRight(width)}  {value}".TrimEnd());
        }
    }

    /// <summary>The command's JSON result, printed only with <c>--json</c> (one document per command).</summary>
    public void WriteJson(JsonNode node)
    {
        if (!Json && _log is null)
        {
            return;
        }

        // What the devices said during the command (the library's telemetry at the devices' level), with its result.
        if (node is JsonObject result && !result.ContainsKey("device_events") && _events?.ToJson() is { } events)
        {
            result["device_events"] = events;
        }

        string text = node.ToJsonString(JsonOutput);                           // written once for the output and the log
        if (Json)
        {
            Output.WriteLine(text);
        }

        Log(text);
    }

    /// <summary>
    /// Loads the assemblies given with <c>--plugin</c> (and the config's "plugins" list) before the command runs, each
    /// one's plug-ins asked what they provide (<see cref="Shared.PluginAssemblies.Load"/>).
    /// </summary>
    /// <exception cref="UsageException">A file that does not exist, or an assembly that declares no plug-in.</exception>
    /// <exception cref="CommandUnavailableException">Assemblies cannot be loaded here (a trimmed host).</exception>
    internal void LoadPlugins() => _plugins = Shared.PluginAssemblies.Load([.. Options("--plugin"), .. Config.List("plugins")], Detail);

    /// <summary>
    /// What the plug-ins provide, in order: the <c>--plugin</c> assemblies' (in the order given), then those of Idrak's own
    /// optional packages found (<see cref="Shared.PluginAssemblies.Optional"/>), these looked for the first time a command
    /// asks. A command walks it in order and takes the first item of the contract it uses.
    /// </summary>
    internal IReadOnlyList<object> Plugins => _provided ??= [.. (_plugins ?? []), .. Shared.PluginAssemblies.Own(Shared.PluginAssemblies.Optional, Detail)];
}

/// <summary>The output formats of <c>--format</c>.</summary>
internal enum OutputFormat
{
    Text,
    Json,
    Csv,
    Markdown,
}

/// <summary>The config file (<c>~/.idrak/config.json</c>, <c>IDRAK_CONFIG</c> or <c>--config</c>): defaults for the common options.</summary>
internal sealed class CliConfig
{
    private readonly JsonObject _values;

    private CliConfig(string path, JsonObject values)
    {
        Path = path;
        _values = values;
    }

    public string Path { get; }

    public static string DefaultPath => Environment.GetEnvironmentVariable("IDRAK_CONFIG")
        ?? System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".idrak", "config.json");

    public static CliConfig Load(string? path)
    {
        path ??= DefaultPath;
        JsonObject values = [];
        if (File.Exists(path))
        {
            values = JsonNode.Parse(File.ReadAllText(path), documentOptions: ReadOptions) as JsonObject ?? throw new UsageException($"{path} is not a JSON object.");
        }

        return new CliConfig(path, values);
    }

    /// <summary>How config files are read: comments and trailing commas are allowed (a tune.json written by <c>idrak tune init</c> has comments).</summary>
    internal static readonly JsonDocumentOptions ReadOptions = new() { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true };

    public IEnumerable<KeyValuePair<string, JsonNode?>> All => _values;

    /// <summary>The whole file as JSON (the "profiles" object included).</summary>
    public JsonObject Root => _values;

    /// <summary>
    /// The active profile (<c>IDRAK_CONFIG_PROFILE</c>, else the file's "profile" value), or null: a named set of values under
    /// "profiles" (e.g. "phone", "desktop") that <see cref="Get"/>, <see cref="Object"/> and <see cref="List"/> read
    /// before the file's top-level values.
    /// </summary>
    public string? Profile => Environment.GetEnvironmentVariable("IDRAK_CONFIG_PROFILE") is { Length: > 0 } name ? name
        : _values["profile"] is JsonValue v && v.TryGetValue(out string? s) ? s : null;

    // A value: the active profile's, else the top-level one.
    private JsonNode? Value(string key) => (Profile is { } p && _values["profiles"]?[p] is JsonObject profile ? profile[key] : null) ?? _values[key];

    public string? Get(string key) => Value(key) is JsonValue v && v.TryGetValue(out string? s) ? s : Value(key)?.ToJsonString();

    /// <summary>A JSON object value (e.g. "aliases"), or null.</summary>
    public JsonObject? Object(string key) => Value(key) as JsonObject;

    /// <summary>Saves the file after changes made through <see cref="Root"/>.</summary>
    public void SaveChanges() => Save();

    /// <summary>Sets a JSON value (null removes it) and saves the file.</summary>
    public void SetNode(string key, JsonNode? value)
    {
        if (value is null)
        {
            _values.Remove(key);
        }
        else
        {
            _values[key] = value;
        }

        Save();
    }

    public IEnumerable<string> List(string key) => Value(key) is JsonArray a ? a.Select(n => n?.GetValue<string>()).OfType<string>() : [];

    public void Set(string key, string? value)
    {
        if (value is null)
        {
            _values.Remove(key);
        }
        else
        {
            _values[key] = value;
        }

        Save();
    }

    private void Save()
    {
        Directory.CreateDirectory(System.IO.Path.GetDirectoryName(System.IO.Path.GetFullPath(Path))!);
        File.WriteAllText(Path, _values.ToJsonString(CommandContext.JsonOutput));
    }
}
