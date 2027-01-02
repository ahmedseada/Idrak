// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Cli.Shared;

namespace Idrak.Cli.Commands.Data;

/// <summary>
/// <c>idrak data show|count|download|build|cache</c>: the dataset tool (<see cref="DataTool"/>) as a command. The cache is
/// idrak's (<c>--cache</c>, the config or <c>IDRAK_CACHE</c>), downloads under its <c>downloads</c> folder.
/// </summary>
internal sealed class DataCommand : Command
{
    public override string Name => "data";

    public override string Summary => "Datasets: show, download, build, preview, stats, convert, split, mix, text, fonts, synth, audio, mel, code";

    public override string Usage => "show|count|download|build|cache SPEC... [options]\n\n"
        + DataTool.Usage + """

        idrak data also takes -o, --out FILE and -s, --system TEXT. Its other commands, each with its own help:
          idrak data preview FILE                       first rows, columns and their types
          idrak data validate FILE --as chat|preference|table
          idrak data stats FILE [-m MODEL]              lengths in characters, words and tokens
          idrak data convert IN OUT                     between CSV, JSON Lines and Parquet (read), chat layouts to chat rows
          idrak data dedupe FILE / data split FILE / data sample FILE -n N / data mix RECIPE.json
          idrak data text -n N --unit pages -o OUT.txt  random text in a language (-l ar, en, ...) to draw pages from
          idrak data fonts DIR [--harfbuzz REFS.json]   check fonts: characters, layout features, shaping against HarfBuzz
          idrak data font-sheet -o SHEET.pdf --chars S  the blank sheet to write a font on by hand
          idrak data font-from PAGES -o FONT.ttf        a font made of handwriting: filled sheets, or scans with their text
          idrak data font-complete FONTS --chars SETS -o OUT  give fonts the characters they lack, in their own look
          idrak data redact IN.pdf --text T -o OUT.pdf  remove what lies under areas of a PDF for real (text, drawings, pixels)
          idrak data measure PAGES -o STATS.json        what real pages are like: fonts, sizes, colours, page sizes
          idrak data synth IN -o OUT --fonts DIR        tuning pages drawn from text, made to look scanned
          idrak data code REPO -o OUT                   a code repository as pretraining rows and proven coding tasks

        Examples:
          idrak data show "hf:owner/qa-set?config=main"
          idrak data build "data.csv?user={question}&assistant={answer}" -o chats.jsonl --eval-fraction 0.02
          idrak data cache --json
        """;

    public override IReadOnlyCollection<string> ValueOptions { get; } = [.. DataTool.ValueOptions.Where(o => o is not ("--cache" or "--seed"))];      // --cache and --seed are common options

    public override IReadOnlyCollection<string> Flags => DataTool.Flags;

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = new Dictionary<string, string> { ["-o"] = "--out", ["-s"] = "--system" };

    // Both are written as JSON Lines, whatever their names.
    public override IEnumerable<CommandOutput> Outputs(CommandContext context) =>
        new[] { "--out", "--eval" }.Where(o => context.Option(o) is not null).Select(o => new CommandOutput(o, context.Option(o)!) { Packed = [".gz"] });

    public override int Run(CommandContext context)
    {
        var args = new List<string>(context.Positional);
        foreach (string option in ValueOptions.Append("--seed"))
        {
            foreach (string value in context.Options(option))
            {
                args.AddRange([option, value]);
            }
        }

        args.AddRange(Flags.Where(context.Flag));
        args.AddRange(["--cache", context.CacheFolder]);

        var captured = context.Json ? new StringWriter() : null;
        var output = captured ?? (context.Quiet ? TextWriter.Null : context.Output);
        var console = ToolHost.Console(context, output);
        var tool = new DataTool(console);
        try
        {
            if (!tool.Parse(args))
            {
                context.Output.Write(Help.For(this));                       // idrak data help
                return ExitCodes.Ok;
            }
        }
        catch (Exception e) when (e is ArgumentException or FormatException)
        {
            throw new UsageException(e.Message);
        }

        if (tool.Problem() is { } problem)
        {
            throw new UsageException(problem);
        }

        int code;
        try
        {
            code = tool.Execute();
        }
        catch (Exception e) when (DataTool.IsDataError(e))
        {
            console.Clear();
            throw;
        }

        if (captured is not null)
        {
            context.WriteJson(new JsonObject
            {
                ["command"] = tool.Positional[0],
                ["specs"] = new JsonArray([.. tool.Positional.Skip(1).Select(s => (JsonNode)s)]),
                ["exitCode"] = code,
                ["output"] = new JsonArray([.. captured.ToString().Split('\n').Select(l => l.TrimEnd('\r')).Where(l => l.Length > 0).Select(l => (JsonNode)l)]),
            });
        }

        return code;
    }
}
