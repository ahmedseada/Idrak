// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text;
using System.Text.Json.Nodes;
using Idrak.Cli.Shared;

namespace Idrak.Cli.Commands.Data;

/// <summary>
/// <c>idrak data font-extract FILE.pdf [-o FOLDER]</c>: the fonts a document uses (<see cref="IDocument.ReadFonts"/>), each
/// with its kind, whether it is embedded and the characters it covers, and, with a folder, each embedded font written as a
/// font file under the character map the document gives it (<see cref="DocumentFont.MappedFace"/>, <see cref="FontWriters"/>).
/// A font whose own licence bits (<see cref="DocumentFont.EmbeddingRights"/>) keep it in its document is listed and not
/// written, unless the person says they have the right to it.
/// </summary>
internal sealed class DataFontExtractCommand : Command
{
    public override string Name => "data font-extract";

    public override string Summary => "List the fonts of a PDF, and write its embedded ones as font files with their characters";

    public override string Usage => $$"""
        FILE.pdf [-o FOLDER] [options]

        Lists the fonts the document's pages, forms and annotations use: each one's name, kind, whether the document embeds
        it (and why its program cannot be read, if so), and how many characters its glyphs stand for. With -o, writes each
        embedded font as a font file named after it, its characters those the document gives (a subset in a PDF often has no
        character map of its own). A subset holds only the glyphs the document uses.

        A font says in its licence bits (fsType) whether it may leave its document. One that is not installable is listed
        and not written, unless you say you have the right to it (--with-rights); one that says nothing is written, and the
        list says so. See that you may use what you write.

        Options:
          -o, --out FOLDER    write the embedded fonts here (made when it is not there)
              --font-format N the font writer: {{string.Join(", ", FontWriters.Names)}} (truetype)
              --with-rights   write fonts their licence bits keep in the document too: you have the right to them
              --password PW   the password of an encrypted file

        Shows its progress (pages looked through, then fonts written).

        Examples:
          idrak data font-extract report.pdf
          idrak data font-extract newsletter.pdf -o newsletter-fonts
          idrak data font-extract letter.pdf --json
        """;

    public override IReadOnlyCollection<string> ValueOptions { get; } = ["--out", "--font-format", "--password"];

    public override IReadOnlyCollection<string> Flags { get; } = ["--with-rights"];

    public override IReadOnlyDictionary<string, string> ShortForms { get; } = new Dictionary<string, string> { ["-o"] = "--out" };

    // A font of the list, and what became of it.
    private sealed record Listed(DocumentFont Font, int Characters, bool Embedded, bool Read)
    {
        public string? File { get; set; }

        public string? Note { get; set; }

        public int Damaged { get; set; }
    }

    protected override OutputKind Out => OutputKind.Folder;

    public override int Run(CommandContext context)
    {
        string input = context.Positional.Count > 0 ? context.Positional[0] : throw new UsageException(Messages.T("Give the PDF whose fonts are listed."));
        if (!File.Exists(input))
        {
            throw new UsageException(Messages.T("{0} is not there.", input));
        }

        string? folder = context.Option("--out");
        string format = context.Option("--font-format") ?? "truetype";
        if (!FontWriters.Names.Contains(format, StringComparer.OrdinalIgnoreCase))
        {
            throw new UsageException($"--font-format takes a font writer's name ({string.Join(", ", FontWriters.Names)}), not '{format}'.");
        }

        var writer = FontWriters.Get(format);
        bool rights = context.Flag("--with-rights");
        var listed = new List<Listed>();
        try
        {
            using var document = DocumentFormats.Open(input, new DocumentOptions { Password = context.Option("--password") });
            using var line = new ProgressLine(context, Messages.T("looking for fonts in {0}", Path.GetFileName(input)), document.PageCount, ProgressUnit.Items);
            foreach (var font in document.ReadFonts(new Pages(line)))
            {
                bool read = font.Face is not null;
                listed.Add(new Listed(font, font.Glyphs.Where(g => g.Text.Length > 0 && (!read || g.Glyph > 0)).Select(g => g.Text).Distinct(StringComparer.Ordinal).Count(), font.Embedded, read));
            }

            if (folder is not null)
            {
                Directory.CreateDirectory(folder);
                line.NextStage(Messages.T("writing fonts to {0}", folder), listed.Count, ProgressUnit.Items);
                var used = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                foreach (var item in listed)
                {
                    Write(item, writer, folder, used, rights);
                    line.Advance();
                }
            }

            line.Finish();
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException or IOException or UnauthorizedAccessException)
        {
            throw new UsageException($"{input}: {e.Message}");
        }

        Show(context, input, folder, listed);
        return ExitCodes.Ok;
    }

    // Progress as the document tells it: how many pages have been looked through.
    private sealed class Pages(ProgressLine line) : IProgress<(int Pages, int Of)>
    {
        public void Report((int Pages, int Of) value) => line.Report(value.Pages);
    }

    private static void Write(Listed item, IFontWriter writer, string folder, HashSet<string> used, bool rights)
    {
        if (!item.Read)
        {
            return;
        }

        var font = item.Font;
        var face = font.MappedFace()!;
        int outlines = 0;
        foreach (var glyph in font.Glyphs)
        {
            try
            {
                outlines += font.Face!.Outline(glyph.Glyph).IsEmpty ? 0 : 1;
            }
            catch (Exception e) when (e is InvalidDataException or IndexOutOfRangeException or ArgumentException)
            {
                item.Damaged++;
            }
        }

        string? why = outlines == 0 && font.Glyphs.Count > 0 ? Messages.T("its glyphs are drawings, not outlines")
            : item.Characters == 0 ? Messages.T("the document gives none of its glyphs a character")
            : font.EmbeddingRights is { } bits && (bits & 0x20E) != 0 && !rights
                ? Messages.T("its licence bits (fsType {0}) do not let it be taken out of the document; with the right to it, give --with-rights", bits)
            : null;
        if (why is not null)
        {
            item.Note = Messages.T("not written: {0}", why);
            return;
        }

        string path = Path.Combine(folder, FileName(font.BareName, writer.Extensions.FirstOrDefault() ?? "", used)), partial = path + ".partial";
        try
        {
            using (var stream = new FileStream(partial, FileMode.Create, FileAccess.Write, FileShare.None))
            {
                writer.Write(face, stream, new FontWriteOptions());
            }

            File.Move(partial, path, overwrite: true);
            item.File = path;
            item.Note = font.EmbeddingRights is null ? Messages.T("it states no licence bits: see that you may use it") : null;
        }
        catch (Exception e) when (e is InvalidDataException or NotSupportedException)
        {
            File.Delete(partial);
            item.Note = Messages.T("not written: {0}", e.Message);
        }
        catch
        {
            File.Delete(partial);
            throw;
        }
    }

    // The font's name as a file's, a number after it when another font had it.
    private static string FileName(string name, string extension, HashSet<string> used)
    {
        var text = new StringBuilder(name.Length);
        foreach (char c in name)
        {
            text.Append(char.IsLetterOrDigit(c) || c is '-' or '_' or '.' or ' ' ? c : '-');
        }

        string stem = text.ToString().Trim(' ', '.', '-');
        stem = stem.Length == 0 ? "font" : stem.Length > 100 ? stem[..100] : stem;
        string file = stem + extension;
        for (int k = 2; !used.Add(file); k++)
        {
            file = string.Create(CultureInfo.InvariantCulture, $"{stem}-{k}{extension}");
        }

        return file;
    }

    private static void Show(CommandContext context, string input, string? folder, List<Listed> listed)
    {
        foreach (var item in listed)
        {
            string state = !item.Embedded ? Messages.T("not embedded") : item.Read ? Messages.T("embedded") : Messages.T("embedded, not read: {0}", item.Font.Problem ?? "");
            var parts = new List<string> { item.Font.Kind, state, Messages.T("{0} characters", item.Characters) };
            if (item.Damaged > 0)
            {
                parts.Add(Messages.T("{0} damaged glyphs left empty", item.Damaged));
            }

            if (item.File is not null)
            {
                parts.Add(Messages.T("written to {0}", item.File));
            }

            if (item.Note is not null)
            {
                parts.Add(item.Note);
            }

            context.Write($"{item.Font.Name ?? "-"}: {string.Join(", ", parts.Where(p => p.Length > 0))}");
        }

        int embedded = listed.Count(i => i.Embedded);
        context.Write(listed.Count == 0 ? Messages.T("No font in {0}.", input)
            : folder is null ? Messages.T("{0} fonts, {1} embedded; give -o FOLDER to write them as font files", listed.Count, embedded)
            : Messages.T("{0} fonts, {1} embedded, {2} written to {3}", listed.Count, embedded, listed.Count(i => i.File is not null), folder));
        context.WriteJson(new JsonObject
        {
            ["input"] = input,
            ["folder"] = folder,
            ["fonts"] = new JsonArray([.. listed.Select(i => (JsonNode)new JsonObject
            {
                ["name"] = i.Font.Name, ["kind"] = i.Font.Kind, ["embedded"] = i.Embedded, ["read"] = i.Read, ["problem"] = i.Font.Problem, ["characters"] = i.Characters,
                ["fsType"] = i.Font.EmbeddingRights, ["damaged"] = i.Damaged, ["file"] = i.File, ["note"] = i.Note,
            })]),
        });
    }
}
