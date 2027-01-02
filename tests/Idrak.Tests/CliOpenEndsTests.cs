// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.IO.Compression;
using System.Text;
using Idrak;
using Idrak.Abstraction.Formats;
using Idrak.Cli;
using Idrak.Cli.Shared;
using Idrak.Data;

// What a run leaves when it ends early, and what it is told before it starts: answers and vectors written as they come,
// files named .gz packed as they say, damaged pages left out when asked, and refusals given before a model or data is read.
internal abstract partial class DesktopTests : Tests
{
    internal static readonly (string Name, Action<Device> Run)[] CliOpenEndsGroup =
    [
        ("packed files: what is written under a .gz name is gzip, whole after every flush, and reads back; a file is read by what it holds, whatever its name", PackedFilesRead),
        ("cli data: rows and texts written as .gz are packed and read back the same by every command; other packed endings are refused before the work", CliPackedRows),
    ];

    private static void PackedFilesRead(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        string folder = TempFolder("packed-files");
        try
        {
            string file = Path.Combine(folder, "a.txt.gz"), plain = Path.Combine(folder, "plain.txt.gz"), hidden = Path.Combine(folder, "hidden.txt");
            byte[] cut;
            using (var writer = PackedFiles.CreateText(file))
            {
                writer.Write("one\ntwo\n");
                writer.Flush();
                using (var open = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
                {
                    cut = new byte[open.Length];
                    open.ReadExactly(cut);
                }

                writer.Write("three\n");
            }

            string early = Path.Combine(folder, "cut.gz");
            File.WriteAllBytes(early, cut);
            Check(PackedFiles.ReadAllText(early) == "one\ntwo\n", "what was flushed is a whole file");
            Check(PackedFiles.ReadLines(file).SequenceEqual(["one", "two", "three"]), "the lines of every piece");
            using (var gzip = new GZipStream(File.OpenRead(file), CompressionMode.Decompress))
            using (var reader = new StreamReader(gzip))
            {
                Check(reader.ReadToEnd() == "one\ntwo\nthree\n", "any gzip reader reads it");
            }

            using (var more = PackedFiles.CreateText(file, append: true))
            {
                more.Write("four\n");
            }

            Check(PackedFiles.ReadAllText(file) == "one\ntwo\nthree\nfour\n", "added to");
            File.WriteAllText(plain, "not packed\n");
            File.Copy(file, hidden);
            Check(PackedFiles.ReadAllText(plain) == "not packed\n" && PackedFiles.ReadAllText(hidden).StartsWith("one\n", StringComparison.Ordinal), "read by what they hold");
            File.WriteAllBytes(hidden, []);
            Check(PackedFiles.ReadAllText(hidden).Length == 0, "an empty file");
            Check(PackedFiles.EndingOf("a/b.JSONL.GZ") == ".gz" && PackedFiles.EndingOf("b.zst") == ".zst" && PackedFiles.EndingOf("a.gz/b.jsonl") is null, "the endings");
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }

    private static void CliPackedRows(Device device)
    {
        if (device.Type != DeviceType.Cpu)
        {
            return;
        }

        string folder = TempFolder("cli-packed-rows");
        try
        {
            string In(string name) => Path.Combine(folder, name);
            string rows = In("rows.jsonl");
            File.WriteAllLines(rows, Enumerable.Range(0, 200).Select(i => $$"""{"text":"row {{i}} \u0646\u0635","n":{{i}}}"""));
            foreach (string ending in new[] { "jsonl", "json", "csv", "tsv" })
            {
                string packed = In($"out.{ending}.gz"), open = In($"out.{ending}"), back = In($"back-{ending}.jsonl");
                Check(Cli("data", "convert", rows, packed).Exit == 0 && Cli("data", "convert", rows, open).Exit == 0, $"{ending}: converted");
                Check(File.ReadAllBytes(packed) is [0x1F, 0x8B, ..] && PackedFiles.ReadAllText(packed) == File.ReadAllText(open), $"{ending}: packed, and the same text");
                Check(Cli("data", "convert", packed, back).Exit == 0 && File.ReadLines(back).Count() == 200, $"{ending}: read back");
            }

            // A file of an earlier version: rows as they are, under a name that says packed.
            string early = In("early.jsonl.gz");
            File.Copy(rows, early);
            Check(Cli("data", "preview", early).Exit == 0, "plain rows under a .gz name");
            foreach (string[] line in new string[][] { ["data", "dedupe", In("out.jsonl.gz"), "-o", In("kept.jsonl.gz")], ["data", "sample", In("out.jsonl.gz"), "-n", "20", "-o", In("some.jsonl.gz")] })
            {
                var run = Cli(line);
                Check(run.Exit == 0 && File.ReadAllBytes(line[^1]) is [0x1F, 0x8B, ..], $"{line[1]}: {run.Err}");
            }

            string[] before = Left();
            foreach (string ending in new[] { ".zst", ".bz2", ".xz", ".br" })
            {
                var run = Cli("data", "convert", rows, In("no.jsonl" + ending));
                Check(run.Exit == ExitCodes.Usage && run.Err.Contains($"it is not written as {ending}", StringComparison.Ordinal), $"{ending}: exit {run.Exit}: {run.Err}");
            }

            // A program that goes through the file's bytes says so instead of reading the packed ones as text.
            var tokenizer = Cli("data", "tokenizer", In("out.jsonl.gz"), "-o", In("tokenizer"));
            Check(tokenizer.Exit == ExitCodes.Usage && tokenizer.Err.Contains("is packed (gzip)", StringComparison.Ordinal), $"a packed text for a tokenizer: {tokenizer.Exit}: {tokenizer.Err}");
            var vectors = Cli("embed", In("no-model"), "text", "-o", In("vectors.npy.gz"));
            Check(vectors.Exit == ExitCodes.Usage && !vectors.Err.Contains("no-model", StringComparison.Ordinal), $"vectors are not written packed: {vectors.Err}");
            foreach (string option in new[] { "-O", "--log" })
            {
                var run = Cli("data", "preview", rows, option, In("shown.txt.gz"));
                Check(run.Exit == ExitCodes.Usage && run.Err.Contains("it is not written packed", StringComparison.Ordinal), $"{option}: exit {run.Exit}: {run.Err}");
            }

            Check(Left().SequenceEqual(before), "nothing left behind");

            string[] Left() => [.. Directory.EnumerateFileSystemEntries(folder, "*", SearchOption.AllDirectories).Order(StringComparer.Ordinal)];
        }
        finally
        {
            Directory.Delete(folder, true);
        }
    }
}
