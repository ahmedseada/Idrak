// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Text.Abstractions;

namespace Idrak.Text;

/// <summary>How a run's text comes to the pages drawn like measured ones (<see cref="SyntheticPageOptions.Flow"/>).</summary>
public enum SyntheticFlow
{
    /// <summary>As <see cref="Joined"/> where the records are plain text, as <see cref="Off"/> where they have answers of their own.</summary>
    Auto,

    /// <summary>
    /// The texts run on from page to page, each page as full as the measured one it is like. Lines that follow each other
    /// with no empty line between them are joined to paragraphs as long as the measured page's; where a text has empty lines,
    /// they part its paragraphs.
    /// </summary>
    Joined,

    /// <summary>The texts run on from page to page, every line a paragraph of its own.</summary>
    Lines,

    /// <summary>Each record's text whole on a page of its own, which is as full as the text makes it.</summary>
    Off,
}

/// <summary>A record whose text runs on over pages: what a page that starts in it is written as.</summary>
internal sealed record FlowRecord(ISyntheticRecord Record, SyntheticAnswer Answer);

/// <summary>
/// The text pages take, in order: a piece is a line that may be joined with the next to a paragraph, or a paragraph that
/// stands by itself. A page takes pieces and gives back what it has no room for.
/// </summary>
internal sealed class TextFlow
{
    internal readonly record struct Piece(string Text, bool Closed, FlowRecord? From);

    private readonly LinkedList<Piece> _ahead = new();
    private readonly IEnumerator<Piece>? _rest;

    private TextFlow(IEnumerable<Piece> pieces, bool whole) => (_rest, IsWhole) = (pieces.GetEnumerator(), whole);

    /// <summary>Whether all of the text belongs on one page.</summary>
    public bool IsWhole { get; }

    /// <summary>The characters of the text taken and not given back.</summary>
    public long Taken { get; private set; }

    /// <summary>One record's text, each line a paragraph.</summary>
    public static TextFlow Whole(string text) => new([.. LinesOf(text).Where(l => l.Length > 0).Select(l => new Piece(l, true, null))], whole: true);

    /// <summary>The texts of <paramref name="records"/>, one after another.</summary>
    public static TextFlow Running(IEnumerable<FlowRecord> records, bool joined) => new(records.SelectMany(r => Pieces(r, joined)), whole: false);

    private static IEnumerable<string> LinesOf(string text) => text.Replace("\r", "", StringComparison.Ordinal).Split('\n').Select(l => l.Trim());

    private static IEnumerable<Piece> Pieces(FlowRecord record, bool joined)
    {
        var lines = LinesOf(record.Answer.PageText).SkipWhile(l => l.Length == 0).Reverse().SkipWhile(l => l.Length == 0).Reverse().ToList();
        if (!joined || !lines.Contains(""))
        {
            return lines.Where(l => l.Length > 0).Select(l => new Piece(l, !joined, record));
        }

        // Empty lines part the paragraphs, whose own lines are broken wherever the text was written.
        var paragraphs = new List<Piece>();
        var words = new List<string>();
        foreach (string line in lines.Append(""))
        {
            if (line.Length > 0)
            {
                words.Add(line);
            }
            else if (words.Count > 0)
            {
                paragraphs.Add(new Piece(string.Join(" ", words), true, record));
                words.Clear();
            }
        }

        return paragraphs;
    }

    /// <summary>The next piece without taking it, or the one <paramref name="after"/> it; null when there is none.</summary>
    public Piece? Peek(int after = 0)
    {
        while (_ahead.Count <= after)
        {
            if (_rest is null || !_rest.MoveNext())
            {
                return null;
            }

            _ahead.AddLast(_rest.Current);
        }

        var node = _ahead.First;
        for (int k = 0; k < after; k++)
        {
            node = node!.Next;
        }

        return node!.Value;
    }

    public Piece? Take()
    {
        if (Peek() is not { } piece)
        {
            return null;
        }

        _ahead.RemoveFirst();
        Taken += piece.Text.Length;
        return piece;
    }

    public void Return(Piece piece)
    {
        _ahead.AddFirst(piece);
        Taken -= piece.Text.Length;
    }

    /// <summary>
    /// The text fonts are compared by for a page that starts here: one that runs on is told by its first piece in each
    /// direction, so that every page compares the same.
    /// </summary>
    public string Compared(string ahead, bool rightToLeft)
    {
        if (IsWhole)
        {
            return ahead;
        }

        ref string? first = ref rightToLeft ? ref _rightToLeft : ref _leftToRight;
        return first ??= ahead;
    }

    private string? _rightToLeft, _leftToRight;

    /// <summary>The next of the text, as much as <paramref name="characters"/> or a little more.</summary>
    public string Ahead(int characters)
    {
        var some = new System.Text.StringBuilder();
        for (int k = 0; some.Length < characters && Peek(k) is { } piece; k++)
        {
            some.Append(some.Length > 0 ? "\n" : "").Append(piece.Text);
        }

        return some.ToString();
    }
}
