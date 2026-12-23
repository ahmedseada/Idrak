// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers;

namespace Idrak.Abstraction.Data;

// "tagged": the order a tagged document's author gave. The runs of each structure element (DocumentTextRun.Tag's Element)
// make a block, the blocks in the structure's order (the least Order of their runs); runs that are not tagged make one
// block after them; artifacts are left out of the lines and the text. Each block is laid out by "lines" (its runs grouped
// into lines by their places, words split at gaps, the reading order), and the lines follow one another, the text joined by
// line feeds. A page with no tagged run is laid out by "lines" as it is: the layout reads any file, tagged or not.
internal sealed class TaggedLayout(IReadingOrder order) : IDocumentTextLayout
{
    private readonly LinesLayout _lines = new(order);

    public string Name => DocumentTextLayouts.Tagged;

    public string Summary => "the order a tagged document's author gave: each structure element's runs laid out as lines, the elements in the structure's order, artifacts left out";

    public DocumentText Arrange(IReadOnlyList<DocumentTextRun> runs, float width, float height, DocumentOptions options)
    {
        ArgumentNullException.ThrowIfNull(runs);
        ArgumentNullException.ThrowIfNull(options);
        bool tagged = false;
        foreach (var run in runs)
        {
            tagged |= run.Tag is { IsArtifact: false };
        }

        if (!tagged)
        {
            return _lines.Arrange(runs, width, height, options);
        }

        // The blocks: an element's runs (its key the element), then the runs no element holds (one block, last). The runs
        // are sorted by (element, place), so each element's stand together in the order they come; each block keeps the
        // least structure order of its runs.
        var blocks = new List<(int Key, int First, int[] Members)>();
        long[] keyed = ArrayPool<long>.Shared.Rent(runs.Count);
        try
        {
            int count = 0;
            for (int r = 0; r < runs.Count; r++)
            {
                var tag = runs[r].Tag;
                if (tag is not { IsArtifact: true })
                {
                    keyed[count++] = (long)(tag is { } t ? t.Element : int.MaxValue) << 32 | (uint)r;
                }
            }

            var sorted = keyed.AsSpan(0, count);
            sorted.Sort();
            for (int i = 0; i < count;)
            {
                int key = (int)(sorted[i] >> 32), start = i, first = int.MaxValue;
                for (; i < count && (int)(sorted[i] >> 32) == key; i++)
                {
                    first = Math.Min(first, runs[(int)(uint)sorted[i]].Tag is { } u ? u.Order : int.MaxValue);
                }

                var members = new int[i - start];
                for (int m = 0; m < members.Length; m++)
                {
                    members[m] = (int)(uint)sorted[start + m];
                }

                blocks.Add((key, first, members));
            }
        }
        finally
        {
            ArrayPool<long>.Shared.Return(keyed);
        }

        // The elements in the structure's order (their least order, then the element), the runs no element holds last; an
        // element's runs in the structure's order, then the content's.
        blocks.Sort(static (a, b) => (a.Key == int.MaxValue).CompareTo(b.Key == int.MaxValue) is var c and not 0 ? c : a.First != b.First ? a.First.CompareTo(b.First) : a.Key.CompareTo(b.Key));
        Comparison<int> inStructure = (a, b) => (runs[a].Tag?.Order ?? int.MaxValue).CompareTo(runs[b].Tag?.Order ?? int.MaxValue) is var c && c != 0 ? c : runs[a].Order.CompareTo(runs[b].Order);
        var lines = new List<DocumentLine>();
        foreach (var (_, _, members) in blocks)
        {
            Array.Sort(members, inStructure);                                // the sort the list's was, over the runs in the same order
            var own = new DocumentTextRun[members.Length];
            for (int i = 0; i < own.Length; i++)
            {
                own[i] = runs[members[i]];
            }

            foreach (var line in _lines.Arrange(own, width, height, options).Lines)
            {
                var mapped = new int[line.Runs.Count];
                for (int i = 0; i < mapped.Length; i++)
                {
                    mapped[i] = members[line.Runs[i]];
                }

                lines.Add(line with { Runs = mapped });
            }
        }

        return new DocumentText(lines, string.Join('\n', lines.Select(l => l.Text)));
    }
}
