// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.


namespace Idrak.Abstraction.Generation;

/// <summary></summary>
internal static class CtcDecoding
{
    /// <summary>Best path: the most likely class at each step (the first on a tie), repeats collapsed and blanks dropped.</summary>
    public static IReadOnlyList<CtcHypothesis> Greedy(ReadOnlyMemory<float> logProbs, int steps, int classes, CtcDecodeOptions options)
    {
        var values = logProbs.Span;
        var labels = new List<int>();
        double score = 0;
        int previous = -1;
        for (int t = 0; t < steps; t++)
        {
            var row = values.Slice(t * classes, classes);
            int best = 0;
            for (int c = 1; c < classes; c++)
            {
                if (row[c] > row[best])
                {
                    best = c;
                }
            }

            score += row[best];
            if (best != options.Blank && best != previous)
            {
                labels.Add(best);
            }

            previous = best;
        }

        return [new CtcHypothesis([.. labels], (float)score)];
    }

    // A prefix is a node of a trie (its parent prefix and last label), so extending one is O(1) and prefixes share memory.
    private readonly record struct Node(int Parent, int Label);

    // A prefix's probability in log space split by how its paths end: on a blank, or on its last label.
    private struct Score(double blank, double label)
    {
        public double Blank = blank;
        public double Label = label;

        public readonly double Total => LogAdd(Blank, Label);
    }

    // One addition to a step's candidate prefix (key: its parent node and last label), the `Order`-th of the step.
    private readonly record struct Part(int Parent, int Label, int Order, double Blank, double LabelPart);

    // Parts by their key, then in the order they were made: each key's parts together, in the order a running sum takes them.
    private sealed class ByKey : IComparer<Part>
    {
        public static readonly ByKey Instance = new();

        public int Compare(Part a, Part b) =>
            a.Parent != b.Parent ? a.Parent.CompareTo(b.Parent) : a.Label != b.Label ? a.Label.CompareTo(b.Label) : a.Order.CompareTo(b.Order);
    }

    /// <summary>
    /// Prefix beam search: after each step the <see cref="CtcDecodeOptions.BeamWidth"/> most likely prefixes are kept, each
    /// scored over all the paths that read as it (ending in a blank or not, so "a a" and "a - a" stay apart); a step's
    /// classes are pruned to <see cref="CtcDecodeOptions.TopClasses"/> and <see cref="CtcDecodeOptions.MinLogProbability"/>.
    /// A step's candidates are keyed by (prefix, label) and only the kept ones become trie nodes, so memory grows with
    /// the beam, not with beam × classes.
    /// </summary>
    public static IReadOnlyList<CtcHypothesis> BeamSearch(ReadOnlyMemory<float> logProbs, int steps, int classes, CtcDecodeOptions options)
    {
        var values = logProbs.Span;
        int blank = options.Blank;
        var nodes = new List<Node> { new(-1, -1) };                          // node 0: the empty prefix
        // Each node's children as a chain (its first child, each child's next sibling), walked by label.
        var firstChild = new List<int> { -1 };
        var nextSibling = new List<int> { -1 };
        var beam = new List<(int Node, Score Score)> { (0, new Score(0, double.NegativeInfinity)) };
        // A step's additions in the order they are made, then merged by key (each key's parts summed in that order).
        var parts = new List<Part>();
        var next = new List<KeyValuePair<(int Parent, int Label), Score>>();
        var candidates = new List<int>(classes);

        // Made once per search and reused at every step: the heap and list of the best prefixes, and the scores and order
        // the classes are pruned by.
        var heap = new PriorityQueue<KeyValuePair<(int Parent, int Label), Score>, (double Total, int Parent, int Label)>(options.BeamWidth + 1, Worse);
        var best = new List<KeyValuePair<(int Parent, int Label), Score>>(options.BeamWidth);
        float[] scores = options.TopClasses is null ? [] : new float[classes];
        Comparison<int> byScore = (a, b) => scores[b].CompareTo(scores[a]) is var order && order != 0 ? order : a.CompareTo(b);

        void Add((int Parent, int Label) key, double blankPart, double labelPart) => parts.Add(new Part(key.Parent, key.Label, parts.Count, blankPart, labelPart));

        int ChildOf(int parent, int label)
        {
            for (int child = firstChild[parent]; child >= 0; child = nextSibling[child])
            {
                if (nodes[child].Label == label)
                {
                    return child;
                }
            }

            return -1;
        }

        for (int t = 0; t < steps; t++)
        {
            var row = values.Slice(t * classes, classes);
            Candidates(row, options, candidates, scores, byScore);
            parts.Clear();
            foreach (var (prefix, score) in beam)
            {
                double total = score.Total;
                var self = (nodes[prefix].Parent, nodes[prefix].Label);
                int last = self.Label;
                foreach (int c in candidates)
                {
                    double p = row[c];
                    if (c == blank)
                    {
                        Add(self, total + p, double.NegativeInfinity);
                    }
                    else if (c == last)
                    {
                        Add(self, double.NegativeInfinity, score.Label + p);                       // the label continues: "a" stays "a"
                        Add((prefix, c), double.NegativeInfinity, score.Blank + p);               // after a blank: "a - a" reads "aa"
                    }
                    else
                    {
                        Add((prefix, c), double.NegativeInfinity, total + p);
                    }
                }
            }

            Merge(parts, next);
            beam.Clear();
            foreach (var (key, score) in Best(next, options.BeamWidth, heap, best))
            {
                int node = key.Parent < 0 ? 0 : ChildOf(key.Parent, key.Label);
                if (node < 0)
                {
                    node = nodes.Count;
                    nodes.Add(new Node(key.Parent, key.Label));
                    firstChild.Add(-1);
                    nextSibling.Add(firstChild[key.Parent]);
                    firstChild[key.Parent] = node;
                }

                beam.Add((node, score));
            }
        }

        var results = new List<CtcHypothesis>();
        foreach (var (prefix, score) in beam.Take(options.Results))
        {
            var labels = new List<int>();
            for (int node = prefix; node > 0; node = nodes[node].Parent)
            {
                labels.Add(nodes[node].Label);
            }

            labels.Reverse();
            results.Add(new CtcHypothesis([.. labels], (float)score.Total));
        }

        return results;
    }

    // The classes of a step that extend prefixes: every class, or the most likely ones (the best always among them).
    private static void Candidates(ReadOnlySpan<float> row, CtcDecodeOptions options, List<int> candidates, float[] scores, Comparison<int> byScore)
    {
        candidates.Clear();
        int best = 0;
        for (int c = 1; c < row.Length; c++)
        {
            if (row[c] > row[best])
            {
                best = c;
            }
        }

        for (int c = 0; c < row.Length; c++)
        {
            if (c == best || options.MinLogProbability is not { } floor || row[c] >= floor)
            {
                candidates.Add(c);
            }
        }

        if (options.TopClasses is { } top && candidates.Count > top)
        {
            row.CopyTo(scores);                                                       // the scores byScore reads
            candidates.Sort(byScore);
            candidates.RemoveRange(top, candidates.Count - top);
        }
    }

    // The step's parts merged into one candidate a key: its scores from -∞, each part added (LogAdd) in the order it was made.
    private static void Merge(List<Part> parts, List<KeyValuePair<(int Parent, int Label), Score>> merged)
    {
        merged.Clear();
        var span = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(parts);
        span.Sort(ByKey.Instance);
        for (int i = 0; i < span.Length;)
        {
            var (parent, label) = (span[i].Parent, span[i].Label);
            var score = new Score(double.NegativeInfinity, double.NegativeInfinity);
            for (; i < span.Length && span[i].Parent == parent && span[i].Label == label; i++)
            {
                score.Blank = LogAdd(score.Blank, span[i].Blank);
                score.Label = LogAdd(score.Label, span[i].LabelPart);
            }

            merged.Add(new((parent, label), score));
        }
    }

    // The `count` most likely prefixes, the most likely first (on a tie the one with the older parent, then the smaller
    // label, so results are stable): a heap of the best `count` seen, O(n log count).
    private static List<KeyValuePair<(int Parent, int Label), Score>> Best(List<KeyValuePair<(int Parent, int Label), Score>> prefixes, int count,
        PriorityQueue<KeyValuePair<(int Parent, int Label), Score>, (double Total, int Parent, int Label)> heap, List<KeyValuePair<(int Parent, int Label), Score>> best)
    {
        heap.Clear();
        best.Clear();
        foreach (var entry in prefixes)
        {
            heap.Enqueue(entry, (entry.Value.Total, entry.Key.Parent, entry.Key.Label));
            if (heap.Count > count)
            {
                heap.Dequeue();                                                       // the worst kept so far
            }
        }

        while (heap.Count > 0)
        {
            best.Add(heap.Dequeue());
        }

        best.Reverse();
        return best;
    }

    // Orders worse first: a lower total, then a younger parent, then a larger label.
    private static readonly Comparer<(double Total, int Parent, int Label)> Worse = Comparer<(double Total, int Parent, int Label)>.Create((a, b) =>
        a.Total != b.Total ? a.Total.CompareTo(b.Total) : a.Parent != b.Parent ? b.Parent.CompareTo(a.Parent) : b.Label.CompareTo(a.Label));

    private static double LogAdd(double a, double b)
    {
        if (double.IsNegativeInfinity(a))
        {
            return b;
        }

        if (double.IsNegativeInfinity(b))
        {
            return a;
        }

        return a > b ? a + PortableMath.Log(1 + PortableMath.Exp(b - a)) : b + PortableMath.Log(1 + PortableMath.Exp(a - b));
    }
}
