// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Cli.Shared;

namespace Idrak.Cli.Commands.Train;

/// <summary>
/// Any number of pictures through a network in measured batches, each batch of one input size (<paramref name="size"/>). The
/// picture that has waited longest is always in the next batch, with the next ones of its size, so results are complete from
/// the front on and can be written in order while the work goes on. Pictures are asked for only as far as the next batch
/// needs, and drawn pages that wait for others of their size take no more than <see cref="MostHeld"/>.
/// </summary>
internal sealed class PictureBatches(IEnumerable<PictureItem> pictures, Func<PictureItem, (int Height, int Width)> size, MeasuredBatches batches)
{
    /// <summary>The most bytes of drawn pages that wait at once.</summary>
    private const long MostHeld = 256L << 20;

    /// <summary>How many batches ran.</summary>
    public int Batches { get; private set; }

    /// <summary>Runs every picture through <paramref name="run"/>, a batch at a time.</summary>
    public void Run(Action<IReadOnlyList<PictureItem>> run)
    {
        var waiting = new Dictionary<(int, int), List<PictureItem>>();
        var order = new Queue<(PictureItem Picture, (int, int) Size)>();       // the pictures asked for, in order, those done among them until the front passes them
        var done = new HashSet<int>();
        long held = 0;
        using var source = pictures.GetEnumerator();
        while (true)
        {
            while (order.TryPeek(out var first) && done.Remove(first.Picture.Index))
            {
                order.Dequeue();
            }

            if (order.Count == 0 && !Next())
            {
                return;
            }

            var group = waiting[order.Peek().Size];                            // the first that waits leads its group: the group is in order
            int most = batches.Next ?? int.MaxValue;
            while (group.Count < most && held < MostHeld && Next())
            {
            }

            int count = batches.Step(group.Count, n =>
            {
                run(group.GetRange(0, n));
                Batches++;
            });
            for (int i = 0; i < count; i++)
            {
                done.Add(group[i].Index);
                held -= group[i].Held;
            }

            group.RemoveRange(0, count);
        }

        bool Next()
        {
            if (!source.MoveNext())
            {
                return false;
            }

            var picture = source.Current;
            var input = size(picture);
            if (!waiting.TryGetValue(input, out var group))
            {
                waiting[input] = group = [];
            }

            group.Add(picture);
            order.Enqueue((picture, input));
            held += picture.Held;
            return true;
        }
    }
}
