// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Imaging;

namespace Idrak.Vision;

/// <summary>
/// Images made a network's input, as one batch: their pixels one after another, and each image's own size, which is all that
/// is kept of it (a page of 300 dots an inch takes a hundred megabytes, the network's input a few).
/// </summary>
/// <param name="Pixels">The batch, [images, channels, height, width].</param>
/// <param name="Channels">The input's channels.</param>
/// <param name="Height">Its height.</param>
/// <param name="Width">Its width.</param>
/// <param name="Sizes">Each image's height and width.</param>
internal sealed record PreparedImages(float[] Pixels, int Channels, int Height, int Width, IReadOnlyList<(int Height, int Width)> Sizes)
{
    /// <summary>
    /// <paramref name="images"/> as batches, each asked for, prepared and let go in turn: resized to
    /// <paramref name="channels"/> x <paramref name="height"/> x <paramref name="width"/>, or by <paramref name="preprocessor"/>, where
    /// images after each other whose input has one size are one batch.
    /// </summary>
    public static IEnumerable<PreparedImages> Batches(IEnumerable<ImageData> images, ImagePreprocessor? preprocessor, int channels, int height, int width)
    {
        int expected = images.TryGetNonEnumeratedCount(out int count) ? count : 0, seen = 0;
        float[] batch = [];
        var sizes = new List<(int Height, int Width)>();
        int deep = channels, each = 0;
        (int Height, int Width) input = (height, width);
        foreach (var image in images)
        {
            var size = preprocessor?.OutputSize(image.Height, image.Width) ?? (height, width);
            if (sizes.Count > 0 && size != input)
            {
                yield return Whole();
                (batch, sizes) = ([], []);
            }

            input = size;
            if (preprocessor is null)
            {
                each = channels * height * width;
                image.Resize(channels, height, width, Room());
            }
            else
            {
                float[] pixels = preprocessor.Pixels(image);
                (each, deep) = (pixels.Length, pixels.Length / (size.Height * size.Width));
                pixels.CopyTo(Room());
            }

            sizes.Add((image.Height, image.Width));
            seen++;
        }

        if (sizes.Count > 0)
        {
            yield return Whole();
        }

        // The next image's place in the batch: room for all of the first batch's at once where their number is known, else doubled.
        Span<float> Room()
        {
            int at = sizes.Count * each;
            if (at + each > batch.Length)
            {
                Array.Resize(ref batch, Math.Max(at + each, batch.Length == 0 && seen == 0 ? expected * each : 2 * batch.Length));
            }

            return batch.AsSpan(at, each);
        }

        PreparedImages Whole() => new(batch.Length == sizes.Count * each ? batch : batch.AsSpan(0, sizes.Count * each).ToArray(), deep, input.Height, input.Width, sizes);
    }
}
