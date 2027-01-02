// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Imaging;
using Idrak.Vision.Abstractions;

namespace Idrak.Vision;

/// <summary>
/// An <see cref="ISegmenter"/> over any network that maps images [N, channels, height, width] to logits
/// [N, classes, h, w]: each image becomes the network's input (resized with values in [0, 1], normalization in the
/// network; or through a model family's <see cref="ImagePreprocessor"/>), the masks come from the logits, and are resized
/// back to the image (nearest neighbour).
/// </summary>
public sealed class ModelSegmenter : ISegmenter
{
    private readonly Module _model;
    private readonly Device _device;
    private readonly int _channels, _height, _width;
    private readonly ImagePreprocessor? _preprocessor;

    /// <summary>A segmenter over <paramref name="model"/>, its images resized to <paramref name="channels"/> x <paramref name="height"/> x <paramref name="width"/> (values in [0, 1]).</summary>
    public ModelSegmenter(Module model, int channels, int height, int width, Device? device = null)
    {
        _model = model ?? throw new ArgumentNullException(nameof(model));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        (_channels, _height, _width) = (channels, height, width);
        _device = device ?? model.WeightsDevice ?? Device.Default;
    }

    /// <summary>
    /// A segmenter whose images become the network's input through <paramref name="preprocessor"/> (a model family's
    /// resize and normalization). A center crop is refused: the mask would not cover the image's edges.
    /// </summary>
    /// <exception cref="NotSupportedException">The preprocessor crops.</exception>
    public ModelSegmenter(Module model, ImagePreprocessor preprocessor, Device? device = null)
    {
        _model = model ?? throw new ArgumentNullException(nameof(model));
        _preprocessor = preprocessor ?? throw new ArgumentNullException(nameof(preprocessor));
        if (preprocessor.CenterCrop)
        {
            throw new NotSupportedException("A segmenter's preprocessing cannot center-crop: the masks would not cover the image's edges.");
        }

        _device = device ?? model.WeightsDevice ?? Device.Default;
    }

    /// <inheritdoc />
    public SegmentationMask Segment(ImageData image) => Segment([image])[0];

    /// <summary>
    /// The masks of several images, run through the network as one batch (with a preprocessor whose output size follows
    /// each image, images of different sizes run one at a time).
    /// </summary>
    public IReadOnlyList<SegmentationMask> Segment(IReadOnlyList<ImageData> images)
    {
        ArgumentNullException.ThrowIfNull(images);
        return [.. SegmentEach(images)];
    }

    /// <summary>
    /// The masks of several images in their order, run through the network in the same batches as
    /// <see cref="Segment(IReadOnlyList{ImageData})"/>, for images too large to hold together: each is asked for when its turn
    /// comes and let go as soon as it is the network's input, and each mask is made at its image's size when it is asked for.
    /// </summary>
    /// <param name="images">The images: as many as run at once.</param>
    public IEnumerable<SegmentationMask> SegmentEach(IEnumerable<ImageData> images)
    {
        ArgumentNullException.ThrowIfNull(images);
        return Each(images);
    }

    private IEnumerable<SegmentationMask> Each(IEnumerable<ImageData> images)
    {
        foreach (var batch in PreparedImages.Batches(images, _preprocessor, _channels, _height, _width))
        {
            SegmentationMask[] masks;
            using (var x = Tensor.From(batch.Pixels, [batch.Sizes.Count, batch.Channels, batch.Height, batch.Width], _device))
            using (var logits = _model.Predict(x))
            {
                masks = [.. SegmentationMask.FromLogits(logits)];
            }

            for (int i = 0; i < masks.Length; i++)
            {
                var (height, width) = batch.Sizes[i];
                yield return masks[i].Width == width && masks[i].Height == height ? masks[i] : masks[i].Resize(width, height);
            }
        }
    }
}
