// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text.Json.Nodes;
using Idrak.Imaging;
using Idrak.Vision.Abstractions;

namespace Idrak.Vision;

/// <summary>How <see cref="ModelDetector"/> filters its detections.</summary>
public sealed record DetectorOptions
{
    /// <summary>Boxes overlapping a better one by more than this intersection over union are dropped (default 0.5).</summary>
    public float IouThreshold { get; init; } = 0.5f;

    /// <summary>Detections scoring lower are dropped (default 0.25).</summary>
    public float MinScore { get; init; } = 0.25f;

    /// <summary>Whether only boxes of the same class suppress each other (default true).</summary>
    public bool PerClass { get; init; } = true;

    /// <summary>The most detections kept per image (default 300).</summary>
    public int MaxDetections { get; init; } = 300;

    /// <summary>Class names, to label detections (by class index); null leaves them unlabelled.</summary>
    public IReadOnlyList<string>? Classes { get; init; }
}

/// <summary>
/// An <see cref="IObjectDetector"/> over any detection network: each image becomes the network's input (resized to
/// channels x height x width with values in [0, 1], normalization in the network, see <c>NetworkBuilder.Normalize</c>; or
/// through an <see cref="ImagePreprocessor"/>, a model family's resize, crop and normalization), the network runs on its
/// device, the <see cref="DetectionDecoder"/> (given, or registered in <see cref="DetectionDecoders"/> and named) reads its
/// outputs, and the boxes are mapped back to the image, clipped and filtered by non-maximum suppression.
/// </summary>
public sealed class ModelDetector : IObjectDetector
{
    private readonly Module _model;
    private readonly DetectionDecoder _decoder;
    private readonly DetectorOptions _options;
    private readonly Device _device;
    private readonly int _channels, _height, _width;
    private readonly ImagePreprocessor? _preprocessor;

    /// <summary>A detector over <paramref name="model"/>, its images resized to <paramref name="channels"/> x <paramref name="height"/> x <paramref name="width"/> (values in [0, 1]).</summary>
    public ModelDetector(Module model, int channels, int height, int width, DetectionDecoder decoder, DetectorOptions? options = null, Device? device = null)
    {
        _model = model ?? throw new ArgumentNullException(nameof(model));
        _decoder = decoder ?? throw new ArgumentNullException(nameof(decoder));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        (_channels, _height, _width) = (channels, height, width);
        _options = options ?? new DetectorOptions();
        _device = device ?? model.WeightsDevice ?? Device.Default;
    }

    /// <summary>
    /// A detector whose decoder is the one registered as <paramref name="decoder"/> in <see cref="DetectionDecoders"/>,
    /// made for this input size, <paramref name="options"/>' classes and <paramref name="settings"/>.
    /// </summary>
    /// <exception cref="NotSupportedException">No decoder is registered under that name.</exception>
    public ModelDetector(Module model, int channels, int height, int width, string decoder, JsonObject? settings = null, DetectorOptions? options = null, Device? device = null)
        : this(model, channels, height, width, DetectionDecoders.Create(decoder, new DetectionDecoderRequest(height, width, options?.Classes, settings ?? [])), options, device)
    {
    }

    /// <summary>
    /// A detector whose images become the network's input through <paramref name="preprocessor"/> (a model family's resize,
    /// crop and normalization); boxes are mapped back through the same resize and crop.
    /// </summary>
    public ModelDetector(Module model, ImagePreprocessor preprocessor, DetectionDecoder decoder, DetectorOptions? options = null, Device? device = null)
    {
        _model = model ?? throw new ArgumentNullException(nameof(model));
        _preprocessor = preprocessor ?? throw new ArgumentNullException(nameof(preprocessor));
        _decoder = decoder ?? throw new ArgumentNullException(nameof(decoder));
        _options = options ?? new DetectorOptions();
        _device = device ?? model.WeightsDevice ?? Device.Default;
    }

    /// <summary>
    /// A detector with <paramref name="preprocessor"/> and the decoder registered as <paramref name="decoder"/> in
    /// <see cref="DetectionDecoders"/> (its context's input size is the preprocessor's fixed output size, or 0 when that
    /// follows the image).
    /// </summary>
    /// <exception cref="NotSupportedException">No decoder is registered under that name.</exception>
    public ModelDetector(Module model, ImagePreprocessor preprocessor, string decoder, JsonObject? settings = null, DetectorOptions? options = null, Device? device = null)
        : this(model, preprocessor, DetectionDecoders.Create(decoder, ContextFor(preprocessor, options, settings)), options, device)
    {
    }

    /// <inheritdoc />
    public IReadOnlyList<Detection> Detect(ImageData image) => Detect([image])[0];

    /// <summary>
    /// Detects objects in several images, run through the network as one batch (with a preprocessor whose output size
    /// follows each image, images of different sizes run one at a time).
    /// </summary>
    public IReadOnlyList<IReadOnlyList<Detection>> Detect(IReadOnlyList<ImageData> images)
    {
        ArgumentNullException.ThrowIfNull(images);
        return [.. DetectEach(images)];
    }

    /// <summary>
    /// What is in several images, in their order, run through the network in the same batches as
    /// <see cref="Detect(IReadOnlyList{ImageData})"/>, for images too large to hold together: each is asked for when its turn
    /// comes and let go as soon as it is the network's input.
    /// </summary>
    /// <param name="images">The images: as many as run at once.</param>
    public IEnumerable<IReadOnlyList<Detection>> DetectEach(IEnumerable<ImageData> images)
    {
        ArgumentNullException.ThrowIfNull(images);
        return PreparedImages.Batches(images, _preprocessor, _channels, _height, _width).SelectMany(Found);
    }

    private IReadOnlyList<Detection>[] Found(PreparedImages batch)
    {
        int count = batch.Sizes.Count;
        float[] outputs;
        int[] shape;
        using (var x = Tensor.From(batch.Pixels, [count, batch.Channels, batch.Height, batch.Width], _device))
        using (var y = _model.Predict(x))
        {
            outputs = y.ToArray();
            shape = [.. y.Shape[1..]];
        }

        int per = outputs.Length / count;
        var results = new IReadOnlyList<Detection>[count];
        for (int i = 0; i < count; i++)
        {
            var (height, width) = batch.Sizes[i];
            var toImage = ToImage(height, width, batch.Height, batch.Width);
            var found = _decoder(outputs.AsSpan(i * per, per), shape)
                .Select(d => d with
                {
                    Box = toImage(d.Box).Clip(width, height),
                    Label = d.Label ?? (_options.Classes is { } names && d.Class >= 0 && d.Class < names.Count ? names[d.Class] : null),
                })
                .Where(d => d.Box.Area > 0)
                .ToList();
            results[i] = NonMaxSuppression.Apply(found, _options.IouThreshold, _options.MinScore, _options.PerClass, _options.MaxDetections);
        }

        return results;
    }

    // Maps a box in the network's input pixels back to the image's: undoes the center crop (an offset), then the resize.
    private Func<BoundingBox, BoundingBox> ToImage(int imageHeight, int imageWidth, int height, int width)
    {
        if (_preprocessor is null)
        {
            float sx = imageWidth / (float)width, sy = imageHeight / (float)height;
            return box => box.Scale(sx, sy);
        }

        var (rh, rw) = _preprocessor.ResizedSize(imageHeight, imageWidth);
        float top = _preprocessor.CenterCrop ? MathF.Floor((rh - height) / 2f) : 0, left = _preprocessor.CenterCrop ? MathF.Floor((rw - width) / 2f) : 0;
        float scaleX = imageWidth / (float)rw, scaleY = imageHeight / (float)rh;
        return box => (box with { X = box.X + left, Y = box.Y + top }).Scale(scaleX, scaleY);
    }

    private static DetectionDecoderRequest ContextFor(ImagePreprocessor preprocessor, DetectorOptions? options, JsonObject? settings)
    {
        ArgumentNullException.ThrowIfNull(preprocessor);
        var (h, w) = preprocessor.CenterCrop ? (preprocessor.CropHeight, preprocessor.CropWidth)
            : preprocessor.Resize && preprocessor.ShortestEdge <= 0 ? (preprocessor.Height, preprocessor.Width)
            : (0, 0);
        return new DetectionDecoderRequest(h, w, options?.Classes, settings ?? []);
    }
}
