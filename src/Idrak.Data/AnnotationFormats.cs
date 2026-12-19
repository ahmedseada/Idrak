// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using Idrak.Data.Abstractions;

namespace Idrak.Data;

/// <summary>
/// The annotation formats a detection or segmentation dataset is read and written with: the ones a caller hands over,
/// asked first and in order, then the library's (<see cref="Library"/>: coco, yolo, voc). By name, the first with the
/// name (ignoring case); for a path, the first whose <see cref="IAnnotationFormat.CanRead"/> takes it.
/// </summary>
public static class AnnotationFormats
{
    private static readonly CocoFormat Coco = new();
    private static readonly YoloFormat Yolo = new();
    private static readonly VocFormat Voc = new();

    /// <summary>The library's annotation formats, in the order a path is asked: COCO ("coco"), YOLO ("yolo"), Pascal VOC ("voc").</summary>
    public static IReadOnlyList<IAnnotationFormat> Library { get; } = Array.AsReadOnly<IAnnotationFormat>([Coco, Yolo, Voc]);

    /// <summary>The format named <paramref name="name"/> (ignoring case): the first of <paramref name="own"/> with that name, else the library's.</summary>
    /// <exception cref="NotSupportedException">Another name: not registered.</exception>
    public static IAnnotationFormat Named(string name, IReadOnlyList<IAnnotationFormat>? own = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        string trimmed = name.Trim();
        if (own is not null)
        {
            foreach (var format in own)
            {
                if (format.Name.Equals(trimmed, StringComparison.OrdinalIgnoreCase))
                {
                    return format;
                }
            }
        }

        return trimmed.ToLowerInvariant() switch
        {
            "coco" => Coco,
            "yolo" => Yolo,
            "voc" => Voc,
            _ => throw new NotSupportedException($"The annotation format '{name}' is not registered (the library's: coco, yolo, voc"
                                                 + $"{(own is { Count: > 0 } ? $"; handed over: {string.Join(", ", own.Select(f => f.Name))}" : "")})."),
        };
    }

    /// <summary>The format that reads <paramref name="path"/>: the first of <paramref name="own"/>, then of <see cref="Library"/>, whose <see cref="IAnnotationFormat.CanRead"/> takes it; null when none does.</summary>
    public static IAnnotationFormat? For(string path, IReadOnlyList<IAnnotationFormat>? own = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        if (own is not null)
        {
            foreach (var format in own)
            {
                if (format.CanRead(path))
                {
                    return format;
                }
            }
        }

        foreach (var format in Library)
        {
            if (format.CanRead(path))
            {
                return format;
            }
        }

        return null;
    }

    /// <summary>
    /// The dataset at <paramref name="path"/>, read with the format named <paramref name="format"/> (null: the one
    /// <see cref="For"/> finds), <paramref name="own"/> asked before the library's.
    /// </summary>
    /// <exception cref="NotSupportedException">The name is not registered, or no format reads the path.</exception>
    public static AnnotatedDataset Read(string path, string? format = null, AnnotationReadOptions? options = null, IReadOnlyList<IAnnotationFormat>? own = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        var reader = format is null
            ? For(path, own) ?? throw new NotSupportedException($"No annotation format reads {path} (the library's: coco, yolo, voc"
                                                               + $"{(own is { Count: > 0 } ? $"; handed over: {string.Join(", ", own.Select(f => f.Name))}" : "")}); name the format.")
            : Named(format, own);
        return reader.Read(path, options);
    }

    /// <summary>Writes <paramref name="dataset"/>'s annotations at <paramref name="path"/> in the format named <paramref name="format"/>, <paramref name="own"/> asked before the library's.</summary>
    /// <exception cref="NotSupportedException">The name is not registered.</exception>
    public static void Write(AnnotatedDataset dataset, string path, string format, IReadOnlyList<IAnnotationFormat>? own = null)
    {
        ArgumentNullException.ThrowIfNull(dataset);
        Named(format, own).Write(dataset, path);
    }
}
