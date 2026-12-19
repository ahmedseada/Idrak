// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

namespace Idrak.Vision.Abstractions;

/// <summary>
/// The settings of a detection or segmentation loss; each loss reads those it has and
/// ignores the rest.
/// </summary>
public sealed record VisionLossOptions
{
    /// <summary>How the losses become the value returned (default the mean).</summary>
    public LossReduction Reduction { get; init; } = LossReduction.Mean;

    /// <summary>Focal loss: the positives' weight α (default 0.25; negative for no weighting).</summary>
    public float Alpha { get; init; } = 0.25f;

    /// <summary>Focal loss: the focusing exponent γ (default 2).</summary>
    public float Gamma { get; init; } = 2f;

    /// <summary>Smooth L1: where the loss turns from squared to linear (default 1; 0 is the L1 loss).</summary>
    public float Beta { get; init; } = 1f;

    /// <summary>Dice: added to the numerator and the denominator (default 1), so empty classes score 1, not 0/0.</summary>
    public float Smooth { get; init; } = 1f;

    /// <summary>Dice: sum over the whole batch per class (true), or per sample and class (false, the default).</summary>
    public bool Batch { get; init; }

    /// <summary>Box overlap losses: keeps the divisions finite (default torchvision's 1e-7).</summary>
    public float Epsilon { get; init; } = 1e-7f;
}

/// <summary>What a vision loss scores (<see cref="IVisionLoss.Target"/>): what its predictions and targets hold.</summary>
public enum VisionLossTarget
{
    /// <summary>Corner boxes [..., 4] against corner boxes: a detector's boxes.</summary>
    Boxes,

    /// <summary>Logits against 0/1 targets of one shape: classes (a detector's, or each pixel's), scored through a sigmoid.</summary>
    Classes,

    /// <summary>Probabilities against one-hot targets [N, classes, ...]: masks (a segmenter's pixels), the logits softmaxed first.</summary>
    Masks,
}

/// <summary>
/// A detection or segmentation loss:
/// predictions against targets, with gradients to the predictions. What the tensors hold is its <see cref="Target"/>:
/// corner boxes [..., 4] for the box losses, logits and 0/1 targets of one shape for the focal loss, probabilities and
/// one-hot targets [N, classes, ...] for dice.
/// </summary>
public interface IVisionLoss
{
    /// <summary>Its name, which a caller's list is asked by (one of the library's <see cref="VisionLosses.Names"/>, or its own).</summary>
    string Name { get; }

    /// <summary>What it scores, so a trainer gives it the predictions it reads (a segmenter's logits softmaxed for <see cref="VisionLossTarget.Masks"/>).</summary>
    VisionLossTarget Target { get; }

    /// <summary>The loss of <paramref name="predicted"/> against <paramref name="target"/>.</summary>
    Tensor Compute(Tensor predicted, Tensor target, VisionLossOptions options);
}

/// <summary>
/// The vision losses by name, case ignored. The library's: "iou", "giou", "diou" and "ciou" (1 minus the overlap of corner
/// boxes, <see cref="DetectionLosses.BoxIou"/>), "l1" and "smooth-l1" (box coordinates, <see cref="DetectionLosses.SmoothL1"/>
/// with beta 0 or <see cref="VisionLossOptions.Beta"/>), "focal" (logits against 0/1 targets,
/// <see cref="DetectionLosses.Focal"/>) and "dice" (probabilities against one-hot masks, <see cref="SegmentationLosses.Dice"/>).
/// A loss of one's own implements <see cref="IVisionLoss"/> and is handed over in a list, asked by its
/// <see cref="IVisionLoss.Name"/> before the library's; another name is not registered.
/// </summary>
public static class VisionLosses
{
    private static readonly IVisionLoss Iou = new Loss("iou", VisionLossTarget.Boxes, (p, t, o) => DetectionLosses.BoxIou(p, t, BoxOverlap.IoU, o.Reduction, o.Epsilon));

    private static readonly IVisionLoss GIou = new Loss("giou", VisionLossTarget.Boxes, (p, t, o) => DetectionLosses.BoxIou(p, t, BoxOverlap.GIoU, o.Reduction, o.Epsilon));

    private static readonly IVisionLoss DIou = new Loss("diou", VisionLossTarget.Boxes, (p, t, o) => DetectionLosses.BoxIou(p, t, BoxOverlap.DIoU, o.Reduction, o.Epsilon));

    private static readonly IVisionLoss CIou = new Loss("ciou", VisionLossTarget.Boxes, (p, t, o) => DetectionLosses.BoxIou(p, t, BoxOverlap.CIoU, o.Reduction, o.Epsilon));

    private static readonly IVisionLoss L1 = new Loss("l1", VisionLossTarget.Boxes, (p, t, o) => DetectionLosses.SmoothL1(p, t, 0f, o.Reduction));

    private static readonly IVisionLoss SmoothL1 = new Loss("smooth-l1", VisionLossTarget.Boxes, (p, t, o) => DetectionLosses.SmoothL1(p, t, o.Beta, o.Reduction));

    private static readonly IVisionLoss Focal = new Loss("focal", VisionLossTarget.Classes, (p, t, o) => DetectionLosses.Focal(p, t, o.Alpha, o.Gamma, o.Reduction));

    private static readonly IVisionLoss Dice = new Loss("dice", VisionLossTarget.Masks, (p, t, o) => SegmentationLosses.Dice(p, t, o.Smooth, o.Batch, o.Reduction));

    // The library's, in the order Names lists them.
    private static readonly IVisionLoss[] Library = [Iou, GIou, DIou, CIou, L1, SmoothL1, Focal, Dice];

    /// <summary>The library's losses' names.</summary>
    public static IReadOnlyList<string> Names { get; } = [.. Library.Select(l => l.Name)];

    /// <summary>The loss <paramref name="name"/> (case ignored): the first of <paramref name="own"/> of that name, else the library's.</summary>
    /// <exception cref="NotSupportedException">Neither has it: the message names both lists.</exception>
    public static IVisionLoss Of(string name, IReadOnlyList<IVisionLoss>? own = null)
    {
        ArgumentNullException.ThrowIfNull(name);
        if (own is not null)
        {
            foreach (var loss in own)
            {
                if (loss.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
                {
                    return loss;
                }
            }
        }

        foreach (var loss in Library)
        {
            if (loss.Name.Equals(name, StringComparison.OrdinalIgnoreCase))
            {
                return loss;
            }
        }

        throw new NotSupportedException($"The vision loss '{name}' is not registered (the library's: {string.Join(", ", Names)}; handed over: {HandedOver.Names(own, l => l.Name)}).");
    }

    /// <summary>The loss <paramref name="name"/> (see <see cref="Of"/>) of <paramref name="predicted"/> against <paramref name="target"/>.</summary>
    /// <exception cref="NotSupportedException">The name is not registered.</exception>
    public static Tensor Compute(string name, Tensor predicted, Tensor target, VisionLossOptions? options = null, IReadOnlyList<IVisionLoss>? own = null) =>
        Of(name, own).Compute(predicted, target, options ?? new());

    // A library loss as a function and what it scores.
    private sealed class Loss(string name, VisionLossTarget scores, Func<Tensor, Tensor, VisionLossOptions, Tensor> compute) : IVisionLoss
    {
        public string Name => name;

        public VisionLossTarget Target => scores;

        public Tensor Compute(Tensor predicted, Tensor target, VisionLossOptions options) => compute(predicted, target, options);

        public override string ToString() => name;
    }
}

