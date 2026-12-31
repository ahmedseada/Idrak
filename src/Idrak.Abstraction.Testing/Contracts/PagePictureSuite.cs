// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using System.Text.Json.Nodes;
using Idrak.Abstraction.Data;

namespace Idrak.Abstraction.Testing;

/// <summary>
/// The checks of a source of a page's pictures (<see cref="IPagePicture"/>, registered in <see cref="PagePictures"/>) drawing
/// the pictures given in the fonts given, in several sizes:
/// <list type="bullet">
/// <item>it takes the picture (<see cref="IPagePicture.Check"/>) and draws one, grey or RGB, every value from 0 to 1;</item>
/// <item>its mask, where it gives one, has one channel of the picture's size, every value from 0 to 1, and something shows;</item>
/// <item>the same picture asked again in the same context has the same pixels.</item>
/// </list>
/// </summary>
/// <param name="pictures">The pictures asked for (each names the source).</param>
/// <param name="fonts">The page's fonts (the kit has none of its own).</param>
public sealed class PagePictureSuite(IReadOnlyList<ShapePicture> pictures, IReadOnlyList<IFontFace>? fonts = null) : ContractSuite<IPagePicture>
{
    /// <summary>The pictures asked for.</summary>
    public IReadOnlyList<ShapePicture> Pictures { get; } = pictures is { Count: > 0 } ? pictures : throw new ArgumentException("A source is checked on at least one picture.", nameof(pictures));

    /// <summary>The page's fonts.</summary>
    public IReadOnlyList<IFontFace> Fonts { get; } = fonts ?? [];

    /// <inheritdoc />
    public override string Name => "page-picture";

    /// <inheritdoc />
    public override IEnumerable<ContractCase> FixedCases()
    {
        for (int p = 0; p < Pictures.Count; p++)
        {
            yield return Case("wide", p, 300, 120, rightToLeft: false);
            yield return Case("tall, right to left", p, 90, 200, rightToLeft: true);
            yield return Case("a few pixels", p, 7, 5, rightToLeft: false);
        }
    }

    /// <inheritdoc />
    public override ContractCase RandomCase(Random random, bool large)
    {
        ArgumentNullException.ThrowIfNull(random);
        int most = large ? 900 : 240;
        return Case("a random size", random.Next(Pictures.Count), random.Next(4, most), random.Next(4, most), random.Next(2) == 1);
    }

    /// <inheritdoc />
    public override void Run(IPagePicture implementation, ContractCase @case, CaseChecks checks)
    {
        ArgumentNullException.ThrowIfNull(implementation);
        ArgumentNullException.ThrowIfNull(@case);
        ArgumentNullException.ThrowIfNull(checks);
        var data = @case.Data;
        var picture = Pictures[(int)data["picture"]!];
        var context = new PagePictureContext((int)data["width"]!, (int)data["height"]!) { Fonts = Fonts, RightToLeft = (bool)data["rtl"]! };
        implementation.Check(picture);
        if (implementation.Draw(picture, context) is not { } drawn)
        {
            checks.Check("a picture drawn", false, "none for a picture its Check took");
            return;
        }

        var (image, mask) = drawn;
        checks.Check("a picture drawn", image.Channels is 1 or 3, $"{image.Channels} channels");
        checks.Check("every value from 0 to 1", Array.TrueForAll(image.Pixels, v => v is >= 0 and <= 1) && (mask is null || Array.TrueForAll(mask.Pixels, v => v is >= 0 and <= 1)), "a value outside");
        checks.Check("a mask of the picture's size", mask is null || (mask.Channels, mask.Height, mask.Width) == (1, image.Height, image.Width),
            string.Create(CultureInfo.InvariantCulture, $"a picture of {image.Width} x {image.Height}, a mask of {mask?.Channels} x {mask?.Width} x {mask?.Height}"));
        checks.Check("something shows", mask is null || Array.Exists(mask.Pixels, v => v > 0) || context.Width < 16 || context.Height < 16, "a mask that is clear all over");
        var again = implementation.Draw(picture, context);
        checks.Check("the same picture asked again", again is not null && again.Image.Pixels.AsSpan().SequenceEqual(image.Pixels) && (again.Mask is null) == (mask is null)
            && (mask is null || again.Mask!.Pixels.AsSpan().SequenceEqual(mask.Pixels)), "other pixels");
    }

    /// <inheritdoc />
    protected override string Describe(IPagePicture implementation) => $"{implementation.Name} ({implementation.GetType().Name})";

    private static ContractCase Case(string label, int picture, int width, int height, bool rightToLeft) => new(
        string.Create(CultureInfo.InvariantCulture, $"{label}: picture {picture}, {width} x {height}"),
        new JsonObject { ["picture"] = picture, ["width"] = width, ["height"] = height, ["rtl"] = rightToLeft });
}
