// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Globalization;
using Idrak.Abstraction.Testing;
using Idrak.Imaging;
using Idrak.Imaging.Measures;

// How a page looks as a scan, told from its pixels ("look"): pages drawn here in several fonts and sizes, given known scan
// steps, are measured, and what is measured is the step that was drawn, within the limit stated for each effect.
internal abstract partial class Tests
{
    internal static readonly (string Name, Action<Device> Run)[] ScanLookMeasureGroup =
    [
        ("page look: every scan effect drawn alone, weak and strong, is measured as the setting that drew it, within the limit stated for it, on pages in Latin and Arabic faces at three resolutions; a page with none has none", ScanLookAlone),
        ("page look: effects drawn together (turned, blurred, grainy, faded, saved as JPEG; uneven light, a shadow, dust, folds) are still told apart, each within its limit", ScanLookTogether),
        ("page look: what cannot be told is unknown and says why: a blank page, thin strokes, a dark or a coloured page, a small image, a picture cut short; pale print is no uneven light, dust nor ink from the back", ScanLookUnknown),
        ("page look: other things are not taken for an effect: a picture, ornaments and sideways writing have no look; tinted fields, a pale letterhead, a stamp's pieces, a grain beside the letters alone, one hole are no marker, light, fading, dust, grain or holes", ScanLookNotTaken),
        ("page look: a photo of a page on a table: its light, its turn, how its lines run together and its ink are told, the table is no paper", ScanLookPhoto),
        ("page look: a page drawn by software, or with its writing painted over a picture, has no scan look; a scan with a stamp over it has", ScanLookPainted),
        ("page look: the steps it sets draw a page that measures the same; pixels follow the drawn page's resolution; a black and white page is drawn so", ScanLookSets),
        ("page look: the suite passes on it; its settings are read, their names refused when wrong; the same numbers on one thread and on many", ScanLookSuite),
    ];

    private static readonly string[] ScanLookLines =
    [
        "The new release of the storage library reads files in blocks", "and keeps the smallest type that holds each value in them", "Measurements on three machines show that the second pass", "is no longer needed and that the time to open a table fell",
        "Pages are asked for in the order they lie on the disk so", "a slow drive spends its time reading and not seeking them", "When the memory is full the page used longest ago is dropped", "first unless it is being written by another thread just then",
    ];

    private static readonly string[] ScanLookArabic =
    [
        "انتهى الفريق من تطوير النسخة الجديدة من برنامج إدارة الملفات", "وقد أظهرت القياسات أن زمن فتح الجداول الكبيرة انخفض كثيرا", "تقرأ الصفحات بالترتيب الذي كتبت به على القرص فلا يضيع الوقت", "وعند امتلاء الذاكرة تحذف الصفحة الأقدم استخداما قبل غيرها",
        "سنعمل في الشهر القادم على طبقة الشبكة وتجمع الرسائل الصغيرة", "المتجهة إلى المكان نفسه وترسل معا ثم نقيس النتيجة من جديد", "نرجو إرسال ملاحظاتكم قبل نهاية الأسبوع مع الأرقام التي ظهرت", "على أجهزتكم وحجم الملفات المستخدمة في الاختبار وشكرا لكم",
    ];

    // Pages of plain text, grey: a face, a size and a resolution each. Drawn once for all of the tests.
    private static readonly Lazy<(string Name, ImageData Image)[]> ScanLookPages = new(() =>
    {
        (string File, bool Arabic, float Size, float Dpi)[] pages = [("extension/source-sans-3.ttf", false, 11, 200), ("dejavu-sans-subset.ttf", false, 13, 150), ("arabic/cairo.ttf", true, 13, 200), ("arabic/amiri.ttf", true, 16, 300)];
        var made = new (string, ImageData)[pages.Length];
        Parallel.For(0, pages.Length, i =>
        {
            var (file, arabic, size, dpi) = pages[i];
            made[i] = ($"{Path.GetFileNameWithoutExtension(file)} {size} pt {dpi} dpi", ScanLookPage(FontFormats.Read(FontData(file)).Single(), arabic, size, dpi));
        });
        return made;
    });

    // Text over most of a page, a wide space in the middle of it.
    private static ImageData ScanLookPage(IFontFace face, bool arabic, float size, float dpi, int lines = 30)
    {
        byte[] file = PdfWrite(builder =>
        {
            var page = builder.AddPage(595, 842);
            for (int n = 0; n < lines; n++)
            {
                string text = (arabic ? ScanLookArabic : ScanLookLines)[n % 8];
                float baseline = 80 + n * size * 1.55f + (n >= lines / 2 ? 60 : 0);
                if (baseline > 780)
                {
                    break;
                }

                var glyphs = PdfShaped(face, text, arabic ? "Arab" : "Latn", arabic, 60, baseline, size);
                page.Glyphs(face, size, glyphs, text, DocumentTextMode.Fill, DocumentColour.Black);
            }
        });
        using var document = DocumentFormats.Open(file, "look");
        return document.DrawPage(0, new DocumentDrawOptions { Dpi = dpi, Colour = DocumentDrawColour.Grey }).Image;
    }

    private static MeasuredRows ScanLook(ImageData image, IReadOnlyDictionary<string, string>? settings = null) => PageMeasurer.Measure(PageMeasurer.Page(image), "look", settings);

    private static ImageData ScanLookDrawn(ImageData image, string steps, int seed = 5) => new ScanProfile("look", steps).Sample(seed).Apply(image);

    // The steps drawn on every page (or on those `pages` names), and that each column of `expected` is its value within its limit.
    private static void ScanLookCheck(string steps, (string Column, double Value, double Within)[] expected, int fewest = 4, bool colour = false)
    {
        var pages = ScanLookPages.Value;
        var rows = new MeasuredRows[pages.Length];
        Parallel.For(0, pages.Length, i =>
        {
            var image = pages[i].Image;
            if (colour)
            {
                byte[] grey = PillowImageOps.Bytes(image)[0];
                image = PillowImageOps.FromBytes([grey, (byte[])grey.Clone(), (byte[])grey.Clone()], image.Height, image.Width);
            }

            rows[i] = ScanLook(steps.Length == 0 ? image : ScanLookDrawn(image, steps, 5 + i));
        });
        foreach (var (column, value, within) in expected)
        {
            int known = 0;
            for (int i = 0; i < pages.Length; i++)
            {
                var found = rows[i].Value(0, column);
                if (found.IsUnknown)
                {
                    continue;
                }

                known++;
                Check(Math.Abs(found.Or(0.0) - value) <= within, $"{(steps.Length == 0 ? "no step" : steps)} on {pages[i].Name}: {column} is {found}, not within {within.ToString(CultureInfo.InvariantCulture)} of {value.ToString(CultureInfo.InvariantCulture)}");
            }

            Check(known >= fewest, $"{steps}: {column} is unknown on {pages.Length - known} of {pages.Length} pages: {string.Join(", ", rows.Select(r => r.Value(0, column).Why).Where(w => w is not null).Distinct())}");
        }
    }

    // What a page without any effect says of each: nothing there.
    private static readonly string[] ScanLookEffects =
        ["rotate", "noise", "fade", "light", "vignette", "shadow", "streak", "speckle", "fold", "wrinkle", "bleed", "highlight", "holes", "cutoff", "tear", "misregister"];

    private static void ScanLookAlone(Device device)
    {
        CpuOnly(device);
        ScanLookCheck("", [.. ScanLookEffects.Select(e => (e, 0.0, 0.0)), ("blur", 0, 0), ("jpeg", 0, 0)]);
        foreach (var (steps, column, value, within, fewest) in new (string, string, double, double, int)[]
        {
            ("rotate=0.3", "rotate", 0.3, 0.05, 4), ("rotate=-4", "rotate", -4, 0.05, 4), ("blur=0.7", "blur", 0.7, 0.12, 4), ("blur=1.5", "blur", 1.5, 0.35, 4), ("noise=2", "noise", 2, 0.2, 4), ("noise=8", "noise", 8, 0.4, 4),
            ("jpeg=35", "jpeg", 35, 1, 4), ("jpeg=75", "jpeg", 75, 1, 4), ("jpeg=92", "jpeg", 92, 1, 4), ("fade=0.3", "fade", 0.3, 0.06, 3), ("fade=0.75", "fade", 0.75, 0.06, 3), ("glyph-ink=0.5", "glyph-ink", 0.5, 0.12, 2),
            ("dropout=0.35", "dropout", 0.35, 0.16, 2), ("light=0.1", "light", 0.1, 0.03, 4), ("light=0.35", "light", 0.35, 0.09, 4), ("vignette=0.3", "vignette", 0.3, 0.05, 4), ("shadow=0.05", "shadow", 0.05, 0.02, 4),
            ("shadow=0.2", "shadow", 0.2, 0.02, 4), ("streak=5", "streak", 5, 3, 4), ("speckle=40", "speckle", 40, 14, 4), ("speckle=300", "speckle", 300, 50, 4), ("fold=1", "fold", 1, 0, 4), ("fold=2", "fold", 2, 0, 4),
            ("wrinkle=0.8", "wrinkle", 0.8, 0.35, 3), ("bleed=0.2", "bleed", 0.2, 0.1, 3), ("holes=3,fill=40", "holes", 3, 1, 4), ("cutoff=0.02,fill=40", "cutoff", 0.02, 0.012, 4), ("tear=0.03,fill=40", "tear", 0.03, 0.006, 4),
            ("cutoff=0.02,fill=40", "fill", 40, 1, 4),
        })
        {
            ScanLookCheck(steps, [(column, value, within)], fewest);
        }

        // Ink from the back shows where the front is blank: beside a column of text that leaves half of the page free.
        int told = 0;
        foreach (var (name, image) in ScanLookPages.Value)
        {
            byte[] column = (byte[])PillowImageOps.Bytes(image)[0].Clone();
            for (int y = 0; y < image.Height; y++)
            {
                column.AsSpan(y * image.Width + image.Width / 2, image.Width / 2).Fill(255);
            }

            var through = ScanLook(ScanLookDrawn(PillowImageOps.FromBytes([column], image.Height, image.Width), "bleed=0.25")).Value(0, "bleed");
            told += through.IsUnknown ? 0 : 1;
            Check(through.IsUnknown || Math.Abs(through.Or(0) - 0.25) <= 0.12, $"bleed=0.25 on {name}: {through}");
        }

        Check(told >= 2, $"bleed=0.25 is told on {told} of {ScanLookPages.Value.Length} pages");

        // Crumpled paper's own shades are not that.
        foreach (var (name, image) in ScanLookPages.Value)
        {
            Check(ScanLook(ScanLookDrawn(image, "wrinkle=0.9")).Value(0, "bleed").Or(0) == 0, $"crumpled paper, {name}: ink from the back");
        }

        // Specks as large as they were drawn; paper of a colour.
        ScanLookCheck("speckle=300,size=3", [("speck-size", 3, 1.2)]);
        ScanLookCheck("tint=1,color=e8dcc0", [("paper-red", 0xE8, 1), ("paper-green", 0xDC, 1), ("paper-blue", 0xC0, 1)], colour: true);
        ScanLookCheck("highlight=2", [("highlight", 2, 1)], colour: true);
        ScanLookCheck("misregister=2", [("misregister", 2, 1)], colour: true);
        Check(ScanLook(ScanLookPages.Value[0].Image).Value(0, "colours") == "grey" && ScanLook(ScanLookDrawn(ScanLookPages.Value[0].Image, "binarize=160")).Value(0, "colours") == "black-white", "grey and black and white");
    }

    private static void ScanLookTogether(Device device)
    {
        CpuOnly(device);
        ScanLookCheck("rotate=0.8,blur=0.7,noise=4,jpeg=70", [("rotate", 0.8, 0.05), ("blur", 0.7, 0.2), ("noise", 4, 0.7), ("jpeg", 70, 1), ("light", 0, 0), ("wrinkle", 0, 0), ("bleed", 0, 0), ("fold", 0, 0)]);
        ScanLookCheck("fade=0.4,blur=0.6,noise=3,jpeg=80", [("fade", 0.4, 0.1), ("blur", 0.6, 0.2), ("noise", 3, 0.6), ("jpeg", 80, 1)], fewest: 2);
        ScanLookCheck("light=0.25,shadow=0.08,speckle=120,rotate=-0.6,noise=3,jpeg=75", [("light", 0.25, 0.1), ("shadow", 0.08, 0.05), ("speckle", 120, 45), ("rotate", -0.6, 0.05), ("jpeg", 75, 1), ("fold", 0, 0)]);
        ScanLookCheck("fold=1,streak=3,noise=3,jpeg=80", [("fold", 1, 1), ("streak", 3, 3), ("noise", 3, 0.7), ("wrinkle", 0, 0)]);
    }

    private static ImageData ScanLookFilled(int width, int height, params byte[] colour) =>
        PillowImageOps.FromBytes([.. colour.Select(c => { var plane = new byte[width * height]; Array.Fill(plane, c); return plane; })], height, width);

    private static void ScanLookUnknown(Device device)
    {
        CpuOnly(device);
        var blank = ScanLook(ScanLookFilled(1240, 1754, 255));
        Check(blank.Count == 1 && blank.Value(0, "rotate").IsUnknown && blank.Value(0, "blur").IsUnknown && blank.Value(0, "fade").IsUnknown && blank.Value(0, "noise") == 0 && blank.Value(0, "speckle") == 0 && blank.Value(0, "fold") == 0, $"a blank page: {blank}");
        Check(blank.Value(0, "others") is { IsUnknown: true, Why: { } others } && others.Contains("tape", StringComparison.Ordinal) && others.Contains("pen", StringComparison.Ordinal), "the effects no pixel tells are unknown by name");
        Check(ScanLook(ScanLookFilled(1240, 1754, 40)).Why is { } dark && dark.Contains("light paper", StringComparison.Ordinal), "a dark page");
        Check(ScanLook(ScanLookFilled(1240, 1754, 30, 160, 165)).Why is { } cover && cover.Contains("coloured", StringComparison.Ordinal), "a coloured cover");
        Check(ScanLook(ScanLookFilled(40, 60, 255)).Why is { } small && small.Contains("small", StringComparison.Ordinal), "a small image");

        // An image cut short: the reader leaves what is missing at the middle grey.
        var page = ScanLookPages.Value[0].Image;
        byte[] cut = (byte[])PillowImageOps.Bytes(page)[0].Clone();
        Array.Fill(cut, (byte)128, cut.Length / 3, cut.Length - cut.Length / 3);
        Check(ScanLook(PillowImageOps.FromBytes([cut], page.Height, page.Width)).Why is { } missing && missing.Contains("missing", StringComparison.Ordinal), "a picture cut short");

        // Strokes about a pixel wide say nothing of wear.
        var thin = ScanLook(ScanLookPage(FontFormats.Read(FontData("arabic/amiri.ttf")).Single(), true, 10, 110));
        Check(thin.Value(0, "dropout").IsUnknown && thin.Value(0, "rotate") == 0, $"thin strokes: {thin}");

        // Large pale letters printed over the page (a watermark): not the light, crumpled paper, dust or ink from the back.
        byte[] marked = (byte[])PillowImageOps.Bytes(page)[0].Clone();
        for (int y = page.Height / 3; y < page.Height * 2 / 3; y++)
        {
            for (int x = page.Width / 5; x < page.Width * 4 / 5; x++)
            {
                marked[y * page.Width + x] = x / 60 % 2 == 0 && y / 200 % 3 != 1 ? (byte)Math.Min((int)marked[y * page.Width + x], 215) : marked[y * page.Width + x];
            }
        }

        var printed = ScanLook(PillowImageOps.FromBytes([marked], page.Height, page.Width));
        Check(printed.Value(0, "bleed").IsUnknown && printed.Value(0, "light") == 0 && printed.Value(0, "wrinkle").Or(0) == 0 && printed.Value(0, "speckle") == 0 && printed.Value(0, "fade") == 0 && printed.Value(0, "holes") == 0, $"a watermark: {printed}");
    }

    // A page's planes with something drawn on them: `at` gives a pixel's colour from its place and its colour.
    private static ImageData ScanLookOver(ImageData page, Func<int, int, (byte Red, byte Green, byte Blue), (byte Red, byte Green, byte Blue)> at)
    {
        var from = PillowImageOps.Bytes(page);
        byte[][] made = [new byte[from[0].Length], new byte[from[0].Length], new byte[from[0].Length]];
        for (int i = 0; i < from[0].Length; i++)
        {
            (made[0][i], made[1][i], made[2][i]) = at(i % page.Width, i / page.Width, (from[0][i], from[from.Length > 1 ? 1 : 0][i], from[from.Length > 1 ? 2 : 0][i]));
        }

        return PillowImageOps.FromBytes(made, page.Height, page.Width);
    }

    private static void ScanLookNotTaken(Device device)
    {
        CpuOnly(device);
        var page = ScanLookPages.Value[0].Image;
        int width = page.Width, height = page.Height;
        var white = ScanLookFilled(width, height, 255);

        // No paper: a landscape's slow shades, a page of ornaments. Paper whose lines run up the page.
        var picture = ScanLook(ScanLookOver(white, (x, y, _) => ((byte)(150 + 90 * Math.Sin(x / 190.0) * Math.Cos(y / 140.0)), (byte)(170 + 70 * Math.Sin(x / 90.0 + y / 160.0)), (byte)(190 + 60 * Math.Cos(y / 110.0)))));
        Check(picture.Count == 0 && picture.Why is { } shown && shown.Contains("picture", StringComparison.Ordinal), $"a picture: {picture.Why ?? picture.ToString()}");
        var ornaments = ScanLook(ScanLookOver(white, (x, y, c) => Math.Abs(x % 130 - 65) + Math.Abs(y % 130 - 65) < 26 && Math.Abs(x % 130 - 65) + Math.Abs(y % 130 - 65) > 12 ? ((byte)20, (byte)40, (byte)120) : c));
        Check(ornaments.Why == "a picture, not paper", $"ornaments: {ornaments.Why ?? ornaments.ToString()}");
        byte[] plane = PillowImageOps.Bytes(page)[0], turned = new byte[plane.Length];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                turned[(width - 1 - x) * height + y] = plane[y * width + x];
            }
        }

        var up = ScanLook(PillowImageOps.FromBytes([turned], width, height));
        Check(up.Why is { } way && way.Contains("up or down", StringComparison.Ordinal), $"sideways writing: {up.Why ?? up.ToString()}");

        // Rows of a table on a pale tint, a line round each: no marker's bands, no uneven light, no faded ink.
        var table = ScanLook(ScanLookOver(page, (x, y, c) => x < width / 10 || x > width * 6 / 10 || y < height / 4 || y > height * 3 / 4 ? c
            : (y - height / 4) % 170 < 3 || x < width / 10 + 3 || x > width * 6 / 10 - 3 ? ((byte)60, (byte)60, (byte)60) : ((byte)(c.Red * 0.80), (byte)(c.Green * 0.90), c.Blue)));
        Check(table.Value(0, "highlight") == 0 && table.Value(0, "light").Or(0) == 0 && table.Value(0, "vignette").Or(0) == 0 && table.Value(0, "wrinkle").Or(0) == 0 && table.Value(0, "bleed").Or(0) == 0, $"tinted fields: {table}");

        // The head and the foot of the page in a pale ink, the text between them black.
        var letterhead = ScanLook(ScanLookOver(page, (_, y, c) => y > height / 4 && y < height * 3 / 4 ? c : ((byte)(255 - (255 - c.Red) * 0.45), (byte)(255 - (255 - c.Green) * 0.45), (byte)(255 - (255 - c.Blue) * 0.45))));
        Check(letterhead.Value(0, "fade").Or(0) < 0.1 && letterhead.Value(0, "uneven").Or(0) == 0, $"a pale letterhead: {letterhead}");

        // A pattern of pale lines all over the page is print, not faded ink.
        var pattern = ScanLook(ScanLookOver(page, (x, y, c) => (x + y) % 37 < 3 ? ((byte)Math.Min((int)c.Red, 214), (byte)Math.Min((int)c.Green, 222), (byte)Math.Min((int)c.Blue, 226)) : c));
        Check(pattern.Count == 0 || (pattern.Value(0, "fade").Or(0) < 0.1 && pattern.Value(0, "bleed").Or(0) == 0 && pattern.Value(0, "wrinkle").Or(0) == 0), $"a patterned paper: {pattern}");

        // The broken ring of a stamp: many small pieces in one place; and specks all over the page beside it.
        bool Piece(int x, int y)
        {
            double off = Math.Sqrt((x - 900.0) * (x - 900) + (y - 1650.0) * (y - 1650)), around = Math.Atan2(y - 1650, x - 900);
            return ((off > 110 && off < 114) || (off > 80 && off < 84)) && ((int)((around + 4) * 40) & 3) == 0;
        }

        var bare = ScanLookPage(FontFormats.Read(FontData("extension/source-sans-3.ttf")).Single(), false, 11, 200, lines: 18);
        var stamp = ScanLook(ScanLookOver(bare, (x, y, c) => Piece(x, y) ? ((byte)120, (byte)125, (byte)140) : c));
        Check(stamp.Value(0, "speckle") is { IsUnknown: true, Why: { } together } && together.Contains("together", StringComparison.Ordinal), $"a stamp's pieces: {stamp.Value(0, "speckle")}");

        // A grain in the text's lines alone, as a JPEG leaves; one dark round mark in the margin.
        var random = new Random(3);
        var grain = ScanLook(ScanLookOver(bare, (_, y, c) => y < height / 3 && y > height / 4 ? ((byte)Math.Clamp(c.Red - random.Next(0, 26), 0, 255), (byte)Math.Clamp(c.Green - random.Next(0, 26), 0, 255), (byte)Math.Clamp(c.Blue - random.Next(0, 26), 0, 255)) : c));
        Check(grain.Value(0, "noise").Or(0) == 0, $"a grain in one place: {grain.Value(0, "noise")}");
        var hole = ScanLook(ScanLookOver(bare, (x, y, c) => (x - 60) * (x - 60) + (y - 1100) * (y - 1100) < 24 * 24 ? ((byte)30, (byte)30, (byte)30) : c));
        Check(hole.Value(0, "holes").Or(0) == 0, $"one round mark: {hole.Value(0, "holes")}");
    }

    private static void ScanLookPhoto(Device device)
    {
        CpuOnly(device);
        var page = ScanLookPages.Value[0].Image;
        var lit = ScanLookDrawn(ScanLookDrawn(page, "tint=1,color=b8bab6"), "light=0.4", 8);
        int width = page.Width * 9 / 8, height = page.Height * 9 / 8, left = page.Width / 16, top = page.Height / 16;
        var sheet = PillowImageOps.Bytes(lit);

        // The sheet on a table, its foot turned by a degree and a half more than its head.
        byte[] made = new byte[width * height];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                double u = x - left, v = y - top - (u - page.Width / 2.0) * Math.Tan(1.5 * Math.PI / 180) * (y - top) / page.Height;
                made[y * width + x] = u >= 0 && u < page.Width && v >= 0 && v < page.Height - 1 ? sheet[0][(int)v * page.Width + (int)u] : (byte)(82 + (x / 9 + y / 7) % 5);
            }
        }

        var photo = ScanLook(ScanLookDrawn(PillowImageOps.FromBytes([made], height, width), "noise=2.5,jpeg=80"));
        Check(photo.Count == 1 && photo.Value(0, "light").Or(0) is > 0.2 and < 0.6, $"the light: {photo.Why ?? photo.Value(0, "light").ToString()}");
        Check(Math.Abs(photo.Value(0, "rotate").Or(9) + 0.75) < 0.15 && photo.Value(0, "perspective").Or(0) is > 0.015 and < 0.06, $"its lines: {photo.Value(0, "rotate")}, {photo.Value(0, "perspective")}");
        Check(photo.Value(0, "fade").Or(0) < 0.2 && photo.Value(0, "paper-green").Or(0) is > 140 and < 215 && Math.Abs(photo.Value(0, "noise").Or(2.5) - 2.5) < 0.7, $"its paper and ink: {photo}");
        Check(photo.Value(0, "shadow").Or(0) == 0 && photo.Value(0, "highlight").Or(0) == 0 && photo.Value(0, "bleed").Or(0) == 0, $"the table is no shadow: {photo}");
    }

    private static void ScanLookPainted(Device device)
    {
        CpuOnly(device);
        var scan = ScanLookPages.Value[1].Image;
        var face = MeasuredBodyFont();
        using var document = DocumentFormats.Open(PdfWrite(builder =>
        {
            void Text(IDocumentPageBuilder page, int lines, float from)
            {
                for (int n = 0; n < lines; n++)
                {
                    page.Glyphs(face, 11, PdfShaped(face, ScanLookLines[n % 8], "Latn", false, 60, from + 17 * n, 11), ScanLookLines[n % 8], DocumentTextMode.Fill, DocumentColour.Black);
                }
            }

            Text(builder.AddPage(595, 842), 20, 100);
            {
                var page = builder.AddPage(595, 842);
                page.Image(ScanLookFilled(620, 877, 240), new DocumentBox(0, 0, 595, 842), DocumentImageEncoding.Flate);
                Text(page, 20, 100);
            }

            {
                var page = builder.AddPage(595, 842);
                page.Image(scan, new DocumentBox(0, 0, 595, 842), DocumentImageEncoding.Flate);
            }

            {
                var page = builder.AddPage(595, 842);
                page.Image(ScanLookDrawn(scan, "rotate=0.5"), new DocumentBox(0, 0, 595, 842), DocumentImageEncoding.Flate);
                Text(page, 1, 820);
            }
        }), "look");
        MeasuredRows Look(int page) => PageMeasurer.Measure(PageMeasurer.Page(document, page), "look");
        Check(Look(0) is { Count: 0, Why: null }, $"a page drawn by software: {Look(0)}");
        Check(Look(1) is { Count: 0, Why: null }, $"text painted over a picture: {Look(1)}");
        Check(Look(2) is { Count: 1 } plain && plain.Value(0, "rotate") == 0 && plain.Value(0, "colours") == "grey", $"a scan: {Look(2)}");
        Check(Look(3) is { Count: 1 } stamped && Math.Abs(stamped.Value(0, "rotate").Or(9) - 0.5) <= 0.05, $"a scan with a line over it: {Look(3)}");
    }

    private static PageLikeness ScanLookLike(MeasuredRows look, MeasuredRows? size, float pixelsPerPoint)
    {
        var like = new PageLikeness(new PageSample(1, size is null ? [KeyValuePair.Create("look", look)] : [KeyValuePair.Create("page", size), KeyValuePair.Create("look", look)]), new Random(3), pixelsPerPoint);
        PageMeasures.Get("look").Set(look, like);
        return like;
    }

    private static void ScanLookSets(Device device)
    {
        CpuOnly(device);
        var clean = ScanLookPages.Value[0].Image;
        var measured = ScanLook(ScanLookDrawn(clean, "fade=0.4,speckle=120,rotate=0.6,blur=0.7,noise=4,jpeg=70"));
        var like = ScanLookLike(measured, null, 200f / 72);
        var again = ScanLook(ScanLookDrawn(clean, string.Join(",", like.ScanSteps), 11));
        Check(like.Grey == true && like.ScanSteps.Select(s => s.Split('=')[0]).SequenceEqual(["fade", "speckle", "rotate", "blur", "noise", "jpeg"]), $"the steps: {string.Join(" | ", like.ScanSteps)}");
        foreach (var (column, within) in new[] { ("fade", 0.08), ("speckle", 40.0), ("rotate", 0.03), ("blur", 0.15), ("noise", 0.6), ("jpeg", 1.0) })
        {
            Check(Math.Abs(again.Value(0, column).Or(-9) - measured.Value(0, column).Or(9)) <= within, $"{column}: measured {measured.Value(0, column)}, drawn again {again.Value(0, column)}");
        }

        // A scan of 200 dpi drawn at 100: half the blur, specks of half the size, as many of them on the page.
        var size = new MeasuredRows(PageMeasures.Get("page").Columns);
        size.Add(1, [.. size.Columns.Select(c => c.Name == "dpi" ? (MeasuredValue)200.0 : MeasuredValue.None)]);
        var half = ScanLookLike(measured, size, 100f / 72).ScanSteps;
        double Number(IReadOnlyList<string> steps, string name) => double.Parse(steps.First(s => s.StartsWith(name + "=", StringComparison.Ordinal))[(name.Length + 1)..].Split(',')[0], CultureInfo.InvariantCulture);
        Check(Math.Abs(Number(half, "blur") - Number(like.ScanSteps, "blur") / 2) <= 0.01 && Math.Abs(Number(half, "speckle") - Number(like.ScanSteps, "speckle") * 4) <= 1 && Number(half, "rotate") == Number(like.ScanSteps, "rotate"), $"at half the resolution: {string.Join(" | ", half)}");

        // Black and white, tinted, cut off: each its own step; a page that has no look sets nothing.
        var fax = ScanLookLike(ScanLook(ScanLookDrawn(clean, "rotate=1,binarize=160")), null, 2);
        Check(fax.Grey == true && fax.ScanSteps.SequenceEqual(["rotate=1", "binarize"]), $"black and white: {string.Join(" | ", fax.ScanSteps)}");
        var edge = ScanLookLike(ScanLook(ScanLookDrawn(clean, "cutoff=0.02,fill=40")), null, 2).ScanSteps;
        Check(edge.Any(s => s.StartsWith("cutoff=", StringComparison.Ordinal) && s.EndsWith(",fill=40", StringComparison.Ordinal)), $"cut off: {string.Join(" | ", edge)}");
        Check(ScanLookLike(ScanLook(clean), null, 2).ScanSteps.Count == 0 && ScanLookLike(new MeasuredRows(PageMeasures.Get("look").Columns), null, 2) is { ScanSteps.Count: 0, Grey: null }, "a clean page and a page without a look set no step");
        foreach (string step in like.ScanSteps.Concat(half).Concat(fax.ScanSteps).Concat(edge))
        {
            _ = new ScanProfile("step", step);                                   // every step is one a scan profile takes
        }
    }

    private static void ScanLookSuite(Device device)
    {
        CpuOnly(device);
        var measure = PageMeasures.Get("look");
        Check(PageMeasures.Names.Contains("look") && PageMeasures.Origin("look") == Overrides.Library && measure.Reads == PageMeasureReads.Images, "the library's, on images alone");
        var small = PillowImageOps.Resize(ScanLookPages.Value[1].Image, 620, 877, ImageResampling.Box);
        Conformance.CheckPageMeasure(measure, [("clean", () => PageMeasurer.Page(small)), ("a scan", () => PageMeasurer.Page(ScanLookDrawn(small, "fade=0.3,speckle=100,rotate=0.5,noise=3,jpeg=80")))]).ThrowIfFailed();
        ThrowsNaming<ArgumentException>(() => ScanLook(small, new Dictionary<string, string> { ["blurr"] = "1" }), "a setting it does not take", "blurr", "least-blur");
        ThrowsNaming<ArgumentException>(() => ScanLook(small, new Dictionary<string, string> { ["turn"] = "90" }), "a turn too wide", "turn");

        // Settings: the least that counts, the widest turn looked for.
        var turned = ScanLookDrawn(ScanLookPages.Value[1].Image, "rotate=0.4,noise=3");
        var strict = ScanLook(turned, new Dictionary<string, string> { ["least-rotate"] = "0.5", ["least-noise"] = "5" });
        Check(strict.Value(0, "rotate") == 0 && strict.Value(0, "noise") == 0 && ScanLook(turned).Value(0, "noise").Or(0) > 2, $"under the least it is none: {strict}");
        Check(ScanLook(ScanLookDrawn(turned, "rotate=12"), new Dictionary<string, string> { ["turn"] = "20" }).Value(0, "rotate").Or(0) is > 12.3 and < 12.5, "a wide turn, when it is looked for");

        // Every step names a transform that is registered, and every column of an effect one that draws it.
        Check(measure.Sets.Where(s => s.StartsWith("--scan ", StringComparison.Ordinal)).All(s => ImageTransforms.Find(s[7..]) is not null), "what it sets is drawn");

        string one = string.Join("\n", ScanLookPages.Value.Select(p => ScanLook(p.Image).ToString()));
        int threads = ComputeResources.MaxCpuThreads;
        try
        {
            ComputeResources.MaxCpuThreads = 1;
            Check(string.Join("\n", ScanLookPages.Value.Select(p => ScanLook(p.Image).ToString())) == one, "the same numbers on one thread");
        }
        finally
        {
            ComputeResources.MaxCpuThreads = threads;
        }
    }
}
