// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Diagnostics;
using System.Globalization;
using Idrak.Abstraction.Data;
using Idrak.Imaging;

// The effects on the letters themselves (ink-weight, stretch, glyph-ink, glyph-jitter, dot-loss, char-loss) and the ink's
// parts they work on: letters, their dots and marks, words. In the "scans:" group.
internal abstract partial class Tests
{
    private const int InkPaper = 240, InkEdge = 200;

    // A page of blocks standing for letters: three lines of four words of three letters (20 x 30, each with a 6 x 6 dot over
    // it), the third line in a box of its own, a rule under the second, a line of small print (6 x 8, dots 2 x 2), and a
    // frame round all of it. Every block has a soft edge one pixel wide.
    private static (ImageData Image, List<(int X, int Y, int W, int H, int Dot)> Letters) InkPage()
    {
        const int w = 640, h = 420;
        var plane = new byte[w * h];
        Array.Fill(plane, (byte)InkPaper);
        void Block(int x, int y, int width, int height)
        {
            for (int r = y - 1; r <= y + height; r++)
            {
                for (int c = x - 1; c <= x + width; c++)
                {
                    bool inside = r >= y && r < y + height && c >= x && c < x + width;
                    plane[r * w + c] = (byte)Math.Min(plane[r * w + c], inside ? 0 : InkEdge);
                }
            }
        }

        void Box(int x, int y, int width, int height)
        {
            Block(x, y, width, 2);
            Block(x, y + height - 2, width, 2);
            Block(x, y, 2, height);
            Block(x + width - 2, y, 2, height);
        }

        var letters = new List<(int, int, int, int, int)>();
        for (int line = 0; line < 4; line++)
        {
            bool small = line == 3;
            int lw = small ? 6 : 20, lh = small ? 8 : 30, gap = small ? 4 : 12, space = small ? 12 : 40, dot = small ? 2 : 6, over = small ? 2 : 5;
            int y = 50 + line * 90, x = 60;
            for (int word = 0; word < 4; word++, x += space - gap)
            {
                for (int k = 0; k < 3; k++, x += lw + gap)
                {
                    Block(x, y, lw, lh);
                    Block(x + (lw - dot) / 2, y - over - dot, dot, dot);
                    letters.Add((x, y, lw, lh, y - over - dot));
                }
            }
        }

        Box(20, 15, 600, 390);
        Box(45, 212, 550, 60);
        Block(60, 185, 480, 3);
        return (new ImageData([plane], h, w, [.. Enumerable.Range(0, 256).Select(v => v / 255f)]), letters);
    }

    private static InkParts PartsOf(ImageData image)
    {
        var planes = PillowImageOps.Bytes(image);
        return InkParts.Find(planes.Length == 1 ? planes[0] : PillowImageOps.Grey(planes), image.Width, image.Height, 168);
    }

    internal static void InkPartsFound(Device device)
    {
        // Against a plain flood fill: the same pixels together, the same boxes, numbered by their first pixel.
        var random = new Random(5);
        foreach (var (w, h, share) in new[] { (1, 1, 1.0), (17, 1, 0.5), (1, 17, 0.5), (40, 37, 0.3), (64, 50, 0.45), (33, 80, 0.6), (50, 50, 0), (31, 9, 1) })
        {
            var grey = new byte[w * h];
            for (int i = 0; i < grey.Length; i++)
            {
                grey[i] = random.NextDouble() < share ? (byte)random.Next(100) : (byte)(100 + random.Next(156));
            }

            var labels = new int[w * h];
            Array.Fill(labels, -1);
            var boxes = new List<InkParts.Part>();
            for (int start = 0; start < grey.Length; start++)
            {
                if (grey[start] >= 100 || labels[start] >= 0)
                {
                    continue;
                }

                var stack = new Stack<int>([start]);
                labels[start] = boxes.Count;
                int left = w, top = h, end = 0, bottom = 0, ink = 0;
                while (stack.TryPop(out int i))
                {
                    int x = i % w, y = i / w;
                    (left, top, end, bottom, ink) = (Math.Min(left, x), Math.Min(top, y), Math.Max(end, x + 1), Math.Max(bottom, y + 1), ink + 1);
                    for (int ny = Math.Max(0, y - 1); ny <= Math.Min(h - 1, y + 1); ny++)
                    {
                        for (int nx = Math.Max(0, x - 1); nx <= Math.Min(w - 1, x + 1); nx++)
                        {
                            if (grey[ny * w + nx] < 100 && labels[ny * w + nx] < 0)
                            {
                                labels[ny * w + nx] = boxes.Count;
                                stack.Push(ny * w + nx);
                            }
                        }
                    }
                }

                boxes.Add(new InkParts.Part(left, top, end, bottom, ink));
            }

            var parts = InkParts.Find(grey, w, h, 100);
            var found = new int[w * h];
            Array.Fill(found, -1);
            foreach (var run in parts.Runs)
            {
                found.AsSpan(run.Row * w + run.First, run.End - run.First).Fill(run.Part);
            }

            Check(found.AsSpan().SequenceEqual(labels) && parts.Parts.SequenceEqual(boxes.ToArray()), $"{w} x {h} at {share}: {parts.Parts.Length} parts, a flood fill finds {boxes.Count}");
        }

        var (page, letters) = InkPage();
        var ofPage = PartsOf(page);
        Check(ofPage.LetterHeight == 30, $"the letters' height {ofPage.LetterHeight} (30)");
        int marks = 0, others = 0;
        for (int i = 0; i < ofPage.Parts.Length; i++)
        {
            var p = ofPage.Parts[i];
            if (letters.FindIndex(l => l.Dot == p.Top && p.Left >= l.X && p.End <= l.X + l.W) is >= 0 and int dot)
            {
                marks++;
                Check(ofPage.Owner[i] >= 0 && ofPage.Parts[ofPage.Owner[i]] is var l && l.Left == letters[dot].X && l.Top == letters[dot].Y, $"the dot at {p.Left}, {p.Top} is its letter's");
            }
            else
            {
                Check(ofPage.Owner[i] < 0, $"the part at {p.Left}, {p.Top} ({p.Width} x {p.Height}) is no letter's dot");
                bool letter = letters.Exists(l => l.X == p.Left && l.Y == p.Top);
                Check(ofPage.IsText(i) == letter, $"the part at {p.Left}, {p.Top} ({p.Width} x {p.Height}): {(letter ? "a letter" : "a frame, a box or a rule, not a letter")}");
                others += letter ? 0 : 1;
            }
        }

        Check(marks == letters.Count && others == 3, $"{marks} dots of {letters.Count}, {others} frames and rules");
        var (words, of) = ofPage.Words();
        Check(words.Length == 16 && of.Count(k => k >= 0) == 2 * letters.Count, $"{words.Length} words of 16, {of.Count(k => k >= 0)} letters and dots in them");

        // A small subtitle close under a large title is text of its own, not the title's marks: big letters 16 x 40, small
        // ones 6 x 9 right under them, closer than a mark may stand.
        var titled = Bytes8(1, 120, 400, (_, y, x) => (y is >= 20 and < 60 && x is >= 20 and < 380 && (x - 20) % 26 < 16) || (y is >= 72 and < 81 && x is >= 20 and < 380 && (x - 20) % 9 < 6) ? (byte)0 : (byte)InkPaper);
        var ofTitled = PartsOf(titled);
        Check(ofTitled.Parts.Length > 50 && ofTitled.Owner.ToArray().All(o => o < 0) && SamePixels(Scan(titled, "dot-loss=1"), titled), $"a subtitle's {ofTitled.Parts.Length} letters are not a title's dots");

        // Real pages in two scripts and six faces, some with narrow spaces between words, straight and turned: about as many
        // words as were written, and the dots of every i and j (Latin), of a third of the parts at least (Arabic). Reem Kufi
        // sets its words hardly further apart than its letters (4 to 6 pixels, letters 22 tall): some of them stay joined.
        foreach (var (content, name, font) in new[]
        {
            (EnglishLetter, "Latin", "dejavu-sans-subset.ttf"), (EnglishLetter, "Latin", "extension/source-sans-3.ttf"), (ArabicLetter, "Arabic", "dejavu-sans-subset.ttf"),
            (ArabicLetter, "Arabic", "arabic/amiri.ttf"), (ArabicLetter, "Arabic", "arabic/cairo.ttf"), (ArabicLetter, "Arabic", "arabic/reem-kufi.ttf"), (ArabicLetter, "Arabic", "extension/harmattan.ttf"),
        })
        {
            var drawn = PageLayouts.Get("letter").Render(content, TestPageStyle() with { Fonts = [FontFormats.Read(FontData(font)).First()], Rule = 0, Emblem = 0, Stamp = 0 }, 3);
            int written = drawn.Blocks.Where(b => b.Text.Length > 0).Sum(b => b.Text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Length);
            foreach (string turn in new[] { "rotate=0", "rotate=2", "rotate=-3" })
            {
                var parts = PartsOf(Scan(drawn.Image, turn));
                int count = parts.Words().Words.Length, dots = parts.Owner.ToArray().Count(o => o >= 0);
                Console.WriteLine($"    {name}, {font}, {turn}: {count} words found of {written}, {parts.Parts.Length} parts, {dots} of them dots and marks, letters {parts.LetterHeight} pixels tall, strokes {parts.Stroke}");
                int dotted = name == "Latin" ? drawn.Text.Count(c => c is 'i' or 'j') : parts.Parts.Length / 3;
                Check(count > written * (font.Contains("reem", StringComparison.Ordinal) ? 0.6 : 0.75) && count < written * 1.35 && dots >= dotted * 0.9, $"{name}, {font}, {turn}: {count} words found of {written}, {dots} dots of {dotted}");
            }
        }
    }

    internal static void InkWeight(Device device)
    {
        // Whole pixels: Pillow's minimum and maximum filters, byte for byte, at every size.
        var random = new Random(9);
        foreach (var (w, h) in new[] { (1, 1), (2, 5), (3, 2), (70, 50), (129, 31) })
        {
            var noise = Bytes8(3, h, w, (_, _, _) => (byte)random.Next(256));
            for (int k = 1; k <= 3; k++)
            {
                Check(SamePixels(Scan(noise, $"ink-weight={k},stroke=0"), Scan(noise, $"min_filter={2 * k + 1}")), $"{w} x {h}: ink-weight={k} is min_filter={2 * k + 1}");
                Check(SamePixels(Scan(noise, $"ink-weight=-{k},stroke=0"), Scan(noise, $"max_filter={2 * k + 1}")), $"{w} x {h}: ink-weight=-{k} is max_filter={2 * k + 1}");
            }
        }

        // Strokes 6 pixels wide: a pixel and a half more on each side is one full and one half dark.
        static ImageData Bars(int wide) => Bytes8(1, 60, 200, (_, _, x) => x % 40 >= 10 && x % 40 < 10 + wide ? (byte)0 : (byte)240);
        static double Ink(ImageData image) => Planes(image)[0].Sum(v => (240 - v) / 240.0) / (60 * 5);
        var heavier = Planes(Scan(Bars(6), "ink-weight=1.5"))[0];
        Check(heavier[9] == 0 && heavier[8] is >= 119 and <= 121 && heavier[7] == 240 && heavier[16] == 0 && heavier[17] is >= 119 and <= 121, $"ink-weight=1.5: {heavier[7]}, {heavier[8]}, {heavier[9]} beside the stroke");
        Check(SamePixels(Scan(Bars(6), "ink-weight=0"), Bars(6)), "ink-weight=0 changes nothing");

        // Thin strokes get less, and are never thinned past half; with stroke=0 the amount is as it is.
        double two = Ink(Scan(Bars(2), "ink-weight=1")), all = Ink(Scan(Bars(2), "ink-weight=1,stroke=0")), wide = Ink(Scan(Bars(8), "ink-weight=1"));
        Check(Math.Abs(two - 3) < 0.05 && Math.Abs(all - 4) < 0.05 && Math.Abs(wide - 10) < 0.05, $"ink-weight=1: strokes of 2 become {two:F2} (3), with stroke=0 {all:F2} (4), of 8 {wide:F2} (10)");
        foreach (int stroke in new[] { 1, 2, 3, 4, 6, 8, 12 })
        {
            double left = Ink(Scan(Bars(stroke), "ink-weight=-3"));
            Check(left >= stroke * 0.49 && left < stroke, $"ink-weight=-3: strokes of {stroke} keep {left:F2}");
        }

        // The width alone.
        var page = InkPage().Image;
        var narrow = Scan(page, "stretch=0.8");
        Check(narrow.Width == (int)(page.Width * 0.8 + 0.5) && narrow.Height == page.Height && SamePixels(narrow, PillowImageOps.Resize(page, narrow.Width, page.Height)), $"stretch=0.8: {narrow.Width} x {narrow.Height}");
        Check(SamePixels(Scan(page, "stretch=1"), page), "stretch=1 changes nothing");
    }

    internal static void InkLetters(Device device)
    {
        var (page, letters) = InkPage();
        var before = Planes(page)[0];
        int w = page.Width;
        byte At(byte[] plane, int x, int y) => plane[y * w + x];
        var parts = PartsOf(page);
        var text = new bool[before.Length];                                      // the letters' and dots' pixels, soft edges included
        foreach (var l in letters)
        {
            foreach (var (x, y, bw, bh) in new[] { (l.X, l.Y, l.W, l.H), (l.X + (l.W - (l.H == 30 ? 6 : 2)) / 2, l.Dot, l.H == 30 ? 6 : 2, l.H == 30 ? 6 : 2) })
            {
                for (int r = y - 1; r <= y + bh; r++)
                {
                    text.AsSpan(r * w + x - 1, bw + 2).Fill(true);
                }
            }
        }

        void OnlyText(byte[] after, string what)
        {
            for (int i = 0; i < before.Length; i++)
            {
                Check(text[i] ? after[i] >= before[i] : after[i] == before[i], $"{what}: pixel {i % w}, {i / w} was {before[i]}, is {after[i]}{(text[i] ? "" : " (not a letter's)")}");
            }
        }

        // Uneven letters: one strength a letter, its dot's too; the paper, the frames and the rule as they were.
        var uneven = Planes(Scan(page, "glyph-ink=0.8,seed=3"))[0];
        OnlyText(uneven, "glyph-ink");
        var strengths = new HashSet<int>();
        foreach (var l in letters)
        {
            byte ink = At(uneven, l.X, l.Y), edge = At(uneven, l.X - 1, l.Y);
            strengths.Add(ink);
            bool even = Enumerable.Range(0, l.H).All(r => Enumerable.Range(0, l.W).All(c => At(uneven, l.X + c, l.Y + r) == ink));
            Check(even && At(uneven, l.X + l.W / 2, l.Dot) == ink && ink <= 240 * 0.8 + 1, $"the letter at {l.X}, {l.Y}: {ink}, its dot {At(uneven, l.X + l.W / 2, l.Dot)}");
            Check(Math.Abs((InkPaper - edge) / 40.0 - (InkPaper - ink) / 240.0) < 0.03, $"its soft edge {edge} as strong as its ink {ink}");
        }

        Check(strengths.Count > letters.Count * 3 / 4, $"{strengths.Count} strengths over {letters.Count} letters");

        // Letters off their line: each moved whole with its dot and its soft edge, nothing left behind, by no more than asked.
        var moved = Scan(page, "glyph-jitter=3,stroke=0,seed=4");
        var after = PartsOf(moved);
        Check(after.Parts.Length == parts.Parts.Length && Planes(moved)[0].Count(v => v == InkEdge) == before.Count(v => v == InkEdge) && Planes(moved)[0].Count(v => v == 0) == before.Count(v => v == 0),
            $"glyph-jitter: {after.Parts.Length} parts of {parts.Parts.Length}, {Planes(moved)[0].Count(v => v == InkEdge)} edge pixels of {before.Count(v => v == InkEdge)}");
        var shifts = new HashSet<(int, int)>();
        foreach (var l in letters)
        {
            var at = after.Parts.ToArray().Select((p, i) => (p, i)).Single(p => p.p.Width == l.W && p.p.Height == l.H && Math.Abs(p.p.Left - l.X) <= 1 && Math.Abs(p.p.Top - l.Y) <= 3);
            var shift = (at.p.Left - l.X, at.p.Top - l.Y);
            shifts.Add(shift);
            var dot = after.Parts.ToArray().Where((_, i) => after.Owner[i] == at.i).Single();
            Check(dot.Top - l.Dot == shift.Item2 && dot.Left - (l.X + (l.W - dot.Width) / 2) == shift.Item1, $"the letter at {l.X}, {l.Y} moved {shift}, its dot with it");
        }

        Check(shifts.Count > 8, $"{shifts.Count} different moves");
        Check(SamePixels(Scan(page, "glyph-jitter=0"), page) && SamePixels(Scan(page, "glyph-ink=0"), page), "0 changes nothing");

        // Lost dots: with chance 1 every dot and nothing else; with less, about that share.
        var dotless = Planes(Scan(page, "dot-loss=1,seed=1"))[0];
        foreach (var l in letters)
        {
            Check(At(dotless, l.X + l.W / 2, l.Dot) == InkPaper && At(dotless, l.X, l.Y) == 0 && At(dotless, l.X + l.W / 2 - 1, l.Dot - 1) == InkPaper, $"the dot over {l.X}, {l.Y} gone, its letter kept");
        }

        Check(PartsOf(Scan(page, "dot-loss=1")).Parts.Length == parts.Parts.Length - letters.Count, "only the dots");
        OnlyText(dotless, "dot-loss");
        double lost = Enumerable.Range(0, 40).Average(s => parts.Parts.Length - PartsOf(Scan(page, $"dot-loss=0.3,seed={s}")).Parts.Length) / letters.Count;
        Check(lost is > 0.25 and < 0.35, $"dot-loss=0.3: {lost:P0} of the dots lost");
    }

    internal static void InkLosses(Device device)
    {
        var (page, letters) = InkPage();
        var before = Planes(page)[0];
        int w = page.Width;

        // Which words a result touched (by their letters' rows and columns), and that nothing outside them changed.
        int Hit(string step)
        {
            var after = Planes(Scan(page, step))[0];
            var hit = new HashSet<(int, int)>();
            for (int i = 0; i < before.Length; i++)
            {
                if (after[i] == before[i])
                {
                    continue;
                }

                Check(after[i] > before[i], $"{step}: only lighter");
                int x = i % w, y = i / w, at = letters.FindIndex(l => x >= l.X - 1 && x <= l.X + l.W && y >= l.Dot - 1 && y <= l.Y + l.H);
                Check(at >= 0, $"{step}: pixel {x}, {y} is no letter's and changed");
                hit.Add((at / 12, at / 3));
            }

            return hit.Count;
        }

        int most = 0, sum = 0;
        for (int seed = 0; seed < 60; seed++)
        {
            int hit = Hit($"char-loss=0.5,partial=0,seed={seed}");
            most = Math.Max(most, hit);
            sum += hit;
        }

        Check(most <= 8 && most >= 6 && sum / 60.0 is > 3 and < 5, $"char-loss=0.5: at most {most} of 16 words hit, {sum / 60.0:F1} on average (half of 8)");
        Check(Enumerable.Range(0, 20).All(s => Hit($"char-loss=0.01,partial=1,seed={s}") == 1), "partial=1: one word mostly lost");

        // Each kind alone. Erased: whole letters, no more than `keep` of a word (one letter of about four here), then cut.
        var erased = Planes(Scan(page, "char-loss=1,word=1,keep=1,partial=0,kind=erase,seed=2"))[0];
        Check(letters.Exists(l => Enumerable.Range(l.Y, l.H).All(r => Enumerable.Range(l.X, l.W).All(c => erased[r * w + c] == InkPaper))), "kind=erase, word=1, keep=1: letters gone whole");
        var dots = Planes(Scan(page, "char-loss=1,word=1,partial=0,kind=marks,seed=2"))[0];
        Check(letters.All(l => Enumerable.Range(l.Y, l.H).All(r => Enumerable.Range(l.X, l.W).All(c => dots[r * w + c] == 0))) && letters.Exists(l => dots[l.Dot * w + l.X + l.W / 2] == InkPaper),
            "kind=marks: dots gone, letters as they were");
        var faded = Planes(Scan(page, "char-loss=1,word=1,partial=0,kind=fade,seed=2"))[0];
        Check(faded.Zip(before).Where(p => p.First != p.Second && p.Second == 0).All(p => p.First is >= 130 and <= 193), "kind=fade: ink left at 20 to 45 %");
        double kept = 1;
        for (int seed = 0; seed < 40; seed++)
        {
            var plane = Planes(Scan(page, $"char-loss=1,word=1,keep=0.3,partial=0,seed={seed}"))[0];
            for (int k = 0; k < letters.Count; k += 3)
            {
                long full = 0, left = 0;
                foreach (var l in letters.GetRange(k, 3))
                {
                    for (int r = l.Y; r < l.Y + l.H; r++)
                    {
                        full += l.W;
                        left += plane.AsSpan(r * w + l.X, l.W).ToArray().Count(v => v < InkPaper);
                    }
                }

                kept = Math.Min(kept, (double)left / full);
            }
        }

        Check(kept > 0.25, $"char-loss=1, word=1, keep=0.3: the worst word keeps {kept:P0} of its strokes");
        Check(SamePixels(Scan(page, "char-loss=0"), page) && SamePixels(Scan(page, "dot-loss=0"), page), "0 changes nothing");

        // Out of range and unknown.
        foreach (string bad in new[]
        {
            "ink-weight=4", "ink-weight=1,stroke=99", "ink-weight=1,seed=3", "stretch=3", "stretch=1.1,resample=nope", "glyph-ink=1.5", "glyph-ink=0.5,seed=x", "glyph-jitter=9", "glyph-jitter=1,stroke=-1",
            "dot-loss=2", "char-loss=-1", "char-loss=0.5,kind=all", "char-loss=0.5,word=2", "char-loss=0.5,keep=-0.1", "char-loss=0.5,partial=x",
        })
        {
            Throws<ArgumentException>(() => ImageTransformPipeline.Parse(bad), bad);
        }
    }

    internal static void InkOnPages(Device device)
    {
        string[] effects = ["ink-weight=1", "ink-weight=-1", "glyph-ink=0.6", "glyph-jitter=2,stroke=0", "dot-loss=0.5", "char-loss=0.6,partial=0.5"];

        // Nothing to work on, or nothing but ink: no failure, the size kept.
        foreach (var odd in new[] { Bytes8(1, 1, 1, (_, _, _) => 0), Bytes8(3, 30, 40, (_, _, _) => 255), Bytes8(1, 30, 40, (_, _, _) => 0), Bytes8(3, 25, 20, (_, y, x) => x == 3 && y == 4 ? (byte)0 : (byte)255) })
        {
            foreach (string effect in effects)
            {
                var result = Scan(odd, effect);
                Check(result.Width == odd.Width && result.Height == odd.Height && result.Channels == odd.Channels, $"{effect} on {odd.Width} x {odd.Height}");
            }
        }

        foreach (var (content, name) in new[] { (EnglishLetter, "Latin"), (ArabicLetter, "Arabic") })
        {
            var page = PageLayouts.Get("letter").Render(content, TestPageStyle(), 3).Image;
            var before = Planes(page);
            int ink = before[0].Count(v => v < 100);
            var times = new List<string>();
            foreach (string effect in effects)
            {
                bool seeded = !effect.StartsWith("ink-weight", StringComparison.Ordinal);
                string step = seeded ? effect + ",seed=5" : effect;
                var once = Scan(page, step);
                var watch = Stopwatch.StartNew();
                var again = Scan(page, step);
                times.Add(string.Create(CultureInfo.InvariantCulture, $"{effect} {watch.Elapsed.TotalMilliseconds:F1} ms"));
                Check(SamePixels(once, again) && !SamePixels(once, page), $"{name}, {step}: the page changed, the same way twice");
                Check(!seeded || !SamePixels(once, Scan(page, effect + ",seed=6")), $"{name}, {effect}: another seed, another page");
                Check(once.Width == page.Width && once.Height == page.Height && Planes(page).Zip(before).All(p => p.First.SequenceEqual(p.Second)), $"{name}, {effect}: the size kept, the input as it was");
                int left = Planes(once)[0].Count(v => v < 200);
                Check(left > ink / 2, $"{name}, {effect}: {left} dark pixels of {ink}");
            }

            // By name in a look of one's own, as the other effects are.
            var look = new ScanProfile("machine", "ink-weight=-0.5..1@0.5,glyph-ink=0.2..0.6,glyph-jitter=0.5..2,dot-loss=0..0.2@0.5,char-loss=0..0.3@0.5,kind=cut,stretch=0.9..1.1@0.5", "a typewriter's page");
            Check(Enumerable.Range(0, 20).All(s => look.Sample(s) is var steps && ImageTransformPipeline.Parse(steps.ToString()).Equals(steps) && steps.Apply(page).Height == page.Height), $"{name}: {look.Sample(1)}");
            Console.WriteLine($"    {name}, {page.Width} x {page.Height}: {string.Join(", ", times)}");
        }
    }
}
