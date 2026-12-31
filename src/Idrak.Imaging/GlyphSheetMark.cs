// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Buffers.Binary;

namespace Idrak.Imaging;

/// <summary>
/// Where everything sits on a glyph sheet, in sheet units: the frame (the rectangle around the four corner marks) is
/// always <see cref="FrameWidth"/> units wide, so a unit is a millimetre on a sheet whose frame is 186 mm wide and scales
/// with a smaller one. x runs to the right and y down from the frame's top-left corner. The corner marks and the page
/// mark sit where every sheet has them; the rest is read from the page mark.
/// </summary>
public sealed record GlyphSheetLayout
{
    /// <summary>The frame's width, in units: every sheet's.</summary>
    public const float FrameWidth = 186f;

    /// <summary>A corner mark's side, in units: a square ring one unit thick around a square of three.</summary>
    public const float MarkSize = 7f;

    /// <summary>The bands above and below the grid that hold the corner marks, the page mark and the instructions, in units.</summary>
    public const float Band = 10f;

    /// <summary>A registration dot's diameter, in units: one at every corner of every cell.</summary>
    public const float DotSize = 0.9f;

    /// <summary>How far a cell's guides end from its sides, in units.</summary>
    public const float Inset = 1.2f;

    /// <summary>How many times as thick as a guide the baseline is where a joined form's stroke runs on (<see cref="JoinRuns"/>).</summary>
    public const float JoinThickness = 3f;

    /// <summary>The frame's height, in units.</summary>
    public required float FrameHeight { get; init; }

    /// <summary>The cells of a row.</summary>
    public required int Columns { get; init; }

    /// <summary>The rows of a page.</summary>
    public required int Rows { get; init; }

    /// <summary>A cell's width, in units.</summary>
    public required float CellWidth { get; init; }

    /// <summary>A cell's height, in units.</summary>
    public required float CellHeight { get; init; }

    /// <summary>The height of the strip at a cell's top that holds its printed label, in units.</summary>
    public required float LabelHeight { get; init; }

    /// <summary>The size the characters are written at: the em, in units.</summary>
    public required float Size { get; init; }

    /// <summary>The baseline, in units below the cell's top.</summary>
    public required float Baseline { get; init; }

    /// <summary>The x-height guide above the baseline, a share of the em.</summary>
    public required float XHeight { get; init; }

    /// <summary>The ascender guide above the baseline, a share of the em.</summary>
    public required float Ascender { get; init; }

    /// <summary>The descender guide below the baseline, a share of the em.</summary>
    public required float Descender { get; init; }

    /// <summary>How thick the printed guides are, in units.</summary>
    public required float GuideWidth { get; init; }

    /// <summary>The cells of a page.</summary>
    public int CellsPerPage => Columns * Rows;

    /// <summary>The grid's left edge, in units.</summary>
    public float GridLeft => (FrameWidth - Columns * CellWidth) / 2;

    /// <summary>The grid's top edge, in units.</summary>
    public float GridTop => Band + (FrameHeight - 2 * Band - Rows * CellHeight) / 2;

    /// <summary>The top-left corner of the cell at <paramref name="column"/> and <paramref name="row"/>, in units (one past the last gives the grid's far edges).</summary>
    public (float X, float Y) CellCorner(int column, int row) => (GridLeft + column * CellWidth, GridTop + row * CellHeight);

    /// <summary>The middle of corner mark <paramref name="corner"/> (0 top left, 1 top right, 2 bottom right, 3 bottom left), in units.</summary>
    public (float X, float Y) MarkCentre(int corner) => corner switch
    {
        0 => (MarkSize / 2, MarkSize / 2),
        1 => (FrameWidth - MarkSize / 2, MarkSize / 2),
        2 => (FrameWidth - MarkSize / 2, FrameHeight - MarkSize / 2),
        3 => (MarkSize / 2, FrameHeight - MarkSize / 2),
        _ => throw new ArgumentOutOfRangeException(nameof(corner), corner, "A sheet has four corner marks, 0 to 3."),
    };

    /// <summary>
    /// The thicker pieces of the baseline (<see cref="JoinThickness"/>) in the cell of <paramref name="item"/>, each from and
    /// to its place in units right of the cell's left edge: one at each side where the item's stroke runs on into a neighbour.
    /// </summary>
    public IReadOnlyList<(float From, float To)> JoinRuns(CharacterSetItem item)
    {
        ArgumentNullException.ThrowIfNull(item);
        float length = 0.2f * Size;
        return item.Joins.Count == 0 ? [] : [.. item.Joins.Select(side => side == "left" ? (Inset, Inset + length) : (CellWidth - Inset - length, CellWidth - Inset))];
    }

    /// <summary>
    /// The pieces of the thin baseline printed in the cell of <paramref name="item"/>, left to right, in units right of the
    /// cell's left edge: all of it but where a thicker piece or the item's carrier stands on it, clear of their round ends,
    /// so nothing is printed twice (two faint prints over each other would come out dark).
    /// </summary>
    public IReadOnlyList<(float From, float To)> BaselineRuns(CharacterSetItem item)
    {
        float ends = (1 + JoinThickness) / 2 * GuideWidth;
        var taken = JoinRuns(item).Select(run => (From: run.From - ends, To: run.To + ends)).ToList();
        foreach (var stroke in item.Carrier)
        {
            var points = stroke.Points.Span;
            for (int i = 2; i < points.Length; i += 2)
            {
                if (Math.Abs(points[i - 1]) <= stroke.Width && Math.Abs(points[i + 1]) <= stroke.Width)
                {
                    float half = (stroke.Width * Size + GuideWidth) / 2, middle = CellWidth / 2;
                    taken.Add((middle + Math.Min(points[i - 2], points[i]) * Size - half, middle + Math.Max(points[i - 2], points[i]) * Size + half));
                }
            }
        }

        taken.Sort();
        var runs = new List<(float From, float To)>();
        float at = Inset, end = CellWidth - Inset;
        foreach (var (from, to) in taken)
        {
            if (from > at)
            {
                runs.Add((at, Math.Min(from, end)));
            }

            at = Math.Max(at, to);
        }

        if (at < end)
        {
            runs.Add((at, end));
        }

        return runs;
    }
}

/// <summary>
/// The machine-readable mark at the top of a glyph sheet's page: what kind of sheet it is, which page of how many, where
/// everything sits (<see cref="Layout"/>), and which character sets it asks for, so filled pages are read in any order,
/// upside down, and without being told what is on them. It is a strip of <see cref="Columns"/> by <see cref="Rows"/> square
/// modules between the two top corner marks, black for 1, read column by column from the left, each from its top: 51 bytes
/// of data (the last two their CRC-16) followed by 24 bytes of a Reed-Solomon code, which mends up to 12 damaged bytes.
/// </summary>
public sealed record GlyphSheetMark
{
    /// <summary>The strip's modules across.</summary>
    public const int Columns = 120;

    /// <summary>The strip's modules down.</summary>
    public const int Rows = 5;

    /// <summary>A module's side, in sheet units.</summary>
    public const float ModuleSize = 1.4f;

    /// <summary>The most pages a sheet has.</summary>
    public const int MostPages = 255;

    /// <summary>The most character sets a mark names.</summary>
    public const int MostSets = 11;

    private const int Data = 51, Parity = 24, Version = 1;

    // How the numbers are kept: units and shares as whole numbers of these parts.
    private const float FrameParts = 20f, UnitParts = 100f, ShareParts = 200f;

    // Set count of a sheet whose sets have no numbers (or are too many): the reader is told them.
    private const byte Unnamed = 255;

    /// <summary>Where everything sits.</summary>
    public required GlyphSheetLayout Layout { get; init; }

    /// <summary>The page, from 1.</summary>
    public required int Page { get; init; }

    /// <summary>How many pages the sheet has.</summary>
    public required int Pages { get; init; }

    /// <summary>The character list's number (<see cref="CharacterList.Hash"/>).</summary>
    public required uint Hash { get; init; }

    /// <summary>The character sets' numbers (<see cref="CharacterSet.Code"/>) and how many times each character is written; null when they do not fit the mark (a set without a number, or too many).</summary>
    public IReadOnlyList<(int Code, int Times)>? Sets { get; init; }

    /// <summary>The middle of the module at <paramref name="column"/> and <paramref name="row"/>, in sheet units.</summary>
    public static (float X, float Y) ModuleCentre(int column, int row) =>
        (GlyphSheetLayout.FrameWidth / 2 + (column - (Columns - 1) / 2f) * ModuleSize, GlyphSheetLayout.MarkSize / 2 + (row - (Rows - 1) / 2f) * ModuleSize);

    /// <summary>The layout with every number as a mark keeps it (hundredths of a unit), so a sheet is drawn exactly as its mark says.</summary>
    public static GlyphSheetLayout Kept(GlyphSheetLayout layout)
    {
        ArgumentNullException.ThrowIfNull(layout);
        static float Part(float value, float parts) => MathF.Round(value * parts) / parts;
        return layout with
        {
            FrameHeight = Part(layout.FrameHeight, FrameParts), CellWidth = Part(layout.CellWidth, UnitParts), CellHeight = Part(layout.CellHeight, UnitParts),
            LabelHeight = Part(layout.LabelHeight, UnitParts), Size = Part(layout.Size, UnitParts), Baseline = Part(layout.Baseline, UnitParts),
            GuideWidth = Part(layout.GuideWidth, UnitParts), XHeight = Part(layout.XHeight, ShareParts), Ascender = Part(layout.Ascender, ShareParts), Descender = Part(layout.Descender, ShareParts),
        };
    }

    /// <summary>The mark's modules, column by column from the left, each from its top (<see cref="Columns"/> x <see cref="Rows"/>): true for black.</summary>
    /// <exception cref="ArgumentException">A page or a size that does not fit the mark.</exception>
    public bool[] Encode()
    {
        if (Page < 1 || Page > Pages || Pages > MostPages || Layout.Columns is < 1 or > 255 || Layout.Rows is < 1 or > 255)
        {
            throw new ArgumentException($"A sheet has 1 to {MostPages} pages of at most 255 x 255 cells, not page {Page} of {Pages} with {Layout.Columns} x {Layout.Rows}.");
        }

        Span<byte> code = stackalloc byte[Data + Parity];
        code.Clear();
        code[0] = Version;
        code[1] = (byte)Page;
        code[2] = (byte)Pages;
        Put(code[3..], Layout.FrameHeight, FrameParts, "frame height");
        code[5] = (byte)Layout.Columns;
        code[6] = (byte)Layout.Rows;
        Put(code[7..], Layout.CellWidth, UnitParts, "cell width");
        Put(code[9..], Layout.CellHeight, UnitParts, "cell height");
        Put(code[11..], Layout.LabelHeight, UnitParts, "label height");
        Put(code[13..], Layout.Size, UnitParts, "size");
        Put(code[15..], Layout.Baseline, UnitParts, "baseline");
        code[17] = Share(Layout.XHeight, "x-height");
        code[18] = Share(Layout.Ascender, "ascender");
        code[19] = Share(Layout.Descender, "descender");
        BinaryPrimitives.WriteUInt32BigEndian(code[20..], Hash);
        code[24] = MathF.Round(Layout.GuideWidth * UnitParts) is >= 0 and <= 255 and var thick ? (byte)thick
            : throw new ArgumentException($"The sheet's guides are {Layout.GuideWidth} units thick; a page mark keeps 0 to {255 / UnitParts}.");
        if (Sets is { Count: <= MostSets } sets && sets.All(s => s.Code is >= 1 and <= 255 && s.Times is >= 1 and <= 255))
        {
            code[25] = (byte)sets.Count;
            for (int i = 0; i < sets.Count; i++)
            {
                code[26 + 2 * i] = (byte)sets[i].Code;
                code[27 + 2 * i] = (byte)sets[i].Times;
            }
        }
        else
        {
            code[25] = Unnamed;
        }

        BinaryPrimitives.WriteUInt16BigEndian(code[(Data - 2)..], Crc(code[..(Data - 2)]));
        ReedSolomon.Encode(code, Parity);
        Whiten(code);
        var modules = new bool[Columns * Rows];
        for (int i = 0; i < modules.Length; i++)
        {
            modules[i] = (code[i / 8] >> (7 - i % 8) & 1) != 0;
        }

        return modules;
    }

    /// <summary>The mark <paramref name="modules"/> hold (as <see cref="Encode"/> gives them), damaged modules mended; null when they hold none.</summary>
    public static GlyphSheetMark? Decode(ReadOnlySpan<bool> modules)
    {
        if (modules.Length != Columns * Rows)
        {
            throw new ArgumentException($"A mark has {Columns} x {Rows} modules, not {modules.Length}.", nameof(modules));
        }

        Span<byte> code = stackalloc byte[Data + Parity];
        code.Clear();
        for (int i = 0; i < modules.Length; i++)
        {
            if (modules[i])
            {
                code[i / 8] |= (byte)(1 << (7 - i % 8));
            }
        }

        Whiten(code);
        if (!ReedSolomon.Mend(code, Parity) || BinaryPrimitives.ReadUInt16BigEndian(code[(Data - 2)..]) != Crc(code[..(Data - 2)]) || code[0] != Version)
        {
            return null;
        }

        List<(int, int)>? sets = null;
        if (code[25] <= MostSets)
        {
            sets = [];
            for (int i = 0; i < code[25]; i++)
            {
                sets.Add((code[26 + 2 * i], code[27 + 2 * i]));
            }
        }

        var layout = new GlyphSheetLayout
        {
            FrameHeight = Get(code[3..], FrameParts), Columns = code[5], Rows = code[6], CellWidth = Get(code[7..], UnitParts), CellHeight = Get(code[9..], UnitParts),
            LabelHeight = Get(code[11..], UnitParts), Size = Get(code[13..], UnitParts), Baseline = Get(code[15..], UnitParts),
            GuideWidth = code[24] / UnitParts, XHeight = code[17] / ShareParts, Ascender = code[18] / ShareParts, Descender = code[19] / ShareParts,
        };
        return layout.Columns == 0 || layout.Rows == 0 || layout.Size <= 0 || layout.CellWidth <= 0 || layout.CellHeight <= 0 || code[1] == 0 || code[1] > code[2]
            ? null
            : new GlyphSheetMark { Layout = layout, Page = code[1], Pages = code[2], Hash = BinaryPrimitives.ReadUInt32BigEndian(code[20..]), Sets = sets };
    }

    private static void Put(Span<byte> to, float value, float parts, string what)
    {
        float v = MathF.Round(value * parts);
        BinaryPrimitives.WriteUInt16BigEndian(to, v is >= 0 and <= ushort.MaxValue ? (ushort)v
            : throw new ArgumentException($"The sheet's {what} is {value} units; a page mark keeps 0 to {ushort.MaxValue / parts}."));
    }

    private static float Get(ReadOnlySpan<byte> from, float parts) => BinaryPrimitives.ReadUInt16BigEndian(from) / parts;

    private static byte Share(float value, string what) => MathF.Round(value * ShareParts) is >= 0 and <= 255 and var v ? (byte)v
        : throw new ArgumentException($"The sheet's {what} is {value} of the em; a page mark keeps 0 to {255 / ShareParts}.");

    // CRC-16/CCITT-FALSE.
    private static ushort Crc(ReadOnlySpan<byte> bytes)
    {
        int crc = 0xFFFF;
        foreach (byte b in bytes)
        {
            crc ^= b << 8;
            for (int k = 0; k < 8; k++)
            {
                crc = (crc & 0x8000) != 0 ? (crc << 1 ^ 0x1021) & 0xFFFF : crc << 1 & 0xFFFF;
            }
        }

        return (ushort)crc;
    }

    // A fixed pattern over the code (an 8-bit shift register), so runs of equal bytes do not leave the strip bare.
    private static void Whiten(Span<byte> code)
    {
        int state = 0xE1;
        for (int i = 0; i < code.Length; i++)
        {
            code[i] ^= (byte)state;
            for (int k = 0; k < 8; k++)
            {
                state = (state & 1) != 0 ? state >> 1 ^ 0xB8 : state >> 1;
            }
        }
    }
}

/// <summary>
/// A Reed-Solomon code over the field of 256 elements (the polynomial x^8 + x^4 + x^3 + x^2 + 1), its generator's roots
/// the first powers of the field's generator: n parity bytes after the data mend up to n / 2 damaged bytes anywhere.
/// </summary>
internal static class ReedSolomon
{
    private static readonly byte[] Exp = new byte[512];
    private static readonly byte[] Log = new byte[256];

    static ReedSolomon()
    {
        int x = 1;
        for (int i = 0; i < 255; i++)
        {
            Exp[i] = Exp[i + 255] = (byte)x;
            Log[x] = (byte)i;
            x <<= 1;
            x = x > 255 ? x ^ 0x11D : x;
        }

        Exp[510] = Exp[0];
        Exp[511] = Exp[1];
    }

    private static byte Times(byte a, byte b) => a == 0 || b == 0 ? (byte)0 : Exp[Log[a] + Log[b]];

    private static byte Over(byte a, byte b) => a == 0 ? (byte)0 : Exp[Log[a] + 255 - Log[b]];

    /// <summary>Writes the last <paramref name="parity"/> bytes of <paramref name="code"/> from the bytes before them.</summary>
    public static void Encode(Span<byte> code, int parity)
    {
        // The generator, its highest power first (its leading 1 left out), then the remainder by long division.
        var generator = new byte[parity];
        int degree = 0;
        Span<byte> grown = stackalloc byte[parity + 1];
        grown.Clear();
        grown[0] = 1;                                                          // low powers first while it grows
        for (int r = 0; r < parity; r++, degree++)
        {
            for (int i = degree + 1; i > 0; i--)
            {
                grown[i] = (byte)(grown[i - 1] ^ Times(grown[i], Exp[r]));
            }

            grown[0] = Times(grown[0], Exp[r]);
        }

        for (int i = 0; i < parity; i++)
        {
            generator[i] = grown[parity - 1 - i];
        }

        var rest = code[^parity..];
        rest.Clear();
        foreach (byte b in code[..^parity])
        {
            byte lead = (byte)(b ^ rest[0]);
            rest[1..].CopyTo(rest);
            rest[^1] = 0;
            for (int i = 0; i < parity; i++)
            {
                rest[i] ^= Times(generator[i], lead);
            }
        }
    }

    /// <summary>Mends the damaged bytes of <paramref name="code"/> in place; false when there are more than half its parity.</summary>
    public static bool Mend(Span<byte> code, int parity)
    {
        Span<byte> syndromes = stackalloc byte[parity];
        if (!Syndromes(code, syndromes))
        {
            return true;
        }

        // Berlekamp-Massey: the shortest recurrence the syndromes follow; its roots are the damaged places.
        Span<byte> locator = stackalloc byte[parity + 1], previous = stackalloc byte[parity + 1], kept = stackalloc byte[parity + 1];
        locator.Clear();
        previous.Clear();
        locator[0] = previous[0] = 1;
        int length = 0, shift = 1;
        byte last = 1;
        for (int r = 0; r < parity; r++)
        {
            byte gap = syndromes[r];
            for (int i = 1; i <= length; i++)
            {
                gap ^= Times(locator[i], syndromes[r - i]);
            }

            if (gap == 0)
            {
                shift++;
                continue;
            }

            byte factor = Over(gap, last);
            locator.CopyTo(kept);
            for (int i = 0; i + shift <= parity; i++)
            {
                locator[i + shift] ^= Times(factor, previous[i]);
            }

            if (2 * length <= r)
            {
                length = r + 1 - length;
                kept.CopyTo(previous);
                last = gap;
                shift = 1;
            }
            else
            {
                shift++;
            }
        }

        if (length > parity / 2)
        {
            return false;
        }

        // The evaluator, the syndromes times the locator below x^parity; then each root's place and value (Forney).
        Span<byte> evaluator = stackalloc byte[parity];
        for (int i = 0; i < parity; i++)
        {
            byte sum = 0;
            for (int j = 0; j <= Math.Min(i, length); j++)
            {
                sum ^= Times(locator[j], syndromes[i - j]);
            }

            evaluator[i] = sum;
        }

        int found = 0;
        for (int power = 0; power < code.Length; power++)
        {
            byte inverse = Exp[(255 - power) % 255];
            if (Value(locator[..(length + 1)], inverse) != 0)
            {
                continue;
            }

            // The locator's formal derivative at the root: its odd terms.
            byte slope = 0;
            for (int i = 1; i <= length; i += 2)
            {
                slope ^= Times(locator[i], Exp[(255 - power) * (i - 1) % 255]);
            }

            if (slope == 0)
            {
                return false;
            }

            code[code.Length - 1 - power] ^= Times(Exp[power], Over(Value(evaluator, inverse), slope));
            found++;
        }

        return found == length && !Syndromes(code, syndromes);
    }

    // The code's values at the generator's roots; false when all are 0 (nothing damaged).
    private static bool Syndromes(ReadOnlySpan<byte> code, Span<byte> syndromes)
    {
        bool any = false;
        for (int r = 0; r < syndromes.Length; r++)
        {
            byte sum = 0;
            foreach (byte b in code)
            {
                sum = (byte)(Times(sum, Exp[r]) ^ b);
            }

            syndromes[r] = sum;
            any |= sum != 0;
        }

        return any;
    }

    // A polynomial's value at x, its low powers first.
    private static byte Value(ReadOnlySpan<byte> polynomial, byte x)
    {
        byte sum = 0;
        for (int i = polynomial.Length - 1; i >= 0; i--)
        {
            sum = (byte)(Times(sum, x) ^ polynomial[i]);
        }

        return sum;
    }
}
