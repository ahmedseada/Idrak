// Copyright (c) 2026 Ahmed Seada
// Licensed under the Apache License, Version 2.0. See LICENSE in the repository root.

using System.Text;

namespace Idrak.Data.Pdf;

/// <summary>
/// The predefined CMaps whose codes are a character encoding's own (ISO 32000-2, table 116): how their bytes split into
/// codes and what character each code is, by the encoding the CMap is named for, read through the platform's own decoders.
/// Their CIDs, numbers in a character collection (Adobe-GB1, Adobe-CNS1, Adobe-Japan1, Adobe-Korea1), are not held: only
/// those of the plain Latin letters are known (the collections begin with them), for their widths; any other code takes the
/// font's default width, which is what the wide characters of these scripts have.
/// </summary>
internal static class PdfCharacterCMaps
{
    // How a CMap's bytes split: Unicode's two-byte units, or the lead bytes of a double-byte code page.
    private enum Split : byte
    {
        Units,       // two bytes a unit of UTF-16 (a pair of surrogates four)
        ShiftJis,    // one byte to 80 and A0 to DF, two from 81 to 9F and E0 to FC
        Wide,        // one byte to 80, two from 81 to FE
        Euc,         // one byte to 80, two from 8E and from A1 to FE
        Rows,        // two seven-bit bytes, a row and a cell
    }

    // Each CMap's name without its direction: how it splits, its code page (0: UTF-16) and the CID of its space, the first
    // of the Latin letters' (0: not known).
    private static (Split Split, int Page, int Latin)? Known(ReadOnlySpan<char> name) => name switch
    {
        "UniGB-UCS2" or "UniGB-UTF16" or "UniCNS-UCS2" or "UniCNS-UTF16" or "UniJIS-UCS2" or "UniJIS-UTF16" or "UniJIS2004-UTF16" or "UniKS-UCS2" or "UniKS-UTF16" => (Split.Units, 0, 1),
        "UniJIS-UCS2-HW" => (Split.Units, 0, 231),
        "GB-EUC" => (Split.Euc, 936, 1),
        "GBpc-EUC" => (Split.Wide, 936, 1),
        "GBK-EUC" or "GBKp-EUC" => (Split.Wide, 936, name.StartsWith("GBKp", StringComparison.Ordinal) ? 1 : 814),
        "GBK2K" => (Split.Wide, 54936, 1),
        "B5pc" or "ETenms-B5" or "HKscs-B5" => (Split.Wide, 950, 1),
        "ETen-B5" => (Split.Wide, 950, 13648),
        "83pv-RKSJ" or "90pv-RKSJ" or "90msp-RKSJ" => (Split.ShiftJis, 932, 1),
        "90ms-RKSJ" or "Add-RKSJ" or "Ext-RKSJ" => (Split.ShiftJis, 932, 231),
        "EUC" => (Split.Euc, 20932, 231),
        "" => (Split.Rows, 20932, 0),
        "KSC-EUC" or "KSCpc-EUC" => (Split.Wide, 949, name.StartsWith("KSCpc", StringComparison.Ordinal) ? 1 : 8094),
        "KSCms-UHC" => (Split.Wide, 949, 1),
        "KSCms-UHC-HW" => (Split.Wide, 949, 8094),
        "KSC-Johab" => (Split.Wide, 1361, 8094),
        _ => null,
    };

    /// <summary>The CMap <paramref name="name"/> ("90ms-RKSJ-H", "UniGB-UCS2-V", "H"), or null when it is not one of these.</summary>
    public static PdfCMap? Find(ReadOnlySpan<char> name)
    {
        bool vertical = name is "V" || name.EndsWith("-V", StringComparison.Ordinal);
        if (!vertical && name is not "H" && !name.EndsWith("-H", StringComparison.Ordinal))
        {
            return null;
        }

        if (Known(name.Length > 1 ? name[..^2] : "") is not (var split, var page, var latin))
        {
            return null;
        }

        var encoding = page == 0 ? Encoding.BigEndianUnicode
            : CodePagesEncodingProvider.Instance.GetEncoding(page, new EncoderReplacementFallback(""), new DecoderReplacementFallback(""));
        if (encoding is null)
        {
            return null;                                                       // the platform has no decoder of it
        }

        (int Length, uint Low, uint High)[] space = split switch
        {
            Split.Units => [(2, 0x0000, 0xD7FF), (2, 0xDC00, 0xFFFF), (4, 0xD800DC00, 0xDBFFDFFF)],
            Split.ShiftJis => [(1, 0x00, 0x80), (1, 0xA0, 0xDF), (2, 0x8140, 0x9FFC), (2, 0xE040, 0xFCFC), (1, 0xFD, 0xFF)],
            Split.Euc => [(1, 0x00, 0x80), (2, 0x8EA0, 0x8EDF), (2, 0xA1A1, 0xFEFE)],
            Split.Rows => [(2, 0x2121, 0x7E7E)],
            _ => [(1, 0x00, 0x80), (2, 0x8130, 0xFEFE), (1, 0xFF, 0xFF)],
        };
        return PdfCMap.Characters(space, encoding, rows: split == Split.Rows, latin, vertical);
    }
}
