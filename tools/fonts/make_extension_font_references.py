"""Makes the extension-lookup font fixtures of the "shaping:" tests: real fonts whose GSUB or GPOS has extension
lookups (GSUB type 7, GPOS type 9) of more than one subtable, each subtable unwrapped to its own.

    python -I tools/fonts/make_extension_font_references.py FOLDER

FOLDER holds Adobe's SourceSans3-Regular.ttf (github.com/adobe-fonts/source-sans, release, TTF/) with its LICENSE.md
as OFL-sourcesans.txt, and SIL's Harmattan-Regular.ttf (github.com/google/fonts, ofl/harmattan/) with its OFL.txt as
OFL-harmattan.txt. Writes under tests/Idrak.Tests/data/fonts/extension:
  source-sans-3.ttf, harmattan.ttf   the fonts as they are (the SIL Open Font License, OFL-*.txt beside them, allows
                                     them unmodified; Source Sans' license reserves its name for the unmodified font)
  shaping.json                       HarfBuzz's shaping of every line in its font (glyph, cluster, advances, offsets):
                                     the Latin lines in Source Sans 3 left to right, the Arabic lines in Harmattan
                                     right to left, the default cluster level
Source Sans 3's kerning is one extension lookup of 17 pair subtables; Harmattan's GPOS is extension lookups only, more
than a thousand of them with more than one subtable. Each font's counts are printed, and the script stops when a font
has no such lookup. Reruns give the same bytes. Needs uharfbuzz (pip).
"""

import json
import os
import shutil
import struct
import sys

import uharfbuzz as hb

LATIN = [
    "To: the Team, re: Your weekly newsletter (Vol. 7)",
    "We will review the report, AVAILABLE TODAY, and reply by Tuesday.",
    "Yearly totals: 1,250 units; Wave 2 starts in July.",
    "The office at 14 Park Avenue opens at 9:30 a.m.",
    "VAT, LTD, P.O. Box 77, Tokyo, Warsaw, Vienna, Yverdon.",
    "Thank you for your letter; we look forward to working together.",
    "AWAY, TAVERN, LATTE, FAVOUR, Typography, Wavy, Toyota",
    "Kerning pairs: AV AW AY Ta Te To Tr Tu Tw Ty Va Ve Vo Wa We Wo Ya Ye Yo LT LV LW LY P. F, r. y.",
]

ARABIC = [
    "مرحبا بكم في النشرة الأسبوعية لفريق التصميم",
    "نشكر جميع الزملاء على ملاحظاتهم حول التقرير الفني",
    "يعقد الاجتماع القادم يوم الخميس في الساعة العاشرة",
    "تتضمن الميزانية ألفا ومئتين وخمسين وحدة",
    "يرجى إرسال الاقتراحات قبل نهاية الشهر",
    "كَتَبَ الفَرِيقُ تَقْرِيرًا جَدِيدًا عَنِ المَشْرُوعِ",
    "سَيُرْسَلُ الدَّلِيلُ الجَدِيدُ إِلَى جَمِيعِ الأَعْضَاءِ",
    "لا إلى الأمام، لله، اللغة، لأن، للتقنية",
]

FONTS = [("SourceSans3-Regular.ttf", "source-sans-3.ttf", "sourcesans", LATIN, "Latn", "ltr", "en"),
         ("Harmattan-Regular.ttf", "harmattan.ttf", "harmattan", ARABIC, "Arab", "rtl", "ar")]


def extensions(path):
    """Per table, the extension lookups and how many of them have more than one subtable (and their later subtables)."""
    with open(path, "rb") as f:
        b = f.read()

    def u16(o):
        return struct.unpack_from(">H", b, o)[0]

    def u32(o):
        return struct.unpack_from(">I", b, o)[0]

    tables = {b[12 + 16 * i:16 + 16 * i].decode("latin-1"): u32(20 + 16 * i) for i in range(u16(4))}
    counts = {}
    for tag, extension in (("GSUB", 7), ("GPOS", 9)):
        if tag not in tables:
            continue
        t = tables[tag]
        lookups = t + u16(t + 8)
        found = several = later = 0
        for i in range(u16(lookups)):
            at = lookups + u16(lookups + 2 + 2 * i)
            if u16(at) == extension:
                found += 1
                subtables = u16(at + 4)
                if subtables > 1:
                    several += 1
                    later += subtables - 1
        counts[tag] = (found, several, later)
    return counts


def main():
    source = sys.argv[1]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "Idrak.Tests", "data", "fonts", "extension")
    os.makedirs(out, exist_ok=True)
    references = []
    for name, copy, family, lines, script, direction, language in FONTS:
        path = os.path.join(out, copy)
        shutil.copyfile(os.path.join(source, name), path)
        shutil.copyfile(os.path.join(source, f"OFL-{family}.txt"), os.path.join(out, f"OFL-{family}.txt"))
        counts = extensions(path)
        print(f"{copy}: " + "; ".join(f"{tag} {found} extension lookups, {several} of more than one subtable ({later} later subtables)"
                                      for tag, (found, several, later) in counts.items()))
        if not any(several for _, several, _ in counts.values()):
            sys.exit(f"{copy} has no extension lookup of more than one subtable")

        font = hb.Font(hb.Face(hb.Blob.from_file_path(path)))
        for line in lines:
            buf = hb.Buffer()
            buf.add_str(line)
            buf.direction = direction
            buf.script = script
            buf.language = language
            hb.shape(font, buf)
            glyphs = [[i.codepoint, i.cluster, p.x_advance, p.y_advance, p.x_offset, p.y_offset] for i, p in zip(buf.glyph_infos, buf.glyph_positions)]
            references.append({"font": "extension/" + copy, "text": line, "script": script, "direction": direction, "language": language, "glyphs": glyphs})

    with open(os.path.join(out, "shaping.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(references, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    print(f"{len(references)} shapings written (HarfBuzz {hb.version_string()})")


if __name__ == "__main__":
    main()
