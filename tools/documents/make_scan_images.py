"""The scanned-image fixtures of the image codecs "ccitt", "jbig2" and "jpeg2000": small generic pictures (letters,
bars, gradients) in every form the three standards give them, and the pixels each must decode to.

    python tools/documents/make_scan_images.py                          (into tests/Idrak.Tests/data/scan-images)
    python tools/documents/make_scan_images.py -o test-output/scan-images

Fax data, JBIG2 and most JPEG 2000 files come from the small encoders beside this script (docfixtures/fax.py, jbig2.py,
jpeg2000.py), written from the standards, as no free encoder writes all their forms; the lossy JPEG 2000 files and the
progressions, layers and tiles of an everyday writer come from Pillow (OpenJPEG). The pixels are the ones encoded, and
every file is first read back by the reference decoders that know its form: pypdfium2 (PDFium's own JBIG2 and fax
decoders, OpenJPEG), PyMuPDF (jbig2dec, MuPDF's fax decoder, OpenJPEG) and Pillow (OpenJPEG, libtiff). A file no
reference reads as it should fails the run; which ones agreed is written beside each case ("read by"), and the forms a
reference is known not to read are named in the case with the reason. Lossy files are compared with Pillow's pixels.

manifest.json lists the cases (see its "about"); a picture is a grey PNG with a component's rows after another's, 8 bits a
sample (or 16 when the codec gives 16). Rerunning the script with the same versions writes the same bytes."""
import argparse
import io
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, HERE)

from docfixtures import fax, jbig2, jpeg2000  # noqa: E402
from docfixtures.png import png_bytes  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "tests", "Idrak.Tests", "data", "scan-images")

# ---------------------------------------------------------------- pictures

LETTERS = {
    "a": "..... ..... .###. ....# .#### #...# .####", "b": "#.... #.... ####. #...# #...# #...# ####.", "e": "..... ..... .###. #...# ##### #.... .###.",
    "l": ".##.. ..#.. ..#.. ..#.. ..#.. ..#.. .###.", "n": "..... ..... ####. #...# #...# #...# #...#", "o": "..... ..... .###. #...# #...# #...# .###.",
    "r": "..... ..... #.##. ##... #.... #.... #....", "s": "..... ..... .#### #.... .###. ....# ####.", "t": ".#... .#... ####. .#... .#... .#..# ..##.",
    "d": "....# ....# .#### #...# #...# #...# .####", "p": "..... ..... ####. #...# ####. #.... #....", "i": "..#.. ..... .##.. ..#.. ..#.. ..#.. .###.",
    "h": "#.... #.... #.##. ##..# #...# #...# #...#",
}


def letter(name, scale=2, cut=True):
    """A letter's bitmap, each dot `scale` pixels wide and high, its empty rows above cut off."""
    rows = [[int(c == "#") for c in row for _ in range(scale)] for row in LETTERS[name].split() for _ in range(scale)]
    while cut and not any(rows[0]):
        rows.pop(0)
    return rows


def lines(width, height, words, scale=2):
    """Words set in letters, a line each, over a rule, a frame and a slanted stroke."""
    page = jbig2.blank(width, height)
    for i, word in enumerate(words):
        for k, c in enumerate(word):
            if c != " ":
                jbig2.draw(page, letter(c, scale, cut=False), 8 + k * 6 * scale, 8 + i * 10 * scale, jbig2.OR)
    for x in range(4, width - 4):
        page[height - 9][x] = page[height - 8][x] = 1
    for y in range(height):
        page[y][width - 3] = 1
        x = width - 12 - y // 3
        if 0 <= x < width - 1:
            page[y][x] = page[y][x + 1] = 1
    return page


def dither(width, height):
    """A gradient in an ordered pattern: many short runs, few of which repeat."""
    order = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5]
    return [[int((x + y) * 16 // (width + height) > order[(y % 4) * 4 + x % 4]) for x in range(width)] for y in range(height)]


def gradient(width, height, bits, seed=0):
    """A smooth ramp with a hard-edged block, a fine pattern and a little grain, full range of `bits`."""
    most, state, rows = (1 << bits) - 1, 77 + seed, []
    for y in range(height):
        row = []
        for x in range(width):
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            v = [x / width, y / height, (x + y) / (width + height), 1 - x / width][seed % 4]
            v = v * 0.9 + (state >> 16 & 255) / 255 * 0.06
            if height // 3 <= y < height // 2 and width // 4 <= x < width // 2:
                v = [1.0, 0.0, 0.25, 0.9][seed % 4]
            if y >= height * 3 // 4 and x >= width * 2 // 3:
                v = (x + y + seed) % 2
            row.append(min(most, max(0, round(v * most))))
        rows.append(row)
    return rows


# ---------------------------------------------------------------- the reference decoders

def pdf_with(entries, data, shared=None):
    """A page that is one image, a point a pixel."""
    objects = [b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>"]
    w, h = entries["Width"], entries["Height"]
    objects.append(f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 {w} {h}]/Resources<</XObject<</Im 5 0 R>>>>/Contents 4 0 R>>".encode())

    def stream(head, body):
        return b"<<" + head + b"/Length " + str(len(body)).encode() + b">>stream\n" + body + b"\nendstream"
    objects.append(stream(b"", f"q {w} 0 0 {h} 0 0 cm /Im Do Q".encode()))
    head = "/Type/XObject/Subtype/Image" + "".join(f"/{k} {v}" for k, v in entries.items())
    objects.append(stream(head.encode(), data))
    if shared is not None:
        objects.append(stream(b"", shared))
    out, places = bytearray(b"%PDF-1.7\n"), []
    for i, o in enumerate(objects, 1):
        places.append(len(out))
        out += str(i).encode() + b" 0 obj\n" + o + b"\nendobj\n"
    at = len(out)
    out += b"xref\n0 " + str(len(objects) + 1).encode() + b"\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % p for p in places)
    return bytes(out) + b"trailer<</Size " + str(len(objects) + 1).encode() + b"/Root 1 0 R>>\nstartxref\n" + str(at).encode() + b"\n%%EOF\n"


def read_pdfium(pdf):
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw
    document = pdfium.PdfDocument(pdf)
    image = next(o for o in document[0].get_objects() if o.type == raw.FPDF_PAGEOBJ_IMAGE)
    return image.get_bitmap(render=False).to_numpy()


def read_mupdf(pdf):
    import numpy
    import pymupdf
    pymupdf.TOOLS.mupdf_display_errors(False)
    pixels = pymupdf.Pixmap(pymupdf.open(stream=pdf, filetype="pdf"), 5)
    return numpy.frombuffer(pixels.samples, numpy.uint8).reshape(pixels.h, pixels.stride)[:, :pixels.w * pixels.n].reshape(pixels.h, pixels.w, pixels.n)


def reads(name, read, rows, tell):
    """Whether a reference gives `rows` (0 to 255), told when it does not."""
    import numpy
    try:
        found = read()
    except Exception as e:
        tell(f"{name}: {type(e).__name__} {str(e)[:80]}")
        return False
    found = found.reshape(found.shape[0], found.shape[1], -1)
    if found.shape[2] > 1 and all((found[..., 0] == found[..., k]).all() for k in range(1, min(3, found.shape[2]))):
        found = found[..., :1]
    want = numpy.array(rows, numpy.uint8)
    want = want[..., None] if want.ndim == 2 else want
    if found.shape != want.shape:
        tell(f"{name}: {found.shape}, not {want.shape}")
        return False
    wrong = int((found != want).any(axis=2).sum())
    if wrong:
        tell(f"{name}: {wrong} of {want.shape[0] * want.shape[1]} pixels differ")
    return wrong == 0


class Fixtures:
    def __init__(self, folder):
        self.folder, self.cases, self.pictures, self.failed = folder, [], {}, []
        os.makedirs(folder, exist_ok=True)

    def write(self, name, data):
        with open(os.path.join(self.folder, name), "wb") as f:
            f.write(data)
        return name

    def picture(self, planes, bits):
        """The PNG of `planes` (rows of 0 to 255, or 65535), one after another; the same pixels are written once."""
        rows = [row for plane in planes for row in plane]
        pixels = b"".join(bytes(r) if bits == 8 else struct.pack(f">{len(r)}H", *r) for r in rows)
        key = (len(rows[0]), bits, pixels)
        if key not in self.pictures:
            self.pictures[key] = self.write(f"picture-{len(self.pictures):02}.png", png_bytes(len(rows[0]), len(rows), 1, bits, pixels))
        return self.pictures[key]

    def add(self, codec, name, extension, data, planes, sample_bits, read_by, note=None, **more):
        self.listed(codec, name, self.write(f"{name}.{extension}", data), data, planes, sample_bits, read_by, note, **more)

    def listed(self, codec, name, path, data, planes, sample_bits, read_by, note, **more):
        case = {"name": name, "codec": codec, "file": path, "width": len(planes[0][0]), "height": len(planes[0]), "components": len(planes), "bits": sample_bits,
                "pixels": self.picture(planes, 16 if sample_bits == 16 else 8), **{k: v for k, v in more.items() if v not in (None, {})}, "read by": read_by}
        if note:
            case["note"] = note
        if not read_by:
            self.failed.append(name)
        self.cases.append(case)
        print(f"  {name}: {len(data)} bytes, read by {', '.join(read_by) or 'NONE'}")

    def bilevel(self, codec, name, extension, data, rows, entries, black_is, beside=None, note=None, rule=None, **more):
        """A 1-bit case: `rows` 1 black. The samples are 1 for white unless `black_is` is 1."""
        width, height = len(rows[0]), len(rows)
        pixels = [[255 * (v if black_is else 1 - v) for v in row] for row in rows]
        pdf = pdf_with({"Width": width, "Height": height, "BitsPerComponent": 1, "ColorSpace": "/DeviceGray", **entries}, data, beside)
        told = []
        read_by = [n for n, r in (("pdfium", read_pdfium), ("mupdf", read_mupdf)) if reads(n, lambda r=r: r(pdf), pixels, told.append)]
        for t in told:
            print(f"    {name}: {t}")
        self.add(codec, name, extension, data, [pixels], 1, read_by + ([rule] if rule else []), note, **more)


# ---------------------------------------------------------------- JBIG2

def jbig2_cases(out):
    j = jbig2
    w, h = 163, 90
    page = lines(w, h, ["a letter to", "all the bed", "rails posted"])
    dots = dither(w, 61)

    def case(name, segments, rows, shared=None, info=None, number=0, note=None):
        """An embedded image: its page, its segments."""
        data = j.embedded([info or j.page_info(len(rows[0]), len(rows), number=number)] + segments)
        common = j.embedded(shared) if shared else None
        entries = {"Filter": "/JBIG2Decode", **({"DecodeParms": "<</JBIG2Globals 6 0 R>>"} if shared else {})}
        more = {"shared": out.write(f"{name}.globals", common)} if shared else {}
        out.bilevel("jbig2", name, "jb2data", data, rows, entries, 0, common, note, embedded=True, **more)

    # Generic regions: every template, with its own adaptive pixels and others, rows like the one above told once.
    others = {0: [(-6, -1), (4, -3), (-2, -5), (7, -2)], 1: [(-5, -3)], 2: [(5, -4)], 3: [(-7, -1)]}
    for t in range(4):
        case(f"generic-{t}", [j.generic_region(1, page, template=t)], page)
        case(f"generic-{t}-dots", [j.generic_region(1, dots, template=t)], dots)
        case(f"generic-{t}-adaptive", [j.generic_region(1, dots, template=t, adaptive=others[t])], dots)
        case(f"generic-{t}-typical", [j.generic_region(1, page, template=t, typical=True, adaptive=others[t])], page)
    case("generic-mmr", [j.generic_region(1, page, use_mmr=True)], page)
    case("generic-mmr-dots", [j.generic_region(1, dots, use_mmr=True, end=False)], dots)
    case("generic-kind-39", [j.generic_region(1, page, template=2, kind=39)], page)
    for mmr in (False, True):
        case("generic-unknown-length" + ("-mmr" if mmr else ""), [j.generic_region(1, page, use_mmr=mmr, unknown_length=True), j.generic_region(2, letter("b"), x=140, y=50)],
             with_drawn(page, [(letter("b"), 140, 50, j.OR)]))

    # Regions over one another, by every operator; a page black at first; a region past the page's edges.
    block = [[int((x // 5 + y // 4) % 2) for x in range(60)] for y in range(37)]
    for name, operator in (("or", j.OR), ("and", j.AND), ("xor", j.XOR), ("xnor", j.XNOR), ("replace", j.REPLACE)):
        case(f"combine-{name}", [j.generic_region(1, page), j.generic_region(2, block, x=31, y=22, operator=operator, template=1)],
             with_drawn(page, [(block, 31, 22, operator)]), info=j.page_info(w, h, override=True))
    case("page-black", [j.generic_region(1, block, x=9, y=11, operator=j.AND)], with_drawn(j.blank(w, h, 1), [(block, 9, 11, j.AND)]),
         info=j.page_info(w, h, default=1, operator=j.AND))
    case("region-past-the-edge", [j.generic_region(1, block, x=130, y=70)], with_drawn(j.blank(w, h), [(block, 130, 70, j.OR)]))

    # Pages in stripes, their height told at the end.
    top, bottom = page[:48], page[48:]
    case("stripes", [j.generic_region(1, top), j.end_of_stripe(2, 47), j.generic_region(3, bottom, y=48), j.end_of_stripe(4, h - 1)], page,
         info=j.page_info(w, h, stripe=48))
    case("stripes-height-unknown", [j.generic_region(1, top), j.end_of_stripe(2, 47), j.generic_region(3, bottom, y=48), j.end_of_stripe(4, h - 1)], page,
         info=j.page_info(w, None, stripe=48))

    # Refinements: of the page, of a region kept apart, both templates, other adaptive pixels, rows guessed.
    rough = [[v ^ int((x * 7 + y * 13) % 41 == 0) for x, v in enumerate(row)] for y, row in enumerate(page)]
    for t in (0, 1):
        for typical in (False, True):
            tail = "-typical" if typical else ""
            case(f"refine-page-{t}{tail}", [j.generic_region(1, rough), j.refinement_region(2, page, rough, template=t, typical=typical, operator=j.REPLACE)], page,
                 info=j.page_info(w, h, override=True))
            case(f"refine-region-{t}{tail}", [j.generic_region(1, rough, kind=36), j.refinement_region(2, page, rough, template=t, typical=typical, refers=[1])], page)
    case("refine-adaptive", [j.generic_region(1, rough, kind=36), j.refinement_region(2, page, rough, adaptive=[(-3, -2), (4, 3)], refers=[1], kind=43)], page)
    # A part of the page, white around it (the references read the page's own pixels past the part, the standard none).
    word = with_drawn(j.blank(w, h), [(letter(c), 46 + 12 * k, 34, j.OR) for k, c in enumerate("table")])
    part = j.crop(word, 40, 28, 74, 30)
    rough_part = [[v ^ int(2 < x < 70 and 2 < y < 27 and (x * 7 + y * 13) % 41 == 0) for x, v in enumerate(row)] for y, row in enumerate(part)]
    case("refine-part-of-page", [j.generic_region(1, rough_part, x=40, y=28), j.refinement_region(2, part, rough_part, x=40, y=28, template=1, operator=j.REPLACE)],
         word, info=j.page_info(w, h, override=True))

    symbols_and_text(out, case, w, h)
    halftones(case, w, h)

    # Files of their own, and what holds them together.
    for name, sequential, pages in (("file-sequential", True, 1), ("file-random-access", False, 1), ("file-pages-unknown", True, None)):
        segments = [j.page_info(w, h, number=0), j.generic_region(1, page, template=3), j.Segment(2, 49, b""), j.Segment(3, 51, b"", page=0)]
        file = j.standalone(segments, sequential, pages)
        read_by = file_read_by(j.embedded(segments[:2]), page)
        out.add("jbig2", name, "jb2", file, [[[255 * (1 - v) for v in row] for row in page]], 1, read_by, "read by the references as the embedded segments it holds")
    two = [j.page_info(w, h, number=0), j.generic_region(1, page), j.Segment(2, 49, b""), j.page_info(w, 61, number=3, page=2),
           j.generic_region(4, dots), j.Segment(5, 49, b"", page=2), j.Segment(6, 51, b"", page=0)]
    two[4].page = 2
    out.add("jbig2", "file-two-pages", "jb2", j.standalone(two, True, 2), [[[255 * (1 - v) for v in row] for row in page]], 1,
            file_read_by(j.embedded(two[:2]), page), "its first page")
    case("other-segments", [j.Segment(1, 52, struct.pack(">I", 1) + b"\0\0\0\1"), j.Segment(2, 62, struct.pack(">I", 0x20000000) + b"Idrak\0fixture\0\0"),
                            j.generic_region(3, page)], page)


def file_read_by(segments, rows):
    pixels = [[255 * (1 - v) for v in row] for row in rows]
    pdf = pdf_with({"Width": len(rows[0]), "Height": len(rows), "BitsPerComponent": 1, "ColorSpace": "/DeviceGray", "Filter": "/JBIG2Decode"}, segments)
    return [n for n, r in (("pdfium", read_pdfium), ("mupdf", read_mupdf)) if reads(n, lambda r=r: r(pdf), pixels, lambda t: print("   ", t))]


def with_drawn(page, parts):
    page = [list(row) for row in page]
    for bitmap, x, y, operator in parts:
        jbig2.draw(page, bitmap, x, y, operator)
    return page


WORDS = ["a letter to", "all the bed", "rails posted"]


def set_text(names, symbols, corner=jbig2.TOP_LEFT, transposed=False, step=12, line=22, strips=1):
    """The words' letters as instances: a line a strip (its letters' offsets differing when strips are higher)."""
    instances = []
    for i, word in enumerate(WORDS):
        for k, c in enumerate(word):
            if c == " " or c not in names:
                continue
            glyph = symbols[names.index(c)]
            s, t = 9 + k * step, 24 + i * line
            if corner in (jbig2.TOP_LEFT, jbig2.TOP_RIGHT) and not transposed:
                t -= len(glyph) - 1  # on the line
            instances.append(jbig2.Instance(names.index(c), s + (len(glyph[0]) - 1 if corner in (jbig2.TOP_RIGHT, jbig2.BOTTOM_RIGHT) and not transposed else 0),
                                            t + (k % 3 if strips > 1 else 0)))
    return sorted(instances, key=lambda n: (n.t // strips, n.s))


def symbols_and_text(out, case, w, h):
    j = jbig2
    names = sorted({c for word in WORDS for c in word if c != " "} - set("p"), key=lambda c: (len(letter(c)), c))
    glyphs = [letter(c) for c in names]
    for t in range(4):
        dictionary, symbols, _ = j.symbol_dictionary(1, glyphs, template=t, adaptive={0: [(2, -1), (-4, -1), (1, -3), (-3, -2)], 1: None, 2: [(-3, -2)], 3: None}[t])
        region, bitmap = j.text_region(2, symbols, set_text(names, symbols), w, h, refers=[1])
        case(f"text-template-{t}", [dictionary, region], bitmap)
    dictionary, symbols, _ = j.symbol_dictionary(1, glyphs)
    for corner, name in ((j.BOTTOM_LEFT, "bottom-left"), (j.TOP_LEFT, "top-left"), (j.BOTTOM_RIGHT, "bottom-right"), (j.TOP_RIGHT, "top-right")):
        for transposed in (False, True):
            instances = set_text(names, symbols, corner, transposed)
            size = (h, w) if transposed else (w, h)
            region, bitmap = j.text_region(2, symbols, instances, *size, refers=[1], corner=corner, transposed=transposed)
            case(f"text-{name}{'-transposed' if transposed else ''}", [dictionary, region], bitmap)
    for strips in (2, 4, 8):
        region, bitmap = j.text_region(2, symbols, set_text(names, symbols, strips=strips), w, h, refers=[1], strips=strips, offset=-3 if strips == 4 else 5)
        case(f"text-strips-{strips}", [dictionary, region], bitmap)
    for name, operator, default in (("and", j.AND, 1), ("xor", j.XOR, 0), ("xnor", j.XNOR, 0), ("or-black", j.OR, 1)):
        region, bitmap = j.text_region(2, symbols, set_text(names, symbols, step=7), w, h, refers=[1], operator=operator, default=default)
        case(f"text-{name}", [dictionary, region], bitmap)
    # The page's own dictionary beside the shared one, both kept once beside the images that use them.
    first, second = glyphs[:5], glyphs[5:]
    d1, s1, _ = j.symbol_dictionary(1, first)
    d2, s2, _ = j.symbol_dictionary(2, second)
    region, bitmap = j.text_region(4, s1 + s2, set_text(names, glyphs), w, h, refers=[1, 2])
    case("text-shared-dictionaries", [region], bitmap, shared=[d1, d2], number=3)
    # A dictionary that takes another's symbols, adds its own and gives some of both on, from the contexts the first kept.
    d1, s1, contexts = j.symbol_dictionary(1, first, retain=True)
    d2, s2, _ = j.symbol_dictionary(2, second, imported=s1, refers=[1], contexts=contexts, exported=[i for i in range(len(glyphs)) if i != 1])
    kept = [n for i, n in enumerate(names) if i != 1]
    region, bitmap = j.text_region(3, s2, [i for i in set_text(kept, s2)], w, h, refers=[2])
    case("text-imported-symbols", [d1, d2, region], bitmap)

    # Symbols made of others: refined, or several together; both refinement templates.
    bold = [[a | b for a, b in zip(row, [0] + row)] for row in letter("o")]
    pair = j.blank(24, 14)
    j.draw(pair, letter("b"), 0, 0, j.OR)
    j.draw(pair, letter("l"), 12, 0, j.OR)
    for huffman in (False, True):
        kind = "-huffman" if huffman else ""
        for t in (0, 1):
            # (The first dictionary is arithmetic in both: PDFium refines a symbol of a Huffman one with the pixels of the next beside it.)
            base, s1, _ = j.symbol_dictionary(1, glyphs)
            new = [bold, pair]
            made = {0: ("refined", names.index("o"), 0, 0),
                    1: ("text", [j.Instance(names.index("b"), 0, 0), j.Instance(names.index("l"), 12, 0, (letter("l"), 0, 0) if t else None)])}
            more, s2, _ = j.symbol_dictionary(2, new, imported=s1, refers=[1], made=made, huffman=huffman, refining_template=t)
            instances = set_text(names, s1) + [j.Instance(len(names), 100, 76), j.Instance(len(names) + 1, 125, 74)]
            region, bitmap = j.text_region(3, s2, sorted(instances, key=lambda n: (n.t, n.s)), w, h, refers=[2], huffman=huffman, tables={"DT": 13, "FS": 7, "DS": 9})
            case(f"symbols-of-symbols{kind}-{t}", [base, more, region], bitmap)
            # Instances refined where they stand.
            region, bitmap = j.text_region(2, s1, refined(names, s1), w, h, refers=[1], refines=True, template=t, huffman=huffman,
                                           tables={"RDW": 15, "RDX": 15}, adaptive=[(-2, -2), (3, 1)] if t == 0 else None)
            case(f"text-refined{kind}-{t}", [base, region], bitmap)

    # Huffman coding: every standard table, a class of symbols as Group 4 or as plain bits, codes of several lengths.
    for name, tables, dictionary_tables, mmr in (("plain", {}, {}, False), ("mmr", {"FS": 7, "DS": 9, "DT": 12}, {"DH": 5, "DW": 3}, True),
                                                 ("tables", {"FS": 6, "DS": 10, "DT": 13}, {"DH": 5}, True)):
        dictionary, s, _ = j.symbol_dictionary(1, glyphs, huffman=True, tables=dictionary_tables, mmr_classes=mmr)
        lengths = [3 if i < 6 else 4 if i < 8 else 5 for i in range(len(s))]
        region, bitmap = j.text_region(2, s, set_text(names, s, strips=4), w, h, refers=[1], huffman=True, tables=tables, strips=4,
                                       lengths=lengths if name != "plain" else None)
        case(f"text-huffman-{name}", [dictionary, region], bitmap)
    # Tables of the file's own.
    t1, own1 = j.table_segment(1, [(-20, 3, 3), (-12, 2, 5), (20, 3, 6)], 4, 5, oob=3)
    t2, own2 = j.table_segment(2, [(0, 2, 2), (4, 2, 4), (20, 2, 6)], 0, 3, prefix_bits=3, range_bits=5)
    t3, own3 = j.table_segment(3, [(-40, 1, 6), (24, 2, 8)], 3, 3)
    dictionary, s, _ = j.symbol_dictionary(4, glyphs, huffman=True, refers=[2, 1], custom={"DH": own2, "DW": own1})
    region, bitmap = j.text_region(5, s, set_text(names, s), w, h, refers=[4, 3, 1], huffman=True, custom={"FS": own3, "DS": own1})
    case("text-huffman-own-tables", [t1, t2, t3, dictionary, region], bitmap)
    # Many symbols: codes in runs, some symbols without one.
    many = glyphs + [[[int((i >> k % 6) & 1 or k == 0) for k in range(12)] for _ in range(14)] for i in range(40)]
    dictionary, s, _ = j.symbol_dictionary(1, many, huffman=True)
    order = sorted(range(len(many)), key=lambda i: (len(many[i]), i))
    place = {old: new for new, old in enumerate(order)}
    instances = [j.Instance(place[i.symbol], i.s, i.t) for i in set_text(names, glyphs)] + [j.Instance(place[len(glyphs) + k], 10 + 15 * k, 75) for k in range(6)]
    used = {i.symbol for i in instances}
    region, bitmap = j.text_region(2, s, sorted(instances, key=lambda n: (n.t, n.s)), w, h, refers=[1], huffman=True, lengths=[5 if i in used else 0 for i in range(len(s))])
    case("text-huffman-many-symbols", [dictionary, region], bitmap)


def refined(names, symbols):
    """The words with every third letter refined: a dot more, moved a pixel, or a column wider."""
    instances = set_text(names, symbols)
    for k, i in enumerate(instances):
        glyph = symbols[i.symbol]
        if k % 3 == 0:
            better = [list(row) for row in glyph]
            better[k % len(better)][k % len(better[0])] ^= 1
            i.refined = (better, 0, 0)
        elif k % 7 == 1:
            i.refined = ([[0] + list(row) for row in glyph[1:]] + [[0] * (len(glyph[0]) + 1)], 1, 0)
    return instances


def halftones(case, w, h):
    j = jbig2
    patterns = [[[int((x * 3 + y * 5) % 16 < level) for x in range(6)] for y in range(5)] for level in range(17)]
    grid = [[(m * 3 + n) % 17 for n in range(w // 6 + 1)] for m in range(h // 5)]
    for t in range(4):
        dictionary = j.pattern_dictionary(1, patterns, template=t)
        region, bitmap = j.halftone_region(2, patterns, grid, w, h, step=(6 * 256, 0), template=t, refers=[1])
        case(f"halftone-{t}", [dictionary, region], bitmap)
    dictionary = j.pattern_dictionary(1, patterns, use_mmr=True)
    region, bitmap = j.halftone_region(2, patterns, grid, w, h, use_mmr=True, refers=[1])
    case("halftone-mmr", [dictionary, region], bitmap)
    turned = [[(m + 2 * n) % 17 for n in range(34)] for m in range(30)]
    for skip in (False, True):
        for name, operator, default in (("xor", j.XOR, 0),) if skip else (("xor", j.XOR, 0), ("and", j.AND, 1), ("replace", j.REPLACE, 1), ("xnor", j.XNOR, 0)):
            region, bitmap = j.halftone_region(2, patterns, turned, 120, 70, x=21, y=9, origin=(-900, 9000), step=(1130, 610), operator=operator, default=default,
                                               skip=skip, template=1, refers=[1])
            case(f"halftone-turned-{name}{'-skipping' if skip else ''}", [dictionary, region], with_drawn(j.blank(w, h), [(bitmap, 21, 9, j.OR)]))


# ---------------------------------------------------------------- fax

def tiff_strip(rows, compression, **options):
    """What libtiff writes for the same rows (through Pillow): another encoder's data."""
    from PIL import Image, TiffImagePlugin
    image = Image.new("1", (len(rows[0]), len(rows)))
    image.putdata([0 if v else 255 for row in rows for v in row])
    out = io.BytesIO()
    info = TiffImagePlugin.ImageFileDirectory_v2()
    info[278] = len(rows)  # RowsPerStrip: one strip
    for tag, value in options.get("tags", {}).items():
        info[tag] = value
    image.save(out, "TIFF", compression=compression, tiffinfo=info)
    file = Image.open(io.BytesIO(out.getvalue()))
    (offset,), (count,) = file.tag_v2[273], file.tag_v2[279]
    assert file.tag_v2[262] == 0 or file.tag_v2[262] == 1
    return out.getvalue()[offset:offset + count], file.tag_v2[262]


def fax_cases(out):
    w, h = 171, 64
    page = lines(w, h, ["a bold line", "sent on paper"[:12]])
    dots = dither(w, 40)
    runs = []
    for n in range(0, 64, 2):  # every run length of either colour, and every make-up code
        runs.append([x_colour([(n, 0), (n + 1, 1), (65 - n, 0), (63 - n, 1)], x) for x in range(2700)])
    for k in range(1, 42):
        runs.append([x_colour([(64 * k + k % 64, 0), (3, 1)], x) for x in range(2700)])
        runs.append([x_colour([(1, 0), (64 * k + k, 1)], x) for x in range(2700)])

    def case(name, data, rows, parameters, note=None, read_by=None, **more):
        given = {"Columns": len(rows[0]), **parameters}
        written = " ".join(f"/{k} {str(v).lower() if isinstance(v, bool) else v}" for k, v in given.items())
        entries = {"Filter": "/CCITTFaxDecode", "DecodeParms": f"<<{written}>>"}
        out.bilevel("ccitt", name, "fax", data, rows, entries, 1 if parameters.get("BlackIs1") else 0, None, note, parameters={k: int(v) for k, v in given.items()},
                    **({"rule": read_by} if read_by else {}), **more)

    for name, rows in (("page", page), ("dots", dots), ("runs", runs)):
        rows_given = {"Rows": len(rows)}
        case(f"group4-{name}", fax.encode(rows, -1), rows, {"K": -1, **rows_given})
        case(f"group3-{name}", fax.encode(rows, 0), rows, {"K": 0, **rows_given})
        case(f"group3-two-dimensions-{name}", fax.encode(rows, 4), rows, {"K": 4, "EndOfLine": True, **rows_given})
    given = {"Rows": h}
    case("group4-black-is-1", fax.encode(page, -1), page, {"K": -1, "BlackIs1": True, **given})
    case("group4-aligned", fax.encode(page, -1, align=True), page, {"K": -1, "EncodedByteAlign": True, **given})
    case("group4-no-end-mark", fax.encode(page, -1, end=False), page, {"K": -1, "EndOfBlock": False, **given})
    case("group4-rows-unknown", fax.encode(page, -1), page, {"K": -1})
    case("group3-ends-of-line", fax.encode(page, 0, eol=True, start_eol=True), page, {"K": 0, "EndOfLine": True, **given})
    case("group3-ends-of-line-aligned", fax.encode(page, 0, eol=True, start_eol=True, eol_align=True), page, {"K": 0, "EndOfLine": True, "EncodedByteAlign": True, **given})
    case("group3-ends-of-line-untold", fax.encode(page, 0, eol=True, start_eol=True), page, {"K": 0, **given})
    case("group3-aligned", fax.encode(page, 0, align=True), page, {"K": 0, "EncodedByteAlign": True, **given})
    case("group3-no-end-mark", fax.encode(page, 0, end=False), page, {"K": 0, "EndOfBlock": False, **given})
    case("group3-two-dimensions-aligned", fax.encode(page, 3, eol_align=True), page, {"K": 3, "EndOfLine": True, "EncodedByteAlign": True, **given})
    wide = lines(1728, 24, ["a line as wide as a page"[:9]])
    case("group4-columns-by-default", fax.encode(wide, -1), wide, {"K": -1, "Rows": 24})
    data, light = tiff_strip(page, "group4")
    case("group4-libtiff", data, page if light == 0 else inverted(page), {"K": -1, "BlackIs1": light == 1, **given})
    data, light = tiff_strip(page, "group3")
    case("group3-libtiff", data, page if light == 0 else inverted(page), {"K": 0, "BlackIs1": light == 1, **given})

    # Damage, by the standard's rule (table 11, DamagedRowsBeforeError): a damaged row is the one above it again, or white after another.
    rule = "ISO 32000-2, table 11: a damaged row found by the next end-of-line code is the row above it again, or white when that one is damaged too"
    broken = [fax.EOL + fax.one_dimension(row) for row in page]
    for y in (20, 40, 41):
        broken[y] = fax.EOL + fax.run(30, 0) + "0000000001" + fax.run(9, 1) + "1" * 5 + "0"
    want = [list(row) for row in page]
    want[20], want[40], want[41] = want[19], want[39], [0] * w
    damaged = fax.pack("".join(broken) + fax.EOL * 6)
    for allowed in (0, 5):
        case(f"group3-damaged-rows-{allowed}", damaged, want, {"K": 0, "EndOfLine": True, "DamagedRowsBeforeError": allowed, **given}, rule, rule, damaged=allowed == 0)
    whole = fax.encode(page, -1, end=False)
    rows_read, cut = 0, whole[:len(whole) * 2 // 3]
    for y in range(h):  # the rows whose codes are all there
        if len(fax.encode(page[:y + 1], -1, end=False)) <= len(cut):
            rows_read = y + 1
    out.cut = (rows_read, h)
    case("group4-cut-short", cut, page[:rows_read] + [[0] * w] * (h - rows_read), {"K": -1, **given},
         f"cut in the middle of row {rows_read + 1} of {h}: that row is not compared", "the rows before the cut", damaged=True, **{"not compared": [rows_read, rows_read + 1]})


def x_colour(parts, x):
    """The colour at `x` of a row that repeats runs of (length, colour)."""
    x %= sum(n for n, _ in parts)
    for n, colour in parts:
        if x < n:
            return colour
        x -= n
    return 0


def inverted(rows):
    return [[1 - v for v in row] for row in rows]


# ---------------------------------------------------------------- JPEG 2000

def scaled(planes, bits, to):
    """Samples over the full range of `to` bits, rounded."""
    most, own = (1 << to) - 1, (1 << bits) - 1
    return [[[(2 * v * most + own) // (2 * own) for v in row] for row in rows] for rows in planes]


def pillow_planes(data):
    import numpy
    from PIL import Image
    image = Image.open(io.BytesIO(data))
    image.load()
    pixels = numpy.array(image)
    return image.mode, [pixels[..., k].tolist() for k in range(pixels.shape[2])] if pixels.ndim == 3 else [pixels.tolist()]


def jpeg2000_cases(out):
    j = jpeg2000
    w, h = 61, 47
    grey = gradient(w, h, 8)
    rgb = [gradient(w, h, 8, k) for k in range(3)]

    def by_pillow(name, data, seen, tolerance=0):
        """Whether OpenJPEG gives the samples `seen` (as Pillow scales them)."""
        try:
            _, found = pillow_planes(data)
        except Exception as e:
            print(f"    {name}: pillow: {type(e).__name__} {e}")
            return []
        if len(found) != len(seen) or len(found[0]) != len(seen[0]) or len(found[0][0]) != len(seen[0][0]):
            print(f"    {name}: pillow: {len(found)} planes of {len(found[0][0])} x {len(found[0])}")
            return []
        worst = max(abs(a - b) for p, q in zip(found, seen) for r, s in zip(p, q) for a, b in zip(r, s))
        if worst > tolerance:
            print(f"    {name}: pillow: samples up to {worst} apart")
            return []
        return ["pillow (OpenJPEG)"]

    def case(name, data, planes, extension="j2k", bits=8, seen=None, note=None, read_by=None, **more):
        """`planes` at the size and depth the codec gives them; `seen` as Pillow shows them, when that is not the same."""
        out.add("jpeg2000", name, extension, data, planes, bits, read_by or by_pillow(name, data, seen or planes, more.get("tolerance", 0)), note, **more)

    # Code-block styles, each alone and together.
    names = {1: "bypass", 2: "reset", 4: "terminated", 8: "causal", 16: "predictable", 32: "segment-symbols"}
    for style in (0, 1, 2, 4, 8, 16, 32, 1 | 4, 4 | 16, 1 | 8 | 32, 63):
        label = "-".join(n for bit, n in names.items() if style & bit) if style != 63 else "all"
        case(f"blocks-{label or 'plain'}", j.encode([j.Plane(grey)], w, h, j.Options(coding=j.Coding(style=style, block=(5, 3)))), [grey])
    for levels in (0, 1, 6):
        case(f"levels-{levels}", j.encode([j.Plane(grey)], w, h, j.Options(coding=j.Coding(levels=levels, block=(6, 6)))), [grey])
    case("transform", j.encode([j.Plane(p) for p in rgb], w, h, j.Options(transform=True)), rgb)
    case("tiles-off-the-grid", j.encode([j.Plane(p) for p in rgb], w, h, j.Options(transform=True, offset=(9, 5), tile=(23, 19), tile_offset=(4, 2))), rgb)
    small = j.Coding(style=j.TERMINATE, precincts=[(3, 3), (3, 4), (4, 4)])
    for order, name in enumerate(("layers", "resolutions", "resolutions-positions", "positions", "components")):
        case(f"order-{name}", j.encode([j.Plane(p) for p in rgb], w, h, j.Options(transform=True, order=order, layers=3, offset=(5, 3), tile=(40, 36), coding=small)), rgb)
    case("order-changes", j.encode([j.Plane(p) for p in rgb], w, h,
                                   j.Options(layers=2, changes=[(0, 0, 1, 3, 3, j.LRCP), (0, 0, 2, 2, 3, j.CPRL), (0, 0, 2, 3, 3, j.RPCL)], coding=j.Coding(style=4))), rgb)
    case("headers-in-main", j.encode([j.Plane(p) for p in rgb], w, h, j.Options(packed="main", ends=True, starts=True, parts=2, tile=(33, 47), layers=2, coding=j.Coding(style=4))), rgb)
    case("headers-in-tiles", j.encode([j.Plane(p) for p in rgb], w, h, j.Options(packed="tile", ends=True, parts=3, interleave=True, tile=(33, 30), layers=2, coding=j.Coding(style=4))), rgb)
    case("markers-parts-interleaved", j.encode([j.Plane(p) for p in rgb], w, h, j.Options(ends=True, starts=True, parts=3, interleave=True, tile=(33, 30))), rgb)
    case("last-part-of-no-length", j.encode([j.Plane(grey)], w, h, j.Options(unknown_length=True, tile=(40, 47))), [grey])
    case("components-apart", j.encode([j.Plane(p) for p in rgb], w, h, j.Options(components={1: j.Coding(levels=4, block=(3, 5), style=9), 2: j.Coding(levels=1, precincts=[(5, 4), (4, 5)])})), rgb)
    case("region-of-interest", j.encode([j.Plane(grey)], w, h, j.Options(coding=j.Coding(raised=11))), [grey])
    case("region-of-interest-lossy", (data := j.encode([j.Plane(grey)], w, h, j.Options(coding=j.Coding(raised=14, reversible=False)))), pillow_planes(data)[1], tolerance=1)
    for name, derived in (("lossy-steps", False), ("lossy-derived-steps", True)):
        data = j.encode([j.Plane(p) for p in rgb], w, h, j.Options(transform=True, coding=j.Coding(reversible=False, derived=derived, levels=3)))
        case(name, data, pillow_planes(data)[1], tolerance=1)

    # Depths, signs, sizes. Pillow shows fewer bits than 8 shifted up, more (one component) shifted up to 16.
    for bits in (1, 2, 4, 7):
        plane = gradient(w, h, bits)
        case(f"bits-{bits}", j.encode([j.Plane(plane, bits)], w, h), scaled([plane], bits, 8), seen=[[[v << 8 - bits for v in row] for row in plane]])
    for bits in (9, 10, 12, 16):
        plane = gradient(w, h, bits)
        case(f"bits-{bits}", j.encode([j.Plane(plane, bits)], w, h), scaled([plane], bits, 16), bits=16, seen=[[[v << 16 - bits for v in row] for row in plane]])
    deep = [gradient(w, h, 12, k) for k in range(3)]
    case("bits-12-colour", j.encode([j.Plane(p, 12) for p in deep], w, h, j.Options(transform=True)), scaled(deep, 12, 16), bits=16,
         seen=[[[v + 8 >> 4 & 255 for v in row] for row in p] for p in deep], note="(Pillow's 8 bits, whose rounding turns the lightest over, compared as it has them)")
    signed = [[v - 128 for v in row] for row in grey]
    case("signed", j.encode([j.Plane(signed, 8, True)], w, h), [grey], note="signed samples from the lowest up")
    for width, height, offset in ((1, 1, (0, 0)), (1, 1, (1, 1)), (1, 19, (3, 1)), (23, 1, (1, 3)), (3, 2, (1, 1)), (5, 7, (7, 9))):
        plane = [row[:width] for row in gradient(max(width, 8), max(height, 8), 8)[:height]]
        case(f"size-{width}x{height}-at-{offset[0]}-{offset[1]}", j.encode([j.Plane(plane)], width, height, j.Options(offset=offset, coding=j.Coding(levels=3))), [plane])

    # Components of fewer samples, light and colour differences: what they stand for on the image's grid.
    quarter = [[row[::2] for row in gradient(w, h, 8, k)[::2]] for k in (1, 2)]
    grown = [[[p[y // 2][x // 2] for x in range(w)] for y in range(h)] for p in quarter]
    planes = [j.Plane(grey)] + [j.Plane(p, dx=2, dy=2) for p in quarter]
    stream = j.encode(planes, w, h)
    colours = []
    for y in range(h):
        colours.append([])
        for x in range(w):
            light, u, v = grey[y][x], grown[0][y][x] - 128, grown[1][y][x] - 128
            colours[-1].append([min(255, max(0, c)) for c in (light + int(1.402 * v), light - int(0.344 * u + 0.714 * v), light + int(1.772 * u))])
    shown = [[[p[k] for p in row] for row in colours] for k in range(3)]
    file = j.jp2(stream, w, h, 3, 7, 18)
    case("light-and-colour-subsampled", file, shown, "jp2", read_by=by_document(file, shown), note="sYCC, 4:2:0")
    full = j.encode([j.Plane(p) for p in [grey] + grown], w, h)
    file = j.jp2(full, w, h, 3, 7, 18)
    case("light-and-colour", file, shown, "jp2", read_by=by_document(file, shown), note="sYCC")

    # What JP2 boxes say of the components.
    case("file-grey", j.jp2(j.encode([j.Plane(grey)], w, h), w, h, 1, 7, 17), [grey], "jp2")
    case("file-colour", j.jp2(j.encode([j.Plane(p) for p in rgb], w, h, j.Options(transform=True)), w, h, 3, 7, 16, extra=j.box(b"uuid", bytes(20))), rgb, "jp2")
    entries = [[k * 60 % 256, 255 - k * 17, k * 37 % 256] for k in range(13)]
    index = [[(x // 5 + y // 6) % 13 for x in range(w)] for y in range(h)]
    looked_up = [[[entries[v][k] for v in row] for row in index] for k in range(3)]
    mapping = [(0, 1, 0), (0, 1, 1), (0, 1, 2)]
    file = j.jp2(j.encode([j.Plane(index, 8)], w, h), w, h, 1, 7, 16, palette=(8, entries), mapping=mapping)
    case("file-palette", file, looked_up, "jp2", read_by=by_document(file, looked_up))
    case("file-palette-indices", file, [index], "jp2", read_by=["the samples encoded"], note="the container's own table is used: the indices as they are",
         options={"Colour": "indexed", "Components": 1})
    alpha = gradient(w, h, 8, 3)
    four = j.encode([j.Plane(p) for p in rgb + [alpha]], w, h)
    file = j.jp2(four, w, h, 4, 7, 16, channels=[(0, 0, 1), (1, 0, 2), (2, 0, 3), (3, 1, 0)])
    seen = by_pillow("file-alpha", file, rgb + [alpha])
    case("file-alpha", file, rgb, "jp2", read_by=seen, note="the opacity is left out when the container does not ask for it")
    out.cases[-1]["note"] = "the opacity is left out when the container does not ask for it"
    case("file-alpha-asked", file, rgb, "jp2", read_by=seen, options={"Parameters": {"SMaskInData": 1}}, opacity=out.picture([alpha], 8))
    blended = [[[(2 * v * a + 255) // 510 for v, a in zip(r, s)] for r, s in zip(p, alpha)] for p in rgb]
    again = [[[min(255, (2 * v * 255 + a) // (2 * a)) if a not in (0, 255) else v for v, a in zip(r, s)] for r, s in zip(p, alpha)] for p in blended]
    file = j.jp2(j.encode([j.Plane(p) for p in blended + [alpha]], w, h), w, h, 4, 7, 16, channels=[(0, 0, 1), (1, 0, 2), (2, 0, 3), (3, 2, 0)])
    case("file-alpha-multiplied", file, again, "jp2", read_by=["c / a, rounded"], note="colours multiplied by the opacity, divided by it again (ISO 32000-2, /SMaskInData 2)",
         options={"Parameters": {"SMaskInData": 2}}, opacity=out.picture([alpha], 8))
    file = j.jp2(j.encode([j.Plane(p) for p in rgb], w, h), w, h, 3, 7, 16, channels=[(0, 0, 3), (1, 0, 2), (2, 0, 1)])
    case("file-channels-turned", file, rgb[::-1], "jp2", read_by=by_document(file, rgb[::-1]), note="blue, green, red, as its channel definitions say")
    inks = [gradient(w, h, 8, k) for k in range(4)]
    file = j.jp2(j.encode([j.Plane(p) for p in inks], w, h), w, h, 4, 7, 12)
    case("file-inks", file, inks, "jp2", read_by=by_pillow("file-inks", file, inks))

    # An everyday writer's files (OpenJPEG through Pillow).
    from PIL import Image
    import numpy
    big = [gradient(150, 113, 8, k) for k in range(3)]
    picture = Image.fromarray(numpy.stack([numpy.array(p, numpy.uint8) for p in big], -1))
    for name, image, options, tolerance in (
            ("writer-lossless", picture, {"irreversible": False}, 0),
            ("writer-lossy", picture, {"irreversible": True, "quality_mode": "rates", "quality_layers": [20]}, 1),
            ("writer-lossy-quality", picture, {"irreversible": True, "quality_mode": "dB", "quality_layers": [30, 38]}, 1),
            ("writer-layers", picture, {"irreversible": False, "quality_mode": "rates", "quality_layers": [40, 20, 8]}, 1),
            ("writer-tiles", picture, {"irreversible": True, "tile_size": (64, 50), "offset": (0, 0), "quality_layers": [12], "quality_mode": "rates", "progression": "RPCL",
                                       "precinct_size": (64, 64), "codeblock_size": (32, 32)}, 1),
            ("writer-grey-lossy", picture.convert("L"), {"irreversible": True, "quality_mode": "rates", "quality_layers": [10], "num_resolutions": 4}, 1)):
        made = io.BytesIO()
        image.save(made, "JPEG2000", **options)
        case(name, made.getvalue(), pillow_planes(made.getvalue())[1], "jp2", tolerance=tolerance)


def jpeg_cases(out):
    """The JPEG decoder's own files (../jpeg, tools/jpeg/make_fixtures.py) as a container's samples: ink as the file holds
    it (Pillow turns it over, as whole files are read), and light and colour differences left as they are when told so."""
    import numpy
    from PIL import Image, ImageFile
    folder = os.path.join(os.path.dirname(OUT), "jpeg")
    for file in sorted(os.listdir(folder)):
        if not file.endswith(".jpg"):
            continue
        with open(os.path.join(folder, file), "rb") as f:
            data = f.read()
        image, name = Image.open(io.BytesIO(data)), file[:-4]
        parameters = {}
        if name == "baseline-420-odd":
            image.draft("YCbCr", image.size)
            parameters, name = {"ColorTransform": 0}, name + "-untransformed"
        elif image.mode != "CMYK":
            continue
        image.load()
        pixels = numpy.array(image)
        planes = [(255 - pixels[..., k] if image.mode == "CMYK" else pixels[..., k]).tolist() for k in range(pixels.shape[2])]
        out.listed("jpeg", f"jpeg-{name}", f"../jpeg/{file}", data, planes, 8, ["pillow (libjpeg-turbo)"], None, parameters=parameters, embedded=True)

    # The same decoder on files cut short: what the data lacks is mid grey, up to the next restart if there is one. (Of a
    # progressive file that lacks scans libjpeg smooths what it has, so those are no reference for the samples as stored.)
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    for name, share in (("baseline-420", 0.55), ("baseline-444", 0.8), ("grey", 0.5), ("restart-420", 0.6)):
        with open(os.path.join(folder, name + ".jpg"), "rb") as f:
            data = f.read()
        cut = int(len(data) * share)
        pixels = numpy.array(Image.open(io.BytesIO(data[:cut])))
        pixels = pixels.reshape(*pixels.shape[:2], -1)
        planes = [pixels[..., k].tolist() for k in range(pixels.shape[2])]
        out.listed("jpeg", f"jpeg-{name}-cut-{round(share * 100)}", f"../jpeg/{name}.jpg", data[:cut], planes, 8, ["pillow (libjpeg-turbo)"], None, cut=cut, damaged=True, embedded=True)
    ImageFile.LOAD_TRUNCATED_IMAGES = False


def by_document(file, planes):
    """The document readers' colours of a file, exact."""
    import numpy
    pixels = numpy.moveaxis(numpy.array(planes, numpy.uint8), 0, -1)
    pdf = pdf_with({"Width": len(planes[0][0]), "Height": len(planes[0]), "Filter": "/JPXDecode"}, file)
    return [n for n, r in (("pdfium", lambda p: read_pdfium(p)[..., ::-1]), ("mupdf", read_mupdf)) if reads(n, lambda r=r: r(pdf), pixels, lambda t: print("   ", t))]


# ---------------------------------------------------------------- the manifest

ABOUT = """Written by tools/documents/make_scan_images.py. A case: `file` read by the codec `codec` (embedded: as a document's image, with the file `shared` as the data
beside it and `parameters` as the container's; `options`: more of what the container says) gives `components` planes of `bits` bits, `width` x `height`: the pixels of the
grey PNG `pixels`, a plane under another, a 1-bit sample as 0 or 255 (`tolerance`: the most a sample may differ, 0 when it is not there; `opacity` the PNG of the opacity
the samples come with; `damaged`: whether the codec tells of damage; `not compared`: a range of rows). `read by`: the reference decoders that gave these pixels, or the
rule they come from."""


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("-o", "--out", default=OUT, help="the folder (default: tests/Idrak.Tests/data/scan-images)")
    folder = parser.parse_args().out
    os.makedirs(folder, exist_ok=True)
    for name in os.listdir(folder):
        if name.endswith((".png", ".fax", ".jb2", ".jb2data", ".globals", ".j2k", ".jp2")) or name == "manifest.json":
            os.remove(os.path.join(folder, name))
    out = Fixtures(folder)
    fax_cases(out)
    jbig2_cases(out)
    jpeg2000_cases(out)
    jpeg_cases(out)
    from importlib.metadata import version

    from PIL import features
    with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"about": " ".join(ABOUT.split()), "versions": {"pillow": version("pillow"), "openjpeg": features.version_codec("jpg_2000"), "libtiff": features.version_codec("libtiff"),
                                                                  "pypdfium2": version("pypdfium2"), "pymupdf": version("pymupdf")}, "cases": out.cases}, f, indent=1)
        f.write("\n")
    total = sum(os.path.getsize(os.path.join(folder, n)) for n in os.listdir(folder))
    print(f"{len(out.cases)} cases, {len(out.pictures)} pictures, {total:,} bytes in {folder}")
    if out.failed:
        print("NOT READ BY ANY REFERENCE: " + ", ".join(out.failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
