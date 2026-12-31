"""A JBIG2 encoder (ITU-T T.88) for the fixtures, written from the standard: every region kind in both codings, symbol
and pattern dictionaries, custom Huffman tables, pages in one piece and in stripes, in the organisations a document or a
file of its own uses. It favours plain code over speed and size: it makes small pictures that exercise a decoder.

Bitmaps are lists of rows of 0 and 1 (1 black). A segment is a Segment; `embedded` and `standalone` lay them out."""
import struct
from dataclasses import dataclass, field

from . import fax
from .mqcoder import MqEncoder

OR, AND, XOR, XNOR, REPLACE = range(5)
BOTTOM_LEFT, TOP_LEFT, BOTTOM_RIGHT, TOP_RIGHT = range(4)
OOB = None


# ---------------------------------------------------------------- bitmaps

def blank(width, height, value=0):
    return [[value] * width for _ in range(height)]


def at(bitmap, x, y):
    return bitmap[y][x] if 0 <= y < len(bitmap) and 0 <= x < len(bitmap[0]) else 0


def combine(old, new, operator):
    return [old | new, old & new, old ^ new, 1 - (old ^ new), new][operator]


def draw(page, bitmap, x0, y0, operator):
    for y, row in enumerate(bitmap):
        for x, v in enumerate(row):
            if 0 <= y0 + y < len(page) and 0 <= x0 + x < len(page[0]):
                page[y0 + y][x0 + x] = combine(page[y0 + y][x0 + x], v, operator)


def crop(bitmap, x, y, width, height):
    return [row[x:x + width] for row in bitmap[y:y + height]]


# ---------------------------------------------------------------- arithmetic coding

ADAPTIVE = {0: [(3, -1), (-3, -1), (2, -2), (-2, -2)], 1: [(3, -1)], 2: [(2, -1)], 3: [(2, -1)]}

# Figures 3 to 6: the pixels of each template from the context's lowest bit up; a number is an adaptive pixel.
TEMPLATES = {
    0: [(-1, 0), (-2, 0), (-3, 0), (-4, 0), 0, (2, -1), (1, -1), (0, -1), (-1, -1), (-2, -1), 1, 2, (1, -2), (0, -2), (-1, -2), 3],
    1: [(-1, 0), (-2, 0), (-3, 0), 0, (2, -1), (1, -1), (0, -1), (-1, -1), (-2, -1), (2, -2), (1, -2), (0, -2), (-1, -2)],
    2: [(-1, 0), (-2, 0), 0, (1, -1), (0, -1), (-1, -1), (-2, -1), (1, -2), (0, -2), (-1, -2)],
    3: [(-1, 0), (-2, 0), (-3, 0), (-4, 0), 0, (1, -1), (0, -1), (-1, -1), (-2, -1), (-3, -1)],
}
SAME_ROW = {0: 0x9B25, 1: 0x0795, 2: 0x00E5, 3: 0x0195}  # figures 8 to 11

REFINING_ADAPTIVE = [(-1, -1), (-1, -1)]


def generic(mq, bitmap, template, adaptive=None, typical=False, skip=None):
    """6.2.5: a bitmap's pixels in the contexts ("g", bits)."""
    adaptive = adaptive or ADAPTIVE[template]
    places = [adaptive[p] if isinstance(p, int) else p for p in TEMPLATES[template]]
    same_before = 0
    for y, row in enumerate(bitmap):
        if typical:
            same = int(row == (bitmap[y - 1] if y else [0] * len(row)))
            mq.encode(("g", SAME_ROW[template]), same ^ same_before)
            same_before = same
            if same:
                continue
        for x, v in enumerate(row):
            if skip and skip[y][x]:
                assert v == 0
                continue
            context = 0
            for bit, (dx, dy) in enumerate(places):
                context |= at(bitmap, x + dx, y + dy) << bit
            mq.encode(("g", context), v)


def refine(mq, bitmap, reference, dx, dy, template, adaptive=None, typical=False):
    """6.3.5: a bitmap from another one moved by (dx, dy), in the contexts ("r", bits)."""
    a = adaptive or REFINING_ADAPTIVE
    if template == 0:
        own = [(-1, 0), (1, -1), (0, -1), a[0]]
        others = [(1, 1), (0, 1), (-1, 1), (1, 0), (0, 0), (-1, 0), (1, -1), (0, -1), a[1]]
        middle = 0x100
    else:
        own = [(-1, 0), (1, -1), (0, -1), (-1, -1)]
        others = [(1, 1), (0, 1), (1, 0), (0, 0), (-1, 0), (0, -1)]
        middle = 0x80
    before = 0
    for y, row in enumerate(bitmap):
        def alike(x):
            around = {at(reference, x - dx + i, y - dy + j) for i in (-1, 0, 1) for j in (-1, 0, 1)}
            return around.pop() if len(around) == 1 else None

        predicted = 0
        if typical:
            predicted = int(all(alike(x) in (None, v) for x, v in enumerate(row)))
            mq.encode(("r", middle), predicted ^ before)
            before = predicted
        for x, v in enumerate(row):
            if predicted and alike(x) is not None:
                continue
            context = 0
            for bit, (i, j) in enumerate(own):
                context |= at(bitmap, x + i, y + j) << bit
            for bit, (i, j) in enumerate(others):
                context |= at(reference, x - dx + i, y - dy + j) << len(own) + bit
            mq.encode(("r", context), v)


RANGES = [(0, 2, "0"), (4, 4, "10"), (20, 6, "110"), (84, 8, "1110"), (340, 12, "11110"), (4436, 32, "11111")]


def integer(mq, name, value):
    """Annex A.2: a number (or OOB) by the procedure `name`."""
    if value is OOB:
        bits = "1" + "000"
    else:
        size = abs(value)
        low, width, prefix = next(r for r in reversed(RANGES) if size >= r[0])
        bits = ("1" if value < 0 else "0") + prefix + format(size - low, f"0{width}b")
    previous = 1
    for b in map(int, bits):
        mq.encode((name, previous), b)
        previous = previous << 1 | b if previous < 256 else (previous << 1 | b) & 511 | 256


def identity(mq, value, length):
    """Annex A.3."""
    previous = 1
    for i in reversed(range(length)):
        b = value >> i & 1
        mq.encode(("IAID", previous), b)
        previous = previous << 1 | b


# ---------------------------------------------------------------- Huffman coding

class Table:
    """Annex B: lines of (lowest value, prefix length, range length), then "low" (its highest value), "high" (its lowest)
    and "oob" lines, whose codes are given as B.3 gives them."""

    def __init__(self, lines, low=None, high=None, oob=None):
        entries = [(kind, value, length, extra) for kind, value, length, extra in
                   [("line", v, p, r) for v, p, r in lines]
                   + ([("low", low[0], low[1], 32)] if low else [])
                   + ([("high", high[0], high[1], 32)] if high else [])
                   + ([("oob", None, oob, 0)] if oob else [])]
        self.entries, code = [], 0
        for length in range(1, 33):
            code <<= 1
            for entry in entries:
                if entry[2] == length:
                    self.entries.append((*entry, format(code, f"0{length}b")))
                    code += 1
            if code == 0:
                continue

    def code(self, value):
        for kind, low, _, extra, prefix in self.entries:
            if value is OOB:
                if kind == "oob":
                    return prefix
            elif kind == "line" and low <= value < low + (1 << extra):
                return prefix + (format(value - low, f"0{extra}b") if extra else "")
            elif kind == "low" and value <= low:
                return prefix + format(low - value, "032b")
            elif kind == "high" and value >= low:
                return prefix + format(value - low, "032b")
        raise ValueError(f"{value} has no code")


STANDARD = {
    1: Table([(0, 1, 4), (16, 2, 8), (272, 3, 16)], high=(65808, 3)),
    2: Table([(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 3), (11, 5, 6)], high=(75, 6), oob=6),
    3: Table([(-256, 8, 8), (0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 3), (11, 5, 6)], low=(-257, 8), high=(75, 7), oob=6),
    4: Table([(1, 1, 0), (2, 2, 0), (3, 3, 0), (4, 4, 3), (12, 5, 6)], high=(76, 5)),
    5: Table([(-255, 7, 8), (1, 1, 0), (2, 2, 0), (3, 3, 0), (4, 4, 3), (12, 5, 6)], low=(-256, 7), high=(76, 6)),
    6: Table([(-2048, 5, 10), (-1024, 4, 9), (-512, 4, 8), (-256, 4, 7), (-128, 5, 6), (-64, 5, 5), (-32, 4, 5), (0, 2, 7),
              (128, 3, 7), (256, 3, 8), (512, 4, 9), (1024, 4, 10)], low=(-2049, 6), high=(2048, 6)),
    7: Table([(-1024, 4, 9), (-512, 3, 8), (-256, 4, 7), (-128, 5, 6), (-64, 5, 5), (-32, 4, 5), (0, 4, 5), (32, 5, 5),
              (64, 5, 6), (128, 4, 7), (256, 3, 8), (512, 3, 9), (1024, 3, 10)], low=(-1025, 5), high=(2048, 5)),
    8: Table([(-15, 8, 3), (-7, 9, 1), (-5, 8, 1), (-3, 9, 0), (-2, 7, 0), (-1, 4, 0), (0, 2, 1), (2, 5, 0), (3, 6, 0),
              (4, 3, 4), (20, 6, 1), (22, 4, 4), (38, 4, 5), (70, 5, 6), (134, 5, 7), (262, 6, 7), (390, 7, 8), (646, 6, 10)],
             low=(-16, 9), high=(1670, 9), oob=2),
    9: Table([(-31, 8, 4), (-15, 9, 2), (-11, 8, 2), (-7, 9, 1), (-5, 7, 1), (-3, 4, 1), (-1, 3, 1), (1, 3, 1), (3, 5, 1),
              (5, 6, 1), (7, 3, 5), (39, 6, 2), (43, 4, 5), (75, 4, 6), (139, 5, 7), (267, 5, 8), (523, 6, 8), (779, 7, 9),
              (1291, 6, 11)], low=(-32, 9), high=(3339, 9), oob=2),
    10: Table([(-21, 7, 4), (-5, 8, 0), (-4, 7, 0), (-3, 5, 0), (-2, 2, 2), (2, 5, 0), (3, 6, 0), (4, 7, 0), (5, 8, 0),
               (6, 2, 6), (70, 5, 5), (102, 6, 5), (134, 6, 6), (198, 6, 7), (326, 6, 8), (582, 6, 9), (1094, 6, 10),
               (2118, 7, 11)], low=(-22, 8), high=(4166, 8), oob=2),
    11: Table([(1, 1, 0), (2, 2, 1), (4, 4, 0), (5, 4, 1), (7, 5, 1), (9, 5, 2), (13, 6, 2), (17, 7, 2), (21, 7, 3),
               (29, 7, 4), (45, 7, 5), (77, 7, 6)], high=(141, 7)),
    12: Table([(1, 1, 0), (2, 2, 0), (3, 3, 1), (5, 5, 0), (6, 5, 1), (8, 6, 1), (10, 7, 0), (11, 7, 1), (13, 7, 2),
               (17, 7, 3), (25, 7, 4), (41, 8, 5)], high=(73, 8)),
    13: Table([(1, 1, 0), (2, 3, 0), (3, 4, 0), (4, 5, 0), (5, 4, 1), (7, 3, 3), (15, 6, 1), (17, 6, 2), (21, 6, 3),
               (29, 6, 4), (45, 6, 5), (77, 7, 6)], high=(141, 7)),
    14: Table([(-2, 3, 0), (-1, 3, 0), (0, 1, 0), (1, 3, 0), (2, 3, 0)]),
    15: Table([(-24, 7, 4), (-8, 6, 2), (-4, 5, 1), (-2, 4, 0), (-1, 3, 0), (0, 1, 0), (1, 3, 0), (2, 4, 0), (3, 5, 1),
               (5, 6, 2), (9, 7, 4)], low=(-25, 7), high=(25, 7)),
}


class Bits:
    def __init__(self):
        self.text = ""

    def add(self, code):
        self.text += code

    def align(self):
        self.text += "0" * (-len(self.text) % 8)

    def bytes(self, data):
        self.align()
        self.text += "".join(format(b, "08b") for b in data)

    def data(self):
        self.align()
        return bytes(int(self.text[i:i + 8], 2) for i in range(0, len(self.text), 8))


def mmr(bitmap, end=True):
    """6.2.6: Group 4 rows, black as 1, with the end mark."""
    return fax.encode(bitmap, k=-1, end=end)


# ---------------------------------------------------------------- segments

@dataclass
class Segment:
    number: int
    kind: int
    data: bytes
    refers: list = field(default_factory=list)
    page: int = 1
    unknown_length: bool = False  # 7.2.7: a generic region whose end is found by its last bytes

    def header(self):
        flags = self.kind | (0x40 if self.page > 255 else 0)
        out = struct.pack(">IB", self.number, flags)
        if len(self.refers) <= 4:
            out += bytes([len(self.refers) << 5])
        else:
            out += struct.pack(">I", 0xE0000000 | len(self.refers)) + bytes((len(self.refers) + 8) // 8)
        out += b"".join(struct.pack(">B" if self.number <= 256 else ">H" if self.number <= 65536 else ">I", r) for r in self.refers)
        out += struct.pack(">I", self.page) if self.page > 255 else bytes([self.page])
        return out + struct.pack(">I", 0xFFFFFFFF if self.unknown_length else len(self.data))


def embedded(segments):
    return b"".join(s.header() + s.data for s in segments)


def standalone(segments, sequential=True, pages=1):
    """Annex D: a file of its own; `pages` None for a number not known."""
    out = b"\x97JB2\r\n\x1a\n" + bytes([(1 if sequential else 0) | (2 if pages is None else 0)])
    out += b"" if pages is None else struct.pack(">I", pages)
    if sequential:
        return out + embedded(segments)
    return out + b"".join(s.header() for s in segments) + b"".join(s.data for s in segments)


def page_info(width, height, default=0, operator=OR, override=False, stripe=None, number=0, page=1):
    """7.4.8; `height` None for a height not known, `stripe` the most rows a stripe has."""
    flags = 1 | default << 2 | operator << 3 | (0x40 if override else 0)
    return Segment(number, 48, struct.pack(">IIIIBH", width, 0xFFFFFFFF if height is None else height, 0, 0, flags,
                                           0 if stripe is None else 0x8000 | stripe), page=page)


def end_of_stripe(number, last_row):
    return Segment(number, 50, struct.pack(">I", last_row))


def region(width, height, x, y, operator):
    return struct.pack(">IIIIB", width, height, x, y, operator)


def pairs(adaptive):
    return b"".join(struct.pack(">bb", x, y) for x, y in adaptive)


def generic_region(number, bitmap, x=0, y=0, operator=OR, template=0, adaptive=None, typical=False, use_mmr=False, kind=38, refers=(),
                   unknown_length=False, end=True):
    """7.4.6."""
    out = region(len(bitmap[0]), len(bitmap), x, y, operator)
    if use_mmr:
        out += bytes([1]) + mmr(bitmap, end)
    else:
        adaptive = adaptive or ADAPTIVE[template]
        mq = MqEncoder()
        generic(mq, bitmap, template, adaptive, typical)
        out += bytes([template << 1 | (8 if typical else 0)]) + pairs(adaptive) + mq.flush() + b"\xff\xac"
    if unknown_length:
        out += (b"\0\0" if use_mmr else b"") + struct.pack(">I", len(bitmap))
    return Segment(number, kind, out, list(refers), unknown_length=unknown_length)


def refinement_region(number, bitmap, reference, x=0, y=0, operator=OR, template=0, adaptive=None, typical=False, refers=(), kind=42):
    """7.4.7: `reference` is the segment's it refers to, or the page's own pixels there."""
    mq = MqEncoder()
    refine(mq, bitmap, reference, 0, 0, template, adaptive, typical)
    return Segment(number, kind, region(len(bitmap[0]), len(bitmap), x, y, operator) + bytes([template | (2 if typical else 0)])
                   + (pairs(adaptive or REFINING_ADAPTIVE) if template == 0 else b"") + mq.flush() + b"\xff\xac", list(refers))


def table_segment(number, lines, low, high, oob=None, prefix_bits=4, range_bits=4):
    """7.4.13 and B.2: `lines` of (lowest value, prefix length, range length) one after another, `low` and `high` the
    prefix lengths of the lines below and above them. The segment, and the Table it makes."""
    first, end = lines[0][0], lines[-1][0] + (1 << lines[-1][2])
    bits = Bits()
    for _, prefix, extra in lines:
        bits.add(format(prefix, f"0{prefix_bits}b") + format(extra, f"0{range_bits}b"))
    bits.add(format(low, f"0{prefix_bits}b") + format(high, f"0{prefix_bits}b"))
    if oob is not None:
        bits.add(format(oob, f"0{prefix_bits}b"))
    flags = (0 if oob is None else 1) | prefix_bits - 1 << 1 | range_bits - 1 << 4
    data = struct.pack(">Bii", flags, first, end) + bits.data()
    return Segment(number, 53, data), Table(lines, low=(first - 1, low) if low else None, high=(end, high) if high else None, oob=oob)


# ---------------------------------------------------------------- symbols

def code_length(count, least=0):
    length = least
    while 1 << length < count:
        length += 1
    return length


@dataclass
class Instance:
    """One symbol of a text region: its corner along the text (`s`) and the strip's row and offset (`t`), and what it is
    refined to, if at all: (bitmap, dx, dy)."""
    symbol: int
    s: int
    t: int
    refined: tuple = None


@dataclass
class Coding:
    """How numbers are written: an arithmetic coder, or bits and a table a kind of number."""
    mq: MqEncoder = None
    bits: Bits = None
    tables: dict = None

    def number(self, name, value):
        if self.mq is not None:
            integer(self.mq, "IA" + name, value)
        else:
            self.bits.add(self.tables[name].code(value))


TEXT_TABLES = {"FS": 6, "DS": 8, "DT": 11, "RDW": 14, "RDH": 14, "RDX": 14, "RDY": 14, "RSIZE": 1}
TEXT_CHOICES = {"FS": [6, 7], "DS": [8, 9, 10], "DT": [11, 12, 13], "RDW": [14, 15], "RDH": [14, 15], "RDX": [14, 15], "RDY": [14, 15], "RSIZE": [1]}


def refine_symbol(coding, bitmap, old, dx, dy, template, adaptive):
    """6.4.11: a symbol of a text region from another."""
    coding.number("RDW", len(bitmap[0]) - len(old[0]))
    coding.number("RDH", len(bitmap) - len(old))
    coding.number("RDX", dx)
    coding.number("RDY", dy)
    moved = ((len(bitmap[0]) - len(old[0]) >> 1) + dx, (len(bitmap) - len(old) >> 1) + dy)
    if coding.mq is not None:
        refine(coding.mq, bitmap, old, *moved, template, adaptive)
        return
    mq = MqEncoder(coding.contexts)
    refine(mq, bitmap, old, *moved, template, adaptive)
    data = mq.flush() + b"\xff\xac"
    coding.number("RSIZE", len(data))
    coding.bits.bytes(data)


def text(coding, symbols, instances, width, height, strips=1, corner=TOP_LEFT, transposed=False, operator=OR, default=0, offset=0,
         refines=False, template=0, adaptive=None, ids=None, id_length=0):
    """6.4.5: the text's numbers, and the bitmap they stand for. `ids` the symbols' codes (Huffman)."""
    page = blank(width, height, default)
    by_strip = {}
    for i in instances:
        by_strip.setdefault(i.t // strips, []).append(i)
    # 6.4.6: the first strip is counted from minus a number written before it; here, that number is 1 where the coding can write it.
    first = 1
    coding.number("DT", first)
    strip, first_s = -first, 0
    for number in sorted(by_strip):
        coding.number("DT", number - strip)
        strip = number
        current = None
        for i in by_strip[number]:
            glyph = i.refined[0] if i.refined else symbols[i.symbol]
            w, h = len(glyph[0]), len(glyph)
            right, bottom = corner in (TOP_RIGHT, BOTTOM_RIGHT), corner in (BOTTOM_LEFT, BOTTOM_RIGHT)
            before = (h - 1 if bottom else 0) if transposed else (w - 1 if right else 0)
            after = (0 if bottom else h - 1) if transposed else (0 if right else w - 1)
            start = i.s - before
            if current is None:
                coding.number("FS", start - first_s)
                first_s = start
            else:
                coding.number("DS", start - current - offset)
            t = i.t - number * strips
            if strips > 1:
                if coding.mq is not None:
                    integer(coding.mq, "IAIT", t)
                else:
                    coding.bits.add(format(t, f"0{code_length(strips)}b"))
            if ids is None:
                identity(coding.mq, i.symbol, id_length)
            else:
                coding.bits.add(ids[i.symbol])
            if refines:
                if coding.mq is not None:
                    integer(coding.mq, "IARI", 1 if i.refined else 0)
                else:
                    coding.bits.add("1" if i.refined else "0")
                if i.refined:
                    refine_symbol(coding, i.refined[0], symbols[i.symbol], i.refined[1], i.refined[2], template, adaptive)
            x, y = (i.t, i.s) if transposed else (i.s, i.t)
            draw(page, glyph, x - (w - 1 if right else 0), y - (h - 1 if bottom else 0), operator)
            current = i.s + after
        coding.number("DS", OOB)
    return page


def symbol_dictionary(number, new, imported=(), refers=(), exported=None, huffman=False, template=0, adaptive=None, made=None, refining_template=0,
                      refining_adaptive=None, contexts=None, retain=False, tables=None, custom=None, mmr_classes=False, kind_page=1):
    """7.4.2: `new` symbols (bitmaps) after the `imported` ones. `made` gives, by a new symbol's place, how it is made of
    others: ("refined", symbol, dx, dy) or ("text", instances); every symbol is then coded so (SDREFAGG), one with no
    entry as the refinement of an earlier one of its size or of the first. `contexts` goes on from a dictionary whose
    contexts were kept. The segment, the symbols it exports, and its contexts."""
    order = sorted(range(len(new)), key=lambda i: (len(new[i]), i))  # by height, as height classes go
    aggregates = made is not None
    count = len(imported) + len(new)
    exported = list(range(count)) if exported is None else exported  # places in imported + new as coded
    adaptive = adaptive or ADAPTIVE[template]
    known = [s for s in imported] + [None] * len(new)
    length = code_length(count, 1 if huffman else 0)
    chosen = {"DH": 4, "DW": 2, "BMSIZE": 1, "AGGINST": 1, **(tables or {})}
    custom = dict(custom or {})
    use = {k: custom.get(k) or STANDARD[v] for k, v in chosen.items()}
    used = contexts is not None
    if huffman:
        coding = Coding(bits=Bits(), tables={**use, "EX": STANDARD[1]})
        coding.contexts = dict((k, list(v)) for k, v in contexts.items()) if used else {}
    else:
        coding = Coding(mq=MqEncoder(dict((k, list(v)) for k, v in contexts.items()) if used else {}))
    height = at_symbol = 0
    while at_symbol < len(order):
        rows = len(new[order[at_symbol]])
        coding.number("DH", rows - height)
        height, width, line = rows, 0, []
        while at_symbol < len(order) and len(new[order[at_symbol]]) == height:
            bitmap = new[order[at_symbol]]
            place = len(imported) + at_symbol
            coding.number("DW", len(bitmap[0]) - width)
            width = len(bitmap[0])
            if not aggregates:
                if huffman:
                    line.append(bitmap)
                else:
                    generic(coding.mq, bitmap, template, adaptive)
            else:
                how = made[order[at_symbol]]
                if how[0] == "refined":
                    _, source, dx, dy = how
                    coding.number("AGGINST" if huffman else "AI", 1)
                    if huffman:
                        coding.bits.add(format(source, f"0{length}b") if length else "")
                        coding.bits.add(STANDARD[15].code(dx) + STANDARD[15].code(dy))
                        mq = MqEncoder(coding.contexts)
                        refine(mq, bitmap, known[source], dx, dy, refining_template, refining_adaptive)
                        data = mq.flush() + b"\xff\xac"
                        coding.bits.add(STANDARD[1].code(len(data)))
                        coding.bits.bytes(data)
                    else:
                        identity(coding.mq, source, length)
                        integer(coding.mq, "IARDX", dx)
                        integer(coding.mq, "IARDY", dy)
                        refine(coding.mq, bitmap, known[source], dx, dy, refining_template, refining_adaptive)
                else:
                    instances = how[1]
                    coding.number("AGGINST" if huffman else "AI", len(instances))
                    inner = coding
                    if huffman:  # table 17
                        inner = Coding(bits=coding.bits, tables={"FS": STANDARD[6], "DS": STANDARD[8], "DT": STANDARD[11], "RDW": STANDARD[15], "RDH": STANDARD[15],
                                                                 "RDX": STANDARD[15], "RDY": STANDARD[15], "RSIZE": STANDARD[1]})
                        inner.contexts = coding.contexts
                    drawn = text(inner, known, instances, len(bitmap[0]), len(bitmap), refines=True, template=refining_template, adaptive=refining_adaptive,
                                 ids=[format(i, f"0{length}b") for i in range(count)] if huffman else None, id_length=length)
                    assert drawn == bitmap, "an aggregate's instances do not make its bitmap"
            known[place] = bitmap
            at_symbol += 1
        coding.number("DW", OOB)
        if huffman and not aggregates:
            together = [sum((b[y] for b in line), []) for y in range(height)]
            if mmr_classes:
                data = mmr(together, end=False)  # its length says where it ends
                coding.bits.add(use["BMSIZE"].code(len(data)))
            else:
                data = b"".join(fax.pack("".join(map(str, row))) for row in together)
                coding.bits.add(use["BMSIZE"].code(0))
            coding.bits.bytes(data)
    flag, i = 0, 0
    while i < count:  # 6.5.10
        run = 0
        while i + run < count and ((i + run) in exported) == bool(flag):
            run += 1
        coding.number("EX", run)
        i, flag = i + run, flag ^ 1
    choice = {"DH": {4: 0, 5: 1}, "DW": {2: 0, 3: 1}, "BMSIZE": {1: 0}, "AGGINST": {1: 0}}
    pick = {k: 3 if k in custom and k in ("DH", "DW") else 1 if k in custom else choice[k][chosen[k]] for k in chosen}
    flags = (1 if huffman else 0) | (2 if aggregates else 0) | pick["DH"] << 2 | pick["DW"] << 4 | pick["BMSIZE"] << 6 | pick["AGGINST"] << 7 \
        | (0x100 if used else 0) | (0x200 if retain else 0) | (0 if huffman else template << 10) | refining_template << 12
    out = struct.pack(">H", flags) + (b"" if huffman else pairs(adaptive))
    out += pairs(refining_adaptive or REFINING_ADAPTIVE) if aggregates and refining_template == 0 else b""
    out += struct.pack(">II", len(exported), len(new)) + (coding.bits.data() if huffman else coding.mq.flush() + b"\xff\xac")
    kept = coding.contexts if huffman else coding.mq.contexts
    return Segment(number, 0, out, list(refers), page=kind_page), [known[i] for i in sorted(exported)], {k: v for k, v in kept.items() if k[0] in ("g", "r")}


def symbol_codes(bits, count, lengths):
    """7.4.3.1.7: the symbols' code lengths, themselves in run codes; the codes they give."""
    runs, i = [], 0  # (run code, extra bits)
    while i < count:
        n = 1
        while i + n < count and lengths[i + n] == lengths[i]:
            n += 1
        if lengths[i] == 0 and n >= 11:
            n = min(n, 138)
            runs.append((34, format(n - 11, "07b")))
        elif lengths[i] == 0 and n >= 3:
            runs.append((33, format(n - 3, "03b")))
        elif i and lengths[i] == lengths[i - 1] and n >= 3:
            n = min(n, 6)
            runs.append((32, format(n - 3, "02b")))
        else:
            n = 1
            runs.append((lengths[i], ""))
        i += n
    used = sorted({r for r, _ in runs})
    size = code_length(len(used), 1)
    run_lengths = [size if r in used else 0 for r in range(35)]
    for r in run_lengths:
        bits.add(format(r, "04b"))
    codes = canonical(run_lengths)
    for r, extra in runs:
        bits.add(codes[r] + extra)
    bits.align()
    return canonical(lengths)


def canonical(lengths):
    """B.3."""
    codes, code = {}, 0
    for length in range(1, 33):
        code <<= 1
        for i, given in enumerate(lengths):
            if given == length:
                codes[i] = format(code, f"0{length}b")
                code += 1
    return codes


def text_region(number, symbols, instances, width, height, x=0, y=0, external=OR, refers=(), huffman=False, tables=None, custom=None, lengths=None,
                kind=6, refines=False, template=0, adaptive=None, strips=1, corner=TOP_LEFT, transposed=False, operator=OR, default=0, offset=0):
    """7.4.3. The segment and the bitmap it stands for."""
    custom = custom or {}
    chosen = {**TEXT_TABLES, **(tables or {})}
    flags = (1 if huffman else 0) | (2 if refines else 0) | code_length(strips) << 2 | corner << 4 | (0x40 if transposed else 0) | operator << 7 \
        | default << 9 | (offset & 31) << 10 | template << 15
    out = region(width, height, x, y, external) + struct.pack(">H", flags)
    if huffman:
        picks, shift = 0, 0
        for name in ("FS", "DS", "DT", "RDW", "RDH", "RDX", "RDY", "RSIZE"):
            picks |= (1 if name == "RSIZE" else 3) << shift if name in custom else TEXT_CHOICES[name].index(chosen[name]) << shift
            shift += 2
        out += struct.pack(">H", picks)
    if refines and template == 0:
        out += pairs(adaptive or REFINING_ADAPTIVE)
    out += struct.pack(">I", len(instances))
    options = dict(strips=strips, corner=corner, transposed=transposed, operator=operator, default=default, offset=offset, refines=refines, template=template,
                   adaptive=adaptive)
    if huffman:
        coding = Coding(bits=Bits(), tables={k: custom.get(k) or STANDARD[v] for k, v in chosen.items()})
        coding.contexts = {}
        codes = symbol_codes(coding.bits, len(symbols), lengths or [code_length(len(symbols), 1)] * len(symbols))
        bitmap = text(coding, symbols, instances, width, height, ids=codes, **options)
        out += coding.bits.data()
    else:
        mq = MqEncoder()
        bitmap = text(Coding(mq=mq), symbols, instances, width, height, id_length=code_length(len(symbols)), **options)
        out += mq.flush() + b"\xff\xac"
    return Segment(number, kind, out, list(refers)), bitmap


# ---------------------------------------------------------------- halftones

def pattern_dictionary(number, patterns, template=0, use_mmr=False):
    """7.4.4: patterns of one size, side by side in one bitmap."""
    w, h = len(patterns[0][0]), len(patterns[0])
    together = [sum((p[y] for p in patterns), []) for y in range(h)]
    if use_mmr:
        data = mmr(together)
    else:
        mq = MqEncoder()
        generic(mq, together, template, [(-w, 0)] + ADAPTIVE[0][1:] if template == 0 else [(-w, 0)])
        data = mq.flush() + b"\xff\xac"
    return Segment(number, 16, struct.pack(">BBBI", (1 if use_mmr else 0) | template << 1, w, h, len(patterns) - 1) + data)


def halftone_region(number, patterns, grid, width, height, x=0, y=0, origin=(0, 0), step=None, external=OR, operator=OR, default=0, template=0, use_mmr=False,
                    skip=False, refers=(), kind=22):
    """7.4.5: `grid` of pattern numbers, its corner and step in 1/256 pixel. The segment and its bitmap."""
    w, h = len(patterns[0][0]), len(patterns[0])
    rx, ry = step or (w * 256, 0)
    page = blank(width, height, default)
    skipped = blank(len(grid[0]), len(grid))
    for m, row in enumerate(grid):
        for n, value in enumerate(row):
            px, py = origin[0] + m * ry + n * rx >> 8, origin[1] + m * rx - n * ry >> 8
            if skip and (px + w <= 0 or px >= width or py + h <= 0 or py >= height):
                skipped[m][n] = 1
            else:
                draw(page, patterns[value], px, py, operator)
    planes = code_length(len(patterns))
    out = region(width, height, x, y, external) + bytes([(1 if use_mmr else 0) | template << 1 | (8 if skip else 0) | operator << 4 | default << 7])
    out += struct.pack(">IIiiHH", len(grid[0]), len(grid), origin[0], origin[1], rx, ry)
    mq, data = MqEncoder(), b""
    for j in reversed(range(planes)):  # Annex C.5: in Gray code, the highest plane first
        bits = [[0 if skipped[m][n] else (v >> j & 1) ^ (v >> j + 1 & 1) for n, v in enumerate(row)] for m, row in enumerate(grid)]
        if use_mmr:
            data += mmr(bits)
        else:
            generic(mq, bits, template, [(3 if template <= 1 else 2, -1)] + (ADAPTIVE[0][1:] if template == 0 else []), skip=skipped if skip else None)
    out += data if use_mmr else mq.flush() + b"\xff\xac"
    return Segment(number, kind, out, list(refers)), page
