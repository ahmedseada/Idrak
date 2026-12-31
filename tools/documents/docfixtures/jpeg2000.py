"""A JPEG 2000 encoder (ITU-T T.800) for the fixtures, written from the standard, for what Pillow's does not write:
every code-block style, regions of interest, subsampled and signed components of any depth, precincts and progressions
of each tile and component, packed packet headers, markers before and after packets, and JP2 boxes of every kind the
standard's first part has. Plain and slow: it makes small pictures.

A component is a Plane: rows of whole numbers at its own size on the reference grid."""
import struct
from dataclasses import dataclass, field

from .mqcoder import MqEncoder

BYPASS, RESET, TERMINATE, CAUSAL, PREDICTABLE, SEGMENTS = 1, 2, 4, 8, 16, 32
LRCP, RLCP, RPCL, PCRL, CPRL = range(5)


@dataclass
class Plane:
    rows: list
    bits: int = 8
    signed: bool = False
    dx: int = 1
    dy: int = 1


@dataclass
class Coding:
    levels: int = 2
    block: tuple = (4, 4)      # log2 of a code-block's width and height
    style: int = 0
    reversible: bool = True
    precincts: list = None     # (log2 width, log2 height) a resolution, the lowest first
    derived: bool = False      # one quantization step given, the others derived from it
    guard: int = 2
    raised: int = 0            # the region of interest's shift (its coefficients: the middle of every subband)


@dataclass
class Options:
    coding: Coding = field(default_factory=Coding)
    components: dict = field(default_factory=dict)    # a component's own coding (COC, QCC, RGN)
    order: int = LRCP
    layers: int = 1
    transform: bool = False
    offset: tuple = (0, 0)
    tile: tuple = None
    tile_offset: tuple = (0, 0)
    starts: bool = False       # SOP before each packet
    ends: bool = False         # EPH after each packet header
    packed: str = None         # "main" (PPM) or "tile" (PPT): the packet headers apart
    changes: list = None       # POC: (first resolution, first component, layers, end resolution, end component, order)
    parts: int = 1             # tile-parts a tile
    interleave: bool = False   # every tile's first part, then every tile's second
    unknown_length: bool = False  # the last tile-part's length written as 0: to the end


# ---------------------------------------------------------------- wavelets (Annex F)

def forward(row, start, reversible):
    """One row or column whose first sample is at `start`: (low, high)."""
    n = len(row)
    if n == 1:
        value = row[0]
        return ([value], []) if start % 2 == 0 else ([], [value * 2 if reversible else value])

    def get(x, i):
        i -= start
        period = 2 * (n - 1)
        i %= period
        return x[i if i < n else period - i]

    x = list(row)

    def lift(parity, change):
        old = list(x)
        for i in range(start, start + n):
            if i % 2 == parity:
                x[i - start] = change(old[i - start], get(old, i - 1), get(old, i + 1))

    if reversible:
        lift(1, lambda v, a, b: v - (a + b >> 1))
        lift(0, lambda v, a, b: v + (a + b + 2 >> 2))
    else:
        for parity, factor in ((1, -1.586134342059924), (0, -0.052980118572961), (1, 0.882911075530934), (0, 0.443506852043971)):
            lift(parity, lambda v, a, b, f=factor: v + f * (a + b))
        k = 1.230174104914001
        x = [v / k if (i + start) % 2 == 0 else v * k for i, v in enumerate(x)]
    return [v for i, v in enumerate(x) if (i + start) % 2 == 0], [v for i, v in enumerate(x) if (i + start) % 2 == 1]


def split(rows, width, x0, y0, reversible):
    """One level of two dimensions: columns, then rows. LL, HL, LH and HH as rows."""
    columns = [forward([row[x] for row in rows], y0, reversible) for x in range(width)] if rows else []
    lows = [[c[0][y] for c in columns] for y in range(len(columns[0][0]) if columns else 0)]
    highs = [[c[1][y] for c in columns] for y in range(len(columns[0][1]) if columns else 0)]
    low = [forward(r, x0, reversible) for r in lows] if width else []
    high = [forward(r, x0, reversible) for r in highs] if width else []
    return [r[0] for r in low], [r[1] for r in low], [r[0] for r in high], [r[1] for r in high]


# ---------------------------------------------------------------- code-blocks (Annex D)

RUN, UNIFORM = 17, 18
SIGNS = {(1, 1): (13, 0), (1, 0): (12, 0), (1, -1): (11, 0), (0, 1): (10, 0), (0, 0): (9, 0), (0, -1): (10, 1), (-1, 1): (11, 1), (-1, 0): (12, 1),
         (-1, -1): (13, 1)}


def zero_context(orientation, h, v, d):
    if orientation == 1:  # HL
        h, v = v, h
    if orientation == 3:
        s = h + v
        return 8 if d >= 3 else (7 if s else 6) if d == 2 else (5 if s >= 2 else 3 + s) if d == 1 else min(s, 2)
    if h == 2:
        return 8
    if h == 1:
        return 7 if v else 6 if d else 5
    return 2 + v if v else min(d, 2)


class RawBits:
    """Bits as they are, a 0 after every byte of ones."""

    def __init__(self):
        self.out, self.value, self.left = bytearray(), 0, 8

    def put(self, bit):
        self.left -= 1
        self.value |= bit << self.left
        if self.left == 0:
            self.out.append(self.value)
            self.left, self.value = 7 if self.value == 0xFF else 8, 0

    def finish(self):
        bit = 0
        while self.left != 8 and not (self.left == 7 and self.out and self.out[-1] == 0xFF):
            self.put(bit)
            bit ^= 1
        while self.out and self.out[-1] == 0xFF:
            self.out.pop()
        return bytes(self.out)


def initial():
    return {("j", 0): [4, 0], ("j", RUN): [3, 0], ("j", UNIFORM): [46, 0]}


def predictable(mq):
    """D.4.2's termination: the bytes a decoder that checks for errors expects."""
    k = 12 - mq.ct
    mq.c <<= mq.ct
    mq.ct = 0
    while k > 0:
        mq._byte()
        k -= mq.ct
        mq.c <<= mq.ct
        mq.ct = 0
    if mq.out[-1] != 0xFF:
        mq._byte()
    return bytes(mq.out[1:-1])


def code_block(values, orientation, style):
    """A block's magnitudes and signs: how many bit planes it has, and its segments as (passes, bytes)."""
    h, w = len(values), len(values[0])
    planes = max((abs(v) for row in values for v in row), default=0).bit_length()
    if planes == 0:
        return 0, []
    significant, refined = {}, set()
    segments, passes = [], 0
    mq, raw = MqEncoder(initial()), None

    def around(x, y):
        low = style & CAUSAL and y % 4 == 3
        def on(i, j):
            return 1 if (x + i, y + j) in significant and not (low and j == 1) else 0
        return on(-1, 0) + on(1, 0), on(0, -1) + on(0, 1), on(-1, -1) + on(1, -1) + on(-1, 1) + on(1, 1)

    def put(context, bit):
        if raw is not None:
            raw.put(bit)
        else:
            mq.encode(("j", context), bit)

    def sign(x, y):
        low = style & CAUSAL and y % 4 == 3
        def of(i, j):
            return 0 if low and j == 1 else significant.get((x + i, y + j), 0)
        horizontal, vertical = (max(-1, min(1, of(-1, 0) + of(1, 0))), max(-1, min(1, of(0, -1) + of(0, 1))))
        negative = int(values[y][x] < 0)
        if raw is not None:
            raw.put(negative)
        else:
            context, turned = SIGNS[horizontal, vertical]
            mq.encode(("j", context), negative ^ turned)
        significant[x, y] = -1 if negative else 1

    def stripes():
        for top in range(0, h, 4):
            for x in range(w):
                yield top, x, range(top, min(top + 4, h))

    count = 0
    for p in reversed(range(planes)):
        visited = set()
        for kind in (0, 1, 2) if p < planes - 1 else (2,):
            lazy = style & BYPASS and planes - 1 - p >= 4 and kind < 2
            if lazy and raw is None:
                raw = RawBits()
            for top, x, ys in stripes():
                if kind == 2 and len(ys) == 4 and all((x, y) not in significant and (x, y) not in visited and around(x, y) == (0, 0, 0) for y in ys):
                    ones = [y for y in ys if abs(values[y][x]) >> p & 1]
                    put(RUN, int(bool(ones)))
                    if not ones:
                        continue
                    put(UNIFORM, ones[0] - top >> 1)
                    put(UNIFORM, ones[0] - top & 1)
                    sign(x, ones[0])
                    ys = range(ones[0] + 1, top + 4)
                for y in ys:
                    bit = abs(values[y][x]) >> p & 1
                    if kind == 1:
                        if (x, y) in significant and (x, y) not in visited:
                            put(16 if (x, y) in refined else 15 if sum(around(x, y)) else 14, bit)
                            refined.add((x, y))
                        continue
                    if (x, y) in significant or (x, y) in visited:
                        continue
                    context = zero_context(orientation, *around(x, y))
                    if kind == 0 and context == 0:
                        continue
                    put(context, bit)
                    if kind == 0:
                        visited.add((x, y))
                    if bit:
                        sign(x, y)
            if kind == 2 and style & SEGMENTS:
                for bit in (1, 0, 1, 0):
                    put(UNIFORM, bit)
            count += 1
            last = p == 0 and kind == 2
            next_lazy = style & BYPASS and (planes - 1 - p >= 4 if kind == 0 else planes - p >= 4 if kind == 2 else False)
            if last or style & TERMINATE or raw is not None and kind == 1 or raw is None and next_lazy:
                if raw is not None:
                    data, raw = raw.finish(), None
                else:
                    data = predictable(mq) if style & PREDICTABLE else mq.flush()
                    mq.restart()
                segments.append((count, data))
                count = 0
            if style & RESET:
                mq.contexts = initial()
    return planes, segments


# ---------------------------------------------------------------- packets (Annex B)

class HeaderBits:
    """Bits of a packet header: after a byte of ones, one of seven."""

    def __init__(self):
        self.out, self.value, self.left = bytearray(), 0, 8

    def put(self, bit):
        self.left -= 1
        self.value |= bit << self.left
        if self.left == 0:
            self.out.append(self.value)
            self.left, self.value = 7 if self.value == 0xFF else 8, 0

    def number(self, value, bits):
        for i in reversed(range(bits)):
            self.put(value >> i & 1)

    def finish(self):
        if self.left != 8:
            full = self.value == 0xFF
            self.out.append(self.value)
            if full:
                self.out.append(0)
        if self.out and self.out[-1] == 0xFF:
            self.out.append(0)
        return bytes(self.out)


class TagTree:
    def __init__(self, width, height, values):
        self.levels = [(width, height, list(values))]
        while width * height > 1:
            w, h = (width + 1) // 2, (height + 1) // 2
            old = self.levels[-1][2]
            self.levels.append((w, h, [min(old[j * width + i] for j in range(2 * y, min(2 * y + 2, height)) for i in range(2 * x, min(2 * x + 2, width)))
                                       for y in range(h) for x in range(w)]))
            width, height = w, h
        self.low = [[0] * len(v) for _, _, v in self.levels]
        self.known = [[False] * len(v) for _, _, v in self.levels]

    def encode(self, bits, x, y, threshold):
        low = 0
        for k in reversed(range(len(self.levels))):
            width, _, values = self.levels[k]
            i = (y >> k) * width + (x >> k)
            low = max(low, self.low[k][i])
            while low < threshold and not self.known[k][i]:
                if low < values[i]:
                    bits.put(0)
                    low += 1
                else:
                    bits.put(1)
                    self.known[k][i] = True
            if self.known[k][i]:
                low = values[i]
            self.low[k][i] = low


def up(a, b):
    return -(-a // b)


@dataclass
class Precinct:
    bands: list   # of (across, down, blocks: [(planes missing, segments)], inclusion, missing planes, Lblock)


def tile_component(plane, coding, box, transformed, wanted_bits):
    """A tile's component: its precincts by resolution, with its code-blocks coded."""
    x0, y0, x1, y1 = box
    rows, resolutions = transformed, []
    bands = {}
    place = (x0, y0, x1, y1)
    for level in range(1, coding.levels + 1):
        width = place[2] - place[0]
        ll, hl, lh, hh = split(rows, width, place[0], place[1], coding.reversible)
        r = coding.levels - level + 1
        bands[r] = [(1, hl), (2, lh), (3, hh)]
        resolutions.insert(0, place)
        place = tuple(up(v, 2) for v in place)
        rows = ll
    bands[0] = [(0, rows)]
    resolutions.insert(0, place)
    steps, made = [], []
    for r in range(coding.levels + 1):
        rx0, ry0, rx1, ry1 = resolutions[r]
        ppx, ppy = coding.precincts[r] if coding.precincts else (15, 15)
        across = up(rx1, 1 << ppx) - (rx0 >> ppx) if rx1 > rx0 else 0
        down = up(ry1, 1 << ppy) - (ry0 >> ppy) if ry1 > ry0 else 0
        precincts = [Precinct([]) for _ in range(across * down)]
        level = coding.levels - max(r - 1, 0) if r else coding.levels
        for orientation, coefficients in bands[r]:
            gain = {0: 0, 1: 1, 2: 1, 3: 2}[orientation]
            if coding.reversible:
                exponent, mantissa, planes = wanted_bits + gain, 0, coding.guard + wanted_bits + gain - 1
                numbers = coefficients
            else:
                exponent = wanted_bits + 4
                if coding.derived and r:
                    exponent -= coding.levels - level
                mantissa = 512
                step = 2.0 ** (wanted_bits + gain - exponent) * (1 + mantissa / 2048)
                planes = coding.guard + exponent - 1
                numbers = [[(-1 if v < 0 else 1) * int(abs(v) / step) for v in row] for row in coefficients]
            steps.append((exponent, mantissa))
            assert max((abs(v) for row in numbers for v in row), default=0).bit_length() <= planes
            if coding.raised:
                h, w = len(numbers), len(numbers[0]) if numbers else 0
                assert coding.raised >= planes
                numbers = [[v << coding.raised if h // 4 <= y < h - h // 4 and w // 4 <= x < w - w // 4 and v >= 0 else
                            -(-v << coding.raised) if h // 4 <= y < h - h // 4 and w // 4 <= x < w - w // 4 else v for x, v in enumerate(row)]
                           for y, row in enumerate(numbers)]
                planes += coding.raised
            # The band's own corner on its grid, and a precinct's share of it.
            half = 0 if r == 0 else 1
            offx, offy = orientation & 1, orientation >> 1
            size = 1 << level
            bx0 = up(x0 - (offx << level - 1 if r else 0), size)
            by0 = up(y0 - (offy << level - 1 if r else 0), size)
            bx1 = up(x1 - (offx << level - 1 if r else 0), size)
            by1 = up(y1 - (offy << level - 1 if r else 0), size)
            assert bx1 <= bx0 or by1 <= by0 or (by1 - by0, bx1 - bx0) == (len(numbers), len(numbers[0])), (orientation, r)
            cbx, cby = min(coding.block[0], ppx - half), min(coding.block[1], ppy - half)
            for q, precinct in enumerate(precincts):
                px, py = q % across + (rx0 >> ppx), q // across + (ry0 >> ppy)
                left, top = max(bx0, px << ppx - half), max(by0, py << ppy - half)
                right, bottom = min(bx1, px + 1 << ppx - half), min(by1, py + 1 << ppy - half)
                if right <= left or bottom <= top:
                    precinct.bands.append(None)
                    continue
                c0, r0 = left >> cbx, top >> cby
                w, h = up(right, 1 << cbx) - c0, up(bottom, 1 << cby) - r0
                blocks = []
                for j in range(h):
                    for i in range(w):
                        bl, bt = max(left, c0 + i << cbx), max(top, r0 + j << cby)
                        br, bb = min(right, c0 + i + 1 << cbx), min(bottom, r0 + j + 1 << cby)
                        used, segments = code_block([row[bl - bx0:br - bx0] for row in numbers[bt - by0:bb - by0]], orientation, coding.style)
                        blocks.append((planes - used, segments))
                precinct.bands.append((w, h, blocks))
        made.append((across, down, precincts, ppx, ppy))
    return resolutions, made, steps


def share(segments, layers):
    """A block's passes by layer: the segments cut at whole segments (a terminated one a layer, in turn)."""
    each = [[] for _ in range(layers)]
    for i, segment in enumerate(segments):
        each[min(i * layers // max(1, len(segments)), layers - 1)].append(segment)
    return each


class PacketWriter:
    def __init__(self, precinct, layers):
        self.bands = []
        for band in precinct.bands:
            if band is None:
                continue
            w, h, blocks = band
            by_layer = [share(s, layers) for _, s in blocks]
            first = [next((l for l, part in enumerate(parts) if part), layers) for parts in by_layer]
            self.bands.append((w, h, by_layer, first, TagTree(w, h, first), TagTree(w, h, [m for m, _ in blocks]), [m for m, _ in blocks], [3] * len(blocks)))

    def write(self, layer):
        bits, body = HeaderBits(), b""
        if not any(parts[layer] for band in self.bands for parts in band[2]):
            bits.put(0)
            return bits.finish(), b""
        bits.put(1)
        for w, h, by_layer, first, inclusion, missing, zero, lengths in self.bands:
            for k in range(w * h):
                part = by_layer[k][layer]
                if first[k] < layer:
                    bits.put(int(bool(part)))
                else:
                    inclusion.encode(bits, k % w, k // w, layer + 1)
                if not part:
                    continue
                if first[k] == layer:
                    for threshold in range(1, zero[k] + 2):
                        missing.encode(bits, k % w, k // w, threshold)
                passes = sum(n for n, _ in part)
                if passes == 1:
                    bits.put(0)
                elif passes == 2:
                    bits.number(0b10, 2)
                elif passes <= 5:
                    bits.number(0b11 << 2 | passes - 3, 4)
                elif passes <= 36:
                    bits.number(0b1111 << 5 | passes - 6, 9)
                else:
                    bits.number(0b111111111 << 7 | passes - 37, 16)
                need = max(len(data).bit_length() - (n.bit_length() - 1) for n, data in part)
                while lengths[k] < need:
                    bits.put(1)
                    lengths[k] += 1
                bits.put(0)
                for n, data in part:
                    bits.number(len(data), lengths[k] + n.bit_length() - 1)
                    body += data
        return bits.finish(), body


def progression(tile, order, layers, resolutions, components, box):
    """B.12: the packets (layer, resolution, component, precinct) of one progression, in order."""
    parts, planes = tile
    found = []
    for c in components:
        place, made, _ = parts[c]
        levels = len(made) - 1
        for r in resolutions:
            if r > levels:
                continue
            across, down, precincts, ppx, ppy = made[r]
            rx0, ry0 = place[r][0], place[r][1]
            for q in range(across * down):
                # Where on the reference grid the precinct comes up: its corner, or the tile's when it began before it.
                x = max(((rx0 >> ppx) + q % across << ppx + levels - r) * planes[c].dx, box[0])
                y = max(((ry0 >> ppy) + q // across << ppy + levels - r) * planes[c].dy, box[1])
                for l in range(layers):
                    found.append(((l, r, c, q), (x, y)))
    keys = {LRCP: lambda p, at: (p[0], p[1], p[2], p[3]), RLCP: lambda p, at: (p[1], p[0], p[2], p[3]),
            RPCL: lambda p, at: (p[1], at[1], at[0], p[2], p[3], p[0]), PCRL: lambda p, at: (at[1], at[0], p[2], p[1], p[3], p[0]),
            CPRL: lambda p, at: (p[2], at[1], at[0], p[1], p[3], p[0])}
    return [p for p, at in sorted(found, key=lambda f: keys[order](*f))]


# ---------------------------------------------------------------- the codestream (Annex A)

def marker(code, body):
    return struct.pack(">HH", code, len(body) + 2) + body


def coding_style(coding):
    out = bytes([coding.levels, coding.block[0] - 2, coding.block[1] - 2, coding.style, 1 if coding.reversible else 0])
    return out + (bytes(h << 4 | w for w, h in coding.precincts) if coding.precincts else b"")


def quantization(coding, steps):
    if coding.reversible:
        return bytes([coding.guard << 5]) + bytes(e << 3 for e, _ in steps)
    steps = steps[:1] if coding.derived else steps
    return bytes([coding.guard << 5 | (1 if coding.derived else 2)]) + b"".join(struct.pack(">H", e << 11 | m) for e, m in steps)


def encode(planes, width, height, options=None):
    """The codestream of an image of `width` x `height` on the reference grid (its offset not counted)."""
    o = options or Options()
    x0, y0 = o.offset
    x1, y1 = x0 + width, y0 + height
    tw, th = o.tile or (x1 - o.tile_offset[0], y1 - o.tile_offset[1])
    tx, ty = o.tile_offset
    out = struct.pack(">HIIIIIIIIH", 0, x1, y1, x0, y0, tw, th, tx, ty, len(planes))
    for p in planes:
        out += bytes([p.bits - 1 | (0x80 if p.signed else 0), p.dx, p.dy])
    codings = [o.components.get(c, o.coding) for c in range(len(planes))]
    tiles = []
    for q in range(up(y1 - ty, th)):
        for p in range(up(x1 - tx, tw)):
            box = (max(tx + p * tw, x0), max(ty + q * th, y0), min(tx + (p + 1) * tw, x1), min(ty + (q + 1) * th, y1))
            samples, parts = [], []
            for plane in planes:
                bx0, by0, bx1, by1 = up(box[0], plane.dx), up(box[1], plane.dy), up(box[2], plane.dx), up(box[3], plane.dy)
                ox, oy = up(x0, plane.dx), up(y0, plane.dy)
                middle = 0 if plane.signed else 1 << plane.bits - 1
                samples.append(([[v - middle for v in row[bx0 - ox:bx1 - ox]] for row in plane.rows[by0 - oy:by1 - oy]], (bx0, by0, bx1, by1)))
            if o.transform:
                r, g, b = (samples[c][0] for c in range(3))
                if codings[0].reversible:
                    light = [[a + 2 * d + e >> 2 for a, d, e in zip(*rows)] for rows in zip(r, g, b)]
                    blue = [[e - d for d, e in zip(*rows)] for rows in zip(g, b)]
                    red = [[a - d for a, d in zip(*rows)] for rows in zip(r, g)]
                else:
                    def mix(kr, kg, kb):
                        return [[kr * a + kg * d + kb * e for a, d, e in zip(*rows)] for rows in zip(r, g, b)]
                    light, blue, red = mix(0.299, 0.587, 0.114), mix(-0.168736, -0.331264, 0.5), mix(0.5, -0.418688, -0.081312)
                samples[:3] = [(light, samples[0][1]), (blue, samples[1][1]), (red, samples[2][1])]
            for c, plane in enumerate(planes):
                extra = 1 if o.transform and codings[c].reversible and c in (1, 2) else 0
                parts.append(tile_component(plane, codings[c], samples[c][1], samples[c][0], plane.bits + extra))
            tiles.append((box, parts))
    steps = [parts[2] for parts in tiles[0][1]]
    scod = (1 if o.coding.precincts else 0) | (2 if o.starts else 0) | (4 if o.ends else 0)
    main = b"\xff\x4f" + marker(0xFF51, out)
    main += marker(0xFF52, bytes([scod, o.order]) + struct.pack(">H", o.layers) + bytes([1 if o.transform else 0]) + coding_style(o.coding))
    plain = next((c for c in range(len(planes)) if c not in o.components), 0)
    main += marker(0xFF5C, quantization(o.coding, steps[plain]))
    for c in range(len(planes)):
        if c in o.components:
            main += marker(0xFF53, bytes([c, 1 if codings[c].precincts else 0]) + coding_style(codings[c]))
        if c in o.components or codings[c].reversible and steps[c] != steps[plain]:
            main += marker(0xFF5D, bytes([c]) + quantization(codings[c], steps[c]))
        if codings[c].raised:
            main += marker(0xFF5E, bytes([c, 0, codings[c].raised]))
    if o.changes:
        main += marker(0xFF5F, b"".join(struct.pack(">BBHBBB", *change) for change in o.changes))
    main += marker(0xFF64, struct.pack(">H", 1) + b"Idrak fixture")

    written, headers_apart = [], []
    for index, (box, parts) in enumerate(tiles):
        writers, sequence, seen = {}, [], set()
        every = [(0, 0, o.layers, 33, len(planes), o.order)] if not o.changes else o.changes
        for r0, c0, layers, r1, c1, order in every:
            for packet in progression((parts, planes), order, layers, range(r0, r1), range(c0, min(c1, len(planes))), box):
                if packet not in seen:
                    seen.add(packet)
                    sequence.append(packet)
        bodies = [[] for _ in range(o.parts)]
        heads = [[] for _ in range(o.parts)]
        last = {}
        for n, (l, r, c, q) in enumerate(sequence):
            assert last.get((r, c, q), -1) == l - 1, "the layers of a precinct out of order"
            last[r, c, q] = l
            writer = writers.setdefault((r, c, q), PacketWriter(parts[c][1][r][2][q], o.layers))
            head, body = writer.write(l)
            head += b"\xff\x92" if o.ends else b""
            part = n * o.parts // len(sequence)
            start = struct.pack(">HHH", 0xFF91, 4, n & 0xFFFF) if o.starts else b""
            if o.packed:
                heads[part].append(head)
                bodies[part].append(start + body)
            else:
                bodies[part].append(start + head + body)
        for part in range(o.parts):
            header = b""
            if o.packed == "tile":
                header = marker(0xFF61, bytes([part]) + b"".join(heads[part]))
            headers_apart.append(((part, index) if o.interleave else (index, part), b"".join(heads[part])))
            written.append(((part, index) if o.interleave else (index, part), index, part, header, b"".join(bodies[part])))
    written.sort(key=lambda w: w[0])
    if o.packed == "main":
        pieces = b"".join(struct.pack(">I", len(h)) + h for _, h in sorted(headers_apart))
        cut = len(pieces) // 2  # two markers, the second going on where the first stops
        main += marker(0xFF60, b"\0" + pieces[:cut]) + marker(0xFF60, b"\1" + pieces[cut:])
    data = main
    for n, (_, index, part, header, body) in enumerate(written):
        length = 12 + len(header) + 2 + len(body)
        if o.unknown_length and n == len(written) - 1:
            length = 0
        data += struct.pack(">HHHIBB", 0xFF90, 10, index, length, part, o.parts) + header + b"\xff\x93" + body
    return data + b"\xff\xd9"


# ---------------------------------------------------------------- JP2 files (Annex I)

def box(kind, data):
    return struct.pack(">I", len(data) + 8) + kind + data


def jp2(codestream, width, height, components, bits, colour, palette=None, mapping=None, channels=None, profile=None, extra=b""):
    """A JP2 file. `bits` as the box holds them (one less than there are, 0x80 more for signed), one for all or one a
    component; `colour` the enumerated space (16 sRGB, 17 grey, 18 sYCC, 12 CMYK) or None with `profile` bytes; `palette` (bits, rows of entries); `mapping` of (component,
    type, column); `channels` of (channel, type, association)."""
    several = isinstance(bits, (list, tuple))
    inside = box(b"ihdr", struct.pack(">IIHBBBB", height, width, components, 0xFF if several else bits, 7, 0, 0))
    if several:
        inside += box(b"bpcc", bytes(bits))
    inside += box(b"colr", bytes([2, 0, 0]) + profile if colour is None else struct.pack(">BBBI", 1, 0, 0, colour))
    if palette:
        depth, entries = palette
        inside += box(b"pclr", struct.pack(">HB", len(entries), len(entries[0])) + bytes([depth - 1] * len(entries[0])) + b"".join(bytes(e) for e in entries))
    if mapping:
        inside += box(b"cmap", b"".join(struct.pack(">HBB", *m) for m in mapping))
    if channels:
        inside += box(b"cdef", struct.pack(">H", len(channels)) + b"".join(struct.pack(">HHH", *c) for c in channels))
    return box(b"jP  ", b"\r\n\x87\n") + box(b"ftyp", b"jp2 \0\0\0\0jp2 ") + box(b"jp2h", inside) + extra + box(b"jp2c", codestream)
