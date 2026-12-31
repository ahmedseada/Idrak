"""A fax encoder (ITU-T T.4 and T.6) for the fixtures: Group 3 in one and two dimensions and Group 4, with every choice
a PDF's /DecodeParms names, and the damage the tests need. Rows are sequences of 0 (white) and 1 (black)."""

WHITE = """00110101 000111 0111 1000 1011 1100 1110 1111 10011 10100 00111 01000 001000 000011 110100 110101 101010 101011
0100111 0001100 0001000 0010111 0000011 0000100 0101000 0101011 0010011 0100100 0011000 00000010 00000011 00011010 00011011
00010010 00010011 00010100 00010101 00010110 00010111 00101000 00101001 00101010 00101011 00101100 00101101 00000100 00000101
00001010 00001011 01010010 01010011 01010100 01010101 00100100 00100101 01011000 01011001 01011010 01011011 01001010 01001011
00110010 00110011 00110100""".split()
WHITE_MORE = """11011 10010 010111 0110111 00110110 00110111 01100100 01100101 01101000 01100111 011001100 011001101 011010010
011010011 011010100 011010101 011010110 011010111 011011000 011011001 011011010 011011011 010011000 010011001 010011010 011000
010011011""".split()
BLACK = """0000110111 010 11 10 011 0011 0010 00011 000101 000100 0000100 0000101 0000111 00000100 00000111 000011000
0000010111 0000011000 0000001000 00001100111 00001101000 00001101100 00000110111 00000101000 00000010111 00000011000
000011001010 000011001011 000011001100 000011001101 000001101000 000001101001 000001101010 000001101011 000011010010
000011010011 000011010100 000011010101 000011010110 000011010111 000001101100 000001101101 000011011010 000011011011
000001010100 000001010101 000001010110 000001010111 000001100100 000001100101 000001010010 000001010011 000000100100
000000110111 000000111000 000000100111 000000101000 000001011000 000001011001 000000101011 000000101100 000001011010
000001100110 000001100111""".split()
BLACK_MORE = """0000001111 000011001000 000011001001 000001011011 000000110011 000000110100 000000110101 0000001101100
0000001101101 0000001001010 0000001001011 0000001001100 0000001001101 0000001110010 0000001110011 0000001110100
0000001110101 0000001110110 0000001110111 0000001010010 0000001010011 0000001010100 0000001010101 0000001011010
0000001011011 0000001100100 0000001100101""".split()
MORE = """00000001000 00000001100 00000001101 000000010010 000000010011 000000010100 000000010101 000000010110 000000010111
000000011100 000000011101 000000011110 000000011111""".split()  # 1792 to 2560, either colour
VERTICAL = {0: "1", 1: "011", 2: "000011", 3: "0000011", -1: "010", -2: "000010", -3: "0000010"}
PASS, HORIZONTAL, EOL = "0001", "001", "000000000001"


def run(length, black):
    text = ""
    while length >= 2560 + 64:
        text += MORE[-1]
        length -= 2560
    if length >= 1792:
        text += MORE[(length - 1792) // 64]
        length %= 64
    elif length >= 64:
        text += (BLACK_MORE if black else WHITE_MORE)[length // 64 - 1]
        length %= 64
    return text + (BLACK if black else WHITE)[length]


def changes(row):
    """The positions where the colour changes, the row starting white, ended by its width (three times)."""
    found, colour = [], 0
    for x, v in enumerate(row):
        if v != colour:
            found.append(x)
            colour = v
    return found + [len(row)] * 3


def one_dimension(row):
    edges, at, black, text = changes(row), 0, 0, ""
    for edge in edges:
        text += run(edge - at, black)
        at, black = edge, black ^ 1
        if at == len(row):
            return text
    return text


def two_dimensions(row, above):
    """T.4 4.2.1.3 (the same coding as T.6)."""
    width, edges, reference = len(row), changes(row), changes(above)
    a0, colour, text = -1, 0, ""
    while a0 < width:
        a1 = next(e for i, e in enumerate(edges) if e == width or (e > a0 if a0 >= 0 else e >= 0) and i % 2 == colour)
        b = next(i for i, e in enumerate(reference) if e == width or e > a0 and i % 2 == colour)
        b1, b2 = reference[b], reference[min(b + 1, len(reference) - 1)]
        if b2 < a1:
            text += PASS
            a0 = b2
        elif abs(a1 - b1) <= 3:
            text += VERTICAL[a1 - b1]
            a0, colour = a1, colour ^ 1
        else:
            a2 = next(e for i, e in enumerate(edges) if e == width or e > a1 and i % 2 != colour)
            text += HORIZONTAL + run(a1 - max(a0, 0), colour) + run(a2 - a1, colour ^ 1)
            a0 = a2
    return text


def pack(text):
    text += "0" * (-len(text) % 8)
    return bytes(int(text[i:i + 8], 2) for i in range(0, len(text), 8))


def encode(rows, k=0, eol=False, align=False, end=True, eol_align=False, start_eol=False):
    """`rows` as fax data: `k` as /K (above 0: at most k - 1 rows in two dimensions after each in one), an end-of-line
    code before each row after the first (`start_eol`: before the first too), rows starting on whole bytes (`align`;
    `eol_align`: the end-of-line codes ending on them instead), and the end mark (EOFB, or six EOLs)."""
    text, above = "", [0] * len(rows[0])
    for y, row in enumerate(rows):
        tag = "" if k <= 0 else "1" if y % k == 0 else "0"
        if (eol or k > 0) and (y > 0 or start_eol or k > 0):
            if eol_align:
                text += "0" * (-(len(text) + len(EOL)) % 8)
            text += EOL + tag
        if align:
            text += "0" * (-len(text) % 8)
        text += two_dimensions(row, above) if k < 0 or tag == "0" else one_dimension(row)
        above = row
    if end:
        if align and k < 0:
            text += "0" * (-len(text) % 8)
        text += EOL * 2 if k < 0 else (EOL + ("1" if k > 0 else "")) * 6
    return pack(text)
