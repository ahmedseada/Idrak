"""The arithmetic encoder JBIG2 (ITU-T T.88, Annex E) and JPEG 2000 (ITU-T T.800, Annex C) share, written from the
standards' flow charts for the fixtures alone. Contexts are any hashable values, each in state 0 with 0 as the likelier
symbol until it is met (or set beforehand, as JPEG 2000 does with three of them)."""

# Qe, next state after the likelier symbol, after the other, whether the likelier symbol changes.
STATES = [
    (0x5601, 1, 1, 1), (0x3401, 2, 6, 0), (0x1801, 3, 9, 0), (0x0AC1, 4, 12, 0), (0x0521, 5, 29, 0), (0x0221, 38, 33, 0),
    (0x5601, 7, 6, 1), (0x5401, 8, 14, 0), (0x4801, 9, 14, 0), (0x3801, 10, 14, 0), (0x3001, 11, 17, 0), (0x2401, 12, 18, 0),
    (0x1C01, 13, 20, 0), (0x1601, 29, 21, 0), (0x5601, 15, 14, 1), (0x5401, 16, 14, 0), (0x5101, 17, 15, 0), (0x4801, 18, 16, 0),
    (0x3801, 19, 17, 0), (0x3401, 20, 18, 0), (0x3001, 21, 19, 0), (0x2801, 22, 19, 0), (0x2401, 23, 20, 0), (0x2201, 24, 21, 0),
    (0x1C01, 25, 22, 0), (0x1801, 26, 23, 0), (0x1601, 27, 24, 0), (0x1401, 28, 25, 0), (0x1201, 29, 26, 0), (0x1101, 30, 27, 0),
    (0x0AC1, 31, 28, 0), (0x09C1, 32, 29, 0), (0x08A1, 33, 30, 0), (0x0521, 34, 31, 0), (0x0441, 35, 32, 0), (0x02A1, 36, 33, 0),
    (0x0221, 37, 34, 0), (0x0141, 38, 35, 0), (0x0111, 39, 36, 0), (0x0085, 40, 37, 0), (0x0049, 41, 38, 0), (0x0025, 42, 39, 0),
    (0x0015, 43, 40, 0), (0x0009, 44, 41, 0), (0x0005, 45, 42, 0), (0x0001, 45, 43, 0), (0x5601, 46, 46, 0),
]


class MqEncoder:
    def __init__(self, contexts=None):
        self.contexts = {} if contexts is None else contexts  # context -> [state, likelier symbol]
        self.restart()

    def restart(self):
        """A new codeword, the contexts kept."""
        self.a, self.c, self.ct = 0x8000, 0, 12
        self.out = bytearray(b"\0")  # the byte before the first, which a carry never reaches

    def encode(self, context, bit):
        state = self.contexts.setdefault(context, [0, 0])
        qe, likely, unlikely, switch = STATES[state[0]]
        self.a -= qe
        if bit == state[1]:
            if self.a & 0x8000:
                self.c += qe
                return
            if self.a < qe:
                self.a = qe
            else:
                self.c += qe
            state[0] = likely
        else:
            if self.a < qe:
                self.c += qe
            else:
                self.a = qe
            if switch:
                state[1] ^= 1
            state[0] = unlikely
        while True:
            self.a = self.a << 1 & 0xFFFF
            self.c <<= 1
            self.ct -= 1
            if self.ct == 0:
                self._byte()
            if self.a & 0x8000:
                break

    def _byte(self):
        if self.out[-1] != 0xFF and self.c >= 0x8000000:
            self.out[-1] += 1
            if self.out[-1] == 0xFF:
                self.c &= 0x7FFFFFF
        if self.out[-1] == 0xFF:
            self.out.append(self.c >> 20 & 0xFF)
            self.c &= 0xFFFFF
            self.ct = 7
        else:
            self.out.append(self.c >> 19 & 0xFF)
            self.c &= 0x7FFFF
            self.ct = 8

    def flush(self):
        """The codeword's bytes (without an end marker, nor a 0xFF at its end)."""
        limit = self.c + self.a
        self.c |= 0xFFFF
        if self.c >= limit:
            self.c -= 0x8000
        self.c <<= self.ct
        self._byte()
        self.c <<= self.ct
        self._byte()
        data = bytes(self.out[1:])
        return data[:-1] if data.endswith(b"\xff") else data
