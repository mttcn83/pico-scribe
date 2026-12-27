"""Score complete Nano hypotheses with a memory-mapped English language model."""

import math
import mmap
import re
import struct
import sys
import zlib
from bisect import bisect_left
from functools import lru_cache
from pathlib import Path

_HEADER = struct.Struct("<8s6I6d")
_WORDS = re.compile("[A-Za-z0-9']+")
_LM_WORDS = re.compile("[A-Z0-9]+(?:'[A-Z]+)*")


# The written-language model tends to penalize spoken reductions, pauses
# and restarts even when they have strong support from the speech model.
_SPOKEN = frozenset(
    "UH UM UHH UMM ER AH HMM MM MHMM UHM ERM "
    "WANNA GONNA KINDA GOTTA GIMME GOTCHA SORTA DUNNO LEMME".split()
)


def _keep_spoken(first, selected, pooled):
    """Protect a complete acoustic prediction from a text-only deletion."""
    if len(first) == len(selected):
        return False
    for i, word in enumerate(first):
        if word in _SPOKEN or (i and word == first[i - 1]):
            return True
    missing = len(first) - len(selected)
    if missing < 1 or not selected or pooled[first][0] <= pooled[selected][0]:
        return False
    # Check for one missing span anywhere, including either endpoint.
    i = 0
    while i < len(selected) and first[i] == selected[i]:
        i += 1
    return first[i + missing :] == selected[i:]


def _edge(ids, costs, start, end, word):
    # The most frequent 16,384 successors have an eight-bit cost. Others
    # use two of those bits to distinguish up to four rare successor IDs.
    if word < 16384:
        j = bisect_left(ids, word, start, end)
        if j < end and ids[j] == word:
            return j, costs[j] / 44
    else:
        suffix, key = divmod(word - 16384, 49152)
        key += 16384
        j = bisect_left(ids, key, start, end)
        while j < end and ids[j] == key:
            cost = costs[j]
            if cost >> 6 == suffix:
                return j, (cost & 63) / 11
            j += 1
    return -1, 0.0


class Ranker:
    """Choose one of the supplied candidates, in descending Nano beam order."""

    def __init__(self, path=None):
        path = Path(path) if path is not None else Path(__file__).with_name("ranker.bin")
        with path.open("rb") as f:
            data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if len(data) < _HEADER.size:
            data.close()
            raise ValueError("Incomplete Nano ranking index")
        magic, n, u, b, t, r, k, *self.c = _HEADER.unpack_from(data)
        ranklen = 2 * ((b + 31) // 32)
        length = _HEADER.size + 12 * n + 4 * (u + 1 + ranklen + r)
        length += 2 * u + 3 * (b + t) + k
        if sys.byteorder != "little" or magic != b"NRANK03\0" or len(data) != length:
            data.close()
            raise ValueError("Incompatible Nano ranking index")
        self.data = data
        self.views = []
        pos = _HEADER.size

        def read(fmt, count):
            nonlocal pos
            end = pos + struct.calcsize(fmt) * count
            view = memoryview(data)[pos:end].cast(fmt)
            pos = end
            self.views.append(view)
            return view

        self.index = read("Q", n)
        self.bias = read("f", n)
        self.rows = read("I", u + 1)
        self.rank = read("I", ranklen)
        self.prefix = read("I", r)
        self.uni = read("H", u)
        self.bid = read("H", b)
        self.tid = read("H", t)
        self.bc = read("B", b)
        self.tc = read("B", t)
        self.key_start = pos
        self.lookup = lru_cache(maxsize=3072)(self._lookup)
        self.conditional = lru_cache(maxsize=3072)(self._conditional)

    def close(self):
        if self.data.closed:
            return
        self.lookup.cache_clear()
        self.conditional.cache_clear()
        for view in self.views:
            view.release()
        self.data.close()

    def _lookup(self, word):
        # A fingerprint narrows the range. Always compare the actual word
        # before accepting an entry, even if only one fingerprint matched.
        target = word.encode("ascii")
        key = zlib.crc32(target) & 0x1FFFFFF
        j = bisect_left(self.index, key << 39)
        while j < len(self.index):
            entry = self.index[j]
            if entry >> 39 != key:
                break
            start = self.key_start + ((entry >> 18) & 0x1FFFFF)
            if self.data[start : start + len(target) + 1] == target + b"\0":
                return entry & 262143, self.bias[j]
            j += 1
        return 1, self.c[5]

    def _conditional(self, b, c):
        row = self.rows[b]
        j, cost = _edge(self.bid, self.bc, row >> 8, self.rows[b + 1] >> 8, c)
        if j < 0:
            return self.uni[c] / 256 + ((row & 255) - 32) / 32, None
        # A bitmap maps bigrams with three-word successors to their child rows.
        block = 2 * (j >> 5)
        bits = self.rank[block + 1]
        mask = 1 << (j & 31)
        if bits & mask:
            return cost, self.rank[block] + (bits & (mask - 1)).bit_count()
        return cost, None

    def _prior(self, seq):
        x = self.c
        bias = x[2] * len(seq) + x[3] * sum(map(len, seq))
        ids = []
        for word in seq:
            wid, bonus = self.lookup(word)
            ids.append(wid)
            bias += bonus
        # The language model treats leading/trailing apostrophes separately.
        text = " ".join(seq)
        if "'" in text:
            ids = [self.lookup(w)[0] for w in _LM_WORDS.findall(text)]
        ids.append(0)
        b, prefix = 2, None
        total = 0.0
        for c in ids:
            cost, new = self.conditional(b, c)
            if prefix is not None:
                entry = self.prefix[prefix]
                end = self.prefix[prefix + 1] >> 8
                j, value = _edge(self.tid, self.tc, entry >> 8, end, c)
                cost = value if j >= 0 else cost + ((entry & 255) - 32) / 32
            total += cost
            b, prefix = c, new
        return bias - x[4] * total

    def choose(self, options):
        """Pass (text, mean log probability, generated length including EOS) triples."""
        if not options:
            raise ValueError("At least one complete candidate is required")
        if len(options) == 1:
            return options[0][0]
        words = [
            tuple(_WORDS.findall(t.upper()))
            if t.isascii()
            else tuple(w.upper() for w in _WORDS.findall(t))
            for t, _, _ in options
        ]
        if all(seq == words[0] for seq in words):
            return options[0][0]
        _, avg0, n0 = options[0]
        x = self.c
        pooled = {}
        total = 0.0
        for i, (seq, (_, avg, n)) in enumerate(zip(words, options)):
            gap = (avg - avg0) * n0
            mass = math.exp(gap)
            score = x[0] * gap + x[1] * n + (0.0625 if i == 0 else 0.0)
            if seq in pooled:
                pooled[seq][0] += mass
                if score > pooled[seq][1]:
                    pooled[seq][1:] = [score, i]
            else:
                pooled[seq] = [mass, score, i]
            total += mass
        # Retain the strongest capitalization/punctuation variant of each
        # sequence while pooling 20% of the acoustic evidence from all variants.
        # A repeated word can also split into the same two common words,
        # earning the frequency bonus for each fragment several times. Only
        # break near ties when candidates spell exactly the same characters
        # and differ at multiple boundaries. Never join or delete words here.
        boundaries = {}
        if len({len(seq) for seq in pooled}) > 1:
            for seq in pooled:
                spelling = "".join(seq)
                boundaries[spelling] = max(len(seq), boundaries.get(spelling, 0))
        best, winner = -math.inf, 0
        for seq, (mass, score, i) in pooled.items():
            value = 0.8 * (score + self._prior(seq))
            value += 0.2 * x[0] * math.log(mass / total + 1e-9)
            if boundaries:
                gap = boundaries["".join(seq)] - len(seq)
                if gap >= 2 and all(self.lookup(w)[0] != 1 for w in seq):
                    value += 0.125 * min(gap, 4)
            if value > best:
                best, winner = value, i
        if winner and _keep_spoken(words[0], words[winner], pooled):
            return options[0][0]
        return options[winner][0]


_COMPACT_HEADER = struct.Struct("<8s10I6d")
_MAGIC = b"NRANK04\0"
_BUCKETS = 1 << 14
_BLOCK = 16


class _Rows:
    def __init__(self, read, count, exceptions):
        self.base = read("i", (count + _BLOCK - 1) // _BLOCK)
        self.local = read("H", count)
        self.wide = read("I", exceptions)

    def __getitem__(self, index):
        base = self.base[index // _BLOCK]
        if base >= 0:
            return base + self.local[index]
        return self.wide[~base + index % _BLOCK]


class CompactRanker(Ranker):
    """Share scoring and beam selection with the original. Only storage differs."""

    def __init__(self, path):
        with Path(path).open("rb") as stream:
            data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        self.data = data
        self.views = []
        self.lookup = lru_cache(maxsize=3072)(self._lookup)
        self.conditional = lru_cache(maxsize=3072)(self._conditional)
        try:
            self._open(data)
        except Exception:
            self.close()
            raise

    def _open(self, data):
        if len(data) < _COMPACT_HEADER.size:
            raise ValueError("Truncated header")
        magic, n, u, b, t, r, k, p, w, v, block, *self.c = _COMPACT_HEADER.unpack_from(data)
        if magic != _MAGIC or block != _BLOCK or sys.byteorder != "little":
            raise ValueError("Incompatible compact index")
        pos = _COMPACT_HEADER.size

        def read(fmt, count):
            nonlocal pos
            end = pos + struct.calcsize(fmt) * count
            if end > len(data):
                raise ValueError("Truncated section")
            view = memoryview(data)[pos:end].cast(fmt)
            self.views.append(view)
            pos = end
            return view

        self.starts = read("I", _BUCKETS + 1)
        self.positions = read("I", _BUCKETS + 1)
        self.index = read("I", n)
        self.labels = read("H", n)
        self.palette = read("f", p)
        self.rows = _Rows(read, u + 1, w)
        self.prefix = _Rows(read, r, v)
        self.rank = read("I", 2 * ((b + 31) // 32))
        self.uni = read("H", u)
        self.bid = read("H", b)
        self.tid = read("H", t)
        self.bc = read("B", b)
        self.tc = read("B", t)
        self.key_start = pos
        if pos + k != len(data) or self.starts[-1] != n or self.positions[-1] != k:
            raise ValueError("Unexpected index length")

    def _lookup(self, word):
        text = word.encode("ascii")
        fingerprint = (zlib.crc32(text) & 0x1FFFFFF) >> 5
        bucket = fingerprint >> 6
        key = fingerprint & 63
        end = self.starts[bucket + 1]
        j = bisect_left(self.index, key << 26, self.starts[bucket], end)
        while j < end:
            entry = self.index[j]
            if entry >> 26 != key:
                break
            pos = self.key_start + self.positions[bucket] + ((entry >> 18) & 255)
            if self.data[pos : pos + len(text) + 1] == text + b"\0":
                return entry & 0x3FFFF, self.palette[self.labels[j]]
            j += 1
        return 1, self.c[5]

def open_ranker(path=None):
    """Use the one installed index. Both layouts use identical scoring."""
    path = Path(path) if path is not None else Path(__file__).with_name("ranker.bin")
    with path.open("rb") as stream:
        compact = stream.read(8) == _MAGIC
    return CompactRanker(path) if compact else Ranker(path)
