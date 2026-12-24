"""Per-batch counters, not an additional factor applied to calibrated time."""

from pathlib import Path
from functools import lru_cache
import math, json, bisect


def features(pairs):
    n = k = a = raw = lbl = saturated = span = peak = pages = 0
    kw = qs = hs = overs = nv = nd = 0
    for q, h in pairs:
        n += q
        peak = max(peak, q)
        k += q * h + q * (q + 1) // 2
        q0 = min(q, max(0, 2048 - h))
        nv += q - q0
        qs += q * q
        hs += min(h, 2048)
        kw += h * math.ceil(q / 64)
        nd += int(q == 1)
        overs += (h + q) * max(q - q0, 0)
        a += q0 * h + q0 * (q0 + 1) // 2 + 2048 * (q - q0)
        raw += h
        span += max(0, q - 2048)
        pages += (h + q + 63) // 64
        if q > 1:
            lbl += 1
        saturated += int(q + h > 2048)
    return (
        1,
        n,
        k / 1e4,
        a / 2048,
        len(pairs),
        lbl,
        saturated,
        span,
        peak,
        raw / 1e4,
        pages / 128,
        1 - (1 - 8 / 256) ** n,
        nv,
        qs / 1e4,
        hs / 2048,
        kw / 1e4,
        nd,
        overs / 1e4,
        int(n > 2048),
        int(n >= 4096),
        int(n >= 8192),
        *[
            min(1, n / i)
            for i in (
                4,
                8,
                16,
                32,
                64,
                96,
                128,
                192,
                256,
                512,
                1024,
                1536,
                2048,
                2560,
                3072,
                4096,
                6144,
            )
        ],
        *[math.ceil(n / i) for i in (16, 32, 64, 128, 256, 512)],
    )


def est(pairs, fit):
    f = features(pairs)
    return tuple(max(1.0, sum(x * y for x, y in zip(f, coef))) for coef in fit)


@lru_cache(1)
def table():
    x = json.loads(Path(__file__).with_name("gxuse.json").read_bytes())
    return [None] + x["d"], x["p"]


def vol(rows):
    d, p = table()
    if all(r.query == 1 and r.phase == "decode" for r in rows):
        b = len(rows)
        hist = sum(r.history for r in rows)
        return dd(d, b, hist)
    return est([(r.query, r.history) for r in rows], p)


def dd(d, b, hist):
    x = hist / b
    xs, ys = d[b]
    i = max(1, min(len(xs) - 1, bisect.bisect_left(xs, x)))
    t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
    (a, c), (u, v) = ys[i - 1], ys[i]
    return a + t * (u - a), c + t * (v - c)
