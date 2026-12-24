"""Encode the exact symbolic length-prefixed UTF-8 stream in bounded chunks."""
from bisect import bisect_right
from functools import lru_cache
from .symbolic import TokenRuns

@lru_cache(maxsize=1024)
def _template(start, width):
    # Negative or non-aligned ranges are never sent here. Escape a literal
    # percent even in the eight-byte length field of the template.
    fragments = []
    for i in range(start, start + 128):
        tail = str(i).encode()
        length = (width + len(tail)).to_bytes(8, "big").replace(b"%", b"%%")
        fragments.append(length + b"%b" + tail)
    return b"".join(fragments)


def _segment(digest, label, first, count):
    label = label.encode()
    stop = first + count
    while first + 128 <= stop:
        digest.update(_template(first, len(label)) % ((label,) * 128))
        first += 128
    for index in range(first, stop):
        data = label + str(index).encode()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)


def update(digest, runs, start, stop, context):
    prompt = len(runs)
    if start < prompt:
        idx = bisect_right(runs.ends, start)
        while start < min(prompt, stop):
            label, offset = runs.labels[idx]
            end = min(runs.ends[idx], stop)
            _segment(digest, label, start + offset, end - start)
            start, idx = end, idx + 1
    if start < stop:
        _segment(digest, f"{context}:output:", start - prompt, stop - start)

