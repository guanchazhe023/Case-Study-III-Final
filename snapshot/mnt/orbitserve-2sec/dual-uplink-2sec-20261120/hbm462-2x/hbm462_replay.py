"""Change H200 bandwidth for a fresh replay while retaining the 4.80 baseline."""

import ast
import pickle
import struct
import zlib

import bounded_history_replay as baseline


HBM_BPS = 4.62e12
original_transform = baseline.transform


class CompressedArchive:
    """Lossless streamed KV audit records with an individual length per record."""

    size = struct.Struct("<I")

    def __init__(self, path):
        self.path = path
        self.fp = path.open("xb", buffering=262144)
        self.n = 0

    def append(self, row):
        payload = zlib.compress(pickle.dumps(row, protocol=5), level=1)
        self.fp.write(self.size.pack(len(payload)))
        self.fp.write(payload)
        self.n += 1

    def __len__(self):
        return self.n

    def __iter__(self):
        self.fp.flush()
        with self.path.open("rb") as stream:
            for _ in range(self.n):
                (length,) = self.size.unpack(stream.read(self.size.size))
                yield pickle.loads(zlib.decompress(stream.read(length)))


def transform(source, variant, window, static_comm=False):
    source = original_transform(source, variant, window, static_comm)
    replace = baseline.staged_returns.replace_once
    source = replace(
        source, " from batch_roofline import Parameters, install",
        " import batch_roofline\n"
        " from batch_roofline import Parameters, install\n"
        f" assert batch_roofline.H200_HBM_BPS == 4.8e12\n"
        f" batch_roofline.H200_HBM_BPS = {HBM_BPS!r}\n"
        f" result['compute_contract']['h200_hbm_Bps'] = {HBM_BPS!r}",
    )
    # Lossless compression of replay journals. Timestamp and path schemas stay intact.
    source = replace(source, "import sys,json,time,", "import gzip\nimport sys,json,time,")
    source = replace(
        source, "self.path=out.with_suffix(f'.{name}.jsonl')",
        "self.path=out.with_suffix(f'.{name}.jsonl.gz')",
    )
    source = replace(
        source, "self.path.open('x',encoding='utf-8')",
        "gzip.open(self.path,'xt',encoding='utf-8',compresslevel=1)",
    )
    source = replace(source, "entry.file.flush()", "entry.file.close()")
    source = replace(
        source, "entry.path.open(encoding='utf-8')",
        "gzip.open(entry.path,'rt',encoding='utf-8')",
    )
    source = replace(
        source, "  from day1_history import attach",
        "  import day1_history\n"
        "  from hbm462_replay import CompressedArchive\n"
        "  day1_history.Archive=CompressedArchive\n"
        "  from day1_history import attach",
    )
    source = replace(source, "cid+'.kv.bin'", "cid+'.kv.zlib'")
    ast.parse(source)
    return source


if __name__ == "__main__":
    baseline.staged_returns.runner.transform = transform
    baseline.staged_returns.runner.main()
