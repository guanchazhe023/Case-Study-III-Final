"""Compare the compact prefix encoder with explicit token strings."""
import unittest
from types import SimpleNamespace

from astermind.engine.compute.fast_mode.prefix import incremental_hasher
from astermind.engine.compute.fast_mode.symbolic import TokenRuns


def collect(keys, block_size):
    history = dict(session_id="session", context_id="turn%4", token_keys=keys)
    extend = incremental_hasher(history, None, block_size)
    request = SimpleNamespace(block_hashes=[], output_token_ids=[])
    for count in (0, 1, 17, 125, 499, 1152, 3195):
        request.output_token_ids = range(count)
        request.block_hashes.extend(extend(request))
        if extend(request):
            raise AssertionError("A committed block was hashed twice")
    return request.block_hashes


class PrefixEncodingTests(unittest.TestCase):
    def test_compact_and_explicit_blocks_match(self):
        # Cover UTF-8, literal percent signs (including a length byte of 37),
        # index width changes, mixed input/output runs and partial tail blocks.
        runs = TokenRuns().extend("a" * 28, "input", 0, 1203)
        runs = runs.extend("%文x", "output", 97, 513)
        runs = runs.extend("next", "input", len(runs), 911)
        for keys in (TokenRuns(), runs):
            for size in (16, 128, 192, 768, 1024):
                with self.subTest(tokens=len(keys), block_size=size):
                    explicit = collect(tuple(keys), size)
                    self.assertEqual(len(explicit), (len(keys) + 3195) // size)
                    self.assertEqual(collect(keys, size), explicit)
