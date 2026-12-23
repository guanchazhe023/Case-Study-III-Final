"""Compare the compact prefix encoder with explicit token strings."""
import unittest
from types import SimpleNamespace

from astermind.engine.compute.offline.prefix import incremental_hasher
from astermind.engine.compute.offline.symbolic import TokenRuns


def collect(keys, block_size, *, bulk=False):
    history = dict(session_id="session", context_id="turn%4", token_keys=keys)
    extend = incremental_hasher(history, None, block_size, bulk=bulk)
    request = SimpleNamespace(block_hashes=[], output_token_ids=[])
    for count in (0, 1, 17, 125, 499, 1152, 3195):
        request.output_token_ids = range(count)
        request.block_hashes.extend(extend(request))
        if extend(request):
            raise AssertionError("A committed block was hashed twice")
    return request.block_hashes


class PrefixEncodingTests(unittest.TestCase):
    def test_bulk_encoding_preserves_history_and_request_local_keys(self):
        from astermind.engine.compute.fast_mode.native import token_blocks, _block_encoder
        if _block_encoder() is None:
            self.skipTest("optional Fast prefix helper not compiled")
        self.assertIsNotNone(token_blocks("test", 32, 16, 5, bytes(32)))
        runs = TokenRuns().extend("with\0%", "input", 0, 1203)
        runs = runs.extend("%文x", "output", 97, 513).extend("next", "input", 1716, 8193)
        for size in (1, 16, 64, 128, 256, 1024):
            with self.subTest(size=size):
                self.assertEqual(collect(runs, size, bulk=True), collect(tuple(runs), size))
                spec = SimpleNamespace(request_id="query", input_tokens=4123)
                request = SimpleNamespace(block_hashes=[], output_token_ids=range(1111))
                self.assertEqual(incremental_hasher(None, spec, size, bulk=True)(request),
                                 incremental_hasher(None, spec, size)(request))
        self.assertIsNone(token_blocks("s", -1, 16, 7, bytes(32)))
        self.assertIsNone(token_blocks("s", 0, 16, 7, bytes(31)))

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
