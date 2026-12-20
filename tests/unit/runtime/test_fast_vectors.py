"""Check operator accounting and release order independently of scheduler timing."""
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from astermind.common.bootstrap import activate
ROOT = activate()
from astermind.engine.clock import Time
from astermind.engine.compute.fast_mode.predictor import Predictor, Row
from astermind.engine.compute.fast_mode.communication import RankProgram
from astermind.engine.compute.fast_mode.comm_pricing import RankCommunicationPricing


def predictor(name, tp, pp, dp=1, ep=1):
    model = json.loads((ROOT/"configs/model"/(name+".json")).read_bytes())
    count = model.get("text_config", model)["num_hidden_layers"]
    ranges = tuple((i*count//pp,(i+1)*count//pp) for i in range(pp))
    return Predictor(name, model, tp, dp, ep, ranges), ranges


class FastVectors(TestCase):
    def test_embedding_and_sampling_only_on_selected_rows(self):
        for name in ("qwen3-8b","llama-3.1-8b-instruct"):
            p, _ = predictor(name, 2, 2)
            start, end = p.io_times(9, 0)
            self.assertGreater(start,0)
            self.assertEqual(end,0)
            self.assertAlmostEqual(p.io_times(9,2)[1], p.hardware.roofline(0,2*(10*p.model["vocab_size"]+20)), places=17)
            a = p.estimate([Row("prefill",9,0,0,0)])
            b = p.estimate([Row("prefill",9,0,0,1)])
            self.assertEqual(a.stage_compute_s[0],b.stage_compute_s[0])
            self.assertGreater(b.stage_compute_s[1],a.stage_compute_s[1])
            self.assertGreater(p._ffn_price(9,9,True), p._ffn(9,9,True))

    def test_runtime_conserves_ticks_with_pipeline_and_expert_parallelism(self):
        for name,tp,pp,dp,ep in (("qwen3-4b",2,2,1,1), ("qwen3-30b-a3b",2,1,2,4),
                                 ("kimi-k3",8,2,1,1), ("deepseek-v3",2,2,1,1)):
            with self.subTest(name=name):
                p, ranges = predictor(name,tp,pp,dp,ep)
                program = RankProgram(p,ranges,tp*pp*dp)
                runtime = SimpleNamespace(policy=SimpleNamespace(ep_strategy="direct",intra_mode="surrogate",cell_policies={}))
                pricing = RankCommunicationPricing(runtime,program,tuple(f"g{i}" for i in range(program.cards)),"c")
                rows = [Row("decode",1,137,0,1), Row("prefill",17,6,dp-1,0)]
                batch, detail = p.estimate(rows,with_detail=True)
                self.assertEqual(batch,p.estimate(rows))
                with patch.object(p, "estimate", side_effect=AssertionError("second estimate")), \
                     patch.object(p, "io_times", side_effect=AssertionError("second I/O estimate")):
                    self.assertEqual(p.phase_detail(batch), detail)
                    phases = list(pricing.runtime_phases(batch))
                self.assertEqual(sum(e.ticks for e in phases if isinstance(e,Time)),
                                 sum(Time(x).ticks for x in batch.stage_compute_s))
                self.assertIsInstance(phases[1],Time)
                self.assertGreater(phases[1].ticks,0)
                self.assertIsInstance(phases[-1],Time)
                self.assertGreater(phases[-1].ticks,0)
