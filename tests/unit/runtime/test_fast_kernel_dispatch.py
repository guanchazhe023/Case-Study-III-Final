"""External communication keeps call identity through the native predictor."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from astermind.common.bootstrap import activate

activate()
from src.serving.kernel_lowering import kernel_predict
from src.serving.kernel_lowering.kernel_plan import KernelPlan
from tests.unit.runtime.test_comm_failure_isolation import communication


class KernelDispatchTests(TestCase):
    def test_external_calls_never_share_a_live_transfer(self):
        first = communication("first", 0, 1)
        second = replace(first, call_id="second", dependencies=("first",))
        template = KernelPlan((first, second))
        memo = kernel_predict.KernelPredictionMemo()
        for plan in (template, template.bind_kernel_specs({})):
            for cache in (None, memo, memo):
                seen = []

                def bind(key, spec):
                    self.assertIs(spec, first.kernel_spec)
                    seen.append(key)
                    return object()

                with patch.object(kernel_predict, "predict", side_effect=AssertionError("double charge")):
                    result = kernel_predict.predict_kernel_plan(
                        plan, {"nvidia_h200": object()}, memo=cache, communication=bind)
                self.assertCountEqual(seen, ["first", "second"])
                self.assertIsNot(result["first"], result["second"])

    def test_native_transport_is_the_default(self):
        plan = KernelPlan((communication("send", 0, 1),))
        with patch.object(kernel_predict, "predict") as predict:
            result = kernel_predict.predict_kernel_plan(plan, {"nvidia_h200": object()})
            predict.assert_called_once()
            self.assertIs(result["send"], predict.return_value)
