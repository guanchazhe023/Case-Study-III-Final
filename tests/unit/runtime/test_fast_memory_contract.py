"""Keep memory contracts exact across both compute mode entry points."""
from dataclasses import dataclass, fields
from unittest import TestCase

from astermind.common.bootstrap import activate

activate()
from src.kernel.memory_access import EventKind, EventRef, Typed, _validate_record_schema
from src.serving.kernel_lowering.kernel_predict import freeze_contract_value


@dataclass(frozen=True)
class Binding(Typed):
    shape: tuple[int, ...]
    offset: int | None
    events: tuple[EventRef, ...] | None


class MemoryContractTests(TestCase):
    def test_each_validation_reads_current_values(self):
        event = EventRef("allocate", EventKind.ALLOCATED)
        binding = Binding((1, 2), None, (event, event))
        _validate_record_schema(binding)
        for obj, name, value, error in (
            (binding, "shape", (True, 2), ValueError),
            (binding, "shape", (-1,), ValueError),
            (binding, "offset", False, TypeError),
            (binding, "events", [event], TypeError),
            (event, "node_id", "  ", ValueError),
        ):
            with self.subTest(field=name, value=value):
                previous = getattr(obj, name)
                object.__setattr__(obj, name, value)
                with self.assertRaises(error):
                    _validate_record_schema((binding,))
                object.__setattr__(obj, name, previous)
                _validate_record_schema(binding)

    def test_inline_fields_match_standalone_type_tags(self):
        event = EventRef("allocate", EventKind.ALLOCATED)
        for obj in (event, Binding((), None, None), Binding((0, 2), 0, (event,))):
            expected = tuple((f.name, freeze_contract_value(getattr(obj, f.name)))
                             for f in fields(obj))
            self.assertEqual(freeze_contract_value(obj),
                             ("dataclass", type(obj).__module__, type(obj).__qualname__, expected))
        values = (0, False, None, (), -0.0, EventKind.ALLOCATED, "allocated")
        tags = tuple(map(freeze_contract_value, values))
        self.assertEqual(len(set(tags)), len(values))
        self.assertEqual(freeze_contract_value(values), ("tuple", tags))
