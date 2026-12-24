"""Network dependencies and the optional native DAG solver."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

from astermind.common.bootstrap import activate

activate()


class NetworkGraphTests(TestCase):
    def test_ordered_network_recomputes_critical_path_and_rejects_branches(self):
        from astermind.engine.compute.fast_mode.live import LiveGraph
        from astermind.engine.compute.fast_mode.cell_isl import OrderedServices
        from astermind.engine.compute.fast_mode.native import _tick_solver
        if _tick_solver() is None:
            self.skipTest("Optional Fast DAG not built")
        desc = {1: ("a", "x"), 3: ("b", "y")}
        samples = {"x": SimpleNamespace(elapsed=8), "y": SimpleNamespace(elapsed=4)}
        graph = LiveGraph.compile(((0,-1,-1,(),0,0), (1,0,-1,(),0,1),
                                   (2,-1,-1,(),0,2), (3,1,2,(),0,3)), {1,3})
        compiled = OrderedServices.build(graph, desc, samples)
        self.assertEqual(compiled.solve((5,None,3,None)),17)
        new_frame = {"x": SimpleNamespace(elapsed=101), "y": SimpleNamespace(elapsed=51)}
        tape = compiled.tape()
        self.assertFalse(hasattr(tape, "remote"))
        self.assertEqual(tape.rebind(graph, desc, new_frame).solve((5,None,3,None)),157)
        self.assertEqual(compiled.solve((5,None,3,None)),17)
        self.assertEqual(compiled.solve((5,None,100,None)),104)
        self.assertEqual(compiled.solve((2**53+1,None,3,None)), 2**53+13)
        self.assertEqual(compiled.solve((10**18,None,3,None)), 10**18+12)
        self.assertIsNone(compiled.solve((2**63-1,None,3,None)))
        self.assertIsNone(compiled.solve((2**63,None,3,None)))
        self.assertIsNone(compiled.solve((-1,None,3,None)))
        branch = LiveGraph.compile(((0,-1,-1,(),0,0), (1,0,-1,(),0,1),
                                    (2,-1,-1,(),0,2), (3,2,-1,(),0,3)), {1,3})
        self.assertIsNone(OrderedServices.build(branch, desc, samples))
        self.assertIsNone(compiled.rebind(branch, desc, samples))
        newer = replace(graph)
        self.assertIsNone(compiled.rebind(newer, {1: desc[1]}, samples))
        new_costs = {"x": SimpleNamespace(elapsed=31), "y": SimpleNamespace(elapsed=6)}
        resized = compiled.rebind(newer, desc, new_costs)
        self.assertIs(resized.compiled, compiled.compiled)
        from unittest.mock import patch
        stable = (5, None, 3, None)
        with patch.object(compiled.compiled, "solve", wraps=compiled.compiled.solve) as solve:
            self.assertEqual(compiled.solve(stable), 17)
            self.assertEqual(compiled.solve(stable), 17)
            self.assertEqual(resized.solve(stable), 42)
            self.assertEqual(solve.call_count, 2)
            varying = list(stable)
            self.assertEqual(compiled.solve(varying), 17)
            varying[2] = 100
            self.assertEqual(compiled.solve(varying), 104)
        self.assertEqual(resized.solve((5,None,3,None)), 42)
        self.assertEqual(resized.solve((5,None,100,None)), 106)
        self.assertEqual(compiled.solve((5,None,3,None)), 17)
        from astermind.engine.compute.fast_mode.native import TickServices
        for patch in [(((0,), 6),), (((2,), 114),), (((0,), 1), ((2,), 20)),
                      (((2,), 2**63),), (((0,), -1),), (((1,), 3),), ()]:
            current = TickServices(stable, patch)
            for recipe in (compiled, resized):
                self.assertEqual(recipe.solve(current), recipe.solve(tuple(current)))

    def test_tick_dag_matches_unbounded_integers(self):
        from random import Random
        from astermind.engine.compute.fast_mode.native import compile_ticks, _tick_solver
        if _tick_solver() is None:
            self.skipTest("Optional integer DAG not built")
        random = Random(154)
        for width in (7, 128, 1024):
            tape = [(random.randrange(-1, 16), random.randrange(i+1), random.randrange(i+1))
                    for i in range(width)]
            dag = compile_ticks(tape)
            for _ in range(10):
                prices = tuple(random.randrange(10**16) for _ in range(16))
                end = [0]
                for index, a, b in tape:
                    end.append(max(end[a], end[b]) + (prices[index] if index >= 0 else 0))
                self.assertEqual(dag.solve(prices), max(end))
