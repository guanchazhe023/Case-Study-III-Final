"""Measured service versus token rows, private to a Fast execution.

Only scalar, stateless launches participate. No batch, graph, scheduler or
physical-link service is stored here. Re-select and validate the launch at
the current size before consulting a curve.
"""
from bisect import bisect_left
from collections import OrderedDict
from math import isfinite

from src.kernel.kernel_spec import KernelKind


class RowCurve:
    def __init__(self, *, proportional=False):
        self.rows = []
        self.values = []
        self.closed = False
        self.proportional = proportional

    def observe(self, n, seconds):
        if self.closed or not isfinite(seconds) or seconds <= 0:
            return
        i = bisect_left(self.rows, n)
        if i < len(self.rows) and self.rows[i] == n:
            if abs(seconds-self.values[i]) > 1e-7*seconds:
                self.closed = True
            return
        if len(self.rows) == 256:
            # Keep the actually observed endpoints. Dropping interior
            # measurements can only reduce coverage of narrow brackets.
            self.rows = self.rows[::2]+[self.rows[-1]]
            self.values = self.values[::2]+[self.values[-1]]
            i = bisect_left(self.rows, n)
        self.rows.insert(i, n)
        self.values.insert(i, seconds)

    def estimate(self, n):
        if self.closed:
            return None
        i = bisect_left(self.rows, n)
        if i < len(self.rows) and self.rows[i] == n:
            return self.values[i]
        if not i or i == len(self.rows) or n < 16:
            return None
        a, b = self.rows[i-1], self.rows[i]
        lo, hi = self.values[i-1], self.values[i]
        # No extrapolation. Large service jumps, launch thresholds and
        # sparse short-row samples require another real measurement.
        if b-a > min(256, max(4, n//3)) or abs(hi-lo) > .2*min(lo, hi):
            # Scalar/vector and cache launches often have a fixed setup
            # cost. Check an adjacent, independent witness against the
            # candidate line before accepting a wider interval. No GEMM,
            # discontinuity, changing launch or extrapolated service.
            if not self.proportional or a < 32 or b > 3*a or hi < lo:
                return None
            proportional = a >= 48 and b <= 2*a and abs((hi / b) / (lo / a) - 1) <= .04
            if not proportional and not self._affine(i, a, b, lo, hi):
                return None
        return lo + (hi-lo)*((n-a)/(b-a))

    def _affine(self, i, a, b, lo, hi):
        gap = b-a
        if gap > 1024:
            return False
        slope = (hi-lo)/gap
        witnessed = False
        for j in (i-2, i+1):
            if not 0 <= j < len(self.rows):
                continue
            x, y = self.rows[j], self.values[j]
            distance = a-x if x < a else x-b
            if distance > gap*2 or distance*5 < gap:
                continue
            if (abs(lo+slope*(x-a)-y) > .025*min(y, lo)
                    or (x < a and y > lo) or (x > b and y < hi)):
                return False
            witnessed = True
        return witnessed


class _Family(dict):
    """Exact launch curves and independent, bounded vector observations."""
    def __init__(self):
        super().__init__()
        self.vectors = {}
        self.tiles = OrderedDict()


class TileResponse:
    """Nearby row counts for one *identical* physical matrix launch.

    A tiled matrix can charge both the actual rows (traffic) and padded
    rows (work issued to whole tiles). Use their midpoint only inside
    the same last tile and a narrow row interval. Never train from a
    fit. A divergent native observation disables the entire interval.
    """
    def __init__(self, launch, padded):
        self.launch = launch
        self.padded = padded
        self.points = {}
        self.uses = 0
        self.closed = False

    def estimate(self, rows):
        if not self.points or self.closed:
            return None
        near = min(self.points, key=lambda n: abs(n-rows))
        if rows == near:
            return self.points[near]
        if 100*abs(rows-near) > 3*min(rows, near):
            return None
        self.uses += 1
        if self.uses % 12 == 0:
            return None
        return self.points[near] * ((rows+self.padded)/(near+self.padded))

    def observe(self, rows, seconds):
        if self.closed or seconds <= 0 or not isfinite(seconds):
            return
        for n, value in self.points.items():
            expected = value * ((rows+self.padded)/(n+self.padded))
            if abs(expected-seconds) > (.0000001 if rows == n else .02)*seconds:
                self.closed = True
                return
        if len(self.points) < 8:
            self.points[rows] = seconds


def tile_response(curves, spec):
    if (not isinstance(curves, _Family) or spec.kind is not KernelKind.GEMM
            or spec.variant != "gemm" or spec.shape.get("b") != 1):
        return None
    launch = spec.launch
    tiles = getattr(getattr(launch, "tiling", None), "tile_shape", None)
    if not tiles:
        return None
    tile, rows = tiles.get("m"), spec.shape.get("m")
    if (type(tile) is not int or type(rows) is not int or tile <= 1
            or rows < max(256, 4*tile)):
        return None
    padded = ((rows+tile-1)//tile)*tile
    # A final aligned fragment and a tail may use distinct source paths
    # even if the provider returns the same launch for both.
    key = tile, padded, rows % 16 == 0
    response = curves.tiles.get(key)
    if response is None:
        response = curves.tiles[key] = TileResponse(launch, padded)
        if len(curves.tiles) > 96:
            curves.tiles.popitem(last=False)
    elif response.launch != launch:
        return None
    else:
        curves.tiles.move_to_end(key)
    return response


class VectorResponse:
    """Fit stateless row work only inside an independently checked bracket."""
    def __init__(self):
        self.rows = []
        self.measurements = {}
        self.uses = 0
        self.closed = False

    def observe(self, n, params, seconds):
        if self.closed or not isfinite(seconds) or seconds <= 0 or n < 64:
            return
        if n in self.measurements:
            previous, value = self.measurements[n]
            if previous != params or abs(seconds-value) > 1e-7*seconds:
                self.closed = True
            return
        if len(self.rows) == 64:
            self.rows = self.rows[::2]+[self.rows[-1]]
            self.measurements = {x: self.measurements[x] for x in self.rows}
        self.rows.insert(bisect_left(self.rows, n), n)
        self.measurements[n] = params, seconds

    @staticmethod
    def _matches(a, b, x, ratio):
        # Invariant flags must agree exactly. Varying quantities (work,
        # launch grids, tile counts) must follow the same row response.
        for left, right, actual in zip(a, b, x, strict=True):
            if left == right:
                if actual != left:
                    return False
            elif (not min(left, right) <= actual <= max(left, right)
                  or abs(left+(right-left)*ratio-actual) > max(.02*abs(actual), .999)):
                return False
        return True

    def _work(self, n, params, i):
        """Fit the measured critical service to a launch work counter.

        A saturated grid may execute one more wave for a single extra row.
        Consult the selector's actual counters, not a particular device's
        core count. Infer a relation only from at least three native points
        inside the same grid. Changing invariant fields splits the fit.
        """
        if n < 256 or len(params) <= 3 or params[1:3] != (1, 1):
            return None
        grid = params[0]
        if type(grid) is not int or grid <= 1 or n < 4*grid:
            return None
        points = []
        for x in self.rows[max(i-3, 0):i+3]:
            fields, cost = self.measurements[x]
            if x >= max(256, 4*grid) and fields[:3] == params[:3]:
                points.append((x, fields, cost))
        if len(points) < 3 or not points[0][0] < n < points[-1][0]:
            return None
        a, left, low = points[0]
        b, right, high = points[-1]
        if high < low or b > 12*a or (b-a)*5 < b:
            return None
        # Preserve scalar flags and bounds. A secondary counter may grow
        # in whole tiles instead of in proportion to the row count.
        candidates = []
        for j in range(3, len(params)):
            start, end = left[j], right[j]
            if start == end:
                if params[j] != start or any(f[j] != start for _, f, _ in points[1:-1]):
                    return None
            elif not min(start, end) <= params[j] <= max(start, end):
                return None
            elif end > start > 0 and end-start >= 4:
                candidates.append(j)
        fits = []
        for j in candidates:
            scale = (high-low)/(right[j]-left[j])
            predicted = low + scale*(params[j]-left[j])
            residual = 0.
            witness = False
            for _, fields, cost in points[1:-1]:
                portion = (fields[j]-left[j])/(right[j]-left[j])
                witness |= .1 <= portion <= .9
                residual = max(residual, abs(low+(high-low)*portion-cost)/cost)
            if not witness or residual > .005:
                continue
            fits.append((residual, predicted))
        if not fits:
            return None
        error, best = min(fits)
        # Integer work counters can explain every point exactly while a
        # continuous row count smooths out an entire wave. Require agreement
        # between all counters with indistinguishable residuals.
        for residual, estimate in fits:
            if (residual <= max(1e-6, 2*error) and abs(best-estimate) > .01*best):
                return None
        return best

    def estimate(self, n, params):
        if self.closed or n < 128:
            return None
        if n in self.measurements:
            previous, cost = self.measurements[n]
            return cost if params == previous else None
        if len(self.rows) < 3:
            return None
        i = bisect_left(self.rows, n)
        if not i or i == len(self.rows):
            return None
        fitted = self._work(n, params, i)
        if fitted is None:
            fitted = self._interpolate(n, params, i)
        if fitted is not None:
            self.uses += 1
            if self.uses % 12 == 0:
                return None  # insert a fresh native measurement
        return fitted

    def _interpolate(self, n, params, i):
        left, right = self.rows[i-1:i+1]
        # Check the nearest independent row on either side, including its
        # launch parameters. Never cross an observed step in service time.
        fitted = None
        for j in (i-2, i+1):
            if not 0 <= j < len(self.rows):
                continue
            a, m, b = sorted((left, right, self.rows[j]))
            if b > 8*a or min(m-a, b-m)*12 < b-a:
                continue
            pa, lo = self.measurements[a]
            pm, mid = self.measurements[m]
            pb, hi = self.measurements[b]
            frac = (m-a)/(b-a)
            if (not lo <= mid <= hi or abs(lo+(hi-lo)*frac-mid) > .0125*mid
                    or not self._matches(pa, pb, pm, frac)):
                return None
            low_params, low = self.measurements[left]
            high_params, high = self.measurements[right]
            ratio = (n-left)/(right-left)
            if not self._matches(low_params, high_params, params, ratio):
                return None
            fitted = low+(high-low)*ratio
        return fitted


def vector_response(curves, launch):
    if (not isinstance(curves, _Family) or launch is None or launch.source_program is not None
            or not launch.parameters):
        return None, None
    params = (*launch.grid, *launch.parameters.values())
    if any(type(x) not in (int, float) or not isfinite(x) for x in params):
        return None, None
    key = (launch.algorithm, launch.block, launch.cluster, launch.execution_variant,
           repr(launch.tiling), tuple(launch.parameters))
    if key not in curves.vectors:
        if len(curves.vectors) >= 8:
            return None, None
        curves.vectors[key] = VectorResponse()
    return curves.vectors[key], params


_TRACE_PORTS = frozenset(("symbolic_tensor_inputs", "symbolic_tensor_outputs",
                          "symbolic_tensor_controls", "symbolic_parameter_inputs"))


def _row_source(source):
    """Compare symbolic ports up to a renaming within a single invocation.

    Trace view IDs contain the step ID. Preserve which input, output,
    parameter and control ports alias. This is a key for a scalar response
    only: launch selection and the bound seed still use the actual source.
    """
    names, items = {}, []
    for field, value in source.items():
        if field in _TRACE_PORTS:
            if not isinstance(value, tuple) or not all(isinstance(x, str) for x in value):
                return tuple(source.items())
            value = tuple(names.setdefault(x, len(names)) for x in value)
        items.append((field, value))
    return tuple(items)


def row_family(plans, spec, source, fields):
    if (spec.kind not in (KernelKind.VECTOR, KernelKind.KV_CACHE, KernelKind.GEMM)
            or spec.launch is None or spec.variant in ("gather", "batched_gemm")
            or "slot_mapping" in spec.attributes or "query_start_loc" in spec.attributes):
        return None
    fixed = {name for name, _ in fields}
    key = (spec.hardware_id, spec.kind, spec.dtype, spec.variant, spec.launch.algorithm,
           fields, tuple((k, v) for k, v in spec.shape.items() if k not in fixed),
           tuple(spec.attributes.items()), _row_source(source), spec.l2_execution_context)
    try:
        hash(key)
    except TypeError:
        return None
    families = getattr(plans, "row_families", None)
    if families is None:
        families = plans.row_families = OrderedDict()
    curves = families.get(key)
    if curves is None:
        families[key] = curves = _Family()
        if len(families) > 256:
            families.popitem(last=False)
    else:
        families.move_to_end(key)
    return curves


def select_curve(curves, launch, *, proportional=False):
    # A changed grid extent is expected. Different tilings, explicit
    # programs or launch parameters are separate source regimes.
    if curves is None or launch is None or launch.source_program is not None:
        return None
    key = (launch.algorithm, launch.block, launch.cluster, launch.execution_variant,
           repr(launch.tiling), tuple(launch.parameters.items()))
    try:
        hash(key)
    except TypeError:
        return None
    if key not in curves:
        if len(curves) >= 16:
            return None
        curves[key] = RowCurve(proportional=proportional)
    return curves[key]
