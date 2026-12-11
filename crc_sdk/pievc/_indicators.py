"""Indicator probability: annual P(indicator condition) from a quantile curve.

The numerical policy belongs to crc-framework. Each quantile curve (q_i, v_i),
v_i the q_i-quantile of the annual value, is fitted once with
``crc_framework.fit_quantiles`` into a ``Distribution``; probabilities and
quantiles are then read from that distribution:

    operator >   ->  P = exceedance(threshold, inclusive=False)  = P(X > t)
    operator >=  ->  P = exceedance(threshold, inclusive=True)   = P(X >= t)
    operator <   ->  P = cdf(threshold, inclusive=False)         = P(X < t)
    operator <=  ->  P = cdf(threshold, inclusive=True)          = P(X <= t)

Candidate families follow the variable's kind (see ``fit_specification``):
annual maxima, totals and counts select between right Gumbel and GEV, annual
minima between left Gumbel and minimum Weibull, by normalised RMSE over the
knots. A curve with several knots tied at its lowest value (e.g. years with no
hot days) is fitted as a hurdle: a point mass there plus a parametric tail. A
flat curve is a point mass. A curve with too few knots for a parametric fit is
the framework's quantile distribution, completed linearly to declared endpoints
and flagged ``tail_completed``. A threshold outside the knots' value range is
flagged ``extrapolated``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TypeAlias

import crc_framework as cf
import numpy as np
import numpy.typing as npt
import pandas as pd

from ._enums import Operator
from ._variables import info

P_FLOOR = 1e-6

# Quantile levels or values: a float sequence, a float array or a pandas Series.
QuantileSamples: TypeAlias = (
    "Sequence[float] | npt.NDArray[np.float64] | pd.Series[float]"
)
FloatArray = npt.NDArray[np.float64]

_NRMSE = cf.SelectionCriterion.NORMALIZED_ROOT_MEAN_SQUARE_ERROR
_F = cf.DistributionFamily


@dataclass
class IndicatorResult:
    p: float  # annual probability of the indicator condition
    median: float  # median annual value (canonical units)
    flags: list[str] = field(default_factory=list)

    @property
    def return_period(self) -> float:
        return 1.0 / self.p if self.p > 0 else float("inf")


@dataclass(frozen=True)
class _Fitted:
    distribution: cf.Distribution
    value_interval: tuple[float, float]
    flags: tuple[str, ...]


def _specification(kind: str, atom: float | None) -> cf.ModelSelection:
    """The crc-framework fit for a curve of the given variable kind; ``atom`` is
    the value of a point mass at the curve's lower end, if any."""
    if kind == "annual_min":
        families = (_F.GUMBEL_LEFT, _F.WEIBULL_MINIMUM)
    else:
        families = (_F.GUMBEL_RIGHT, _F.GENERALIZED_EXTREME_VALUE)
    candidates: tuple[cf.FitSpec, ...]
    if atom is not None:
        candidates = tuple(
            cf.HurdleQuantileFit(family=f, atom_location=atom) for f in families
        )
    else:
        candidates = tuple(cf.QuantileFit(family=f) for f in families)
    return cf.ModelSelection(candidates=candidates, criterion=_NRMSE)


def _clean(q: QuantileSamples, v: QuantileSamples) -> tuple[FloatArray, FloatArray]:
    qa = np.asarray(q, dtype=float)
    va = np.asarray(v, dtype=float)
    m = np.isfinite(qa) & np.isfinite(va)
    qa, va = qa[m], va[m]
    order = np.argsort(qa, kind="stable")
    qa, va = qa[order], np.maximum.accumulate(va[order])  # monotone quantile fn
    keep = np.concatenate([[True], np.diff(qa) > 0])  # one value per level
    qa, va = qa[keep], va[keep]
    if qa.size < 2:
        raise ValueError("need at least two finite quantile samples")
    return qa, va


@lru_cache(maxsize=65536)
def _fit_cached(
    q: tuple[float, ...], v: tuple[float, ...], kind: str, floor: float | None
) -> _Fitted:
    va = np.asarray(v)
    if va[0] == va[-1]:  # flat: every level has the same value
        return _Fitted(
            cf.Distribution.point_mass(float(va[0])),
            (float(va[0]), float(va[0])),
            ("degenerate",),
        )
    atom = float(va[0]) if int((va == va[0]).sum()) >= 2 else None
    curve = cf.QuantileCurve(list(q), list(v))
    span = (float(va[0]), float(va[-1]))
    try:
        result = cf.fit_quantiles(curve, _specification(kind, atom))
    except cf.FitError:
        # Too few knots for a parametric fit (e.g. two above an atom): the
        # framework's quantile distribution, completed linearly to declared
        # endpoints -- the physical floor where there is one, else one knot
        # range beyond the knots.
        width = span[1] - span[0]
        lower = span[0] - width if floor is None else min(floor, span[0])
        policy = cf.TailCompletion(lower=lower, upper=span[1] + width)
        return _Fitted(curve.complete(policy), span, ("tail_completed",))
    lo, hi = result.record.value_interval or span
    return _Fitted(result.distribution, (float(lo), float(hi)), ())


def _fit(q: QuantileSamples, v: QuantileSamples, variable: str) -> _Fitted:
    qa, va = _clean(q, v)
    vi = info(variable)
    return _fit_cached(tuple(qa.tolist()), tuple(va.tolist()), vi.kind, vi.lower_bound)


def indicator_probability(
    q: QuantileSamples,
    v: QuantileSamples,
    operator: Operator | str,
    threshold: float,
    variable: str = "",
) -> IndicatorResult:
    """Annual probability that the indicator condition holds, read from the
    crc-framework distribution fitted to the curve (q, v) of ``variable``."""
    f = _fit(q, v, variable)
    d, t = f.distribution, float(threshold)
    op = Operator(operator)
    if op == Operator.GT:
        p = d.exceedance(t, inclusive=False)
    elif op == Operator.GE:
        p = d.exceedance(t, inclusive=True)
    elif op == Operator.LT:
        p = d.cdf(t, inclusive=False)
    else:
        p = d.cdf(t, inclusive=True)
    flags = list(f.flags)
    lo, hi = f.value_interval
    if "degenerate" not in flags and not lo <= t <= hi:
        flags.append("extrapolated")
    return IndicatorResult(
        p=float(np.clip(float(p), P_FLOOR, 1 - P_FLOOR)),
        median=float(d.quantile(0.5)),
        flags=flags,
    )


def quantile(
    q: QuantileSamples, v: QuantileSamples, qt: float, variable: str = ""
) -> tuple[float, list[str]]:
    """Value with non-exceedance probability ``qt``, read from the
    crc-framework distribution fitted to the curve (q, v) of ``variable``."""
    f = _fit(q, v, variable)
    qa, _ = _clean(q, v)
    flags = list(f.flags)
    if "degenerate" not in flags and not qa[0] <= qt <= qa[-1]:
        flags.append("extrapolated")
    return float(f.distribution.quantile(float(qt))), flags
