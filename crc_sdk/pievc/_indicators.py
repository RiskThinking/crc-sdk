"""Indicator probability: annual P(indicator condition) from a quantile curve.

Given an annual-value distribution sampled as (q_i, v_i) -- v_i the q_i-quantile --
the CDF F(x) is interpolated on the Gumbel reduced variate z = -ln(-ln F), which is
linear in x for a Gumbel distribution and close to linear for most annual extremes.
Outside the sampled range z is extrapolated linearly from the three end samples and the
result is flagged ``extrapolated``.

    operator > / >=  ->  P = 1 - F(threshold)     (exceedance)
    operator < / <=  ->  P = F(threshold)         (non-exceedance, e.g. tn_min < -30)

Strict vs non-strict operators are treated identically except at atoms (ties): for
count variables with many zero years, F is evaluated right-continuously for ">" and
"<=" and left-continuously for ">=" and "<".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd

from ._enums import Operator

P_FLOOR = 1e-6

# Quantile levels or values: a float sequence, a float array or a pandas Series.
QuantileSamples: TypeAlias = (
    "Sequence[float] | npt.NDArray[np.float64] | pd.Series[float]"
)
FloatArray = npt.NDArray[np.float64]


@dataclass
class IndicatorResult:
    p: float  # annual probability of the indicator condition
    median: float  # median annual value (canonical units)
    flags: list[str] = field(default_factory=list)

    @property
    def return_period(self) -> float:
        return 1.0 / self.p if self.p > 0 else float("inf")


def _dedupe(q: FloatArray, v: FloatArray, right: bool) -> tuple[FloatArray, FloatArray]:
    """Collapse tied values: keep max q (right-continuous) or min q
    (left-continuous)."""
    uv = np.unique(v)
    uq = np.array([q[v == x].max() if right else q[v == x].min() for x in uv])
    return uv, uq


def _z(q: QuantileSamples | float) -> npt.NDArray[np.float64]:
    """Gumbel reduced variate: linear in x for a Gumbel distribution."""
    q = np.clip(np.asarray(q, dtype=float), P_FLOOR, 1 - P_FLOOR)
    return -np.log(-np.log(q))


def _zinv(z: float) -> float:
    return float(np.exp(-np.exp(-z)))


def _tail_fit(x: FloatArray, y: FloatArray) -> tuple[float, float]:
    """Least-squares line y = a + b x through tail points."""
    if len(x) < 2 or np.ptp(x) == 0:
        return float(y.mean()), 0.0
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


def cdf(
    q: QuantileSamples, v: QuantileSamples, x: float, right: bool = True
) -> tuple[float, list[str]]:
    """F(x) = P(X <= x) (right) or P(X < x) (left) from quantile samples."""
    q = np.asarray(q, dtype=float)
    v = np.asarray(v, dtype=float)
    m = np.isfinite(q) & np.isfinite(v)
    q, v = q[m], v[m]
    if q.size < 2:
        raise ValueError("need at least two finite quantile samples")
    order = np.argsort(q)
    q, v = q[order], np.maximum.accumulate(v[order])  # enforce monotone quantile fn
    # At a tied value (an atom, e.g. years with zero hot days) F jumps from the
    # lowest to the highest probability level reaching it. Only an evaluation
    # exactly at the atom differs between P(X <= x) and P(X < x); everywhere
    # else F runs from the top of one atom to the bottom of the next.
    uv, hi = _dedupe(q, v, right=True)
    _, lo = _dedupe(q, v, right=False)
    flags: list[str] = []
    exact = np.flatnonzero(uv == x)
    if exact.size:
        F = float(hi[exact[0]] if right else lo[exact[0]])
        return float(np.clip(F, P_FLOOR, 1 - P_FLOOR)), (
            ["degenerate"] if uv.size == 1 else []
        )
    if uv.size == 1:  # degenerate (all samples equal): step function
        F = float(hi[0]) if x > uv[0] else 0.0
        return float(np.clip(F, P_FLOOR, 1 - P_FLOOR)), ["degenerate"]
    if x > uv[-1] or x < uv[0]:
        k = min(3, uv.size)
        upper = x > uv[-1]
        sl = slice(-k, None) if upper else slice(0, k)
        a, b = _tail_fit(uv[sl], _z(hi if upper else lo)[sl])
        b = max(b, 1e-9)  # CDF must increase with x
        F = _zinv(a + b * x)
        flags.append("extrapolated")
    else:
        i = int(np.searchsorted(uv, x)) - 1  # uv[i] < x < uv[i + 1]
        z0, z1 = float(_z(hi[i])), float(_z(lo[i + 1]))
        F = _zinv(z0 + (z1 - z0) * (x - uv[i]) / (uv[i + 1] - uv[i]))
    return float(np.clip(F, P_FLOOR, 1 - P_FLOOR)), flags


def indicator_probability(
    q: QuantileSamples,
    v: QuantileSamples,
    operator: Operator | str,
    threshold: float,
) -> IndicatorResult:
    q = np.asarray(q, dtype=float)
    v = np.asarray(v, dtype=float)
    if operator in (">", "<="):
        F, flags = cdf(q, v, threshold, right=True)
    else:
        F, flags = cdf(q, v, threshold, right=False)
    p = 1.0 - F if operator in (">", ">=") else F
    med = float(np.interp(0.5, np.sort(q), np.maximum.accumulate(v[np.argsort(q)])))
    return IndicatorResult(
        p=float(np.clip(p, P_FLOOR, 1 - P_FLOOR)), median=med, flags=flags
    )


def quantile(
    q: QuantileSamples, v: QuantileSamples, qt: float
) -> tuple[float, list[str]]:
    """Value with non-exceedance probability qt, interpolated on the Gumbel reduced
    variate (the inverse of :func:`cdf`); linear-in-z extrapolation beyond the
    samples."""
    q = np.asarray(q, dtype=float)
    v = np.asarray(v, dtype=float)
    m = np.isfinite(q) & np.isfinite(v)
    q, v = q[m], v[m]
    if q.size < 2:
        raise ValueError("need at least two finite quantile samples")
    order = np.argsort(q)
    q, v = q[order], np.maximum.accumulate(v[order])
    z, zt = _z(q), float(_z(qt))
    if z[0] <= zt <= z[-1]:
        return float(np.interp(zt, z, v)), []
    k = min(3, q.size)
    sl = slice(-k, None) if zt > z[-1] else slice(0, k)
    a, b = _tail_fit(z[sl], v[sl])
    return float(a + b * zt), ["extrapolated"]
