"""Premium and performance of a cover over equally likely simulated years."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy

from ._parametric_cover import Pricing
from ._parametric_payouts import FloatArray

MetricRow = tuple[str, float | None, float | None]


@dataclass(frozen=True, slots=True)
class MetricOptions:
    levels: tuple[float, ...]
    return_periods: tuple[float, ...]


def cvar(values: FloatArray, level: float) -> float:
    weights = _tail_weights(values, level)
    return float(weights @ values / weights.sum())


def premium(payout: FloatArray, pricing: Pricing) -> float:
    expected = float(payout.mean())
    if pricing.level is None:
        return expected
    tail = cvar(payout, pricing.level)
    return (1 - pricing.rate) * expected + pricing.rate * tail


def tail_rows(
    quantity: str, values: FloatArray, options: MetricOptions
) -> tuple[MetricRow, ...]:
    """Give VaR and CVaR per level and the value reached once per return period."""
    # These are the empirical VaR and CVaR of crc_framework.Distribution, which
    # serializes the whole sample and is too slow for one call per site and cover.
    ordered = numpy.sort(values)
    ranks = numpy.arange(1, len(values) + 1) / len(values)

    def quantile(rank: float) -> float:
        return float(ordered[numpy.searchsorted(ranks, rank)])

    return (
        *((f"var_{quantity}", p, quantile(p)) for p in options.levels),
        *((f"cvar_{quantity}", p, cvar(values, p)) for p in options.levels),
        # (T - 1) / T is the correctly rounded rank, which 1 - 1 / T can miss.
        *(
            (f"{quantity}_return_level", years, quantile((years - 1) / years))
            for years in options.return_periods
        ),
    )


def _tail_weights(loss: FloatArray, level: float) -> FloatArray:
    """Weigh the worst ``1 - level`` of the years, sharing the boundary among ties."""
    count = (1 - level) * len(loss)
    # A level on a step of the sample must not reach into the next year.
    position = max(math.ceil(count - 1e-9 * len(loss)), 1)
    boundary = numpy.partition(loss, len(loss) - position)[len(loss) - position]
    above, ties = loss > boundary, loss == boundary
    share = (count - numpy.count_nonzero(above)) / numpy.count_nonzero(ties)
    return numpy.asarray(above + ties * max(share, 0.0), dtype=numpy.float64)


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator > 0 else None


def _correlation(loss: FloatArray, payout: FloatArray) -> float | None:
    if numpy.ptp(loss) == 0 or numpy.ptp(payout) == 0:
        return None
    return float(numpy.corrcoef(loss, payout)[0, 1])


def cover_rows(
    loss: FloatArray, payout: FloatArray, price: float | None, options: MetricOptions
) -> Iterator[MetricRow]:
    """Give every metric that depends on the payout, null where the price is unknown."""
    uncovered = numpy.maximum(loss - payout, 0.0)
    covered = numpy.minimum(loss, payout)
    expected_loss, expected_payout = float(loss.mean()), float(payout.mean())
    has_loss, pays = loss > 0, payout > 0
    yield "expected_loss", None, expected_loss
    yield "expected_payout", None, expected_payout
    yield "expected_uncovered", None, float(uncovered.mean())
    yield "premium", None, price
    yield "coverage_ratio", None, _ratio(float(covered.mean()), expected_loss)
    yield "payout_to_loss_ratio", None, _ratio(expected_payout, expected_loss)
    for level in options.levels:
        weights = _tail_weights(loss, level)
        yield (
            "tail_coverage",
            level,
            _ratio(float(weights @ covered), float(weights @ loss)),
        )
        # Both weights sum to the same number of years, which cancels.
        tail = float(_tail_weights(uncovered, level) @ uncovered)
        yield "cvar_uncovered_to_loss", level, _ratio(tail, float(weights @ loss))
    yield (
        "false_negative_rate",
        None,
        _ratio(float((has_loss & ~pays).sum()), float(has_loss.sum())),
    )
    yield (
        "false_positive_rate",
        None,
        _ratio(float((pays & ~has_loss).sum()), float((~has_loss).sum())),
    )
    yield "rmse", None, math.sqrt(float(numpy.square(loss - payout).mean()))
    yield "correlation", None, _correlation(loss, payout)
    yield from tail_rows("payout", payout, options)
    yield from tail_rows("uncovered", uncovered, options)
    net_loss = tail_rows("net_loss", loss - payout + (price or 0.0), options)
    yield from ((n, p, None if price is None else v) for n, p, v in net_loss)
