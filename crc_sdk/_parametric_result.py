"""Evaluate stated covers on the simulated years of one loss run."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy
import pyarrow as pa  # type: ignore[import-untyped]

from ._dataset_schema import _identifier
from ._parametric_cover import ParametricCover, Pricing, _terms
from ._parametric_metrics import (
    MetricOptions,
    MetricRow,
    cover_rows,
    premium,
    tail_rows,
)
from ._parametric_payouts import FloatArray

if TYPE_CHECKING:
    from ._loss_artifact import LossResult, LossRunMetadata

_SCHEMA = pa.schema(
    (
        pa.field("cover", pa.string(), nullable=False),
        pa.field("asset_id", pa.string()),
        pa.field("sample", pa.string()),
        pa.field("metric", pa.string(), nullable=False),
        pa.field("level", pa.float64()),
        pa.field("value", pa.float64()),
    )
)


@dataclass(frozen=True, slots=True, init=False, eq=False)
class ParametricResult:
    """Metrics of labelled covers on one loss run, per site and in total.

    ``table`` has one row per cover, site, metric and level. ``asset_id`` is
    null for the owner's total over all sites, and ``sample`` is null for a
    stated cover. ``level`` is a non-exceedance level, or a return period in
    years for the metrics named ``*_return_level``. ``value`` is null where the
    metric is undefined.
    """

    table: pa.Table
    covers: Mapping[str, Mapping[str, ParametricCover]]
    pricing: Pricing
    losses: LossRunMetadata

    def __init__(self) -> None:
        raise TypeError("Use LossResult.evaluate_covers() to obtain a ParametricResult")


def _options(levels: Sequence[float], return_periods: Sequence[float]) -> MetricOptions:
    ranks = _terms(levels, "levels")
    periods = _terms(return_periods, "return_periods")
    if any(not 0 < rank < 1 for rank in ranks):
        raise ValueError("levels must be strictly between zero and one")
    if any(years <= 1 for years in periods):
        raise ValueError("return_periods must be greater than one year")
    if len(set(ranks)) != len(ranks) or len(set(periods)) != len(periods):
        raise ValueError("levels and return_periods must not repeat a value")
    return MetricOptions(ranks, periods)


def _covers_by_site(
    label: str,
    value: ParametricCover | Mapping[str, ParametricCover],
    sites: Mapping[str, FloatArray],
) -> Mapping[str, ParametricCover]:
    if isinstance(value, ParametricCover):
        return MappingProxyType(dict.fromkeys(sites, value))
    if not isinstance(value, Mapping) or any(
        not isinstance(cover, ParametricCover) for cover in value.values()
    ):
        raise TypeError(
            f"Cover {label!r} must be a ParametricCover or map asset IDs to them"
        )
    missing = [site for site in sites if site not in value]
    unknown = [site for site in value if site not in sites]
    if missing or unknown:
        raise ValueError(
            f"Cover {label!r} must name every asset ID of the run as a string: "
            f"missing={missing}, unknown={unknown}"
        )
    return MappingProxyType({site: value[site] for site in sites})


def evaluate_covers(
    losses: LossResult,
    covers: Mapping[str, ParametricCover | Mapping[str, ParametricCover]],
    *,
    pricing: Pricing | None,
    levels: Sequence[float],
    return_periods: Sequence[float],
) -> ParametricResult:
    components, hazards = losses.components, losses.hazard_values
    if components is None or hazards is None:
        raise ValueError(
            "Covers need the loss and the hazard of every site and year. Read a "
            "single-peril LossRun with include_components=True and "
            "include_ranks=True. A saved artifact doesn't hold hazard values."
        )
    if not isinstance(covers, Mapping):
        raise TypeError("covers must map labels to covers")
    if not covers:
        raise ValueError("covers must hold at least one cover")
    if pricing is None:
        pricing = Pricing.pure()
    elif not isinstance(pricing, Pricing):
        raise TypeError("pricing must be Pricing or None")
    options = _options(levels, return_periods)
    selected = {
        _identifier(label, "cover label"): _covers_by_site(label, value, components)
        for label, value in covers.items()
    }
    loss_tails = {
        site: tail_rows("loss", loss, options) for site, loss in components.items()
    }
    total_tail = tail_rows("loss", losses.totals, options)

    rows: list[tuple[str, str | None, None, str, float | None, float | None]] = []

    def add(label: str, site: str | None, metrics: Sequence[MetricRow]) -> None:
        rows.extend((label, site, None, *metric) for metric in metrics)

    for label, by_site in selected.items():
        total: FloatArray = numpy.zeros(len(losses.totals))
        prices = []
        for site, cover in by_site.items():
            loss, payout = components[site], cover.payout(hazards[site])
            prices.append(premium(payout, pricing))
            total += payout
            metrics = cover_rows(loss, payout, prices[-1], options)
            add(label, site, (*metrics, *loss_tails[site]))
        # Every site has its own contract, so the owner pays the sum of the premiums.
        metrics = cover_rows(losses.totals, total, math.fsum(prices), options)
        add(label, None, (*metrics, *total_tail))

    result = object.__new__(ParametricResult)
    for name, value in {
        "table": pa.Table.from_arrays(
            [
                pa.array(column, type=field.type)
                for column, field in zip(zip(*rows, strict=True), _SCHEMA, strict=True)
            ],
            schema=_SCHEMA,
        ),
        "covers": MappingProxyType(selected),
        "pricing": pricing,
        "losses": losses.metadata,
    }.items():
        object.__setattr__(result, name, value)
    return result
