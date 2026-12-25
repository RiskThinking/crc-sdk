"""Evaluate stated covers on the simulated years of one loss run."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

import numpy
import pyarrow as pa  # type: ignore[import-untyped]

from ._dataset_schema import _identifier
from ._parametric_cover import (
    ParametricCover,
    Pricing,
    _terms,
    covers_by_site,
    has_free_terms,
    site_years,
)
from ._parametric_design import ParametricDesign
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
    null for the owner's total over all sites. ``sample`` is null for a stated
    cover, ``"design"`` for a designed one on years drawn with the seed it was
    designed on, and ``"test"`` on others. ``level`` is a non-exceedance level,
    or a return period in years for the metrics named ``*_return_level``.
    ``value`` is null where the metric is undefined. ``pricing`` applies to stated
    covers: a designed cover keeps its own premium. The premium and net loss of a
    site are null where a joint design prices only the total.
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


def evaluate_covers(
    losses: LossResult,
    covers: Mapping[
        str, ParametricCover | Mapping[str, ParametricCover] | ParametricDesign
    ],
    *,
    pricing: Pricing | None,
    levels: Sequence[float],
    return_periods: Sequence[float],
) -> ParametricResult:
    components, hazards = site_years(losses)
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
        _identifier(label, "cover label"): covers_by_site(
            f"Cover {label!r}",
            value.covers if isinstance(value, ParametricDesign) else value,
            components,
        )
        for label, value in covers.items()
    }
    for label, by_site in selected.items():
        if any(has_free_terms(cover) for cover in by_site.values()):
            raise ValueError(f"Cover {label!r} has free terms. Design it first.")
    loss_tails = {
        site: tail_rows("loss", loss, options) for site, loss in components.items()
    }
    total_tail = tail_rows("loss", losses.totals, options)

    rows: list[tuple[str, str | None, str | None, str, float | None, float | None]] = []

    def add(label: str, site: str | None, metrics: Sequence[MetricRow]) -> None:
        design, sample = covers[label], None
        if isinstance(design, ParametricDesign):
            same = design.losses.spec.seed == losses.metadata.spec.seed
            sample = "design" if same else "test"
        rows.extend((label, site, sample, *metric) for metric in metrics)

    for label, by_site in selected.items():
        total: FloatArray = numpy.zeros(len(losses.totals))
        design = covers[label]
        prices: dict[str | None, float | None] = {}
        for site, cover in by_site.items():
            loss, payout = components[site], cover.payout(hazards[site])
            prices[site] = (
                design.premium[site]
                if isinstance(design, ParametricDesign)
                else premium(payout, pricing)
            )
            total += payout
            metrics = cover_rows(loss, payout, prices[site], options)
            add(label, site, (*metrics, *loss_tails[site]))
        if isinstance(design, ParametricDesign) and None in design.premium:
            price = design.premium[None]
        else:
            # Every site has its own contract, so the owner pays all premiums.
            price = math.fsum(cast(Iterable[float], prices.values()))
        metrics = cover_rows(losses.totals, total, price, options)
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
