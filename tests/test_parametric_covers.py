"""Stated parametric covers on simulated annual losses."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import crc_framework as cf
import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pytest

from crc_sdk import (
    Assets,
    Dataset,
    FreeTerm,
    LossResult,
    LossRun,
    LossRunMetadata,
    ParametricCover,
    ParametricResult,
    PayoutKind,
    Period,
    PolicyColumns,
    Pricing,
    Probability,
    Variable,
)
from crc_sdk._loss_artifact import _result
from crc_sdk._parametric_metrics import MetricOptions, tail_rows

_CASES = sorted((Path(__file__).parent / "fixtures" / "parametric").glob("*.json"))
_DEPTH = cf.DepthAboveGround(unit=cf.LengthUnit.METRE)
_VARIABLE = Variable("test:depth", measurement=_DEPTH)
_RANKS = (0.0, 0.5, 0.9, 0.99, 1.0)
_CURRENT = (0.0, 0.0, 0.5, 1.5, 3.0)
_WARMER = (0.0, 0.2, 0.9, 2.2, 4.0)
_VALUES = {"north": 400_000.0, "south": 650_000.0}
_STEP = ParametricCover(PayoutKind.STEP, thresholds=[0.5, 1.5], amounts=[1e4, 6e4])
_LINEAR = ParametricCover(PayoutKind.LINEAR, thresholds=[0.4, 2.0], amounts=[9e4])


def _run(
    depths: Sequence[float] = _CURRENT,
    *,
    deductible: float = 0.0,
    include_components: bool = True,
    include_ranks: bool = True,
    seed: int = 11,
) -> LossRun:
    count = len(_RANKS)
    hazard = Dataset.from_quantiles(
        {
            "support_id": ["n"] * count + ["s"] * count,
            "longitude": [24.0] * count + [24.2] * count,
            "latitude": [60.0] * (2 * count),
            "probability": _RANKS * 2,
            "value": [*depths, *(0.8 * depth for depth in depths)],
        },
        variable=_VARIABLE,
        period=Period.window(1981, 2010),
        probability=Probability.annual(tail=cf.Tail.UPPER),
    )
    assets = Assets(
        {
            "asset_id": list(_VALUES),
            "longitude": [24.0, 24.2],
            "latitude": [60.0, 60.0],
            "value": list(_VALUES.values()),
        }
    )
    damage = cf.Impact.linear(
        slope=0.2,
        minimum=0.0,
        maximum=1.0,
        input=_DEPTH,
        output=cf.Ratio(unit=cf.RatioUnit.FRACTION),
    )
    return LossRun(
        hazard.evaluate(assets)
        .probabilities(_RANKS)
        .impact("damage", damage, variable=_VARIABLE),
        damage_response="damage",
        peril="flood",
        policy=PolicyColumns(
            total_insured_value="value",
            deductible=deductible,
            currency="EUR",
            valuation_basis="cost",
        ),
        spec=cf.AnnualLossSpec(trials=400, seed=seed),
        include_components=include_components,
        include_ranks=include_ranks,
    )


@pytest.fixture(scope="module")
def losses() -> LossResult:
    return _run().read()


def _metrics(
    result: ParametricResult, cover: str, asset_id: str | None
) -> dict[tuple[str, float | None], float | None]:
    rows = [
        row
        for row in result.table.to_pylist()
        if (row["cover"], row["asset_id"]) == (cover, asset_id)
    ]
    found = {(row["metric"], row["level"]): row["value"] for row in rows}
    assert len(found) == len(rows)
    return found


def _case_cover(payout: Mapping[str, Any]) -> ParametricCover:
    kind = PayoutKind(payout["kind"])
    thresholds, amounts = {
        PayoutKind.LINEAR: (("attachment", "exhaustion"), ("limit",)),
        PayoutKind.BINARY: (("trigger",), ("amount",)),
        PayoutKind.STEP: (("breakpoints",), ("levels",)),
        PayoutKind.PIECEWISE_LINEAR: (("knots",), ("levels",)),
    }[kind]

    def term(value: Any) -> float | FreeTerm:
        if not isinstance(value, dict):
            return float(value)
        free = value["free"]
        if free["grid"] is not None:
            return FreeTerm(grid=free["grid"])
        return FreeTerm(lower=free["lower"], upper=free["upper"])

    def terms(names: tuple[str, ...]) -> list[float | FreeTerm]:
        return [term(x) for name in names for x in np.atleast_1d(payout[name])]

    return ParametricCover(kind, thresholds=terms(thresholds), amounts=terms(amounts))


def _case_value(
    found: Mapping[tuple[str, float | None], float | None], column: str
) -> float | None:
    for marker, name in (("_rp", "{}_return_level"), ("_b", "{}")):
        metric, separator, level = column.rpartition(marker)
        if separator and level.replace("_", "").isdigit():
            return found[name.format(metric), float(level.replace("_", "."))]
    return found[column.removesuffix("_l0"), None]


def _case_pricing(terms: Mapping[str, Any]) -> Pricing:
    if terms["kind"] == "pure":
        return Pricing.pure()
    return Pricing.cost_of_capital(rate=terms["rate"], level=terms["q"])


def _case_sample(
    metadata: LossRunMetadata, sample: Mapping[str, Any]
) -> tuple[LossResult, float]:
    loss, hazard = (
        np.array(sample[name], dtype=float)[:, 0] for name in ("loss", "index")
    )
    result = _result(metadata, loss, {"A1": loss}, None, {"A1": hazard})
    return result, float(loss.max())


def _check_metrics(
    result: ParametricResult,
    metrics: Mapping[str, Any],
    scale: float,
    tolerance: float,
    sites: Sequence[str | None] = ("A1", None),
) -> None:
    for site in sites:
        found = _metrics(result, "case", site)
        for column, expected in metrics.items():
            value = _case_value(found, column)
            if expected is None:
                assert value is None, column
                continue
            either = expected["either"] if isinstance(expected, dict) else [expected]
            unitless = column.startswith(
                ("coverage", "payout_to", "corr", "tail", "cvar_uncovered_to", "false")
            )
            floor = 1e-9 if unitless else 1e-9 * scale
            assert any(
                value == pytest.approx(x, rel=tolerance, abs=floor) for x in either
            ), column


@pytest.mark.parametrize("trials", [1, 7, 333, 2_000])
@pytest.mark.parametrize("decimals", [-4, 2])
def test_tail_metrics_equal_those_of_the_framework(trials: int, decimals: int) -> None:
    values = np.random.default_rng(trials).normal(0, 2e4, trials).round(decimals)
    levels, years = (1 / 3, 0.9, 0.99, 0.9999), (2.0, 7.0, 100.0, 1e6)
    reference = cf.Distribution.empirical(values)
    cvar = cf.Statistic.CVAR
    expected = [
        *(float(reference.quantile(p)) for p in levels),
        *(
            reference.statistics(metrics=(cvar,), level=p).values[cvar].value
            for p in levels
        ),
        *(float(reference.quantile((t - 1) / t)) for t in years),
    ]
    rows = tail_rows("loss", values, MetricOptions(levels, years))
    assert [row[2] for row in rows] == pytest.approx(expected, rel=1e-12, abs=1e-9)


@pytest.mark.parametrize("path", _CASES, ids=lambda path: path.stem)
def test_covers_reproduce_the_reference_metrics(path: Path, losses: LossResult) -> None:
    case = json.loads(path.read_text(encoding="utf-8"))
    sample, scale = _case_sample(losses.metadata, case["sample"])
    cover = _case_cover(case["cover"]["payout"])
    result = sample.evaluate_covers(
        {"case": cover}, pricing=_case_pricing(case["pricing"])
    )
    _check_metrics(
        result, case["expected"]["metrics"], scale, case["tolerances"]["metrics"]
    )


def test_every_reference_case_is_present() -> None:
    assert len(_CASES) == 14


@pytest.mark.parametrize(
    ("kind", "thresholds", "amounts", "expected"),
    [
        (PayoutKind.LINEAR, [1, 3], [10], [0, 0, 5, 10, 10]),
        (PayoutKind.STEP, [1, 3], [4, 10], [0, 4, 4, 10, 10]),
        (PayoutKind.PIECEWISE_LINEAR, [1, 3], [4, 10], [0, 4, 7, 10, 10]),
        (PayoutKind.BINARY, [3], [10], [0, 0, 0, 10, 10]),
    ],
)
def test_payouts_start_at_the_threshold_and_stay_at_the_last_amount(
    kind: PayoutKind,
    thresholds: list[float],
    amounts: list[float],
    expected: list[float],
) -> None:
    cover = ParametricCover(kind, thresholds=thresholds, amounts=amounts)
    hazard = np.array([[np.nextafter(1, 0), 1, 2, 3, 9]])
    np.testing.assert_allclose(cover.payout(hazard), [expected], atol=1e-12)
    assert ParametricCover.from_json(cover.to_json()) == cover
    with pytest.raises(ValueError):
        cover.payout(np.array([np.nan]))


@pytest.mark.parametrize(
    ("kind", "thresholds", "amounts", "error"),
    [
        (PayoutKind.LINEAR, [1], [10], ValueError),
        (PayoutKind.BINARY, [1, 2], [10], ValueError),
        (PayoutKind.STEP, [], [], ValueError),
        (PayoutKind.STEP, [1, 2], [10], ValueError),
        (PayoutKind.PIECEWISE_LINEAR, [1], [10], ValueError),
        (PayoutKind.STEP, [2, 2], [1, 2], ValueError),
        (PayoutKind.STEP, [1, 2], [2, 1], ValueError),
        (PayoutKind.BINARY, [1], [-1], ValueError),
        (PayoutKind.BINARY, [np.inf], [1], ValueError),
        (PayoutKind.BINARY, ["1"], [1], TypeError),
        (PayoutKind.BINARY, 1, [1], TypeError),
        ("binary", [1], [1], TypeError),
    ],
)
def test_covers_reject_incomplete_or_disordered_terms(
    kind: Any, thresholds: Any, amounts: Any, error: type[Exception]
) -> None:
    with pytest.raises(error):
        ParametricCover(kind, thresholds=thresholds, amounts=amounts)


def test_cover_identity_follows_its_terms() -> None:
    same = ParametricCover(
        PayoutKind.STEP, thresholds=(0.5, 1.5), amounts=(10_000, 60_000)
    )
    assert same == _STEP and same.id == _STEP.id != _LINEAR.id
    zero, negative = (
        ParametricCover(PayoutKind.BINARY, thresholds=[x], amounts=[1])
        for x in (0.0, -0.0)
    )
    assert zero.id == negative.id
    falling = ParametricCover(
        PayoutKind.STEP, thresholds=[1, 2], amounts=[2, 1], monotone=False
    )
    assert ParametricCover.from_json(falling.to_json()) == falling
    for text in ("[]", '{"kind": "step"}', _STEP.to_json().replace("step", "other")):
        with pytest.raises(ValueError):
            ParametricCover.from_json(text)


def test_pricing_checks_its_terms() -> None:
    for rate, level in ((-0.1, 0.9), (1.1, 0.9), (0.1, 0.0), (0.1, 1.0)):
        with pytest.raises(ValueError):
            Pricing.cost_of_capital(rate=rate, level=level)
    with pytest.raises(TypeError):
        Pricing()


def test_table_holds_every_site_and_the_total(losses: LossResult) -> None:
    assert losses.components is not None and losses.hazard_values is not None
    pricing = Pricing.cost_of_capital(rate=0.2, level=0.9)
    by_site = {"south": _LINEAR, "north": _STEP}
    result = losses.evaluate_covers(
        {"one": _STEP, "own": by_site},
        pricing=pricing,
        levels=[0.9],
        return_periods=[20],
    )
    assert isinstance(result.table, pa.Table)
    assert result.table.column_names == [
        *("cover", "asset_id", "sample", "metric", "level", "value")
    ]
    order = dict.fromkeys(
        (row["cover"], row["asset_id"]) for row in result.table.to_pylist()
    )
    assert list(order) == [
        (cover, site) for cover in ("one", "own") for site in ("north", "south", None)
    ]
    assert result.table["sample"].null_count == result.table.num_rows
    assert result.covers["one"] == {"north": _STEP, "south": _STEP}
    assert result.covers["own"] == by_site
    assert result.pricing == pricing and result.losses is losses.metadata

    payouts = {
        site: cover.payout(losses.hazard_values[site])
        for site, cover in by_site.items()
    }
    prices = {
        site: 0.8 * payout.mean() + 0.2 * np.sort(payout)[-40:].mean()
        for site, payout in payouts.items()
    }
    for site, price in prices.items():
        assert _metrics(result, "own", site)["premium", None] == pytest.approx(price)
    total = _metrics(result, "own", None)
    net = losses.totals - sum(payouts.values()) + sum(prices.values())
    assert total["premium", None] == pytest.approx(sum(prices.values()))
    assert total["cvar_net_loss", 0.9] == pytest.approx(np.sort(net)[-40:].mean())
    assert total["net_loss_return_level", 20.0] == pytest.approx(np.sort(net)[-21])

    summary = losses.summary(levels=[0.9], return_periods=[20])
    assert total["expected_loss", None] == pytest.approx(summary.average_annual_loss)
    assert total["var_loss", 0.9] == summary.at(0.9).value_at_risk
    assert total["loss_return_level", 20.0] == summary.aep[0].loss


def test_scenarios_compare_covers_on_the_same_years(losses: LossResult) -> None:
    warmer = _run(_WARMER).read()
    assert warmer.primary_ranks is not None and losses.primary_ranks is not None
    assert warmer.hazard_values is not None and losses.hazard_values is not None
    for site, ranks in losses.primary_ranks.items():
        np.testing.assert_array_equal(warmer.primary_ranks[site], ranks)
        assert (warmer.hazard_values[site] >= losses.hazard_values[site]).all()
    covers = {"step": _STEP, "linear": _LINEAR}
    with patch("builtins.open", side_effect=AssertionError("no file access")):
        before, after = (run.evaluate_covers(covers) for run in (losses, warmer))
    assert before.covers == after.covers
    assert before.losses.spec == after.losses.spec
    assert before.losses.run_id != after.losses.run_id
    for cover in covers:
        for metric in ("expected_loss", "expected_payout", "premium"):
            low, high = (
                _metrics(result, cover, None)[metric, None]
                for result in (before, after)
            )
            assert low is not None and high is not None and low < high


def test_undefined_metrics_are_null() -> None:
    found = _metrics(
        _run(deductible=1e9).read().evaluate_covers({"step": _STEP}), "step", None
    )
    undefined = {
        *("coverage_ratio", "payout_to_loss_ratio", "tail_coverage"),
        *("cvar_uncovered_to_loss", "false_negative_rate", "correlation"),
    }
    assert {metric for (metric, _), value in found.items() if value is None} == (
        undefined
    )
    assert found["expected_loss", None] == 0.0


def test_covers_need_components_and_hazards_in_memory(
    losses: LossResult, tmp_path: Path
) -> None:
    saved = _run().write(tmp_path / "losses.parquet").read()
    single = _run(include_ranks=False)
    other = LossRun(
        single._perils[0].evaluation,
        damage_response="damage",
        peril="surge",
        policy=single._perils[0].policy,
        spec=single._spec,
        include_components=True,
    )
    combined = LossRun.separate_perils(
        [single, other], dependence=cf.PerilDependence.independent()
    )
    for result in (
        saved,
        single.read(),
        combined.read(),
        _run(include_components=False).read(),
    ):
        with pytest.raises(ValueError):
            result.evaluate_covers({"step": _STEP})


@pytest.mark.parametrize(
    ("covers", "options", "error"),
    [
        ({}, {}, ValueError),
        (_STEP, {}, TypeError),
        ({"": _STEP}, {}, ValueError),
        ({"a": "step"}, {}, TypeError),
        ({"a": {"north": _STEP}}, {}, ValueError),
        ({"a": {"north": _STEP, "south": _STEP, "west": _STEP}}, {}, ValueError),
        ({"a": {"north": _STEP, "south": None}}, {}, TypeError),
        ({"a": _STEP}, {"pricing": 0.1}, TypeError),
        ({"a": _STEP}, {"levels": [1.0]}, ValueError),
        ({"a": _STEP}, {"levels": [0.9, 0.9]}, ValueError),
        ({"a": _STEP}, {"return_periods": [1]}, ValueError),
    ],
)
def test_evaluation_rejects_incomplete_requests(
    losses: LossResult, covers: Any, options: dict[str, Any], error: type[Exception]
) -> None:
    with pytest.raises(error):
        losses.evaluate_covers(cast(Any, covers), **options)
