"""Parametric covers designed on simulated annual losses."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pytest

from crc_sdk import (
    Budget,
    DesignScope,
    FreeTerm,
    LossResult,
    Objective,
    ParametricCover,
    ParametricDesign,
    PayoutKind,
    Pricing,
    ValidationError,
)
from crc_sdk._loss_artifact import _result
from crc_sdk._parametric_solver import SolverError

from .test_parametric_covers import (
    _case_cover,
    _case_pricing,
    _case_sample,
    _check_metrics,
    _metrics,
    _run,
)

_FIXTURES = Path(__file__).parent / "fixtures" / "parametric"
_CASES = sorted((_FIXTURES / "design").glob("*.json"))
_JOINT_CASES = sorted((_FIXTURES / "joint").glob("*.json"))
_MSE = Objective.mse()
_MEAN = Objective.expected_uncovered()
_TAIL = Objective.weighted_cvar(alpha=0.7, beta=0.9)
_FREE = FreeTerm()
_STEP = ParametricCover(PayoutKind.STEP, thresholds=[0.5, 1.5], amounts=[_FREE, _FREE])
_COC = Pricing.cost_of_capital(rate=0.1, level=0.9)
_HAZARD = [0, 1, 2, 5, 9, 3, 0, 4, 7, 1]
_LOSS = [0, 0, 0, 5e5, 1e6, 2e5, 0, 3e5, 8e5, 0]


@pytest.fixture(scope="module")
def losses() -> LossResult:
    return _run().read()


@pytest.fixture(scope="module")
def fresh() -> LossResult:
    return _run(seed=12).read()


@pytest.fixture(scope="module")
def site(losses: LossResult) -> LossResult:
    loss = np.array(_LOSS)
    hazard = np.array(_HAZARD, dtype=float)
    return _result(losses.metadata, loss, {"A1": loss}, None, {"A1": hazard})


def _step(*amounts: float | FreeTerm) -> ParametricCover:
    return ParametricCover(
        PayoutKind.STEP, thresholds=[3, 6][: len(amounts)], amounts=amounts
    )


def _objective(terms: Mapping[str, Any]) -> Objective:
    if terms["kind"] == "weighted_cvar":
        return Objective.weighted_cvar(alpha=terms["alpha"], beta=terms["beta"])
    return _MSE if terms["kind"] == "mse" else _MEAN


@pytest.mark.parametrize("path", _CASES, ids=lambda path: path.stem)
def test_designs_reproduce_the_reference_terms(
    path: Path, losses: LossResult, fresh: LossResult
) -> None:
    case = json.loads(path.read_text(encoding="utf-8"))
    expected, payout = case["expected"], case["cover"]["payout"]
    sample, scale = _case_sample(losses.metadata, case["sample"])
    objective = _objective(case["objective"])
    design = sample.design_covers(
        _case_cover(payout),
        objective,
        pricing=_case_pricing(case["pricing"]),
        budget=Budget.ratio(case["budget"]["ratio"]),
    )
    terms = dict(payout)
    for name, value in expected["parameters"].items():
        field, _, position = name.rstrip("]").partition("[")
        if position:
            terms[field] = list(terms[field])
            terms[field][int(position)] = value
        else:
            terms[field] = value
    cover, answer = design.covers["A1"], _case_cover(terms)
    assert cover.thresholds == answer.thresholds
    assert cover.amounts == pytest.approx(answer.amounts, rel=1e-6, abs=1e-9 * scale)
    unit = scale**2 if objective.kind is Objective.Kind.MSE else scale
    assert design.objective_value["A1"] == pytest.approx(
        expected["objective_value"], rel=1e-6, abs=1e-9 * unit
    )
    assert design.premium["A1"] == pytest.approx(expected["premium"], rel=1e-6)
    unpaid = [f"levels[{position}]" for position in design.unidentified["A1"]]
    assert unpaid == expected["unidentified"]
    assert design.unique["A1"] is expected["unique"]

    result = sample.evaluate_covers({"case": design})
    assert set(result.table["sample"].to_pylist()) == {"design"}
    _check_metrics(result, expected["metrics"], scale, case["tolerances"]["metrics"])
    if case["evaluation_sample"] is not None:
        other, scale = _case_sample(fresh.metadata, case["evaluation_sample"])
        result = other.evaluate_covers({"case": design})
        assert set(result.table["sample"].to_pylist()) == {"test"}
        metrics = expected["out_of_sample"]["metrics"]
        _check_metrics(result, metrics, scale, case["tolerances"]["metrics"])


def test_every_reference_design_is_present() -> None:
    assert len(_CASES) == 34 and len(_JOINT_CASES) == 14
    assert sum("-mse-" in path.stem for path in _CASES) == 12


def _value(objective: Objective, gap: np.ndarray[Any, Any]) -> float:
    if objective.kind is Objective.Kind.MSE:
        return float((gap**2).mean())
    uncovered = np.maximum(gap, 0)
    alpha, beta = objective.alpha or 0.0, objective.beta or 0.5
    ordered = np.sort(uncovered)[::-1]
    weight = np.clip(len(gap) * (1 - beta) - np.arange(len(gap)), 0, 1)
    tail = float(ordered @ weight / weight.sum())
    return alpha * tail + (1 - alpha) * float(uncovered.mean())


@pytest.mark.parametrize("objective", [_MSE, _MEAN, _TAIL], ids=lambda o: o.kind.value)
def test_no_allowed_change_improves_a_design(
    objective: Objective, losses: LossResult
) -> None:
    # The goals are convex, so a better design would show as a gain on the way
    # to some other allowed one.
    rng = np.random.default_rng(3)
    for _ in range(12):
        hazard = np.round(rng.gamma(2, 1, 80), 1)
        loss = np.maximum(hazard - 1, 0) ** 2 * rng.lognormal(0, 0.5, 80)
        sample = _result(losses.metadata, loss, {"A1": loss}, None, {"A1": hazard})
        thresholds = sorted(rng.choice(np.arange(1, 9) / 2, 4, replace=False).tolist())
        template = ParametricCover(
            PayoutKind.PIECEWISE_LINEAR,
            thresholds=thresholds,
            amounts=[FreeTerm(upper=0.8 * loss.max())] * 4,
        )
        budget = 0.5 * loss.mean()
        design = sample.design_covers(template, objective, budget=Budget.ratio(0.5))
        found = np.array(design.covers["A1"].amounts, dtype=float)
        paid = design.covers["A1"].payout(hazard)
        best = _value(objective, loss - paid)
        assert design.objective_value["A1"] == pytest.approx(best)
        assert paid.mean() <= budget * (1 + 1e-7)
        assert found[-1] <= 0.8 * loss.max() and (np.diff(found) >= 0).all()
        for _ in range(200):
            other = sorted(rng.uniform(0, 0.8 * loss.max(), 4).tolist())
            cover = ParametricCover(template.kind, thresholds=thresholds, amounts=other)
            payout = cover.payout(hazard)
            payout *= min(1.0, budget / payout.mean())
            for step in (1e-3, 0.1, 1.0):
                value = _value(objective, loss - paid - step * (payout - paid))
                assert value >= best * (1 - 1e-8)


def test_a_design_keeps_its_premium_on_other_years(
    losses: LossResult, fresh: LossResult
) -> None:
    design = losses.design_covers(_STEP, _MEAN, pricing=_COC, budget=Budget.ratio(0.5))
    result = fresh.evaluate_covers(
        {"designed": design, "stated": design.covers}, pricing=_COC
    )
    samples = {(r["cover"], r["sample"]) for r in result.table.to_pylist()}
    assert samples == {("designed", "test"), ("stated", None)}
    components = losses.components
    assert components is not None
    premiums = {name: design.premium[name] for name in components}
    for name, premium in premiums.items():
        assert premium == pytest.approx(0.5 * components[name].mean())
        assert _metrics(result, "designed", name)["premium", None] == premium
        assert _metrics(result, "stated", name)["premium", None] != premium
    total = _metrics(result, "designed", None)["premium", None]
    assert total == pytest.approx(sum(cast(Iterable[float], premiums.values())))
    assert result.covers["designed"] == design.covers
    assert design.losses == losses.metadata and design.objective == _MEAN


def test_every_site_is_designed_on_its_own(losses: LossResult) -> None:
    fixed = ParametricCover(PayoutKind.BINARY, thresholds=[1], amounts=[7e4])
    both = losses.design_covers(_STEP, _MSE, budget=Budget.ratio(0.5))
    one = losses.design_covers(
        {"north": _STEP, "south": fixed}, _MSE, budget=Budget.ratio(0.5)
    )
    assert one.covers["north"] == both.covers["north"]
    assert one.covers["south"] == fixed
    assert both.covers["north"] != both.covers["south"]


@pytest.mark.parametrize("objective", [_MSE, _MEAN, _TAIL], ids=lambda o: o.kind.value)
def test_limits_budgets_and_stated_terms_hold(
    objective: Objective, site: LossResult
) -> None:
    capped = site.design_covers(_step(_FREE, _FREE), objective, limit=4e5)
    amounts = capped.covers["A1"].amounts
    assert amounts[1] == pytest.approx(4e5) and max(cast(list[float], amounts)) <= 4e5
    partly = site.design_covers(
        _step(1e5, _FREE), objective, budget=Budget.amount(1.4e5)
    )
    assert partly.covers["A1"].amounts == pytest.approx((1e5, 5.5e5))
    assert partly.premium["A1"] == pytest.approx(1.4e5)
    trigger = ParametricCover(
        PayoutKind.BINARY, thresholds=[FreeTerm(grid=[2, 3, 5, 8])], amounts=[5e5]
    )
    chosen = site.design_covers(trigger, objective, budget=Budget.ratio(0.7))
    assert chosen.covers["A1"].thresholds == (5.0,)


def test_equally_good_and_unpaid_terms_are_reported(site: LossResult) -> None:
    # The budget doesn't bind, so any payout above the losses does equally well.
    loose = site.design_covers(_step(_FREE, _FREE), _MEAN, budget=Budget.ratio(100))
    assert loose.unique["A1"] is False
    assert loose.covers["A1"].amounts == pytest.approx((5e5, 1e6))
    # No year lies between these triggers.
    trigger = ParametricCover(
        PayoutKind.BINARY, thresholds=[FreeTerm(grid=[5.5, 6, 6.5])], amounts=[_FREE]
    )
    tied = site.design_covers(trigger, _MSE)
    assert tied.unique["A1"] is False
    assert tied.covers["A1"].thresholds == (5.5,)
    # Two years can't settle four amounts.
    crowded = ParametricCover(
        PayoutKind.PIECEWISE_LINEAR, thresholds=[5.5, 6, 8, 10], amounts=[_FREE] * 4
    )
    assert site.design_covers(crowded, _MSE).unique["A1"] is None
    unpaid = ParametricCover(
        PayoutKind.STEP, thresholds=[3, 30], amounts=[_FREE, _FREE]
    )
    design = site.design_covers(unpaid, _MSE)
    amounts = design.covers["A1"].amounts
    assert design.unidentified["A1"] == (1,) and amounts[0] == amounts[1]


@pytest.mark.parametrize("objective", [_MSE, _MEAN, _TAIL], ids=lambda o: o.kind.value)
def test_a_site_without_losses_gets_no_payout(
    objective: Objective, losses: LossResult
) -> None:
    none = np.zeros(10)
    hazard = np.array(_HAZARD, dtype=float)
    sample = _result(losses.metadata, none, {"A1": none}, None, {"A1": hazard})
    budget = Budget.ratio(1)
    design = sample.design_covers(_step(_FREE, _FREE), objective, budget=budget)
    assert design.covers["A1"].amounts == (0.0, 0.0)
    assert design.premium["A1"] == design.objective_value["A1"] == 0


@pytest.mark.parametrize(
    ("template", "options", "code"),
    [
        (_step(_FREE), {}, "unbounded_cover_design"),
        (
            _step(FreeTerm(lower=9e5)),
            {"budget": Budget.ratio(0.1)},
            "infeasible_cover_design",
        ),
        (_step(5e5, _FREE), {"limit": 4e5}, "infeasible_cover_design"),
        (
            ParametricCover(
                PayoutKind.LINEAR,
                thresholds=[FreeTerm(grid=[8]), FreeTerm(grid=[4])],
                amounts=[_FREE],
            ),
            {"limit": 4e5},
            "infeasible_cover_design",
        ),
    ],
)
def test_impossible_designs_carry_a_code(
    template: ParametricCover, options: dict[str, Any], code: str, site: LossResult
) -> None:
    with pytest.raises(ValidationError) as caught:
        site.design_covers(template, _MEAN, **options)
    report = caught.value.report
    assert report.diagnostics[-1].code == code and report.valid is False


def test_a_solver_failure_carries_a_code(site: LossResult) -> None:
    with (
        patch("crc_sdk._parametric_design.solve_squares", side_effect=SolverError),
        pytest.raises(ValidationError) as caught,
    ):
        site.design_covers(_step(_FREE), _MSE)
    assert caught.value.report.diagnostics[-1].code == "cover_design_not_solved"


def test_only_the_linear_goals_need_the_extra(site: LossResult) -> None:
    with patch.dict(sys.modules, {"highspy": None}):
        assert site.design_covers(_step(_FREE), _MSE).solver == "numpy"
        with pytest.raises(ImportError, match=r"crc-sdk\[parametric\]"):
            site.design_covers(_step(_FREE), _MEAN, limit=1e5)
    code = "import sys, crc_sdk; sys.exit('highspy' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"template": _step(1.0)}, ValueError),
        ({"template": {"A2": _step(_FREE)}}, ValueError),
        ({"template": "step"}, TypeError),
        ({"objective": "mse"}, TypeError),
        ({"pricing": 0.1}, TypeError),
        ({"budget": 0.8}, TypeError),
        ({"limit": 0}, ValueError),
        ({"max_grid_points": 0}, ValueError),
        ({"scope": "joint"}, TypeError),
        ({"pricing": _COC, "budget": Budget.ratio(1)}, ValueError),
        (
            {
                "max_grid_points": 2,
                "template": ParametricCover(
                    PayoutKind.BINARY,
                    thresholds=[FreeTerm(grid=[1, 2, 3])],
                    amounts=[_FREE],
                ),
            },
            ValueError,
        ),
    ],
)
def test_design_arguments_are_checked(
    change: dict[str, Any], error: type[Exception], site: LossResult
) -> None:
    arguments = {"template": _step(_FREE), "objective": _MSE, **change}
    with pytest.raises(error) as caught:
        site.design_covers(**arguments)
    assert not isinstance(caught.value, ValidationError)


def test_an_amount_budget_needs_one_site(losses: LossResult) -> None:
    with pytest.raises(ValueError):
        losses.design_covers(_STEP, _MSE, budget=Budget.amount(1e4))


@pytest.mark.parametrize(
    "build",
    [
        lambda: FreeTerm(grid=[]),
        lambda: FreeTerm(grid=[2, 1]),
        lambda: FreeTerm(grid=[1], lower=1),
        lambda: FreeTerm(lower=2, upper=1),
        lambda: FreeTerm(lower=-1),
        lambda: ParametricCover(PayoutKind.STEP, thresholds=[_FREE], amounts=[1]),
        lambda: _step(FreeTerm(grid=[1, 2])),
        lambda: Budget.ratio(0),
        lambda: Budget.amount(float("inf")),
        lambda: Objective.weighted_cvar(alpha=1.1, beta=0.9),
        lambda: Objective.weighted_cvar(alpha=0.5, beta=1),
    ],
)
def test_invalid_terms_goals_and_budgets_are_refused(
    build: Callable[[], object],
) -> None:
    with pytest.raises(ValueError):
        build()


@pytest.mark.parametrize("cls", [Budget, Objective, ParametricDesign])
def test_results_and_choices_have_no_constructor(cls: type) -> None:
    with pytest.raises(TypeError):
        cls()


def test_a_template_has_an_identity_but_no_payout(losses: LossResult) -> None:
    template = ParametricCover(
        PayoutKind.LINEAR,
        thresholds=[FreeTerm(grid=[0.4, 0.5]), 2.0],
        amounts=[FreeTerm(lower=1e4, upper=9e4)],
    )
    copy = ParametricCover.from_json(template.to_json())
    assert copy == template and copy.id == template.id
    with pytest.raises(ValueError):
        template.payout(np.array([1.0]))
    with pytest.raises(ValueError):
        losses.evaluate_covers({"template": template})


def _joint_sample(
    losses: LossResult, sample: Mapping[str, Any]
) -> tuple[LossResult, dict[str, np.ndarray[Any, Any]]]:
    loss, hazard = (
        dict(zip(sample["asset_ids"], np.array(sample[name], dtype=float).T))
        for name in ("loss", "index")
    )
    total = np.array(sample["loss"], dtype=float).sum(axis=1)
    return _result(losses.metadata, total, loss, None, hazard), hazard


@pytest.mark.parametrize("path", _JOINT_CASES, ids=lambda path: path.stem)
def test_joint_designs_reproduce_the_reference(path: Path, losses: LossResult) -> None:
    case = json.loads(path.read_text(encoding="utf-8"))
    expected = case["expected"]
    sample, hazard = _joint_sample(losses, case["sample"])
    objective, scale = _objective(case["objective"]), float(sample.totals.max())
    design = sample.design_covers(
        {cover["asset_id"]: _case_cover(cover["payout"]) for cover in case["cover"]},
        objective,
        pricing=_case_pricing(case["pricing"]),
        budget=Budget.ratio(case["budget"]["ratio"]),
        scope=DesignScope.JOINT,
    )
    assert design.objective_value[None] == pytest.approx(
        expected["objective_value"], rel=1e-6
    )
    assert design.premium[None] == pytest.approx(expected["premium"], rel=1e-6)
    paid = sum(cover.payout(hazard[site]) for site, cover in design.covers.items())
    value = _value(objective, sample.totals - paid)
    assert value == pytest.approx(expected["objective_value"], rel=1e-6)
    for site, positions in design.unidentified.items():
        unpaid = [f"levels[{position}]" for position in positions]
        assert unpaid == expected["unidentified"][site]
    if not expected["unique"]:
        # The remaining terms and metrics depend on the split that a solver picks.
        assert not design.unique[None]
        return
    assert design.unique[None] is True
    for site, terms in expected["parameters"].items():
        assert design.covers[site].amounts == pytest.approx(
            tuple(terms.values()), rel=1e-6, abs=1e-9 * scale
        )
    result = sample.evaluate_covers({"case": design})
    _check_metrics(
        result,
        expected["metrics"],
        scale,
        case["tolerances"]["metrics"],
        sites=(None,),
    )


@pytest.mark.parametrize("objective", [_MSE, _MEAN, _TAIL], ids=lambda o: o.kind.value)
def test_a_joint_design_of_one_site_is_the_individual_one(
    objective: Objective, site: LossResult
) -> None:
    template, budget = _step(_FREE, _FREE), Budget.ratio(0.6)
    alone = site.design_covers(template, objective, budget=budget)
    joint = site.design_covers(
        template, objective, budget=budget, scope=DesignScope.JOINT
    )
    assert joint.covers == alone.covers and joint.unidentified == alone.unidentified
    for name in ("premium", "objective_value", "unique"):
        assert getattr(joint, name)[None] == getattr(alone, name)["A1"]


@pytest.mark.parametrize("many_rows", [0, 5_000])
@pytest.mark.parametrize("objective", [_MSE, _MEAN, _TAIL], ids=lambda o: o.kind.value)
def test_no_covers_within_the_budget_serve_the_total_better(
    objective: Objective, many_rows: int, losses: LossResult
) -> None:
    components, hazards = losses.components, losses.hazard_values
    assert components is not None and hazards is not None
    free = ParametricCover(
        PayoutKind.PIECEWISE_LINEAR,
        thresholds=[0.2, 1.0, 2.0],
        amounts=[FreeTerm(upper=2e5)] * 3,
        monotone=False,
    )
    budget = 0.4 * losses.totals.mean()
    with patch("crc_sdk._parametric_solver._MANY_ROWS", many_rows):
        design = losses.design_covers(
            {"north": _STEP, "south": free},
            objective,
            budget=Budget.amount(budget),
            limit=1.5e5,
            scope=DesignScope.JOINT,
        )
    best = design.objective_value[None]
    assert cast(float, design.premium[None]) <= budget * (1 + 1e-7)
    assert max(max(cast(Any, c.amounts)) for c in design.covers.values()) <= 1.5e5
    rng = np.random.default_rng(5)
    for _ in range(200):
        north = _with_amounts(_STEP, np.sort(rng.uniform(0, 1.5e5, 2)))
        south = _with_amounts(free, rng.uniform(0, 1.5e5, 3))
        paid = north.payout(hazards["north"]) + south.payout(hazards["south"])
        paid *= min(1.0, budget / paid.mean())
        assert _value(objective, losses.totals - paid) >= best * (1 - 1e-8)


def _with_amounts(
    cover: ParametricCover, amounts: np.ndarray[Any, Any]
) -> ParametricCover:
    return ParametricCover(
        cover.kind,
        thresholds=cover.thresholds,
        amounts=amounts.tolist(),
        monotone=cover.monotone,
    )


def test_a_joint_price_on_the_tail_belongs_to_the_total(
    losses: LossResult, fresh: LossResult
) -> None:
    def premiums(pricing: Pricing) -> tuple[ParametricDesign, dict[str | None, Any]]:
        design = losses.design_covers(
            _STEP,
            _MEAN,
            pricing=pricing,
            budget=Budget.ratio(0.5),
            scope=DesignScope.JOINT,
        )
        result = fresh.evaluate_covers({"joint": design})
        found = {}
        for site in ("north", "south", None):
            metrics = _metrics(result, "joint", site)
            found[site] = metrics["premium", None]
            priced = found[site] is not None
            assert (metrics["cvar_net_loss", 0.9] is not None) is priced
            assert (metrics["net_loss_return_level", 10.0] is not None) is priced
        return design, found

    design, found = premiums(_COC)
    budget = 0.5 * losses.totals.mean()
    assert found == {"north": None, "south": None, None: design.premium[None]}
    assert found[None] == pytest.approx(budget)
    design, found = premiums(Pricing.pure())
    assert found == design.premium
    assert found["north"] + found["south"] == pytest.approx(found[None])


def test_a_joint_design_needs_stated_thresholds(losses: LossResult) -> None:
    template = ParametricCover(
        PayoutKind.BINARY, thresholds=[FreeTerm(grid=[1, 2])], amounts=[_FREE]
    )
    with pytest.raises(ValueError):
        losses.design_covers(template, _MSE, scope=DesignScope.JOINT)
