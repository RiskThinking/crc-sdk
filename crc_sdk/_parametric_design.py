"""Design parametric covers for a stated goal on simulated years."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

import crc_framework as cf
import numpy

from ._dataset_schema import ExecutionDiagnostic, ExecutionReport, Stage
from ._errors import ValidationError
from ._parametric_cover import (
    FreeTerm,
    ParametricCover,
    Pricing,
    _finite,
    covers_by_site,
    has_free_terms,
    site_years,
)
from ._parametric_metrics import premium
from ._parametric_payouts import FloatArray, payout_values
from ._parametric_solver import (
    AmountProblem,
    SolverError,
    highs_name,
    solve_linear,
    solve_squares,
)

if TYPE_CHECKING:
    from ._loss_artifact import LossResult, LossRunMetadata

_CHECK = 1e-7


@dataclass(frozen=True, slots=True, init=False)
class Objective:
    """What a design minimises, over equally likely simulated years."""

    class Kind(Enum):
        """Goal of a design."""

        MSE = "mse"
        EXPECTED_UNCOVERED = "expected_uncovered"
        WEIGHTED_CVAR = "weighted_cvar"

    kind: Objective.Kind
    alpha: float | None
    beta: float | None

    def __init__(self) -> None:
        raise TypeError(
            "Use Objective.mse(), .expected_uncovered() or .weighted_cvar()"
        )

    @classmethod
    def _create(
        cls, kind: Objective.Kind, alpha: float | None = None, beta: float | None = None
    ) -> Objective:
        result = object.__new__(cls)
        object.__setattr__(result, "kind", kind)
        object.__setattr__(result, "alpha", alpha)
        object.__setattr__(result, "beta", beta)
        return result

    @classmethod
    def mse(cls) -> Objective:
        """Minimise the mean squared difference between loss and payout."""
        return cls._create(cls.Kind.MSE)

    @classmethod
    def expected_uncovered(cls) -> Objective:
        """Minimise the mean loss above the payout."""
        return cls._create(cls.Kind.EXPECTED_UNCOVERED)

    @classmethod
    def weighted_cvar(cls, *, alpha: float, beta: float) -> Objective:
        """Minimise ``alpha * CVaR_beta(uncovered) + (1 - alpha) * E[uncovered]``."""
        weight, level = _finite(alpha, "alpha"), _finite(beta, "beta")
        if not 0 <= weight <= 1:
            raise ValueError("alpha must be in [0, 1]")
        if not 0 < level < 1:
            raise ValueError("beta must be strictly between zero and one")
        return cls._create(cls.Kind.WEIGHTED_CVAR, weight, level)


@dataclass(frozen=True, slots=True, init=False)
class Budget:
    """The highest annual premium a design may cost."""

    value: float
    relative: bool

    def __init__(self) -> None:
        raise TypeError("Use Budget.ratio(...) or Budget.amount(...)")

    @classmethod
    def _create(cls, value: float, relative: bool) -> Budget:
        number = _finite(value, "value")
        if number <= 0:
            raise ValueError("A budget must be positive")
        result = object.__new__(cls)
        object.__setattr__(result, "value", number)
        object.__setattr__(result, "relative", relative)
        return result

    @classmethod
    def ratio(cls, value: float) -> Budget:
        """Allow a premium up to this multiple of the expected loss."""
        return cls._create(value, True)

    @classmethod
    def amount(cls, value: float) -> Budget:
        """Allow a premium up to this amount in the currency of the run."""
        return cls._create(value, False)


@dataclass(frozen=True, slots=True, init=False, eq=False)
class ParametricDesign:
    """Covers designed on one loss run, with what is known about the optimum.

    Every mapping has the run's asset IDs as keys. ``premium`` is priced on the
    design's years and stays with the cover. ``unidentified`` lists the positions
    of amounts that no simulated year pays: they take the lowest value allowed.
    ``unique`` tells whether other terms on the grid do equally well, and is None
    where that wasn't established.
    """

    covers: Mapping[str, ParametricCover]
    premium: Mapping[str, float]
    objective: Objective
    objective_value: Mapping[str, float]
    unidentified: Mapping[str, tuple[int, ...]]
    unique: Mapping[str, bool | None]
    solver: str
    losses: LossRunMetadata

    def __init__(self) -> None:
        raise TypeError("Use LossResult.design_covers() to obtain a ParametricDesign")


@dataclass(frozen=True, slots=True)
class _SiteDesign:
    cover: ParametricCover
    premium: float
    objective_value: float
    unidentified: tuple[int, ...]
    unique: bool | None


@dataclass(frozen=True, slots=True)
class _Goal:
    objective: Objective
    pricing: Pricing
    budget: Budget | None
    limit: float | None
    max_grid_points: int


def _failure(code: str, message: str, report: ExecutionReport) -> ValidationError:
    diagnostic = ExecutionDiagnostic(
        code, cf.DiagnosticSeverity.ERROR, Stage.EVALUATION, message
    )
    diagnostics = (*report.diagnostics, diagnostic)
    return ValidationError(report=replace(report, valid=False, diagnostics=diagnostics))


def _threshold_grid(cover: ParametricCover, maximum: int) -> list[tuple[float, ...]]:
    choices = [
        cast(tuple[float, ...], term.grid) if isinstance(term, FreeTerm) else (term,)
        for term in cover.thresholds
    ]
    points = math.prod(len(choice) for choice in choices)
    if points > maximum:
        raise ValueError(
            f"The thresholds have {points} grid points, more than max_grid_points "
            f"({maximum}). Use coarser grids or raise the maximum."
        )
    return [
        point
        for point in itertools.product(*choices)
        if all(before < after for before, after in zip(point, point[1:]))
    ]


def _amount_bounds(
    cover: ParametricCover, limit: float | None
) -> tuple[FloatArray, FloatArray]:
    lower = [t.lower if isinstance(t, FreeTerm) else t for t in cover.amounts]
    upper = [
        (math.inf if t.upper is None else t.upper) if isinstance(t, FreeTerm) else t
        for t in cover.amounts
    ]
    highest = math.inf if limit is None else limit
    return numpy.array(lower), numpy.minimum(numpy.array(upper), highest)


def _basis(
    cover: ParametricCover, thresholds: tuple[float, ...], hazard: FloatArray
) -> FloatArray:
    """Give every amount's payout per unit. Payouts are linear in the amounts."""
    count = len(cover.amounts)
    units = numpy.eye(count)
    return numpy.column_stack(
        [
            payout_values(cover.kind, thresholds, tuple(unit.tolist()), hazard)
            for unit in units
        ]
    )


def _lowest(problem: AmountProblem) -> FloatArray:
    """The smallest amounts allowed, which also have the smallest premium."""
    if problem.monotone:
        return numpy.maximum.accumulate(problem.lower)
    return problem.lower


def _complete(amounts: FloatArray, problem: AmountProblem) -> FloatArray:
    """Remove rounding, and give amounts that are never paid their lowest value."""
    amounts = numpy.where(numpy.abs(amounts) < 1e-9, 0.0, amounts)
    amounts = numpy.where(problem.identified, amounts, problem.lower)
    amounts = numpy.clip(amounts, problem.lower, problem.upper)
    return numpy.maximum.accumulate(amounts) if problem.monotone else amounts


def _design_site(
    site: str,
    cover: ParametricCover,
    loss: FloatArray,
    hazard: FloatArray,
    goal: _Goal,
    report: ExecutionReport,
) -> _SiteDesign:
    objective, pricing, budget = goal.objective, goal.pricing, goal.budget
    lower, upper = _amount_bounds(cover, goal.limit)
    squared = objective.kind is Objective.Kind.MSE
    if not squared and budget is None and not numpy.isfinite(upper).all():
        raise _failure(
            "unbounded_cover_design",
            f"Site {site!r}: this objective always gains from a higher payout. State "
            "a budget, a limit, or an upper bound for every free amount.",
            report,
        )
    # Money in units of the largest loss keeps the solver's tolerances meaningful.
    scale = float(loss.max()) or 1.0
    bound = math.inf
    if budget is not None:
        bound = budget.value * (float(loss.mean()) if budget.relative else 1.0)
    loaded = pricing.level is not None and pricing.rate > 0
    problems = (
        (
            thresholds,
            AmountProblem(
                basis=_basis(cover, thresholds, hazard),
                loss=loss / scale,
                lower=lower / scale,
                upper=upper / scale,
                monotone=cover.monotone,
                alpha=None if squared else objective.alpha or 0.0,
                beta=objective.beta or 0.0,
                rate=pricing.rate if loaded else 0.0,
                level=pricing.level or 0.0,
                bound=bound / scale,
            ),
        )
        for thresholds in _threshold_grid(cover, goal.max_grid_points)
    )

    def solve(problem: AmountProblem, last: bool) -> tuple[FloatArray, bool | None]:
        try:
            amounts, unique = (
                solve_squares(problem)
                if squared
                else solve_linear(problem, check_unique=last)
            )
        except SolverError as error:
            raise _failure(
                "cover_design_not_solved", f"Site {site!r}: {error}", report
            ) from error
        amounts = _complete(amounts, problem)
        price = premium(problem.basis @ amounts, pricing)
        if price > problem.bound * (1 + _CHECK) + 1e-9:
            raise _failure(
                "cover_design_not_solved",
                f"Site {site!r}: the solver's amounts exceed the budget.",
                report,
            )
        return amounts, unique

    best: tuple[float, tuple[float, ...], AmountProblem] | None = None
    tied = False
    for thresholds, problem in problems:
        lowest = _lowest(problem)
        if (lowest > problem.upper).any() or premium(
            problem.basis @ lowest, pricing
        ) > problem.bound * (1 + 1e-12):
            continue
        amounts, _ = solve(problem, False)
        value = problem.objective(amounts)
        margin = 1e-9 * max(1.0, value)
        if best is None or value < best[0] - margin:
            best, tied = (value, thresholds, problem), False
        elif value <= best[0] + margin:
            tied = True
    if best is None:
        raise _failure(
            "infeasible_cover_design",
            f"Site {site!r}: no terms satisfy the bounds, the limit and the budget "
            "with thresholds in increasing order.",
            report,
        )
    _, thresholds, problem = best
    amounts, unique = solve(problem, True)
    free = numpy.array([isinstance(term, FreeTerm) for term in cover.amounts])
    # Undoing the scale can move an amount past its bound by a rounding error.
    amounts_paid = numpy.clip(amounts * scale, lower, upper)
    if cover.monotone:
        amounts_paid = numpy.maximum.accumulate(amounts_paid)
    designed = ParametricCover(
        cover.kind,
        thresholds=thresholds,
        amounts=amounts_paid.tolist(),
        monotone=cover.monotone,
    )
    unpaid = numpy.flatnonzero(free & ~problem.identified)
    return _SiteDesign(
        cover=designed,
        premium=premium(designed.payout(hazard), pricing),
        objective_value=problem.objective(amounts) * (scale**2 if squared else scale),
        unidentified=tuple(unpaid.tolist()),
        unique=False if tied else unique,
    )


def design_covers(
    losses: LossResult,
    template: ParametricCover | Mapping[str, ParametricCover],
    objective: Objective,
    *,
    pricing: Pricing | None,
    budget: Budget | None,
    limit: float | None,
    max_grid_points: int,
) -> ParametricDesign:
    components, hazards = site_years(losses)
    if not isinstance(objective, Objective):
        raise TypeError("objective must be an Objective")
    if pricing is None:
        pricing = Pricing.pure()
    elif not isinstance(pricing, Pricing):
        raise TypeError("pricing must be Pricing or None")
    if budget is not None and not isinstance(budget, Budget):
        raise TypeError("budget must be Budget or None")
    if limit is not None and _finite(limit, "limit") <= 0:
        raise ValueError("limit must be positive")
    if type(max_grid_points) is not int or max_grid_points < 1:
        raise ValueError("max_grid_points must be a positive integer")
    templates = covers_by_site("template", template, components)
    if not any(has_free_terms(cover) for cover in templates.values()):
        raise ValueError("The template needs at least one FreeTerm")
    if budget is not None and not budget.relative and len(components) > 1:
        raise ValueError(
            "Budget.amount() needs a single site, because every site is designed "
            "on its own. Use Budget.ratio() for several sites."
        )
    squared = objective.kind is Objective.Kind.MSE
    if squared and budget is not None and pricing.rate > 0:
        raise ValueError(
            "The mean squared error can't be designed under a budget with a "
            "cost-of-capital premium. Use Pricing.pure() or another objective."
        )
    solver = "numpy" if squared else highs_name()
    goal = _Goal(objective, pricing, budget, limit, max_grid_points)
    report = losses.report
    designs = {
        site: _design_site(site, cover, components[site], hazards[site], goal, report)
        for site, cover in templates.items()
    }
    result = object.__new__(ParametricDesign)
    fields: dict[str, Mapping[str, object]] = {
        "covers": {site: design.cover for site, design in designs.items()},
        "premium": {site: design.premium for site, design in designs.items()},
        "objective_value": {s: d.objective_value for s, d in designs.items()},
        "unidentified": {s: d.unidentified for s, d in designs.items()},
        "unique": {site: design.unique for site, design in designs.items()},
    }
    for name, value in fields.items():
        object.__setattr__(result, name, MappingProxyType(value))
    object.__setattr__(result, "objective", objective)
    object.__setattr__(result, "solver", solver)
    object.__setattr__(result, "losses", losses.metadata)
    return result
