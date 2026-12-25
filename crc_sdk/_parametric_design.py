"""Design parametric covers for a stated goal on simulated years."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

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


class DesignScope(Enum):
    """Whose loss a design looks at."""

    INDIVIDUAL = "individual"
    JOINT = "joint"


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

    The mappings have the run's asset IDs as keys. In a joint design,
    ``objective_value`` and ``unique`` have the single key None, for the owner's
    total, and ``premium`` has it next to the sites. A site's joint premium is None
    if the price depends on the total's tail. ``premium`` is priced on the
    design's years and stays with the cover. ``unidentified`` lists the positions
    of amounts that no simulated year pays: they take the lowest value allowed.
    ``unique`` tells whether other terms on the grid do equally well, and is None
    where that wasn't established.
    """

    covers: Mapping[str, ParametricCover]
    premium: Mapping[str | None, float | None]
    objective: Objective
    objective_value: Mapping[str | None, float]
    unidentified: Mapping[str, tuple[int, ...]]
    unique: Mapping[str | None, bool | None]
    solver: str
    losses: LossRunMetadata

    def __init__(self) -> None:
        raise TypeError("Use LossResult.design_covers() to obtain a ParametricDesign")


@dataclass(frozen=True, slots=True)
class _Optimum:
    covers: dict[str, ParametricCover]
    premium: float
    objective_value: float
    unidentified: dict[str, tuple[int, ...]]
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


def _complete(amounts: FloatArray, problem: AmountProblem) -> FloatArray:
    """Remove rounding, and give amounts that are never paid their lowest value."""
    amounts = numpy.where(numpy.abs(amounts) < 1e-9, 0.0, amounts)
    amounts = numpy.where(problem.identified, amounts, problem.lower)
    return problem.raised(numpy.clip(amounts, problem.lower, problem.upper))


def _optimise(
    covers: Mapping[str, ParametricCover],
    loss: FloatArray,
    hazards: Mapping[str, FloatArray],
    goal: _Goal,
    report: ExecutionReport,
) -> _Optimum:
    """Find the covers of one or more sites that serve one loss best together."""
    objective, pricing, budget = goal.objective, goal.pricing, goal.budget
    where = f"Site {next(iter(covers))!r}" if len(covers) == 1 else "All sites"
    squared = objective.kind is Objective.Kind.MSE
    terms = [term for cover in covers.values() for term in cover.amounts]
    free = numpy.array([isinstance(term, FreeTerm) for term in terms])
    lower = numpy.array([t.lower if isinstance(t, FreeTerm) else t for t in terms])
    highest = [t.upper if isinstance(t, FreeTerm) else t for t in terms]
    upper = numpy.array([math.inf if value is None else value for value in highest])
    if goal.limit is not None:
        upper = numpy.minimum(upper, goal.limit)
    if not squared and budget is None and not numpy.isfinite(upper).all():
        raise _failure(
            "unbounded_cover_design",
            f"{where}: this objective always gains from a higher payout. State "
            "a budget, a limit, or an upper bound for every free amount.",
            report,
        )
    # Amounts share a group if they belong to one cover and must not decrease.
    starts = [
        position == 0 or not cover.monotone
        for cover in covers.values()
        for position in range(len(cover.amounts))
    ]
    # Money in units of the largest loss keeps the solver's tolerances meaningful.
    scale = float(loss.max()) or 1.0
    bound = math.inf
    if budget is not None:
        bound = budget.value * (float(loss.mean()) if budget.relative else 1.0)
    loaded = pricing.level is not None and pricing.rate > 0
    grids = [_threshold_grid(cover, goal.max_grid_points) for cover in covers.values()]
    problems = (
        (
            thresholds,
            AmountProblem(
                basis=numpy.hstack(
                    [
                        _basis(cover, limits, hazards[site])
                        for (site, cover), limits in zip(
                            covers.items(), thresholds, strict=True
                        )
                    ]
                ),
                loss=loss / scale,
                lower=lower / scale,
                upper=upper / scale,
                group=numpy.cumsum(starts),
                alpha=None if squared else objective.alpha or 0.0,
                beta=objective.beta or 0.0,
                rate=pricing.rate if loaded else 0.0,
                level=pricing.level or 0.0,
                bound=bound / scale,
            ),
        )
        for thresholds in itertools.product(*grids)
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
                "cover_design_not_solved", f"{where}: {error}", report
            ) from error
        amounts = _complete(amounts, problem)
        price = premium(problem.basis @ amounts, pricing)
        if price > problem.bound * (1 + _CHECK) + 1e-9:
            raise _failure(
                "cover_design_not_solved",
                f"{where}: the solver's amounts exceed the budget.",
                report,
            )
        return amounts, unique

    best: tuple[float, tuple[tuple[float, ...], ...], AmountProblem] | None = None
    tied, single = False, all(len(grid) == 1 for grid in grids)
    for thresholds, problem in problems:
        lowest = problem.raised(problem.lower)
        if (lowest > problem.upper).any() or premium(
            problem.basis @ lowest, pricing
        ) > problem.bound * (1 + 1e-12):
            continue
        amounts, unique = solve(problem, single)
        value = problem.objective(amounts)
        margin = 1e-9 * max(1.0, value)
        if best is None or value < best[0] - margin:
            best, tied = (value, thresholds, problem), False
        elif value <= best[0] + margin:
            tied = True
    if best is None:
        raise _failure(
            "infeasible_cover_design",
            f"{where}: no terms satisfy the bounds, the limit and the budget "
            "with thresholds in increasing order.",
            report,
        )
    _, thresholds, problem = best
    if not single:
        amounts, unique = solve(problem, True)
    # Undoing the scale can move an amount past its bound by a rounding error.
    paid = problem.raised(numpy.clip(amounts * scale, lower, upper))
    unpaid = free & ~problem.identified
    ends = numpy.cumsum([len(cover.amounts) for cover in covers.values()])[:-1]
    designed = {
        site: ParametricCover(
            cover.kind,
            thresholds=limits,
            amounts=part.tolist(),
            monotone=cover.monotone,
        )
        for (site, cover), limits, part in zip(
            covers.items(), thresholds, numpy.split(paid, ends), strict=True
        )
    }
    total = sum(cover.payout(hazards[site]) for site, cover in designed.items())
    return _Optimum(
        covers=designed,
        premium=premium(numpy.asarray(total), pricing),
        objective_value=problem.objective(amounts) * (scale**2 if squared else scale),
        unidentified={
            site: tuple(numpy.flatnonzero(part).tolist())
            for site, part in zip(covers, numpy.split(unpaid, ends), strict=True)
        },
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
    scope: DesignScope,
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
    if not isinstance(scope, DesignScope):
        raise TypeError("scope must be a DesignScope")
    if type(max_grid_points) is not int or max_grid_points < 1:
        raise ValueError("max_grid_points must be a positive integer")
    templates = covers_by_site("template", template, components)
    if not any(has_free_terms(cover) for cover in templates.values()):
        raise ValueError("The template needs at least one FreeTerm")
    joint = scope is DesignScope.JOINT
    if joint:
        if any(
            isinstance(term, FreeTerm)
            for cover in templates.values()
            for term in cover.thresholds
        ):
            raise ValueError("A joint design needs stated thresholds at every site")
    elif budget is not None and not budget.relative and len(components) > 1:
        raise ValueError(
            "Budget.amount() needs a single site or DesignScope.JOINT, because "
            "every other site is designed on its own"
        )
    squared = objective.kind is Objective.Kind.MSE
    if squared and budget is not None and pricing.rate > 0:
        raise ValueError(
            "The mean squared error can't be designed under a budget with a "
            "cost-of-capital premium. Use Pricing.pure() or another objective."
        )
    solver = "numpy" if squared else highs_name()
    goal = _Goal(objective, pricing, budget, limit, max_grid_points)
    optima: dict[str | None, _Optimum] = {}
    if joint:
        optima[None] = _optimise(templates, losses.totals, hazards, goal, losses.report)
    else:
        for site, cover in templates.items():
            optima[site] = _optimise(
                {site: cover}, components[site], hazards, goal, losses.report
            )
    covers = {s: c for optimum in optima.values() for s, c in optimum.covers.items()}
    prices: dict[str | None, float | None] = {}
    if joint:
        # A load on the total's tail belongs to no single site.
        for site, cover in covers.items():
            expected = float(cover.payout(hazards[site]).mean())
            prices[site] = None if pricing.rate > 0 else expected
    prices.update({key: optimum.premium for key, optimum in optima.items()})
    result = object.__new__(ParametricDesign)
    fields: dict[str, Mapping[Any, object]] = {
        "covers": covers,
        "premium": prices,
        "objective_value": {k: o.objective_value for k, o in optima.items()},
        "unidentified": {
            s: positions
            for optimum in optima.values()
            for s, positions in optimum.unidentified.items()
        },
        "unique": {key: optimum.unique for key, optimum in optima.items()},
    }
    for name, value in fields.items():
        object.__setattr__(result, name, MappingProxyType(value))
    object.__setattr__(result, "objective", objective)
    object.__setattr__(result, "solver", solver)
    object.__setattr__(result, "losses", losses.metadata)
    return result
