"""Find optimal payout amounts at fixed thresholds.

The linear goals are linear programmes for HiGHS, from the optional extra. The
squared goal is a quadratic programme in a handful of amounts. HiGHS's own
quadratic solver can cycle on those, so a finite numpy method solves it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy

from ._parametric_metrics import cvar
from ._parametric_payouts import FloatArray

_IndexArray = numpy.typing.NDArray[numpy.signedinteger[Any]]
_TOLERANCE = 1e-9
_PROBE_COST = 1e-5
_MANY_ROWS = 5_000


class SolverError(RuntimeError):
    """The solver ended without an optimum of a problem that has one."""


@dataclass(frozen=True, slots=True)
class AmountProblem:
    """The years of one site or one owner, with money in units of the largest loss.

    A year's payout is its row of ``basis`` times the amounts. Amounts that share
    a number in ``group`` must not decrease. ``alpha`` weighs
    the CVaR beyond ``beta`` of the uncovered loss against its mean; None is the
    squared goal. The premium is priced at ``rate`` and ``level``, up to ``bound``.
    """

    basis: FloatArray
    loss: FloatArray
    lower: FloatArray
    upper: FloatArray
    group: _IndexArray
    alpha: float | None
    beta: float
    rate: float
    level: float
    bound: float

    @property
    def identified(self) -> numpy.typing.NDArray[numpy.bool_]:
        """Mark the amounts that some simulated year pays."""
        return numpy.asarray(self.basis.any(axis=0))

    def raised(self, amounts: FloatArray) -> FloatArray:
        """Raise amounts to the highest one before them in their group."""
        result = amounts.copy()
        for number in numpy.unique(self.group):
            member = self.group == number
            result[member] = numpy.maximum.accumulate(amounts[member])
        return result

    def objective(self, amounts: FloatArray) -> float:
        gap = self.loss - self.basis @ amounts
        if self.alpha is None:
            return float(numpy.square(gap).mean())
        uncovered = numpy.maximum(gap, 0.0)
        value = (1 - self.alpha) * float(uncovered.mean())
        if self.alpha:
            value += self.alpha * cvar(uncovered, self.beta)
        return value


def _steps(group: _IndexArray) -> FloatArray:
    """Give one row per pair of neighbours in a group, positive for an increase."""
    units = numpy.eye(len(group))
    return numpy.asarray((units[1:] - units[:-1])[group[1:] == group[:-1]])


class _Programme:
    """Collect the variables and sparse rows of a linear programme."""

    def __init__(self) -> None:
        self.cost: list[FloatArray] = []
        self.upper: list[FloatArray] = []
        self.lower: list[FloatArray] = []
        self.columns = 0
        self.rows = 0
        self.entries: list[tuple[_IndexArray, _IndexArray, FloatArray]] = []
        self.row_lower: list[FloatArray] = []

    def add_columns(
        self,
        cost: FloatArray,
        lower: FloatArray | None = None,
        upper: FloatArray | None = None,
    ) -> int:
        first, self.columns = self.columns, self.columns + len(cost)
        self.cost.append(cost)
        self.lower.append(numpy.zeros(len(cost)) if lower is None else lower)
        self.upper.append(numpy.full(len(cost), numpy.inf) if upper is None else upper)
        return first

    def add_rows(
        self,
        lower: FloatArray,
        dense: FloatArray,
        identity: int | None = None,
        shared: int | None = None,
    ) -> None:
        """Add ``dense @ first columns [+ own column] [+ shared column] >= lower``."""
        count = len(lower)
        row, column = numpy.nonzero(dense)
        parts = [(row, column, dense[row, column])]
        own, ones = numpy.arange(count), numpy.ones(count)
        if identity is not None:
            parts.append((own, own + identity, ones))
        if shared is not None:
            parts.append((own, numpy.full(count, shared), ones))
        self.entries.extend((r + self.rows, c, v) for r, c, v in parts)
        self.row_lower.append(lower)
        self.rows += count

    def load(self, highspy: Any) -> Any:
        row, column, value = (
            numpy.concatenate(part) for part in zip(*self.entries, strict=True)
        )
        order = numpy.lexsort((column, row))
        model = highspy.HighsLp()
        model.num_col_, model.num_row_ = self.columns, self.rows
        model.col_cost_ = numpy.concatenate(self.cost)
        model.col_lower_ = numpy.concatenate(self.lower)
        model.col_upper_ = numpy.concatenate(self.upper)
        model.row_lower_ = numpy.concatenate(self.row_lower)
        model.row_upper_ = numpy.full(self.rows, highspy.kHighsInf)
        model.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        model.a_matrix_.start_ = numpy.searchsorted(
            row[order], numpy.arange(self.rows + 1)
        )
        model.a_matrix_.index_ = column[order]
        model.a_matrix_.value_ = value[order]
        highs = highspy.Highs()
        highs.setOptionValue("output_flag", False)
        for name in ("primal", "dual"):
            highs.setOptionValue(f"{name}_feasibility_tolerance", 1e-10)
        if highs.passModel(model) == highspy.HighsStatus.kError:
            raise SolverError("HiGHS rejected the linear programme")
        return highs


def _highspy() -> Any:
    try:
        import highspy
    except ImportError as error:
        raise ImportError(
            "Designing covers for this objective requires "
            "`pip install crc-sdk[parametric]`"
        ) from error
    return highspy


def highs_name() -> str:
    return f"HiGHS {_highspy().Highs().version()}"


def _build(problem: AmountProblem) -> _Programme:
    """State the goal, summed over years, and the constraints on the amounts."""
    basis, loss = problem.basis, problem.loss
    years, count = basis.shape
    assert problem.alpha is not None
    programme = _Programme()
    programme.add_columns(numpy.zeros(count), problem.lower, problem.upper)
    # Without a loss there is no uncovered loss, and a year that is never paid
    # adds a constant to the mean.
    if problem.alpha < 1:
        paid = (loss > 0) & basis.any(axis=1)
        uncovered = programme.add_columns(
            numpy.full(int(paid.sum()), 1 - problem.alpha)
        )
        programme.add_rows(loss[paid], basis[paid], uncovered)
    if problem.alpha > 0:
        exposed = loss > 0
        weight = problem.alpha / (1 - problem.beta)
        excess = programme.add_columns(numpy.full(int(exposed.sum()), weight))
        tail = programme.add_columns(numpy.array([problem.alpha * years]))
        programme.add_rows(loss[exposed], basis[exposed], excess, tail)
    steps = _steps(problem.group)
    programme.add_rows(numpy.zeros(len(steps)), steps)
    if numpy.isfinite(problem.bound):
        _add_premium(programme, problem)
    return programme


def _add_premium(programme: _Programme, problem: AmountProblem) -> None:
    basis = problem.basis
    years, count = basis.shape
    row = numpy.zeros(count) - (1 - problem.rate) * basis.mean(axis=0)
    if problem.rate:
        paying, repeats = numpy.unique(
            basis[basis.any(axis=1)], axis=0, return_counts=True
        )
        excess = programme.add_columns(numpy.zeros(len(paying)))
        tail = programme.add_columns(numpy.zeros(1))
        programme.add_rows(numpy.zeros(len(paying)), -paying, excess, tail)
        row = numpy.concatenate((row, numpy.zeros(programme.columns - count)))
        row[excess:tail] = -problem.rate * repeats / (years * (1 - problem.level))
        row[tail] = -problem.rate
    programme.add_rows(numpy.array([-problem.bound]), row[None, :])


def solve_linear(
    problem: AmountProblem, *, check_unique: bool
) -> tuple[FloatArray, bool | None]:
    """Return optimal amounts, and whether they are the only ones if asked.

    Tilting the cost of the amounts slightly both ways moves the solution along
    a set of equally good designs, and leaves a single optimum where it is. The
    first tilt favours low amounts, so its solution is kept among equals.
    """
    highspy = _highspy()
    programme = _build(problem)
    highs = programme.load(highspy)
    if programme.rows > _MANY_ROWS:
        # Faster on many years, and it ends at a vertex as the simplex does.
        highs.setOptionValue("solver", "ipm")
    count = problem.basis.shape[1]

    def optimum() -> FloatArray:
        highs.run()
        status = highs.getModelStatus()
        if status != highspy.HighsModelStatus.kOptimal:
            raise SolverError(f"HiGHS ended with {highs.modelStatusToString(status)}")
        return numpy.array(highs.getSolution().col_value[:count])

    amounts = optimum()
    if not check_unique:
        return amounts, None
    highs.setOptionValue("solver", "simplex")
    identified = numpy.flatnonzero(problem.identified)
    best = problem.objective(amounts)
    unique: bool | None = True
    for sign in (1.0, -1.0):
        for position in identified:
            # Unrelated weights, so no exchange between amounts cancels out.
            tilt = sign * _PROBE_COST * float(numpy.sqrt(position + 2))
            highs.changeColCost(int(position), tilt)
        other = optimum()
        if numpy.abs(other - amounts)[identified].max(initial=0.0) <= 1e-6:
            continue
        if problem.objective(other) <= best + _TOLERANCE * max(1.0, best):
            return other if sign > 0 else amounts, False
        unique = None
    return amounts, unique


def solve_squares(problem: AmountProblem) -> tuple[FloatArray, bool | None]:
    """Return the amounts with the least squared gap, for a pure premium."""
    kept = problem.identified
    basis = problem.basis[:, kept]
    lower, upper = problem.lower, problem.upper.copy()
    # An amount that is never paid still binds its neighbours through its bounds.
    lower = problem.raised(lower)
    amounts = lower.copy()
    for i in numpy.flatnonzero(problem.group[1:] == problem.group[:-1])[::-1]:
        upper[i] = min(upper[i], upper[i + 1])
    if not kept.any():
        return amounts, True
    years, count = basis.shape
    curvature, slope = basis.T @ basis / years, basis.T @ problem.loss / years
    rows, bounds = [numpy.eye(count)], [lower[kept]]
    closed = numpy.isfinite(upper[kept])
    rows.append(-numpy.eye(count)[closed])
    bounds.append(-upper[kept][closed])
    rows.append(_steps(problem.group[kept]))
    bounds.append(numpy.zeros(len(rows[-1])))
    if numpy.isfinite(problem.bound):
        rows.append(-basis.mean(axis=0)[None, :])
        bounds.append(numpy.array([-problem.bound]))
    constraints, limits = numpy.vstack(rows), numpy.concatenate(bounds)
    # A small pull towards the last point makes the curvature definite when
    # amounts are interchangeable. Repeating it removes its effect.
    pull = 1e-9 * float(numpy.trace(curvature))
    point = lower[kept]
    for _ in range(200):
        previous, point = (
            point,
            _least_distance(
                curvature + pull * numpy.eye(count),
                slope + pull * point,
                constraints,
                limits,
            ),
        )
        if numpy.abs(point - previous).max() <= 1e-12:
            break
    amounts[kept] = point
    full_rank = numpy.linalg.matrix_rank(curvature, hermitian=True) == count
    return amounts, True if full_rank else None


def _least_distance(
    curvature: FloatArray, slope: FloatArray, rows: FloatArray, bounds: FloatArray
) -> FloatArray:
    """Minimise ``x' curvature x / 2 - slope' x`` subject to ``rows x >= bounds``.

    A change of variables gives a least-distance problem, whose dual is a
    nonnegative least squares problem (Lawson and Hanson 1974, chapter 23).
    """
    factor = numpy.linalg.cholesky(curvature)
    centre = numpy.linalg.solve(factor, slope)
    turned = numpy.linalg.solve(factor, rows.T)
    offsets = bounds - centre @ turned
    size = numpy.linalg.norm(turned, axis=0)
    matrix = numpy.vstack((turned / size, offsets / size))
    target = numpy.zeros(len(matrix))
    target[-1] = 1.0
    residual = target - matrix @ _nonnegative_least_squares(matrix, target)
    return numpy.linalg.solve(factor.T, centre - residual[:-1] / residual[-1])


def _nonnegative_least_squares(matrix: FloatArray, target: FloatArray) -> FloatArray:
    """Solve ``min |matrix x - target|`` over ``x >= 0`` by Lawson and Hanson."""
    count = matrix.shape[1]
    values, used = numpy.zeros(count), numpy.zeros(count, dtype=bool)
    refused = numpy.zeros(count, dtype=bool)

    def fit() -> FloatArray:
        trial = numpy.zeros(count)
        trial[used] = numpy.linalg.lstsq(matrix[:, used], target, rcond=None)[0]
        return trial

    for _ in range(100 * count):
        gain = matrix.T @ (target - matrix @ values)
        gain[used | refused] = -numpy.inf
        entering = int(gain.argmax())
        if gain[entering] <= 1e-13:
            return values
        used[entering] = True
        trial = fit()
        if trial[entering] <= 0:
            # Rounding made a dependent column look useful.
            used[entering], refused[entering] = False, True
            continue
        refused[:] = False
        while (trial[used] <= 0).any():
            falling = used & (trial <= 0)
            step = (values[falling] / (values[falling] - trial[falling])).min()
            values += step * (trial - values)
            used &= values > 1e-15
            values[~used] = 0.0
            trial = fit()
        values = trial
    raise SolverError("The least squares method did not converge")
