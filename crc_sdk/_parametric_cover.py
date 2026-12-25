"""Declare parametric covers and how their premium is set."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

import numpy
import numpy.typing

from ._dataset_schema import _array, _dump, _load, _object
from ._parametric_payouts import FloatArray, PayoutKind, check_terms, payout_values

if TYPE_CHECKING:
    from ._loss_artifact import LossResult


def _finite(value: object, name: str) -> float:
    if isinstance(value, (bool, numpy.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _terms(values: object, name: str) -> tuple[float, ...]:
    if isinstance(values, str) or not isinstance(values, (Sequence, numpy.ndarray)):
        raise TypeError(f"{name} must be a sequence of numbers")
    # Adding zero turns -0.0 into 0.0, so equal covers have one identity.
    return tuple(_finite(value, name) + 0.0 for value in values)


@dataclass(frozen=True, slots=True, init=False)
class FreeTerm:
    """A term of a cover that ``LossResult.design_covers()`` chooses.

    A free threshold needs a ``grid`` of candidate values. A free amount takes
    ``lower`` and ``upper`` bounds, and an open ``upper`` leaves it to the budget.
    """

    lower: float
    upper: float | None
    grid: tuple[float, ...] | None

    def __init__(
        self,
        *,
        lower: float = 0.0,
        upper: float | None = None,
        grid: Sequence[float] | None = None,
    ) -> None:
        low = _finite(lower, "lower") + 0.0
        high = None if upper is None else _finite(upper, "upper") + 0.0
        values = None if grid is None else _terms(grid, "grid")
        if values is not None:
            if low != 0 or high is not None:
                raise ValueError("A free term takes a grid or bounds, not both")
            if not values or any(b <= a for a, b in zip(values, values[1:])):
                raise ValueError("grid must be nonempty and strictly increasing")
        if low < 0 or (high is not None and high < low):
            raise ValueError("bounds must satisfy 0 <= lower <= upper")
        object.__setattr__(self, "lower", low)
        object.__setattr__(self, "upper", high)
        object.__setattr__(self, "grid", values)


def _cover_terms(
    values: object, name: str, *, grid: bool
) -> tuple[float | FreeTerm, ...]:
    if isinstance(values, str) or not isinstance(values, (Sequence, numpy.ndarray)):
        raise TypeError(f"{name} must be a sequence of numbers or FreeTerm")
    for value in values:
        if isinstance(value, FreeTerm) and (value.grid is not None) is not grid:
            raise ValueError(
                "A free threshold needs a grid, and a free amount takes bounds"
            )
    return tuple(
        value if isinstance(value, FreeTerm) else _finite(value, name) + 0.0
        for value in values
    )


def _term_document(term: float | FreeTerm) -> object:
    if isinstance(term, float):
        return term
    if term.grid is not None:
        return {"grid": term.grid}
    return {"lower": term.lower, "upper": term.upper}


def _term_from_document(value: object) -> float | FreeTerm:
    if not isinstance(value, dict):
        return cast(float, value)
    if "grid" in value:
        grid = _array(_object(value, {"grid"})["grid"], "grid")
        return FreeTerm(grid=cast(list[float], grid))
    bounds = _object(value, {"lower", "upper"})
    return FreeTerm(
        lower=cast(float, bounds["lower"]), upper=cast(float | None, bounds["upper"])
    )


@dataclass(frozen=True, slots=True, init=False)
class ParametricCover:
    """A payout that depends only on the hazard at one site in one year.

    Thresholds are in the hazard's unit and rise with severity. Amounts are in
    the currency of the loss run. The families read them as follows:

    - ``LINEAR``: thresholds (attachment, exhaustion) and one amount, the limit.
      The payout rises linearly from zero at the attachment to the limit.
    - ``STEP``: one amount per threshold, paid from that threshold up to the next.
    - ``PIECEWISE_LINEAR``: one amount per threshold, interpolated linearly
      between thresholds and constant above the last.
    - ``BINARY``: one threshold and one amount, paid in full from the threshold.

    Nothing is paid below the first threshold. A term may be a ``FreeTerm``, which
    makes the cover a template for ``LossResult.design_covers()``.
    """

    kind: PayoutKind
    thresholds: tuple[float | FreeTerm, ...]
    amounts: tuple[float | FreeTerm, ...]
    monotone: bool

    def __init__(
        self,
        kind: PayoutKind,
        *,
        thresholds: Sequence[float | FreeTerm],
        amounts: Sequence[float | FreeTerm],
        monotone: bool = True,
    ) -> None:
        if not isinstance(kind, PayoutKind):
            raise TypeError("kind must be a PayoutKind")
        if type(monotone) is not bool:
            raise TypeError("monotone must be bool")
        limits = _cover_terms(thresholds, "thresholds", grid=True)
        payments = _cover_terms(amounts, "amounts", grid=False)
        check_terms(kind, limits, payments, monotone)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "thresholds", limits)
        object.__setattr__(self, "amounts", payments)
        object.__setattr__(self, "monotone", monotone)

    @property
    def id(self) -> str:
        """Identify the cover by the digest of its terms."""
        return "sha256:" + hashlib.sha256(self.to_json().encode()).hexdigest()

    def payout(
        self, hazard: numpy.typing.NDArray[numpy.float64]
    ) -> numpy.typing.NDArray[numpy.float64]:
        """Return the payout for each hazard value, in the shape of the input."""
        values: FloatArray = numpy.asarray(hazard, dtype=numpy.float64)
        if not numpy.isfinite(values).all():
            raise ValueError("hazard values must be finite")
        if has_free_terms(self):
            raise ValueError("A cover with free terms has no payout until designed")
        thresholds = cast(tuple[float, ...], self.thresholds)
        amounts = cast(tuple[float, ...], self.amounts)
        return payout_values(self.kind, thresholds, amounts, values)

    def to_json(self) -> str:
        """Serialize the constructor's arguments."""
        return _dump(
            {
                "kind": self.kind.value,
                "thresholds": [_term_document(term) for term in self.thresholds],
                "amounts": [_term_document(term) for term in self.amounts],
                "monotone": self.monotone,
            }
        )

    @classmethod
    def from_json(cls, text: str) -> ParametricCover:
        """Load a cover with the same checks as its constructor."""
        document = _object(_load(text), {"kind", "thresholds", "amounts", "monotone"})
        return cls(
            PayoutKind(document["kind"]),
            thresholds=[
                _term_from_document(term)
                for term in _array(document["thresholds"], "thresholds")
            ],
            amounts=[
                _term_from_document(term)
                for term in _array(document["amounts"], "amounts")
            ],
            monotone=cast(bool, document["monotone"]),
        )


@dataclass(frozen=True, slots=True, init=False)
class Pricing:
    """How a cover's annual premium follows from its simulated payouts."""

    rate: float
    level: float | None

    def __init__(self) -> None:
        raise TypeError("Use Pricing.pure() or Pricing.cost_of_capital(...)")

    @classmethod
    def _create(cls, rate: float, level: float | None) -> Pricing:
        result = object.__new__(cls)
        object.__setattr__(result, "rate", rate)
        object.__setattr__(result, "level", level)
        return result

    @classmethod
    def pure(cls) -> Pricing:
        """Charge the expected annual payout, without a load."""
        return cls._create(0.0, None)

    @classmethod
    def cost_of_capital(cls, *, rate: float, level: float) -> Pricing:
        """Charge ``(1 - rate) * E[payout] + rate * CVaR_level(payout)``.

        The insurer holds the payout's CVaR at ``level`` and earns ``rate`` on
        the part above the expected payout.
        """
        cost, tail = _finite(rate, "rate"), _finite(level, "level")
        if not 0 <= cost <= 1:
            raise ValueError("rate must be in [0, 1]")
        if not 0 < tail < 1:
            raise ValueError("level must be strictly between zero and one")
        return cls._create(cost, tail)


def has_free_terms(cover: ParametricCover) -> bool:
    return any(isinstance(term, FreeTerm) for term in cover.thresholds + cover.amounts)


def covers_by_site(
    label: str,
    value: ParametricCover | Mapping[str, ParametricCover],
    sites: Mapping[str, FloatArray],
) -> Mapping[str, ParametricCover]:
    """Give every site of the run its cover."""
    if isinstance(value, ParametricCover):
        return MappingProxyType(dict.fromkeys(sites, value))
    if not isinstance(value, Mapping) or any(
        not isinstance(cover, ParametricCover) for cover in value.values()
    ):
        raise TypeError(f"{label} must be a ParametricCover or map asset IDs to them")
    missing = [site for site in sites if site not in value]
    unknown = [site for site in value if site not in sites]
    if missing or unknown:
        raise ValueError(
            f"{label} must name every asset ID of the run as a string: "
            f"missing={missing}, unknown={unknown}"
        )
    return MappingProxyType({site: value[site] for site in sites})


def site_years(
    losses: LossResult,
) -> tuple[Mapping[str, FloatArray], Mapping[str, FloatArray]]:
    """Return each site's loss and hazard per simulated year."""
    if losses.components is None or losses.hazard_values is None:
        raise ValueError(
            "Covers need the loss and the hazard of every site and year. Read a "
            "single-peril LossRun with include_components=True and "
            "include_ranks=True. A saved artifact doesn't hold hazard values."
        )
    return losses.components, losses.hazard_values
