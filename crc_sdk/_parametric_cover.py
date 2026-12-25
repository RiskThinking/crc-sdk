"""Declare parametric covers and how their premium is set."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from typing import cast

import numpy
import numpy.typing

from ._dataset_schema import _array, _dump, _load, _object
from ._parametric_payouts import FloatArray, PayoutKind, check_terms, payout_values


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

    Nothing is paid below the first threshold.
    """

    kind: PayoutKind
    thresholds: tuple[float, ...]
    amounts: tuple[float, ...]
    monotone: bool

    def __init__(
        self,
        kind: PayoutKind,
        *,
        thresholds: Sequence[float],
        amounts: Sequence[float],
        monotone: bool = True,
    ) -> None:
        if not isinstance(kind, PayoutKind):
            raise TypeError("kind must be a PayoutKind")
        if type(monotone) is not bool:
            raise TypeError("monotone must be bool")
        limits, payments = _terms(thresholds, "thresholds"), _terms(amounts, "amounts")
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
        return payout_values(self.kind, self.thresholds, self.amounts, values)

    def to_json(self) -> str:
        """Serialize the constructor's arguments."""
        return _dump(
            {
                "kind": self.kind.value,
                "thresholds": self.thresholds,
                "amounts": self.amounts,
                "monotone": self.monotone,
            }
        )

    @classmethod
    def from_json(cls, text: str) -> ParametricCover:
        """Load a cover with the same checks as its constructor."""
        document = _object(_load(text), {"kind", "thresholds", "amounts", "monotone"})
        return cls(
            PayoutKind(document["kind"]),
            thresholds=cast(list[float], _array(document["thresholds"], "thresholds")),
            amounts=cast(list[float], _array(document["amounts"], "amounts")),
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
