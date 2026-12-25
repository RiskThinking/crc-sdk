"""Evaluate the parametric payout families on one hazard value per year."""

from __future__ import annotations

from enum import Enum

import numpy
import numpy.typing

FloatArray = numpy.typing.NDArray[numpy.float64]


class PayoutKind(Enum):
    """Shape of a parametric payout over the hazard."""

    LINEAR = "linear"
    STEP = "step"
    PIECEWISE_LINEAR = "piecewise_linear"
    BINARY = "binary"


def check_terms(
    kind: PayoutKind,
    thresholds: tuple[object, ...],
    amounts: tuple[object, ...],
    monotone: bool,
) -> None:
    """Require the number of terms a family needs, and the order of the stated ones."""
    if kind is PayoutKind.LINEAR:
        valid, needs = (
            (len(thresholds), len(amounts)) == (2, 1),
            ("two thresholds (attachment, exhaustion) and one amount (the limit)"),
        )
    elif kind is PayoutKind.BINARY:
        valid, needs = (
            (len(thresholds), len(amounts)) == (1, 1),
            ("one threshold (the trigger) and one amount"),
        )
    else:
        minimum = 1 if kind is PayoutKind.STEP else 2
        valid, needs = (
            len(thresholds) == len(amounts) >= minimum,
            (f"at least {minimum} threshold(s) and one amount per threshold"),
        )
    if not valid:
        raise ValueError(f"A {kind.value} cover needs {needs}")
    limits = [term for term in thresholds if isinstance(term, float)]
    payments = [term for term in amounts if isinstance(term, float)]
    if any(after <= before for before, after in zip(limits, limits[1:])):
        raise ValueError("thresholds must be strictly increasing")
    if any(amount < 0 for amount in payments):
        raise ValueError("amounts must be nonnegative")
    if monotone and any(
        after < before for before, after in zip(payments, payments[1:])
    ):
        raise ValueError(
            "amounts must not decrease as the hazard rises. "
            "Pass monotone=False to state a cover that pays less at a higher hazard."
        )


def payout_values(
    kind: PayoutKind,
    thresholds: tuple[float, ...],
    amounts: tuple[float, ...],
    hazard: FloatArray,
) -> FloatArray:
    """Pay nothing below the first threshold; a threshold belongs to its upper side."""
    if kind is PayoutKind.LINEAR:
        return numpy.asarray(numpy.interp(hazard, thresholds, (0.0, amounts[0])))
    if kind is PayoutKind.PIECEWISE_LINEAR:
        return numpy.where(
            hazard < thresholds[0], 0.0, numpy.interp(hazard, thresholds, amounts)
        )
    steps = numpy.array((0.0, *amounts))
    return numpy.asarray(steps[numpy.searchsorted(thresholds, hazard, side="right")])
