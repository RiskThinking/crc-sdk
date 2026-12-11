"""Scoring scales: annual probability -> Likelihood, Risk = L x C, triage bands.

Two families ship:

* ``pievc_0_7`` -- classic PIEVC probability (P) x severity (S), both 0-7, R in 0-49,
  bands Low < 12 <= Medium <= 36 < High.
* ``iso_1_5``   -- ISO 31000-style 1-5 Likelihood x Consequence, R in 1-25.

The probability bands are the defaults documented in ``docs/scoring.md``; confirm them
against the PIEVC v11 tables for each engagement and override via the charter if needed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ._enums import ScaleKind
from ._models import RiskBand, ScoringSpec


@dataclass(frozen=True)
class Level:
    score: int
    label: str
    p_min: float  # annual probability, inclusive lower bound
    p_max: float  # exclusive upper bound


@dataclass(frozen=True)
class ScaleFamily:
    name: str
    likelihood: tuple[Level, ...]
    consequence: tuple[tuple[int, str], ...]
    risk_bands: tuple[RiskBand, ...]

    @property
    def c_min(self) -> int:
        return self.consequence[0][0]

    @property
    def c_max(self) -> int:
        return self.consequence[-1][0]


PIEVC_0_7 = ScaleFamily(
    name="pievc_0_7",
    likelihood=(
        Level(0, "Negligible / not applicable", 0.0, 0.001),
        Level(1, "Highly unlikely", 0.001, 0.01),
        Level(2, "Remotely possible", 0.01, 0.05),
        Level(3, "Possible", 0.05, 0.10),
        Level(4, "Somewhat likely", 0.10, 0.20),
        Level(5, "Likely", 0.20, 0.40),
        Level(6, "Probable", 0.40, 0.70),
        Level(7, "Highly probable / certain", 0.70, 1.0 + 1e-9),
    ),
    consequence=(
        (0, "No effect"),
        (1, "Measurable"),
        (2, "Minor"),
        (3, "Moderate"),
        (4, "Major"),
        (5, "Serious"),
        (6, "Hazardous"),
        (7, "Extreme / catastrophic"),
    ),
    risk_bands=(
        RiskBand(label="Low", min=0, max=11, action="Monitor; no immediate action"),
        RiskBand(
            label="Medium",
            min=12,
            max=36,
            action="Evaluate: engineering analysis or planned adaptation",
        ),
        RiskBand(label="High", min=37, max=49, action="Immediate risk treatment"),
    ),
)

ISO_1_5 = ScaleFamily(
    name="iso_1_5",
    likelihood=(
        Level(1, "Rare", 0.0, 0.01),
        Level(2, "Unlikely", 0.01, 0.05),
        Level(3, "Possible", 0.05, 0.20),
        Level(4, "Likely", 0.20, 0.50),
        Level(5, "Almost certain", 0.50, 1.0 + 1e-9),
    ),
    consequence=(
        (1, "Insignificant"),
        (2, "Minor"),
        (3, "Moderate"),
        (4, "Major"),
        (5, "Catastrophic"),
    ),
    risk_bands=(
        RiskBand(label="Low", min=1, max=4, action="Monitor"),
        RiskBand(label="Medium", min=5, max=9, action="Evaluate / planned adaptation"),
        RiskBand(label="High", min=10, max=16, action="Risk treatment required"),
        RiskBand(label="Extreme", min=17, max=25, action="Immediate risk treatment"),
    ),
)

FAMILIES = {ScaleKind(f.name): f for f in (PIEVC_0_7, ISO_1_5)}

# Default per-dimension Consequence descriptors (workshop aid). Engagement-specific
# values
# belong in charter.scoring.consequence_criteria, calibrated to the owner's risk
# appetite.
_CRITERIA_7 = {
    "safety": [
        "No injury",
        "First aid",
        "Medical treatment",
        "Lost-time injury",
        "Serious injury",
        "Single fatality / multiple serious injuries",
        "Multiple fatalities",
        "Mass casualty",
    ],
    "service": [
        "No disruption",
        "Brief degradation, no customer impact",
        "Degradation < 1 day",
        "Partial outage 1-3 days",
        "Full outage 1-3 days or partial > 1 week",
        "Full outage up to 2 weeks",
        "Full outage > 2 weeks",
        "Permanent loss of service",
    ],
    "financial": [
        "Negligible",
        "< 0.1% of replacement value",
        "0.1-1%",
        "1-5%",
        "5-15%",
        "15-40%",
        "40-80%",
        "> 80% / total loss",
    ],
    "environment": [
        "No effect",
        "Localised, reversible within days",
        "Localised, reversible within weeks",
        "Reportable release, short-term",
        "Reportable release, medium-term harm",
        "Significant harm, months",
        "Severe harm, years",
        "Irreversible regional harm",
    ],
}
_CRITERIA_5 = {
    "safety": [
        "First aid",
        "Medical treatment",
        "Serious injury",
        "Single fatality",
        "Multiple fatalities",
    ],
    "service": [
        "< 1 day degradation",
        "Partial outage 1-3 days",
        "Full outage 1-3 days",
        "Full outage up to 2 weeks",
        "Full outage > 2 weeks",
    ],
    "financial": ["< 0.1% of replacement value", "0.1-1%", "1-10%", "10-40%", "> 40%"],
    "environment": [
        "Reversible within days",
        "Reversible within weeks",
        "Reportable, medium-term",
        "Significant, years",
        "Irreversible",
    ],
}
DEFAULT_CRITERIA = {
    "pievc_0_7": {d: dict(enumerate(v)) for d, v in _CRITERIA_7.items()},
    "iso_1_5": {d: {i + 1: s for i, s in enumerate(v)} for d, v in _CRITERIA_5.items()},
}


def check_bands(bands: Sequence[RiskBand], risk_range: tuple[int, int]) -> None:
    """Raise ValueError unless ``bands`` are uniquely named, in ascending order
    and contiguous over whole Risk scores, covering ``risk_range``."""
    if not bands:
        raise ValueError("risk_bands is empty")
    labels = [b.label for b in bands]
    dup = sorted({x for x in labels if labels.count(x) > 1})
    if dup:
        raise ValueError(f"risk band labels must be unique; repeated {dup}")
    for b in bands:
        if not (float(b.min).is_integer() and float(b.max).is_integer()):
            raise ValueError(
                f"risk band {b.label!r}: min and max must be whole numbers"
            )
        if b.min > b.max:
            raise ValueError(f"risk band {b.label!r}: min {b.min:g} > max {b.max:g}")
    for a, b in zip(bands, bands[1:]):
        if b.min != a.max + 1:
            raise ValueError(
                f"risk bands {a.label!r} (to {a.max:g}) and {b.label!r} (from "
                f"{b.min:g}) must be contiguous and in ascending order: "
                f"{b.label!r} should start at {a.max + 1:g}"
            )
    lo, hi = risk_range
    if bands[0].min > lo or bands[-1].max < hi:
        raise ValueError(
            f"risk bands cover {bands[0].min:g}-{bands[-1].max:g} but Risk scores "
            f"range {lo}-{hi}"
        )


class Scoring:
    """A charter's scoring configuration resolved against its scale family."""

    def __init__(self, spec: ScoringSpec) -> None:
        self.spec = spec
        self.family = FAMILIES[spec.family]
        self.bands: tuple[RiskBand, ...] = (
            tuple(spec.risk_bands) if spec.risk_bands else self.family.risk_bands
        )
        check_bands(self.bands, self._risk_range())

    def _risk_range(self) -> tuple[int, int]:
        """Lowest and highest Risk score (L x C) the scales can produce."""
        ls = [lv.score for lv in self.family.likelihood]
        return min(ls) * self.family.c_min, max(ls) * self.family.c_max

    # -- likelihood
    def likelihood(self, p: float | None) -> int | None:
        if p is None or (isinstance(p, float) and math.isnan(p)):
            return None
        p = min(max(float(p), 0.0), 1.0)
        for lv in self.family.likelihood:
            if lv.p_min <= p < lv.p_max:
                return lv.score
        return self.family.likelihood[-1].score

    def likelihood_label(self, score: int) -> str:
        return {lv.score: lv.label for lv in self.family.likelihood}[score]

    # -- consequence
    def valid_consequence(self, c: str | float | None) -> bool:
        if c is None:
            return False
        try:
            f = float(c)
        except (TypeError, ValueError):
            return False
        return f.is_integer() and self.family.c_min <= int(f) <= self.family.c_max

    def composite(self, scores: dict[str, float | None]) -> int | None:
        vals = {
            k: v
            for k, v in scores.items()
            if v is not None and not (isinstance(v, float) and math.isnan(v))
        }
        if not vals:
            return None
        if self.spec.composite == "max":
            return int(max(vals.values()))
        w = self.spec.weights
        tot = sum(w[k] for k in vals)
        # half-up rounding, matching Excel ROUND() in the workshop xlsx
        return (
            int(math.floor(sum(w[k] * vals[k] for k in vals) / tot + 0.5))
            if tot
            else None
        )

    # -- risk
    @staticmethod
    def risk(likelihood: int | None, consequence: int | None) -> int | None:
        if likelihood is None or consequence is None:
            return None
        return int(likelihood) * int(consequence)

    def band(self, risk: float | None) -> RiskBand | None:
        if risk is None or (isinstance(risk, float) and math.isnan(risk)):
            return None
        # The first band whose upper bound reaches the score: the same rule as the
        # workbook formula. check_bands() makes the bands contiguous, so this is
        # also the band that contains the score.
        for b in self.bands:
            if risk <= b.max:
                return b
        return self.bands[-1]

    def band_order(self) -> list[str]:
        return [b.label for b in self.bands]

    def criteria(self) -> dict[str, dict[int, str]]:
        """Per-dimension descriptors: charter overrides merged over family defaults.
        Dimensions without defaults or overrides get the generic scale labels."""
        base = DEFAULT_CRITERIA.get(self.family.name, {})
        generic = dict(self.family.consequence)
        out = {}
        for d in self.spec.consequence_dimensions:
            m = dict(generic)
            m.update(base.get(d, {}))
            m.update(
                {
                    int(k): v
                    for k, v in self.spec.consequence_criteria.get(d, {}).items()
                }
            )
            out[d] = m
        return out

    def criteria_rows(self) -> list[dict[str, int | str]]:
        crit = self.criteria()
        return [
            {"score": s, "label": lab, **{d: crit[d].get(s, "") for d in crit}}
            for s, lab in self.family.consequence
        ]

    def table_rows(self) -> Sequence[dict[str, int | str]]:
        """Human-readable scale tables for reports / the xlsx Scales sheet."""
        rows: list[dict[str, int | str]] = [
            {
                "table": "Likelihood",
                "score": lv.score,
                "label": lv.label,
                "criterion": f"{lv.p_min:.1%} <= annual P < {min(lv.p_max, 1):.1%}",
            }
            for lv in self.family.likelihood
        ]
        rows += [
            {"table": "Consequence", "score": s, "label": lab, "criterion": ""}
            for s, lab in self.family.consequence
        ]
        rows += [
            {
                "table": "Risk band",
                "score": f"{b.min:g}-{b.max:g}",
                "label": b.label,
                "criterion": b.action,
            }
            for b in self.bands
        ]
        return rows
