"""Typed records for every PIEVC artefact the pipeline reads or writes.

Human-authored inputs (charter, assets, elements, indicators) are validated here so a
bad input fails at load time with a clear message, not halfway through a hazard pull.
"""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, Field, field_validator, model_validator

from ._enums import (
    BaselineSource,
    Composite,
    ElementCategory,
    HazardSourceKind,
    Operator,
    ScaleKind,
    Tier,
)


# --------------------------------------------------------------------------- charter
class BaselineSpec(BaseModel):
    label: str = "baseline"
    # Period the assessment *intends* as baseline (PIEVC convention, e.g. 1981-2010).
    period: tuple[int, int] = (1981, 2010)
    # How the hazard source realises it. "earliest" = the earliest window the source
    # serves
    # (CRC Open: 2021-2030) -- logged as a proxy limitation in the sufficiency notes.
    source_period: BaselineSource = BaselineSource.EARLIEST


class RiskBand(BaseModel):
    label: str
    min: float
    max: float
    action: str = ""


class ScoringSpec(BaseModel):
    family: ScaleKind = ScaleKind.PIEVC_0_7
    consequence_dimensions: list[str] = [
        "safety",
        "service",
        "financial",
        "environment",
    ]
    composite: Composite = Composite.MAX
    weights: dict[str, float] = Field(default_factory=dict)
    # Optional override of the family's default risk bands (risk tolerance from Phase
    # 0).
    risk_bands: list[RiskBand] | None = None
    # Optional override of the per-dimension Consequence descriptors:
    # {dimension: {score: "descriptor"}}; merged over the family defaults.
    consequence_criteria: dict[str, dict[int, str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _weights(self) -> Self:
        if self.composite == "weighted":
            missing = set(self.consequence_dimensions) - set(self.weights)
            if missing:
                raise ValueError(
                    f"weighted composite needs weights for {sorted(missing)}"
                )
        return self


class HazardSpec(BaseModel):
    source: HazardSourceKind = HazardSourceKind.CRC_OPEN
    table_path: str | None = None  # for source=table (project-relative)
    catalog: str | None = None  # pin a CRC Open release-index
    # Pull once per H3 r5 cell instead of once per asset (assets in the same cell share
    # the cell's hazard). None = on for tier portfolio, off otherwise.
    dedupe_cells: bool | None = None
    # Exceedance-quantile grid sampled from the source's annual distribution.
    quantiles: list[float] = [
        0.01,
        0.05,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        0.95,
        0.98,
        0.99,
        0.995,
        0.998,
        0.999,
    ]

    @model_validator(mode="after")
    def _table(self) -> Self:
        if self.source == "table" and not self.table_path:
            raise ValueError("hazard.source=table requires hazard.table_path")
        if any(not 0 < q < 1 for q in self.quantiles):
            raise ValueError("hazard.quantiles must lie strictly in (0, 1)")
        self.quantiles = sorted(set(self.quantiles))
        return self


class SufficiencySpec(BaseModel):
    """Likelihood sensitivity checks feeding the Data Sufficiency report."""

    # Re-score with the neighbouring source windows (e.g. 2041-50 and 2051-60 around
    # 2050).
    # None = on for tier full/portfolio, off for hlsg.
    temporal_neighbours: bool | None = None
    # Re-score at the 6 neighbouring H3 r5 cells (7x the spatial pulls).
    spatial_ring: bool = False
    # Flag a score as near a band edge if P x (1 +/- margin) changes the Likelihood.
    band_margin: float = Field(default=0.25, ge=0, lt=1)


class EngineeringSpec(BaseModel):
    """Which worksheet rows get load-vs-capacity analysis; how VR is judged."""

    # Triage bands selected for engineering analysis. None = the middle bands
    # (pievc_0_7: Medium; iso_1_5: Medium and High) -- PIEVC's "evaluate further"
    # zone.
    bands: list[str] | None = None
    # Also send rows whose band would rise within the Likelihood sensitivity range.
    include_uncertain: bool = True
    # VR >= marginal_vr (and <= 1) is "marginal"; for interval-scale variables
    # (temperatures) a margin within marginal_delta units of capacity is "marginal".
    marginal_vr: float = Field(default=0.9, gt=0, le=1)
    marginal_delta: float = Field(default=1.0, ge=0)


class ActionSpec(BaseModel):
    """Action prioritisation and which risks must have a response."""

    # Bands whose rows need at least one action (accept / monitor count). None = every
    # band above the lowest. Rows the engineering analysis concluded "adequate" are
    # exempt.
    cover_bands: list[str] | None = None
    # Divisor in the priority score: risk reduction x urgency / cost weight.
    cost_weights: dict[str, float] = {"low": 1.0, "medium": 2.0, "high": 3.0}


class Charter(BaseModel):
    """Assessment scope and method: tier, horizons, scoring, tolerances."""

    name: str
    owner: str = ""
    description: str = ""
    tier: Tier = Tier.HLSG
    scenario: str = "ssp585"
    baseline: BaselineSpec = BaselineSpec()
    horizons: list[int] = [2050, 2080]
    decision_horizon: int | None = None
    scoring: ScoringSpec = ScoringSpec()
    hazard: HazardSpec = HazardSpec()
    sufficiency: SufficiencySpec = SufficiencySpec()
    engineering: EngineeringSpec = EngineeringSpec()
    actions: ActionSpec = ActionSpec()
    team: list[dict[str, str | None]] = Field(default_factory=list)
    # Why this tier, and the planned schedule (gate -> weeks) for the work plan.
    tier_rationale: str = ""
    mandate: str = ""  # funding / regulatory driver (e.g. Climate Lens)
    schedule_weeks: dict[str, float] = Field(default_factory=dict)
    exclusions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _horizons(self) -> Self:
        self.horizons = sorted(set(self.horizons))
        if self.decision_horizon is None:
            self.decision_horizon = self.horizons[0] if self.horizons else None
        elif self.decision_horizon not in self.horizons:
            raise ValueError("decision_horizon must be one of horizons")
        return self

    @property
    def dedupe(self) -> bool:
        d = self.hazard.dedupe_cells
        return (self.tier == "portfolio") if d is None else d

    @property
    def temporal_check(self) -> bool:
        t = self.sufficiency.temporal_neighbours
        return (self.tier != "hlsg") if t is None else t

    def period_labels(self) -> list[str]:
        return [self.baseline.label] + [str(h) for h in self.horizons]


# --------------------------------------------------------------------------- inventory
class Asset(BaseModel):
    asset_id: str
    name: str = ""
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    asset_type: str = ""
    lifecycle_phase: str = ""  # design | retrofit | operations
    year_built: int | None = None
    design_code: str = ""
    service_life_end: int | None = None
    h3_r5: str | None = None
    notes: str = ""


class Element(BaseModel):
    """A discrete physical / operational / management element of an asset."""

    element_id: str
    asset_id: str
    name: str
    category: ElementCategory = ElementCategory.PHYSICAL
    element_type: str  # key into the exposure applicability matrix
    design_threshold: str = (
        ""  # free text; quantitative capacities go in capacities.csv
    )
    failure_modes: str = ""


class Indicator(BaseModel):
    """A measurable hazard indicator, e.g. rx1day > 100 mm."""

    indicator_id: str
    name: str
    parameter: str  # climate parameter: precipitation, temperature, ...
    hazard: str  # climate hazard: extreme_rainfall, extreme_heat, ...
    variable: str  # hazard-source variable id (CRC Open: rx1day, ...)
    operator: Operator
    threshold: float
    units: str
    description: str = ""

    @field_validator("indicator_id")
    @classmethod
    def _id(cls, v: str) -> str:
        if not v.replace("_", "").isalnum():
            raise ValueError(f"indicator_id must be alphanumeric/underscore: {v!r}")
        return v

    @property
    def upper_tail(self) -> bool:
        return self.operator in (Operator.GT, Operator.GE)

    def label(self) -> str:
        return f"{self.variable} {self.operator.value} {self.threshold:g} {self.units}"
