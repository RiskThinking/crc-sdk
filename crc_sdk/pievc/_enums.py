"""Closed PIEVC choices as typed enums.

Every enum keeps ``str, Enum`` like the rest of the SDK, so members compare and hash
equal to their values (charter YAML and CSV inputs stay plain strings) while ``str()``
and ``format()`` show the member name; write ``.value`` into text and tables.
"""

from __future__ import annotations

from enum import Enum


class Tier(str, Enum):
    """PIEVC assessment tier."""

    HLSG = "hlsg"
    FULL = "full"
    PORTFOLIO = "portfolio"


class Operator(str, Enum):
    """Comparison of an indicator's annual value with its threshold."""

    GT = ">"
    GE = ">="
    LT = "<"
    LE = "<="


class ElementCategory(str, Enum):
    PHYSICAL = "physical"
    OPERATIONAL = "operational"
    MANAGEMENT = "management"


class BaselineSource(str, Enum):
    """How the hazard source realises the charter baseline period."""

    EARLIEST = "earliest"
    EXACT = "exact"


class ScaleKind(str, Enum):
    """Likelihood x Consequence scale family."""

    PIEVC_0_7 = "pievc_0_7"
    ISO_1_5 = "iso_1_5"


class Composite(str, Enum):
    """How Consequence dimensions combine into one score."""

    MAX = "max"
    WEIGHTED = "weighted"


class HazardSourceKind(str, Enum):
    CRC_OPEN = "crc_open"
    TABLE = "table"


class Gate(str, Enum):
    """PIEVC phase gates, in order."""

    CHARTER = "charter"
    DEFINITION = "definition"
    DATA_SUFFICIENCY = "data_sufficiency"
    RISK_MATRIX = "risk_matrix"
    ENGINEERING = "engineering"
    HANDOVER = "handover"

    @property
    def heading(self) -> str:
        """Deliverable title used in reports, e.g. "Phase 0 — Assessment Charter"."""
        return _GATE_TITLES[self.value]


_GATE_TITLES = {
    "charter": "Phase 0 — Assessment Charter & Work Plan",
    "definition": "Phase 1 — Project Definition & Boundary Memo",
    "data_sufficiency": "Phase 2 — Climate Profile & Data Sufficiency",
    "risk_matrix": "Phase 3 — Risk Assessment Worksheet",
    "engineering": "Phase 4 — Engineering Analysis (load vs capacity)",
    "handover": "Phase 5 — Recommendations, Action Plan & Handover",
}


class GateState(str, Enum):
    SIGNED = "signed"
    STALE = "stale"
    READY = "ready"
    NOT_READY = "not ready"
    NOT_APPLICABLE = "n/a"


class Severity(str, Enum):
    """Data sufficiency finding severity."""

    BLOCKER = "blocker"
    LIMITATION = "limitation"
    INFO = "info"


class Disposition(str, Enum):
    """Decision recorded against a data sufficiency finding."""

    ACQUIRE_DATA = "acquire_data"
    LOG_LIMITATION = "log_limitation"
    ACCEPT = "accept"
    RESOLVED = "resolved"


class Conclusion(str, Enum):
    """Engineering-analysis conclusion on an element's capacity."""

    VULNERABLE = "vulnerable"
    MARGINAL = "marginal"
    ADEQUATE = "adequate"
    UNCERTAIN = "uncertain"


class Treatment(str, Enum):
    """Risk treatment type."""

    DESIGN_CHANGE = "design_change"
    RETROFIT = "retrofit"
    OPERATIONAL = "operational"
    MAINTENANCE = "maintenance"
    MANAGEMENT_POLICY = "management_policy"
    MONITORING = "monitoring"
    FURTHER_STUDY = "further_study"
    ACCEPT = "accept"


class Timing(str, Enum):
    """Action implementation window."""

    IMMEDIATE = "immediate"
    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"


class ActionStatus(str, Enum):
    PROPOSED = "proposed"
    APPROVED = "approved"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    REJECTED = "rejected"


class ProjectFile(str, Enum):
    """Project-relative files the engine reads or writes besides the core inputs."""

    SUFFICIENCY_DECISIONS = "sufficiency_decisions.csv"
    CAPACITIES = "capacities.csv"
    ENGINEERING_REVIEW = "engineering_review.csv"
    ACTIONS = "actions.csv"
    ASSET_OVERRIDES = "asset_overrides.csv"
    GATES = "gates.yaml"
    WORKSHOPS = "workshops.yaml"
    HAZARD_CURVES = "outputs/hazard_curves.parquet"
    ARCHETYPES = "outputs/archetypes.parquet"
    ARCHETYPES_WORKBOOK = "outputs/archetypes.xlsx"
