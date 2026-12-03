"""PIEVC (v11 / HLSG / Large Portfolio) climate risk assessment on CRC hazard data.

The engine owns the deterministic chain and the records people sign off; it produces
data (parquet, csv, the workshop xlsx) and gate records, never reports. Presentation --
gate reports, dashboards -- is built on this public API (see ``examples/pievc``).

    Project.load(dir)                    validated inputs + scope checks
    build_profile / write_profile        Step 2b: hazard -> P(indicator) -> Likelihood
    assess_sufficiency                   Step 2b: data sufficiency findings
    build_worksheet / score_worksheet    Step 3: element x indicator, R = L x C, triage
    export_workbook / import_workbook    Step 3: workshop round-trip
    build_archetypes / apply_archetypes  Large Portfolio: score once per archetype
    analyse_engineering                  Step 4: load vs capacity, VR, effective RP
    evaluate_actions                     Step 5: residual risk, priority, risk register
    gate_state / check_gate / sign_gate  phase gates with staleness tracking

Private modules (``_name``) are implementation detail; import from ``crc_sdk.pievc``.
"""

from ._actions import cover_bands, init_actions, residual_matrix
from ._actions import evaluate as evaluate_actions
from ._actions import risks as response_risks
from ._elements import expand_elements, load_library
from ._engineering import analyse as analyse_engineering
from ._engineering import candidate_bands, write_review_template
from ._engineering import candidates as engineering_candidates
from ._engineering import check as check_engineering
from ._enums import (
    ActionStatus,
    BaselineSource,
    Composite,
    Conclusion,
    Disposition,
    ElementCategory,
    Gate,
    GateState,
    HazardSourceKind,
    Operator,
    ProjectFile,
    ScaleKind,
    Severity,
    Tier,
    Timing,
    Treatment,
)
from ._excel import ImportResult
from ._excel import export_xlsx as export_workbook
from ._excel import import_xlsx as import_workbook
from ._gates import Readiness, latest_signoff, log_workshop, signoffs, workshops
from ._gates import applicable as applicable_gates
from ._gates import check as check_gate
from ._gates import sign as sign_gate
from ._gates import state as gate_state
from ._hazard import (
    CachedSource,
    CrcOpenSource,
    HazardSource,
    TableSource,
    Window,
    make_source,
)
from ._indicators import IndicatorResult, indicator_probability, quantile
from ._models import (
    ActionSpec,
    Asset,
    BaselineSpec,
    Charter,
    Element,
    EngineeringSpec,
    HazardSpec,
    Indicator,
    RiskBand,
    ScoringSpec,
    SufficiencySpec,
)
from ._portfolio import apply as apply_archetypes
from ._portfolio import (
    asset_ranking,
    build_archetypes,
    by_class,
    by_hazard,
    load_overrides,
)
from ._profile import build_profile, profile_is_current, profile_meta, write_profile
from ._project import Project, ProjectError, init_project
from ._scales import Level, ScaleFamily, Scoring
from ._sufficiency import Finding, findings_frame, limitations
from ._sufficiency import assess as assess_sufficiency
from ._worksheet import Validation, build_worksheet, summary, validate
from ._worksheet import score as score_worksheet

__all__ = [
    "ActionSpec",
    "ActionStatus",
    "Asset",
    "BaselineSource",
    "BaselineSpec",
    "CachedSource",
    "Charter",
    "Composite",
    "Conclusion",
    "CrcOpenSource",
    "Disposition",
    "Element",
    "ElementCategory",
    "EngineeringSpec",
    "Finding",
    "Gate",
    "GateState",
    "HazardSource",
    "HazardSourceKind",
    "HazardSpec",
    "ImportResult",
    "Indicator",
    "IndicatorResult",
    "Level",
    "Operator",
    "Project",
    "ProjectError",
    "ProjectFile",
    "Readiness",
    "RiskBand",
    "ScaleFamily",
    "ScaleKind",
    "Scoring",
    "ScoringSpec",
    "Severity",
    "SufficiencySpec",
    "TableSource",
    "Tier",
    "Timing",
    "Treatment",
    "Validation",
    "Window",
    "analyse_engineering",
    "applicable_gates",
    "apply_archetypes",
    "assess_sufficiency",
    "asset_ranking",
    "build_archetypes",
    "build_profile",
    "build_worksheet",
    "by_class",
    "by_hazard",
    "candidate_bands",
    "check_engineering",
    "check_gate",
    "cover_bands",
    "engineering_candidates",
    "evaluate_actions",
    "expand_elements",
    "export_workbook",
    "findings_frame",
    "gate_state",
    "import_workbook",
    "indicator_probability",
    "init_actions",
    "init_project",
    "latest_signoff",
    "limitations",
    "load_library",
    "load_overrides",
    "log_workshop",
    "make_source",
    "profile_is_current",
    "profile_meta",
    "quantile",
    "residual_matrix",
    "response_risks",
    "score_worksheet",
    "sign_gate",
    "signoffs",
    "summary",
    "validate",
    "workshops",
    "write_profile",
    "write_review_template",
]
