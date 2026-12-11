"""Sign-off gates: readiness checks, sign-off records and staleness.

Gates, in order, and what each signs off:

    charter           the assessment charter
    definition        scope and boundary
    data_sufficiency  climate profile and data sufficiency findings
    risk_matrix       the validated risk worksheet
    engineering       load-vs-capacity analysis    (not part of the HLSG tier)
    handover          final report and action plan

A sign-off records an evidence hash of every file the gate depends on. If any of them
changes afterwards the gate reads ``stale`` -- the matrix is a living asset, and a
re-scored worksheet needs a fresh sign-off. Signing a gate whose readiness checks fail
requires an explicit ``override`` reason, which is recorded.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from dataclasses import dataclass, field
from typing import cast

import pandas as pd
import yaml

from ._actions import ACTIONS_FILE
from ._engineering import CAPACITIES_FILE, CURVES_FILE, REVIEW_FILE
from ._enums import Gate, GateState, ProjectFile, Severity
from ._project import Project, ProjectError
from ._sufficiency import DECISIONS_FILE, assess
from ._worksheet import validate

PROFILE_FILE = "outputs/climate_profile.parquet"
GATES: tuple[Gate, ...] = tuple(Gate)
GATE_TITLES: dict[str, str] = {g.value: g.heading for g in Gate}
GATE_FILES = {
    "charter": ("charter.yaml",),
    "definition": ("charter.yaml", "assets.csv"),
    "data_sufficiency": (
        "charter.yaml",
        "assets.csv",
        "elements.csv",
        "indicators.yaml",
        "exposure_matrix.csv",
        DECISIONS_FILE,
        PROFILE_FILE,
    ),
    "risk_matrix": (
        "charter.yaml",
        "assets.csv",
        "elements.csv",
        "indicators.yaml",
        "exposure_matrix.csv",
        DECISIONS_FILE,
        PROFILE_FILE,
        "outputs/worksheet.parquet",
        ProjectFile.ARCHETYPES.value,
        ProjectFile.ASSET_OVERRIDES.value,
    ),
}
GATE_FILES["engineering"] = GATE_FILES["risk_matrix"] + (
    CAPACITIES_FILE,
    REVIEW_FILE,
    CURVES_FILE,
)
GATE_FILES["handover"] = GATE_FILES["engineering"] + (ACTIONS_FILE,)
GATES_FILE = ProjectFile.GATES.value


@dataclass
class Readiness:
    gate: Gate | str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return not self.errors


def _uses_profile(gate: Gate | str) -> bool:
    return PROFILE_FILE in GATE_FILES[gate]


def evidence(project: Project, gate: Gate | str) -> str:
    """Hash of every file the gate depends on. Gates that rest on the climate
    profile also cover the rest of its generation (metadata and hazard curves)
    and the hazard table it was built from."""
    from ._profile import META_FILE, PROFILE_INPUTS, profile_inputs

    files = GATE_FILES[gate]
    if _uses_profile(gate):
        extra: tuple[str, ...] = (f"outputs/{META_FILE}", CURVES_FILE)
        extra += profile_inputs(project)[len(PROFILE_INPUTS) :]
        files = files + tuple(f for f in extra if f not in files)
    return project.file_hash(files)


def _profile_error(project: Project) -> str | None:
    from ._profile import profile_is_current

    if profile_is_current(project):
        return None
    return (
        "climate profile is missing, incomplete or built from older inputs: "
        "run `pievc profile`"
    )


_SignOff = dict[str, str | list[str]]
_Workshop = dict[str, str | int | list[str]]


def signoffs(project: Project) -> list[dict[str, str | list[str]]]:
    f = project.root / GATES_FILE
    if not f.exists():
        return []
    data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
    return cast(list[_SignOff], data.get("signoffs", []))


def latest_signoff(
    project: Project, gate: Gate | str
) -> dict[str, str | list[str]] | None:
    s = [x for x in signoffs(project) if x["gate"] == gate]
    return s[-1] if s else None


def applicable(project: Project) -> tuple[Gate, ...]:
    """Gates that apply to the project's tier (HLSG has no engineering gate)."""
    return tuple(
        g for g in GATES if not (g == "engineering" and project.charter.tier == "hlsg")
    )


def state(project: Project, gate: Gate | str) -> GateState:
    if gate not in applicable(project):
        return GateState.NOT_APPLICABLE
    s = latest_signoff(project, gate)
    if s is None:
        return GateState.READY if check(project, gate).ready else GateState.NOT_READY
    if s["evidence"] == evidence(project, gate):
        return GateState.SIGNED
    return GateState.STALE


def _prev_signed(project: Project, gate: Gate | str, r: Readiness) -> None:
    gs = applicable(project)
    i = gs.index(gate)
    if i == 0:
        return
    prev = gs[i - 1]
    st = state(project, prev)
    if st != GateState.SIGNED:
        r.errors.append(f"previous gate {prev.value!r} is {st.value}")


def check(project: Project, gate: Gate | str) -> Readiness:
    if gate not in GATES:
        raise ProjectError(f"unknown gate {gate!r}; one of {[g.value for g in GATES]}")
    r = Readiness(gate)
    ch = project.charter
    if gate not in applicable(project):
        r.errors.append(
            f"gate {Gate(gate).value!r} does not apply to tier {ch.tier.value}"
        )
        return r
    if gate == "charter":
        if not ch.owner.strip() or ch.owner == "Asset owner organisation":
            r.errors.append("charter.owner not set")
        named = {
            str(t.get("role") or ""): str(t.get("name") or "").strip() for t in ch.team
        }
        if not any("Lead" in role and name for role, name in named.items()):
            r.errors.append("no named PIEVC Lead / Facilitator in charter.team")
        for role, name in named.items():
            if not name:
                r.warnings.append(f"team role {role!r} has no name")
        if not ch.tier_rationale.strip():
            r.warnings.append("tier_rationale is empty (why this PIEVC tier?)")
        if not ch.mandate.strip():
            r.warnings.append("mandate is empty (funding / regulatory driver)")
        if not ch.scoring.risk_bands:
            r.warnings.append(
                "risk tolerance bands are the scale defaults; confirm with "
                "the asset owner"
            )
    elif gate == "definition":
        _prev_signed(project, gate, r)
        for a in project.assets:
            for fld in ("asset_type", "lifecycle_phase"):
                if not getattr(a, fld):
                    r.errors.append(f"asset {a.asset_id}: {fld} missing")
            if not a.service_life_end:
                r.warnings.append(f"asset {a.asset_id}: service_life_end missing")
        r.warnings += project.scope_warnings()
        if not ch.exclusions:
            r.warnings.append("no exclusions recorded (state what is out of scope)")
    elif gate == "data_sufficiency":
        _prev_signed(project, gate, r)
        err = _profile_error(project)
        if err:
            r.errors.append(err)
            return r
        prof = pd.read_parquet(project.profile_path)
        undecided = []
        for x in assess(project, prof):
            if x.blocking:
                r.errors.append(
                    f"blocker {x.finding_id}: {x.message}"
                    + (f" [{x.disposition.value}]" if x.disposition else "")
                )
            elif x.severity == Severity.LIMITATION and not x.disposition:
                undecided.append(x.finding_id)
        if undecided:
            r.warnings.append(
                f"{len(undecided)} limitations without a disposition will be "
                f"logged as limitations (e.g. {', '.join(undecided[:3])}); "
                "review via `pievc sufficiency --init-decisions`"
            )
    elif gate == "risk_matrix":
        _prev_signed(project, gate, r)
        err = _profile_error(project)
        if err:
            r.errors.append(err)
            return r
        if not project.worksheet_path.exists():
            r.errors.append("no worksheet: run `pievc worksheet`")
            return r
        ws = pd.read_parquet(project.worksheet_path)
        prof = pd.read_parquet(project.profile_path)
        # The saved worksheet must be what `pievc worksheet` would build now:
        # same inventory and exposure, current Likelihoods, and (portfolio)
        # current archetype and override inputs.
        from . import _portfolio as PF

        rebuilt, _, pv, _ = PF.assemble(project, prof, ws)
        r.errors += pv.errors
        drift = worksheet_drift(project, ws, rebuilt)
        if drift:
            r.errors.append(
                "the saved worksheet differs from a rebuild from the current "
                "inventory, exposure matrix, climate profile"
                + (" and portfolio inputs" if ch.tier == "portfolio" else "")
                + f" ({drift}): run `pievc worksheet`"
            )
        v = validate(project, ws)
        r.errors += v.errors
        r.warnings += v.warnings
        n = int((ws.status == "awaiting_consequence").sum())
        if n:
            r.errors.append(f"{n} exposed interactions still awaiting Consequence")
        if not workshops(project):
            r.warnings.append(
                "no workshop session recorded (pievc import --session ...)"
            )
    elif gate in ("engineering", "handover"):
        _prev_signed(project, gate, r)
        err = _profile_error(project)
        if err:
            r.errors.append(err)
            return r
        from . import _actions as A
        from . import _engineering as E
        from ._worksheet import score

        if not project.worksheet_path.exists():
            r.errors.append("no worksheet: run `pievc worksheet`")
            return r
        ws = score(project, pd.read_parquet(project.worksheet_path))
        prof = pd.read_parquet(project.profile_path)
        if "engineering" in applicable(project):
            try:
                eng, notes = E.analyse(project, ws, prof)
            except ProjectError as e:
                r.errors.append(str(e))
                return r
        else:  # HLSG: no engineering analysis feeds the handover
            eng, notes = pd.DataFrame(columns=["row_id", "conclusion"]), []
        if gate == "engineering":
            errs, warns = E.check(project, eng)
            r.errors += errs
            r.warnings += warns + notes
        else:
            if "engineering" in applicable(project) and len(eng):
                open_ = int((eng.conclusion == "").sum())
                if open_:
                    r.warnings.append(
                        f"{open_} engineering candidates have no conclusion; they "
                        "are treated as needing a response"
                    )
            if not (project.root / A.ACTIONS_FILE).exists():
                r.errors.append(f"no {A.ACTIONS_FILE}: run `pievc actions --init`")
                return r
            _, _, v = A.evaluate(project, ws, eng)
            r.errors += v.errors
            r.warnings += v.warnings
            from ._sufficiency import limitations

            lim = limitations(assess(project, prof))
            if len(lim):
                r.warnings.append(
                    f"{len(lim)} data limitations will be carried into the final report"
                )
    return r


def _cell(v: object) -> str:
    if v is None or v is pd.NA or (isinstance(v, float) and v != v):
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def worksheet_drift(
    project: Project, saved: pd.DataFrame, rebuilt: pd.DataFrame
) -> str:
    """Describe how ``saved`` differs from ``rebuilt`` ("" when they agree).

    Every column of the rebuild is compared: the inventory and indicator fields
    (asset, element and indicator names and types), what is derived from the
    exposure matrix and climate profile (probability, Likelihood and its
    sensitivity), the human inputs and the scores computed from them. A saved
    worksheet missing any of these columns does not match.
    """
    cols = [c for c in rebuilt.columns if c != "row_id"]
    parts = []
    absent = [c for c in ["row_id", *cols] if c in rebuilt and c not in saved]
    if absent:
        parts.append(f"missing columns {absent}")
        if "row_id" in absent:
            return "; ".join(parts)
    a, b = saved.set_index("row_id"), rebuilt.set_index("row_id")
    missing, extra = (
        sorted(set(b.index) - set(a.index)),
        sorted(set(a.index) - set(b.index)),
    )
    if missing:
        parts.append(f"{len(missing)} interactions missing, e.g. {missing[0]}")
    if extra:
        parts.append(
            f"{len(extra)} interactions no longer in the inventory, e.g. {extra[0]}"
        )
    common = a.index.intersection(b.index)
    changed = []
    for c in cols:
        if c not in a.columns or c not in b.columns:
            continue
        x = a.loc[common, c].map(_cell)
        y = b.loc[common, c].map(_cell)
        for rid in common[(x != y).to_numpy()]:
            changed.append(f"{rid} {c} {x[rid]!r} -> {y[rid]!r}")
    if changed:
        rows = {c.split(" ", 1)[0] for c in changed}
        parts.append(f"{len(rows)} rows changed, e.g. {changed[0]}")
    return "; ".join(parts)


def sign(
    project: Project,
    gate: Gate | str,
    by: str,
    role: str = "",
    note: str = "",
    override: str = "",
) -> dict[str, str | list[str]]:
    if gate not in applicable(project):
        tier = project.charter.tier.value
        raise ProjectError(f"gate {Gate(gate).value!r} does not apply to tier {tier}")
    # The readiness check runs on the loaded Project and the evidence hashes the
    # files on disk; both must be the same snapshot.
    project.check_snapshot()
    r = check(project, gate)
    if not r.ready and not override.strip():
        raise ProjectError(
            f"gate {Gate(gate).value!r} not ready:\n  "
            + "\n  ".join(r.errors)
            + "\n(use --override 'reason' to sign anyway)"
        )
    entry: _SignOff = {
        "gate": Gate(gate).value,
        "signed_by": by,
        "role": role,
        "date": dt.date.today().isoformat(),
        "note": note,
        "evidence": evidence(project, gate),
    }
    project.check_snapshot()  # nothing changed while the check ran
    if not r.ready:
        entry["override"] = override
        entry["open_errors"] = r.errors
    f = project.root / GATES_FILE
    data = (yaml.safe_load(f.read_text(encoding="utf-8")) or {}) if f.exists() else {}
    data.setdefault("signoffs", []).append(entry)
    f.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    project.record(
        "gate_sign",
        {"gate": gate, "signed_by": by, "override": bool(entry.get("override"))},
    )
    return entry


# --------------------------------------------------------------------------- workshops
WORKSHOPS_FILE = ProjectFile.WORKSHOPS.value


def workshops(project: Project) -> list[dict[str, str | int | list[str]]]:
    f = project.root / WORKSHOPS_FILE
    if not f.exists():
        return []
    return cast(list[_Workshop], yaml.safe_load(f.read_text(encoding="utf-8")) or [])


def log_workshop(
    project: Project, session: str, participants: list[str], file: str, changes: int
) -> None:
    f = project.root / WORKSHOPS_FILE
    data = workshops(project)
    data.append(
        {
            "session": session,
            "date": dt.date.today().isoformat(),
            "participants": participants,
            "workbook": file,
            "changes": changes,
            "workbook_sha": hashlib.sha1(open(file, "rb").read()).hexdigest()[:12],
        }
    )
    f.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
