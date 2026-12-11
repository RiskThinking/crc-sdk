"""Data sufficiency check: findings, human dispositions, limitations register.

Each finding has a deterministic id so a human disposition recorded in
``sufficiency_decisions.csv`` (finding_id, disposition, owner, note) survives re-runs.

Severity:
    blocker     scoring cannot proceed credibly (no data, wrong units, no elements)
    limitation  scoring proceeds but the caveat is logged in the limitations register
    info        context for reviewers

Dispositions:
    acquire_data    supplemental data will be sourced (a blocker stays blocking)
    log_limitation  proceed; carried to the limitations register
    accept          proceed; reviewed and judged immaterial
    resolved        the underlying issue has been fixed
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import cast

import pandas as pd

from ._enums import Disposition, ProjectFile, Severity
from ._project import Project
from ._variables import canonical_threshold, info

SEVERITIES = tuple(x.value for x in Severity)
DISPOSITIONS = tuple(x.value for x in Disposition)
DECISIONS_FILE = ProjectFile.SUFFICIENCY_DECISIONS.value


@dataclass
class Finding:
    finding_id: str
    category: str
    severity: Severity
    scope: str
    message: str
    recommendation: str = ""
    disposition: Disposition | None = None
    owner: str = ""
    note: str = ""

    @property
    def blocking(self) -> bool:
        return self.severity == Severity.BLOCKER and self.disposition not in (
            Disposition.LOG_LIMITATION,
            Disposition.ACCEPT,
            Disposition.RESOLVED,
        )


def _f(cat: str, sev: str, scope: str, msg: str, rec: str = "") -> Finding:
    return Finding(f"{cat}:{scope}", cat, Severity(sev), scope, msg, rec)


def assess(project: Project, profile: pd.DataFrame) -> list[Finding]:
    ch = project.charter
    full = ch.tier != "hlsg"
    out: list[Finding] = []

    # --- inventory completeness
    with_el = {e.asset_id for e in project.elements}
    for a in project.assets:
        if a.asset_id not in with_el:
            out.append(
                _f(
                    "elements",
                    "blocker",
                    a.asset_id,
                    f"asset {a.asset_id} has no elements",
                    "run `pievc elements` or add rows to elements.csv",
                )
            )
    missing_dt: dict[str, list[str]] = {}
    capf = project.root / "capacities.csv"  # quantitative capacities count too
    with_cap = (
        set(map(tuple, pd.read_csv(capf, dtype=str)[["asset_id", "element_id"]].values))
        if capf.exists()
        else set()
    )
    for e in project.elements:
        if (
            e.category == "physical"
            and not str(e.design_threshold).strip()
            and (e.asset_id, e.element_id) not in with_cap
        ):
            missing_dt.setdefault(e.asset_id, []).append(e.element_id)
    for aid, els in missing_dt.items():
        out.append(
            _f(
                "design_threshold",
                "limitation" if full else "info",
                aid,
                f"{len(els)} physical elements without a recorded design threshold: "
                f"{', '.join(els)}",
                "record design criteria in elements.csv, or capacities in "
                "capacities.csv (needed for the load-vs-capacity analysis)",
            )
        )

    # --- indicator definition
    for ind in project.indicators:
        vi = info(ind.variable)
        if vi.units and ind.units != vi.units:
            try:
                t = canonical_threshold(ind.variable, ind.threshold, ind.units)
                out.append(
                    _f(
                        "units",
                        "info",
                        ind.indicator_id,
                        f"threshold {ind.threshold:g} {ind.units} scored as "
                        f"{t:g} {vi.units}",
                        "none: converted automatically",
                    )
                )
            except ValueError as err:
                out.append(
                    _f(
                        "units",
                        "blocker",
                        ind.indicator_id,
                        f"threshold given in {ind.units!r} but {ind.variable} is "
                        f"scored in {vi.units!r} ({err})",
                        "state the threshold in compatible units",
                    )
                )
        if not vi.units:
            out.append(
                _f(
                    "units",
                    "limitation",
                    ind.indicator_id,
                    f"variable {ind.variable!r} not in the unit registry; values used "
                    "as served",
                    "confirm source units",
                )
            )
    mx = project.exposure_matrix
    hazards_with_ind = {i.hazard for i in project.indicators}
    for hz in mx.columns:
        if hz not in hazards_with_ind:
            out.append(
                _f(
                    "hazard_coverage",
                    "info",
                    hz,
                    f"hazard {hz!r} is in the exposure matrix but has no indicator",
                    "add an indicator or record why it is out of scope",
                )
            )
    el_types = {e.element_type for e in project.elements}
    for ind in project.indicators:
        if el_types and not mx.loc[sorted(el_types), ind.hazard].any():
            out.append(
                _f(
                    "prescreen",
                    "info",
                    ind.indicator_id,
                    f"no element is exposed to {ind.hazard} in the pre-screen",
                )
            )

    if profile is None or profile.empty:
        out.append(
            _f(
                "profile",
                "blocker",
                "project",
                "no climate profile",
                "run `pievc profile`",
            )
        )
        return _apply_decisions(project, out)

    # --- hazard data coverage
    miss = profile[profile.likelihood.isna()]
    for key, g in miss.groupby(["asset_id", "indicator_id"]):
        m_aid, m_iid = cast(tuple[str, str], key)
        out.append(
            _f(
                "coverage",
                "blocker",
                f"{m_aid}/{m_iid}",
                f"no Likelihood for periods {sorted(g.period)} "
                f"({'; '.join(sorted(set(g['flags'])))})",
                "acquire supplemental data or log as a limitation",
            )
        )
    flags = profile["flags"].fillna("")
    if flags.str.contains("baseline proxy").any():
        w = profile.loc[flags.str.contains("baseline proxy"), "window"].iloc[0]
        b0, b1 = ch.baseline.period
        out.append(
            _f(
                "baseline",
                "limitation",
                "project",
                f"no {b0}-{b1} baseline in the source; {w} projection window used "
                "as a near-present proxy",
                "supply an observed baseline via a table hazard source if needed",
            )
        )
    for period in sorted(
        set(profile.loc[flags.str.contains("beyond latest window"), "period"])
    ):
        out.append(
            _f(
                "horizon",
                "limitation",
                period,
                f"horizon {period} lies beyond the latest source window",
            )
        )
    for period in sorted(
        set(profile.loc[flags.str.contains("nearest window"), "period"])
    ):
        out.append(
            _f(
                "horizon",
                "info",
                period,
                f"horizon {period} is >5 y from the nearest source window midpoint",
            )
        )
    if ch.hazard.source == "crc_open":
        out.append(
            _f(
                "model_spread",
                "limitation",
                "project",
                "CRC Open serves one bias-corrected distribution per cell; inter-model "
                "spread is not represented in Likelihood scores",
                "treat scores near band edges as uncertain; see sensitivity",
            )
        )

    # --- likelihood robustness
    extrapolated = profile[flags.str.contains("extrapolated")]
    for x_iid, g in extrapolated.groupby("indicator_id"):
        out.append(
            _f(
                "extrapolation",
                "info",
                str(x_iid),
                f"{len(g)} probabilities extrapolated beyond the sampled 0.1-99.9% "
                "quantile range (very rare or near-certain events)",
            )
        )
    sens = profile["sensitivity"].fillna("")
    for skey, g in profile[sens != ""].groupby(["indicator_id", "period"]):
        s_iid, s_period = cast(tuple[str, str], skey)
        kinds = sorted({k for s in g["sensitivity"] for k in s.split(";") if k})
        data_driven = [k for k in kinds if k in ("time", "space")]
        rng = f"L{int(g.likelihood_lo.min())}-L{int(g.likelihood_hi.max())}"
        out.append(
            _f(
                "likelihood_sensitivity",
                "limitation" if data_driven else "info",
                f"{s_iid}@{s_period}",
                f"{len(g)} asset(s): Likelihood moves within {rng} under "
                f"{'/'.join(kinds)} perturbation",
                "workshop to confirm the score; consider engineering analysis if "
                "Medium risk",
            )
        )
    sup = profile.dropna(subset=["likelihood"])
    cells: dict[str, str | None] = {a.asset_id: a.h3_r5 for a in project.assets}
    off = sorted(
        {
            str(a_id)
            for a_id, support in zip(sup["asset_id"], sup["support_id"])
            if str(support).startswith("h3:")
            and str(support)[3:] != cells.get(str(a_id))
        }
    )
    for aid in off:
        out.append(
            _f(
                "support_cell",
                "info",
                aid,
                f"hazard served from a cell other than the asset's H3 r5 cell "
                f"{cells[aid]}",
            )
        )
    return _apply_decisions(project, out)


def _apply_decisions(project: Project, findings: list[Finding]) -> list[Finding]:
    f = project.root / DECISIONS_FILE
    if not f.exists():
        return findings
    dec = pd.read_csv(f, dtype=str).fillna("")
    bad = sorted(set(dec.disposition) - set(DISPOSITIONS) - {""})
    if bad:
        from ._project import ProjectError

        raise ProjectError(
            f"{DECISIONS_FILE}: unknown dispositions {bad}; use one of {DISPOSITIONS}"
        )
    by_id: dict[str, dict[str, str]] = {
        str(r["finding_id"]): {str(k): str(v) for k, v in r.items()}
        for r in dec.to_dict("records")
    }
    for x in findings:
        d = by_id.get(x.finding_id)
        if d:
            x.disposition = Disposition(d["disposition"]) if d["disposition"] else None
            x.owner, x.note = d.get("owner", ""), d.get("note", "")
    return findings


def findings_frame(findings: list[Finding]) -> pd.DataFrame:
    order = {s: i for i, s in enumerate(SEVERITIES)}
    rows = []
    for x in findings:
        row = asdict(x)
        row["severity"] = x.severity.value
        row["disposition"] = x.disposition.value if x.disposition else ""
        rows.append(row)
    df = pd.DataFrame(rows, columns=list(Finding.__dataclass_fields__))
    if df.empty:
        return df
    return df.sort_values(
        ["severity", "category", "scope"],
        key=lambda c: c.map(order) if c.name == "severity" else c,
    ).reset_index(drop=True)


def limitations(findings: list[Finding]) -> pd.DataFrame:
    """Limitations register: limitations + blockers accepted as limitations."""
    keep = [
        x
        for x in findings
        if (
            x.severity == Severity.LIMITATION
            and x.disposition not in (Disposition.RESOLVED, Disposition.ACCEPT)
        )
        or (
            x.severity == Severity.BLOCKER
            and x.disposition == Disposition.LOG_LIMITATION
        )
    ]
    return findings_frame(keep)


def write_decisions_template(project: Project, findings: list[Finding]) -> int:
    """Append undecided blocker/limitation findings to the decisions file."""
    f = project.root / DECISIONS_FILE
    cur = (
        pd.read_csv(f, dtype=str).fillna("")
        if f.exists()
        else pd.DataFrame(
            columns=[
                "finding_id",
                "severity",
                "message",
                "disposition",
                "owner",
                "note",
            ]
        )
    )
    new = [
        {
            "finding_id": x.finding_id,
            "severity": x.severity.value,
            "message": x.message,
            "disposition": "",
            "owner": "",
            "note": "",
        }
        for x in findings
        if x.severity != Severity.INFO and x.finding_id not in set(cur.finding_id)
    ]
    if new:
        pd.concat([cur, pd.DataFrame(new)], ignore_index=True).to_csv(f, index=False)
    return len(new)
