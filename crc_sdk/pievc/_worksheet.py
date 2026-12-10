"""Step 3: the PIEVC Risk Assessment Worksheet.

One row per interaction (asset element x hazard indicator). Columns split into:

* computed  -- identifiers, Exposure default from the applicability matrix,
               Likelihood and probability per period (from the climate profile),
               composite Consequence, Risk per period, triage band;
* human     -- Exposure override + note, Consequence per dimension, rationale, workshop
               notes. These are the only columns a workshop may change, and they survive
               every rebuild (the matrix is a living asset).

Validation enforces the PIEVC QA guardrail: no Consequence score without a rationale.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import cast

import numpy as np
import pandas as pd

from ._project import Project
from ._scales import Scoring

HUMAN_BASE = ["exposure", "exposure_note", "rationale", "workshop_notes"]


def human_columns(project: Project) -> list[str]:
    return (
        ["exposure", "exposure_note"]
        + [f"C_{d}" for d in project.charter.scoring.consequence_dimensions]
        + ["rationale", "workshop_notes"]
    )


def row_id(asset_id: str, element_id: str, indicator_id: str) -> str:
    return f"{asset_id}|{element_id}|{indicator_id}"


@dataclass
class Validation:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _blank(v: object) -> bool:
    return (
        v is None
        or (isinstance(v, float) and np.isnan(v))
        or (isinstance(v, str) and not v.strip())
        or v is pd.NA
    )


def build_worksheet(
    project: Project, profile: pd.DataFrame, previous: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Build the matrix; carry human inputs over from `previous` by row_id."""
    ch = project.charter
    scoring = Scoring(ch.scoring)
    periods = ch.period_labels()
    dims = ch.scoring.consequence_dimensions
    assets = {a.asset_id: a for a in project.assets}

    prof: dict[tuple[str, str, str], dict[Hashable, object]] = {
        (str(rec["asset_id"]), str(rec["indicator_id"]), str(rec["period"])): rec
        for rec in profile.to_dict("records")
    }
    rows: list[dict[str, object]] = []
    for e in project.elements:
        a = assets[e.asset_id]
        for ind in project.indicators:
            exp_default = bool(project.exposure_matrix.loc[e.element_type, ind.hazard])
            r: dict[str, object] = {
                "row_id": row_id(a.asset_id, e.element_id, ind.indicator_id),
                "asset_id": a.asset_id,
                "asset_name": a.name,
                "element_id": e.element_id,
                "element_name": e.name,
                "element_category": e.category.value,
                "element_type": e.element_type,
                "indicator_id": ind.indicator_id,
                "indicator": ind.label(),
                "hazard": ind.hazard,
                "exposure_default": "Y" if exp_default else "N",
                "exposure": "Y" if exp_default else "N",
                "exposure_note": "",
            }
            sens = []
            for p in periods:
                key = (a.asset_id, ind.indicator_id, p)
                rec = prof.get(key)
                if rec is not None:
                    r[f"P_{p}"] = float(cast(float, rec["p_annual"]))
                    r[f"L_{p}"] = rec["likelihood"]
                    lo, hi = (
                        rec.get("likelihood_lo", pd.NA),
                        rec.get("likelihood_hi", pd.NA),
                    )
                    if not _blank(lo) and not _blank(hi) and lo != hi:
                        lo_i, hi_i = int(cast(int, lo)), int(cast(int, hi))
                        sens.append(f"{p}: L{lo_i}-{hi_i} ({rec['sensitivity']})")
                else:
                    r[f"P_{p}"], r[f"L_{p}"] = np.nan, pd.NA
            r["L_sensitivity"] = "; ".join(sens)
            for d in dims:
                r[f"C_{d}"] = pd.NA
            r["rationale"] = ""
            r["workshop_notes"] = ""
            rows.append(r)
    ws = pd.DataFrame(rows)
    notes: list[str] = []

    if previous is not None and len(previous):
        hcols = [c for c in human_columns(project) if c in previous.columns]
        prev = previous.set_index("row_id")[hcols]
        ws = ws.set_index("row_id")
        keep = ws.index.isin(prev.index)
        for c in hcols:
            carried = prev[c].reindex(ws.index)
            ws[c] = carried.where(keep, ws[c].astype(object))
        # Exposure is carried only where the workshop overrode the pre-screen;
        # otherwise it follows the current exposure matrix.
        if "exposure_default" in previous.columns and "exposure" in hcols:
            old = previous.set_index("row_id")
            overridden = (
                old["exposure"].astype(str).str.strip().str.upper()
                != old["exposure_default"].astype(str)
            ).reindex(ws.index, fill_value=False)
            ws["exposure"] = ws["exposure"].where(
                overridden.astype(bool), ws["exposure_default"]
            )
        ws = ws.reset_index()
        orphan = sorted(set(prev.index) - set(ws.row_id))
        scored_orphans = [
            o
            for o in orphan
            if any(
                not _blank(prev.loc[o, f"C_{d}"])
                for d in dims
                if f"C_{d}" in prev.columns
            )
        ]
        if scored_orphans:
            notes.append(
                f"{len(scored_orphans)} previously scored rows no longer in the "
                f"inventory (dropped): {scored_orphans[:10]}"
            )
        notes.append(f"carried human inputs for {int(keep.sum())} rows")
    return score(project, ws, scoring), notes


def score(
    project: Project, ws: pd.DataFrame, scoring: Scoring | None = None
) -> pd.DataFrame:
    """(Re)compute composite C, Risk per period, bands and triage from inputs."""
    ch = project.charter
    scoring = scoring or Scoring(ch.scoring)
    dims = ch.scoring.consequence_dimensions
    periods = ch.period_labels()
    order = {b: i for i, b in enumerate(scoring.band_order())}
    ws = ws.copy()
    for d in dims:
        ws[f"C_{d}"] = pd.to_numeric(ws[f"C_{d}"], errors="coerce").astype("Int64")
    for p in periods:
        ws[f"L_{p}"] = pd.to_numeric(ws[f"L_{p}"], errors="coerce").astype("Int64")

    comp, triage, tri_p, status = [], [], [], []
    risk: dict[str, list[int | None]] = {p: [] for p in periods}
    band: dict[str, list[str | None]] = {p: [] for p in periods}
    for r in ws.to_dict("records"):
        exposed = str(r["exposure"]).upper() == "Y"
        c = (
            scoring.composite(
                {d: (None if pd.isna(r[f"C_{d}"]) else int(r[f"C_{d}"])) for d in dims}
            )
            if exposed
            else None
        )
        comp.append(c)
        worst, worst_p = None, None
        for p in periods:
            L = None if pd.isna(r[f"L_{p}"]) else int(r[f"L_{p}"])
            R = scoring.risk(L, c) if exposed else None
            b = scoring.band(R)
            risk[p].append(R)
            band[p].append(b.label if b else None)
            if b and (worst is None or order[b.label] > order[worst]):
                worst, worst_p = b.label, p
        triage.append(worst)
        tri_p.append(worst_p)
        status.append(
            "screened_out"
            if not exposed
            else ("scored" if c is not None else "awaiting_consequence")
        )
    ws["C"] = pd.array(comp, dtype="Int64")
    for p in periods:
        ws[f"R_{p}"] = pd.array(risk[p], dtype="Int64")
        ws[f"band_{p}"] = band[p]
    ws["triage"] = triage
    ws["triage_period"] = tri_p
    ws["status"] = status
    return ws[column_order(project, ws)]


def column_order(project: Project, ws: pd.DataFrame) -> list[str]:
    periods = project.charter.period_labels()
    dims = project.charter.scoring.consequence_dimensions
    cols = [
        "row_id",
        "asset_id",
        "asset_name",
        "element_id",
        "element_name",
        "element_category",
        "element_type",
        "indicator_id",
        "indicator",
        "hazard",
        "exposure_default",
        "exposure",
        "exposure_note",
    ]
    cols += (
        [f"P_{p}" for p in periods] + [f"L_{p}" for p in periods] + ["L_sensitivity"]
    )
    cols += [f"C_{d}" for d in dims] + ["C", "rationale"]
    cols += [f"R_{p}" for p in periods] + [f"band_{p}" for p in periods]
    cols += ["triage", "triage_period", "status", "workshop_notes"]
    return [c for c in cols if c in ws.columns]


def validate(project: Project, ws: pd.DataFrame) -> Validation:
    scoring = Scoring(project.charter.scoring)
    dims = project.charter.scoring.consequence_dimensions
    v = Validation()
    for r in ws.to_dict("records"):
        rid = r["row_id"]
        exp = str(r["exposure"]).strip().upper()
        if exp not in ("Y", "N"):
            v.errors.append(f"{rid}: exposure must be Y or N (got {r['exposure']!r})")
            continue
        if exp != r["exposure_default"] and _blank(r.get("exposure_note")):
            v.errors.append(
                f"{rid}: exposure overridden {r['exposure_default']}->{exp} "
                "without exposure_note"
            )
        scored = [d for d in dims if not _blank(r.get(f"C_{d}"))]
        for d in scored:
            if not scoring.valid_consequence(r[f"C_{d}"]):
                v.errors.append(
                    f"{rid}: C_{d}={r[f'C_{d}']} outside "
                    f"{scoring.family.c_min}-{scoring.family.c_max}"
                )
        if scored and _blank(r.get("rationale")):
            v.errors.append(
                f"{rid}: Consequence scored without rationale (PIEVC QA rule)"
            )
        if scored and exp == "N":
            v.warnings.append(
                f"{rid}: Consequence scored on a screened-out interaction"
            )
    return v


def summary(project: Project, ws: pd.DataFrame) -> dict[str, int]:
    scoring = Scoring(project.charter.scoring)
    s = {
        "interactions": len(ws),
        "screened_out": int((ws.status == "screened_out").sum()),
        "awaiting_consequence": int((ws.status == "awaiting_consequence").sum()),
        "scored": int((ws.status == "scored").sum()),
    }
    for b in scoring.band_order():
        s[f"triage_{b}"] = int((ws.triage == b).sum())
    return s
