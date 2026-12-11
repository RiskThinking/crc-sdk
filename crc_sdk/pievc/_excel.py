"""Workshop round-trip: worksheet.parquet <-> worksheet.xlsx.

Export writes a protected workbook: computed columns are locked, human columns
(Exposure, Consequence per dimension, rationale, notes) are unlocked, highlighted and
validated (Y/N dropdown, whole-number range). Composite C, Risk, bands, triage and
status are live Excel formulas so scores update in the room as Consequence is entered.

A hidden ``_export`` sheet snapshots each row's human inputs at export time. Import
then classifies every row three ways (workbook vs snapshot vs current canonical):

* edited in workbook only            -> applied
* changed in canonical since export  -> kept (workbook untouched)
* changed in both, differently       -> CONFLICT, reported, nothing written
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import CellIsRule, Rule
from openpyxl.styles import Alignment, Font, PatternFill, Protection
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.worksheet import Worksheet

from ._project import Project
from ._scales import Scoring
from ._worksheet import Validation, human_columns, score, validate

SHEET = "Worksheet"
# openpyxl's stubs leave CellIsRule untyped; it returns a conditional-format Rule.
_cell_is_rule = cast(Callable[..., Rule], CellIsRule)
BAND_FILLS = {
    "Low": "C6EFCE",
    "Medium": "FFEB9C",
    "High": "FFC7CE",
    "Extreme": "C00000",
}
HUMAN_FILL = PatternFill("solid", fgColor="DDEBF7")
HEADER_FILL = PatternFill("solid", fgColor="1F3864")


def _norm(v: object) -> str:
    """Canonical string form of a human cell for comparisons."""
    if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


# --------------------------------------------------------------------------- export
def export_xlsx(
    project: Project, ws: pd.DataFrame, profile: pd.DataFrame, path: Path | None = None
) -> Path:
    path = Path(path or project.xlsx_path)
    ch = project.charter
    scoring = Scoring(ch.scoring)
    periods = ch.period_labels()
    dims = ch.scoring.consequence_dimensions
    hcols = human_columns(project)
    cols = list(ws.columns)
    col = {c: get_column_letter(i + 1) for i, c in enumerate(cols)}

    wb = Workbook()
    sh = cast(Worksheet, wb.active)
    sh.title = SHEET
    sh.append(cols)
    for head in sh[1]:
        head.font = Font(bold=True, color="FFFFFF")
        head.fill = HEADER_FILL
        head.alignment = Alignment(wrap_text=True, vertical="top")

    bands = scoring.bands
    for i, r in enumerate(ws.to_dict("records"), start=2):
        out = []
        for c in cols:
            v = r[c]
            out.append(
                None
                if (v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)))
                else (int(v) if isinstance(v, (np.integer,)) else v)
            )
        sh.append(out)

        def X(c: str, row: int = i) -> str:
            return f"{col[c]}{row}"

        cs = [X(f"C_{d}") for d in dims]
        if ch.scoring.composite == "max":
            comp = f'IF(COUNT({",".join(cs)})=0,"",MAX({",".join(cs)}))'
        else:
            w = ch.scoring.weights
            num = "+".join(f"{w[d]}*N({X(f'C_{d}')})" for d in dims)
            den = "+".join(f'{w[d]}*({X(f"C_{d}")}<>"")' for d in dims)
            comp = f'IF(COUNT({",".join(cs)})=0,"",ROUND(({num})/({den}),0))'
        sh[X("C")] = f'=IF({X("exposure")}<>"Y","",{comp})'
        for p in periods:
            L, R = X(f"L_{p}"), X(f"R_{p}")
            sh[R] = f'=IF(OR({X("C")}="",{L}=""),"",{L}*{X("C")})'
            band = f'"{bands[-1].label}"'
            for b in reversed(bands[:-1]):
                band = f'IF({R}<={b.max:g},"{b.label}",{band})'
            sh[X(f"band_{p}")] = f'=IF({R}="","",{band})'
        brange = f"{col[f'band_{periods[0]}']}{i}:{col[f'band_{periods[-1]}']}{i}"
        tri = '""'
        for b in bands:
            tri = f'IF(COUNTIF({brange},"{b.label}")>0,"{b.label}",{tri})'
        sh[X("triage")] = f"={tri}"
        hdr = f"${col[f'band_{periods[0]}']}$1:${col[f'band_{periods[-1]}']}$1"
        sh[X("triage_period")] = (
            f'=IF({X("triage")}="","",SUBSTITUTE(INDEX({hdr},'
            f'MATCH({X("triage")},{brange},0)),"band_",""))'
        )
        sh[X("status")] = (
            f'=IF({X("exposure")}="N","screened_out",'
            f'IF({X("C")}="","awaiting_consequence","scored"))'
        )

    n = len(ws) + 1
    # protection: lock everything, unlock + highlight human columns
    for c in hcols:
        for row in sh[f"{col[c]}2:{col[c]}{n}"]:
            for cell in row:
                cell.protection = Protection(locked=False)
                cell.fill = HUMAN_FILL
    for p in periods:
        for row in sh[f"{col[f'P_{p}']}2:{col[f'P_{p}']}{n}"]:
            for cell in row:
                cell.number_format = "0.0%"
    sh.protection.sheet = True
    sh.protection.autoFilter = False
    sh.protection.sort = False
    sh.protection.formatColumns = False

    dv = DataValidation(type="list", formula1='"Y,N"', allow_blank=False)
    dv.add(f"{col['exposure']}2:{col['exposure']}{n}")
    sh.add_data_validation(dv)
    crit = scoring.criteria()
    for d in dims:
        prompt = "; ".join(f"{s}={t}" for s, t in sorted(crit[d].items()))
        dvc = DataValidation(
            type="whole",
            operator="between",
            allow_blank=True,
            formula1=str(scoring.family.c_min),
            formula2=str(scoring.family.c_max),
            showErrorMessage=True,
            showInputMessage=True,
            promptTitle=f"Consequence: {d}"[:32],
            prompt=prompt[:250],
            error=f"Consequence is a whole number "
            f"{scoring.family.c_min}-{scoring.family.c_max}",
        )
        dvc.add(f"{col[f'C_{d}']}2:{col[f'C_{d}']}{n}")
        sh.add_data_validation(dvc)
    for label, color in BAND_FILLS.items():
        fill = PatternFill("solid", fgColor=color)
        font = Font(color="FFFFFF" if label == "Extreme" else "000000")
        for c in [f"band_{p}" for p in periods] + ["triage"]:
            sh.conditional_formatting.add(
                f"{col[c]}2:{col[c]}{n}",
                _cell_is_rule(
                    operator="equal", formula=[f'"{label}"'], fill=fill, font=font
                ),
            )
    sh.freeze_panes = sh[f"{col['exposure_default']}2"]
    sh.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{n}"
    widths = {
        "row_id": 14,
        "indicator": 30,
        "rationale": 50,
        "workshop_notes": 40,
        "exposure_note": 30,
        "element_name": 24,
        "asset_name": 20,
    }
    for c, L in col.items():
        sh.column_dimensions[L].width = widths.get(c, 11)
    sh.column_dimensions[col["row_id"]].hidden = False

    _table_sheet(wb, "Climate Profile", profile)
    _table_sheet(
        wb, "Indicators", pd.DataFrame([i.model_dump() for i in project.indicators])
    )
    _table_sheet(wb, "Scales", pd.DataFrame(scoring.table_rows()))
    _table_sheet(wb, "Consequence Criteria", pd.DataFrame(scoring.criteria_rows()))
    cc = wb["Consequence Criteria"]
    for L in "CDEFGHIJ":
        cc.column_dimensions[L].width = 34
    readme = wb.create_sheet("README", 0)
    for line in [
        [f"PIEVC Risk Assessment Worksheet -- {ch.name}"],
        [
            f"Tier: {ch.tier.value}   Scenario: {ch.scenario}   "
            f"Periods: {', '.join(periods)}   Scale: {ch.scoring.family.value}"
        ],
        [
            f"Exported {dt.datetime.now().isoformat(timespec='minutes')}   inputs "
            f"{project.inputs_hash()}"
        ],
        [],
        ["Edit ONLY the blue columns on the Worksheet sheet:"],
        ["  exposure (Y/N) -- override the pre-screen; a change needs exposure_note"],
        [
            f"  C_<dimension> -- Consequence "
            f"{scoring.family.c_min}-{scoring.family.c_max} "
            f"(see Scales); composite C = {ch.scoring.composite.value}"
        ],
        ["  rationale -- REQUIRED one-sentence reason for every Consequence score"],
        ["  workshop_notes -- free text"],
        [],
        [
            "Risk, bands, triage and status recalculate live. Do not add, delete or "
            "reorder"
        ],
        [
            "rows or change row_id. Return the file and run: "
            "pievc import <project> <file>"
        ],
    ]:
        readme.append(line)
    readme.column_dimensions["A"].width = 110
    readme["A1"].font = Font(bold=True, size=14)

    snap = wb.create_sheet("_export")
    snap.append(["row_id", "human_json", "context_json"])
    ctx = _context(project, ws)
    for r in ws.to_dict("records"):
        snap.append(
            [
                r["row_id"],
                json.dumps({c: _norm(r[c]) for c in hcols}),
                json.dumps(ctx[r["row_id"]], sort_keys=True),
            ]
        )
    snap.sheet_state = "hidden"
    wb.active = wb.sheetnames.index(SHEET)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def _table_sheet(wb: Workbook, title: str, df: pd.DataFrame) -> None:
    sh = wb.create_sheet(title)
    sh.append(list(df.columns))
    for head in sh[1]:
        head.font = Font(bold=True)
    for r in df.itertuples(index=False):
        sh.append(
            [
                None
                if (v is pd.NA or (isinstance(v, float) and np.isnan(v)))
                else (int(v) if isinstance(v, np.integer) else v)
                for v in r
            ]
        )
    sh.freeze_panes = "A2"


def _context(project: Project, ws: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Per row, what a workshop judgment is made against: the inventory and
    indicator, the exposure pre-screen, probability and Likelihood per period
    and the scoring scheme. An edit made against one context must not be
    applied to another."""
    periods = project.charter.period_labels()
    cols = [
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
        "L_sensitivity",
    ]
    cols += [f"{k}_{p}" for p in periods for k in ("P", "L")]
    scoring = json.dumps(
        {
            "scoring": project.charter.scoring.model_dump(mode="json"),
            "periods": periods,
        },
        sort_keys=True,
    )
    out: dict[str, dict[str, str]] = {}
    for r in ws.to_dict("records"):
        c = {k: _norm(r[k]) for k in cols if k in r}
        c["scoring"] = scoring
        out[str(r["row_id"])] = c
    return out


# --------------------------------------------------------------------------- import
@dataclass
class ImportResult:
    applied: list[tuple[str, str, str, str]] = field(
        default_factory=list
    )  # row, col, old, new
    conflicts: list[str] = field(default_factory=list)
    structural: list[str] = field(default_factory=list)
    validation: Validation = field(default_factory=Validation)
    worksheet: pd.DataFrame | None = None

    @property
    def ok(self) -> bool:
        return not (self.conflicts or self.structural or self.validation.errors)


def import_xlsx(project: Project, path: Path, canonical: pd.DataFrame) -> ImportResult:
    """Merge workshop edits from `path` into `canonical`. Never writes; caller saves."""
    res = ImportResult()
    hcols = human_columns(project)
    wb = load_workbook(path, data_only=False, read_only=True)
    if SHEET not in wb.sheetnames:
        res.structural.append(f"{path.name}: no '{SHEET}' sheet")
        return res
    rows = list(wb[SHEET].iter_rows(values_only=True))
    header = list(rows[0])
    missing = [c for c in ["row_id"] + hcols if c not in header]
    if missing:
        res.structural.append(f"workbook missing columns {missing}")
        return res
    book = pd.DataFrame(
        [dict(zip(header, r)) for r in rows[1:] if any(v is not None for v in r)]
    )
    snapshot: dict[str, dict[str, str]] = {}
    exported: dict[str, dict[str, str]] = {}
    if "_export" in wb.sheetnames:
        snap_rows = list(wb["_export"].iter_rows(values_only=True))
        if len(snap_rows[0]) < 3 or snap_rows[0][2] != "context_json":
            res.structural.append(
                "workbook snapshot has no assessment context; export it again "
                "with `pievc worksheet`"
            )
            return res
        for rid, js, cjs in (r[:3] for r in snap_rows[1:]):
            snapshot[str(rid)] = json.loads(str(js))
            exported[str(rid)] = json.loads(str(cjs))
    else:
        res.structural.append(
            "workbook has no _export snapshot; cannot detect conflicts "
            "(was it exported by pievc?)"
        )
        return res
    wb.close()

    canon = canonical.set_index("row_id")
    unknown = sorted(set(book.row_id) - set(canon.index))
    absent = sorted(set(canon.index) - set(book.row_id))
    dup = book.row_id[book.row_id.duplicated()].tolist()
    if unknown:
        res.structural.append(f"rows not in canonical worksheet: {unknown[:10]}")
    if dup:
        res.structural.append(f"duplicate row_id in workbook: {dup[:10]}")
    if absent:
        res.structural.append(
            f"{len(absent)} canonical rows missing from workbook "
            f"(deleted?): {absent[:10]}"
        )
    if res.structural:
        return res

    merged = canon.copy()
    for c in hcols:
        merged[c] = merged[c].astype(object)
    current = _context(project, canonical)
    for r in book.to_dict("records"):
        rid = r["row_id"]
        snap = snapshot.get(rid, {})
        then, now = exported.get(rid, {}), current.get(rid, {})
        moved = sorted(k for k in set(then) | set(now) if then.get(k) != now.get(k))
        for c in hcols:
            new, base, cur = _norm(r.get(c)), snap.get(c, ""), _norm(canon.at[rid, c])
            if new == base or new == cur:
                continue  # untouched in workshop, or already equal
            if moved:
                k = moved[0]
                res.conflicts.append(
                    f"{rid} {c}: edited against an older assessment context "
                    f"({k} was {then.get(k, '')!r}, now {now.get(k, '')!r}); "
                    "re-export the workbook and review this row"
                )
                continue
            if cur != base:
                res.conflicts.append(
                    f"{rid} {c}: workbook={new!r} canonical={cur!r} "
                    f"(both changed since export, base={base!r})"
                )
                continue
            merged.at[rid, c] = new if new != "" else None
            res.applied.append((rid, c, cur, new))
    merged = merged.reset_index()
    merged["exposure"] = merged["exposure"].map(lambda v: _norm(v).upper())
    for c in ("exposure_note", "rationale", "workshop_notes"):
        merged[c] = merged[c].map(_norm)
    res.validation = validate(project, merged)  # on raw values, before coercion
    if res.validation.errors:
        # Invalid values (e.g. C = 2.5) cannot be scored; the caller gets the
        # validation result naming each row and field, and no worksheet.
        return res
    res.worksheet = score(project, merged)
    return res
