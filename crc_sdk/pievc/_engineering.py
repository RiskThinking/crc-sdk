"""Engineering analysis: load vs capacity for selected risk worksheet rows.

Candidates are scored, exposed worksheet rows whose triage band is in
``charter.engineering.bands`` (default: the middle bands, PIEVC's "evaluate further"
zone), plus -- with ``include_uncertain`` -- rows whose band would rise if Likelihood
took the top of its sensitivity range.

For each candidate the engineer records the element's capacity against the indicator's
hazard variable in ``capacities.csv``:

    asset_id, element_id, variable, capacity, design_return_period, basis, note

e.g. ``WWTP01,E07,rx1day,95,100,"IDF 2015, 1:100 24 h",``. The code then reads, per
period, from the climate profile's quantile curves:

* load      -- the hazard value at the design return period (upper tail: the 1-in-T
               annual maximum; lower tail: the 1-in-T annual minimum);
* VR        -- load / capacity, for ratio-scale variables (mm, m/s, m). Temperatures are
               interval-scale, so they get a margin (load - capacity, in degC) instead;
* eff_rp    -- the effective return period of the design capacity (how often the
               capacity is exceeded in that period), the "1-in-100 becomes 1-in-40"
               figure.

Rows whose indicator is a count (days/yr) or an index have no load-capacity analogue
and are flagged ``vr_not_applicable`` -- they need targeted simulation or engineering
judgment.
Judgment, and any override of the computed status, goes in ``engineering_review.csv``
(row_id, conclusion, reviewer, note); downgrading a computed result requires a note.
"""

from __future__ import annotations

import math
from collections.abc import Hashable
from typing import Any

import numpy as np
import pandas as pd

from ._enums import Conclusion, ProjectFile
from ._indicators import indicator_probability, quantile
from ._project import Project, ProjectError
from ._scales import Scoring
from ._variables import info

CAPACITIES_FILE = ProjectFile.CAPACITIES.value
REVIEW_FILE = ProjectFile.ENGINEERING_REVIEW.value
CURVES_FILE = ProjectFile.HAZARD_CURVES.value
CAP_COLUMNS = [
    "asset_id",
    "element_id",
    "variable",
    "capacity",
    "design_return_period",
    "basis",
    "note",
]
REVIEW_COLUMNS = [
    "row_id",
    "element",
    "indicator",
    "computed",
    "conclusion",
    "reviewer",
    "note",
]
CONCLUSIONS = tuple(x.value for x in Conclusion)
SEVERITY = {"adequate": 0, "marginal": 1, "uncertain": 1, "vulnerable": 2}
MAGNITUDE_KINDS = ("annual_max", "annual_min", "annual_total")


# --------------------------------------------------------------------------- candidates
def candidate_bands(project: Project) -> list[str]:
    order = Scoring(project.charter.scoring).band_order()
    want = project.charter.engineering.bands
    if want is None:
        return order[1:-1] if len(order) > 2 else order[-1:]
    bad = set(want) - set(order)
    if bad:
        raise ProjectError(
            f"charter.engineering.bands: unknown bands {sorted(bad)}; bands are {order}"
        )
    return list(want)


def candidates(
    project: Project, ws: pd.DataFrame, profile: pd.DataFrame
) -> pd.DataFrame:
    """Rows selected for engineering analysis, with the reason for each."""
    sc = Scoring(project.charter.scoring)
    order = {b: i for i, b in enumerate(sc.band_order())}
    bands = candidate_bands(project)
    top = sc.band_order()[-1]
    hi = (
        profile.set_index(["asset_id", "indicator_id", "period"])["likelihood_hi"]
        if "likelihood_hi" in profile
        else pd.Series(dtype="Int64")
    )
    out = []
    for r in ws[ws.status == "scored"].to_dict("records"):
        if r["triage"] in bands:
            out.append({"row_id": r["row_id"], "reason": f"triage {r['triage']}"})
            continue
        if not project.charter.engineering.include_uncertain or r["triage"] == top:
            continue
        worst = None
        for p in project.charter.period_labels():
            Lh = hi.get((r["asset_id"], r["indicator_id"], p), pd.NA)
            if pd.isna(Lh) or pd.isna(r["C"]):
                continue
            band = sc.band(int(Lh) * int(r["C"]))
            if band is None:
                continue
            b = band.label
            if worst is None or order[b] > order[worst]:
                worst = b
        if (
            worst
            and order[worst] > order[r["triage"]]
            and any(order[worst] >= order[b] for b in bands)
        ):
            out.append(
                {
                    "row_id": r["row_id"],
                    "reason": f"sensitivity: {r['triage']} -> {worst} at L_hi",
                }
            )
    return pd.DataFrame(out, columns=["row_id", "reason"])


# --------------------------------------------------------------------------- inputs
def load_capacities(project: Project) -> pd.DataFrame:
    f = project.root / CAPACITIES_FILE
    if not f.exists():
        return pd.DataFrame(columns=CAP_COLUMNS)
    df = pd.read_csv(f, dtype=str).fillna("")
    missing = set(CAP_COLUMNS[:5]) - set(df.columns)
    if missing:
        raise ProjectError(f"{CAPACITIES_FILE}: missing columns {sorted(missing)}")
    for c in CAP_COLUMNS:
        if c not in df:
            df[c] = ""
    errors = []
    els = {(e.asset_id, e.element_id) for e in project.elements}
    for i, r in enumerate(df.to_dict("records")):
        where = f"{CAPACITIES_FILE} row {i + 2}"
        if (r["asset_id"], r["element_id"]) not in els:
            errors.append(f"{where}: unknown element {r['asset_id']}/{r['element_id']}")
        try:
            if not math.isfinite(float(r["capacity"])):
                raise ValueError
        except ValueError:
            errors.append(f"{where}: capacity {r['capacity']!r} is not a finite number")
        try:
            rp = float(r["design_return_period"])
            if not math.isfinite(rp) or rp <= 1:
                raise ValueError
        except ValueError:
            errors.append(
                f"{where}: design_return_period must be a finite number > 1 (years)"
            )
    if errors:
        raise ProjectError("capacities invalid:\n  " + "\n  ".join(errors))
    df["capacity"] = df.capacity.astype(float)
    df["design_return_period"] = df.design_return_period.astype(float)
    dup = df.duplicated(["asset_id", "element_id", "variable"])
    if dup.any():
        raise ProjectError(
            f"{CAPACITIES_FILE}: duplicate (asset, element, variable) rows "
            f"{df[dup][['asset_id', 'element_id', 'variable']].values.tolist()}"
        )
    return df[CAP_COLUMNS]


def load_review(project: Project) -> pd.DataFrame:
    f = project.root / REVIEW_FILE
    if not f.exists():
        return pd.DataFrame(columns=REVIEW_COLUMNS)
    df = pd.read_csv(f, dtype=str).fillna("")
    bad = sorted(
        set(df.get("conclusion", pd.Series(dtype=str))) - set(CONCLUSIONS) - {""}
    )
    if bad:
        raise ProjectError(
            f"{REVIEW_FILE}: unknown conclusions {bad}; use {CONCLUSIONS}"
        )
    return df


def load_curves(project: Project) -> pd.DataFrame:
    f = project.root / CURVES_FILE
    if not f.exists():
        raise ProjectError(
            f"no {CURVES_FILE}: re-run `pievc profile` (it stores the "
            "hazard curves this analysis needs)"
        )
    from ._profile import curves_are_current

    if not curves_are_current(project):
        raise ProjectError(
            f"{CURVES_FILE} is not the one written with the current climate "
            "profile (an interrupted or older run): re-run `pievc profile`"
        )
    return pd.read_parquet(f)


# --------------------------------------------------------------------------- analysis
def _judge(project: Project, vr: float | None, margin: float) -> str:
    e = project.charter.engineering
    if vr is not None:
        return (
            "vulnerable"
            if vr > 1
            else "marginal"
            if vr >= e.marginal_vr
            else "adequate"
        )
    return (
        "vulnerable"
        if margin > 0
        else "marginal"
        if margin > -e.marginal_delta
        else "adequate"
    )


def analyse(
    project: Project, ws: pd.DataFrame, profile: pd.DataFrame
) -> tuple[pd.DataFrame, list[str]]:
    """One row per engineering candidate with load, VR / margin and effective return
    period per period, the computed status and the final conclusion."""
    periods = project.charter.period_labels()
    cand = candidates(project, ws, profile)
    caps = load_capacities(project)
    review = (
        load_review(project).drop_duplicates("row_id", keep="last").set_index("row_id")
    )
    inds = {i.indicator_id: i for i in project.indicators}
    capk: dict[tuple[str, str, str], dict[Hashable, Any]] = {
        (str(c["asset_id"]), str(c["element_id"]), str(c["variable"])): c
        for c in caps.to_dict("records")
    }
    curves = None
    notes: list[str] = []
    rows = []
    wsi = ws.set_index("row_id")
    for c in cand.to_dict("records"):
        r = wsi.loc[c["row_id"]]
        ind = inds[r["indicator_id"]]
        vi = info(ind.variable)
        rec = {
            "row_id": c["row_id"],
            "asset_id": r["asset_id"],
            "element_id": r["element_id"],
            "element_name": r["element_name"],
            "indicator_id": ind.indicator_id,
            "indicator": ind.label(),
            "variable": ind.variable,
            "triage": r["triage"],
            "reason": c["reason"],
            "method": "",
            "capacity": np.nan,
            "design_rp": np.nan,
            "units": vi.units or ind.units,
            "basis": "",
            "computed": "",
            "vulnerable_from": "",
            "flags": "",
        }
        for p in periods:
            rec.update(
                {
                    f"load_{p}": np.nan,
                    f"vr_{p}": np.nan,
                    f"margin_{p}": np.nan,
                    f"eff_rp_{p}": np.nan,
                }
            )
        key = (r["asset_id"], r["element_id"], ind.variable)
        complete = True  # every period compared: the result may stand unreviewed
        if vi.kind not in MAGNITUDE_KINDS or vi.units == "index":
            # Counts (days/yr) and dimensionless indices (FWI) have no physical
            # load to set against a design capacity.
            kind = "index" if vi.units == "index" else (vi.kind or "unknown")
            rec["method"], rec["computed"] = "not_applicable", "vr_not_applicable"
            rec["flags"] = (
                f"{kind} indicator: no load-capacity analogue; "
                "needs targeted simulation or engineering judgment"
            )
        elif key not in capk:
            rec["method"], rec["computed"] = "no_capacity", "no_capacity_data"
        else:
            if curves is None:
                curves = load_curves(project).groupby(
                    ["asset_id", "variable", "period"]
                )
            cap = capk[key]
            T, C = float(cap["design_return_period"]), float(cap["capacity"])
            upper = ind.upper_tail
            ratio = upper and vi.lower_bound == 0.0 and C > 0
            rec.update(
                method="vr" if ratio else "margin",
                capacity=C,
                design_rp=T,
                basis=cap["basis"],
            )
            worst, flags = "adequate", set()
            for p in periods:
                try:
                    g = curves.get_group((r["asset_id"], ind.variable, p))
                except KeyError:
                    flags.add(f"no curve for {p}")
                    continue
                load, f1 = quantile(
                    g.q, g.value, 1 - 1 / T if upper else 1 / T, ind.variable
                )
                pe = indicator_probability(
                    g.q, g.value, ">" if upper else "<", C, ind.variable
                )
                flags.update(f1 + pe.flags)
                margin = load - C if upper else C - load
                vr = load / C if ratio else None
                rec[f"load_{p}"], rec[f"margin_{p}"] = load, margin
                rec[f"vr_{p}"] = vr if vr is not None else np.nan
                rec[f"eff_rp_{p}"] = pe.return_period
                st = _judge(project, vr, margin)
                if SEVERITY[st] > SEVERITY[worst]:
                    worst = st
                if st == "vulnerable" and not rec["vulnerable_from"]:
                    rec["vulnerable_from"] = p
            missing = [p for p in periods if f"no curve for {p}" in flags]
            complete = not missing
            # Without a curve for every period the comparison is incomplete, so
            # the engineer concludes; with none at all there is no result.
            rec["computed"] = (
                "no_hazard_data" if len(missing) == len(periods) else worst
            )
            rec["flags"] = ";".join(sorted(flags))
        rv = review.loc[c["row_id"]] if c["row_id"] in review.index else None
        concl = str(rv["conclusion"]).strip() if rv is not None else ""
        rec["conclusion"] = concl or (
            rec["computed"] if complete and rec["computed"] in CONCLUSIONS else ""
        )
        rec["conclusion_source"] = (
            "review" if concl else ("computed" if rec["conclusion"] else "")
        )
        rec["reviewer"] = str(rv.get("reviewer", "")) if rv is not None else ""
        rec["review_note"] = str(rv.get("note", "")) if rv is not None else ""
        rows.append(rec)
    eng = pd.DataFrame(rows)
    if len(caps):
        used = {(r["asset_id"], r["element_id"], r["variable"]) for r in rows}
        unused = [
            tuple(k)
            for k in caps[["asset_id", "element_id", "variable"]].values
            if tuple(k) not in used
        ]
        if unused:
            notes.append(
                f"{len(unused)} capacity rows match no engineering candidate: "
                f"{unused[:5]}"
            )
    stray = sorted(set(review.index) - set(cand.row_id))
    if stray:
        notes.append(
            f"{len(stray)} {REVIEW_FILE} rows are no longer candidates: {stray[:5]}"
        )
    return eng, notes


def check(project: Project, eng: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(errors, warnings) for the engineering gate."""
    errors: list[str] = []
    warnings: list[str] = []
    if eng.empty:
        warnings.append(
            "no rows were selected for engineering analysis (no candidates in bands "
            f"{candidate_bands(project)})"
        )
        return errors, warnings
    open_ = eng[eng.conclusion == ""]
    if len(open_):
        kinds = open_.computed.value_counts().to_dict()
        errors.append(
            f"{len(open_)} engineering candidates without a conclusion {kinds}: add "
            f"capacities or a conclusion in {REVIEW_FILE}"
        )
    for r in eng[eng.conclusion_source == "review"].to_dict("records"):
        down = (
            r["computed"] in SEVERITY
            and SEVERITY[r["conclusion"]] < SEVERITY[r["computed"]]
        )
        if (down or r["conclusion"] == "uncertain") and not r["review_note"].strip():
            errors.append(
                f"{r['row_id']}: conclusion {r['conclusion']!r} vs computed "
                f"{r['computed']!r} needs a note in {REVIEW_FILE}"
            )
        if not r["reviewer"].strip():
            warnings.append(f"{r['row_id']}: review conclusion has no reviewer")
    nob = eng[
        (eng.method.isin(["vr", "margin"])) & (eng.basis.astype(str).str.strip() == "")
    ]
    if len(nob):
        warnings.append(
            f"{len(nob)} capacities without a basis (design code / drawing / "
            "IDF reference)"
        )
    ext = eng[eng["flags"].str.contains("extrapolated", na=False)]
    if len(ext):
        warnings.append(
            f"{len(ext)} rows extrapolate the hazard curve beyond its sampled "
            "range (design return period or capacity in the far tail)"
        )
    return errors, warnings


def write_review_template(project: Project, eng: pd.DataFrame) -> int:
    """Append candidates to engineering_review.csv; create capacities.csv if absent."""
    capf = project.root / CAPACITIES_FILE
    if not capf.exists():
        pd.DataFrame(columns=CAP_COLUMNS).to_csv(capf, index=False)
    f = project.root / REVIEW_FILE
    cur = (
        pd.read_csv(f, dtype=str).fillna("")
        if f.exists()
        else pd.DataFrame(columns=REVIEW_COLUMNS)
    )
    new = [
        {
            "row_id": r["row_id"],
            "element": r["element_name"],
            "indicator": r["indicator"],
            "computed": r["computed"],
            "conclusion": "",
            "reviewer": "",
            "note": "",
        }
        for r in eng.to_dict("records")
        if r["row_id"] not in set(cur.row_id)
    ]
    if new:
        pd.concat([cur, pd.DataFrame(new)], ignore_index=True).to_csv(f, index=False)
    return len(new)
