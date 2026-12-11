"""Example: PIEVC gate deliverables as Markdown (and .docx via pandoc when available).

Presentation only: every number comes from the ``crc_sdk.pievc`` public API. Copy and
adapt the wording, sections and branding for an engagement.

    00_charter.md          Assessment Charter & Work Plan [charter]
    01_boundary_memo.md    Project Definition & Boundary Memo [definition]
    02_data_sufficiency.md Climate Profile & Data Sufficiency Report [data_sufficiency]
    03_risk_assessment.md  Risk Assessment summary, L x C matrix, triage [risk_matrix]
    04_engineering_memo.md Load vs capacity, VR, effective return periods [engineering]
    05_final_report.md     Final report, action plan, residual risk [handover]
"""

from __future__ import annotations

import datetime as dt
import shutil
import subprocess
from pathlib import Path

import pandas as pd

import crc_sdk.pievc as G
from crc_sdk.pievc import (
    Finding,
    Project,
    Scoring,
    findings_frame,
    limitations,
    summary,
)


# ------------------------------------------------------------------ summary tables
# Presentation summaries of the worksheet and risk register, built on the public
# crc_sdk.pievc interface.
def by_class(project: Project, ws: pd.DataFrame) -> pd.DataFrame:
    """Triage band counts per asset type (scored rows)."""
    order = Scoring(project.charter.scoring).band_order()
    types = {a.asset_id: a.asset_type or "unspecified" for a in project.assets}
    s = ws[ws.status == "scored"].assign(asset_type=ws.asset_id.map(types))
    if s.empty:
        return pd.DataFrame()
    t = pd.crosstab(s.asset_type, s.triage).reindex(columns=order[::-1], fill_value=0)
    t["assets"] = s.groupby("asset_type").asset_id.nunique()
    return t.reset_index()


def by_hazard(project: Project, ws: pd.DataFrame) -> pd.DataFrame:
    order = Scoring(project.charter.scoring).band_order()
    s = ws[ws.status == "scored"]
    if s.empty:
        return pd.DataFrame()
    t = pd.crosstab(s.hazard, s.triage).reindex(columns=order[::-1], fill_value=0)
    t["assets affected"] = (
        s[s.triage == order[-1]]
        .groupby("hazard")
        .asset_id.nunique()
        .reindex(t.index)
        .fillna(0)
        .astype(int)
    )
    return t.reset_index()


def asset_ranking(project: Project, ws: pd.DataFrame) -> pd.DataFrame:
    """Assets ranked by number of rows in the top band, then the next, then worst R."""
    ch = project.charter
    order = Scoring(ch.scoring).band_order()[::-1]
    periods = ch.period_labels()
    s = ws[ws.status == "scored"].copy()
    if s.empty:
        return pd.DataFrame()
    s["worst_R"] = s[[f"R_{p}" for p in periods]].max(axis=1)
    names = {a.asset_id: a.name for a in project.assets}
    types = {a.asset_id: a.asset_type for a in project.assets}
    t = pd.crosstab(s.asset_id, s.triage).reindex(columns=order, fill_value=0)
    t["worst_R"] = s.groupby("asset_id").worst_R.max().astype(int)
    t = t.sort_values(order + ["worst_R"], ascending=False).reset_index()
    t.insert(1, "name", t.asset_id.map(names))
    t.insert(2, "type", t.asset_id.map(types))
    return t


def residual_matrix(project: Project, reg: pd.DataFrame) -> pd.DataFrame:
    """Band counts before (worst) and after treatment (residual where assessed)."""
    sc = Scoring(project.charter.scoring)
    before = reg.worst_R.map(
        lambda r: (
            sc.band(None if pd.isna(r) else int(r)).label if not pd.isna(r) else ""
        )
    )
    after = [rb if rb else b for rb, b in zip(reg.residual_band, before)]
    return pd.DataFrame(
        [
            {
                "band": b,
                "before treatment": int((before == b).sum()),
                "after treatment": int(sum(x == b for x in after)),
            }
            for b in reversed(sc.band_order())
        ]
    )


RACI = [
    ("Project Sponsor / Asset Owner", "A", "I", "C", "I", "A"),
    ("PIEVC Lead / Facilitator", "R", "A", "R / A", "C", "R"),
    ("Climate Scientist / Data Analyst", "C", "R", "C", "C", "C"),
    ("Discipline Engineers (Civil, Mech, Elec)", "C", "R (Assets)", "R", "R / A", "C"),
    ("Operations & Maintenance Staff", "C", "C", "R", "I", "C"),
]
DEFAULT_WEEKS = {  # PIEVC protocol durations (range) per phase
    "0 Mobilization": "1–2",
    "1 Project definition": "1–2",
    "2 Data & sufficiency": "2–4",
    "3 Risk assessment & workshop": "2–3",
    "4 Engineering analysis (conditional)": "2–4",
    "5 Recommendations & handover": "2–3",
}
FILES = {
    "charter": "00_charter",
    "definition": "01_boundary_memo",
    "data_sufficiency": "02_data_sufficiency",
    "risk_matrix": "03_risk_assessment",
    "engineering": "04_engineering_memo",
    "handover": "05_final_report",
}


def md_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_none_\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append(
            "| "
            + " | ".join("" if pd.isna(v) else str(v).replace("|", "/") for v in r)
            + " |"
        )
    return "\n".join(out) + "\n"


def _header(project: Project, gate: str) -> list[str]:
    ch = project.charter
    return [
        f"# {G.Gate(gate).heading}",
        "",
        f"**{ch.name}** · owner {ch.owner or '—'} · "
        f"tier **{ch.tier.value}** · generated {dt.date.today().isoformat()} · inputs "
        f"`{project.inputs_hash()}`",
        "",
    ]


def signoff_block(project: Project, gate: str) -> list[str]:
    st = G.gate_state(project, gate)
    s = G.latest_signoff(project, gate)
    lines = ["## Gate sign-off", "", f"Status: **{st.value}**", ""]
    if s:
        lines += [
            f"Signed by {s['signed_by']}"
            + (f" ({s['role']})" if s.get("role") else "")
            + f" on {s['date']}."
            + (f" Note: {s['note']}" if s.get("note") else "")
        ]
        if s.get("override"):
            lines += [
                "",
                f"**Signed with override:** {s['override']}. Open items at signing:",
            ]
            lines += [f"- {e}" for e in s.get("open_errors", [])]
        if st == "stale":
            lines += ["", "_Inputs have changed since sign-off; re-sign required._"]
    else:
        r = G.check_gate(project, gate)
        lines += ["Not yet signed. Readiness:"]
        lines += [f"- ❌ {e}" for e in r.errors] + [f"- ⚠️ {w}" for w in r.warnings]
        if r.ready and not r.warnings:
            lines += ["- ✅ all checks pass"]
    return lines + [""]


# ------------------------------------------------------------------------------ charter
def charter_report(project: Project) -> str:
    ch = project.charter
    sc = Scoring(ch.scoring)
    L = _header(project, "charter")
    L += [
        "## Mandate and protocol selection",
        "",
        f"- Mandate / driver: {ch.mandate or '_not stated_'}",
        f"- Protocol tier: **{ch.tier.value}** — "
        f"{ch.tier_rationale or '_rationale not stated_'}",
        f"- Assets in scope: {len(project.assets)}"
        + (
            " (consider the Large Portfolio tier)"
            if len(project.assets) > 5 and ch.tier != "portfolio"
            else ""
        ),
        f"- Climate scenario: {ch.scenario}; baseline {ch.baseline.period[0]}–"
        f"{ch.baseline.period[1]}; horizons {', '.join(map(str, ch.horizons))} "
        f"(decision horizon {ch.decision_horizon})",
        "",
        ch.description,
        "",
        "## Assessment team",
        "",
        md_table(pd.DataFrame(ch.team) if ch.team else pd.DataFrame()),
        "## Responsibilities (RACI)",
        "",
        md_table(
            pd.DataFrame(
                RACI, columns=["Role", "Ph 0–1", "Ph 2", "Ph 3", "Ph 4", "Ph 5"]
            )
        ),
        "## Risk scoring and tolerance",
        "",
        f"Scale **{ch.scoring.family.value}**; Consequence dimensions "
        f"{', '.join(ch.scoring.consequence_dimensions)} combined by "
        f"**{ch.scoring.composite.value}**"
        + (
            f" (weights {ch.scoring.weights})"
            if ch.scoring.composite == "weighted"
            else ""
        )
        + ".",
        "",
        md_table(
            pd.DataFrame(
                [
                    {
                        "band": b.label,
                        "risk score": f"{b.min:g}–{b.max:g}",
                        "response": b.action,
                    }
                    for b in sc.bands
                ]
            )
        ),
        "## Work plan",
        "",
    ]
    plan = [
        {"phase": k, "weeks": ch.schedule_weeks.get(k, v)}
        for k, v in DEFAULT_WEEKS.items()
    ]
    L += [md_table(pd.DataFrame(plan))]
    return "\n".join(L + signoff_block(project, "charter"))


# --------------------------------------------------------------------------- definition
def definition_report(project: Project) -> str:
    ch = project.charter
    L = _header(project, "definition")
    adf = pd.DataFrame(
        [
            {
                "asset": a.asset_id,
                "name": a.name,
                "type": a.asset_type,
                "lat": f"{a.lat:.4f}",
                "lon": f"{a.lon:.4f}",
                "H3 r5": a.h3_r5,
                "lifecycle": a.lifecycle_phase,
                "built": a.year_built,
                "design code": a.design_code,
                "service life to": a.service_life_end,
            }
            for a in project.assets
        ]
    )
    edf = pd.DataFrame([e.model_dump() for e in project.elements])
    L += [
        "## Infrastructure scope",
        "",
        md_table(adf),
        "## Temporal scope",
        "",
        f"- Baseline: {ch.baseline.period[0]}–{ch.baseline.period[1]} "
        f"(source realisation: {ch.baseline.source_period})",
        f"- Future horizons: {', '.join(map(str, ch.horizons))} under {ch.scenario}",
        "",
    ]
    w = project.scope_warnings()
    L += [f"- ⚠️ {x}" for x in w] + ([""] if w else [])
    L += ["## Geographic and system boundaries", "", "Out of scope:", ""]
    L += [f"- {x}" for x in ch.exclusions] or ["- _none recorded_"]
    L += [
        "",
        "## Element inventory (preview)",
        "",
        f"{len(edf)} elements across "
        f"{edf.asset_id.nunique() if len(edf) else 0} assets; "
        f"{len(project.indicators)} hazard indicators → "
        f"{len(edf) * len(project.indicators)} candidate interactions.",
        "",
    ]
    if len(edf):
        L += [
            md_table(
                edf.groupby(["asset_id", "category"])
                .size()
                .rename("elements")
                .reset_index()
            )
        ]
    return "\n".join(L + signoff_block(project, "definition"))


# --------------------------------------------------------------------- data sufficiency
def sufficiency_report(
    project: Project,
    profile: pd.DataFrame,
    findings: list[Finding],
    notes: list[str],
    data_version: str,
) -> str:
    ch = project.charter
    periods = ch.period_labels()
    L = _header(project, "data_sufficiency")
    p = profile.copy()

    def cell(r):
        if pd.isna(r.p_annual):
            return "n/a"
        s = f"{r.p_annual:.1%} (L{r.likelihood}"
        if (
            "likelihood_lo" in p
            and not pd.isna(r.likelihood_lo)
            and r.likelihood_lo != r.likelihood_hi
        ):
            s += f"; {r.likelihood_lo}–{r.likelihood_hi}"
        return s + ")"

    p["cell"] = p.apply(cell, axis=1)
    wide = p.pivot_table(
        index=["asset_id", "indicator_id"],
        columns="period",
        values="cell",
        aggfunc="first",
    )[periods].reset_index()
    windows = (
        profile.drop_duplicates(["variable", "period"])
        .pivot(index="variable", columns="period", values="window")[periods]
        .reset_index()
    )
    fdf = findings_frame(findings)
    counts = fdf.groupby("severity").size().to_dict() if len(fdf) else {}
    blocking = [x for x in findings if x.blocking]
    L += [
        "## Summary",
        "",
        f"- Hazard source `{data_version}`, scenario {ch.scenario}, scale "
        f"{ch.scoring.family.value}",
        f"- Findings: {counts.get('blocker', 0)} blocker, "
        f"{counts.get('limitation', 0)} "
        f"limitation, {counts.get('info', 0)} info — "
        + (
            "**sufficient to proceed**"
            if not blocking
            else f"**{len(blocking)} blocker(s) unresolved**"
        ),
        "",
        "## Climate profile",
        "",
        "Annual probability of each indicator, Likelihood score, and the score range "
        "under sensitivity tests where it moves.",
        "",
        md_table(wide),
        "## Indicators",
        "",
        md_table(
            pd.DataFrame(
                [
                    {
                        "id": i.indicator_id,
                        "name": i.name,
                        "definition": i.label(),
                        "parameter": i.parameter,
                        "hazard": i.hazard,
                    }
                    for i in project.indicators
                ]
            )
        ),
        "## Source windows per period",
        "",
        md_table(windows),
        "## Findings",
        "",
    ]
    for sev in ("blocker", "limitation", "info"):
        sub = fdf[fdf.severity == sev] if len(fdf) else fdf
        if len(sub):
            L += [
                f"### {sev.title()} ({len(sub)})",
                "",
                md_table(
                    sub[
                        [
                            "finding_id",
                            "message",
                            "recommendation",
                            "disposition",
                            "owner",
                            "note",
                        ]
                    ]
                ),
            ]
    L += [
        "## Limitations register (carried to the final report)",
        "",
        md_table(
            limitations(findings)[["finding_id", "message", "disposition", "note"]]
            if limitations(findings).shape[0]
            else pd.DataFrame()
        ),
    ]
    if notes:
        L += ["## Run notes", ""] + [f"- {n}" for n in notes] + [""]
    return "\n".join(L + signoff_block(project, "data_sufficiency"))


# ----------------------------------------------------------------------- risk worksheet
def lc_matrix(project: Project, ws: pd.DataFrame, period: str) -> pd.DataFrame:
    sc = Scoring(project.charter.scoring)
    s = ws[ws.status == "scored"]
    Ls = [lv.score for lv in sc.family.likelihood][::-1]
    Cs = [c for c, _ in sc.family.consequence]
    rows = []
    for lv in Ls:
        r = {"L \\ C": f"**{lv}**"}
        for c in Cs:
            n = int(((s[f"L_{period}"] == lv) & (s["C"] == c)).sum())
            b = sc.band(lv * c)
            r[str(c)] = f"{n} {b.label[0]}" if n else f"· {b.label[0].lower()}"
        rows.append(r)
    return pd.DataFrame(rows)


def risk_report(project: Project, ws: pd.DataFrame) -> str:
    ch = project.charter
    sc = Scoring(ch.scoring)
    periods = ch.period_labels()
    s = summary(project, ws)
    L = _header(project, "risk_matrix")
    L += [
        "## Completion",
        "",
        md_table(pd.DataFrame([s])),
        "Bands: "
        + "; ".join(
            f"**{b.label}** {b.min:g}–{b.max:g} → {b.action}" for b in sc.bands
        ),
        "",
    ]
    ws_log = G.workshops(project)
    L += [
        "## Workshop sessions",
        "",
        md_table(
            pd.DataFrame(
                [
                    {**w, "participants": ", ".join(w.get("participants", []))}
                    for w in ws_log
                ]
            )
        )
        if ws_log
        else "_none recorded_\n",
    ]
    L += [
        "## Likelihood × Consequence matrix at the decision horizon "
        f"({ch.decision_horizon})",
        "",
        "Counts of scored interactions; letter = band (lower case = empty cell).",
        "",
        md_table(lc_matrix(project, ws, str(ch.decision_horizon))),
    ]
    moved = ws[(ws.status == "scored")]
    if len(moved) and len(periods) > 1:
        esc = moved[moved[f"band_{periods[0]}"] != moved[f"band_{periods[-1]}"]]
        L += [
            f"## Interactions changing band {periods[0]} → {periods[-1]} ({len(esc)})",
            "",
            md_table(
                esc[
                    [
                        "asset_id",
                        "element_name",
                        "indicator",
                        f"band_{periods[0]}",
                        f"band_{periods[-1]}",
                    ]
                ]
            ),
        ]
    for b in reversed(sc.band_order()):
        sub = ws[ws.triage == b]
        if sub.empty:
            continue
        cols = (
            ["asset_id", "element_name", "indicator", "C"]
            + [f"R_{p}" for p in periods]
            + ["triage_period", "L_sensitivity", "rationale"]
        )
        L += [f"## {b} ({len(sub)})", "", md_table(sub[[c for c in cols if c in sub]])]
    if ch.tier == "portfolio":
        import crc_sdk.pievc as PF

        L += [
            "## Portfolio view",
            "",
            "### Triage by asset class",
            "",
            md_table(by_class(project, ws)),
            "### Triage by hazard",
            "",
            md_table(by_hazard(project, ws)),
            "### Assets ranked",
            "",
            md_table(asset_ranking(project, ws).head(25)),
        ]
        af = project.root / PF.ProjectFile.ARCHETYPES.value
        if af.exists():
            arch = pd.read_parquet(af)
            ov = PF.load_overrides(project)
            L += [
                f"### Archetypes ({len(arch)}; {int((arch.status == 'scored').sum())} "
                f"scored, {len(ov)} asset overrides)",
                "",
                "Consequence is scored once per archetype (asset class × element × "
                "indicator); Likelihood is the worst member asset's, the spread is in "
                "the last column.",
                "",
                md_table(
                    arch[arch.status != "screened_out"][
                        ["row_id", "asset_name", "C", "triage", "L_sensitivity"]
                    ]
                ),
            ]
    pend = ws[ws.status == "awaiting_consequence"]
    if len(pend):
        L += [
            f"## Awaiting Consequence scores ({len(pend)})",
            "",
            md_table(pend.groupby("asset_id").size().rename("rows").reset_index()),
        ]
    return "\n".join(L + signoff_block(project, "risk_matrix"))


# -------------------------------------------------------------------------- engineering
def _fmt(v, nd=2):
    return "" if v is None or pd.isna(v) else f"{v:.{nd}f}"


def _rp(v):
    if v is None or pd.isna(v):
        return ""
    return ">10000" if v > 1e4 else f"{v:.0f}" if v >= 10 else f"{v:.1f}"


def engineering_report(project: Project, eng: pd.DataFrame, notes: list[str]) -> str:
    from crc_sdk.pievc import ProjectFile, candidate_bands

    CAPACITIES_FILE = ProjectFile.CAPACITIES.value
    REVIEW_FILE = ProjectFile.ENGINEERING_REVIEW.value

    ch = project.charter
    periods = ch.period_labels()
    L = _header(project, "engineering")
    if ch.tier == "hlsg":
        L += [
            "> Engineering analysis is not part of the High Level Screening tier; "
            "this memo is informational and has no gate.",
            "",
        ]
    L += [
        "## Method",
        "",
        "Rows selected for engineering analysis: triage band in "
        f"{candidate_bands(project)}"
        + (
            " or rising into one within the Likelihood sensitivity range"
            if ch.engineering.include_uncertain
            else ""
        )
        + ".",
        "For each, the element's capacity and design return period T "
        f"(`{CAPACITIES_FILE}`) are compared with the 1-in-T hazard value in each "
        "period from the climate profile's quantile curves:",
        "",
        "- **VR** = load / capacity (ratio-scale variables: rainfall, wind, depth). "
        f"VR > 1 vulnerable, ≥ {ch.engineering.marginal_vr:g} marginal.",
        "- **Margin** = load − capacity for interval-scale variables (temperature); "
        f"> 0 vulnerable, within {ch.engineering.marginal_delta:g} (variable units) of "
        "capacity marginal.",
        "- **Effective return period** of the design capacity: how often the capacity "
        "is exceeded in each period.",
        "- Count and index indicators (days/yr, FWI) have no load-capacity analogue: "
        "**VR not applicable**, needs targeted simulation or engineering judgment "
        f"(`{REVIEW_FILE}`).",
        "",
    ]
    if eng.empty:
        L += ["_No rows were selected for engineering analysis._", ""]
        return "\n".join(L + signoff_block(project, "engineering"))
    L += [
        "## Summary",
        "",
        md_table(
            eng.groupby(["computed", "conclusion"]).size().rename("rows").reset_index()
        ),
    ]
    q = eng[eng.method.isin(["vr", "margin"])]
    if len(q):
        rows = []
        for r in q.to_dict("records"):
            d = {
                "element": f"{r['asset_id']}/{r['element_name']}",
                "variable": r["variable"],
                "capacity": f"{r['capacity']:g} {r['units']} @ 1:{r['design_rp']:g}",
            }
            for p in periods:
                load = _fmt(r[f"load_{p}"], 1)
                key = f"vr_{p}" if r["method"] == "vr" else f"margin_{p}"
                lab = "VR" if r["method"] == "vr" else "Δ"
                d[p] = (
                    f"{load} ({lab} {_fmt(r[key])}; 1:{_rp(r[f'eff_rp_{p}'])})"
                    if load
                    else "n/a"
                )
            d["status"] = r["computed"]
            d["from"] = r["vulnerable_from"]
            rows.append(d)
        L += [
            "## Load vs capacity",
            "",
            "Cell = 1-in-T load (VR or margin; effective return period of the "
            "capacity).",
            "",
            md_table(pd.DataFrame(rows)),
        ]
    na = eng[eng.method == "not_applicable"]
    if len(na):
        L += [
            f"## VR not applicable ({len(na)})",
            "",
            md_table(
                na[["row_id", "indicator", "triage", "conclusion", "review_note"]]
            ),
        ]
    nc = eng[eng.method == "no_capacity"]
    if len(nc):
        L += [
            f"## No capacity data ({len(nc)})",
            "",
            f"Add the design capacity to `{CAPACITIES_FILE}` or record a judgment in "
            f"`{REVIEW_FILE}`.",
            "",
            md_table(
                nc[["row_id", "indicator", "triage", "conclusion", "review_note"]]
            ),
        ]
    rv = eng[eng.conclusion_source == "review"]
    if len(rv):
        L += [
            "## Engineering judgments",
            "",
            md_table(
                rv[["row_id", "computed", "conclusion", "reviewer", "review_note"]]
            ),
        ]
    L += [
        "## Candidates",
        "",
        md_table(eng[["row_id", "triage", "reason", "method", "conclusion", "flags"]]),
    ]
    if notes:
        L += ["## Run notes", ""] + [f"- {n}" for n in notes] + [""]
    return "\n".join(L + signoff_block(project, "engineering"))


# ----------------------------------------------------------------------------- handover
def final_report(
    project: Project,
    ws: pd.DataFrame,
    eng: pd.DataFrame,
    ranked: pd.DataFrame,
    reg: pd.DataFrame,
    lim: pd.DataFrame,
    data_version: str,
) -> str:
    from crc_sdk.pievc import cover_bands

    ch = project.charter
    sc = Scoring(ch.scoring)
    s = summary(project, ws)
    dh = str(ch.decision_horizon)
    L = _header(project, "handover")
    top = sc.band_order()[-1]
    need = reg[reg.response != "not required"] if len(reg) else reg
    L += [
        "## Executive summary",
        "",
        f"- {len(project.assets)} asset(s), {len(project.elements)} elements, "
        f"{len(project.indicators)} hazard indicators → "
        f"{s['interactions']} interactions; "
        f"{s['screened_out']} screened out, {s['scored']} scored, "
        f"{s['awaiting_consequence']} awaiting Consequence.",
        "- Triage (worst band over all periods): "
        + ", ".join(
            f"**{b}** {s.get(f'triage_{b}', 0)}" for b in reversed(sc.band_order())
        )
        + ".",
        f"- Climate: {ch.scenario}, baseline {ch.baseline.period[0]}–"
        f"{ch.baseline.period[1]} (source `{data_version}`), horizons "
        f"{', '.join(map(str, ch.horizons))}; decision horizon {dh}.",
        f"- {len(need)} risks require a response (bands {cover_bands(project)}"
        + (", less those the engineering analysis found adequate" if len(eng) else "")
        + "); "
        f"{int((reg.response == 'OPEN').sum()) if len(reg) else 0} still open.",
        f"- {len(ranked[ranked.status != 'rejected']) if len(ranked) else 0} "
        "actions in "
        f"the plan; {len(lim)} data limitations carried forward.",
        "",
    ]
    hi = reg[reg.triage == top] if len(reg) else reg
    if len(hi):
        L += [
            f"## {top} risks",
            "",
            md_table(
                hi[
                    [
                        "risk_id",
                        "risk_statement",
                        "worst_R",
                        "triage_period",
                        "actions",
                        "residual_band",
                    ]
                ]
            ),
        ]
    L += [
        "## Risk profile before and after treatment",
        "",
        "Worst-period band per scored interaction; after = residual band where an "
        "action assessed it, otherwise unchanged.",
        "",
        md_table(residual_matrix(project, reg) if len(reg) else pd.DataFrame()),
        f"## Likelihood × Consequence at the decision horizon ({dh})",
        "",
        md_table(lc_matrix(project, ws, dh)),
    ]
    if len(eng):
        L += [
            "## Engineering analysis",
            "",
            md_table(
                eng[["row_id", "method", "computed", "conclusion", "vulnerable_from"]]
            ),
        ]
    L += [
        "## Action plan (ranked)",
        "",
        "Priority = risk reduction × urgency ÷ cost weight; urgency 3 = already in a "
        "response band at the baseline, 2 = by the decision horizon, 1 = later. Cost "
        f"weights {ch.actions.cost_weights}.",
        "",
    ]
    if len(ranked):
        L += [
            md_table(
                ranked[
                    [
                        "rank",
                        "action_id",
                        "title",
                        "treatment",
                        "owner",
                        "cost_band",
                        "timing",
                        "status",
                        "n_risks",
                        "current_R",
                        "residual_R",
                        "risk_reduction",
                        "urgency",
                        "priority",
                    ]
                ]
            )
        ]
        cb = ranked[ranked.co_benefits.astype(str).str.strip() != ""]
        if len(cb):
            L += ["### Co-benefits", "", md_table(cb[["action_id", "co_benefits"]])]
    else:
        L += ["_No actions recorded._", ""]
    op = reg[reg.response == "OPEN"] if len(reg) else reg
    if len(op):
        L += [
            f"## Risks without a response ({len(op)})",
            "",
            md_table(op[["risk_id", "triage", "worst_R", "engineering"]]),
        ]
    L += [
        "## Limitations register",
        "",
        "Data sufficiency findings carried forward from the climate profile.",
        "",
        md_table(
            lim[["finding_id", "message", "disposition", "note"]]
            if len(lim)
            else pd.DataFrame()
        ),
        "## Gate record",
        "",
        md_table(
            pd.DataFrame(
                [
                    {
                        "gate": g.value,
                        "title": g.heading,
                        "state": G.gate_state(project, g).value,
                        "signed by": (G.latest_signoff(project, g) or {}).get(
                            "signed_by", ""
                        ),
                        "date": (G.latest_signoff(project, g) or {}).get("date", ""),
                        "override": "yes"
                        if (G.latest_signoff(project, g) or {}).get("override")
                        else "",
                    }
                    for g in G.Gate
                ]
            )
        ),
        "## Living asset",
        "",
        "Re-run `pievc profile` when the hazard source is updated, re-score in a "
        "workshop when assets, Consequence criteria or tolerances change, and re-sign "
        "the affected gates (a changed input marks a signed gate stale). Every run is "
        "logged in `manifest.jsonl`; the owner risk register is "
        "`outputs/risk_register.csv`.",
        "",
    ]
    return "\n".join(L + signoff_block(project, "handover"))


# backwards-compatible name used by `pievc triage`
def triage_report(project: Project, ws: pd.DataFrame) -> str:
    return risk_report(project, ws)


# ------------------------------------------------------------------------------- render
def to_docx(md_path: Path) -> Path | None:
    if not shutil.which("pandoc"):
        return None
    out = md_path.with_suffix(".docx")
    subprocess.run(["pandoc", str(md_path), "-f", "gfm", "-o", str(out)], check=True)
    return out


def write_report(
    project: Project, gate: str, text: str, docx: bool = False
) -> list[Path]:
    d = project.out / "reports"
    d.mkdir(exist_ok=True)
    md = d / f"{FILES[gate]}.md"
    md.write_text(text, encoding="utf-8")
    out = [md]
    if docx:
        x = to_docx(md)
        if x:
            out.append(x)
    return out
