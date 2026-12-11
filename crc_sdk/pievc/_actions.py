"""Action tracker, residual risk, prioritisation and the risk-register export.

``actions.csv`` (human-authored, one row per action):

    action_id, row_ids, title, treatment, owner, cost_band, timing, status,
    residual_L, residual_C, co_benefits, note

* ``row_ids``    -- worksheet row ids the action treats, ``;``-separated;
* ``treatment``  -- design_change | retrofit | operational | maintenance |
                    management_policy | monitoring | further_study | accept;
* ``cost_band``  -- a key of charter.actions.cost_weights (default low | medium | high);
* ``timing``     -- immediate (<1 y) | short (1-5 y) | medium (5-15 y) | long (>15 y);
* ``residual_L`` / ``residual_C`` -- Likelihood and Consequence after treatment.

Prioritisation (transparent default, documented in the final report):

    priority = risk reduction x urgency / cost weight

where risk reduction sums, over the rows an action treats, the drop from each row's
worst Risk score to the action's residual Risk, and urgency is 3 if the row is already
in a response band at the baseline, 2 if it gets there by the decision horizon, else 1.

Every row in a response band (charter.actions.cover_bands; default every band above the
lowest) needs at least one non-rejected action -- ``accept`` and ``monitoring`` count --
unless the engineering analysis concluded the element's capacity is adequate.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Hashable, Mapping
from typing import Any

import pandas as pd

from ._enums import ActionStatus, ProjectFile, Treatment
from ._project import Project, ProjectError
from ._scales import Scoring
from ._worksheet import Validation

ACTIONS_FILE = ProjectFile.ACTIONS.value
ACTION_COLUMNS = [
    "action_id",
    "row_ids",
    "title",
    "treatment",
    "owner",
    "cost_band",
    "timing",
    "status",
    "residual_L",
    "residual_C",
    "co_benefits",
    "note",
]
TREATMENTS = tuple(t.value for t in Treatment)
NO_REDUCTION = ("accept", "monitoring", "further_study")
TIMINGS = {"immediate": 3, "short": 3, "medium": 2, "long": 1}
STATUSES = tuple(x.value for x in ActionStatus)


def cover_bands(project: Project) -> list[str]:
    order = Scoring(project.charter.scoring).band_order()
    want = project.charter.actions.cover_bands
    if want is None:
        return order[1:]
    bad = set(want) - set(order)
    if bad:
        raise ProjectError(f"charter.actions.cover_bands: unknown bands {sorted(bad)}")
    return list(want)


# --------------------------------------------------------------------------- risks
def risks(
    project: Project, ws: pd.DataFrame, eng: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Scored rows with worst Risk, urgency, engineering conclusion and whether a
    response is required."""
    ch = project.charter
    periods = ch.period_labels()
    cover = set(cover_bands(project))
    s = ws[ws.status == "scored"].copy()
    s["worst_R"] = s[[f"R_{p}" for p in periods]].max(axis=1).astype("Int64")

    def emerges(r: pd.Series) -> str:
        for p in periods:
            if r[f"band_{p}"] in cover:
                return p
        return ""

    s["emerges"] = s.apply(emerges, axis=1) if len(s) else pd.Series(dtype=str)

    def urgency(p: str) -> int:
        if not p:
            return 1
        if p == ch.baseline.label:
            return 3
        dh = ch.decision_horizon
        return 2 if dh is not None and int(p) <= int(dh) else 1

    s["urgency"] = s.emerges.map(urgency) if len(s) else pd.Series(dtype=int)
    # Engineering conclusions waive a response only where the engineering
    # analysis is part of the tier and so has its own sign-off; for HLSG it is
    # informational and never waives one.
    if ch.tier == "hlsg":
        eng = None
    concl = (
        eng.set_index("row_id")["conclusion"]
        if eng is not None and len(eng)
        else pd.Series(dtype=str)
    )
    s["engineering"] = [str(concl.get(r, "") or "") for r in s.row_id]
    s["needs_response"] = s.triage.isin(cover) & (s.engineering != "adequate")
    return s


# --------------------------------------------------------------------------- actions
def load_actions(project: Project) -> pd.DataFrame:
    f = project.root / ACTIONS_FILE
    if not f.exists():
        return pd.DataFrame(columns=ACTION_COLUMNS)
    df = pd.read_csv(f, dtype=str).fillna("")
    missing = {"action_id", "row_ids", "treatment"} - set(df.columns)
    if missing:
        raise ProjectError(f"{ACTIONS_FILE}: missing columns {sorted(missing)}")
    for c in ACTION_COLUMNS:
        if c not in df:
            df[c] = ""
    return df[ACTION_COLUMNS + [c for c in df.columns if c not in ACTION_COLUMNS]]


def _split(ids: str) -> list[str]:
    return [x.strip() for x in str(ids).replace(",", ";").split(";") if x.strip()]


def _int(v: object) -> int | None:
    try:
        f = float(v)  # type: ignore[arg-type]
        return int(f) if f.is_integer() else None
    except (TypeError, ValueError):
        return None


def evaluate(
    project: Project, ws: pd.DataFrame, eng: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, Validation]:
    """Validate actions, compute residual risk and priority; build the risk register.

    Returns (ranked actions, risk register, validation)."""
    ch = project.charter
    sc = Scoring(ch.scoring)
    v = Validation()
    acts = load_actions(project)
    rk = risks(project, ws, eng)
    rki = rk.set_index("row_id")
    all_ids = set(ws.row_id)
    weights = ch.actions.cost_weights
    lmin, lmax = sc.family.likelihood[0].score, sc.family.likelihood[-1].score

    dup = acts.action_id[acts.action_id.duplicated()].tolist()
    if dup:
        v.errors.append(f"duplicate action_id {dup}")
    rows = []
    for a in acts.to_dict("records"):
        aid = a["action_id"] or "?"
        ids = _split(a["row_ids"])
        if not a["action_id"].strip():
            v.errors.append(
                f"{ACTIONS_FILE}: an action has no action_id ({a['title']!r})"
            )
        if not ids:
            v.errors.append(f"{aid}: row_ids is empty")
        for i in ids:
            if i not in all_ids:
                v.errors.append(f"{aid}: unknown row_id {i!r}")
            elif i not in rki.index:
                v.warnings.append(f"{aid}: row {i} is not a scored interaction")
        for col, ok in (
            ("treatment", TREATMENTS),
            ("timing", tuple(TIMINGS)),
            ("status", STATUSES),
            ("cost_band", tuple(weights)),
        ):
            val = a[col].strip()
            if val and val not in ok:
                v.errors.append(f"{aid}: {col} {val!r} not one of {ok}")
            elif not val and col in ("treatment",):
                v.errors.append(f"{aid}: treatment missing")
        status = a["status"].strip() or "proposed"
        if status != "rejected":
            if not a["owner"].strip():
                v.warnings.append(f"{aid}: no owner")
            if not a["cost_band"].strip() and a["treatment"] not in ("accept",):
                v.warnings.append(f"{aid}: no cost_band (priority assumes the highest)")
            if not a["timing"].strip():
                v.warnings.append(f"{aid}: no timing")
        rL, rC = _int(a["residual_L"]), _int(a["residual_C"])
        if a["residual_L"].strip() and (rL is None or not lmin <= rL <= lmax):
            v.errors.append(
                f"{aid}: residual_L {a['residual_L']!r} outside {lmin}-{lmax}"
            )
            rL = None
        if a["residual_C"].strip() and not sc.valid_consequence(a["residual_C"]):
            v.errors.append(
                f"{aid}: residual_C {a['residual_C']!r} outside "
                f"{sc.family.c_min}-{sc.family.c_max}"
            )
            rC = None
        res_R = sc.risk(rL, rC) if rL is not None and rC is not None else None
        linked = rki.loc[[i for i in ids if i in rki.index]]
        cur_R = (
            int(linked.worst_R.max())
            if len(linked) and linked.worst_R.notna().any()
            else None
        )
        # Accept / monitor / study leave each risk where it is. The action
        # summary shows the worst linked risk; the register keeps each risk's own.
        assumed = res_R is None and a["treatment"] in NO_REDUCTION and cur_R is not None
        if assumed:
            res_R = cur_R
        elif res_R is None and status != "rejected":
            v.warnings.append(f"{aid}: residual_L / residual_C not assessed")
        if res_R is not None and cur_R is not None and res_R > cur_R:
            v.warnings.append(f"{aid}: residual Risk {res_R} exceeds current {cur_R}")
        red = (
            int(sum(max(int(r) - res_R, 0) for r in linked.worst_R.dropna()))
            if res_R is not None
            else 0
        )
        urg = int(linked.urgency.max()) if len(linked) else 1
        cw = weights.get(a["cost_band"].strip(), max(weights.values()))
        if (
            a["timing"].strip() in TIMINGS
            and TIMINGS[a["timing"].strip()] < urg
            and status != "rejected"
        ):
            v.warnings.append(
                f"{aid}: timing {a['timing']!r} is later than the risk "
                f"(urgency {urg}: already in a response band "
                f"{'at the baseline' if urg == 3 else 'by the decision horizon'})"
            )
        b = sc.band(res_R)
        rows.append(
            {
                **a,
                "status": status,
                "n_risks": len(ids),
                "current_R": cur_R,
                "residual_R": res_R,
                "residual_band": b.label if b else "",
                "residual_unchanged": assumed,
                "risk_reduction": red,
                "urgency": urg,
                "cost_weight": cw,
                "priority": round(red * urg / cw, 2) if status != "rejected" else 0.0,
            }
        )
    ranked = pd.DataFrame(
        rows,
        columns=list(acts.columns)
        + [
            "n_risks",
            "current_R",
            "residual_R",
            "residual_band",
            "residual_unchanged",
            "risk_reduction",
            "urgency",
            "cost_weight",
            "priority",
        ],
    )
    if len(ranked):
        ranked = ranked.sort_values(
            ["priority", "current_R"], ascending=False, na_position="last"
        ).reset_index(drop=True)
        ranked.insert(0, "rank", range(1, len(ranked) + 1))
        for c in ("current_R", "residual_R"):
            ranked[c] = ranked[c].astype("Int64")

    reg = register(project, ws, rk, ranked)
    open_ = reg[reg.response == "OPEN"]
    if len(open_):
        v.errors.append(
            f"{len(open_)} risks in response bands have no action "
            f"(e.g. {open_.risk_id.head(3).tolist()}): add rows to "
            f"{ACTIONS_FILE} (`pievc actions --init` drafts them)"
        )
    return ranked, reg, v


# --------------------------------------------------------------------------- register
def _statement(project: Project, r: Mapping[Hashable, Any]) -> str:
    els = {(e.asset_id, e.element_id): e for e in project.elements}
    inds = {i.indicator_id: i for i in project.indicators}
    e, i = els.get((r["asset_id"], r["element_id"])), inds[r["indicator_id"]]
    fm = (e.failure_modes if e and e.failure_modes else "loss of function").lower()
    return f"{i.name} ({i.label()}) may cause {fm} at {r['element_name']}"


def register(
    project: Project, ws: pd.DataFrame, rk: pd.DataFrame, ranked: pd.DataFrame
) -> pd.DataFrame:
    """Owner risk-register export: one row per scored interaction, worst first."""
    ch = project.charter
    sc = Scoring(ch.scoring)
    dh = str(ch.decision_horizon)
    live = ranked[ranked.status != "rejected"] if len(ranked) else ranked
    by_row: dict[str, list[dict[Hashable, Any]]] = {}
    for a in live.to_dict("records"):
        for i in _split(a["row_ids"]):
            by_row.setdefault(i, []).append(a)
    els = {(e.asset_id, e.element_id): e for e in project.elements}
    out = []
    for r in rk.sort_values("worst_R", ascending=False).to_dict("records"):
        acts = by_row.get(r["row_id"], [])
        res = [
            r["worst_R"] if a.get("residual_unchanged") else a["residual_R"]
            for a in acts
            if not pd.isna(a["residual_R"])
        ]
        res = [x for x in res if not pd.isna(x)]
        res_R = int(min(res)) if res else None
        rb = sc.band(res_R)
        e = els.get((r["asset_id"], r["element_id"]))
        out.append(
            {
                "risk_id": r["row_id"],
                "asset_id": r["asset_id"],
                "asset_name": r["asset_name"],
                "element": r["element_name"],
                "element_category": r["element_category"],
                "hazard": r["hazard"],
                "indicator": r["indicator"],
                "risk_statement": _statement(project, r),
                "failure_modes": e.failure_modes if e else "",
                f"L_{dh}": r.get(f"L_{dh}"),
                "C": r["C"],
                f"R_{dh}": r.get(f"R_{dh}"),
                f"band_{dh}": r.get(f"band_{dh}"),
                "worst_R": r["worst_R"],
                "triage": r["triage"],
                "triage_period": r["triage_period"],
                "emerges": r["emerges"],
                "engineering": r["engineering"],
                "rationale": r["rationale"],
                "actions": ";".join(a["action_id"] for a in acts),
                "treatments": ";".join(sorted({a["treatment"] for a in acts})),
                "action_owners": ";".join(
                    sorted({a["owner"] for a in acts if a["owner"]})
                ),
                "residual_R": res_R,
                "residual_band": rb.label if rb else "",
                "response": ("covered" if acts else "OPEN")
                if r["needs_response"]
                else ("covered" if acts else "not required"),
                "assessment": ch.name,
                "scenario": ch.scenario,
                "assessed": dt.date.today().isoformat(),
            }
        )
    cols = [
        "risk_id",
        "asset_id",
        "asset_name",
        "element",
        "element_category",
        "hazard",
        "indicator",
        "risk_statement",
        "failure_modes",
        f"L_{dh}",
        "C",
        f"R_{dh}",
        f"band_{dh}",
        "worst_R",
        "triage",
        "triage_period",
        "emerges",
        "engineering",
        "rationale",
        "actions",
        "treatments",
        "action_owners",
        "residual_R",
        "residual_band",
        "response",
        "assessment",
        "scenario",
        "assessed",
    ]
    reg = pd.DataFrame(out, columns=cols)
    for c in (f"L_{dh}", "C", f"R_{dh}", "worst_R", "residual_R"):
        if c in reg:
            reg[c] = pd.array(reg[c].tolist(), dtype="Int64")
    return reg


def init_actions(
    project: Project, ws: pd.DataFrame, eng: pd.DataFrame | None = None
) -> int:
    """Draft one action per uncovered risk that needs a response (fields left blank)."""
    f = project.root / ACTIONS_FILE
    cur = load_actions(project)
    # A rejected action no longer covers its risks (the register shows them
    # OPEN), so they get a fresh draft.
    live = cur[cur.status.str.strip() != ActionStatus.REJECTED.value]
    covered = {i for ids in live.row_ids for i in _split(ids)}
    rk = risks(project, ws, eng)
    need = rk[rk.needs_response & ~rk.row_id.isin(covered)].sort_values(
        "worst_R", ascending=False
    )
    n0 = len(cur)
    taken = set(cur.action_id)
    new, k = [], n0
    for r in need.to_dict("records"):
        k += 1
        while f"A{k:02d}" in taken:
            k += 1
        new.append(
            {
                "action_id": f"A{k:02d}",
                "row_ids": r["row_id"],
                "title": f"Treat: {r['element_name']} x {r['indicator']}",
                "treatment": "",
                "owner": "",
                "cost_band": "",
                "timing": "",
                "status": "proposed",
                "residual_L": "",
                "residual_C": "",
                "co_benefits": "",
                "note": f"{r['triage']} (worst R {r['worst_R']})",
            }
        )
    if new or not f.exists():
        pd.concat(
            [cur, pd.DataFrame(new, columns=ACTION_COLUMNS)], ignore_index=True
        ).to_csv(f, index=False)
    return len(new)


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


__all__ = [
    "ACTIONS_FILE",
    "TREATMENTS",
    "TIMINGS",
    "STATUSES",
    "cover_bands",
    "risks",
    "load_actions",
    "evaluate",
    "register",
    "init_actions",
    "residual_matrix",
]
