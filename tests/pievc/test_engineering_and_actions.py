"""Load-versus-capacity analysis, the action plan and risk register, and the
engineering and handover gates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crc_sdk.pievc import (
    Project,
    ProjectError,
    ProjectFile,
    analyse_engineering,
    applicable_gates,
    build_profile,
    build_worksheet,
    check_engineering,
    check_gate,
    engineering_candidates,
    evaluate_actions,
    gate_state,
    init_actions,
    make_source,
    quantile,
    residual_matrix,
    score_worksheet,
    sign_gate,
    write_profile,
    write_review_template,
)
from crc_sdk.pievc._cli import main
from crc_sdk.pievc._engineering import CAP_COLUMNS

from ._render import render
from ._util import num, text
from .test_assessment import _make, _ready_charter, _set
from .test_pipeline import QS, WINDOWS

CAPACITIES = ProjectFile.CAPACITIES.value
REVIEW = ProjectFile.ENGINEERING_REVIEW.value
ACTIONS = ProjectFile.ACTIONS.value
Cell = str | int | float

R_RAIN = "WWTP01|E07|rx1day_100"  # site drainage x 24 h rain  -> VR method
R_HEAT = "WWTP01|E05|txmax_35"  # HVAC x Tmax                -> margin method (degC)
R_DAYS = "WWTP01|E09|hotdays_20"  # staff x hot days           -> VR not applicable


def _setup(
    tmp_path: Path, tier: str = "full"
) -> tuple[Project, pd.DataFrame, pd.DataFrame]:
    root = _make(tmp_path, tier=tier)
    df = pd.read_parquet(root / "hazard.parquet")
    extra = [
        {
            "variable": "hot_days",
            "scenario": "ssp585",
            "window_start": a,
            "window_end": b,
            "asset_id": "WWTP01",
            "q": q,
            "value": max(0.0, 10 + 5 * k - 6 * np.log(-np.log(q))),
        }
        for k, (a, b) in enumerate(WINDOWS)
        for q in QS
    ]
    pd.concat([df, pd.DataFrame(extra)], ignore_index=True).to_parquet(
        root / "hazard.parquet", index=False
    )
    _set(
        root,
        "indicators.yaml",
        lambda d: d["indicators"].append(
            {
                "indicator_id": "hotdays_20",
                "name": "More than 20 hot days",
                "parameter": "temperature",
                "hazard": "heat_days",
                "variable": "hot_days",
                "operator": ">",
                "threshold": 20,
                "units": "days",
            }
        ),
    )
    p = Project.load(root)
    curves: list[pd.DataFrame] = []
    prof, _ = build_profile(p, make_source(p.charter, p.root), curves_out=curves)
    write_profile(p, prof, "synthetic", curves)
    ws, _ = build_worksheet(p, prof)
    for rid, dim in (
        (R_RAIN, "C_service"),
        (R_HEAT, "C_service"),
        (R_DAYS, "C_safety"),
    ):
        ws.loc[ws.row_id == rid, dim] = 5
        ws.loc[ws.row_id == rid, "rationale"] = "test"
    ws = score_worksheet(p, ws)
    ws.to_parquet(p.worksheet_path, index=False)
    return p, ws, prof


def _caps(p: Project, rows: Sequence[Sequence[Cell]]) -> None:
    pd.DataFrame(rows, columns=CAP_COLUMNS).to_csv(p.root / CAPACITIES, index=False)


# ----------------------------------------------------------------------------- quantile
def test_quantile_inverts_gumbel_including_tail() -> None:
    mu, beta = 60.0, 12.0
    v = mu - beta * np.log(-np.log(np.array(QS)))
    for qt in (0.5, 0.99, 0.9998):  # last one beyond the sampled 0.999
        got, flags = quantile(QS, v, qt)
        assert got == pytest.approx(mu - beta * np.log(-np.log(qt)), rel=1e-6)
        assert ("extrapolated" in flags) == (qt > max(QS))


# -------------------------------------------------------------------------- engineering
def test_triage_selects_candidates(tmp_path: Path) -> None:
    p, ws, prof = _setup(tmp_path)
    assert (p.root / ProjectFile.HAZARD_CURVES.value).exists()
    triage = ws.set_index("row_id")["triage"]
    assert {text(triage[r]) for r in (R_RAIN, R_HEAT, R_DAYS)} == {"Medium"}
    cand = engineering_candidates(p, ws, prof)
    assert set(cand.row_id) == {R_RAIN, R_HEAT, R_DAYS}


def test_vr_margin_and_effective_return_period(tmp_path: Path) -> None:
    p, ws, prof = _setup(tmp_path)
    _caps(
        p,
        [
            ["WWTP01", "E07", "rx1day", 120, 100, "IDF 1:100 24 h", ""],
            ["WWTP01", "E05", "tx_max", 40, 50, "ASHRAE design", ""],
        ],
    )
    eng, notes = analyse_engineering(p, ws, prof)
    e = eng.set_index("row_id")

    def cell(row: str, column: str) -> float:
        return num(e.at[row, column])

    z100 = -np.log(-np.log(0.99))
    assert e.at[R_RAIN, "method"] == "vr"
    assert cell(R_RAIN, "vr_baseline") == pytest.approx(
        (60 + 12 * z100) / 120, rel=1e-4
    )  # 0.96
    assert cell(R_RAIN, "vr_2050") == pytest.approx(
        (70 + 12 * z100) / 120, rel=1e-4
    )  # 1.04
    assert cell(R_RAIN, "eff_rp_baseline") == pytest.approx(
        1 / (1 - np.exp(-np.exp(-(120 - 60) / 12))), rel=1e-3
    )  # ~149 y
    assert cell(R_RAIN, "eff_rp_baseline") > 100 > cell(R_RAIN, "eff_rp_2050")
    assert e.at[R_RAIN, "computed"] == "vulnerable"
    assert e.at[R_RAIN, "vulnerable_from"] == "2050"
    assert e.at[R_HEAT, "method"] == "margin"
    assert np.isnan(cell(R_HEAT, "vr_baseline"))
    assert cell(R_HEAT, "margin_baseline") == pytest.approx(
        31.85 + 2 * -np.log(-np.log(0.98)) - 40, abs=1e-3
    )  # -0.35 degC: marginal
    assert e.at[R_HEAT, "computed"] == "vulnerable"
    assert e.at[R_HEAT, "vulnerable_from"] == "2050"
    assert e.at[R_DAYS, "computed"] == "vr_not_applicable"
    assert e.at[R_DAYS, "conclusion"] == ""
    assert "simulation" in text(e.at[R_DAYS, "flags"])


def test_capacity_validation(tmp_path: Path) -> None:
    p, ws, prof = _setup(tmp_path)
    _caps(p, [["WWTP01", "E99", "rx1day", "lots", 1, "", ""]])
    with pytest.raises(ProjectError) as ex:
        analyse_engineering(p, ws, prof)
    msg = str(ex.value)
    assert "unknown element" in msg and "not a finite number" in msg and "> 1" in msg


def test_engineering_gate_needs_conclusions_and_downgrade_notes(tmp_path: Path) -> None:
    p, ws, prof = _setup(tmp_path)
    _caps(p, [["WWTP01", "E07", "rx1day", 120, 100, "IDF", ""]])
    eng, _ = analyse_engineering(p, ws, prof)
    errs, _ = check_engineering(p, eng)
    assert any(
        "without a conclusion" in x for x in errs
    )  # heat: no capacity; days: n/a
    write_review_template(p, eng)
    rv = pd.read_csv(p.root / REVIEW, dtype=str).fillna("")
    for rid, conclusion in (
        (R_HEAT, "vulnerable"),
        (R_DAYS, "uncertain"),
        (R_RAIN, "adequate"),
    ):
        rv.loc[rv.row_id == rid, "conclusion"] = conclusion
        rv.loc[rv.row_id == rid, "reviewer"] = "M. Eng"
    rv.to_csv(p.root / REVIEW, index=False)
    eng, _ = analyse_engineering(p, ws, prof)
    errs, _ = check_engineering(p, eng)
    assert len(errs) == 2 and all("needs a note" in x for x in errs)
    rv.loc[rv.row_id.isin([R_RAIN, R_DAYS]), "note"] = (
        "inlet control limits flow; staff plan"
    )
    rv.to_csv(p.root / REVIEW, index=False)
    eng, _ = analyse_engineering(p, ws, prof)
    assert check_engineering(p, eng)[0] == []
    assert eng.set_index("row_id").at[R_RAIN, "conclusion_source"] == "review"


def test_hlsg_has_no_engineering_gate(tmp_path: Path) -> None:
    p, ws, prof = _setup(tmp_path, tier="hlsg")
    assert "engineering" not in applicable_gates(p)
    assert gate_state(p, "engineering") == "n/a"
    with pytest.raises(ProjectError):
        sign_gate(p, "engineering", "x", override="y")
    r = check_gate(p, "handover")
    assert any("previous gate 'risk_matrix'" in e for e in r.errors)


# ------------------------------------------------------------------------------ actions
def _fill_actions(p: Project, edits: Mapping[str, Mapping[str, Cell]]) -> None:
    f = p.root / ACTIONS
    df = pd.read_csv(f, dtype=str).fillna("")
    for rid, vals in edits.items():
        for k, v in vals.items():
            df.loc[df.row_ids == rid, k] = str(v)
    df.to_csv(f, index=False)


def test_actions_priority_residual_and_register(tmp_path: Path) -> None:
    p, ws, prof = _setup(tmp_path)
    eng, _ = analyse_engineering(p, ws, prof)
    assert init_actions(p, ws, eng) == 3
    assert init_actions(p, ws, eng) == 0  # idempotent
    _, reg, v = evaluate_actions(p, ws, eng)
    assert any("treatment missing" in e for e in v.errors)
    _fill_actions(
        p,
        {
            R_RAIN: dict[str, Cell](
                treatment="retrofit",
                owner="Ops",
                cost_band="medium",
                timing="short",
                residual_L=2,
                residual_C=5,
            ),
            R_HEAT: dict[str, Cell](
                treatment="design_change",
                owner="Eng",
                cost_band="high",
                timing="long",
                residual_L=4,
                residual_C=3,
            ),
            R_DAYS: dict[str, Cell](
                treatment="accept", owner="HSE", cost_band="low", timing="immediate"
            ),
        },
    )
    ranked, reg, v = evaluate_actions(p, ws, eng)
    assert v.errors == []
    a = ranked.set_index("row_ids")
    # rain: worst R 4x5=20 -> residual 10; emerges 2050 (the decision horizon),
    # so urgency 2
    assert num(a.at[R_RAIN, "risk_reduction"]) == 10
    assert num(a.at[R_RAIN, "urgency"]) == 2
    assert num(a.at[R_RAIN, "priority"]) == pytest.approx(10 * 2 / 2)
    # heat: Medium already at baseline -> urgency 3; 'long' timing is flagged late
    assert num(a.at[R_HEAT, "urgency"]) == 3
    assert any("later than the risk" in w for w in v.warnings)
    # accept: residual = current, no reduction, priority 0, ranked last
    assert num(a.at[R_DAYS, "residual_R"]) == num(a.at[R_DAYS, "current_R"])
    assert ranked["row_ids"].iloc[-1] == R_DAYS
    r = reg.set_index("risk_id")
    assert r.at[R_RAIN, "residual_band"] == "Low"
    assert r.at[R_RAIN, "response"] == "covered"
    assert "surcharge" in text(r.at[R_RAIN, "risk_statement"])
    assert (reg.response == "OPEN").sum() == 0
    rm = residual_matrix(p, reg).set_index("band")
    assert num(rm.at["Medium", "before treatment"]) == 3
    assert num(rm.at["Low", "after treatment"]) == 1


def test_adequate_engineering_exempts_response_and_bad_actions_rejected(
    tmp_path: Path,
) -> None:
    p, ws, prof = _setup(tmp_path)
    _caps(p, [["WWTP01", "E07", "rx1day", 400, 100, "IDF", ""]])  # VR << 1
    eng, _ = analyse_engineering(p, ws, prof)
    assert eng.set_index("row_id").at[R_RAIN, "conclusion"] == "adequate"
    assert init_actions(p, ws, eng) == 2  # rain exempt
    pd.DataFrame(
        [
            {
                "action_id": "X1",
                "row_ids": "nope|E1|x",
                "treatment": "pray",
                "cost_band": "huge",
                "residual_L": 9,
            }
        ]
    ).to_csv(p.root / ACTIONS, index=False)
    _, reg, v = evaluate_actions(p, ws, eng)
    text = "\n".join(v.errors)
    for s in (
        "unknown row_id",
        "treatment 'pray'",
        "cost_band 'huge'",
        "residual_L",
        "have no action",
    ):
        assert s in text, s
    assert reg.set_index("risk_id").at[R_RAIN, "response"] == "not required"


# -------------------------------------------------------------------------- CLI + gates
def test_cli_end_to_end_and_handover_staleness(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p, ws, prof = _setup(tmp_path)
    root = str(p.root)
    _ready_charter(p.root)
    _caps(Project.load(root), [["WWTP01", "E07", "rx1day", 120, 100, "IDF", ""]])
    assert main(["engineer", root, "--init-review"]) == 0
    assert (p.out / "engineering.csv").exists()
    assert main(["actions", root, "--init"]) == 1  # drafted rows lack treatment
    p = Project.load(root)
    _fill_actions(
        p,
        {
            rid: dict[str, Cell](
                treatment="monitoring", owner="Ops", cost_band="low", timing="immediate"
            )
            for rid in (R_RAIN, R_HEAT, R_DAYS)
        },
    )
    assert main(["actions", root]) == 0
    reg = pd.read_csv(p.out / "risk_register.csv")
    assert {"risk_id", "risk_statement", "residual_band", "response"} <= set(
        reg.columns
    )
    render(root, gate="engineering")
    render(root, gate="handover")
    memo = (p.out / "reports" / "04_engineering_memo.md").read_text(encoding="utf-8")
    final = (p.out / "reports" / "05_final_report.md").read_text(encoding="utf-8")
    assert "Load vs capacity" in memo and "VR not applicable" in memo
    assert "Action plan (ranked)" in final and "Limitations register" in final
    # sign the chain with overrides, then change actions.csv -> handover goes stale
    for g in applicable_gates(p):
        sign_gate(p, g, "Tester", override="test")
    assert gate_state(p, "handover") == "signed"
    _fill_actions(p, {R_RAIN: {"owner": "Someone else"}})
    assert gate_state(p, "handover") == "stale"
    capsys.readouterr()
    main(["gate", root])
    out = capsys.readouterr().out
    assert "engineering" in out and "stale" in out
