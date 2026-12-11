"""Element library, likelihood sensitivity, data-sufficiency findings, gates and
reports."""

from __future__ import annotations

import io
import shutil
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml
from openpyxl import load_workbook

from crc_sdk.pievc import (
    Asset,
    Project,
    ProjectError,
    Scoring,
    ScoringSpec,
    Tier,
    build_profile,
    check_gate,
    expand_elements,
    gate_state,
    init_project,
    limitations,
    load_library,
    make_source,
    sign_gate,
    workshops,
    write_profile,
)
from crc_sdk.pievc import assess_sufficiency as assess
from crc_sdk.pievc._cli import main
from crc_sdk.pievc._project import h3_cell, h3_ring

from ._render import render
from .test_pipeline import _edit, _synthetic_table

LAT, LON = 49.20, -123.10

YamlDoc = dict[str, Any]


def _set(root: Path, fname: str, fn: Callable[[YamlDoc], object]) -> None:
    d = yaml.safe_load((root / fname).read_text(encoding="utf-8"))
    fn(d)
    (root / fname).write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")


def _make(tmp_path: Path, tier: str = "hlsg", ring_values: float | None = None) -> Path:
    root = init_project(tmp_path / "proj", "Assessment test", tier=tier)
    _set(
        root,
        "indicators.yaml",
        lambda d: d.update(
            indicators=[
                i
                for i in d["indicators"]
                if i["indicator_id"] in ("rx1day_100", "txmax_35")
            ]
        ),
    )
    _synthetic_table(root / "hazard.parquet", ["WWTP01"])
    if ring_values is not None:  # add neighbouring-cell rows keyed by h3_r5
        df = pd.read_parquet(root / "hazard.parquet")
        extra: list[pd.DataFrame] = []
        for c in h3_ring(h3_cell(LAT, LON)):
            sub = df[df.asset_id == "WWTP01"].copy()
            sub.loc[sub.variable == "rx1day", "value"] += ring_values
            sub = sub.drop(columns="asset_id").assign(h3_r5=c)
            extra.append(sub)
        pd.concat([df.assign(h3_r5=None)] + extra, ignore_index=True).to_parquet(
            root / "hazard.parquet", index=False
        )

    def ch(d: YamlDoc) -> None:
        d["hazard"] = {"source": "table", "table_path": "hazard.parquet"}
        d["sufficiency"] = {"spatial_ring": ring_values is not None}

    _set(root, "charter.yaml", ch)
    return root


def _ready_charter(root: Path) -> None:
    def ch(d: YamlDoc) -> None:
        d["owner"] = "Test Utility"
        d["team"][0]["name"] = "A. Lead"
        d["tier_rationale"] = "single critical asset"
        d["mandate"] = "Climate Lens"

    _set(root, "charter.yaml", ch)


# ----------------------------------------------------------------------------- elements
def test_library_types_all_in_template_matrix() -> None:
    lib = load_library()
    tpl = resources.files("crc_sdk.pievc") / "templates" / "exposure_matrix.csv"
    mx = pd.read_csv(io.StringIO(tpl.read_text(encoding="utf-8"))).set_index(
        "element_type"
    )
    used = {e["element_type"] for els in lib.values() for e in els}
    assert used <= set(mx.index), used - set(mx.index)
    assert all(len({e["element_id"] for e in els}) == len(els) for els in lib.values())


def test_expand_elements_tiers_and_unknown_type() -> None:
    lib = load_library()
    assets = [
        Asset(asset_id="B1", lat=0, lon=0, asset_type="bridge"),
        Asset(asset_id="X1", lat=0, lon=0, asset_type="spaceport"),
    ]
    full, notes = expand_elements(assets, None, lib, Tier.FULL)
    hl, _ = expand_elements(assets, None, lib, Tier.HLSG)
    assert len(full) == len(lib["bridge"]) and 0 < len(hl) < len(full)
    assert any("spaceport" in n for n in notes)
    again, _ = expand_elements(assets, full, lib, Tier.FULL)
    assert len(again) == len(full)  # idempotent for assets that have elements


def test_cli_elements_adds_rows_for_new_asset(tmp_path: Path) -> None:
    root = _make(tmp_path, tier="full")
    with (root / "assets.csv").open("a", encoding="utf-8") as f:
        f.write("BR1,River bridge,49.3,-123.0,bridge,operations,1975,S6,2060,\n")
    assert main(["elements", str(root)]) == 0
    p = Project.load(root)
    assert sum(e.asset_id == "BR1" for e in p.elements) == len(load_library()["bridge"])


# -------------------------------------------------------------------------- sensitivity
def test_temporal_and_edge_sensitivity_bracket_score(tmp_path: Path) -> None:
    root = _make(tmp_path, tier="full")
    p = Project.load(root)
    prof, notes = build_profile(p, make_source(p.charter, root))
    assert any("temporal" in n for n in notes)
    ok = prof.dropna(subset=["likelihood"])
    assert (ok.likelihood_lo <= ok.likelihood).all() and (
        ok.likelihood <= ok.likelihood_hi
    ).all()
    assert (ok.p_lo <= ok.p_annual + 1e-12).all() and (
        ok.p_annual <= ok.p_hi + 1e-12
    ).all()
    # synthetic rx1day rises 10 mm per window, so neighbouring windows move the
    # probability
    r = ok[(ok.indicator_id == "rx1day_100") & (ok.period == "2050")].iloc[0]
    assert r.p_lo < r.p_annual < r.p_hi


def test_hlsg_skips_temporal_by_default(tmp_path: Path) -> None:
    root = _make(tmp_path, tier="hlsg")
    p = Project.load(root)
    prof, _ = build_profile(p, make_source(p.charter, root))
    assert not prof["sensitivity"].str.contains("time").any()
    assert (prof.p_lo == prof.p_annual).all()


def test_spatial_ring_sensitivity(tmp_path: Path) -> None:
    root = _make(tmp_path, ring_values=25.0)  # neighbouring cells much wetter
    p = Project.load(root)
    prof, notes = build_profile(p, make_source(p.charter, root))
    r = prof[(prof.indicator_id == "rx1day_100") & (prof.period == "baseline")].iloc[0]
    assert "space" in r.sensitivity and r.likelihood_hi > r.likelihood
    assert any("6 neighbouring H3 cells" in n for n in notes)


# -------------------------------------------------------------------------- sufficiency
def _profile(root: Path) -> tuple[Project, pd.DataFrame]:
    p = Project.load(root)
    src = make_source(p.charter, root)
    prof, _ = build_profile(p, src)
    write_profile(p, prof, src.data_version())
    return p, prof


def test_units_and_coverage_blockers_and_dispositions(tmp_path: Path) -> None:
    root = _make(tmp_path)
    _set(
        root,
        "indicators.yaml",
        lambda d: d["indicators"].extend(
            [
                {
                    "indicator_id": "heat_f",
                    "name": "x",
                    "parameter": "temperature",
                    "hazard": "extreme_heat",
                    "variable": "tx_max",
                    "operator": ">",
                    "threshold": 95,
                    "units": "degF",
                },
                {
                    "indicator_id": "wind_x",
                    "name": "w",
                    "parameter": "wind",
                    "hazard": "high_wind",
                    "variable": "wind_max_daily_max",
                    "operator": ">",
                    "threshold": 20,
                    "units": "m/s",
                },
            ]
        ),
    )
    p, prof = _profile(root)
    f = {x.finding_id: x for x in assess(p, prof)}
    # degF converts to the canonical degC, so it is noted, not blocking
    assert f["units:heat_f"].severity == "info"
    assert not f["units:heat_f"].blocking
    assert "scored as 35 degC" in f["units:heat_f"].message
    assert f["coverage:WWTP01/wind_x"].blocking  # not in the synthetic table
    assert f["baseline:project"].severity == "limitation"
    assert f["hazard_coverage:wildfire"].severity == "info"

    assert main(["sufficiency", str(root), "--init-decisions"]) == 0
    dec = pd.read_csv(root / "sufficiency_decisions.csv", dtype=str).fillna("")
    wind = dec.finding_id == "coverage:WWTP01/wind_x"
    dec.loc[wind, "disposition"] = "acquire_data"
    dec.to_csv(root / "sufficiency_decisions.csv", index=False)
    f = {x.finding_id: x for x in assess(p, prof)}
    assert f["coverage:WWTP01/wind_x"].blocking  # acquire_data keeps blocking
    dec.loc[wind, ["disposition", "note"]] = ["log_limitation", "no wind data at site"]
    dec.to_csv(root / "sufficiency_decisions.csv", index=False)
    f = {x.finding_id: x for x in assess(p, prof)}
    assert not f["coverage:WWTP01/wind_x"].blocking
    lim = limitations(list(f.values()))
    assert "coverage:WWTP01/wind_x" in set(lim.finding_id)

    dec.loc[0, "disposition"] = "maybe"
    dec.to_csv(root / "sufficiency_decisions.csv", index=False)
    with pytest.raises(ProjectError):
        assess(p, prof)


def test_design_threshold_severity_depends_on_tier(tmp_path: Path) -> None:
    for tier, sev in (("hlsg", "info"), ("full", "limitation")):
        root = _make(tmp_path / tier, tier=tier)
        p, prof = _profile(root)
        f = {x.finding_id: x for x in assess(p, prof)}
        assert f["design_threshold:WWTP01"].severity == sev


# ----------------------------------------------------------------------------- criteria
def test_consequence_criteria_merge_and_xlsx(tmp_path: Path) -> None:
    s = Scoring(
        ScoringSpec(
            consequence_criteria={"financial": {3: "Custom 3"}},
            consequence_dimensions=["safety", "financial", "reputation"],
        )
    )
    c = s.criteria()
    assert c["financial"][3] == "Custom 3" and c["safety"][0] == "No injury"
    assert (
        c["reputation"][7] == "Extreme / catastrophic"
    )  # falls back to generic labels
    root = _make(tmp_path)
    assert main(["profile", str(root)]) == 0 and main(["worksheet", str(root)]) == 0
    wb = load_workbook(root / "outputs" / "worksheet.xlsx")
    assert "Consequence Criteria" in wb.sheetnames
    prompts = [
        dv.prompt for dv in wb["Worksheet"].data_validations.dataValidation if dv.prompt
    ]
    assert any("No injury" in pr for pr in prompts)


# -------------------------------------------------------------------------------- gates
def test_gate_sequence_signing_and_staleness(tmp_path: Path) -> None:
    root = _make(tmp_path)
    p = Project.load(root)
    assert gate_state(p, "charter") == "not ready"
    with pytest.raises(ProjectError):
        sign_gate(p, "charter", "Owner")
    _ready_charter(root)
    p = Project.load(root)
    assert check_gate(p, "charter").ready
    sign_gate(p, "charter", "Owner", "Sponsor")
    assert gate_state(p, "charter") == "signed"
    assert check_gate(p, "definition").ready
    sign_gate(p, "definition", "Owner")

    # data sufficiency needs a current profile
    assert not check_gate(p, "data_sufficiency").ready
    _profile(root)
    assert check_gate(p, "data_sufficiency").ready
    sign_gate(p, "data_sufficiency", "Analyst")

    # edits to inputs make signed gates stale
    _set(root, "charter.yaml", lambda d: d.update(description="changed"))
    p = Project.load(root)
    assert gate_state(p, "charter") == "stale"
    assert "previous gate 'charter' is stale" in check_gate(p, "definition").errors[0]


def test_override_is_recorded(tmp_path: Path) -> None:
    root = _make(tmp_path)
    p = Project.load(root)
    e = sign_gate(p, "charter", "Owner", override="kick-off before team confirmed")
    assert e["override"] and e["open_errors"]
    assert gate_state(p, "charter") == "signed"


def test_full_tier_worksheet_requires_sufficiency_signoff(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _make(tmp_path, tier="full")
    assert main(["profile", str(root)]) == 0
    assert main(["worksheet", str(root)]) == 2
    assert "Data Sufficiency Sign-Off" in capsys.readouterr().err
    assert main(["worksheet", str(root), "--force"]) == 0


def test_risk_matrix_gate_and_workshop_log(tmp_path: Path) -> None:
    root = _make(tmp_path)
    _ready_charter(root)
    p = Project.load(root)
    sign_gate(p, "charter", "O")
    sign_gate(p, "definition", "O")
    main(["profile", str(root)])
    sign_gate(p, "data_sufficiency", "A")
    main(["worksheet", str(root)])
    r = check_gate(p, "risk_matrix")
    assert any("awaiting Consequence" in e for e in r.errors)

    ws = pd.read_parquet(p.worksheet_path)
    edits: dict[str, dict[str, str | int | float | None]] = {
        str(rid): {"C_service": 3, "rationale": "scored in test"}
        for rid in ws[ws.exposure == "Y"].row_id
    }
    _edit(p.xlsx_path, tmp_path / "w1.xlsx", edits)
    assert (
        main(
            [
                "import",
                str(root),
                str(tmp_path / "w1.xlsx"),
                "--session",
                "Workshop 1",
                "--participants",
                "Eng A; Ops B",
            ]
        )
        == 0
    )
    assert workshops(p)[0]["participants"] == ["Eng A", "Ops B"]
    assert check_gate(p, "risk_matrix").ready
    sign_gate(p, "risk_matrix", "Lead")
    assert gate_state(p, "risk_matrix") == "signed"

    # a profile rebuilt from changed indicators makes the worksheet's L stale
    _set(root, "indicators.yaml", lambda d: d["indicators"][0].update(threshold=80))
    main(["profile", str(root)])
    p = Project.load(root)
    assert gate_state(p, "risk_matrix") == "stale"
    assert any(
        "differs from a rebuild" in e for e in check_gate(p, "risk_matrix").errors
    )


# ------------------------------------------------------------------------------ reports
def test_reports_render(tmp_path: Path) -> None:
    root = _make(tmp_path)
    main(["profile", str(root)])
    main(["worksheet", str(root)])
    render(root, docx=True)
    rep = root / "outputs" / "reports"
    texts = {f.stem: f.read_text(encoding="utf-8") for f in rep.glob("*.md")}
    # hlsg: no engineering memo (gate not applicable); the final report renders
    assert set(texts) == {
        "00_charter",
        "01_boundary_memo",
        "02_data_sufficiency",
        "03_risk_assessment",
        "05_final_report",
    }
    assert "RACI" in texts["00_charter"] and "Not yet signed" in texts["00_charter"]
    assert "Out of scope" in texts["01_boundary_memo"]
    assert "Limitations register" in texts["02_data_sufficiency"]
    assert "Likelihood × Consequence" in texts["03_risk_assessment"]
    if shutil.which("pandoc"):
        assert (rep / "00_charter.docx").exists()
