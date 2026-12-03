"""End-to-end offline pipeline on a synthetic table hazard source."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from openpyxl import load_workbook

from crc_sdk.pievc import (
    Asset,
    CrcOpenSource,
    Project,
    ProjectError,
    build_profile,
    build_worksheet,
    init_project,
    make_source,
    validate,
)
from crc_sdk.pievc import export_workbook as export_xlsx
from crc_sdk.pievc import import_workbook as import_xlsx
from crc_sdk.pievc._cli import main

from ._util import num, text

Edits = Mapping[str, Mapping[str, str | int | float | None]]

QS = [
    0.01,
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
    0.98,
    0.99,
    0.995,
    0.998,
    0.999,
]
WINDOWS = [(2021, 2030), (2046, 2055), (2076, 2085)]


def _synthetic_table(path: Path, asset_ids: Iterable[str]) -> None:
    rows: list[dict[str, object]] = []
    shift = {"rx1day": 10.0, "tx_max": 2.0}
    base = {
        "rx1day": (60.0, 12.0),
        "tx_max": (305.0, 2.0),
    }  # tx_max in Kelvin like CRC Open
    for var, (mu, beta) in base.items():
        for k, (a, b) in enumerate(WINDOWS):
            for aid in asset_ids:
                for q in QS:
                    rows.append(
                        {
                            "variable": var,
                            "scenario": "ssp585",
                            "window_start": a,
                            "window_end": b,
                            "asset_id": aid,
                            "q": q,
                            "value": mu + k * shift[var] - beta * np.log(-np.log(q)),
                        }
                    )
    pd.DataFrame(rows).to_parquet(path, index=False)


@pytest.fixture
def project(tmp_path: Path) -> Project:
    root = init_project(tmp_path / "proj", "Test HLSG")
    ind = yaml.safe_load((root / "indicators.yaml").read_text(encoding="utf-8"))
    ind["indicators"] = [
        i for i in ind["indicators"] if i["indicator_id"] in ("rx1day_100", "txmax_35")
    ]
    (root / "indicators.yaml").write_text(yaml.safe_dump(ind), encoding="utf-8")
    _synthetic_table(root / "hazard.parquet", ["WWTP01"])
    ch = yaml.safe_load((root / "charter.yaml").read_text(encoding="utf-8"))
    ch["hazard"] = {"source": "table", "table_path": "hazard.parquet"}
    (root / "charter.yaml").write_text(yaml.safe_dump(ch), encoding="utf-8")
    return Project.load(root)


def _pipeline(p: Project) -> tuple[pd.DataFrame, pd.DataFrame]:
    prof, notes = build_profile(p, make_source(p.charter, p.root))
    ws, _ = build_worksheet(p, prof)
    return prof, ws


def test_init_refuses_overwrite(project: Project) -> None:
    with pytest.raises(ProjectError):
        init_project(project.root, "again")


def test_validation_catches_bad_inputs(project: Project) -> None:
    (project.root / "elements.csv").write_text(
        "asset_id,element_id,name,category,element_type\n"
        "NOPE,E1,x,physical,foundation\nWWTP01,E2,y,physical,unknown_type\n",
        encoding="utf-8",
    )
    with pytest.raises(ProjectError) as e:
        Project.load(project.root)
    msg = str(e.value)
    assert "unknown asset NOPE" in msg and "unknown_type" in msg


def test_profile_likelihoods_increase_with_horizon(project: Project) -> None:
    prof, _ = _pipeline(project)
    r = prof[prof.indicator_id == "rx1day_100"].set_index("period")
    p_annual = [num(r.loc[p, "p_annual"]) for p in ("baseline", "2050", "2080")]
    assert p_annual == sorted(p_annual) and len(set(p_annual)) == 3
    assert "baseline proxy" in text(r.loc["baseline", "flags"])
    t = prof[prof.indicator_id == "txmax_35"].set_index("period")
    assert "K->degC" in text(t.loc["2050", "flags"])
    assert num(t.loc["baseline", "median"]) == pytest.approx(
        305 - 273.15 - 2 * np.log(np.log(2)), abs=1e-6
    )
    assert prof.likelihood.notna().all()


def test_worksheet_shape_and_prescreen(project: Project) -> None:
    _, ws = _pipeline(project)
    assert len(ws) == len(project.elements) * len(project.indicators)
    hvac_rain = ws[(ws.element_type == "hvac") & (ws.hazard == "extreme_rainfall")]
    assert (hvac_rain.exposure == "N").all() and (
        hvac_rain.status == "screened_out"
    ).all()
    assert validate(project, ws).ok


def _edit(path: Path, out: Path, edits: Edits) -> None:
    wb = load_workbook(path)
    sh = wb["Worksheet"]
    ix = {c.value: i + 1 for i, c in enumerate(sh[1])}
    for r in range(2, sh.max_row + 1):
        rid = str(sh.cell(r, ix["row_id"]).value)
        for k, v in edits.get(rid, {}).items():
            sh.cell(r, ix[k]).value = v
    wb.save(out)


RID = "WWTP01|E03|rx1day_100"


def test_roundtrip_applies_scores_and_enforces_rationale(
    project: Project, tmp_path: Path
) -> None:
    prof, ws = _pipeline(project)
    xl = export_xlsx(project, ws, prof, tmp_path / "ws.xlsx")
    _edit(xl, tmp_path / "bad.xlsx", {RID: {"C_service": 6}})
    res = import_xlsx(project, tmp_path / "bad.xlsx", ws)
    assert not res.ok and any("without rationale" in e for e in res.validation.errors)

    _edit(
        xl,
        tmp_path / "good.xlsx",
        {
            RID: {
                "C_service": 6,
                "C_safety": 3,
                "rationale": "Flooded switchgear stops plant.",
            }
        },
    )
    res = import_xlsx(project, tmp_path / "good.xlsx", ws)
    assert res.ok, res.validation.errors
    assert res.worksheet is not None
    row = res.worksheet.set_index("row_id").loc[RID]
    assert row["C"] == 6 and row["status"] == "scored"
    for p in project.charter.period_labels():
        assert row[f"R_{p}"] == row[f"L_{p}"] * 6
    assert row["triage"] in ("Low", "Medium", "High")


def test_invalid_consequence_value_rejected(project: Project, tmp_path: Path) -> None:
    prof, ws = _pipeline(project)
    xl = export_xlsx(project, ws, prof, tmp_path / "ws.xlsx")
    _edit(xl, tmp_path / "e.xlsx", {RID: {"C_service": 9, "rationale": "x"}})
    res = import_xlsx(project, tmp_path / "e.xlsx", ws)
    assert any("outside 0-7" in e for e in res.validation.errors)


def test_conflict_detected_when_both_sides_change(
    project: Project, tmp_path: Path
) -> None:
    prof, ws = _pipeline(project)
    xl = export_xlsx(project, ws, prof, tmp_path / "ws.xlsx")
    # another workbook round lands first
    _edit(xl, tmp_path / "a.xlsx", {RID: {"C_service": 5, "rationale": "A"}})
    canon = import_xlsx(project, tmp_path / "a.xlsx", ws).worksheet
    assert canon is not None
    # stale workbook from the same export edits the same cells differently
    _edit(xl, tmp_path / "b.xlsx", {RID: {"C_service": 3, "rationale": "B"}})
    res = import_xlsx(project, tmp_path / "b.xlsx", canon)
    assert not res.ok and len(res.conflicts) == 2


def test_structural_changes_rejected(project: Project, tmp_path: Path) -> None:
    prof, ws = _pipeline(project)
    xl = export_xlsx(project, ws, prof, tmp_path / "ws.xlsx")
    wb = load_workbook(xl)
    wb["Worksheet"].delete_rows(3)
    wb.save(tmp_path / "s.xlsx")
    res = import_xlsx(project, tmp_path / "s.xlsx", ws)
    assert not res.ok and res.structural


def test_rebuild_carries_human_inputs(project: Project, tmp_path: Path) -> None:
    prof, ws = _pipeline(project)
    ws.loc[ws.row_id == RID, "C_service"] = 4
    ws.loc[ws.row_id == RID, "rationale"] = "kept"
    ws2, notes = build_worksheet(project, prof, previous=ws)
    row = ws2.set_index("row_id").loc[RID]
    assert row["C_service"] == 4 and row["rationale"] == "kept"


def test_cli_end_to_end(project: Project, capsys: pytest.CaptureFixture[str]) -> None:
    d = str(project.root)
    assert main(["check", d]) == 0
    assert main(["profile", d]) == 0
    assert main(["worksheet", d]) == 0
    assert (project.root / "outputs" / "worksheet.xlsx").exists()
    assert main(["triage", d]) == 0
    log = (
        (project.root / "manifest.jsonl")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    assert len(log) == 3


@pytest.mark.skipif(
    os.environ.get("CRC_SDK_NETWORK_TESTS") != "1",
    reason="live CRC Open read; set CRC_SDK_NETWORK_TESTS=1",
)
def test_crc_open_live_point() -> None:
    src = CrcOpenSource()
    w = src.windows("rx1day", "ssp585")[0]
    df = src.quantiles(
        [Asset(asset_id="a", lat=49.28, lon=-123.12)],
        "rx1day",
        "ssp585",
        w,
        [0.5, 0.99],
    )
    assert len(df) == 2 and (df.value > 0).all()
