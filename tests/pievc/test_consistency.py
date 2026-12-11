"""Consistency between saved outputs and their inputs: worksheet drift at the
risk gate, hazard identity, staged profile writes, per-risk residuals, the table
source index and invalid workbook imports."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crc_sdk.pievc import (
    Asset,
    Project,
    ProjectFile,
    TableSource,
    Window,
    analyse_engineering,
    check_gate,
    evaluate_actions,
    export_workbook,
    gate_state,
    import_workbook,
    init_actions,
    profile_is_current,
    sign_gate,
    write_profile,
)
from crc_sdk.pievc._cli import main
from crc_sdk.pievc._portfolio import OVERRIDES_FILE

from .test_engineering_and_actions import R_DAYS, R_HEAT, R_RAIN, _setup
from .test_pipeline import RID, _edit
from .test_portfolio import _worksheet
from .test_portfolio import root as root  # noqa: F401  (portfolio project fixture)


def _drift_errors(p: Project) -> list[str]:
    return [e for e in check_gate(p, "risk_matrix").errors if "differs" in e]


def test_gate_refuses_a_worksheet_built_from_an_older_exposure_matrix(
    tmp_path: Path,
) -> None:
    p, ws, _ = _setup(tmp_path, tier="hlsg")
    assert _drift_errors(p) == []
    matrix = pd.read_csv(p.root / "exposure_matrix.csv")
    assert matrix.set_index("element_type").at["hvac", "extreme_rainfall"] == "N"
    matrix.loc[matrix.element_type == "hvac", "extreme_rainfall"] = "Y"
    matrix.to_csv(p.root / "exposure_matrix.csv", index=False)
    p = Project.load(p.root)
    errors = _drift_errors(p)
    assert errors and "exposure" in errors[0]


def test_gate_refuses_a_worksheet_that_misses_an_override(root: Path) -> None:  # noqa: F811
    p, arch, ws = _worksheet(root)
    rid = "WWTP02|DRN|rx1day_100"
    pd.DataFrame([{"row_id": rid, "C_service": "1", "rationale": "bypass"}]).to_csv(
        p.root / OVERRIDES_FILE, index=False
    )
    errors = _drift_errors(Project.load(root))
    assert errors and rid in errors[0]
    assert main(["worksheet", str(root)]) == 0
    assert _drift_errors(Project.load(root)) == []


def test_replacing_the_hazard_table_makes_the_profile_stale(tmp_path: Path) -> None:
    p, _, _ = _setup(tmp_path)
    assert profile_is_current(p)
    sign_gate(p, "charter", "x", override="test")
    sign_gate(p, "definition", "x", override="test")
    sign_gate(p, "data_sufficiency", "x", override="test")
    assert gate_state(p, "data_sufficiency") == "signed"
    table = p.root / "hazard.parquet"
    df = pd.read_parquet(table)
    df["value"] = df["value"] + 50
    df.to_parquet(table, index=False)
    assert not profile_is_current(p)
    assert gate_state(p, "data_sufficiency") == "stale"


def test_failed_profile_write_keeps_the_previous_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p, _, prof = _setup(tmp_path)
    before = p.profile_path.read_bytes()
    curves = pd.read_parquet(p.root / ProjectFile.HAZARD_CURVES.value)
    original: Callable[..., None] = pd.DataFrame.to_parquet
    calls = {"n": 0}

    def fail_second(self: pd.DataFrame, *a: object, **k: object) -> None:
        calls["n"] += 1
        if calls["n"] == 2:  # the curves file, after the profile
            raise OSError("disk full")
        original(self, *a, **k)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_second)
    changed = prof.assign(p_annual=prof.p_annual / 2)
    with pytest.raises(OSError):
        write_profile(p, changed, "synthetic", [curves])
    monkeypatch.undo()
    assert p.profile_path.read_bytes() == before
    assert profile_is_current(p)
    assert not list(p.out.glob(".*.tmp"))


def test_engineering_refuses_curves_from_another_generation(tmp_path: Path) -> None:
    p, ws, prof = _setup(tmp_path)
    path = p.root / ProjectFile.HAZARD_CURVES.value
    curves = pd.read_parquet(path)
    curves.assign(value=curves.value + 1).to_parquet(path, index=False)
    pd.DataFrame(
        [["WWTP01", "E07", "rx1day", 120, 100, "IDF", ""]],
        columns=[
            "asset_id",
            "element_id",
            "variable",
            "capacity",
            "design_return_period",
            "basis",
            "note",
        ],
    ).to_csv(p.root / ProjectFile.CAPACITIES.value, index=False)
    with pytest.raises(Exception, match="current climate profile"):
        analyse_engineering(p, ws, prof)


def test_accept_keeps_each_linked_risk_at_its_own_score(tmp_path: Path) -> None:
    p, ws, prof = _setup(tmp_path)
    eng, _ = analyse_engineering(p, ws, prof)
    init_actions(p, ws, eng)
    path = p.root / ProjectFile.ACTIONS.value
    pd.DataFrame(
        [
            {
                "action_id": "A1",
                "row_ids": f"{R_RAIN};{R_HEAT}",
                "treatment": "accept",
                "owner": "Ops",
                "cost_band": "low",
                "timing": "immediate",
            },
            {
                "action_id": "A2",
                "row_ids": R_DAYS,
                "treatment": "accept",
                "owner": "Ops",
                "cost_band": "low",
                "timing": "immediate",
            },
        ]
    ).to_csv(path, index=False)
    ranked, reg, _ = evaluate_actions(p, ws, eng)
    r = reg.set_index("risk_id")
    assert r.at[R_RAIN, "residual_R"] == r.at[R_RAIN, "worst_R"] == 20
    assert r.at[R_HEAT, "residual_R"] == r.at[R_HEAT, "worst_R"] == 35
    a1 = ranked.set_index("action_id").loc["A1"]
    assert a1["residual_R"] == 35 and bool(a1["residual_unchanged"])


def test_table_source_prefers_asset_rows_and_scales(tmp_path: Path) -> None:
    q = np.array([0.1, 0.5, 0.9])
    n = 8000
    ids = [f"A{i}" for i in range(n)]
    rows = pd.DataFrame(
        {
            "variable": "rx1day",
            "scenario": "ssp585",
            "window_start": 2021,
            "window_end": 2030,
            "asset_id": np.repeat(ids, len(q)),
            "h3_r5": None,
            "q": np.tile(q, n),
            "value": np.tile([10.0, 20.0, 30.0], n),
        }
    )
    cell = pd.DataFrame(
        {
            "variable": "rx1day",
            "scenario": "ssp585",
            "window_start": 2021,
            "window_end": 2030,
            "asset_id": None,
            "h3_r5": "8528de8ffffffff",
            "q": q,
            "value": [1.0, 2.0, 3.0],
        }
    )
    path = tmp_path / "hazard.parquet"
    pd.concat([rows, cell], ignore_index=True).to_parquet(path, index=False)
    source = TableSource(path)
    assets = [
        Asset(asset_id=i, lat=49.2, lon=-123.1, h3_r5="8528de8ffffffff") for i in ids
    ]
    assets.append(
        Asset(asset_id="cell-only", lat=49.2, lon=-123.1, h3_r5="8528de8ffffffff")
    )
    start = time.perf_counter()
    out = source.quantiles(assets, "rx1day", "ssp585", Window(2021, 2030), list(q))
    elapsed = time.perf_counter() - start
    by = out.groupby("asset_id")
    assert by.get_group("A0").value.tolist() == [10.0, 20.0, 30.0]
    assert by.get_group("cell-only").value.tolist() == [1.0, 2.0, 3.0]
    assert elapsed < 5.0, elapsed


def test_import_returns_validation_for_values_that_cannot_be_scored(
    tmp_path: Path,
) -> None:
    p, ws, prof = _setup(tmp_path, tier="hlsg")
    xl = export_workbook(p, ws, prof)
    _edit(xl, tmp_path / "bad.xlsx", {RID: {"C_service": 2.5, "rationale": "x"}})
    res = import_workbook(p, tmp_path / "bad.xlsx", ws)
    assert not res.ok and res.worksheet is None
    assert any(RID in e and "C_service" in e for e in res.validation.errors)


def test_failed_publish_restores_the_previous_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from crc_sdk.pievc import _profile

    p, _, prof = _setup(tmp_path)
    curves_path = p.root / ProjectFile.HAZARD_CURVES.value
    before = {
        path: path.read_bytes()
        for path in (p.profile_path, curves_path, p.out / _profile.META_FILE)
    }
    real_replace = os.replace

    def fail_on_meta(src: str | Path, dst: str | Path) -> None:
        # Fail moving the new metadata in; the rollback's own moves succeed.
        if Path(dst).name == _profile.META_FILE and Path(src).suffix == ".tmp":
            raise OSError("disk full")
        real_replace(src, dst)

    monkeypatch.setattr("crc_sdk.pievc._profile.os.replace", fail_on_meta)
    with pytest.raises(OSError):
        write_profile(p, prof.assign(p_annual=prof.p_annual / 2), "synthetic", None)
    monkeypatch.undo()
    assert {path: path.read_bytes() for path in before} == before
    assert profile_is_current(p)
    assert not [f for f in p.root.rglob(".*") if f.suffix in {".tmp", ".bak"}]


def test_first_crc_open_read_is_pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    from crc_sdk.pievc._hazard import CrcOpenSource

    seen: list[object] = []
    source = CrcOpenSource()

    def period(variable: str, scenario: str, window: Window) -> object:
        source._release = "release-1"  # type: ignore[assignment]
        return None

    class Stop(Exception):
        pass

    def client() -> object:
        seen.append(source._release)
        raise Stop

    monkeypatch.setattr(source, "_period", period)
    monkeypatch.setattr(source, "_src", client)
    asset = Asset(asset_id="A", lat=49.2, lon=-123.1)
    with pytest.raises(Stop):
        source.quantiles([asset], "rx1day", "ssp585", Window(2021, 2030), [0.5])
    assert seen == ["release-1"]
