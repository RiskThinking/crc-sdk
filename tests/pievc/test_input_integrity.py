"""Input integrity: signing and publishing from an unchanged snapshot, threshold
and table units, HLSG engineering results, workbook context, the hazard cache
key, capacity values and exact identifiers in CSV inputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crc_sdk.pievc import (
    Asset,
    Project,
    ProjectError,
    TableSource,
    Window,
    build_profile,
    export_workbook,
    import_workbook,
    make_source,
    sign_gate,
    write_profile,
)
from crc_sdk.pievc._actions import risks
from crc_sdk.pievc._cli import main
from crc_sdk.pievc._engineering import load_capacities
from crc_sdk.pievc._hazard import CachedSource
from crc_sdk.pievc._project import h3_cell

from .test_assessment import _set
from .test_engineering_and_actions import R_RAIN, _caps, _setup
from .test_pipeline import _edit


# --------------------------------------------------------------------------- snapshot
def test_sign_refuses_inputs_changed_on_disk_after_load(tmp_path: Path) -> None:
    p, _, _ = _setup(tmp_path)
    _set(p.root, "charter.yaml", lambda d: d.update(owner=""))
    with pytest.raises(ProjectError, match="charter.yaml changed on disk"):
        sign_gate(p, "charter", "x")
    with pytest.raises(ProjectError, match="charter.yaml changed on disk"):
        sign_gate(p, "charter", "x", override="test")  # an override is no way round


def test_profile_refuses_inputs_changed_in_memory(tmp_path: Path) -> None:
    p, _, _ = _setup(tmp_path)
    p.indicators[0].threshold = 150
    src = make_source(p.charter, p.root)
    prof, _ = build_profile(p, src)
    with pytest.raises(ProjectError, match="indicators.yaml changed in memory"):
        write_profile(p, prof, src.data_version())


# --------------------------------------------------------------------------- units
def _likelihoods(root: Path) -> list[int]:
    p = Project.load(root)
    prof, _ = build_profile(p, make_source(p.charter, p.root, cache=False))
    rain = prof[(prof.asset_id == "WWTP01") & (prof.indicator_id == "rx1day_100")]
    return [int(x) for x in rain.sort_values("period").likelihood]


def test_threshold_units_are_converted(tmp_path: Path) -> None:
    p, _, _ = _setup(tmp_path)
    in_mm = _likelihoods(p.root)

    def to_cm(d: dict[str, list[dict[str, object]]]) -> None:
        for i in d["indicators"]:
            if i["indicator_id"] == "rx1day_100":
                i.update(threshold=10, units="cm")

    _set(p.root, "indicators.yaml", to_cm)
    assert _likelihoods(p.root) == in_mm


def test_incompatible_threshold_units_are_rejected(tmp_path: Path) -> None:
    p, _, _ = _setup(tmp_path)

    def to_degc(d: dict[str, list[dict[str, object]]]) -> None:
        for i in d["indicators"]:
            if i["indicator_id"] == "rx1day_100":
                i.update(units="degC")

    _set(p.root, "indicators.yaml", to_degc)
    with pytest.raises(ProjectError, match="rx1day_100: threshold units 'degC'"):
        Project.load(p.root)


def test_table_values_are_converted_from_their_units(tmp_path: Path) -> None:
    p, _, _ = _setup(tmp_path)
    df = pd.read_parquet(p.root / "hazard.parquet")
    rain = df.variable == "rx1day"
    cm = df.assign(value=np.where(rain, df.value / 10, df.value))
    cm["units"] = np.where(rain, "cm", "")
    cm.to_parquet(tmp_path / "cm.parquet", index=False)
    a = Asset(asset_id="WWTP01", lat=49.2, lon=-123.1)
    w = Window(2021, 2030)
    qs = [0.5, 0.9]
    want = TableSource(p.root / "hazard.parquet").quantiles(
        [a], "rx1day", "ssp585", w, qs
    )
    got = TableSource(tmp_path / "cm.parquet").quantiles([a], "rx1day", "ssp585", w, qs)
    assert np.allclose(got.value, want.value)

    cm.loc[rain, "units"] = "degC"
    cm.to_parquet(tmp_path / "bad.parquet", index=False)
    with pytest.raises(ValueError, match="cannot convert 'degC'"):
        TableSource(tmp_path / "bad.parquet")


# --------------------------------------------------------------------------- HLSG
def test_hlsg_engineering_never_waives_a_response(tmp_path: Path) -> None:
    p, ws, _ = _setup(tmp_path, tier="hlsg")
    scored = ws[ws.status == "scored"]
    eng = pd.DataFrame({"row_id": scored.row_id, "conclusion": "adequate"})
    with_eng = risks(p, ws, eng).set_index("row_id").needs_response
    without = risks(p, ws, None).set_index("row_id").needs_response
    assert with_eng.equals(without)

    (p.root / "hazard_curves.parquet").unlink(missing_ok=True)
    assert main(["actions", str(p.root), "--init"]) != 2  # no curves needed


# --------------------------------------------------------------------------- workbook
def test_workbook_edit_against_older_context_is_a_conflict(tmp_path: Path) -> None:
    p, ws, prof = _setup(tmp_path, tier="hlsg")
    xl = export_workbook(p, ws, prof)
    _edit(xl, tmp_path / "w.xlsx", {R_RAIN: {"C_service": 3, "rationale": "x"}})
    i = int(np.flatnonzero(ws.row_id == R_RAIN)[0])
    period = p.charter.period_labels()[0]
    moved = ws.copy()
    moved.loc[i, "indicator"] = "rx1day > 150 mm"
    moved.loc[i, f"L_{period}"] = 1
    res = import_workbook(p, tmp_path / "w.xlsx", moved)
    assert not res.ok
    assert any(R_RAIN in c and "older assessment context" in c for c in res.conflicts)
    assert import_workbook(p, tmp_path / "w.xlsx", ws).ok  # same context: applies


# --------------------------------------------------------------------------- cache
def test_cache_key_includes_the_h3_cell(tmp_path: Path) -> None:
    c1, c2 = h3_cell(49.2, -123.1), h3_cell(45.0, -75.0)
    rows = [
        {
            "variable": "rx1day",
            "scenario": "ssp585",
            "window_start": 2021,
            "window_end": 2030,
            "h3_r5": cell,
            "q": q,
            "value": v,
        }
        for cell, v in ((c1, 1.0), (c2, 9.0))
        for q in (0.5, 0.9)
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "t.parquet", index=False)
    src = CachedSource(TableSource(tmp_path / "t.parquet"), tmp_path / "cache")
    w = Window(2021, 2030)
    first = Asset(asset_id="X", lat=49.2, lon=-123.1, h3_r5=c1)
    moved = first.model_copy(update={"h3_r5": c2})
    assert list(src.quantiles([first], "rx1day", "ssp585", w, [0.5, 0.9]).value) == [
        1.0,
        1.0,
    ]
    assert list(src.quantiles([moved], "rx1day", "ssp585", w, [0.5, 0.9]).value) == [
        9.0,
        9.0,
    ]


# --------------------------------------------------------------------------- capacities
@pytest.mark.parametrize("value", ["inf", "-inf", "nan", "+nan"])
def test_non_finite_capacities_are_rejected(tmp_path: Path, value: str) -> None:
    p, _, _ = _setup(tmp_path)
    _caps(p, [["WWTP01", "E07", "rx1day", value, 100, "IDF", ""]])
    with pytest.raises(ProjectError, match="not a finite number"):
        load_capacities(p)
    _caps(p, [["WWTP01", "E07", "rx1day", 120, value, "IDF", ""]])
    with pytest.raises(ProjectError, match="finite number > 1"):
        load_capacities(p)


# --------------------------------------------------------------------------- IDs
def test_csv_tables_keep_exact_asset_ids(tmp_path: Path) -> None:
    rows = [
        {
            "variable": "rx1day",
            "scenario": "ssp585",
            "window_start": 2021,
            "window_end": 2030,
            "asset_id": aid,
            "q": 0.5,
            "value": v,
        }
        for aid, v in (("001", 1.0), ("1", 2.0), ("NA", 3.0))
    ]
    path = tmp_path / "t.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    src = TableSource(path)
    w = Window(2021, 2030)
    for aid, v in (("001", 1.0), ("1", 2.0), ("NA", 3.0)):
        a = Asset(asset_id=aid, lat=49.2, lon=-123.1)
        got = src.quantiles([a], "rx1day", "ssp585", w, [0.5])
        assert list(got.value) == [v], aid


def test_project_csvs_keep_exact_asset_ids(tmp_path: Path) -> None:
    p, _, _ = _setup(tmp_path)
    assets = (p.root / "assets.csv").read_text(encoding="utf-8")
    elements = (p.root / "elements.csv").read_text(encoding="utf-8")
    (p.root / "assets.csv").write_text(assets.replace("WWTP01", "NA"), "utf-8")
    (p.root / "elements.csv").write_text(elements.replace("WWTP01", "NA"), "utf-8")
    loaded = Project.load(p.root)
    assert "NA" in {a.asset_id for a in loaded.assets}
    assert "NA" in {e.asset_id for e in loaded.elements}


# --------------------------------------------------------------------------- bands
def test_custom_risk_bands_must_be_contiguous_and_cover_the_range(
    tmp_path: Path,
) -> None:
    from crc_sdk.pievc import RiskBand, ScoringSpec
    from crc_sdk.pievc._scales import Scoring

    def bands(*b: tuple[str, int, int]) -> ScoringSpec:
        return ScoringSpec(
            risk_bands=[RiskBand(label=x, min=lo, max=hi) for x, lo, hi in b]
        )

    with pytest.raises(ValueError, match="contiguous"):
        Scoring(bands(("Low", 0, 10), ("Medium", 15, 20), ("High", 21, 49)))
    with pytest.raises(ValueError, match="unique"):
        Scoring(bands(("Low", 0, 10), ("Low", 11, 49)))
    with pytest.raises(ValueError, match="range 0-49"):
        Scoring(bands(("Low", 0, 10), ("High", 11, 40)))
    with pytest.raises(ValueError, match="contiguous"):
        Scoring(bands(("High", 21, 49), ("Low", 0, 20)))
    s = Scoring(bands(("Low", 0, 10), ("Medium", 11, 20), ("High", 21, 49)))
    labels = [b.label if (b := s.band(r)) else None for r in (10, 11, 12, 20, 21)]
    assert labels == ["Low", "Medium", "Medium", "Medium", "High"]

    p, _, _ = _setup(tmp_path)
    _set(
        p.root,
        "charter.yaml",
        lambda d: d["scoring"].update(
            risk_bands=[
                {"label": "Low", "min": 0, "max": 10},
                {"label": "Medium", "min": 15, "max": 20},
                {"label": "High", "min": 21, "max": 49},
            ]
        ),
    )
    with pytest.raises(ProjectError, match="charter.yaml scoring"):
        Project.load(p.root)


# --------------------------------------------------------------------------- bounds
def test_bounds_at_the_poles_and_antimeridian() -> None:
    from crc_sdk.pievc._hazard import padded_bounds

    b = padded_bounds([89.95], [179.95])
    assert b.north == 90.0 and b.west > b.east  # crosses the antimeridian
    b = padded_bounds([10.0, 11.0], [179.9, -179.8])
    assert b.west == pytest.approx(179.8) and b.east == pytest.approx(-179.7)
    b = padded_bounds([10.0, 11.0], [-10.0, 10.0])
    assert b.west == pytest.approx(-10.1) and b.east == pytest.approx(10.1)
    b = padded_bounds([-89.99], [-180.0])
    assert b.south == -90.0
    b = padded_bounds([10.0, 11.0, 12.0], [-123.1, -123.1, -123.1])
    assert b.west == pytest.approx(-123.2) and b.east == pytest.approx(-123.0)
    b = padded_bounds([10.0, 11.0], [180.0, -180.0])
    assert b.west == pytest.approx(179.9) and b.east == pytest.approx(-179.9)
