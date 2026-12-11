"""Edge cases: point-mass distributions, missing hazard curves, cell dedupe
fallback and action drafting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crc_sdk.pievc import (
    ActionStatus,
    Project,
    ProjectFile,
    analyse_engineering,
    build_profile,
    indicator_probability,
    init_actions,
    make_source,
    quantile,
    write_profile,
)
from crc_sdk.pievc._engineering import CAP_COLUMNS

from .test_assessment import _set
from .test_engineering_and_actions import R_RAIN, _setup
from .test_portfolio import ASSETS

QS = [0.01, 0.1, 0.5, 0.9, 0.99]


@pytest.mark.parametrize(
    ("operator", "threshold", "expected"),
    [
        ("<", 5.0, 1.0),  # every year is 0: a point mass
        ("<=", 5.0, 1.0),
        (">=", 5.0, 0.0),
        (">", 5.0, 0.0),
        ("<", 0.0, 0.0),  # at the point mass
        ("<=", 0.0, 1.0),
        (">=", 0.0, 1.0),
        (">", 0.0, 0.0),
    ],
)
def test_point_mass_probabilities(
    operator: str, threshold: float, expected: float
) -> None:
    flat = [0.0] * len(QS)
    result = indicator_probability(QS, flat, operator, threshold)
    assert result.p == pytest.approx(expected, abs=1e-5)  # P is floored at 1e-6
    assert result.flags == ["degenerate"]


def test_probability_above_an_atom_uses_the_whole_atom() -> None:
    # Half of all years have zero hot days, then a spread of counts. Two knots
    # above the atom are too few for a hurdle fit, so the framework completes
    # the quantile curve to the variable's floor (0 days).
    q = [0.1, 0.3, 0.5, 0.7, 0.9]
    v = [0.0, 0.0, 0.0, 10.0, 20.0]
    below = indicator_probability(q, v, "<", 5.0, "hot_days")
    assert "tail_completed" in below.flags
    assert 0.5 < below.p < 0.7
    above = indicator_probability(q, v, ">=", 5.0, "hot_days").p
    assert above == pytest.approx(1 - below.p)
    assert indicator_probability(q, v, "<=", 0.0, "hot_days").p == pytest.approx(0.5)
    assert indicator_probability(q, v, "<", 0.0, "hot_days").p == pytest.approx(
        0.0, abs=1e-5
    )


def test_tail_completed_curve_still_flags_extrapolation() -> None:
    # Loads and probabilities beyond the knots come from the linear tail
    # completion, so they must be flagged for the engineering warning.
    q = [0.1, 0.3, 0.5, 0.7, 0.9]
    v = [0.0, 0.0, 0.0, 10.0, 20.0]
    beyond = indicator_probability(q, v, ">", 30.0, "hot_days")
    assert {"tail_completed", "extrapolated"} <= set(beyond.flags)
    inside = indicator_probability(q, v, ">", 15.0, "hot_days")
    assert "extrapolated" not in inside.flags
    _, flags = quantile(q, v, 0.99, "hot_days")
    assert {"tail_completed", "extrapolated"} <= set(flags)


def _capacity(p: Project) -> None:
    pd.DataFrame(
        [["WWTP01", "E07", "rx1day", 120, 100, "IDF", ""]], columns=CAP_COLUMNS
    ).to_csv(p.root / ProjectFile.CAPACITIES.value, index=False)


def test_missing_curves_leave_engineering_open(tmp_path: Path) -> None:
    p, ws, prof = _setup(tmp_path)
    _capacity(p)
    curves_path = p.root / ProjectFile.HAZARD_CURVES.value
    curves = pd.read_parquet(curves_path)
    # A run whose source returned no rx1day curves.
    write_profile(p, prof, "synthetic", [curves[curves.variable != "rx1day"]])
    eng, _ = analyse_engineering(p, ws, prof)
    rain = eng.set_index("row_id").loc[R_RAIN]
    assert rain["computed"] == "no_hazard_data"
    assert rain["conclusion"] == ""
    # One period missing: computed from the rest, but left for the engineer.
    keep = (curves.variable != "rx1day") | (curves.period != "2080")
    write_profile(p, prof, "synthetic", [curves[keep]])
    eng, _ = analyse_engineering(p, ws, prof)
    rain = eng.set_index("row_id").loc[R_RAIN]
    assert rain["computed"] == "vulnerable" and rain["conclusion"] == ""


def test_profile_without_curves_removes_stale_curves(tmp_path: Path) -> None:
    p, _, prof = _setup(tmp_path)
    curves_path = p.root / ProjectFile.HAZARD_CURVES.value
    assert len(pd.read_parquet(curves_path))
    write_profile(p, prof, "synthetic", [])
    assert pd.read_parquet(curves_path).empty
    write_profile(p, prof, "synthetic")
    assert not curves_path.exists()


def test_index_indicators_are_not_given_a_load_ratio(tmp_path: Path) -> None:
    p, ws, prof = _setup(tmp_path)
    ws = ws.copy()
    ws.loc[ws.row_id == R_RAIN, "indicator_id"] = "fwi_30"
    _set(
        p.root,
        "indicators.yaml",
        lambda d: d["indicators"].append(
            {
                "indicator_id": "fwi_30",
                "name": "Fire Weather Index > 30",
                "parameter": "fire weather",
                "hazard": "wildfire",
                "variable": "fwi",
                "operator": ">",
                "threshold": 30,
                "units": "index",
            }
        ),
    )
    p = Project.load(p.root)
    eng, _ = analyse_engineering(p, ws, prof)
    row = eng.set_index("row_id").loc[R_RAIN]
    assert row["computed"] == "vr_not_applicable"
    assert "index indicator" in row["flags"]


def test_rejected_actions_get_a_fresh_draft(tmp_path: Path) -> None:
    p, ws, prof = _setup(tmp_path)
    eng, _ = analyse_engineering(p, ws, prof)
    assert init_actions(p, ws, eng) == 3
    path = p.root / ProjectFile.ACTIONS.value
    actions = pd.read_csv(path, dtype=str).fillna("")
    actions.loc[actions.row_ids == R_RAIN, "status"] = ActionStatus.REJECTED.value
    actions.to_csv(path, index=False)
    assert init_actions(p, ws, eng) == 1
    drafts = pd.read_csv(path, dtype=str).fillna("")
    assert (drafts.row_ids == R_RAIN).sum() == 2


def test_portfolio_dedupe_reads_asset_keyed_tables(tmp_path: Path) -> None:
    root = tmp_path / "pf"
    from crc_sdk.pievc import init_project

    init_project(root, "Asset-keyed table", tier="portfolio")
    pd.DataFrame(
        [
            {"asset_id": i, "name": n, "lat": la, "lon": lo, "asset_type": t}
            for i, n, la, lo, t in ASSETS[:2]
        ]
    ).to_csv(root / "assets.csv", index=False)
    (root / "elements.csv").write_text(
        "asset_id,element_id,name,category,element_type\n"
        "WWTP01,E07,Drainage,physical,site_drainage\n",
        encoding="utf-8",
    )
    _set(
        root,
        "indicators.yaml",
        lambda d: d.update(
            indicators=[i for i in d["indicators"] if i["indicator_id"] == "rx1day_100"]
        ),
    )
    rows = [
        {
            "variable": "rx1day",
            "scenario": "ssp585",
            "window_start": 2021,
            "window_end": 2030,
            "asset_id": aid,
            "q": q,
            "value": 60 - 12 * np.log(-np.log(q)),
        }
        for aid in ("WWTP01", "WWTP02")
        for q in QS
    ]
    pd.DataFrame(rows).to_parquet(root / "hazard.parquet", index=False)
    _set(
        root,
        "charter.yaml",
        lambda d: d.update(
            hazard={"source": "table", "table_path": "hazard.parquet"},
            horizons=[2030],
            decision_horizon=2030,
        ),
    )
    p = Project.load(root)
    assert p.charter.dedupe
    prof, _ = build_profile(p, make_source(p.charter, p.root, cache=False))
    assert prof.p_annual.notna().all(), prof[["asset_id", "period", "flags"]]
