"""Portfolio tier: per-cell hazard dedupe, archetype scoring, asset overrides and
the dashboard."""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import crc_sdk.pievc as pievc
from crc_sdk.pievc import (
    Asset,
    Project,
    ProjectFile,
    Window,
    apply_archetypes,
    asset_ranking,
    build_profile,
    init_project,
    load_overrides,
    make_source,
)
from crc_sdk.pievc._cli import main
from crc_sdk.pievc._hazard import HazardSource
from crc_sdk.pievc._project import h3_cell

from ._render import render
from ._util import num, text
from .test_assessment import _set
from .test_pipeline import QS, WINDOWS, _edit

ARCHETYPES = ProjectFile.ARCHETYPES.value
ARCHETYPES_XLSX = ProjectFile.ARCHETYPES_WORKBOOK.value
OVERRIDES = ProjectFile.ASSET_OVERRIDES.value

ASSETS = [  # two pairs of assets sharing an H3 r5 cell
    ("WWTP01", "Plant A", 49.200, -123.100, "wastewater_treatment"),
    ("WWTP02", "Plant B", 49.203, -123.104, "wastewater_treatment"),
    ("WWTP03", "Plant C", 49.500, -122.800, "wastewater_treatment"),
    ("BR01", "Bridge D", 49.502, -122.802, "bridge"),
]
ARCH_RAIN = "A:wastewater_treatment|DRN|rx1day_100"


def _cell_table(path: Path, wet_cell: str, cells: Iterable[str]) -> None:
    rows: list[dict[str, object]] = []
    base = {"rx1day": (60.0, 12.0), "tx_max": (305.0, 2.0)}
    for cell in cells:
        for var, (mu, beta) in base.items():
            bump = 15.0 if (var == "rx1day" and cell == wet_cell) else 0.0
            for k, (a, b) in enumerate(WINDOWS):
                for q in QS:
                    rows.append(
                        {
                            "variable": var,
                            "scenario": "ssp585",
                            "window_start": a,
                            "window_end": b,
                            "h3_r5": cell,
                            "q": q,
                            "value": mu
                            + bump
                            + k * 10 * (var == "rx1day")
                            + k * 2 * (var == "tx_max")
                            - beta * np.log(-np.log(q)),
                        }
                    )
    pd.DataFrame(rows).to_parquet(path, index=False)


class Counting:
    """Source wrapper that records the points of every quantile pull."""

    def __init__(self, inner: HazardSource) -> None:
        self.inner = inner
        self.name = inner.name
        self.calls: list[list[str]] = []

    def data_version(self) -> str:
        return self.inner.data_version()

    def windows(self, variable: str, scenario: str) -> list[Window]:
        return self.inner.windows(variable, scenario)

    def quantiles(
        self,
        assets: Sequence[Asset],
        variable: str,
        scenario: str,
        window: Window,
        qs: Sequence[float],
    ) -> pd.DataFrame:
        self.calls.append([x.asset_id for x in assets])
        return self.inner.quantiles(assets, variable, scenario, window, qs)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = init_project(tmp_path / "pf", "Portfolio test", tier=pievc.Tier.PORTFOLIO)
    pd.DataFrame(
        [
            {
                "asset_id": i,
                "name": n,
                "lat": la,
                "lon": lo,
                "asset_type": t,
                "lifecycle_phase": "operations",
                "service_life_end": 2090,
            }
            for i, n, la, lo, t in ASSETS
        ]
    ).to_csv(root / "assets.csv", index=False)
    (root / "elements.csv").write_text(
        "asset_id,element_id,name,category,element_type,design_threshold,"
        "failure_modes\n",
        encoding="utf-8",
    )
    assert main(["elements", str(root)]) == 0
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
    cells = sorted({h3_cell(la, lo) for _, _, la, lo, _ in ASSETS})
    _cell_table(root / "hazard.parquet", h3_cell(49.5, -122.8), cells)
    _set(
        root,
        "charter.yaml",
        lambda d: d.update(hazard={"source": "table", "table_path": "hazard.parquet"}),
    )
    return root


def test_dedupe_pulls_once_per_cell(root: Path) -> None:
    p = Project.load(root)
    assert p.charter.dedupe
    src = Counting(make_source(p.charter, p.root, cache=False))
    prof, notes = build_profile(p, src)
    assert src.calls and all(
        len(c) == 2 and all(x.startswith("cell:") for x in c) for c in src.calls
    )
    assert any("4 assets share 2 H3 r5 cells" in n for n in notes)
    pv = prof.pivot_table(
        index=["indicator_id", "period"], columns="asset_id", values="p_annual"
    )
    assert np.allclose(pv["WWTP01"], pv["WWTP02"])
    assert np.allclose(pv["WWTP03"], pv["BR01"])
    wet = pv.xs("rx1day_100")
    assert (wet["WWTP03"] > wet["WWTP01"]).all()  # wet cell


def test_dedupe_off_outside_portfolio(root: Path) -> None:
    _set(root, "charter.yaml", lambda d: d.update(tier="full"))
    p = Project.load(root)
    assert not p.charter.dedupe
    src = Counting(make_source(p.charter, p.root, cache=False))
    build_profile(p, src)
    assert all(len(c) == 4 for c in src.calls)


def _worksheet(root: Path) -> tuple[Project, pd.DataFrame, pd.DataFrame]:
    assert main(["profile", str(root)]) == 0
    assert main(["worksheet", str(root)]) == 0
    p = Project.load(root)
    return (
        p,
        pd.read_parquet(p.root / ARCHETYPES),
        pd.read_parquet(p.worksheet_path),
    )


def test_archetypes_group_and_take_worst_likelihood(root: Path) -> None:
    p, arch, ws = _worksheet(root)
    types = {a.asset_id: a.asset_type for a in p.assets}
    keys = {
        (types[str(a)], str(e), str(i))
        for a, e, i in zip(ws.asset_id, ws.element_id, ws.indicator_id)
    }
    assert len(arch) == len(keys) < len(ws)
    a = arch.set_index("row_id").loc[ARCH_RAIN]
    members = ws[
        (ws.element_id == "DRN")
        & (ws.indicator_id == "rx1day_100")
        & ws.asset_id.str.startswith("WWTP")
    ]
    assert len(members) == 3 and text(a["asset_name"]).startswith("3 assets")
    for per in p.charter.period_labels():
        assert num(a[f"L_{per}"]) == num(members[f"L_{per}"].max())
    spread = text(a["L_sensitivity"])
    assert "L" in spread and "×" in spread  # spread across cells
    assert (p.root / ARCHETYPES_XLSX).exists()


def test_archetype_import_overrides_and_rebuild(root: Path, tmp_path: Path) -> None:
    p, arch, ws = _worksheet(root)
    xl = p.root / ARCHETYPES_XLSX
    _edit(
        xl,
        tmp_path / "a.xlsx",
        {ARCH_RAIN: {"C_service": 5, "rationale": "drainage failure floods site"}},
    )
    assert main(["import", str(root), str(tmp_path / "a.xlsx"), "--session", "W1"]) == 0
    ws = pd.read_parquet(p.worksheet_path).set_index("row_id")
    for aid in ("WWTP01", "WWTP02", "WWTP03"):
        rid = f"{aid}|DRN|rx1day_100"
        assert num(ws.at[rid, "C"]) == 5
        assert ws.at[rid, "rationale"] == "drainage failure floods site"
    assert num(ws.at["WWTP03|DRN|rx1day_100", "R_2080"]) > num(
        ws.at["WWTP01|DRN|rx1day_100", "R_2080"]
    )
    # asset-level edit -> override, missing rationale is an error, then fixed
    _edit(p.xlsx_path, tmp_path / "b.xlsx", {"WWTP02|DRN|rx1day_100": {"C_service": 2}})
    assert main(["import", str(root), str(tmp_path / "b.xlsx")]) == 0
    ov = load_overrides(p).set_index("row_id")
    assert ov.at["WWTP02|DRN|rx1day_100", "C_service"] == "2"
    _, v = apply_archetypes(
        p,
        pd.read_parquet(p.worksheet_path),
        pd.read_parquet(p.root / ARCHETYPES),
    )
    assert any("without its own rationale" in e for e in v.errors)
    ov.at["WWTP02|DRN|rx1day_100", "rationale"] = "plant B has a bypass"
    ov.reset_index().to_csv(p.root / OVERRIDES, index=False)
    assert main(["worksheet", str(root)]) == 0  # rebuild keeps archetype + override
    ws = pd.read_parquet(p.worksheet_path).set_index("row_id")
    assert num(ws.at["WWTP02|DRN|rx1day_100", "C"]) == 2
    assert num(ws.at["WWTP01|DRN|rx1day_100", "C"]) == 5
    arch = pd.read_parquet(p.root / ARCHETYPES).set_index("row_id")
    assert num(arch.at[ARCH_RAIN, "C_service"]) == 5


def test_archetype_workbook_rejected_outside_portfolio(
    root: Path, tmp_path: Path
) -> None:
    p, _, _ = _worksheet(root)
    _set(root, "charter.yaml", lambda d: d.update(tier="full"))
    assert main(["import", str(root), str(p.root / ARCHETYPES_XLSX)]) == 2


def test_dashboard_and_portfolio_report(root: Path, tmp_path: Path) -> None:
    p, arch, ws = _worksheet(root)
    _edit(
        p.root / ARCHETYPES_XLSX,
        tmp_path / "a.xlsx",
        {
            ARCH_RAIN: {"C_service": 6, "rationale": "x"},
            "A:bridge|DCK|rx1day_100": {"C_safety": 4, "rationale": "y"},
        },
    )
    assert main(["import", str(root), str(tmp_path / "a.xlsx")]) == 0
    render(root, gate="risk_matrix")  # portfolio tier: dashboard by default
    h = (p.out / "reports" / "portfolio_dashboard.html").read_text(encoding="utf-8")
    assert "<svg" in h and "Worst Risk score by asset and hazard" in h
    assert h.count('data-tip="WWTP0') >= 3 and "prefers-color-scheme:dark" in h
    assert "cdn" not in h.lower()  # self-contained
    assert main(["triage", str(root)]) in (0, 1)
    render(root, gate="risk_matrix")
    rep = (p.out / "reports" / "03_risk_assessment.md").read_text(encoding="utf-8")
    assert "Portfolio view" in rep and "Triage by asset class" in rep
    rank = asset_ranking(p, pd.read_parquet(p.worksheet_path))
    assert rank["asset_id"].iloc[0] == "WWTP03"  # wet cell, highest R


def test_engine_has_no_presentation_layer() -> None:
    """Reports and dashboards live in examples/, built on the public API only."""
    mods = {m.name for m in pkgutil.iter_modules(pievc.__path__)}
    assert not {"report", "_report", "dashboard", "_dashboard"} & mods
    for m in mods - {"__main__"}:
        importlib.import_module(f"crc_sdk.pievc.{m}")
    assert all(hasattr(pievc, n) for n in pievc.__all__)
    ex = Path(__file__).resolve().parents[2] / "examples" / "pievc"
    for f in ex.glob("*.py"):
        source = f.read_text(encoding="utf-8")
        assert "crc_sdk.pievc._" not in source, f"{f.name} uses a private module"
