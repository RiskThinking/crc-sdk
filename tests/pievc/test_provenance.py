"""Provenance: table snapshots, loaded project inputs, profile-derived and
inventory worksheet columns at the risk gate, and exposure carry-over in
archetype rebuilds."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crc_sdk.pievc import (
    Project,
    ProjectError,
    ProjectFile,
    TableSource,
    build_profile,
    check_gate,
    gate_state,
    make_source,
    profile_is_current,
    sign_gate,
    write_profile,
)
from crc_sdk.pievc._cli import main
from crc_sdk.pievc._hazard import CachedSource

from .test_assessment import _set
from .test_engineering_and_actions import _setup
from .test_pipeline import _edit
from .test_portfolio import ARCH_RAIN, ARCHETYPES, ARCHETYPES_XLSX, _worksheet
from .test_portfolio import root as root  # noqa: F401  (portfolio project fixture)


def _drift_errors(p: Project) -> list[str]:
    return [e for e in check_gate(p, "risk_matrix").errors if "differs" in e]


def test_table_version_names_the_snapshot_it_loaded(tmp_path: Path) -> None:
    p, _, prof = _setup(tmp_path)
    table = p.root / "hazard.parquet"
    old_sha = hashlib.sha256(table.read_bytes()).hexdigest()
    src = TableSource(table)
    df = pd.read_parquet(table)
    df["value"] = df["value"] + 50
    df.to_parquet(table, index=False)
    new_sha = hashlib.sha256(table.read_bytes()).hexdigest()

    # The version names the bytes the rows came from, not the file as it is now,
    # so a cache keyed by it cannot serve old rows under the new checksum.
    assert src.data_version().endswith(old_sha)
    assert TableSource(table).data_version().endswith(new_sha)
    cached = CachedSource(src, tmp_path / "cache")
    assert (
        cached.data_version()
        != CachedSource(TableSource(table), tmp_path / "cache").data_version()
    )

    # A profile built from the old snapshot is not published as current.
    before = p.profile_path.read_bytes()
    with pytest.raises(ProjectError, match="changed while the profile"):
        write_profile(p, prof, src.data_version())
    assert p.profile_path.read_bytes() == before
    assert not profile_is_current(p)  # the table changed; a rebuild is needed
    write_profile(p, prof, TableSource(table).data_version())
    assert profile_is_current(p)


def test_gate_compares_probability_and_sensitivity(tmp_path: Path) -> None:
    p, _, _ = _setup(tmp_path, tier="hlsg")
    assert _drift_errors(p) == []
    ws = pd.read_parquet(p.worksheet_path)
    period = p.charter.period_labels()[0]
    col = f"P_{period}"
    values = ws[col].to_numpy(dtype=float).copy()
    i = int((~np.isnan(values)).argmax())
    values[i] *= 1.001  # stays in the same Likelihood band
    saved = ws.assign(**{col: values})
    saved.to_parquet(p.worksheet_path, index=False)
    errors = _drift_errors(Project.load(p.root))
    assert errors and col in errors[0]

    ws.drop(columns=["L_sensitivity"]).to_parquet(p.worksheet_path, index=False)
    errors = _drift_errors(Project.load(p.root))
    assert errors and "missing columns ['L_sensitivity']" in errors[0]

    ws.to_parquet(p.worksheet_path, index=False)
    assert _drift_errors(Project.load(p.root)) == []


def test_archetype_exposure_follows_a_changed_matrix(
    root: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    p, arch, _ = _worksheet(root)
    a = arch.set_index("row_id").loc[ARCH_RAIN]
    assert a["exposure_default"] == "Y"
    _edit(
        p.root / ARCHETYPES_XLSX,
        tmp_path / "a.xlsx",
        {ARCH_RAIN: {"C_service": 5, "rationale": "drains overwhelmed"}},
    )
    assert main(["import", str(root), str(tmp_path / "a.xlsx")]) == 0

    matrix = pd.read_csv(p.root / "exposure_matrix.csv")
    matrix.loc[matrix.element_type == a["element_type"], a["hazard"]] = "N"
    matrix.to_csv(p.root / "exposure_matrix.csv", index=False)
    assert main(["worksheet", str(root)]) == 0

    p = Project.load(root)
    rebuilt = pd.read_parquet(p.root / ARCHETYPES).set_index("row_id")
    assert rebuilt.at[ARCH_RAIN, "exposure_default"] == "N"
    assert rebuilt.at[ARCH_RAIN, "exposure"] == "N"
    assert rebuilt.at[ARCH_RAIN, "status"] == "screened_out"
    ws = pd.read_parquet(p.worksheet_path)
    assert (ws.exposure == ws.exposure_default).all()
    r = check_gate(p, "risk_matrix")
    assert not [e for e in r.errors if "overridden" in e or "differs" in e]


def test_archetype_exposure_override_survives_a_rebuild(
    root: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    p, arch, _ = _worksheet(root)
    a = arch.set_index("row_id").loc[ARCH_RAIN]
    _edit(
        p.root / ARCHETYPES_XLSX,
        tmp_path / "a.xlsx",
        {ARCH_RAIN: {"exposure": "N", "exposure_note": "raised on a berm"}},
    )
    assert main(["import", str(root), str(tmp_path / "a.xlsx")]) == 0
    assert main(["worksheet", str(root)]) == 0
    rebuilt = pd.read_parquet(p.root / ARCHETYPES).set_index("row_id")
    assert rebuilt.at[ARCH_RAIN, "exposure_default"] == a["exposure_default"] == "Y"
    assert rebuilt.at[ARCH_RAIN, "exposure"] == "N"


@pytest.mark.parametrize("suffix", [".csv", ".csv.gz", ".csv.bz2", ".csv.xz"])
def test_table_source_reads_compressed_csv(tmp_path: Path, suffix: str) -> None:
    p, _, _ = _setup(tmp_path)
    df = pd.read_parquet(p.root / "hazard.parquet")
    path = tmp_path / f"hazard{suffix}"
    df.to_csv(path, index=False)
    src = TableSource(path)
    assert len(src.df) == len(df)
    assert set(src.df.columns) == set(df.columns)
    assert src.data_version().endswith(hashlib.sha256(path.read_bytes()).hexdigest())


def test_zst_table_without_zstandard_says_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    path = tmp_path / "hazard.csv.zst"
    path.write_bytes(b"\x28\xb5\x2f\xfd")  # zstd magic; never parsed
    real = importlib.util.find_spec

    def no_zstandard(name: str, *a: object, **k: object) -> object:
        return None if name == "zstandard" else real(name)

    monkeypatch.setattr(importlib.util, "find_spec", no_zstandard)
    with pytest.raises(ValueError, match="needs the 'zstandard' package"):
        TableSource(path)


def test_profile_from_a_stale_project_is_not_published(tmp_path: Path) -> None:
    p, _, _ = _setup(tmp_path)
    assert profile_is_current(p)
    before = p.profile_path.read_bytes()
    loaded = Project.load(p.root)
    _set(
        p.root,
        "indicators.yaml",
        lambda d: d["indicators"][0].update(threshold=150),
    )
    prof, _ = build_profile(loaded, make_source(loaded.charter, loaded.root))
    with pytest.raises(ProjectError, match="indicators.yaml changed on disk"):
        write_profile(
            loaded, prof, make_source(loaded.charter, loaded.root).data_version()
        )
    assert p.profile_path.read_bytes() == before
    assert not profile_is_current(Project.load(p.root))

    fresh = Project.load(p.root)
    prof, _ = build_profile(fresh, make_source(fresh.charter, fresh.root))
    write_profile(fresh, prof, make_source(fresh.charter, fresh.root).data_version())
    assert profile_is_current(Project.load(p.root))


def test_gate_compares_inventory_names(tmp_path: Path) -> None:
    p, ws, _ = _setup(tmp_path, tier="hlsg")
    assert _drift_errors(p) == []
    elements = pd.read_csv(p.root / "elements.csv", dtype=str)
    eid = str(ws.element_id.iloc[0])
    elements.loc[elements.element_id == eid, "name"] = "North stormwater pump"
    elements.to_csv(p.root / "elements.csv", index=False)
    errors = _drift_errors(Project.load(p.root))
    assert errors and "element_name" in errors[0]
    assert "North stormwater pump" in errors[0]


def test_removing_profile_metadata_stops_the_signed_chain(tmp_path: Path) -> None:
    p, _, _ = _setup(tmp_path)
    for g in ("charter", "definition", "data_sufficiency"):
        sign_gate(p, g, "x", override="test")
    assert gate_state(p, "data_sufficiency") == "signed"
    (p.out / "climate_profile.meta.json").unlink()
    assert not profile_is_current(p)
    assert gate_state(p, "data_sufficiency") == "stale"
    errors = check_gate(p, "risk_matrix").errors
    assert any("data_sufficiency" in e and "stale" in e for e in errors)
    assert any("climate profile is missing, incomplete" in e for e in errors)


def test_changed_curves_make_profile_gates_stale(tmp_path: Path) -> None:
    p, _, _ = _setup(tmp_path)
    for g in ("charter", "definition", "data_sufficiency", "risk_matrix"):
        sign_gate(p, g, "x", override="test")
    assert gate_state(p, "risk_matrix") == "signed"
    curves = p.root / ProjectFile.HAZARD_CURVES.value
    df = pd.read_parquet(curves)
    df["value"] = df["value"] + 1
    df.to_parquet(curves, index=False)
    assert not profile_is_current(p)
    assert gate_state(p, "data_sufficiency") == "stale"
    assert gate_state(p, "risk_matrix") == "stale"
