"""A PIEVC project directory: load/validate inputs, scaffold new projects, run manifest.

<project>/
  charter.yaml            scope and method (tier, horizons, scoring, hazard source)
  assets.csv              asset inventory (asset_id, name, lat, lon, type, ...)
  elements.csv            element breakdown (element_id, asset_id, type, ...)
  indicators.yaml         hazard indicators
  exposure_matrix.csv     element_type x hazard applicability (Y/N) for the pre-screen
  outputs/                generated: climate profile, worksheet (parquet + xlsx), ...
  cache/                  hazard pulls (safe to delete)
  manifest.jsonl          one line per pipeline run (inputs hash, data + code version)
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import shutil
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import h3  # type: ignore[import-untyped]
import pandas as pd
import yaml
from pydantic import ValidationError

from ._enums import Tier
from ._models import Asset, Charter, Element, Indicator
from ._scales import Scoring
from ._variables import canonical_threshold

ManifestValue = str | int | float | bool | None

INPUT_FILES = (
    "charter.yaml",
    "assets.csv",
    "elements.csv",
    "indicators.yaml",
    "exposure_matrix.csv",
)


def h3_cell(lat: float, lon: float, res: int = 5) -> str:
    return str(h3.latlng_to_cell(lat, lon, res))


def h3_ring(cell: str, k: int = 1) -> list[str]:
    """Neighbouring cells within k steps, excluding `cell` itself."""
    return sorted({str(c) for c in h3.grid_disk(cell, k)} - {cell})


def h3_center(cell: str) -> tuple[float, float]:
    lat, lon = h3.cell_to_latlng(cell)
    return float(lat), float(lon)


class ProjectError(ValueError):
    """A PIEVC project's inputs or recorded state are invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


# pandas' default missing-value markers, applied to every column except IDs.
_NA_MARKERS = [
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
    "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a",
    "nan", "null",
]  # fmt: skip


def read_csv_ids(
    data: bytes,
    id_columns: Sequence[str],
    compression: Literal["gzip", "bz2", "zip", "xz", "zstd", "tar"] | None = None,
) -> pd.DataFrame:
    """Read CSV bytes keeping ``id_columns`` as exact text.

    IDs such as ``001`` or ``NA`` are kept as written (no numeric parsing, no
    missing-value markers other than an empty cell); other columns parse as
    usual.
    """
    header = pd.read_csv(io.BytesIO(data), nrows=0, compression=compression)
    ids = [c for c in id_columns if c in header.columns]
    na = {c: ([""] if c in ids else _NA_MARKERS) for c in header.columns}
    return pd.read_csv(
        io.BytesIO(data),
        compression=compression,
        dtype={c: str for c in ids},
        keep_default_na=False,
        na_values=na,
    )


@dataclass
class Project:
    root: Path
    charter: Charter
    assets: list[Asset]
    elements: list[Element]
    indicators: list[Indicator]
    exposure_matrix: pd.DataFrame  # index element_type, columns hazards, values bool
    # Bytes of each input file as parsed by ``load``: results built from this
    # Project are identified by these, not by whatever is on disk later.
    _loaded: dict[str, bytes] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    # Fingerprint of each parsed input as loaded, to detect in-memory changes.
    _parsed: dict[str, str] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    # ------------------------------------------------------------------ paths
    @property
    def out(self) -> Path:
        p = self.root / "outputs"
        p.mkdir(exist_ok=True)
        return p

    @property
    def profile_path(self) -> Path:
        return self.out / "climate_profile.parquet"

    @property
    def worksheet_path(self) -> Path:
        return self.out / "worksheet.parquet"

    @property
    def xlsx_path(self) -> Path:
        return self.out / "worksheet.xlsx"

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, root: Path | str) -> Project:
        root = Path(root)
        missing = [f for f in INPUT_FILES if not (root / f).exists()]
        if missing:
            raise ProjectError(f"{root}: missing {missing} (run `pievc init`)")
        errors: list[str] = []
        # Read every input once; parse and later hash those same bytes.
        loaded = {f: (root / f).read_bytes() for f in INPUT_FILES}

        charter = Charter(**yaml.safe_load(loaded["charter.yaml"].decode("utf-8")))
        try:
            Scoring(charter.scoring)  # validates custom risk bands
        except ValueError as err:
            errors.append(f"charter.yaml scoring: {err}")

        adf = read_csv_ids(loaded["assets.csv"], ["asset_id", "h3_r5"])
        assets: list[Asset] = []
        for i, rec in enumerate(adf.to_dict("records")):
            row = {
                str(k): v
                for k, v in rec.items()
                if not (isinstance(v, float) and pd.isna(v))
            }
            try:
                a = Asset(**row)
            except ValidationError as err:
                errors.append(f"assets.csv row {i + 2}: {err}")
                continue
            a.h3_r5 = a.h3_r5 or h3_cell(a.lat, a.lon)
            assets.append(a)
        _dupes(errors, "assets.csv asset_id", [a.asset_id for a in assets])

        edf = read_csv_ids(loaded["elements.csv"], ["asset_id", "element_id"])
        elements: list[Element] = []
        for i, rec in enumerate(edf.to_dict("records")):
            row = {
                str(k): ("" if isinstance(v, float) and pd.isna(v) else v)
                for k, v in rec.items()
            }
            try:
                elements.append(Element(**row))
            except ValidationError as err:
                errors.append(f"elements.csv row {i + 2}: {err}")
        _dupes(
            errors,
            "elements.csv (asset_id, element_id)",
            [(e.asset_id, e.element_id) for e in elements],
        )
        ids = {a.asset_id for a in assets}
        for e in elements:
            if e.asset_id not in ids:
                errors.append(
                    f"elements.csv: element {e.element_id} -> "
                    f"unknown asset {e.asset_id}"
                )

        raw = yaml.safe_load(loaded["indicators.yaml"].decode("utf-8")) or {}
        indicators: list[Indicator] = []
        for i, r in enumerate(raw.get("indicators", [])):
            try:
                indicators.append(Indicator(**r))
            except ValidationError as err:
                errors.append(f"indicators.yaml #{i + 1}: {err}")
        _dupes(errors, "indicator_id", [x.indicator_id for x in indicators])
        for ind in indicators:
            try:
                canonical_threshold(ind.variable, ind.threshold, ind.units)
            except ValueError as err:
                errors.append(
                    f"indicator {ind.indicator_id}: threshold units {ind.units!r} "
                    f"do not fit variable {ind.variable!r} ({err}); state the "
                    "threshold in compatible units"
                )

        mx = pd.read_csv(io.BytesIO(loaded["exposure_matrix.csv"])).set_index(
            "element_type"
        )
        mx = mx.apply(
            lambda c: (
                c.astype(str).str.strip().str.upper().isin(["Y", "YES", "1", "TRUE"])
            )
        )
        for e in elements:
            if e.element_type not in mx.index:
                errors.append(
                    f"element {e.element_id}: element_type {e.element_type!r} "
                    "not in exposure_matrix.csv"
                )
        for ind in indicators:
            if ind.hazard not in mx.columns:
                errors.append(
                    f"indicator {ind.indicator_id}: hazard {ind.hazard!r} "
                    "not a column of exposure_matrix.csv"
                )
        if errors:
            raise ProjectError("input validation failed:\n  " + "\n  ".join(errors))
        project = cls(root, charter, assets, elements, indicators, mx)
        project._loaded = loaded
        project._parsed = project._fingerprints()
        return project

    def _fingerprints(self) -> dict[str, str]:
        """Hash of each input as parsed into this object, per input file."""

        def h(obj: object) -> str:
            text = json.dumps(obj, sort_keys=True, default=str)
            return hashlib.sha256(text.encode()).hexdigest()

        return {
            "charter.yaml": h(self.charter.model_dump(mode="json")),
            "assets.csv": h([a.model_dump(mode="json") for a in self.assets]),
            "elements.csv": h([e.model_dump(mode="json") for e in self.elements]),
            "indicators.yaml": h([i.model_dump(mode="json") for i in self.indicators]),
            "exposure_matrix.csv": h(self.exposure_matrix.to_csv()),
        }

    def check_snapshot(self, names: Sequence[str] = INPUT_FILES) -> None:
        """Raise ProjectError if any of the input files ``names`` changed on disk,
        or was changed in memory, since this Project was loaded.

        Results that are signed or published from this object must describe both
        what it holds and what is on disk; reload the project after edits.
        A Project not created by ``load`` has no snapshot and is not checked.
        """
        if not self._loaded:
            return
        now = self._fingerprints()
        memory = [f for f in names if f in now and now[f] != self._parsed.get(f)]
        disk = [
            f
            for f in names
            if f in self._loaded
            and (
                not (self.root / f).exists()
                or (self.root / f).read_bytes() != self._loaded[f]
            )
        ]
        parts = []
        if disk:
            parts.append(f"{', '.join(disk)} changed on disk")
        if memory:
            parts.append(f"{', '.join(memory)} changed in memory")
        if parts:
            raise ProjectError(
                "; ".join(parts)
                + " since the project was loaded: reload it (Project.load) and "
                "run again"
            )

    # ------------------------------------------------------------------ scope checks
    def scope_warnings(self) -> list[str]:
        """Scope checks: horizons vs remaining service life, tier vs asset count."""
        w = []
        for a in self.assets:
            if a.service_life_end:
                beyond = [
                    h for h in self.charter.horizons if h > a.service_life_end + 10
                ]
                if beyond:
                    w.append(
                        f"{a.asset_id}: horizons {beyond} lie well past service life "
                        f"end {a.service_life_end}"
                    )
                if max(self.charter.horizons) < a.service_life_end - 10:
                    w.append(
                        f"{a.asset_id}: no horizon covers end of service life "
                        f"({a.service_life_end})"
                    )
        if self.charter.tier == "hlsg" and len(self.assets) > 5:
            w.append(
                f"tier=hlsg with {len(self.assets)} assets; consider tier=portfolio"
            )
        return w

    # ------------------------------------------------------------------ manifest
    def inputs_hash(self) -> str:
        return self.file_hash(INPUT_FILES)

    def file_hash(self, names: Sequence[str]) -> str:
        """Content hash of project-relative files (missing files hash as absent)."""
        return self._hash(names, loaded=False)

    def _loaded_hash(self, names: Sequence[str]) -> str:
        """Like ``file_hash``, but for the input files this Project was loaded
        from it hashes the bytes it parsed, so it identifies what was used."""
        return self._hash(names, loaded=True)

    def _hash(self, names: Sequence[str], loaded: bool) -> str:
        h = hashlib.sha256()
        for f in names:
            p = self.root / f
            h.update(f.encode())
            if loaded and f in self._loaded:
                h.update(self._loaded[f])
            else:
                h.update(p.read_bytes() if p.exists() else b"<absent>")
        return h.hexdigest()[:16]

    def record(
        self, step: str, details: Mapping[str, ManifestValue] | None = None
    ) -> dict[str, ManifestValue]:
        """Append a run to ``manifest.jsonl``: time, step, versions, input hash."""
        entry: dict[str, ManifestValue] = {
            "time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "step": step,
            "code_version": version("crc-sdk"),
            "inputs_hash": self.inputs_hash(),
            **(details or {}),
        }
        with (self.root / "manifest.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
        return entry


def _dupes(errors: list[str], what: str, keys: Iterable[Hashable]) -> None:
    seen: set[Hashable] = set()
    d: set[Hashable] = set()
    for k in keys:
        (d if k in seen else seen).add(k)
    if d:
        errors.append(f"duplicate {what}: {sorted(map(str, d))}")


def init_project(
    root: Path | str, name: str, tier: Tier | str = Tier.HLSG, force: bool = False
) -> Path:
    """Scaffold a project from the bundled templates."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    existing = [f for f in INPUT_FILES if (root / f).exists()]
    if existing and not force:
        raise ProjectError(f"{root} already has {existing}; use --force to overwrite")
    tpl = resources.files("crc_sdk.pievc") / "templates"
    for f in INPUT_FILES:
        with resources.as_file(tpl / f) as src:
            shutil.copy(src, root / f)
    ch = yaml.safe_load((root / "charter.yaml").read_text(encoding="utf-8"))
    ch["name"], ch["tier"] = name, Tier(tier).value
    (root / "charter.yaml").write_text(
        yaml.safe_dump(ch, sort_keys=False), encoding="utf-8"
    )
    (root / ".gitignore").write_text("cache/\n", encoding="utf-8")
    return root
