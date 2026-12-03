"""Example driver: render PIEVC gate reports and the portfolio dashboard for a project.

    python examples/pievc/render.py <project> [--gate G|all] [--docx] [--dashboard]

Reads only what the engine wrote (profile, worksheet, gate records, capacities, actions)
through the ``crc_sdk.pievc`` public API, and writes to <project>/outputs/reports/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dashboard import write as write_dashboard  # noqa: E402
from reports import (  # noqa: E402
    charter_report,
    definition_report,
    engineering_report,
    final_report,
    risk_report,
    sufficiency_report,
    write_report,
)

import crc_sdk.pievc as pv  # noqa: E402


def render(
    root: str | Path,
    gate: str = "all",
    docx: bool = False,
    dashboard: bool | None = None,
) -> list[Path]:
    p = pv.Project.load(root)
    want = list(pv.Gate) if gate == "all" else (gate,)
    prof = pd.read_parquet(p.profile_path) if p.profile_path.exists() else None
    ws = (
        pv.score_worksheet(p, pd.read_parquet(p.worksheet_path))
        if p.worksheet_path.exists()
        else None
    )
    version = pv.profile_meta(p).get("data_version", "?")
    out: list[Path] = []
    for g in want:
        if g == "charter":
            out += write_report(p, g, charter_report(p), docx)
        elif g == "definition":
            out += write_report(p, g, definition_report(p), docx)
        elif g == "data_sufficiency" and prof is not None:
            out += write_report(
                p,
                g,
                sufficiency_report(
                    p, prof, pv.assess_sufficiency(p, prof), [], version
                ),
                docx,
            )
        elif g == "risk_matrix" and ws is not None:
            out += write_report(p, g, risk_report(p, ws), docx)
        elif (
            g == "engineering"
            and ws is not None
            and (g in pv.applicable_gates(p) or gate == g)
            and (p.root / pv.ProjectFile.HAZARD_CURVES.value).exists()
        ):
            eng, notes = pv.analyse_engineering(p, ws, prof)
            out += write_report(p, g, engineering_report(p, eng, notes), docx)
        elif g == "handover" and ws is not None:
            eng, _ = pv.analyse_engineering(p, ws, prof)
            ranked, reg, _ = pv.evaluate_actions(p, ws, eng)
            lim = pv.limitations(pv.assess_sufficiency(p, prof))
            out += write_report(
                p, g, final_report(p, ws, eng, ranked, reg, lim, version), docx
            )
    if dashboard or (
        dashboard is None and p.charter.tier == "portfolio" and ws is not None
    ):
        reg = None
        if (p.root / pv.ProjectFile.ACTIONS.value).exists():
            _, reg, _ = pv.evaluate_actions(
                p, ws, pv.analyse_engineering(p, ws, prof)[0]
            )
        out.append(write_dashboard(p, ws, reg))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("project")
    ap.add_argument(
        "--gate", default="all", choices=[g.value for g in pv.Gate] + ["all"]
    )
    ap.add_argument("--docx", action="store_true", help="also .docx via pandoc")
    ap.add_argument(
        "--dashboard",
        action="store_true",
        default=None,
        help="write the HTML dashboard (default: portfolio tier only)",
    )
    a = ap.parse_args(argv)
    try:
        for f in render(a.project, a.gate, a.docx, a.dashboard):
            print(f"-> {f}")
    except pv.ProjectError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
