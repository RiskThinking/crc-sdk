"""`pievc` command line (``python -m crc_sdk.pievc``).

    init <dir> --name "..." [--tier hlsg|full|portfolio]  scaffold from templates
    check <dir>                           validate inputs + Step 1 scope checks
    elements <dir>                        Step 2a: expand element templates
    profile <dir> [--no-cache]            Step 2b climate profile + sufficiency
    sufficiency <dir> [--init-decisions]  re-assess sufficiency (after decisions)
    worksheet <dir> [--force]             Step 3 matrix (keeps human inputs) + xlsx
    import <dir> <xlsx> [--session S --participants "a;b"] [--dry-run]
    triage <dir>                          rescore, validate, triage summary
    gate <dir>                            gate status
    gate <dir> sign <gate> --by NAME [--role R] [--note N] [--override REASON]
    engineer <dir> [--init-review]        Step 4 load vs capacity (VR)
    actions <dir> [--init]                Step 5 action plan, residual risk, register

The engine writes data (parquet / csv / xlsx) and gate records only. Reports and
dashboards are presentation built on the public API -- see examples/pievc/.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import cast

import pandas as pd

from . import _actions as A
from . import _engineering as E
from . import _gates as G
from . import _portfolio as PF
from ._elements import expand_elements, load_library
from ._enums import GateState, Severity
from ._excel import export_xlsx, import_xlsx
from ._hazard import make_source
from ._profile import build_profile, profile_meta, write_profile
from ._project import Project, ProjectError, init_project
from ._sufficiency import (
    Finding,
    assess,
    findings_frame,
    limitations,
    write_decisions_template,
)
from ._worksheet import build_worksheet, score, summary, validate


def _load_ws(project: Project) -> pd.DataFrame:
    if not project.worksheet_path.exists():
        raise ProjectError("no worksheet yet: run `pievc worksheet` first")
    return pd.read_parquet(project.worksheet_path)


def _load_profile(project: Project) -> pd.DataFrame:
    if not project.profile_path.exists():
        raise ProjectError("no climate profile yet: run `pievc profile` first")
    return pd.read_parquet(project.profile_path)


def cmd_init(a: argparse.Namespace) -> int:
    root = init_project(a.dir, a.name, a.tier, a.force)
    print(
        f"scaffolded {root}; edit charter.yaml, assets.csv, elements.csv, "
        "indicators.yaml"
    )
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    p = Project.load(a.dir)
    print(
        f"OK: {len(p.assets)} assets, {len(p.elements)} elements, "
        f"{len(p.indicators)} indicators -> "
        f"{len(p.elements) * len(p.indicators)} interactions; "
        f"periods {p.charter.period_labels()}"
    )
    for w in p.scope_warnings():
        print(f"WARN {w}")
    return 0


def cmd_elements(a: argparse.Namespace) -> int:
    p = Project.load(a.dir)
    f = p.root / "elements.csv"
    cur = pd.read_csv(f, dtype=str).fillna("")
    out, notes = expand_elements(p.assets, cur, load_library(p.root), p.charter.tier)
    for n in notes:
        print(n)
    if len(out) != len(cur):
        out.to_csv(f, index=False)
        Project.load(a.dir)  # validate element types against the exposure matrix
        print(f"elements.csv: {len(cur)} -> {len(out)} rows")
    return 0


def _sufficiency(
    p: Project, prof: pd.DataFrame, notes: list[str], version: str
) -> list[Finding]:
    findings = assess(p, prof)
    findings_frame(findings).to_csv(p.out / "sufficiency_findings.csv", index=False)
    limitations(findings).to_csv(p.out / "limitations.csv", index=False)
    return findings


def cmd_profile(a: argparse.Namespace) -> int:
    p = Project.load(a.dir)
    src = make_source(p.charter, p.root, cache=not a.no_cache)
    curves: list[pd.DataFrame] = []
    prof, notes = build_profile(p, src, curves_out=curves)
    write_profile(p, prof, src.data_version(), curves)
    findings = _sufficiency(p, prof, notes, src.data_version())
    blockers = [x for x in findings if x.blocking]
    p.record(
        "profile",
        {
            "data_version": src.data_version(),
            "rows": len(prof),
            "blockers": len(blockers),
            "findings": len(findings),
        },
    )
    for n in notes:
        print(n)
    print(
        f"profile: {len(prof)} rows; findings {len(findings)} "
        f"({len(blockers)} blocking) -> {p.out / 'sufficiency_findings.csv'}"
    )
    for x in blockers:
        print(f"BLOCKER {x.finding_id}: {x.message}")
    return 0


def cmd_sufficiency(a: argparse.Namespace) -> int:
    p = Project.load(a.dir)
    prof = _load_profile(p)
    findings = _sufficiency(p, prof, [], profile_meta(p).get("data_version", "?"))
    if a.init_decisions:
        n = write_decisions_template(p, findings)
        print(
            f"added {n} findings to sufficiency_decisions.csv; fill in disposition "
            "(acquire_data | log_limitation | accept | resolved), owner, note"
        )
    for x in findings:
        if x.severity != Severity.INFO:
            print(
                f"{x.severity.value.upper():10} {x.finding_id}: {x.message}"
                + (f" [{x.disposition.value}]" if x.disposition else "")
            )
    return 0


def cmd_worksheet(a: argparse.Namespace) -> int:
    p = Project.load(a.dir)
    prof = _load_profile(p)
    st = G.state(p, "data_sufficiency")
    if st != "signed":
        msg = f"data_sufficiency gate is {st.value}"
        if p.charter.tier == "full" and not a.force:
            raise ProjectError(
                msg + " (tier full requires the Data Sufficiency Sign-Off "
                "before the workshop matrix; --force to override)"
            )
        print(f"WARN {msg}")
    prev = pd.read_parquet(p.worksheet_path) if p.worksheet_path.exists() else None
    if p.charter.tier == "portfolio":
        ws, notes = build_worksheet(p, prof, None)
        f = p.root / PF.ARCHETYPES_PATH
        arch = PF.build_archetypes(p, ws, pd.read_parquet(f) if f.exists() else None)
        arch.to_parquet(f, index=False)
        ws, v = PF.apply(p, ws, arch)
        for e in v.errors:
            print(f"ERROR {e}")
        ax = export_xlsx(p, arch, prof, p.root / PF.ARCHETYPES_XLSX)
        notes.append(
            f"{len(arch)} archetypes for {len(ws)} asset interactions -> {ax} "
            "(score Consequence there)"
        )
    else:
        ws, notes = build_worksheet(p, prof, prev)
    ws.to_parquet(p.worksheet_path, index=False)
    xl = export_xlsx(p, ws, prof)
    p.record("worksheet", {**summary(p, ws)})
    for n in notes:
        print(n)
    print(f"worksheet: {summary(p, ws)}\n -> {p.worksheet_path}\n -> {xl}")
    return 0


def _workbook_ids(path: Path) -> list[str]:
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True)
    ids = (
        [
            str(r[0])
            for r in list(wb["_export"].iter_rows(values_only=True))[1:2]
            if r[0] is not None
        ]
        if "_export" in wb.sheetnames
        else []
    )
    wb.close()
    return ids


def cmd_import(a: argparse.Namespace) -> int:
    p = Project.load(a.dir)
    portfolio = p.charter.tier == "portfolio"
    archf = p.root / PF.ARCHETYPES_PATH
    arch_book = PF.is_archetype_table(_workbook_ids(Path(a.file)))
    if arch_book and not (portfolio and archf.exists()):
        raise ProjectError(
            "this is an archetype workbook; the project is not a portfolio "
            "project with archetypes (run `pievc worksheet`)"
        )
    canonical = pd.read_parquet(archf) if arch_book else _load_ws(p)
    res = import_xlsx(p, Path(a.file), canonical)
    for s in res.structural:
        print(f"STRUCTURE {s}")
    for c in res.conflicts:
        print(f"CONFLICT {c}")
    for e in res.validation.errors:
        print(f"ERROR {e}")
    for w in res.validation.warnings:
        print(f"WARN {w}")
    for rid, col, old, new in res.applied:
        print(f"change {rid} {col}: {old!r} -> {new!r}")
    if not res.ok:
        print(
            "import rejected: nothing written. Fix the workbook (or the canonical "
            "worksheet for conflicts) and re-import."
        )
        return 2
    if a.dry_run:
        print(f"dry run: {len(res.applied)} changes would be applied")
        return 0
    prof = _load_profile(p)
    merged = res.worksheet
    if merged is None:  # pragma: no cover - ok imports always carry a worksheet
        raise ProjectError("import produced no worksheet")
    if portfolio:
        if arch_book:
            arch = merged
            arch.to_parquet(archf, index=False)
        else:  # asset-level edits become overrides; inputs stay archetype + overrides
            arch = pd.read_parquet(archf)
            n = PF.record_overrides(p, res.applied)
            print(f"{n} asset-level edits recorded in {PF.OVERRIDES_FILE}")
        ws, v = PF.apply(p, _load_ws(p), arch)
        for e in v.errors:
            print(f"ERROR {e}")
        export_xlsx(p, arch, prof, archf.with_suffix(".xlsx"))
    else:
        ws = merged
    res.worksheet = ws
    ws.to_parquet(p.worksheet_path, index=False)
    export_xlsx(p, ws, prof)  # refresh snapshot for the next round
    if a.session:
        G.log_workshop(
            p,
            a.session,
            [x.strip() for x in a.participants.split(";") if x.strip()],
            str(a.file),
            len(res.applied),
        )
    p.record(
        "import",
        {
            "file": str(a.file),
            "session": a.session,
            "changes": len(res.applied),
            **summary(p, ws),
        },
    )
    print(f"applied {len(res.applied)} changes; {summary(p, ws)}")
    return 0


def cmd_triage(a: argparse.Namespace) -> int:
    p = Project.load(a.dir)
    ws = score(p, _load_ws(p))
    ws.to_parquet(p.worksheet_path, index=False)
    v = validate(p, ws)
    for e in v.errors:
        print(f"ERROR {e}")
    for w in v.warnings:
        print(f"WARN {w}")
    s = summary(p, ws)
    p.record("triage", {**s})
    print(f"triage: {s}")
    periods = p.charter.period_labels()
    top = ws.assign(worst_R=ws[[f"R_{q}" for q in periods]].max(axis=1))
    top = top[top.worst_R.notna()].sort_values("worst_R", ascending=False).head(10)
    for band, worst, period, rid in zip(
        top.triage, top.worst_R, top.triage_period, top.row_id
    ):
        r_max = int(cast(float, worst))
        print(f"  {band!s:8} R {r_max:>3} @ {period!s:9} {rid}")
    return 1 if v.errors else 0


def _engineering(p: Project) -> tuple[pd.DataFrame, list[str]]:
    ws = score(p, _load_ws(p))
    return E.analyse(p, ws, _load_profile(p))


def cmd_engineer(a: argparse.Namespace) -> int:
    p = Project.load(a.dir)
    if p.charter.tier == "hlsg":
        print("NOTE Step 4 is not part of the HLSG tier; running for information only")
    eng, notes = _engineering(p)
    if a.init_review:
        n = E.write_review_template(p, eng)
        print(
            f"added {n} candidates to {E.REVIEW_FILE}; record capacities in "
            f"{E.CAPACITIES_FILE} (asset_id, element_id, variable, capacity, "
            "design_return_period, basis) or a conclusion "
            f"({' | '.join(E.CONCLUSIONS)}) with a note"
        )
        eng, notes = _engineering(p)
    eng.to_parquet(p.out / "engineering.parquet", index=False)
    eng.to_csv(p.out / "engineering.csv", index=False)
    errs, warns = E.check(p, eng)
    p.record(
        "engineer",
        {
            "candidates": len(eng),
            **(
                {
                    f"computed_{k}": int(v)
                    for k, v in eng.computed.value_counts().items()
                }
                if len(eng)
                else {}
            ),
        },
    )
    for note in notes:
        print(note)
    for r in eng.to_dict("records"):
        vr = [
            f"{x}"
            for x in (r.get(f"vr_{q}") for q in p.charter.period_labels())
            if x is not None and not pd.isna(x)
        ]
        print(
            f"{r['row_id']:40} {r['triage']:7} {r['method']:15} {r['computed']:18} "
            f"-> {r['conclusion'] or '(open)'}"
            + (f"  VR {', '.join(f'{float(v):.2f}' for v in vr)}" if vr else "")
        )
    for e in errs:
        print(f"OPEN {e}")
    for w in warns:
        print(f"WARN {w}")
    print(f"engineering: {len(eng)} candidates -> {p.out / 'engineering.csv'}")
    return 0


def cmd_actions(a: argparse.Namespace) -> int:
    p = Project.load(a.dir)
    ws = score(p, _load_ws(p))
    eng, _ = E.analyse(p, ws, _load_profile(p))
    if a.init:
        n = A.init_actions(p, ws, eng)
        print(
            f"drafted {n} actions in {A.ACTIONS_FILE}; fill in treatment "
            f"({' | '.join(A.TREATMENTS)}), owner, cost_band, timing, residual_L/C"
        )
    ranked, reg, v = A.evaluate(p, ws, eng)
    ranked.to_csv(p.out / "actions_ranked.csv", index=False)
    reg.to_csv(p.out / "risk_register.csv", index=False)
    p.record(
        "actions",
        {
            "actions": len(ranked),
            "risks": len(reg),
            "open": int((reg.response == "OPEN").sum()) if len(reg) else 0,
        },
    )
    for r in ranked.head(15).to_dict("records"):
        print(
            f"#{r['rank']:<3} {r['action_id']:5} {r['priority']:7.2f}  "
            f"R {r['current_R']}->{r['residual_R']}  {r['treatment'] or '?':17} "
            f"{r['title']}"
        )
    for e in v.errors:
        print(f"ERROR {e}")
    for w in v.warnings:
        print(f"WARN {w}")
    print(f"-> {p.out / 'actions_ranked.csv'}\n-> {p.out / 'risk_register.csv'}")
    return 1 if v.errors else 0


def cmd_gate(a: argparse.Namespace) -> int:
    p = Project.load(a.dir)
    if a.action == "sign":
        if not a.gate or not a.by:
            raise ProjectError("gate sign needs <gate> and --by")
        entry = G.sign(p, a.gate, a.by, a.role or "", a.note or "", a.override or "")
        print(
            f"signed {a.gate} by {entry['signed_by']} on {entry['date']}"
            + (" WITH OVERRIDE" if entry.get("override") else "")
        )
        return 0
    for g in G.GATES:
        st = G.state(p, g)
        print(f"{g.value:17} {st.value:10} {g.heading}")
        if st in (GateState.SIGNED, GateState.NOT_APPLICABLE):
            continue
        r = G.check(p, g)
        for e in r.errors:
            print(f"    ✗ {e}")
        for w in r.warnings:
            print(f"    ! {w}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="pievc",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init")
    s.add_argument("dir")
    s.add_argument("--name", required=True)
    s.add_argument("--tier", default="hlsg", choices=["hlsg", "full", "portfolio"])
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_init)
    for name, fn in [
        ("check", cmd_check),
        ("triage", cmd_triage),
        ("elements", cmd_elements),
    ]:
        s = sub.add_parser(name)
        s.add_argument("dir")
        s.set_defaults(fn=fn)
    s = sub.add_parser("profile")
    s.add_argument("dir")
    s.add_argument("--no-cache", action="store_true")
    s.set_defaults(fn=cmd_profile)
    s = sub.add_parser("sufficiency")
    s.add_argument("dir")
    s.add_argument("--init-decisions", action="store_true")
    s.set_defaults(fn=cmd_sufficiency)
    s = sub.add_parser("worksheet")
    s.add_argument("dir")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_worksheet)
    s = sub.add_parser("import")
    s.add_argument("dir")
    s.add_argument("file")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--session", default="")
    s.add_argument("--participants", default="")
    s.set_defaults(fn=cmd_import)
    s = sub.add_parser("gate")
    s.add_argument("dir")
    s.add_argument("action", nargs="?", default="status", choices=["status", "sign"])
    s.add_argument("gate", nargs="?", choices=[g.value for g in G.GATES])
    s.add_argument("--by")
    s.add_argument("--role")
    s.add_argument("--note")
    s.add_argument("--override")
    s.set_defaults(fn=cmd_gate)
    s = sub.add_parser("engineer")
    s.add_argument("dir")
    s.add_argument("--init-review", action="store_true")
    s.set_defaults(fn=cmd_engineer)
    s = sub.add_parser("actions")
    s.add_argument("dir")
    s.add_argument("--init", action="store_true")
    s.set_defaults(fn=cmd_actions)
    a = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if a.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )
    try:
        return int(a.fn(a))
    except ProjectError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
