"""Example: portfolio dashboard as one self-contained HTML file (no external scripts).

Presentation only, built on the ``crc_sdk.pievc`` public API.

    outputs/reports/portfolio_dashboard.html

* headline tiles (assets, H3 cells, scored interactions, risks in the top band);
* asset map (lon/lat scatter, dot = worst triage band of the asset);
* asset x hazard heat table (worst Risk score, band colour + number);
* band counts per asset class (stacked bars, with the numbers alongside);
* top risks.

Risk bands are *status* colours (good / warning / serious / critical), always shown with
their label or number, never colour alone. Light and dark themes follow the viewer's
system setting.
"""

from __future__ import annotations

import html
import json
import math

import pandas as pd

from crc_sdk.pievc import Project, Scoring

STATUS = {
    "good": ("#0ca30c", "#ffffff"),
    "warning": ("#fab219", "#0b0b0b"),
    "serious": ("#ec835a", "#0b0b0b"),
    "critical": ("#d03b3b", "#ffffff"),
}


def band_colours(order: list[str]) -> dict[str, tuple[str, str]]:
    """Map bands (low -> high) onto the status palette."""
    roles = {
        1: ["critical"],
        2: ["good", "critical"],
        3: ["good", "warning", "critical"],
        4: ["good", "warning", "serious", "critical"],
    }.get(
        len(order), ["good"] + ["warning"] * (len(order) - 3) + ["serious", "critical"]
    )
    return {b: STATUS[r] for b, r in zip(order, roles)}


def _e(x) -> str:
    return html.escape(
        "" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x)
    )


def _map_svg(project: Project, worst: dict[str, str], cols, labels) -> str:
    a = project.assets
    if not a:
        return ""
    lats = [x.lat for x in a]
    lons = [x.lon for x in a]
    lat0 = sum(lats) / len(lats)
    kx = math.cos(math.radians(lat0))
    xs = [lo * kx for lo in lons]
    W, H, pad = 640, 360, 28
    spanx = max(max(xs) - min(xs), 1e-3)
    spany = max(max(lats) - min(lats), 1e-3)
    s = min((W - 2 * pad) / spanx, (H - 2 * pad) / spany)
    ox = (W - s * spanx) / 2
    oy = (H - s * spany) / 2
    order = list(cols)
    dots = []
    # draw lower bands first so the worst sit on top
    for x, asset in sorted(
        zip(xs, a),
        key=lambda t: (
            order.index(worst[t[1].asset_id])
            if worst.get(t[1].asset_id) in order
            else -1
        ),
    ):
        b = worst.get(asset.asset_id, "")
        fill = cols[b][0] if b in cols else "var(--muted)"
        cx = ox + (x - min(xs)) * s
        cy = H - (oy + (asset.lat - min(lats)) * s)
        tip = (
            f"{asset.asset_id} · {asset.name} · {asset.asset_type} · "
            f"worst: {b or 'not scored'}"
        )
        dots.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7" fill="{fill}" '
            f'stroke="var(--surface)" stroke-width="2" data-tip="{_e(tip)}" '
            f'aria-label="{_e(tip)}"/>'
        )
        if labels:
            dots.append(
                f'<text x="{cx + 10:.1f}" y="{cy + 4:.1f}" class="lbl">'
                f"{_e(asset.asset_id)}</text>"
            )
    km = 111.0 * spanx  # x is in latitude-degree equivalents
    return (
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Asset map coloured by '
        f'worst risk band" class="map"><rect x="0" y="0" width="{W}" height="{H}" '
        f'rx="8" class="mapbg"/>{"".join(dots)}<text x="{W - 8}" y="{H - 8}" '
        f'text-anchor="end" class="lbl">≈{km:.0f} km across · lon/lat, not to a '
        "basemap</text></svg>"
    )


def render(project: Project, ws: pd.DataFrame, reg: pd.DataFrame | None = None) -> str:
    ch = project.charter
    sc = Scoring(ch.scoring)
    order = sc.band_order()
    cols = band_colours(order)
    periods = ch.period_labels()
    top = order[-1]
    s = ws[ws.status == "scored"].copy()
    s["worst_R"] = s[[f"R_{p}" for p in periods]].max(axis=1)
    rank = {b: i for i, b in enumerate(order)}
    worst: dict[str, str] = {}
    for aid, g in s.groupby("asset_id"):
        worst[aid] = max(g.triage.dropna(), key=lambda b: rank[b], default="")

    n_cells = len({a.h3_r5 for a in project.assets})
    tiles = [
        ("Assets", len(project.assets)),
        ("H3 r5 cells", n_cells),
        ("Scored interactions", len(s)),
        (f"{top} risks", int((s.triage == top).sum())),
        (f"Assets with a {top} risk", sum(1 for b in worst.values() if b == top)),
    ]
    tiles_html = "".join(
        f'<div class="tile"><div class="v">{v}</div><div class="k">{_e(k)}</div></div>'
        for k, v in tiles
    )

    legend = (
        "".join(
            f'<span class="key"><i style="background:{cols[b][0]}"></i>{_e(b)}</span>'
            for b in reversed(order)
        )
        + '<span class="key"><i style="background:var(--muted)"></i>not scored</span>'
    )

    # asset x hazard heat table
    hz = sorted(s.hazard.unique())
    piv = (
        s.pivot_table(
            index="asset_id", columns="hazard", values="worst_R", aggfunc="max"
        )
        if len(s)
        else pd.DataFrame()
    )
    names = {a.asset_id: a.name for a in project.assets}
    types = {a.asset_id: a.asset_type for a in project.assets}
    asset_order = sorted(
        names,
        key=lambda x: (
            -rank.get(worst.get(x, ""), -1),
            -(piv.loc[x].max() if x in piv.index else -1),
            x,
        ),
    )
    head = "".join(f"<th>{_e(h.replace('_', ' '))}</th>" for h in hz)
    body = []
    for aid in asset_order:
        cells = []
        for h in hz:
            v = (
                piv.at[aid, h]
                if aid in piv.index and h in piv.columns
                else float("nan")
            )
            if pd.isna(v):
                cells.append('<td class="na">–</td>')
                continue
            b = sc.band(int(v)).label
            bg, fg = cols[b]
            cells.append(
                f'<td style="background:{bg};color:{fg}" '
                f'data-tip="{_e(aid)} · {_e(h)} · worst R {int(v)} ({_e(b)})">'
                f"{int(v)}</td>"
            )
        body.append(
            f"<tr><th class='row'>{_e(aid)}<span>{_e(names[aid])} · "
            f"{_e(types[aid])}</span></th>{''.join(cells)}</tr>"
        )
    heat = (
        (
            f'<table class="heat"><thead><tr><th></th>{head}</tr></thead>'
            f"<tbody>{''.join(body)}</tbody></table>"
        )
        if hz
        else "<p>No scored rows.</p>"
    )

    # band counts per asset class: stacked bars + numbers
    bars = []
    if len(s):
        s["asset_type"] = s.asset_id.map(types)
        ct = pd.crosstab(s.asset_type, s.triage).reindex(columns=order, fill_value=0)
        mx = int(ct.sum(axis=1).max()) or 1
        for t, row in ct.sort_values(list(reversed(order)), ascending=False).iterrows():
            segs = "".join(
                f'<span style="width:{100 * int(row[b]) / mx:.2f}%;'
                f'background:{cols[b][0]}" '
                f'data-tip="{_e(t)} · {_e(b)}: {int(row[b])}"></span>'
                for b in reversed(order)
                if row[b]
            )
            nums = " · ".join(
                f"{_e(b)} {int(row[b])}" for b in reversed(order) if row[b]
            )
            bars.append(
                f'<div class="bar"><div class="bl">{_e(t)}</div>'
                f'<div class="bt">{segs}</div><div class="bn">{nums}</div></div>'
            )

    # top risks
    tops = s.sort_values(["worst_R"], ascending=False).head(15)
    trs = "".join(
        f"<tr><td>{_e(r.asset_id)}</td><td>{_e(r.element_name)}</td>"
        f"<td>{_e(r.indicator)}</td><td class='num'>{int(r.worst_R)}</td>"
        f"<td><b style='color:inherit'><i class='sw' "
        f"style='background:{cols[r.triage][0]}'></i>{_e(r.triage)}</b></td>"
        f"<td>{_e(r.triage_period)}</td></tr>"
        for r in tops.itertuples()
    )
    resp = ""
    if reg is not None and len(reg):
        n_open = int((reg.response == "OPEN").sum())
        resp = (
            f"<p class='note'>Response coverage: "
            f"{int((reg.response == 'covered').sum())} covered, {n_open} open, "
            f"{int((reg.response == 'not required').sum())} not required.</p>"
        )

    data = json.dumps(
        {
            "generated": pd.Timestamp.now().isoformat(timespec="minutes"),
            "inputs": project.inputs_hash(),
        }
    )
    asset_map = _map_svg(project, worst, cols, len(project.assets) <= 30)
    band_legend = legend.rsplit(
        '<span class="key"><i style="background:var(--muted)"', 1
    )[0]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Portfolio Climate Risk</title>
<style>
:root{{--surface:#fcfcfb;--page:#f4f4f1;--ink:#0b0b0b;--ink2:#52514e;--muted:#a3a29a;
--grid:#e1e0d9;--ring:rgba(11,11,11,.10)}}
@media (prefers-color-scheme:dark){{:root{{--surface:#1a1a19;--page:#111110;
--ink:#f0efec;
--ink2:#c3c2b7;--muted:#6b6a64;--grid:#2c2c2a;--ring:rgba(255,255,255,.10)}}}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--page);color:var(--ink);
font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:24px 16px 48px}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:15px;margin:0 0 12px}}
.sub{{color:var(--ink2);margin:0 0 20px}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;
margin-bottom:16px}}
.tile,.card{{background:var(--surface);border:1px solid var(--ring);border-radius:10px}}
.tile{{padding:14px 16px}} .tile .v{{font-size:28px;font-weight:600;
font-variant-numeric:tabular-nums}} .tile .k{{color:var(--ink2);font-size:12px}}
.card{{padding:16px;margin-bottom:16px;overflow-x:auto}}
.grid2{{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:16px}}
@media (max-width:820px){{.grid2{{grid-template-columns:1fr}}}}
.legend{{display:flex;flex-wrap:wrap;gap:14px;color:var(--ink2);font-size:12px;
margin-bottom:8px}}
.key i,.sw{{display:inline-block;width:10px;height:10px;border-radius:50%;
margin-right:6px;vertical-align:-1px}}
.map{{width:100%;height:auto}} .mapbg{{fill:var(--page)}}
.lbl{{fill:var(--ink2);font-size:11px}}
table{{border-collapse:separate;border-spacing:2px;font-size:12px}}
.heat td{{min-width:44px;text-align:center;border-radius:4px;padding:5px 4px;
font-variant-numeric:tabular-nums;font-weight:600}}
.heat td.na{{color:var(--muted);font-weight:400}}
.heat thead th{{color:var(--ink2);font-weight:500;vertical-align:bottom;padding:4px}}
.heat th.row{{text-align:left;white-space:nowrap;padding-right:10px;font-weight:600}}
.heat th.row span{{display:block;font-weight:400;color:var(--ink2);font-size:11px}}
.bar{{display:grid;grid-template-columns:150px 1fr;gap:4px 10px;margin:8px 0}}
.bl{{color:var(--ink2);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
.bt{{display:flex;gap:2px;height:14px}}
.bt span{{display:block;height:100%}} .bt span:first-child{{border-radius:4px 0 0 4px}}
.bt span:last-child{{border-radius:0 4px 4px 0}}
.bn{{grid-column:2;color:var(--ink2);font-size:12px}}
.top td,.top th{{text-align:left;padding:6px 10px;border-bottom:1px solid var(--grid)}}
.top th{{color:var(--ink2);font-weight:500}} .num{{text-align:right!important;
font-variant-numeric:tabular-nums}}
.note{{color:var(--ink2);font-size:12px}}
#tip{{position:fixed;pointer-events:none;background:var(--surface);color:var(--ink);
border:1px solid var(--ring);box-shadow:0 2px 10px rgba(0,0,0,.15);border-radius:6px;
padding:6px 8px;font-size:12px;display:none;max-width:320px;z-index:9}}
</style></head><body><main>
<h1>{_e(ch.name)}</h1>
<p class="sub">Portfolio climate risk · {_e(ch.scenario)} ·
periods {_e(", ".join(periods))}
· scale {_e(ch.scoring.family.value)} · worst band over all periods</p>
<div class="tiles">{tiles_html}</div>
<div class="grid2">
<section class="card"><h2>Assets by worst risk band</h2>
<div class="legend">{legend}</div>{asset_map}
</section>
<section class="card"><h2>Risk bands by asset class</h2>
<div class="legend">{band_legend}</div>
{"".join(bars) or "<p>No scored rows.</p>"}{resp}</section>
</div>
<section class="card"><h2>Worst Risk score by asset and hazard</h2>
<div class="legend">{legend}</div>{heat}
<p class="note">Cell = highest R = L × C over the asset's elements and all periods;
colour
= its band. – = not exposed or not yet scored.</p></section>
<section class="card"><h2>Top risks</h2>
<table class="top"><thead><tr><th>asset</th><th>element</th><th>indicator</th>
<th class="num">worst R</th><th>band</th><th>period</th></tr></thead>
<tbody>{trs}</tbody>
</table></section>
<p class="note">Generated by crc-pievc · {_e(json.loads(data)["generated"])} · inputs
{_e(project.inputs_hash())}</p>
</main><div id="tip" role="tooltip"></div>
<script>
const tip=document.getElementById('tip');
document.addEventListener('mousemove',e=>{{const t=e.target.closest('[data-tip]');
if(!t){{tip.style.display='none';return}}tip.textContent=t.dataset.tip;
tip.style.display='block';tip.style.left=Math.min(e.clientX+12,innerWidth-330)+'px';
tip.style.top=(e.clientY+12)+'px'}});
</script></body></html>"""


def write(project: Project, ws: pd.DataFrame, reg: pd.DataFrame | None = None):
    d = project.out / "reports"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "portfolio_dashboard.html"
    f.write_text(render(project, ws, reg), encoding="utf-8")
    return f
