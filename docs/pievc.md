# PIEVC climate risk assessment

<!-- requires: crc_sdk.pievc -->

[Docs index](README.md) · [Evaluation](evaluation.md) · [Python interface](api-reference.md)

`crc_sdk.pievc` runs the deterministic parts of a PIEVC (Protocol v11, High
Level Screening Guide, or Large Portfolio) infrastructure climate risk
assessment on CRC hazard data. It keeps the records that people sign off.
Install the extra:

```sh
pip install "crc-sdk[pievc]"
```

The module is the engine. It writes data (parquet, CSV and the workshop
workbook) and gate records, never reports. Professional judgement is captured,
not computed. Examples are Consequence scores with their rationale, capacities,
treatments and sign-offs. Report and dashboard examples built on this interface
live in [`examples/pievc`](../examples/pievc).

## Stages and what the module does

| Stage | Engine | People | Gate |
| --- | --- | --- | --- |
| Charter | `init_project`, `Charter` validation | Tier, tolerances, team | `Gate.CHARTER` |
| Definition | Assets to H3 r5, scope checks | Assets, boundaries | `Gate.DEFINITION` |
| Data | Elements (`expand_elements`), climate profile (`build_profile`), sufficiency findings (`assess_sufficiency`) | Indicators, finding dispositions | `Gate.DATA_SUFFICIENCY` |
| Risk | Worksheet, Exposure pre-screen, R = L × C, triage (`build_worksheet`, `score_worksheet`), workshop round-trip (`export_workbook`, `import_workbook`) | Consequence and rationale | `Gate.RISK_MATRIX` |
| Engineering | Load at the design return period, VR or margin, effective return period (`analyse_engineering`) | Capacities, judgement | `Gate.ENGINEERING` (not in HLSG) |
| Handover | Residual risk, priority, risk register (`evaluate_actions`) | Treatments, owners | `Gate.HANDOVER` |

A sign-off stores a hash of every file its gate depends on, so a later edit
turns the gate `GateState.STALE`.

## Screen one asset

The quickstart uses a quantile table as the hazard source, so it runs offline.
With the default `HazardSourceKind.CRC_OPEN`, `build_profile` reads CRC Open
return levels at the asset's H3 r5 cell.

```python
import numpy as np
import pandas as pd
import yaml

import crc_sdk.pievc as pievc

root = pievc.init_project("wwtp", "Example screening", tier=pievc.Tier.HLSG)

# Keep one indicator: annual-maximum 24 h rainfall above 100 mm.
indicators = yaml.safe_load((root / "indicators.yaml").read_text())
indicators["indicators"] = [
    i for i in indicators["indicators"] if i["indicator_id"] == "rx1day_100"
]
(root / "indicators.yaml").write_text(yaml.safe_dump(indicators))

# A Gumbel quantile curve per window, rising 10 mm per window.
q = np.array([0.01, 0.1, 0.5, 0.9, 0.98, 0.99, 0.995, 0.999])
rows = [
    {"variable": "rx1day", "scenario": "ssp585", "window_start": start,
     "window_end": start + 9, "asset_id": "WWTP01", "q": p,
     "value": 60 + 10 * k - 12 * np.log(-np.log(p))}
    for k, start in enumerate((2021, 2046, 2076)) for p in q
]
pd.DataFrame(rows).to_parquet(root / "hazard.parquet")
charter = yaml.safe_load((root / "charter.yaml").read_text())
charter["hazard"] = {"source": "table", "table_path": "hazard.parquet"}
(root / "charter.yaml").write_text(yaml.safe_dump(charter))

project = pievc.Project.load(root)
profile, notes = pievc.build_profile(
    project, pievc.make_source(project.charter, project.root)
)
print(profile[["period", "p_annual", "likelihood"]])
```

`p_annual` is the annual probability that the indicator is met: 3.5% now, 7.9%
around 2050 and 17% around 2080. `likelihood` scores it on the charter's scale.

## Score, triage and sign off

```python
worksheet, _ = pievc.build_worksheet(project, profile)
drainage = worksheet.row_id == "WWTP01|E07|rx1day_100"
worksheet.loc[drainage, ["C_service", "rationale"]] = [5, "Site floods the process area"]
worksheet = pievc.score_worksheet(project, worksheet)
print(worksheet.loc[drainage, ["R_baseline", "R_2050", "R_2080", "triage"]])
print(pievc.summary(project, worksheet))
print(pievc.gate_state(project, pievc.Gate.CHARTER))
```

In a workshop, `export_workbook` writes the same matrix as a protected workbook.
Composite Consequence, Risk and triage are live formulas in it.
`import_workbook` merges the edits back. It reports conflicts and rejects a
Consequence score without a rationale. `check_gate` lists what still blocks a
gate. `sign_gate` records the sign-off, with an override reason when the gate is
not ready.

## Command line

```sh
python -m crc_sdk.pievc init my_site --name "My site" --tier full
python -m crc_sdk.pievc profile my_site
python -m crc_sdk.pievc worksheet my_site
python -m crc_sdk.pievc gate my_site
```

The commands cover every stage: `init`, `check`, `elements`, `profile`,
`sufficiency`, `worksheet`, `import`, `triage`, `engineer`, `actions` and
`gate`.

## Large portfolios

`Tier.PORTFOLIO` pulls hazard once per H3 r5 cell, which assets in one cell
share. Consequence is scored once per archetype (asset class × element ×
indicator) in `outputs/archetypes.xlsx`, and each member asset inherits it.
Per-asset exceptions go in `asset_overrides.csv`, and each needs its own
rationale. `build_archetypes` and `apply_archetypes` do the same from Python.

## Data notes

- CRC Open serves `ssp585` in 10-year windows from 2021. The baseline period is
  therefore realised by the earliest window, and this proxy is logged as a
  data limitation.
- Temperatures arrive in Kelvin and are converted to °C.
- Indicator probabilities and design-return-period loads come from
  crc-framework. Each quantile curve is fitted with `fit_quantiles`: right
  Gumbel or GEV for annual maxima, totals and counts, left Gumbel or minimum
  Weibull for annual minima, and a hurdle fit when several knots sit at the
  lowest value (such as years with no hot days). A flat curve is a point mass.
  A curve with too few knots for a fit is completed to declared endpoints with
  `TailCompletion` and flagged `tail_completed`.
- Indicator thresholds may be stated in any compatible unit (for example `cm`
  or `in` for rainfall, `degF` for temperature, `km/h` for wind) and are
  converted to the variable's canonical unit before scoring. `Project.load`
  rejects units that cannot be converted.
- A quantile table may carry a `units` column; its values are converted to the
  canonical unit. Without one, values are taken to be in canonical units
  (mm, °C, m/s, m, days), except that temperatures above 150 are read as
  Kelvin. Identifier columns (`asset_id`, `h3_r5`) are read as exact text.
- Count indicators (days per year) give the annual probability of exceeding
  the count. The engineering analysis marks them "VR not applicable", because
  they need targeted simulation or engineering judgement.
