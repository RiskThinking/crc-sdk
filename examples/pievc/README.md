# PIEVC reporting examples

Presentation built on the `crc_sdk.pievc` public API. Nothing here is part of the SDK.
Copy these files and change the wording, sections and branding for each engagement.

| file | what it renders |
|---|---|
| `reports.py` | the six gate deliverables as Markdown: charter and work plan, boundary memo, climate profile and data sufficiency, risk assessment (with portfolio tables for that tier), engineering memo, final report and action plan; `.docx` through pandoc when it is installed |
| `dashboard.py` | a self-contained portfolio dashboard in HTML (map, asset × hazard heat table, band counts per class, top risks; light and dark) |
| `render.py` | a driver that reads a PIEVC project and writes both into `<project>/outputs/reports/` |

```bash
python examples/pievc/render.py path/to/project --docx
python examples/pievc/render.py path/to/portfolio_project --dashboard
```

The tests in `tests/pievc` render these examples against synthetic projects.
