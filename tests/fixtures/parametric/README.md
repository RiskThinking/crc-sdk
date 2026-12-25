# Expected results for parametric covers

Each file holds the hazard and loss of a set of years, one cover with its
pricing, and the premium and metrics that the cover must give on them. A metric
written as `{"either": [a, b]}` falls on a step of the sample, and both values
pass. Tolerances are in the file.

The files in `design/` hold a template, a goal and a budget instead of a stated
cover, and the terms that the design must find. Some also hold a second sample,
with the metrics of the designed cover on it. The files in `joint/` do the same
for three sites with one goal and one budget on their total.

The cases come from `parity/crc/cases` in
[parametric-insurance-design](https://github.com/marc272/parametric-insurance-design)
and their content is unchanged. The files in `design/` and
`joint/` are written on one line.
The licences differ from the licence of this repository:

| Files | Licence | Source |
| --- | --- | --- |
| `*-handmade.json`, `*-synthetic*.json` | CC0-1.0 | Values chosen by hand or drawn from a seeded generator |
| `*-thesis*.json` | CC-BY-4.0 | See below |

Attribution for `*-thesis*.json`:

- Marc Prinzing, parametric-insurance-design, `parity/tests/data/thesis_eventset/`,
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode). Changes: a
  subsample of 160 years, one or three assets per case.
- Hazard data: Sparks, N. and Toumi, R. (2024). The Imperial College Storm Model
  (IRIS) Dataset. Scientific Data 11, 424,
  <https://doi.org/10.1038/s41597-024-03250-y>. Dataset:
  <https://doi.org/10.6084/m9.figshare.c.6724251.v1> (CC BY 4.0).
