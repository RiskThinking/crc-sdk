# CRC SDK release notes

[Docs index](README.md)

## Unreleased

- `LossRun(..., include_ranks=True)` returns the primary rank of every interest
  and trial, and the hazard value at that rank, as `LossResult.primary_ranks`
  and `LossResult.hazard_values`. `hazard_completion` gives explicit hazard
  endpoints when the probability grid omits rank 0 or 1. The `annual-loss`
  format doesn't change. [Annual insured loss](insurance.md)
- `LossResult.evaluate_covers()` measures one or more `ParametricCover`s, which
  pay on the hazard at each site, against the losses of the same simulated
  years. The `ParametricResult` table gives premium, coverage, basis risk and
  tail metrics per site and for the owner's total.
  [Parametric covers](parametric.md)
- `LossResult.design_covers()` finds the `FreeTerm`s of a cover for an
  `Objective`, within a `Budget` and a payout limit, for each site or, with
  `DesignScope.JOINT`, for the owner's total. Two of the three objectives
  need the new optional extra `crc-sdk[parametric]`, which installs the HiGHS
  solver. [Design a cover](parametric.md#design-a-cover)

## 1.3.0

Annual insured losses, faster CRC Open inspection, and stricter station
values. This release requires `crc-framework>=1.3,<2`. The new `annual-loss`
format is `1.0`; dataset, evaluation and other artifact formats keep their
versions.

### Annual insured loss

- `LossRun` simulates annual insured losses for one peril from a named damage
  response in an evaluation and `PolicyColumns` terms. The framework draws
  correlated annual severities, varies damage around its mean with the
  `AnnualLossSpec`'s `SecondaryUncertainty`, and applies the terms.
  [Annual insured loss](insurance.md)
- `LossRun.separate_perils` combines perils with their own coverage terms under
  an explicit `PerilDependence`.
- `LossResult.summary()` gives average annual loss, VaR, CVaR, return levels
  and component contributions, and `future.compare(baseline)` pairs climate
  runs on the same trials.
- `LossArtifact` reopens a saved Annual Loss 1.0 sample, which records the
  simulation specification, the secondary uncertainty model, source evidence
  and the execution report, to recompute metrics without simulating again.

### Performance

- The first `CRCOpen().inspect()` in a process takes about 1.9 s instead of
  5.3 s, and repeated calls about 0.4 s instead of 2.5 s. The release index is
  parsed without re-encoding each entry, each distinct period is built once,
  and crc-framework 1.3 compares measurements faster.

### Sources

- GHCNh, ISD and `ECCCDaily` accept air temperatures within the WMO world
  records, −89.2 °C to 56.7 °C. Reports outside them are missing with
  `source_no_data`. GHCNh and ISD previously accepted ISD's storage range of
  −93.2 °C to 61.8 °C. [Sources](sources.md)
- `ECCCDaily` no longer returns precipitation, rain or snowfall amounts that
  ECCC flags as accumulated over several days (`A`, `F`), uncertain (`C`) or
  possibly absent (`L`) as daily amounts. They are missing with
  `source_no_data` and the flag in the message.
- A station source whose complete catalogue lists no stations raises
  "station catalogue lists no stations" instead of reporting the requested
  station IDs as unknown.
- NEX records the licence and attribution of the file it reads its calendar
  from, as it already did for the data windows.
- The sources guide explains how to join `IBTrACS` results to NOAA's columns
  on storm and time, and that station sources run no temporal or neighbour
  quality checks.

### Upgrading from 1.2

- **Saved evaluations with built-in models:** crc-framework 1.3 changes the
  spei tables, so the built-in models move from version `2026.10.1` to
  `2026.12.1`. An evaluation file written by 1.2 with any `Impact.builtin`
  response no longer opens and fails with `registry_unavailable`, naming both
  versions. Run the evaluation again. Built-in resolution IDs change; apart
  from spei, the resolved values are the same. Evaluations with only custom
  impacts are unaffected.
  [Framework 1.3.0 release notes](https://github.com/RiskThinking/crc-framework-rs/blob/main/docs/releases.md#130)
- **Changes that alter results:** spei now resolves for 151 countries that have
  a national energy row but no water row, such as DEU, using the world water
  value. Station temperatures outside the world records and flagged ECCC
  amounts become missing. Skew-normal fits can reach a lower error, so their
  parameters may differ slightly.
- **Annual loss prereleases:** `AnnualLossSpec(damage_cv=cv)` from the 1.3
  alphas is `AnnualLossSpec(secondary_uncertainty=SecondaryUncertainty.beta(cv))`,
  with the same draws for the same seed. Regenerate loss files written by
  1.3.0a1 to a3.

## 1.2.0

Faster ingestion and fitting of large quantile tables, fewer rows lost when a
fit fails, source fixes for IBTrACS, GHCNh and ISD, and a new CRC Open release.
This release requires `crc-framework>=1.2,<2`. Dataset, evaluation and other
artifact formats keep their versions.

### Quantile tables and fitting

- `QuantileColumns(cell=...)` locates curves by an integer H3 cell column.
  All cells share one resolution, which becomes the dataset's index
  resolution. [Supply quantile tables](datasets.md#supply-quantile-tables)
- `QuantileColumns(probabilities=...)` reads one list of knots per curve.
- `Dataset.from_quantiles` normalises tables column by column and checks every
  curve's knots at once: 200,000 curves of 99 knots take 4.4 s, about 45 times
  faster than in 1.1.0. Results are unchanged.
- Quantile fits stream batch by batch, and `Runtime(workers=n)` fits up to n
  batches in worker processes. Output is identical for every n.
  [Reuse an execution or stream it](execution.md#reuse-an-execution-or-stream-it)
- crc-framework 1.2 solves location and scale exactly for each trial shape, so
  fits are many times faster and reach the least-squares optimum.
- `FitFailure.KEEP_EVIDENCE` keeps a row's supplied knots when every
  candidate fails, instead of skipping the row. The report records the same
  warning and fit record as the other policies.
- Quantile evidence whose knots all share one value is fitted as a point mass
  at that value, with no fit record, instead of failing every candidate.
- `HurdleQuantileFit(atom_probability=None)` reads the point mass from the
  knots at `atom_location`, so one specification fits curves with and
  without a run of zeros.

### Sources

- IBTrACS returns only the points the chosen agency reported, at the
  agency's own position, instead of every point of the file at its combined
  position. Agencies that report few points return far fewer rows and read
  faster. `WMO` keeps the combined position and returns the points with a
  responsible agency. [Sources](sources.md)
- Named annual GHCNh and ISD reads set aside a station-year whose file holds a
  report that cannot be decoded, as an `UnavailableStationYear` diagnostic,
  and return the other selected stations instead of failing the whole read.
  `observations()` still raises on such a file. [Sources](sources.md)

### CRC Open

`CRCOpen()` follows the public release pointer, which now names
`ssp585-global-2026-11-30-dataset2-v1`. The variables, scenario, paths and columns are the same;
values change.

- Future periods are ten-year climatologies around each horizon: 2050 is
  2046–2055.
- Each curve takes the family with the least error over all its quantiles, so
  generalized Pareto, Weibull and left Gumbel fits now appear beside GEV and
  Gumbel.
- Counts of days that barely vary, such as tropical nights in the tropics, are
  stored as the exact probability of each count (`discrete` curves).
- Noisy and inaccurate inputs are left out instead of fitted. `sdii`, now
  on the same ten-year definition as the other variables, has no curve over
  parts of the Arctic, open ocean and arid regions, where the index is
  undefined or near zero. A few high-latitude blocks, including northern
  Fennoscandia (66–69°N, 27–30°E), have no window variables. As before, a
  missing row means no data; later releases fill these cells as better inputs
  become available.

Results computed from the previous release will differ. To keep reading it,
pass its index: `CRCOpen(catalog=...)`.

### Upgrading from 1.1

- Scripts that fit with `Runtime(workers=n)`, n > 1, need an
  `if __name__ == "__main__":` guard.
- Quantile fitting no longer needs a `memory_limit` large enough for the whole
  selection.
- Fitted parameters can differ slightly from 1.1 for the same data, because
  quantile fits now reach the least-squares optimum. Results are at least as
  close to the evidence.
- Fit records reference fitting format 1.1. A record with an inferred atom
  (`atom_probability: null`) needs crc-framework 1.2 to read; all other
  records still read with 1.0 and 1.1.

## 1.1.0

Faster reads and evaluation with less memory and disk, built-in impact models
that state their calibration facts, more data accepted from NEX-GDDP-CMIP6,
station and JRC sources, and support for DuckDB 2.x. This release requires
`crc-framework>=1.1,<2`. Dataset, evaluation and other artifact formats keep
their versions.

### Performance

Results, metadata and reports are the same as in 1.0.1, apart from retrieval
times.

- Evaluation reads only the rows its assets can match. CRC Open skips files
  whose extent misses every asset, and local Dataset files skip row groups
  whose statistics exclude the selection and decode only the selected rows.
  One site against a local 163k-row file takes 0.07 s instead of 5.6 s.
- CRC Open parses only the release index entries a selection can use. The
  first read in a process takes 0.68 s instead of 3.5 s.
- Evaluating many assets repeats less work. 10,000 sites take 92 s instead of
  147 s.
- Long streams check row keys out of core and compress replay batches. A full
  read of one CRC Open variable (4.25M rows) takes 14 s instead of 38 s and
  482 MB of temporary disk instead of 3.1 GB.
- `Runtime(workers=...)` now also downloads ahead in parallel: CRC Open files,
  GHCNh and ISD station-years, JRC return-period windows and Zarr chunks. One
  worker keeps the serial behaviour.
- Downloaded files move into the execution scope instead of being copied.
  Cached snapshots are copy-on-write clones on APFS, Btrfs and XFS.
- Arrow curves decode column by column through the framework's typed
  constructors.
- `crc-framework` 1.0.1 and later build and query numerical laws natively.

### Impact models

`crc-framework` 1.1 records the calibration facts of seven built-in impact
models, so they bind to data that declares the same measurement and refuse
data that does not.
[Framework 1.1.0 release notes](https://github.com/RiskThinking/crc-framework-rs/blob/main/docs/releases.md)

- Fire-weather damage applies only in the wildland-urban interface.
  `BuiltinImpact.FIRE_WEATHER_INDEX` requires
  `WildfireContext(wildland_urban_interface=...)`, usually bound to a boolean
  asset column, and assets outside the interface get zero damage.
  [Evaluation](evaluation.md)
- `BuiltinImpact.HOT_DAYS` is retired and fails data binding with
  `model_retired`.
- The evaluation schema references impact context format 1.1, which adds the
  wildfire context. Every existing evaluation artifact stays valid.

### Data accepted

- NEX-GDDP-CMIP6 reads models on their native 365-day and 360-day calendars.
  1.0 accepted only Gregorian calendars, which excluded 20 of 34 models.
- GHCNh and ISD recipes take `daily_coverage`, the share of hours a day needs.
  Both coverage rules still default to complete coverage, and the
  `incomplete_days` warning names the settings that relax them.
- JRC flood reads return every flooded pixel. A return period that a flooded
  pixel lacks is read as 0 m, so pixels flooded at only one return period are
  no longer dropped. Dry pixels are reported in their own note.

### Fixes

- A cache that keeps a superseded CRC Open release (`Cache.reuse`) names that
  release and the fix (`Cache.refresh`) instead of reporting only two digests.
- Closing a prefetching read early never waits for its download threads, so a
  garbage-collected read can no longer deadlock.
- Evaluation artifacts compare -0.0 and 0.0 match distances consistently
  however many assets they hold.
- Reopening an artifact that keeps a boolean context column in its output no
  longer reports a contradiction with the recorded context.

### DuckDB

`duckdb>=1.4,<3` is supported, and new installs resolve 2.x. DuckDB 2.0
changes some SQL and connection behaviour for your own queries.
[DuckDB versions](duckdb.md) lists each change and how to stay on 1.x.

## 1.0.1

Source reads now report what 1.0.0 left silent or misattributed. No interface
or format changes.

- NEX-GDDP-CMIP6 selections that reach past a scenario's published years add a
  `source_year_unavailable` warning naming those years.
- JRC flood reads whose area misses the product extent add an
  `area_outside_coverage` warning instead of an empty, complete report.
- NEX-GDDP-CMIP6 resources record the CMIP6 licence that NASA writes in each
  file's `cmip6_license` attribute.
- GHCNh and ISD station lists and hourly files are attributed to NOAA NCEI only.

## 1.0.0

This breaking release requires Python 3.11 or later and `crc-framework` 1.x.
Import data and workflow interfaces from `crc_sdk` and numerical, measurement,
and impact interfaces from `crc_framework`. To upgrade existing code, follow the
[1.0 migration guide](migration-v1.md).

- Use your own variable and scenario IDs. Declare scientific meaning using
  typed measurements and probability records. Leave scenario or period absent
  when the source does not establish them. Use a catalog when you want to
  share exact definitions. [Scientific declarations](scientific-data.md)
- Read observations before you choose a fit. A completed sample result carries
  the data and source identity needed for fitting. Query supplied quantiles
  directly. Result terminals run upstream work automatically, and an execution
  scope can share work across validation, reads, and saving. [Execution](execution.md)
- Compose independent datasets and query them at assets. Spatial matching uses
  the original data support by default. Each named impact response keeps its
  own measurement, units, and resolved model. [Collections](collections.md) ·
  [Evaluation](evaluation.md)

Dataset and evaluation artifacts use format `2.0`. Portable collection bundles,
native evidence, and taxonomy catalogs use format `1.0`. The package reads
files in these formats. [Version ledger](../crc_sdk/contracts/api/release.json)

### CRC Open availability

CRC Open is published in Dataset 2.0 format. `CRCOpen()` follows the public
release pointer, and every file is pinned by checksum in the release index.
Pass `CRCOpen(catalog=...)` to read a different release-index 1.1 document or
pointer. [CRC Open discovery](sources.md#discover-a-crc-open-release)
