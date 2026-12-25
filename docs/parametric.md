# Parametric covers

[Docs index](README.md) · [Annual insured loss](insurance.md)

A parametric cover pays on the hazard measured at a site, not on the assessed
loss. Its payout can therefore be too low or too high for the damage of a given
year. `LossResult.evaluate_covers()` sets the payouts of one or more covers
against the losses of a `LossRun`, year by year, so you can see how much of the
loss each cover carries and at what premium. `LossResult.design_covers()` finds
the terms that do best for a goal and a budget.

## Simulate losses with their hazard

A cover needs the loss and the hazard of every site and year. Run a
single-peril `LossRun` with `include_components=True` and `include_ranks=True`,
and evaluate the result in memory. A saved artifact doesn't hold hazard values.

```python
from crc_framework import AnnualLossSpec, DepthAboveGround, Impact, LengthUnit, Ratio, RatioUnit, Tail
from crc_sdk import Assets, Dataset, LossRun, ParametricCover, PayoutKind, Period, PolicyColumns, Pricing, Probability, Variable

assets = Assets({
    "asset_id": ["warehouse", "depot"],
    "longitude": [24.0, 24.3],
    "latitude": [60.0, 60.1],
    "replacement_value": [800_000.0, 400_000.0],
})
depth = DepthAboveGround(unit=LengthUnit.METRE)
hazard = Variable("example:flood-depth", measurement=depth)
damage = Impact.linear(
    slope=0.22,
    minimum=0.0,
    maximum=1.0,
    input=depth,
    output=Ratio(unit=RatioUnit.FRACTION),
)
probabilities = [0.0, 0.5, 0.8, 0.9, 0.98, 0.995, 1.0]

def simulate(period, warehouse_depths, depot_depths, seed=20261027):
    width = len(probabilities)
    data = Dataset.from_quantiles(
        {
            "support_id": ["west"] * width + ["east"] * width,
            "longitude": [24.0] * width + [24.3] * width,
            "latitude": [60.0] * width + [60.1] * width,
            "probability": probabilities * 2,
            "value": warehouse_depths + depot_depths,
        },
        variable=hazard,
        period=period,
        probability=Probability.annual(tail=Tail.UPPER),
    )
    return LossRun(
        data.evaluate(assets).probabilities(probabilities).impact(
            "damage", damage, variable=hazard,
        ),
        damage_response="damage",
        peril="river_flood",
        policy=PolicyColumns(
            total_insured_value="replacement_value",
            currency="USD",
            valuation_basis="2026 replacement value",
        ),
        spec=AnnualLossSpec(trials=2_000, seed=seed),
        include_components=True,
        include_ranks=True,
    ).read()

baseline = simulate(
    Period.window(1981, 2010),
    [0.0, 0.0, 0.2, 0.4, 1.0, 1.5, 2.0],
    [0.0, 0.0, 0.1, 0.2, 0.9, 1.6, 2.5],
)
```

The loss is what the run returns, after its deductible, limit and share. To
measure a cover against the owner's full loss, use a policy without these terms,
as here. The probabilities must reach well beyond the tail level you report. The
years above the last interior probability depend on how the curve is completed.

## State covers

A `ParametricCover` has a kind, thresholds in the unit of the hazard, and amounts
in the currency of the run. Larger hazard values are the severe side. A cover
pays nothing below its first threshold.

| Kind | Thresholds | Amounts | Payout |
| --- | --- | --- | --- |
| `LINEAR` | Attachment, exhaustion | The limit | Rises linearly from zero at the attachment to the limit |
| `STEP` | One or more | One per threshold | The amount of the highest threshold reached |
| `PIECEWISE_LINEAR` | Two or more | One per threshold | Interpolated between thresholds, constant above the last |
| `BINARY` | The trigger | One | The full amount from the trigger |

Amounts must not decrease as the hazard rises, unless you pass `monotone=False`.

```python
stepped = ParametricCover(
    PayoutKind.STEP, thresholds=[0.3, 1.0], amounts=[50_000.0, 180_000.0],
)
linear = ParametricCover(
    PayoutKind.LINEAR, thresholds=[0.2, 2.0], amounts=[350_000.0],
)
smaller = ParametricCover(
    PayoutKind.LINEAR, thresholds=[0.2, 2.0], amounts=[175_000.0],
)
assert ParametricCover.from_json(stepped.to_json()) == stepped
```

## Compare covers

Give each cover a label. A single cover applies its terms to every site. A
mapping states one cover per asset ID and must name every site of the run.

```python
covers = {
    "stepped": stepped,
    "by site": {"warehouse": linear, "depot": smaller},
}
pricing = Pricing.cost_of_capital(rate=0.08, level=0.99)
result = baseline.evaluate_covers(covers, pricing=pricing)

def total(result, metric):
    return {
        row["cover"]: row["value"]
        for row in result.table.to_pylist()
        if row["asset_id"] is None and row["metric"] == metric and row["level"] in (None, 0.95)
    }

print(total(result, "premium"), total(result, "tail_coverage"))
```

`result.table` is an Arrow table with one row per cover, site, metric and level.
A null `asset_id` marks the owner's total over all sites. `level` is a
non-exceedance level, or a return period in years for the metrics that end in
`_return_level`. `sample` is null for a cover whose terms you state yourself. For
a designed cover it tells whether the years are those of the design.

`Pricing.pure()`, the default, charges the expected annual payout.
`Pricing.cost_of_capital(rate=r, level=q)` charges
`(1 - r) * E[payout] + r * CVaR_q(payout)`. The premium comes from the same
simulated years as the metrics. Each site has its own contract, so the premium of
the total is the sum of the sites' premiums.

| Metric | Meaning |
| --- | --- |
| `expected_loss`, `expected_payout`, `premium` | Annual means, and the price of the cover |
| `expected_uncovered` | Mean uncovered loss, the part of a year's loss above its payout |
| `coverage_ratio` | Share of the expected loss that payouts cover, without payouts above the loss |
| `payout_to_loss_ratio` | Expected payout over expected loss, with payouts above the loss |
| `tail_coverage` | The coverage ratio within the worst years by loss, beyond `level` |
| `cvar_uncovered_to_loss` | CVaR of the uncovered loss over CVaR of the loss |
| `false_negative_rate` | Share of the years with a loss that have no payout |
| `false_positive_rate` | Share of the years without a loss that have a payout |
| `rmse`, `correlation` | Distance and linear correlation between payout and loss |
| `var_*`, `cvar_*`, `*_return_level` | Tail of `loss`, `payout`, `uncovered` and `net_loss` |

The net loss is the loss less the payout plus the premium. A metric is null where
it is undefined, such as a ratio to a loss of zero. On the total, a payout at one
site counts against a loss at another, so its coverage can exceed that of each
site.

A tail metric rests on few years: with 2,000 trials, 20 lie beyond level 0.99.
Use the default 20,000 trials or more before you rely on it.

## Design a cover

Replace the terms to be found with a `FreeTerm`, and pass the template, a goal and
a budget to `design_covers()`. A free threshold needs a `grid` of candidates. A
free amount takes optional `lower` and `upper` bounds.

```python
from crc_sdk import Budget, FreeTerm, Objective

template = ParametricCover(
    PayoutKind.STEP,
    thresholds=[FreeTerm(grid=[0.2, 0.3, 0.4]), 1.0],
    amounts=[FreeTerm(), FreeTerm()],
)
design = baseline.design_covers(
    template,
    Objective.weighted_cvar(alpha=0.5, beta=0.95),
    budget=Budget.ratio(0.6),
)
print(design.covers["warehouse"], design.premium, design.unique)
```

| Goal | Minimises |
| --- | --- |
| `Objective.mse()` | The mean squared difference between loss and payout |
| `Objective.expected_uncovered()` | The mean uncovered loss |
| `Objective.weighted_cvar(alpha=a, beta=b)` | `a * CVaR_b(uncovered) + (1 - a) * E[uncovered]` |

Which goal suits you depends on what you want the cover to do. Design with more
than one and compare the results in `evaluate_covers()`.

`Budget.ratio(k)` allows a premium of up to `k` times the expected loss, and
`Budget.amount(x)` up to `x`, for a run with one site. `limit` caps the payout of
each site's cover in a year. The last two goals always gain from a higher payout, so they need a
budget, a `limit` or an upper bound on every free amount. The mean squared error
can't be combined with a budget and `Pricing.cost_of_capital`.

`expected_uncovered` and `weighted_cvar` use the HiGHS solver:

```sh
python -m pip install "crc-sdk[parametric]"
```

By default, each site is designed on its own. Every combination of the threshold grids is
tried, up to `max_grid_points`, and the amounts are optimal for each combination.
At 20,000 trials, expect up to a few seconds per combination, and longer with more
trials.

The result tells you how firm the terms are:

- `unidentified` lists the positions of amounts that no simulated year pays. The
  data say nothing about them, and they take the lowest value allowed.
- `unique` is false if other terms on the grid reach the same goal, and `None` if
  that wasn't established. `expected_uncovered` and `weighted_cvar` favour low
  amounts among equally good ones.

### Design the covers of one owner jointly

An owner of several sites may care about the total loss of a year, not about each
site. `DesignScope.JOINT` applies the goal and the budget to the total over all
sites. Every site keeps its own cover, and the thresholds must be stated.

```python
from crc_sdk import DesignScope

joint = baseline.design_covers(
    ParametricCover(
        PayoutKind.STEP, thresholds=[0.3, 1.0], amounts=[FreeTerm(), FreeTerm()],
    ),
    Objective.expected_uncovered(),
    budget=Budget.ratio(0.6),
    scope=DesignScope.JOINT,
)
print(joint.covers["depot"], joint.premium[None], joint.unique[None])
```

A payout at one site then counts against a loss at another. The key `None` holds
the values of the total, and `Budget.amount()` works with any number of sites.

- **The split between sites may not be unique.** Several splits of the same total
  payout can reach the same goal, and `covers` holds one of them.
  `joint.unique[None]` is false in that case. Agree on a split before you rely on
  the terms of a single site.
- **A site may have no premium of its own.** With `Pricing.cost_of_capital`, the
  price depends on the tail of the total, so `joint.premium` and the premium and
  net loss rows of a site are null. With `Pricing.pure()`, a site's premium is its
  expected payout.

### Check a design on other years

A design fits the years it was made on, so its metrics there are optimistic.
Evaluate it on a run with another seed. `sample` is then `"test"` instead of
`"design"`. The cover keeps the premium of its design, and `pricing` applies only
to the covers you state yourself.

```python
fresh = simulate(
    Period.window(1981, 2010),
    [0.0, 0.0, 0.2, 0.4, 1.0, 1.5, 2.0],
    [0.0, 0.0, 0.1, 0.2, 0.9, 1.6, 2.5],
    seed=20261028,
)
checked = fresh.evaluate_covers({"designed": design, "stepped": stepped})
print(total(checked, "coverage_ratio"), set(checked.table["sample"].to_pylist()))
```

## Compare scenarios

Evaluate the same covers on one run per scenario or period. With the same book
and `AnnualLossSpec`, both runs draw the same ranks, so their years are paired and
the difference comes from the hazard.

```python
future = simulate(
    Period.window(2041, 2070),
    [0.0, 0.0, 0.3, 0.6, 1.4, 2.0, 2.6],
    [0.0, 0.0, 0.2, 0.4, 1.2, 2.1, 3.1],
)
later = future.evaluate_covers(covers, pricing=pricing)
for metric in ("expected_loss", "expected_uncovered", "tail_coverage"):
    print(metric, total(result, metric), total(later, metric))
```

Each evaluation prices the covers on its own run. `losses` holds the metadata of
that run, `covers` the terms per site, and `pricing` the premium rule. A
`hazard_completion` is part of neither the run identity nor the metadata. Record
it yourself if you pass one, because it changes the payouts in the years beyond
the requested probabilities.
