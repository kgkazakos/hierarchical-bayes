# hierarchical-bayes

Partial pooling for noisy per-group estimates — the tool you reach for when you
have fourteen segments and three of them have an *n* of eleven.

If you run segmentations or MaxDiff, you already know the quiet problem. The
headline number for your big segments is solid. But the small segments — the new
market, the niche persona, the cell that only twelve people fell into — swing
wildly, and a raw mean or conversion rate read straight off the table treats a
fluke as a finding. You end up either over-trusting a number built on a handful
of responses, or throwing the small segments away entirely and losing the very
groups you were curious about.

Partial pooling is the grown-up answer. Instead of estimating each group in
isolation (no pooling) or pretending they're all the same (complete pooling),
every group borrows strength from the others in proportion to how much you can
actually trust its own data. Big segments barely move. Small, noisy segments get
pulled toward the population — exactly as far as their thinness warrants, and no
further. `hierarchical-bayes` does this, tells you how much each group moved, and
explains *why* in plain language.

## What it does

- **Two outcome types out of the box.** Continuous outcomes (ratings, scores,
  MaxDiff utilities) via a Normal-Normal random-effects model; binary outcomes
  (conversion, success, completion rates) via a Beta-Binomial model.
- **An offline analytic core.** Empirical-Bayes partial pooling with zero API
  calls and no MCMC — DerSimonian-Laird for the between-group variance on the
  continuous side, maximum-marginal-likelihood for the Beta prior on the binary
  side. Fast, deterministic, CI-tested.
- **A per-group shrinkage report.** For every group: its raw estimate, its
  pooled estimate, a 95% interval, and the fraction of that estimate drawn from
  the population. You can see at a glance which segments were too thin to trust.
- **Plain-language narration.** A built-in reading of what the pooling did —
  "Government (n=10): raw value of 40.0% pulled to 24.2%, 69% of the estimate
  comes from the population" — generated rule-based, so it ships in the JSON and
  runs offline.
- **An optional full-posterior engine.** Pass `--engine mcmc` to fit the same
  models with PyMC and get R-hat, ESS, and divergence diagnostics when you need
  calibrated uncertainty rather than a fast triage.
- **Best-worst MaxDiff, done properly.** A dedicated `maxdiff` workflow with two
  engines: aggregate best-worst counting (offline, deterministic, a population
  ranking and nothing else) and a hierarchical multinomial-logit fit that pools
  item utilities across respondents — so you also get per-respondent utilities
  (the input a segmentation actually wants) and credible intervals.
- **Optional LLM narration.** A richer narrative on top of the structured
  result, opt-in via `--llm-backend`. Off by default; nothing leaves your
  machine unless you ask.

## Install

```bash
pip install hierarchical-bayes
```

Optional extras:

```bash
pip install hierarchical-bayes[mcmc]        # PyMC full-posterior engine
pip install hierarchical-bayes[anthropic]   # LLM narration (also [openai], [gemini])
pip install hierarchical-bayes[ui]          # Streamlit MaxDiff explorer
```

## Usage

The CLI has two subcommands: `pool` for partial pooling of grouped estimates,
and `maxdiff` for best-worst scaling.

### Partial pooling

```bash
# Conversion / success rates per segment
hbayes pool --data segment_conversions.csv --outcome binary

# Ratings / scores per segment
hbayes pool --data segment_ratings.csv --outcome continuous

# Full posterior with diagnostics
hbayes pool --data segment_conversions.csv --outcome binary --engine mcmc

# Machine-readable output for a pipeline
hbayes pool --data segment_ratings.csv --outcome continuous --json-output
```

### MaxDiff (best-worst scaling)

```bash
# Aggregate best-worst counting — a population ranking, offline
hbayes maxdiff --data maxdiff_responses.csv

# Hierarchical Bayes — per-respondent utilities + credible intervals (needs [mcmc])
hbayes maxdiff --data maxdiff_responses.csv --engine mcmc

# Machine-readable output
hbayes maxdiff --data maxdiff_responses.csv --engine mcmc --json-output
```

MaxDiff input is long-format: one row per item shown on a screen, with columns
`respondent, task, item, best, worst` (the `best`/`worst` columns are 0/1 flags).
Each screen must have exactly one best and one worst, and every screen must show
the same number of items.

As a library:

```python
from hbayes import fit
from hbayes.models import GroupData, HierarchicalDataset, OutcomeType

dataset = HierarchicalDataset(
    outcome=OutcomeType.BINARY,
    groups=[
        GroupData("Enterprise", 1500, successes=120),
        GroupData("SMB", 600, successes=114),
        GroupData("Startup", 45, successes=14),
        GroupData("Government", 10, successes=4),
    ],
)

result = fit(dataset)
print(result.grand_mean)        # population rate
for est in result.estimates:
    print(est.name, est.raw_estimate, est.pooled_estimate, est.shrinkage)
print(result.narration)
```

MaxDiff as a library:

```python
from hbayes import aggregate, load_maxdiff

dataset = load_maxdiff("maxdiff_responses.csv")
result = aggregate(dataset)          # offline population ranking
for item in result.items:
    print(item.rank_count, item.item, item.count_score)

# Hierarchical utilities (needs the [mcmc] extra):
# from hbayes import fit_maxdiff
# hb = fit_maxdiff(dataset)
# hb.respondent_utilities  -> per-respondent utility vectors for segmentation
```

Partial-pooling input is flexible: summary CSVs (`group, mean, n[, sd]` or
`group, successes, trials`), raw per-row CSVs (`group, value` or
`group, outcome`), or JSON.

### Visual explorer

A Streamlit app wraps the MaxDiff workflow for people who'd rather not touch the
CLI:

```bash
pip install hierarchical-bayes[ui]    # add [mcmc] for the hierarchical engine
streamlit run app.py
```

Upload a best-worst CSV (or use the bundled sample), get the aggregate ranking,
and — with the `[mcmc]` extra installed — the full hierarchical fit: a ranking
with credible intervals and a respondent-by-item utility heatmap.

## What this is — and what it isn't

**It is** a triage instrument for grouped estimates. The shrinkage figures,
pooled means, and intervals are *probe signals* for analyst judgement, not
verdicts. Their job is to flag which segments are standing on real data and
which are standing on a handful of responses dressed up as a trend.

**It is not** a replacement for collecting enough data. Partial pooling makes a
small segment's estimate more honest; it does not make it as good as a large
one. A group with *n* of eight, pulled most of the way to the population, is
telling you that you mostly don't know its true rate yet — that's the point, not
a flaw.

**On the analytic core specifically:** it is an empirical-Bayes approximation.
It estimates the hyper-parameters once and conditions on them, which makes it
fast and exact in form but slightly overconfident — it doesn't propagate
uncertainty *about* the amount of pooling. When the data carry little
between-group signal, the analytic core will pool everything toward the grand
mean (a legitimate "these groups don't differ beyond noise" result). If you need
calibrated uncertainty in that regime, use `--engine mcmc`, which integrates over
the hyper-parameters instead of plugging in a point estimate.

**On MaxDiff specifically:** aggregate counting gives you a population ranking
and nothing else — no per-respondent detail, no pooling, no intervals. The
hierarchical engine is the honest version: it pools utilities across respondents
and reports credible intervals, but those intervals are *ranges*, not verdicts,
and the per-respondent utilities are model estimates shrunk toward the
population, not raw measurements. Treat them as a stable input for downstream
segmentation, not as ground truth about any single respondent.

## How it's built

Three layers, each independent:

1. **Analytic core** (`partial_pooling.py`) — pure NumPy/SciPy empirical Bayes.
   Always available, always offline, deterministic, fast. The `maxdiff.py`
   aggregate engine sits in the same offline tier.
2. **MCMC engine** (`mcmc.py`, `maxdiff.py`) — optional PyMC sampling with
   convergence diagnostics, behind the `[mcmc]` extra. Covers both the
   partial-pooling models and the hierarchical MaxDiff fit.
3. **LLM narration** (`llm.py`) — optional DSPy narrative, behind a provider
   extra. Returns `null` in JSON when no backend is requested.

The default path touches none of the heavy or networked layers, so the core is
fully testable in CI and runs anywhere Python does. The Streamlit explorer
(`app.py`, behind the `[ui]` extra) is a thin presentation layer over the same
public API — it computes nothing the library doesn't.

## Part of the CPR Ecosystem

`hierarchical-bayes` is the **S5 capstone** of the CPR Orbital series — the
method spine underneath several of the other tools:

- [**bayes-ab**](https://github.com/kgkazakos/bayes-ab) — two-arm Bayesian A/B
  testing. Where bayes-ab compares two groups conjugately, hierarchical-bayes
  pools *many* nested groups at once.
- [**max-diff-analyzer**](https://github.com/kgkazakos/max-diff-analyzer) — does
  the survey-design and aggregate scoring side of MaxDiff; the `maxdiff` engine
  here is the hierarchical estimator behind it, giving stable per-respondent and
  per-segment utilities rather than a population ranking alone.
- [**segment-finder**](https://github.com/kgkazakos/segment-finder) — finds the
  segments; hierarchical-bayes estimates the effects *within* them, especially
  the small ones it surfaces.
- [**stat-narrator**](https://github.com/kgkazakos/stat-narrator) — the same
  commitment to explaining what a statistic means in words, not just reporting
  it.

It's also distinct from the [Synthetic User
Council](https://github.com/kgkazakos/synthetic-user-council): that project
stress-tests research *framing* through simulated debate; this one is about
getting honest numbers out of the data you already have.

## License

MIT © 2026 Kostas Kazakos
