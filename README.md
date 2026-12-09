# binderkit

[![ci](https://github.com/Dar-kSun/binderkit/actions/workflows/ci.yml/badge.svg)](https://github.com/Dar-kSun/binderkit/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![licence](https://img.shields.io/badge/licence-MIT-green)](LICENSE)
[![tests](https://img.shields.io/badge/tests-305%20offline%2C%20no%20GPU-lightgrey)](tests/)

**`binderkit report` runs after filtering and before ordering.** Give it your
campaign's design table and a record of how you filtered, and it writes one
self-contained HTML page you can attach to an email: the filter ledger, the
conditional hit rate, where the campaign sits against 1,320 published designs,
what the ordering looks like it was selected on, and a pass / caution / stop
verdict per section. **`binderkit app` is that in a browser**, in four steps,
with any column names and no record to write by hand.

Around it: a de novo protein binder design pipeline for the Anthropic x Adaptyv
2026 competition, and a retrospective study of whether the in-silico metrics
everyone ranks designs on actually predict experimental binding. **The study is
the evidence under the report.**

> [!IMPORTANT]
> The design pipeline runs at **Tier C**, which means its backbone, sequence
> and folding stages are mocked and it **cannot produce a submittable design**
> on this hardware. The report, the calibration layer and both studies are
> real and run offline on any laptop.
> [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) is the complete list, not a
> summary.

**Contents** · [Start here](#start-here) · [The campaign report](#the-campaign-report) ·
[Headline results](#headline-results) ·
[The calibration layer](#the-calibration-layer--the-studies-as-something-you-can-run) ·
[Honest status](#honest-status) · [Install](#install) · [Run](#run) ·
[How it works](#how-it-works) ·
[Competition context](#competition-context) ·
[Documentation](#documentation)

---

## Start here

```bash
binderkit app
```

One page in your browser, on your own machine. Drop in your design table — CSV,
TSV, Excel or Parquet, **with whatever column names it already has** — confirm
what the columns are, tick the filters you applied, choose what you want back.
Out comes one HTML page with all of it in, which you can forward to anyone.

Nothing leaves the machine: the page, the reference curve and the analysis are
all local, and there is no network call anywhere in it.

Four steps, and the third is the one that matters:

| Step | What it asks | What it does for you |
|---|---|---|
| 1 | your table | guesses the delimiter, tidies the headers, and says what it changed |
| 2 | what each column is | proposes a mapping with the evidence for it; you correct it |
| 3 | how you filtered | offers the thresholds your table's own distributions point at; **you tick the ones you applied** |
| 4 | what you want back | report, order sheet, probabilities, reference curve — all in the one page |

Step 3 is the part no tool can compute, and asking somebody to write a JSON
record of their own filters from memory is why nobody does it. So the page asks
a question it can show evidence for — *this column stops dead at 0.55, which is
a 1-in-16 coincidence* — and a tick is **you** stating it. The report records it
as declared by you, and records what you declined as considered and not
confirmed. What the suggestions cannot see is in
[`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) section 7e, and in the page itself.

The same thing from a terminal, and the plan file passes between the two:

```bash
binderkit prepare designs.xlsx -o plan.json              # propose; you confirm
binderkit report designs.xlsx --record plan.json --order-sheet 20 -o report.html
binderkit report designs.csv -o report.html              # no plan at all, foreign columns
```

Full walkthrough: [`docs/EASY_START.md`](docs/EASY_START.md).

### Any column names

Your table does not have to look like this repository's. The column mapping is
a crosswalk onto a controlled vocabulary — canonical fields, a list of
spellings each, and a normaliser that makes `ipSAE (mean)` and `ipsae_mean` one
string — in the shape of the mapping step in clinical data work (OMOP CDM ETL,
CDISC SDTM annotation), with the resolved mapping kept as an artefact so that a
run reads back.

Every match carries **name evidence and value evidence**, and is only as strong
as the weaker half: a column called `score` whose values run 0 to 100 is not a
confidence score in [0, 1], and saying so beats mapping it. `Sent For
Synthesis` holding `Y`/`N` is the ordered flag; `SPR Result` holding `Not
Bound` is a measured failure, not a missing value.

It maps names, **never scales**. A column recognised as ipTM, pLDDT, PAE, RMSD
or interface energy is named and then refused for calibration, because no curve
was fitted for it here; the ledger, the fingerprint and the hit rate need no
curve and still run.

## The campaign report

```bash
binderkit report designs.csv --record filters.json -o campaign.html
binderkit report designs.csv --order-sheet 20 --with-probabilities --with-reliability
```

One page, five sections, a verdict on each, and the worst of them as the
overall verdict. No scripts, no images, no links, no network — the file is
openable from a mail attachment on a machine that has never seen this repo.

| Section | What it answers | Needs outcomes? |
|---|---|---|
| Filter ledger | What was filtered, by what, how many survived each stage | no |
| Selection fingerprint | What the ordering is consistent with | no |
| Against the reference | How this campaign's scores sit against the 1,320-design pool | no |
| Conditional hit rate | Hits among the designs ordered, with the condition attached | yes |
| Calibration here | Predicted against realised, on this campaign | yes |

Run it before the plate comes back and the last two read UNAVAILABLE rather
than guessing. The ledger is the artefact the field has actually asked for: a
2026 review of the area concludes that the next step is "tougher accounting"
with clearer disclosure of filtering, and a CRO's advice to buyers is to ask
whether filters were applied at all. A hit rate without its filter record is
not comparable to anyone else's.

**The selection fingerprint** is the part to understand before quoting it. It
screens every numeric column in the table for how well a threshold on it
reproduces the ordered subset, then conditions the runners-up on the leader, so
a column that merely correlates with the real rule is not also reported as an
explanation. Because it reports the best of N columns it would otherwise fall
for the winner's curse, so the bar it has to clear is not a constant but a
permutation null — 500 permutations of the ordering, at the 99th percentile.

It is an **inference about the table, not a disclosure about anyone**. Every
sentence it emits describes what the ordering is consistent with; none of them
says what a person did or meant to do. An ordering can look exactly like a
threshold on a column nobody ever looked at, because that column correlates
with one they did, and it cannot see a selection made on information absent
from the table at all. The report says so in the section itself.

## Headline results

Two studies on **1,320 published de novo binders against 15 targets** whose
wet-lab outcomes are open. Neither needed a GPU.

### Study 1 — do the scores predict binding?

| | Within-target AUROC |
|---|---|
| `ipsae_mean` (co-folding confidence, mean of 10 predictors) | **0.761** |
| best individual predictor | 0.733 |
| leave-one-target-out model over 27 score columns | 0.726 |
| best trivial baseline (`hydrophobic_fraction`) | 0.589 |

**What survives every correction:** confidence beats the trivial baseline by
**+0.172, 95% CI +0.077 to +0.273**, sign held in all 2,000 replicates.

**What does not:** averaging ten predictors is *not* measurably better than
using one (+0.028, CI −0.031 to +0.081). **One predictor is enough**, which is
roughly a tenfold saving in co-folding cost. Training a model over all the
scores is worse than their plain average (−0.034, CI −0.063 to −0.004).

![paired differences](studies/retrospective/figures/paired_differences.png)

Also: the reliability curve is **compressed**, not calibrated — predictions
range about 0.05–0.73 while observed outcomes move only 0.08–0.48. Within that,
the highest bin underperformed: designs predicted at 70–80% bound 28% of the
time, lower than mid-range ones. That single bin is **not** evidence of a
systematic inversion — across bins the trend is positive (Spearman +0.52,
p = 0.18, 8 bins), which does not support the stronger claim. Compression is
what the data carries; the practical consequence, that spending the budget at
the very top is spending it where the score is least trustworthy, follows from
the compression alone.

### Study 2 — does interface geometry add anything?

**Not additively.** None of thirteen geometry metrics computed on real
coordinates improves a model that already has the confidence score, two
measurably hurt, and all thirteen together score **0.049 lower**
(CI −0.091 to −0.006).

![geometry conditional](studies/interface_geometry/figures/geometry_conditional.png)

That claim is deliberately narrow, and the narrow form is the whole of it.
[Overath et al. 2025](https://doi.org/10.1101/2025.08.14.670059), on 3,766
binders, report that confidence **multiplied by** interface dG/dSASA beats
either alone. Two reasons these may not actually conflict: that feature is not
among the thirteen tested here, and their combination is a *product* while this
test adds geometry as a *linear* term, which a logistic model cannot use to
represent an interaction. So this study has not tested their claim. Study 3
(`binderkit study replication`) is the experiment that settles it, with its
decision rules pre-registered before the output is seen. Until it runs, nothing
here says the geometry stage can be dropped.

The same paper **agrees** with study 1 on the two results that matter:
ipSAE-family confidence is the best single predictor, and pooling features
across structure predictors does not help. Independent replication on three
times the data is worth more than a novelty claim, and this repo is not the
first to ask the question — only the first to ask it of this dataset.

### Study 4 — their dataset, their features: does combining beat one number?

**No. The multi-feature model lost.** Overath released their table, so the two
descriptors this repo lacked — Rosetta ΔG/ΔSASA and interface shape
complementarity — could be used directly on 3,669 designs. A small regularised
model on AF3 features plus both descriptors was fitted out-of-fold and compared
against plain `ipSAE_min` on the pre-registered endpoint, **precision@20 per
target**.

| model | split | ΔP@20 vs `ipSAE_min` | 95% CI |
|---|---|---|---|
| logistic (L2) | leave-one-campaign-out | −0.013 | [−0.030, +0.003] |
| logistic (L2) | leave-one-target-out | **−0.020** | **[−0.040, −0.003]** |
| gradient boosting | leave-one-campaign-out | −0.010 | [−0.047, +0.023] |
| gradient boosting | leave-one-target-out | −0.023 | [−0.057, +0.007] |

All four lost, under both splits, against both one-number baselines; one is
distinguishably worse. The models *did* reorder — only 11–14 of the top 20
survived from the ipSAE ranking — so the reordering was available. It just made
the twenty worse.

**Why, and this is the useful part.** Overath's best interaction is
`ipSAE × (ΔG/ΔSASA)`, and ΔG/ΔSASA is **negative for every design**, spanning
only 1.04 to 4.21 in magnitude. Multiplying by it is close to a monotone
rescaling, and a monotone function of one score cannot reorder. Measured: median
**within-target Spearman 0.962** against plain ipSAE, ΔAUROC **+0.0013**
[−0.009, +0.011].

**But their claim replicates in the terms they made it.** Their endpoint was
max-F1 at a threshold, not a ranking, and there the combination helps: max-F1
**0.470 vs 0.440**, +0.030. It acts on where you cut, not on what order things
are in. "How many should I order" and "which twenty" are different questions,
and this combination answers only the first.

**The one strongly positive result is a threshold, not a ranking.** The max-F1
operating point for `ipSAE_min` lands at **0.6350** here, against **0.61**
reported by Overath and the **0.6347** this repo already ships, chosen a
different way on different data. Three independent routes, all within 0.025.

**Shape complementarity hurt again**, now distinguishably: precision@20
−0.033 [−0.073, −0.003]. That is twice, on two datasets.

One caveat constrains all of it: **ten of the twenty campaigns in the release
have an exactly 1:10 binder ratio** (`n = 11 × positives`, zero remainder),
covering 74% of the rows. Those base rates were imposed by subsampling, so
absolute precision@K from this table does not transfer — only the paired
differences above do.

Full numbers: [`docs/findings.md`](docs/findings.md) and
[`docs/overath-comparison.md`](docs/overath-comparison.md). Pre-registered
first: [`docs/plan-v0.3-overath.md`](docs/plan-v0.3-overath.md).

The metric code is validated rather than assumed correct: it reproduces the
release's published epitope, paratope and atom-contact counts **exactly on all
981 comparable designs**.

### The calibration layer — the studies, as something you can run

`binderkit calibrate` turns a confidence score into a **measured probability of
binding**; `binderkit select` spends a well budget and says what to expect back.
Both run offline from a fitted artefact that ships with the package. Isotonic
regression on the same 1,320 designs, validated by holding out whole targets.

![reliability diagram](studies/calibration/figures/reliability.png)

```bash
binderkit calibrate designs.csv --plot reliability.png
binderkit select designs.csv --n-wells 20 --target EGFR
binderkit study calibration          # refit from the published release
```

**Held-out, target-grouped calibration error: ECE 0.041, Brier 0.181.** The
honest comparison is the floor: predicting the campaign base rate for every
design scores 0.196, so the **Brier skill is +0.079**, and per-target error runs
0.034 to 0.532. As a probability for *your* target this is barely better than
the base rate, because the dominant unknown is that target's own base rate.
Its value is in ranking and allocation, and the tool prints that in its output
rather than only here.

Two things the layer measured that are worth knowing before building one:

- **A monotone recalibration cannot reorder a ranking.** Top-K by recalibrated
  probability is the same set of designs as top-K by raw score — identical on
  every target, at every budget tested. Recalibration changes the number
  attached to a ranking, not the ranking.
- **Spreading the budget across the flat top band did not help.** It is
  implemented and switchable (`--policy banded`), and on leave-one-target-out
  replay it found 128 binders at 20 wells against 135 for concentrating at the
  top, with 82 for choosing at random. So concentrating is the default, and the
  replay that settles it is in the report.

The expected-binders claim passes the gate the brief set for it: replayed on
held-out targets at 20 wells with a base rate supplied, the interval covered
**15 of 15** targets and the point estimate was within **2.9 wells** of the
realised count. Those intervals are wide — on some targets zero to the whole
budget — and the width is the result, not a defect: one measured target
returned no binders in its top twenty and another returned twenty.

Full numbers, including a correction to this feature's own brief:
[`studies/calibration/REPORT.md`](studies/calibration/REPORT.md).

Full numbers: [`studies/retrospective/REPORT.md`](studies/retrospective/REPORT.md)
and [`studies/interface_geometry/REPORT.md`](studies/interface_geometry/REPORT.md).
Conclusions withdrawn between sessions, and why:
[`studies/retrospective/CHANGES.md`](studies/retrospective/CHANGES.md) and
[`studies/retrospective/CHANGEstats.md`](studies/retrospective/CHANGEstats.md).

A plain-language version for non-specialists is in
[`docs/WRITEUP.md`](docs/WRITEUP.md).

## Honest status

- **Most de novo designs fail.** Across the campaign studied here the measured
  binder rate was **26.8%** (354 of 1,320). On **EGFR specifically — this
  challenge's target — it was 11.1%** (10 of 90), one of the hardest targets in
  the set, with far more compute than this repo has.
- **Per-target performance is too uncertain to filter on.** EGFR is 0.669 but
  its 95% CI is 0.466–0.857, which includes chance; 4 of 14 targets do. Session 1
  stated the EGFR and BBF-14 numbers as facts and both were withdrawn. Confidence
  is wired in as a soft ranking signal, never a hard filter.
- Two wet-lab assays on the same designs agree only **89%** of the time, which
  is a ceiling on what any in-silico metric can be asked to achieve.
- **A recalibrated probability is not a per-target probability.** The
  calibration layer is well calibrated across the campaign and badly calibrated
  on individual targets — held-out per-target ECE runs 0.034 to 0.532 — because
  it cannot know your target's base rate. `binderkit select` says so every time
  it runs, and its intervals are wide enough to show it.
- **Track 3 has no guaranteed testing slot.** Tracks 2 and 3 share one 384-well
  plate per problem, selected by a workflow the organisers have not published.
- **This repo cannot currently produce a submittable design.** At Tier C, the
  backbone, sequence and folding stages are mocked, as noted at the top.
- **Nothing here has been run on an external campaign.** The report has been
  exercised on synthetic campaigns and on the published release only, so the
  failure modes that need somebody else's column names are unmeasured.
- **The filter suggestions miss about one real cut in twenty, and offer a false
  one on about 4% of column edges** in tables where nothing was filtered, both
  measured on synthetic campaigns. They cannot see a cut in a thin tail, a cut
  on a coarse integer column, or a cut on a column absent from the file, so
  **no suggestion is not evidence that nothing was filtered**. Nothing reaches
  the ledger until a person confirms it.

## Install

```bash
git clone https://github.com/Dar-kSun/binderkit && cd binderkit
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"          # Windows
# source .venv/bin/activate && pip install -e ".[dev]"   # POSIX
pre-commit install          # ruff, whitespace, large-file and banned-term hooks
```

Python >= 3.10, tested on 3.11 and 3.13 in CI. No GPU required for anything in
this repo as it stands, and nothing in it needs the network except the three
`study` commands, which download the published release.

## Run

```bash
binderkit app                                # the guided page: table in, report out
binderkit prepare designs.xlsx -o plan.json  # the same proposal, as a file to edit
binderkit compute --write                    # probe hardware, write docs/COMPUTE.md, set tier
binderkit run --challenge 01-egfr            # full pipeline, writes challenges/01-egfr/submission/
binderkit validate challenges/01-egfr/submission/submission.csv
binderkit study retrospective                # study 1: do the scores work?
binderkit study geometry                     # study 2: does geometry add anything?
binderkit study replication                  # study 3: replicate the published positive result
binderkit study calibration                  # refit the calibration layer and revalidate it

binderkit calibrate designs.csv              # scores -> measured probabilities of binding
binderkit calibrate --plot reliability.png   # the reliability diagram, no input needed
binderkit select designs.csv --n-wells 20    # which 20 to order, and what to expect back
binderkit select designs.csv --n-wells 20 -o order.csv   # + the order sheet and its paragraph
binderkit report designs.csv --record filters.json -o campaign.html
```

`calibrate`, `select` and `report` need no network: the fitted curve ships in the package
as `src/binderkit/data/calibration_ipsae_v1.json`. Only `study calibration`,
which refits it, downloads the release.

Add `--tier B` to override tier detection, or `--resume` to reuse completed
stages. Every stage writes `work/<run_id>/<stage>.parquet` and is skipped if its
output exists, unless `--force`.

```bash
pytest -q -m "not slow"      # 305 tests, offline, no GPU, ~50s
ruff check . && ruff format --check .
```

## How it works

```
target.py     fetch 6ARU + P00533, clean the chain, build the PDB->UniProt
              numbering map, pick the epitope, rank hotspots
stages.py     generate backbones -> design sequences -> co-fold (all behind
              one interface each; GPU backends raise rather than silently mock)
metrics.py    interface confidence, monomer quality, self-consistency,
              interface geometry, developability liabilities, seed agreement
novelty.py    the gate every design must pass: sequence identity, known-binder
              screen, within-batch clustering
objectives/   per-challenge conditional properties, each returning a value,
              an uncertainty and a plain-English reason
rank.py       hard filters, then the challenge's stated objective priority
              order, then diversity-aware selection
package.py    submission.csv, METHODS.md, metrics.csv, ranking_full.csv,
              novelty.csv, provenance.json
validate.py   format checks plus a scan for text that reads as an instruction
              to a model, which is a hard failure

calibration.py  the measured score -> probability map, loaded from a fitted
              artefact; holds no per-design data and no per-target curve
selection.py  the well-budget policies, each named and switchable, with the
              expected-binders arithmetic and its replay-validated interval
registry.py   reads and checks a contributed campaign (format-only; no service)
schema.py     the column crosswalk: canonical fields, their spellings, and the
              value checks that keep a match honest; maps names, never scales
intake.py     reads a table in whatever shape it arrived in and proposes a plan:
              the mapping, and the thresholds the distributions point at
bundle.py     runs the analysis once and assembles everything asked for into one
              page; shared by `binderkit report` and the guided page
app.py        `binderkit app`: a loopback server and one page, no network
campaign.py   the report's analysis: filter ledger, selection fingerprint with
              its permutation null, conditional hit rate, reference comparison,
              per-section verdicts; declares the thresholds it parses and never
              executes them
report_html.py  renders that into one self-contained page, CSS and SVG inline
```

### Two things it gets right that are easy to get wrong

**Residue numbering.** PDB 6ARU numbers the *mature* EGFR protein; UniProt
P00533 numbers the precursor including its 24-residue signal peptide. The
offset is a constant **+24**, recovered by alignment with 607/609 residue
identities agreeing. Assuming an offset of zero would place the Domain III
epitope about two helical turns away from where it is, and every hotspot would
be wrong while looking entirely plausible. There is a test for this.

**Grouped splits.** Measured binder rates in the study data run from 0% (MBP)
to 80% (TREM2). A design-level train/test split lets a model infer which target
a design belongs to and read off that target's base rate. Every fold and every
bootstrap replicate resamples **whole targets**, and there is a test asserting
no target appears in both train and test.

## Competition context

Challenge 1 targets EGFR (UniProt P00533-1, PDB 6ARU chain A, Domain III
epitope), with objectives in this stated order:

1. pH-selective binding — bind at pH 6.5, not at pH 7.4
2. Mouse cross-reactivity — bind human and mouse EGFR equally
3. Binding affinity against human EGFR

Note that affinity is ranked **last**. Domain III is 90.6% conserved between
human and mouse EGFR (computed, see `binderkit run`), so objective 2 is
achievable at this epitope.

Rules, deadlines and sources: [`docs/BACKGROUND.md`](docs/BACKGROUND.md).

**This repo never submits anything.** Submission requires a human to review the
designs, and the competition terms make publication a decision with patent
consequences.

## Documentation

| File | What it holds |
|---|---|
| [`studies/retrospective/REPORT.md`](studies/retrospective/REPORT.md) | the study: numbers, figures, per-target breakdown, calibration |
| [`studies/calibration/REPORT.md`](studies/calibration/REPORT.md) | the calibration layer: held-out error, the budget-policy replay, what the brief got wrong |
| [`docs/CALIBRATION_REGISTRY.md`](docs/CALIBRATION_REGISTRY.md) | the contribution format for sharpening the curve with more campaigns |
| [`docs/EASY_START.md`](docs/EASY_START.md) | the guided page, the column crosswalk, and what the filter suggestions cannot see |
| [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | every mock, skip, proxy and guessed threshold |
| [`docs/BACKGROUND.md`](docs/BACKGROUND.md) | competition rules and prior art, with sources and access dates |
| [`docs/TOOLS.md`](docs/TOOLS.md) | versions, licences, VRAM, what ran and what did not |
| [`docs/COMPUTE.md`](docs/COMPUTE.md) | hardware and how the tier was chosen |
| [`docs/WRITEUP.md`](docs/WRITEUP.md) | plain-language write-up for a general reader |
| [`docs/CLUSTER_REQUEST.md`](docs/CLUSTER_REQUEST.md) | the compute ask, with measured benchmarks |
| [`studies/retrospective/CHANGES.md`](studies/retrospective/CHANGES.md) | conclusions withdrawn, and why |
| [`studies/retrospective/CHANGEstats.md`](studies/retrospective/CHANGEstats.md) | later corrections, including one that reversed a published sentence |
| [`docs/SPEC.md`](docs/SPEC.md) | the numbered requirements the code and tests cite |
| [`docs/SPEC_CAMPAIGN_REPORT.md`](docs/SPEC_CAMPAIGN_REPORT.md) | the brief the report was built against; supersedes the one below |
| [`docs/SPEC_CALIBRATION_LAYER.md`](docs/SPEC_CALIBRATION_LAYER.md) | the earlier brief, which the report's engine was built against |
| [`docs/LESSONS.md`](docs/LESSONS.md) | what went wrong, and what the fix was |
| [`portfolio/`](portfolio/) | a single-page summary for a general reader, with its numbers asserted against the studies |

## Licence

MIT for this code; see [`LICENSE`](LICENSE). Data sources carry their own licences; see
[`docs/TOOLS.md`](docs/TOOLS.md). The Anthropic binder release is CC BY 4.0 and
is cited accordingly.
