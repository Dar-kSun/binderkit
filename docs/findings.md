# Findings

Every result from the v0.3 Overath upgrade, **including the ones that did not
work**. The pre-registration is [`plan-v0.3-overath.md`](plan-v0.3-overath.md),
committed before any model was fitted; the generated tables are in
[`overath-comparison.md`](overath-comparison.md).

Dataset: the released Overath et al. 2025 table, 3,669 labelled designs, 394
binders (10.7%), 15 targets, 20 campaigns.

---

## The headline: the multi-feature model did not beat the one-number rule

**Pre-registered primary endpoint:** mean within-target precision@20, paired
against a reference score, under leave-one-campaign-out and leave-one-target-out.

**Verdict: FAIL**, computed by `report.verdict()` from the rule in the plan, not
chosen after the fact.

| model | split | ΔP@20 vs `af3_ipSAE_min` | 95% CI |
|---|---|---|---|
| logistic (L2) | LOCO | −0.0133 | [−0.0301, +0.0033] |
| logistic (L2) | LOTO | **−0.0200** | **[−0.0400, −0.0033]** |
| gradient boosting | LOCO | −0.0100 | [−0.0467, +0.0233] |
| gradient boosting | LOTO | −0.0233 | [−0.0567, +0.0067] |

All four lost, under both splits, against both reference scores. One of them
(logistic under LOTO) is **distinguishably worse** than ipSAE alone. On AUROC,
every model is distinguishably worse than `af3_ipSAE_min`.

The noise floor, measured first from the paired difference between the two
reference scores, was **0.0367** on precision@20. Nothing came close to it in
the right direction.

**The models did reorder** — top-20 overlap with ipSAE ran 11.3 to 13.7 of 20,
so roughly a third of the top twenty changed. The reordering was available and
the models took it. It just made the twenty worse.

## Why: the interaction is close to a monotone rescaling of ipSAE

This is the result worth keeping. `af3_rosetta_interface_dG_SASA_ratio` is
**negative for every design in the release**, and its magnitude spans only
1.04 to 4.21 (mean 2.65, sd 0.45). Multiplying a non-negative score by something
that never changes sign and varies by well under an order of magnitude is close
to a monotone rescaling — and a monotone function of one score cannot reorder at
all.

- Spearman with `af3_ipSAE_min`, pooled: **0.9870**
- Median **within-target** Spearman: **0.9622** (min 0.7549 over 15 targets)
- ΔAUROC: **+0.0013** [−0.0093, +0.0110]
- ΔP@20: **−0.0033** [−0.0233, +0.0167]
- Top-20 overlap: **15.67/20**

So the feature everyone would reach for next, on the strength of a published
result, is nearly the same number it would be replacing.

## What *did* replicate: Overath's claim, in Overath's terms

Their endpoint was **max-F1 at a threshold**, not a ranking, and on that
endpoint the combination genuinely helps:

| score | max-F1 | threshold |
|---|---|---|
| `af3_ipSAE_min` | 0.4400 | 0.6350 |
| `ipSAE × (ΔG/ΔSASA)` | **0.4700** | 1.8192 |

**+0.0301 on max-F1.** The combination is real. It acts on *where you cut*, not
on *what order things are in*.

That distinction is the whole of this result. "How many should I order" and
"which twenty should I order" are different questions, and this combination
answers only the first. binderkit exists to draw that line, and the line held.

*(max-F1 here is fitted on all the data, so it is an upper bound, not an
out-of-sample number. It is reported only to test their claim in their terms.)*

## The one strongly positive result: the threshold converges

| route | threshold on `ipSAE_min` |
|---|---|
| Overath report | 0.61 |
| binderkit ships (chosen a different way, on different data) | 0.6347 |
| measured here on the released table | 0.6350 |

**All three within 0.025.** Three independent routes to the same operating
point. This is a *calibration* result, not a ranking one — which is exactly
where binderkit claimed its contribution was.

## Shape complementarity hurts, and now the harm is distinguishable

Required by the plan to be reported whatever it said, because binderkit's own
prior attempt made things worse (AP 0.582 → 0.521) on 1,320 designs.

| endpoint | ipSAE × sc | ipSAE | difference | 95% CI |
|---|---|---|---|---|
| precision@20 | 0.3033 | 0.3367 | **−0.0333** | **[−0.0733, −0.0033]** |
| AUROC (within) | 0.8063 | 0.8152 | −0.0090 | [−0.0203, +0.0015] |

It replicates on 3,669 designs, and on precision@20 the CI now excludes zero.
Twice, on two datasets. Treat it as a finding, not an accident.

## A dataset defect found while auditing, which constrains every claim above

**Ten of the twenty campaigns have an exactly 1:10 binder:non-binder ratio** —
`n = 11 × positives`, zero remainder — across campaigns of size 2123, 132, 99,
99, 77, 66, 33, 33, 22 and 22. That is **74% of the rows**. All seven `Cao et al`
campaigns and all three `Bennet paper … prospective` campaigns.

A base rate landing on exactly 1/11 ten times out of ten is not a measurement.
Those campaigns were subsampled to a fixed ratio.

Consequences:

- The pooled 10.7% base rate is **partly manufactured** and is not comparable to
  binderkit's own 26.8%.
- **Average precision's floor is the base rate**, so on 74% of rows the AP floor
  is a curatorial choice. Every AP in this study is printed with its floor.
- **Absolute precision@K does not transfer** to a real campaign. Only the paired
  difference on identical rows is interpretable, because the imposed density
  cancels. This is why the primary endpoint was specified as a difference.

## Secondary observations

- **`af3_ipSAE_min` alone (AUROC 0.8152) beats the three-predictor consensus
  (0.7865)** on this dataset. On binderkit's own data the consensus was the
  headline. One predictor being enough is now the finding on both datasets, in
  the same direction as study 1's "+0.028, CI −0.031 to +0.081".
- `ΔG/ΔSASA` alone carries real signal (within-target AUROC 0.7042), well above
  a trivial baseline. It is not a useless descriptor — it just adds nothing on
  top of ipSAE.
- Cross-predictor disagreement (`ipsae_std_across`) is near-useless standalone
  (0.5363 negated) and got near-zero weight in the fit.
- Overath's reported interaction threshold of −1.5 transfers but is not optimal
  on their own released table (F1 0.441 there, against 0.470 at −1.838).

## Decisions taken as a result

**Not refitting `calibration_ipsae_v1.json` to v2.** Deliverable 5 permits a
stated decision not to refit. The reason is the 1:11 artifact: a curve fitted on
an imposed base rate would be miscalibrated for every real campaign, and the
shipped curve's probabilities would move for a reason that has nothing to do
with biology. The threshold convergence above is a better use of this dataset.

**Not merging the datasets (Phase 3).** Gated by the plan on Phases 1–2 being
clean, and the artifact gives a second reason: merging a manufactured 1:11 ratio
into a 26.8% dataset would corrupt both. `docs/label-harmonisation.md` is the
prerequisite and is not written.

**No novelty claim on the ranking question.** Overath asked it first, on more
data.
