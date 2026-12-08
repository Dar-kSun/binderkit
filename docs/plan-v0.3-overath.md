# Pre-registration — v0.3, the Overath upgrade

**Written:** 2026-12-09. **Committed before any model in Phase 2 was fitted.**
**Spec:** `binderkit-overath-upgrade.md`. **Author of the brief:** Aryan Sinha.

This document exists so that the result cannot be chosen after the fact. It
states the bar, the metric, the split and the stopping rule. It is committed
first, and the commit date is the evidence.

---

## 1. The question

Does a small multi-feature model, fitted on the Overath feature set, produce a
**different and better top twenty** than sorting on a single consensus score?

Not "does it get a better AUROC". The decision binderkit exists to serve is
"which twenty do I order", and a model can improve AUROC while leaving the top
twenty untouched.

## 2. The data

`final_dataset.csv`, the released Overath et al. 2025 table
(bioRxiv `2025.08.14.670059`). As received: 3,676 rows, of which **3,669 carry a
label** (7 trailing rows are blank and are dropped), 312 columns, 15 targets,
**20 source campaigns**, 394 binders = **10.7%** base rate.

The file is 82 MB and is **not committed** — `docs/COMPUTE.md` records where it
came from, and `.gitignore` excludes it. The loader takes a path.

### 2a. The two descriptors this upgrade was waiting for

Both are present at full coverage, for all five structure sources
(`input`, `af2`, `colab`, `boltz1`, `af3`). This was verified before the plan
was written:

| descriptor | column | non-null |
|---|---|---|
| Rosetta interface ΔG | `{src}_rosetta_interface_dG` | 3669 / 3669 |
| Rosetta interface ΔSASA | `{src}_rosetta_interface_dSASA` | 3669 / 3669 |
| ΔG/ΔSASA (precomputed) | `{src}_rosetta_interface_dG_SASA_ratio` | 3669 / 3669 |
| interface shape complementarity | `{src}_rosetta_interface_sc` | 3669 / 3669 |

`af2` is 3667, two rows short. Nothing needs to be derived from structure dumps.

### 2b. A construction artifact that must be reported, not smoothed over

**Ten of the twenty campaigns have an exactly 1:10 binder:non-binder ratio** —
`n = 11 × positives`, with zero remainder, across campaigns of wildly different
size (2123, 132, 99, 99, 77, 66, 33, 33, 22, 22). These are all seven `Cao et al`
campaigns and all three `Bennet paper … prospective` campaigns, **2,606 of 3,669
rows (71%)**.

A base rate that lands on exactly 1/11 ten times out of ten is not an
observation about biology. Those campaigns were subsampled to a fixed ratio by
whoever assembled them.

Consequences, pre-declared:

- The pooled 10.7% base rate is **partly manufactured** and is not an estimate
  of anything. It is not comparable to binderkit's own 26.8%.
- **Average precision's floor is the base rate**, so on those campaigns the AP
  floor is a curatorial choice. Every AP in this study is reported next to its
  floor, and the floor is flagged as imposed where it is.
- **Precision@K is affected directly.** Positive density in the candidate pool
  was set by the curators, so an absolute precision@20 from this dataset does
  not transfer to a real campaign. **Only the paired difference against
  `ipsae_mean` on the identical rows is interpretable**, because the imposed
  density cancels. That is why the primary endpoint is a difference.

## 3. Primary endpoint — pre-registered, single

> **Mean within-target precision@K, K ∈ {10, 20, 50}, under
> leave-one-target-out, paired against sorting on the reference score, on the
> identical rows.**

Reported as precision and as expected binders in the top K. The statistic is the
**per-target difference**; the interval is a **paired bootstrap resampling whole
targets, 2,000 replicates**, through the repo's single resampler,
`studies.retrospective.stats.grouped_resample`.

**Reference score (the thing to beat).** binderkit's headline is `ipsae_mean`, a
consensus over predictors, at within-target AUROC **0.7607** on binderkit's own
1,320 designs. That exact column does not exist here. The honest local
equivalent, declared now and not after seeing results, is the **mean of the
available per-predictor `ipSAE_min` z-scores** (`af3`, `boltz1`, `colab`), built
by the same recipe. **`af3_ipSAE_min` alone is also reported**, because it is
Overath's own best single feature, and the model must beat **both**.

The 0.7607 figure is **not** a cross-dataset bar. It was measured on a different
dataset with a 26.8% base rate and a different label rule. Comparing a number
from this dataset to it directly would be exactly the pooling mistake this repo
exists to warn about. The bar below is defined **within this dataset**.

### 3a. Secondary endpoints

AUROC and average precision, within-target and pooled, so the work stays
comparable to Overath's. **They do not decide success.** AP is always reported
with its base-rate floor.

### 3b. The overlap number, reported whatever happens

For each held-out target: how many of the model's top 20 are designs the
reference score already picked. **If the overlap is 19/20 the model has not
changed the decision, whatever any metric says.** This goes in the README.

## 4. The split, and the leakage rule

**Leave-one-campaign-out is mandatory**, and it is the stricter of the two
available splits. `source` carries 20 campaigns; `target_id` carries 15 targets,
and **the two do not nest** — EGFR appears in both `Cao et al EGFR` and the
`maxall4_EGFR` designs, and IL7Ra appears in `Cao et al IL7Ra` and
`IL7Ra Watson et al`. A model that learned "designs from campaign X bind more
often" would score beautifully and be worthless, and §2b shows campaign identity
is directly readable from base rate.

Therefore:

- The headline split is **leave-one-campaign-out (LOCO)**.
- **Leave-one-target-out (LOTO)** is reported alongside, because the primary
  endpoint is phrased per target and because it is what the spec asks for.
- An **assertion enforces, on every fit, that no training row shares a campaign
  with any evaluation row**, in the manner of `splits.py` in baseline-first. It
  is written before the model and it has a test that proves it fires.
- Feature scaling, imputation and feature selection all happen **inside** the
  fold. Nothing is fitted on held-out rows.

### 4a. Targets too small to carry the endpoint

precision@20 is undefined for a target with fewer than 20 designs, and
meaningless for one with a single binder. `IL10Ra` (n=22, 2 binders),
`pMHC_NY1` (n=41, 1 binder) and `pMHC_SILSY1` (n=96, 2 binders) cannot support
it. Declared now: **a target contributes to precision@K only if it has ≥ K
scored designs and ≥ 1 binder**, and **the number of contributing targets is
reported next to every precision@K**. precision@50 over four targets is a
different claim from precision@10 over fourteen, and will not be presented as
the same one.

`FGFR2` is **2,123 of 3,669 rows (58%)**. Every pooled number is therefore
mostly a statement about FGFR2, which is why within-target and per-campaign
numbers are the reported ones.

## 5. The models

In this order, and the count of what was tried is reported:

1. **L2-regularised logistic regression** on a disciplined feature set.
2. **Gradient boosting**, reported whether or not it wins.

**Features**, chosen from the spec's §4 priority order before fitting:

- `af3_ipSAE_min` — Overath's best single feature.
- `af3_rosetta_interface_dG_SASA_ratio` — the ΔG/ΔSASA descriptor.
- **`af3_ipSAE_min × af3_rosetta_interface_dG_SASA_ratio`** — Overath's reported
  best interaction, max-F1 at **−1.5**. Tested directly, as the spec requires.
- `af3_rosetta_interface_sc` — shape complementarity. **The prior result here is
  negative:** binderkit's `confidence × shape complementarity` product made
  things *worse* (AP 0.582 → 0.521, −0.061). It is reported again either way,
  not quietly dropped.
- `af3_iptm_avg`, `af3_pDockQ2_min`, `af3_LIS`, `af3_ipae` — docking/confidence,
  as model inputs, not standalone rankers.
- `ipsae_std_across` — cross-predictor disagreement, computed over the three
  predictors. Entered as a feature so the model can use its sign. **Not reported
  standalone.**
- `A_length` — binder length, as a confounder to regress against, not a claim.

Flexflag's lesson, in this same portfolio, is that 29 features and ESM-2
embeddings both lost to a one-number rule, and ESM-2 actively hurt on new data
(−0.065 [−0.131, −0.002]). The feature count stays small and is justified above.

## 6. The bar, declared before running

A win requires **all three**:

1. The **primary endpoint** — mean within-target precision@20 — improves over
   **both** reference scores, under **both** LOCO and LOTO.
2. The **paired bootstrap 95% CI over targets excludes zero**.
3. The improvement exceeds the **noise floor**. On binderkit's own data that
   floor was a paired CI of [−0.031, +0.081] on AUROC, so **a win under 0.03 is
   not a win**. The equivalent floor for precision@20 on *this* dataset is
   measured the same way — the paired CI between the two reference scores, which
   are both legitimate one-number rules — and is reported **before** the model's
   result is interpreted.

**Stopping rule.** The feature set in §5 and the two models in §5 are what is
tried. If the bar is not met, the answer is "it did not beat the one-number
rule" and **the README says so in the results section, not in limitations** —
which is already how flexflag and baseline-first are written. No third model, no
feature search until something clears, no swapping the endpoint for one that
looks better.

**Selection correction.** Any feature or threshold search reports the number of
things screened and a selection-corrected interval, via
`stats.selection_corrected_bootstrap`. The current headline screened 30 metrics
with winner stability 0.638 and 8 distinct winners over 2,000 bootstraps; the
same correction applies here.

## 7. What is explicitly *not* in this pass

- **Phase 3, the merge** with binderkit's own 1,320 designs. The spec gates it
  on Phases 1 and 2 being clean, and §2b now gives a second reason to wait: the
  label rules and the base rates are not reconcilable without the per-source
  work in `docs/label-harmonisation.md`. Merging a manufactured 1:11 ratio into
  a 26.8% dataset would corrupt both.
- **Refitting `calibration_ipsae_v1.json` → v2.** Deliverable 5 permits "a
  stated decision not to refit, with reasons". The reasons are in §2b: a curve
  fitted on an imposed base rate would be miscalibrated for every real campaign.
  Recorded in `docs/findings.md`.
- **No novelty claim on the ranking question.** Overath asked it first, on more
  data. binderkit's claim remains the calibration and the workflow position.

## 8. Figure honesty

Carried over from the spec's §7, and fixed in this pass: the existing
calibration figure is titled "Calibration inverts above ~0.5" while its own
subtitle reports Spearman +0.52, p = 0.18 over 8 bins. **p = 0.18 does not
support "inverts".** The supported claim is **compression** — predictions spread
0.05–0.73 while outcomes move only 0.08–0.48. The title is corrected. No figure
in this study carries a conclusion its own statistics do not support, and no
reliability diagram appears without per-bin n.
