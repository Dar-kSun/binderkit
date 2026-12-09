# binderkit upgrade spec — reorder, don't just recalibrate

**For:** Claude Code, working in the `binderkit` repo.
**Author of the brief:** Aryan Sinha.
**Written:** 2026-12-09.

---

## 0. The problem this spec exists to solve

binderkit currently maps one ipSAE score to a probability with an **isotonic
regression**. I verified every shipped curve in
`src/binderkit/data/calibration_ipsae_v1.json`: all eleven are non-decreasing in score.

**Consequence, and it is a theorem, not an observation: sorting designs by `p_bind` is
identical to sorting them by the raw score.** The calibration adds no reordering
information whatsoever. It only adds a scale, and ties (44 knots for `ipsae_mean`, so
~44 distinct probability values across a whole campaign).

That is why the campaign policy replay ties top-K with naive at 135.

**So the product today answers "how many should I order?" and cannot answer "which
twenty?" any better than `sort -r`.** This spec is about earning the second answer.

A second fact worth keeping in view: the shipped curves top out at **p ≈ 0.50**
(`ipsae_mean` spans 0.098–0.505; the others 0.055–0.489). The tool, correctly, never
claims any design is better than a coin flip.

---

## 1. Goal

Produce a ranking of designs for a single target that **measurably beats sorting by
`ipsae_mean`**, and a probability that is **comparable across targets**.

### 1a. The primary endpoint is precision@K, not AUROC

**"Which twenty should I order" is a precision@20 question.** AUROC and average precision
both average over the whole ranking, including the 1,200 designs nobody will ever make. A
model can improve AUROC by sorting out the bottom of the list better and leave the top
twenty completely unchanged.

So the **primary, pre-registered endpoint is:**

> **expected binders in the top K**, for K in {10, 20, 50}, per target, under
> leave-one-target-out — against the same K chosen by sorting on `ipsae_mean`.

Report it as the count and as precision@K. AUROC and AP stay as **secondary** endpoints so
the work remains comparable to Overath's, but they do not decide success.

Two consequences to build in:
- **Paired, per target.** For each held-out target, take the new model's top K and
  `ipsae_mean`'s top K and count binders in each. The statistic is the per-target
  difference; bootstrap over targets, 2,000 replicates.
- **Report the overlap.** For each target, how many of the new top 20 are the same designs
  `ipsae_mean` already picked? If the overlap is 19/20 the model has not changed the
  decision, whatever the AUROC says. This number goes in the README.

**The bar to beat, from `studies/retrospective/calibration.json`:**

| what | within-target AUROC |
|---|---|
| `ipsae_mean` (current headline) | **0.7607** |
| best single predictor (`ipsae_min_ptxv2`) | 0.7330 |
| the existing leave-one-target-out model | 0.7264 |
| best trivial baseline (`hydrophobic_fraction`) | 0.5886 |

Note the existing trained model **loses** to the consensus by 0.034 [0.004, 0.063], and
that difference is distinguishable. Any new model must beat 0.7607, not 0.7264.

**Do not treat a win under 0.03 as a win.** The paired bootstrap CI on
`ipsae_mean` vs the best single predictor is [−0.031, +0.081] over 2,000 replicates. That
is the noise floor for this dataset.

---

## 2. Where the data is

### 2a. What binderkit already uses

`calibration_ipsae_v1.json` records its own provenance:

- **dataset:** `Anthropic/claude-protein-binder-design :: tables/design_summary.csv`
- **licence:** CC BY 4.0
- **label:** `binder_final`, label ceiling 0.8899
- **1,320 designs, 15 targets:** 15-PGDH, BBF-14, BHRF1, Cas9, EGFR, IL-7Ra,
  Latent GDF-8, MBP, Nipah-G, PD-L1, RBX1, TNFa, TREM2, TrkA, VEGF-A

That is a public CC BY 4.0 release accompanying Anthropic's *Autonomous de novo protein
binder design with Claude*. Check `huggingface.co/datasets/Anthropic/claude-protein-binder-design`
for the current location; the paper PDF is at
`https://www-cdn.anthropic.com/30bf50e22a01388bb29bf077ee3f244531594b7a.pdf`.
**Verify the exact path before relying on it** — do not hardcode a URL this spec guessed.

### 2b. The data to add

**Priority 1 — Overath et al. 2025**, *Predicting Experimental Success in De Novo Binder
Design: A Meta-Analysis of 3,766 Experimentally Characterised Binders*,
bioRxiv `2025.08.14.670059`. 3,766 designs, **436 binders (11.6%)**, 15 targets, 200+
features from four predictors (AF2 initial guess, ColabFold, Boltz-1, AF3).

This is the single highest-value acquisition because **it is already assembled**. Pull the
supplementary tables first. Check the data-availability statement for the deposit
location and licence before use.

**Priority 2 — the sources Overath curated from**, if the supplement is incomplete:
- **Bennett et al.** (RFdiffusion-era binder design with experimental characterisation)
- **Cao et al.** (de novo binders designed from target structure alone)
- **Adaptyv Bio** binder-design competition rounds — public designs with measured
  outcomes. Overath explicitly excluded *antibody* binders from this source; match that
  exclusion or state the difference.

**Do not** reach for SKEMPI, PDBbind or BindingDB for the primary table. They are mutation
or small-molecule affinity data, not de novo binder campaigns with a pass/fail outcome,
and mixing them silently would break label comparability.

### 2c. The label problem, which is the real risk

Overath state that binding definitions **were not standardised across source studies** —
different affinity thresholds, different assay formats. Base rates differ by more than a
factor of two: theirs 11.6%, binderkit's 26.8%.

**Therefore:** every design row must carry a `source_campaign` column, and every
evaluation must be **leave-one-campaign-out**, not a random split. A model that learns
"designs from campaign X bind more often" would score beautifully and be worthless. Write
the assertion that enforces this before writing the model, exactly as `splits.py` does in
baseline-first.

---

## 3. Phase 1 — reproduce Overath's analysis on binderkit's existing data

No new data needed. This makes the two bodies of work comparable, which they currently
are not.

1. **Report average precision (AP) alongside AUROC everywhere.** Overath argue AP is the
   right metric under this class imbalance and report **no AUROC at all**. Add AP to
   `metrics.py` and to every table in `studies/retrospective/`.
   - Report per-target AP, median AP across targets, and the base-rate floor for each
     target (AP's floor is the base rate, not 0.5 — state it next to every AP).
2. **Precision–recall curves** per target and pooled.
3. **F1-maximising thresholds** per feature, with the threshold value reported. Overath's
   AF3 `ipSAE_min` max-F1 threshold was 0.61; binderkit's shipped operating point is
   0.6347 chosen a different way. Compare them explicitly.
4. **Leave-one-target-out for every threshold and every feature selection step.** Already
   done for the LOTO model; extend it to threshold choice.
5. Re-express the existing headline in their terms so a reader of both can line them up.

**Deliverable:** `docs/overath-comparison.md`, plus AP columns in
`single_metric_results.csv` and `per_target_results.csv`.

---

## 4. Phase 2 — get off ipSAE alone

This is where reordering can actually come from. A monotone function of one score can
never reorder; a function of several scores can.

**Features to add**, in the order they are most likely to pay:

1. **Interface energetics.** Overath's best interaction was
   `ipSAE_min × (interface ΔG / ΔSASA)`, max-F1 at **−1.5**. Implement that term and test
   it directly. Note that binderkit's own interface-energy arm is currently
   **inconclusive on 173 designs across 12 targets** with intervals straddling zero — so
   this needs the larger merged dataset to be answerable at all.
2. **Shape complementarity**, but note the prior result: binderkit's
   `confidence × shape complementarity` product made things **worse** (AP 0.582 → 0.521,
   −0.061). Report it again rather than quietly dropping it.
3. **DockQ / pDockQ / pDockQ2 / LIS / ipAE**, which Overath carry and binderkit mostly
   does not. `sc_dockq_*` columns already exist for several predictors and currently
   underperform ipSAE (0.548–0.669 within-target); include them as model inputs rather
   than as standalone rankers.
4. **Cross-predictor disagreement.** `ipsae_std_across` is at 0.333 pooled — that is
   signal pointing *backwards*, not absent signal. Enter it as a feature and let the
   model use the sign; do not report it standalone as a finding.
5. **Rosetta descriptors** as interface features, as Overath use them, if computable.

**Models:** regularised logistic regression first, gradient boosting second. Report both.
Keep the feature count disciplined — flexflag's lesson, in this same portfolio, is that
29 features and ESM-2 embeddings both failed to beat a one-number rule, and ESM-2 actively
hurt on new data (−0.065 [−0.131, −0.002]).

**Handle the differing `n` honestly.** `single_metric_results.csv` has 1,320 rows for
consensus features but 1,230 for `afm3` and 1,092 for `sc_dockq_afm3`. Two features
evaluated on different design sets are not directly comparable. Either restrict to the
complete-case intersection and say how many designs that leaves, or impute and report the
sensitivity — do not silently compare across different `n`.

---

## 5. Phase 3 — merge the datasets

Only after Phase 1 and 2 are clean.

1. Build `data/merged_designs.parquet` with a mandatory `source_campaign` column.
2. Harmonise the label. Write `docs/label-harmonisation.md` stating, per source: the assay
   format, the affinity threshold used, and the rule chosen for `binder_final`. Where two
   sources cannot be reconciled, **keep them separate and say so** rather than forcing one
   definition.
3. Re-fit with **leave-one-campaign-out**. Report the per-campaign AP and AUROC, not just
   the pooled number — the pooled number across campaigns is exactly the mistake
   binderkit exists to warn about.
4. Report what the merge does to the base rate (26.8% → something near 15%) and therefore
   to every threshold and every calibrated probability. **The shipped curve will have to
   be refitted, and its probabilities will drop.** Say so prominently; a user who upgrades
   and sees their probabilities fall must find the explanation in the changelog.

---

## 6. Phase 4 — the reordering that is actually available

Two routes, both worth building:

**(a) Per-target calibration.** The current curve is fitted per score-kind, pooled over
targets. But per-target AUROC ranges from 0.398 (BBF-14) to 0.958 (Latent GDF-8), so one
score means very different things on different targets. A hierarchical / partially pooled
calibration — target-level intercepts shrunk toward the global curve — would make
probabilities **comparable across targets**, which the current tool cannot claim. This
does not reorder within a target, but it reorders *across* them, which is what anyone
running several campaigns actually needs.

**(b) Multi-feature ranking**, from Phase 2. This is the only route to reordering *within*
a target.

**Pre-declare the bar before running either:** beat `ipsae_mean`'s within-target 0.7607 by
more than the noise floor, with a paired bootstrap CI over targets excluding zero, under
leave-one-target-out (and leave-one-campaign-out once merged).

---

## 7. Honesty gates — non-negotiable, and lifted from this repo's own standards

- **Pre-register.** Write `docs/plan-v0.3-overath.md` with the bar, the metric, the split
  and the stopping rule, and commit it **before** running anything in Phase 2 onward.
- **If the multi-feature model does not beat `ipsae_mean`, the README says so in the
  results section, not in limitations.** That is already how flexflag and baseline-first
  are written and it is the standard here.
- **Selection correction.** 30 metrics were screened for the current headline; winner
  stability is 0.638 with 8 distinct winners across 2,000 bootstraps. Any new feature
  search must report the same correction, and the count of things screened.
- **Calibration, not just ranking.** This is the gap Overath leave open and it is
  binderkit's actual contribution. Report ECE, a reliability diagram with per-bin n and
  intervals, and never a reliability claim without the bin counts on the plot.
- **Do not title a figure with a conclusion its own statistics do not support.** The
  current calibration figure is titled "Calibration inverts above ~0.5" while its subtitle
  gives Spearman +0.52, p = 0.18 over 8 bins. The supported claim is **compression**:
  predictions spread 0.05–0.73 while outcomes move only 0.08–0.48. Fix that title.
- **No novelty claim on the ranking question.** Overath asked it first, on more data.
  binderkit's claim is the calibration and the workflow position.

---

## 8. Deliverables

1. `docs/plan-v0.3-overath.md` — pre-registered, committed first.
2. `docs/overath-comparison.md` — Phase 1, AP/PR/F1 alongside the existing AUROC tables.
3. `docs/label-harmonisation.md` — Phase 3, per-source label rules.
4. `data/merged_designs.parquet` + the `source_campaign` leakage assertion and its test.
5. Refitted `calibration_ipsae_v2.json`, or a stated decision not to refit, with reasons.
6. `docs/findings.md` updated with every result, including the ones that did not work.
7. A README results section that states plainly whether the multi-feature model beat the
   one-number consensus.

---

## 8a. Critical path, if the only goal is "which twenty"

Phases 1, 3 and 4 are worth doing and are not on this path. The shortest route to a
different, better twenty is:

1. **Get Overath's released dataset.** Their abstract states they release the complete
   dataset as a community resource. It carries the 200+ features — crucially the Rosetta
   **ΔG/ΔSASA** and **interface shape complementarity** that binderkit's own data mostly
   lacks, and whose absence is why binderkit's interface-energy arm is stuck at 173
   designs across 12 targets.
2. **Fit a small regularised linear model on AF3-derived features plus those two
   descriptors**, which is the combination Overath report as working.
3. **Evaluate on precision@20 under leave-one-target-out**, paired against `ipsae_mean`,
   and report the top-20 overlap.
4. If it wins by more than the noise floor: that is "which twenty", and it is new. If it
   does not: the README says the one-number consensus could not be beaten on this data,
   which is also a result, and the honest one given that binderkit's own
   `confidence x shape complementarity` product previously made things **worse**
   (AP 0.582 -> 0.521).

**Honest odds.** Overath report that combining helps, on 3,766 designs — that is real
published evidence the mechanism exists. Against it: binderkit's one attempt at a
combination hurt, and in the same portfolio flexflag's 29-feature and ESM-2 models both
lost to a one-number rule. So this is a genuine experiment with a real chance of failing,
and it is specified so that failing still produces something to say.

## 9. What success looks like, in one sentence

A user gives binderkit a design table with scores from whatever predictors they ran, and
gets back a ranking that is **demonstrably better than sorting by any single column**,
with probabilities that mean the same thing on their next target as on this one — and if
that turns out not to be achievable on this data, the repo says so in the results.
