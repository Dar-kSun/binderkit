# SPEC — the calibration layer: from a study to a tool people run

> **SUPERSEDED — do not implement from this file.** It has been replaced by `SPEC_CAMPAIGN_REPORT.md` in this folder, which is written from the user and the evidence of demand rather than from the feature outward. The technical content below remains accurate and the replacement reuses it, but the priorities and the lead feature changed. Read the replacement.



Status: not implemented. This document is the brief.

## 0. Context for the implementing agent

Read `docs/SPEC.md`, `docs/LIMITATIONS.md` and `docs/WRITEUP.md` first. Everything in them still binds.

This repo's credibility rests on not overclaiming. The feature described here is the first thing in it that someone else will *act on*, which raises the bar rather than lowering it. A recalibrated probability that someone spends money against is a far more dangerous artefact than a number in a README. Every caveat in `LIMITATIONS.md` must survive into the tool's output, not just its documentation.

Small, reviewable commits. Never backdate. Never claim a result the code has not produced.

## 1. The problem this solves

Study 1 established that within-target AUROC for co-folding confidence is 0.761, that it beats a trivial baseline by +0.172 [+0.077, +0.273], and that **the reliability curve inverts above 0.6**: designs scored at 0.729 bound 28.2% of the time, lower than mid-range predictions.

That is a finding. It is not yet useful to the person it concerns, who is holding a list of designs and a budget for twenty wells and has to choose which twenty. Today they rank by the raw score and take the top, which is precisely the regime where the score is anti-calibrated.

**The asset this repo holds and has not exposed: the measured mapping from score to observed binding rate, on 1,320 designs across 15 targets with adjudicated wet-lab outcomes.** No equivalent public mapping exists, because the data to build it did not exist before 2026. The tool is the application of that mapping. The study is the evidence behind it.

## 2. What to build

### 2.1 `binderkit calibrate` — the core

Input: a CSV of designs with, at minimum, a confidence score column. Optional columns: target identity, and any of the 27 score columns the release carries.

Output, per design:
- the raw score as given
- a **recalibrated probability of binding**, with an interval
- a flag when the design falls outside the score range the calibration was fitted on

Method: isotonic regression (monotone, so it cannot invent non-monotonicity the data does not support) fitted on the retained 1,320 designs. **The fit must be validated with target-grouped cross-validation**, holding out whole targets, for exactly the reason the rest of the repo resamples whole targets: designs within a target share the antigen, the assay batch and the base rate. Report the held-out calibration error, not the in-sample one.

Intervals come from the same grouped bootstrap already implemented for Study 1. Reuse it; do not write a second resampling path.

### 2.2 `binderkit select` — the decision

This is the part that makes it a tool rather than a lookup.

Input: the same CSV, plus a budget `--n-wells K`, plus optionally the target's historical base rate if known.

Output:
- the K designs to order
- the **expected number of true binders** among them, with an interval
- the same expectation for the naive strategy (top-K by raw score), so the user can see what the recalibration bought
- the expected number if they picked K at random, as the floor

Selection is not simply "top K by recalibrated probability". Where the calibration is flat or inverted, ranking within that band is uninformative, and the honest action is to spread the budget across the band rather than concentrate it at the top. Implement the selection rule explicitly, document it, and make it switchable. Do not hide a policy decision inside a sort.

### 2.3 The hero figure

`binderkit calibrate --plot` must emit a reliability diagram showing the fitted curve against the diagonal, with the inversion above 0.6 visible, bin counts shown, and intervals drawn. This single figure is the most legible artefact the repo can produce. It should be readable at thumbnail size and should stand alone without the README.

### 2.4 Later phase, only once the above is solid

A **calibration registry**: a versioned, public dataset to which others can contribute campaigns carrying both in-silico scores and adjudicated outcomes, so the curve sharpens over time. Design the file format and the contribution path now; do not build the service until the single-campaign version is in use by someone.

A conversational front end that takes "I have 10,000 designs against EGFR and twenty wells" and runs the above is a reasonable demo, but it is a wrapper over this, not a substitute for it.

## 3. Honesty constraints — non-negotiable, and they go in the output, not only the docs

Each of these must appear in the tool's own output when it applies, not merely in documentation a user will not read.

1. **Selection bias.** The release states ipSAE was the metric designs were selected on. The calibration is therefore fitted on an already-filtered pool. It does **not** transfer to an unscreened pipeline, and the operating point in particular does not. Print this whenever `select` is run.
2. **The label ceiling.** Two CROs testing the same designs agreed 89% of the time. No output of this tool can be more accurate than its labels. State the ceiling next to any expectation.
3. **Per-target claims are unsupported.** Four of fourteen per-target intervals include chance. The tool must refuse to emit per-target calibrations as point estimates; if a target is supplied, use it only to set the base rate, and say so.
4. **Range.** Flag any input score outside the fitted range rather than extrapolating.
5. **New targets.** The mapping was measured on 15 targets. Applying it to a target unlike those is extrapolation and must be flagged as such.
6. **Soft signal, never a hard filter.** Consistent with the rest of the repo: this ranks and allocates. It must not be presented as a pass/fail gate.

## 4. Acceptance criteria

- `binderkit calibrate` and `binderkit select` run end to end on the bundled data with no GPU.
- Held-out, target-grouped calibration error is reported in the README alongside the command that produces it.
- The expected-binders claim for `select` is validated by replaying the real outcomes on held-out targets: the predicted expectation must cover the realised count within its interval across folds. If it does not, report that and do not ship the claim.
- Every constraint in section 3 appears in the output of the relevant command.
- Tests cover: the grouped CV split, the interval path, the out-of-range flag, and the refusal to emit per-target point estimates.
- No existing number in the README changes.

## 5. What not to do

- Do not fit the calibration without grouping by target.
- Do not add a feature that implies this works on a raw, unscreened design pool.
- Do not quietly drop designs the calibration cannot handle; flag them.
- Do not expand scope into design generation. The repo is Tier C and the README says so.
- Do not restate Study 1's conclusions more strongly than they are currently stated anywhere in this work.
