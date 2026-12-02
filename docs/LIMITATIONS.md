# Limitations

Every mock, skip, assumption and untested threshold in this repo. This file is
a feature, not an apology: a number whose provenance is not in here should not
be trusted, and a reviewer should be able to find the weak points without
reading the source.

Status as of 2026-10-05, Tier C.

---

## 1. Mocked stages

These produce values that are **not predictions**. Anything downstream carries
`mocked: true` in its metadata and a banner in `METHODS.md`.

| Stage | What it actually does | Where |
|---|---|---|
| `generate` | Emits synthetic backbone records with **no 3D coordinates**. `ss_fractions` are drawn from a fixed distribution, not measured. | `stages.generate`, `backend="fixture"` |
| `sequence` | Draws residues from a temperature-weighted amino-acid distribution. **No inverse-folding model runs.** | `stages.design_sequences`, `backend="fixture"` |
| `fold` | Returns confidence values that are a deterministic function of the sequence hash. **No structure prediction runs.** ipTM, ipSAE, PAE and pLDDT are all fabricated. | `stages.fold`, `backend="mock"` |

**Consequence: this repo cannot currently produce a submittable design.** The
packaged bundle in `challenges/01-egfr/submission/` is a format and plumbing
demonstration. Its sequences are effectively random and its confidence numbers
are meaningless. Do not submit it.

The GPU backends raise `BackendUnavailableError` rather than silently falling
back to a mock, so a Tier A/B run cannot quietly degrade into a fake one.

## 2. Why Tier C

Two independent rules in docs/SPEC.md section 1 both force it, which is why the
tier does not rest on a judgement call:

- **VRAM:** the RTX 4060 Laptop reports 8188 MiB = 7.996 GiB, which is 4 MiB
  below the 8 GB Tier B floor.
- **Disk:** 44.8 GB free is below the 50 GB weight-download guard, which drops
  a tier on its own.

The disk guard is the binding constraint in practice. RFdiffusion, ProteinMPNN
and Boltz-2 weights together will not fit in 44.8 GB while leaving the 10 GB
abort floor the same section requires.

`binderkit run --tier B` overrides this without a code change if disk is freed.

## 3. Skipped entirely

| Thing | Why | Impact |
|---|---|---|
| **Structural novelty (Foldseek / TM-score)** | **Foldseek has no Windows build.** Checked all 10 releases via the GitHub API: linux-arm64, linux-avx2 and linux-gpu only. This is a platform block, not a missing install, and WSL2 would resolve it. | The novelty gate runs on **sequence only**. `novelty.csv` records `best_tm` as NaN and every reason string says `structural novelty NOT CHECKED`. A design could in principle recapitulate a known fold with a novel sequence and pass. |
| ~~MMseqs2 database search~~ | **RESOLVED in session 2.** MMseqs2 18-8cc5c is installed and a database of 1,103,516 PDB protein sequences is built. The novelty gate now runs a real search. | Significance requires e<=1e-3 **and** >=50% query coverage, because raw identity over a 9-residue local alignment is noise. Verified with a positive control: a real EGF fragment finds `3egf_A` at 100% identity, e=6.2e-36. |
| **Interface geometry** | Requires complex coordinates, which Tier C does not produce. | `bsa`, `n_contacts`, `n_hbonds`, `n_salt_bridges`, `shape_complementarity` are all NaN in `metrics.csv`. They are carried as columns so the schema is stable when a real fold backend is wired in. |
| **ProteinMPNN self-recovery** | No inverse-folding model installed. | `mpnn_recovery` is NaN, not an invented number. |
| **Real SASA for target hotspots** | No SASA implementation available without extra dependencies. | Hotspots are ranked by a neighbour-count exposure proxy (heavy atoms within 10 A of the residue centroid), hydrophobics up-weighted 1.5x. This is a proxy and is labelled as one in `TargetSpec.hotspot_method`. |
| **Per-species fold scores** | Tier C. | The `ortholog` objective falls back to epitope conservation, which bounds the whole batch rather than distinguishing designs. |

## 4. Proxies that are not the thing they are named after

- **`max_hydrophobic_patch`** is the largest mean Kyte-Doolittle hydropathy
  over a 5-residue window. A real exposed hydrophobic patch is a **surface
  area** on a structure. `LiabilityCaps.max_hydrophobic_patch` is expressed in
  A^2, so the two are not comparable and `liability_flags` deliberately does
  **not** apply that cap. Left in place so the units mismatch is visible rather
  than silently papered over.
- **`aggregation_propensity`** is the fraction of V/I/L/F/W/Y/M residues. It is
  not TANGO, AGGRESCAN or any validated predictor, and must never be quoted as
  a probability of aggregation.
- **`radius_of_gyration`** is the Rg = 2.2 * N^0.38 scaling for a compact
  globular chain, not a measurement.
- **`n_unpaired_cys`** is cysteine-count parity. It cannot tell whether an even
  number of cysteines actually forms disulfides; that needs the structure.
- **pH-selectivity histidine clustering** is a sequence-window proxy for
  interface histidine. **Which histidines sit at the binding interface is not
  known** without complex coordinates. The charge-change part of that objective
  is exact; the clustering and content parts are not.

## 5. Thresholds, and which ones are guesses

**Backed by measured data** (the section 8 study, `studies/retrospective/`):

| Constant | Value | Provenance |
|---|---|---|
| `CALIBRATED_IPSAE_THRESHOLD` | 0.635 | Youden-optimal cut on `ipsae_mean` over 1,320 designs with wet-lab outcomes |
| `CALIBRATED_PRECISION` | 0.463 | measured precision at that cut, base rate 0.268 |
| `PREFER_UNWEIGHTED_PREDICTOR_MEAN` | True | the plain mean beat the best single predictor by +0.028; a learned model did 0.034 worse |

**Guesses** (convention or judgement, not fitted to anything):

| Threshold | Value | Status |
|---|---|---|
| `NoveltyConfig.max_seq_identity` | 0.30 | Our choice. The challenge requires "adequate" diversity without giving a number. |
| `NoveltyConfig.known_binder_identity_cutoff` | 0.25 | Our choice, deliberately stricter than the general cut. |
| `NoveltyConfig.max_tm_score` | 0.60 | Conventional "same fold" threshold. **Never exercised**, since structural novelty is not checked. |
| `NoveltyConfig.batch_identity_cutoff` | 0.70 | Our choice. |
| `LiabilityCaps.*` | various | Conventional biologics developability rules of thumb. None fitted to this data. |
| `RankConfig.min_self_consistency_rmsd` | 2.0 A | Conventional. Applied against a **mocked** RMSD in Tier C, so it currently filters noise. |
| `ph_selectivity` saturation constants | 0.08, 1.0 | Guesses. Not fitted to any measured pH-selectivity data, because none was available. |

## 6. Unverified facts carried from docs/SPEC.md

- **Track 3 submission cap.** docs/SPEC.md asserts 20 per challenge. The live
  challenge page says "up to 40 designs (Track 1)" and the terms give Tracks 2
  and 3 one 384-well plate per problem. **No page fetched states a Track 3
  submission cap.** Capped at 20, which satisfies both readings. See
  `docs/BACKGROUND.md` section 2.
- **Exact submission CSV column order.** The `/submit` page returned only
  navigation and footer to the fetcher, so the column order could not be read
  from it. Using `name, sequence, molecule_class` from the challenge page, which
  docs/SPEC.md section 7.1 accepts as the minimum. **Re-verify before submitting.**
- **Historical ~10-15% hit rate.** Attributed to the Adaptyv EGFR post-analysis
  in docs/SPEC.md section 2. That post was not fetched, so the figure is unverified
  here. The 26.8% measured in the Anthropic release *is* verified, by direct
  computation.

## 7. Limits of the section 8 study

Repeated from `studies/retrospective/REPORT.md` because they qualify every
number this repo quotes:

- One campaign, two CROs, 16 targets, miniproteins of 50-120 residues.
- The designs studied were **not** produced by this pipeline, so the thresholds
  transfer only as far as the metric definitions match. This repo's mocked
  `ipsae` is not the release's `ipsae_min_<predictor>`.
- `binder_final` is a model-adjudicated label over two assays that disagree on
  11% of designs. It is not a direct measurement, and ~0.89 is a soft ceiling
  on achievable accuracy.
- Logistic regression with median imputation and no hyperparameter tuning.
- **The headline metric reaches only 0.669 within-target AUROC on EGFR**, below
  its 0.761 cross-target mean, and is below chance on BBF-14 (0.398). It is
  therefore wired in as a soft ranking signal, never a hard filter.
- 15 targets is a small number of independent units. The grouped bootstrap CI
  on the headline metric is correspondingly wide: 0.671 to 0.839.

## 7b. Study 3: half of the replication could not be run

- **`interface_dG` and `interface_dSASA` were not computed in the first
  pass.** They require PyRosetta, which is free for academic use with no
  licence form, account or credentials, but which ships **no Windows build** —
  only Linux and macOS wheels. docs/SPEC.md section 8.6 forbids substituting
  a different energy function and calling it a replication, so the arm was
  reported as not attempted. **This is the stronger of the two combinations
  in the result being replicated.** An earlier version of this file gave
  licensing as the reason; that was wrong, and the correction is recorded in
  `studies/retrospective/CHANGEstats.md`.
- **Shape complementarity is a reimplementation, not Rosetta's.** It uses the
  published parameters with nothing tuned, and is validated against
  crystallographic interfaces with published values, but it reads about
  0.05-0.08 low in absolute terms because the re-entrant portion of the
  solvent-excluded surface is not reconstructed. Absolute values must not be
  compared with published Sc thresholds. Only within-target ranking is used,
  which a constant offset cannot change.
- **Most binder models have no side chains.** Shape complementarity is a
  property of the molecular surface, so on a binder modelled as backbone plus
  C-beta it describes a surface the real molecule does not have. The all-atom
  subset is small and its binder rate differs from the full set, so it is the
  weaker test rather than the cleaner one.
- **The geometry is computed on design models, not on co-folds.** The result
  being replicated used complexes its authors re-predicted. That difference
  remains the most plausible single explanation of any disagreement, and
  testing it needs GPU time this machine does not have.

## 7c. The calibration layer: what it cannot do

`binderkit calibrate` and `binderkit select` are the first things in this
repository someone else will act on, so their limits are listed here as well as
printed in their own output. Full numbers in
`studies/calibration/REPORT.md`.

- **It is not a per-target probability, and the gap is large.** Held-out
  target-grouped ECE is 0.041 pooled, but per-target it runs **0.034 to
  0.532**: the curve under-predicts TREM2 (0.800 observed, 0.294 predicted) and
  over-predicts MBP (0.000 observed, 0.212 predicted). The dominant unknown is
  the target's own base rate and the curve does not know it.
- **As a probability it is barely better than the base rate.** Held-out Brier
  0.181 against 0.196 for predicting the campaign base rate for every design, a
  skill of **+0.079**. The ranking value measured in study 1 is real; the
  probability value, per target, is slight.
- **It cannot change a ranking.** The fit is monotone, so top-K by recalibrated
  probability is the same set of designs as top-K by raw score. Anything that
  claims otherwise has used a non-monotone fit.
- **The pool it was fitted on was pre-screened on ipSAE**, which is also what
  it calibrates. It therefore describes an already-filtered pool and the
  probabilities read too high on a raw, unscreened design set. There is no
  unscreened corpus available to measure how much too high.
- **The expected-count point estimate needed a measured bias correction.** The
  sum of recalibrated probabilities under-counted by about a quarter at every
  budget tested, so it is scaled by the median held-out replay ratio. The
  correction reduced the mean absolute error in four of six validation cells
  and increased it in two, both at the largest budget. The unscaled sum is kept
  in the output.
- **The expected-count intervals are wide to the point of being nearly
  uninformative on some targets**, running from zero to the whole budget. They
  cover (15/15 held-out targets at 20 wells with a base rate supplied), which
  is the gate they had to pass; they are wide because 15 targets is a small
  number of independent units.
- **The base-rate shift assumes the score distribution within binders and
  within non-binders is the same on your target as on the fitted campaign**,
  with only the mix differing. That assumption is not testable from a user's
  data and is stated in the output whenever a base rate is supplied.
- **`MIN_BIN = 30` and `ALPHA = 10` are chosen a priori, not fitted.** Held-out
  ECE moves between 0.029 and 0.091 and Brier between 0.180 and 0.184 across
  the twelve settings tried, so nothing rests on them; the sensitivity table in
  the report is a check, not the menu they were picked from.
- **The registry is a format, not a service.** `docs/CALIBRATION_REGISTRY.md`
  specifies the file and the contribution path and `binderkit.registry`
  validates one. Nothing uploads anything, and no campaign has been
  contributed.

## 7d. The campaign report, and the selection fingerprint

`binderkit report` is the thing somebody will forward to a colleague, so its
limits are in the page itself as well as here.

- **The selection fingerprint is an inference about a table, not a disclosure
  about a person.** It measures how well a threshold on each numeric column
  reproduces the ordered subset. An ordering can look exactly like a threshold
  on a column nobody ever looked at, because that column correlates with one
  they did; conditioning the runners-up on the leader reduces that but does not
  remove it. Nothing in the section describes anyone's conduct, and nothing in
  it should be read as evidence of any.
- **It cannot see a selection made on anything absent from the table.** A pick
  made by eye, by a structural look, by availability at the synthesis vendor,
  or on a score column that was not exported, is invisible to it. The verdict
  in that case is that the ordering is unexplained by the table, which is not
  the same as unexplained.
- **The bar it has to clear is a measured null, and nulls have error too.** The
  bar is the 99th percentile of the best-of-N AUROC over 500 permutations of
  the ordering, with one shared permutation per replicate so the columns'
  correlation survives. It is estimated from 500 draws, so the percentile
  itself carries sampling error of a few thousandths, and a different seed
  moves a borderline column across it. The threshold sits at the 99th rather
  than the 95th percentile because the two errors are not symmetric: missing a
  weak signal costs a sentence saying the ordering is unexplained, which is the
  truthful fallback, while a false alarm puts doubt into a report about a
  campaign where nothing of the kind happened. Measured over twenty random
  orderings of a synthetic campaign, at most two were attributed to a column
  and none reached a stop.
- **The filter ledger is only as good as the record handed to it.** The report
  checks the record for internal consistency — that each stage's output is the
  next stage's input, and that the final count matches the table — and stops on
  a campaign with no record at all. It cannot detect a stage that was applied
  and not written down. A threshold string in a record is parsed against a
  closed list of comparisons and never evaluated as code.
- **The conditional hit rate is conditional on the filtering, and the Wilson
  interval does not widen for that.** The interval covers the binomial sampling
  error of the designs ordered. It does not cover the choice of what to order,
  the base rate of the target, or the label ceiling. The phrase stating the
  condition is part of the number, not decoration around it.
- **It needs at least 10 measured outcomes to state a rate**, and marks the
  section unavailable below that rather than reporting a proportion of three.
  Designs with no recorded outcome are carried as unmeasured throughout and are
  never counted as failures.
- **The campaign-level calibration check is a check, not a refit.** It compares
  the shipped curve's predictions against what this campaign realised. With one
  campaign's worth of designs it can show a gross mismatch; it cannot
  distinguish a mild one from noise, and it never updates the curve.
- **Nothing has been run through it but synthetic campaigns and the published
  release.** No external campaign has been reported on, so the failure modes
  that only appear on somebody else's column names and somebody else's filter
  record are unmeasured.

## 7e. The guided page: reading someone else's table, and guessing their filters

`binderkit app` and `binderkit prepare` exist so that a user does not have to
learn this repository's column names or write a filter record from memory. Both
conveniences are inferences, and both can be wrong.

- **The column crosswalk matches names and values, and can still be wrong about
  both.** A column is mapped on its header, checked against what its values look
  like, and the match is only as strong as its weaker half
  (`binderkit/schema.py`). It is shown to the user with the evidence for it, and
  a mapping below `strong` is never acted on unattended. What it cannot catch is
  a column that is named and shaped correctly and means something else — `score`
  holding a docking score in [0, 1], for instance. The mapping is printed in the
  report for exactly this reason: a reader who was there can see it is wrong.
- **It maps names, never scales.** The fitted curves are ipSAE-family only. A
  column recognised as ipTM, pTM, pLDDT, PAE, RMSD or interface energy is named
  and then refused for calibration rather than pushed through the ipSAE curve,
  and the ledger, fingerprint and hit rate — which need no curve — still run. An
  unrecognised numeric column is not calibrated at all unless the user names its
  curve with `--score-kind`.
- **The suggested thresholds are evidence about a distribution, never a finding
  about a campaign.** A stage enters the ledger only when a person confirms it,
  and the report marks it as declared by them. What the suggestion rests on is
  that the values of a column stop just above a round number — at a step at
  least sixteen times coarser than the spacing of the data near it — and that
  the edge holds at least half as much data as the band beside it.
- **Measured, on synthetic campaigns: it finds about 95% of real cuts, and
  offers a false one on about 4% of column edges in tables where nothing was
  filtered** (`tests/test_easy_start.py`). Both numbers come from distributions
  this repo chose, so treat them as the right order of magnitude rather than as
  rates for your data. The 0.5 edge ratio was chosen against them: at 0.9 the
  false rate halves and one real cut in five is missed, and a missed cut leaves
  the user with the blank form the feature exists to replace.
- **Three kinds of cut it cannot see at all.** A cut in a thin tail, which
  removes little and leaves the density still falling (a `<= 1500` on a gamma
  whose mean is 900 goes unnoticed). A cut on a coarse integer column, where
  landing on a round number is not surprising — `n_contacts >= 15` is
  indistinguishable from a natural lower bound. And a cut on a column that is
  not in the file, which has no distribution to leave a mark in. **The absence
  of a suggestion is not evidence that nothing was filtered**, and the page says
  so where the suggestions would be.
- **The page is a user interface, not a service.** It binds to the loopback
  interface, checks the `Host` header so that a page on another site cannot
  drive it through the browser, caps the upload, and serves back only the files
  that run wrote, by name. It has no authentication, because it is one person's
  program on one person's machine; do not put it on a network interface.
- **The uploaded table is held in memory for the life of the command** and is
  not written anywhere except the report and the CSVs beside it, in the output
  directory the user named.

## 8. Environment and process

- **Nothing here ran in a sandbox.** Development was on native Windows with no
  filesystem isolation, so a misbehaving dependency had the run of the machine.
  Reproducing this work in a container would be sounder.
- **CI had never run** at the time of writing: the workflow existed before any
  remote did. The same commands pass locally on Python 3.13; the matrix also
  lists 3.11, which has not been exercised.
