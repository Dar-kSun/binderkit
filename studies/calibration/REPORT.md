# The calibration layer

From a score to a measured probability of binding, and from a probability to a choice of which wells to order. Fitted on **1320 designs against 15 targets** with adjudicated wet-lab outcomes, from the Anthropic/claude-protein-binder-design release (CC BY 4.0).

Model `ipsae-v1`, fitted 2026-11-30 at commit `38f552e96269`.

Reproduce with `binderkit study calibration`. Every number below is written by
`studies/calibration/fit.py` into `summary.json` and read from there.

![reliability diagram](figures/reliability.png)

---

## 1. What the fit says

The default curve calibrates `ipsae_mean`, the mean ipSAE across the release's ten co-folding predictors, which study 1 found to be the strongest ranking signal available (within-target AUROC 0.761).

| | |
|---|---|
| designs fitted on | 1320 |
| targets | 15 |
| campaign base rate | 0.2682 |
| fitted score range | 0.000 to 0.905 |
| distinct probability levels | 14 |
| probability at the bottom of the range | 0.098 |
| probability at the top of the range | 0.505 |

A design at the very top of the measured score range binds about **50%** of the time, not 90% as the raw score of 0.905 reads. That gap is the entire reason this layer exists.

## 2. Held-out, target-grouped calibration error

In sample this estimator is calibrated by construction and its error is 0.000, which is why no in-sample number appears here. Every fold below holds out one whole target: its designs are scored by a curve fitted on the other 14.

| | value |
|---|---|
| **held-out ECE** | **0.0406** |
| held-out Brier | 0.1809 |
| Brier, predicting the base rate for every design | 0.1963 |
| **Brier skill against that floor** | **+0.0785** |
| held-out probability range | 0.070 to 0.642 |
| per-target ECE, worst to best | 0.532 to 0.034 |

**The Brier skill is +0.079.** Read that plainly: as a probability for one target, the recalibrated number is barely better than announcing the campaign base rate for every design. The reason is in the per-target column -- the aggregate ECE of 0.041 hides per-target errors from 0.034 to 0.532, because the dominant term is the target's own base rate and the curve does not know it.

What the curve *is* good for is ranking and allocation, where study 1 already measured its value, and for turning a score into a campaign-average probability with an honest interval. The tool says this in its own output rather than only here.

### Per-target held-out error

| target | n | observed rate | mean predicted | ECE |
|---|---|---|---|---|
| MBP | 90 | 0.000 | 0.212 | 0.212 |
| 15-PGDH | 30 | 0.033 | 0.181 | 0.191 |
| BBF-14 | 90 | 0.033 | 0.222 | 0.189 |
| TNFa | 150 | 0.080 | 0.181 | 0.101 |
| Cas9 | 90 | 0.111 | 0.077 | 0.034 |
| EGFR | 90 | 0.111 | 0.215 | 0.104 |
| Nipah-G | 90 | 0.211 | 0.187 | 0.087 |
| TrkA | 90 | 0.222 | 0.422 | 0.200 |
| Latent GDF-8 | 60 | 0.233 | 0.113 | 0.121 |
| BHRF1 | 90 | 0.256 | 0.479 | 0.233 |
| RBX1 | 90 | 0.311 | 0.309 | 0.108 |
| PD-L1 | 90 | 0.433 | 0.433 | 0.103 |
| IL-7Ra | 90 | 0.544 | 0.381 | 0.208 |
| VEGF-A | 90 | 0.600 | 0.165 | 0.437 |
| TREM2 | 90 | 0.800 | 0.294 | 0.532 |

## 3. Every score column, calibrated the same way

Study 1 found that one predictor is not measurably worse than the mean of ten, so a user running a single predictor needs a curve for that predictor and not a rescaling of someone else's. Each is fitted and validated identically; `binderkit calibrate` picks by column name and refuses to fall back to the default, because calibrating one predictor's scores against another's would be a silent error.

| score column | levels | held-out ECE | held-out Brier | Brier skill |
|---|---|---|---|---|
| `ipsae_mean` | 14 | 0.0406 | 0.1809 | +0.0785 |
| `ipsae_min_ptxv2` | 7 | 0.0528 | 0.1920 | +0.0216 |
| `ipsae_min_afm3` | 11 | 0.0779 | 0.1867 | +0.0731 |
| `ipsae_min_boltz2` | 8 | 0.0478 | 0.1902 | +0.0308 |
| `ipsae_min_chai1` | 11 | 0.0972 | 0.1771 | +0.0978 |
| `ipsae_min_of3` | 10 | 0.0557 | 0.1798 | +0.0840 |
| `ipsae_min_odde` | 11 | 0.0836 | 0.1940 | +0.0114 |
| `ipsae_min_ef2fast` | 11 | 0.0967 | 0.1854 | +0.0551 |
| `ipsae_min_ef2full` | 10 | 0.0991 | 0.1879 | +0.0425 |
| `ipsae_min_rf3` | 10 | 0.0391 | 0.1938 | +0.0124 |
| `ipsae_min_af3of3` | 9 | 0.1291 | 0.1870 | +0.0471 |

## 4. Does the expected-binders claim survive replay?

`docs/SPEC_CALIBRATION_LAYER.md` section 4 makes this the gate on shipping the claim: replay the real outcomes on held-out targets and check that the predicted expectation covers the realised count. Both modes are reported, because they are different claims.

![expected against realised](figures/expected_vs_realised.png)

| mode | budget | coverage | nominal | mean interval width | mean \|error\| | total predicted | total realised |
|---|---|---|---|---|---|---|---|
| base rate supplied | 10 | 14/15 | 95% | 8.0 wells | 2.3 | 67 | 76 |
| base rate supplied | 20 | 15/15 | 95% | 14.7 wells | 2.9 | 128 | 135 |
| base rate supplied | 50 | 14/15 | 95% | 23.1 wells | 5.2 | 281 | 268 |
| base rate unknown | 10 | 14/15 | 95% | 9.6 wells | 3.3 | 78 | 76 |
| base rate unknown | 20 | 14/15 | 95% | 18.6 wells | 5.7 | 148 | 135 |
| base rate unknown | 50 | 13/15 | 95% | 41.5 wells | 11.1 | 262 | 268 |

**The claim is shipped.** At twenty wells with a base rate supplied the interval covered 15 of 15 held-out targets against a nominal 95%, and the point estimate was within 2.9 wells of the realised count on average. The weakest cell in the table is 13/15, which fifteen folds cannot distinguish from 95% either way.

### The point estimate needed a measured correction

The sum of the recalibrated probabilities **under-counts**, in the same direction at every budget and in both modes:

| mode | budget | sum of probabilities | x replay factor | realised | mean \|error\| raw -> corrected |
|---|---|---|---|---|---|
| base rate supplied | 10 | 53 | 1.33 -> 67 | 76 | 2.5 -> 2.3 |
| base rate supplied | 20 | 103 | 1.30 -> 128 | 135 | 3.5 -> 2.9 |
| base rate supplied | 50 | 238 | 1.18 -> 281 | 268 | 4.7 -> 5.2 |
| base rate unknown | 10 | 55 | 1.38 -> 78 | 76 | 3.5 -> 3.3 |
| base rate unknown | 20 | 105 | 1.40 -> 148 | 135 | 6.0 -> 5.7 |
| base rate unknown | 50 | 228 | 1.17 -> 262 | 268 | 10.6 -> 11.1 |

The top K designs for one target sit at the very top of the score range, where the curve is pulled down both by the shrinkage in section 7 and by averaging over fifteen targets whose top bands differ. `selection.expected_binders` therefore scales the sum by the median held-out replay ratio and keeps the unscaled sum beside it. The correction is measured, named in the output, and reported here with the error of both versions, rather than folded in silently.

It is not a free win: the correction reduced the mean absolute error in 4 of the 6 cells above and increased it in the rest, mostly at the largest budget, where scaling a sum that was already close overshoots. It is shipped because it removes a systematic bias of a quarter that was in the same direction every time, and the uncorrected sum stays available in the output for anyone who prefers the unscaled number.

**It is shipped with its width stated, which is the uncomfortable part.** The mean interval at twenty wells is 14.7 wells wide with a base rate supplied and 18.6 wells wide without one. On several targets it runs from zero to the whole budget. That is not a defect in the arithmetic: one of the fifteen measured targets returned zero binders in its top twenty and another returned twenty, so a lower bound of zero is what fifteen targets support. A narrower interval here would be a fabrication.

An earlier construction, resampling only the fitted curve, covered 11 of 15 and was discarded: the curve's *shape* varies between targets by more than resampling targets admits, so the interval has to carry a per-target multiplicative error measured by replay. That is what `count_ratios` in the artefact holds and what `selection.expected_binders` draws from.

## 5. The budget policy, and the one the brief expected

![policy replay](figures/policy_replay.png)

The brief anticipated that where the calibration is flat, the honest action is to spread the budget across the flat band rather than concentrate it at the top. That is implemented as `banded`, and on replay it lost binders at every budget tested, distinguishably so at 10 wells.

| budget | topk | banded | spread | naive | random |
|---|---|---|---|---|---|
| 10 wells x 15 targets | **76** | 69 | 65 | 76 | 46 |
| 20 wells x 15 targets | **135** | 128 | 114 | 135 | 82 |
| 50 wells x 15 targets | **268** | 256 | 252 | 268 | 214 |

Paired over targets, resampling whole targets:

| budget | comparison | difference per target | 95% CI | verdict |
|---|---|---|---|---|
| 10 | `topk - banded` | +0.47 | [+0.200, +0.800] | distinguishable |
| 10 | `topk - spread` | +0.73 | [-0.133, +1.535] | **cannot be distinguished at this sample size** |
| 10 | `topk - naive` | +0.00 | [+0.000, +0.000] | **identical** -- the same designs, every target |
| 10 | `topk - random` | +2.00 | [+1.000, +3.067] | distinguishable |
| 20 | `topk - banded` | +0.47 | [-0.333, +1.600] | **cannot be distinguished at this sample size** |
| 20 | `topk - spread` | +1.40 | [+0.467, +2.400] | distinguishable |
| 20 | `topk - naive` | +0.00 | [+0.000, +0.000] | **identical** -- the same designs, every target |
| 20 | `topk - random` | +3.53 | [+2.133, +5.067] | distinguishable |
| 50 | `topk - banded` | +0.80 | [+0.000, +1.802] | **cannot be distinguished at this sample size** |
| 50 | `topk - spread` | +1.07 | [+0.200, +2.067] | distinguishable |
| 50 | `topk - naive` | +0.00 | [+0.000, +0.000] | **identical** -- the same designs, every target |
| 50 | `topk - random` | +3.60 | [+2.000, +5.133] | distinguishable |

Two things follow, and the tool prints both. First, **`naive` and `topk` select the same designs and find the same binders.** A monotone recalibration maps the score order onto itself; it cannot reorder a ranking. What it changes is the number attached to the ranking, not the ranking. Anyone claiming a recalibration improved their hit rate by reordering has either used a non-monotone fit or is mistaken.

Second, **`topk` is the default and `banded` is not.** The brief asked for the rule to be explicit, documented and switchable; it is all three, and it is also measured, which is the part that settles the default. Nothing here says spreading is wrong in general -- only at 10 wells is the loss resolved at this sample size, and elsewhere the interval straddles zero. It says the brief's expectation was not confirmed, so it is not the default.

### Why `banded` was worth testing anyway

The argument for spreading is that the score should stop discriminating inside the band it ranks highest. The point estimates say it does; the intervals say fifteen targets cannot establish it.

| band | designs | targets scored | binder rate | within-target AUROC | 95% CI | |
|---|---|---|---|---|---|---|
| score >= 0.700 | 449 | 9 | 0.492 | 0.636 | [+0.438, +0.795] | includes chance |
| score >= 0.772 | 261 | 5 | 0.563 | 0.618 | [+0.499, +0.718] | includes chance |
| score >= 0.822 | 125 | 4 | 0.584 | 0.441 | [+0.304, +0.642] | includes chance |

Within-target AUROC falls from 0.761 over the full score range (study 1) to 0.441 inside the band above 0.822, below chance. But **every one of these intervals includes chance**, and the narrowest band is scored on only 4 targets, because restricting to the top band removes most targets entirely. So this is **suggestive and not established**: the direction is what the `banded` policy assumes, and the sample size cannot confirm it. Reported here as a measurement that did not resolve, which is why the remedy built on it is not the default. `banded` stays available and documented for anyone whose own data says otherwise.

## 6. A correction to this feature's own brief

![where the inversion lives](figures/where_the_inversion_lives.png)

The brief states that the reliability curve inverts above 0.6, that designs scored at 0.729 bound 28.2% of the time, and that a user ranking by raw score is therefore operating where the score is anti-calibrated. The first two are study 1's numbers and are correct. **The third does not follow, and the data says it is wrong.**

Those numbers describe study 1's leave-one-target-out **logistic model probability** (`studies/retrospective/calibration.json`, bin 0.7-0.8: mean predicted 0.729, observed 0.282, n=39). The raw confidence score a user actually holds does not invert. Across its ten deciles the observed binder rate rises from 6.1% to 56.8%, with 1 decile-to-decile decrease(s), at decile(s) 2 -- none in the upper half, where the inversion was said to be.

| decile | n | score range | observed rate |
|---|---|---|---|
| 1 | 132 | 0.000-0.121 | 0.061 |
| 2 | 132 | 0.122-0.293 | 0.030 |
| 3 | 132 | 0.293-0.415 | 0.121 |
| 4 | 132 | 0.415-0.509 | 0.159 |
| 5 | 132 | 0.510-0.586 | 0.174 |
| 6 | 132 | 0.587-0.653 | 0.250 |
| 7 | 132 | 0.654-0.721 | 0.348 |
| 8 | 132 | 0.722-0.771 | 0.417 |
| 9 | 132 | 0.772-0.821 | 0.553 |
| 10 | 132 | 0.821-0.905 | 0.568 |

What is true of the raw score at the top is weaker and different: the top of the range is **flat, not inverted**. The fitted curve assigns a single probability of 0.505 to every design scoring above 0.829 -- 104 designs, 8% of the pool -- and the within-band table above shows its ordering there is no better than chance, though not resolvably worse either.

The distinction decides what to do. **Flat** means the score cannot tell you which of those designs to order, so any tie-break is defensible and the measured question is which one does best. **Inverted** would have meant it tells you backwards, which would make taking the top of the ranking actively wrong. The brief's remedy was written for the inverted case; the replay in section 5 is a test of it in the flat case, and it did not confirm it.

No number in `README.md` changes as a result. Study 1's statement about its own model probability was accurate; what this report corrects is a step of reasoning in the brief for this feature, before any of it reached a user.

## 7. Does the result hang on the estimator's two settings?

`MIN_BIN = 30` and `ALPHA = 10.0` are fixed a priori in `binderkit/calibration.py`, for the reasons given there. This table is a check that the result does not depend on them, not a menu the shipped values were chosen from -- picking the best row here is the selection bias study 1 corrects for.

| min_bin | alpha | held-out ECE | held-out Brier | held-out p range | |
|---|---|---|---|---|---|
| 20 | 0 | 0.0913 | 0.1836 | 0.000-0.767 |  |
| 20 | 5 | 0.0426 | 0.1817 | 0.054-0.696 |  |
| 20 | 10 | 0.0299 | 0.1820 | 0.090-0.642 |  |
| 20 | 20 | 0.0412 | 0.1843 | 0.135-0.568 |  |
| 30 | 0 | 0.0527 | 0.1832 | 0.000-0.767 |  |
| 30 | 5 | 0.0410 | 0.1812 | 0.040-0.696 |  |
| 30 | 10 | 0.0406 | 0.1809 | 0.070-0.642 | **shipped** |
| 30 | 20 | 0.0315 | 0.1819 | 0.112-0.568 |  |
| 50 | 0 | 0.0517 | 0.1814 | 0.000-0.700 |  |
| 50 | 5 | 0.0465 | 0.1804 | 0.025-0.675 |  |
| 50 | 10 | 0.0485 | 0.1801 | 0.047-0.652 |  |
| 50 | 20 | 0.0288 | 0.1803 | 0.080-0.614 |  |

Held-out ECE moves between 0.0288 and 0.0913 and Brier between 0.1801 and 0.1843 across every setting, so nothing here rests on the choice. The one row that matters is the shrinkage: at `alpha = 0` the held-out fit reaches 0.000 and 0.767, certainties that 1320 designs cannot support and which make the expected-count interval degenerate. That is why shrinkage is on.

## 8. Limits

These are the limits of the *layer*; the limits of the data under it are in `docs/LIMITATIONS.md` section 7 and apply unchanged.

1. **The fitted pool is pre-filtered.** The release states designs were selected on ipSAE (the release's own design-selection metric). The curve therefore describes an already-screened pool and does not transfer to a raw, unscreened design set, where the probabilities will read too high. The tool prints this whenever `select` runs.
2. **The label ceiling is 0.890.** Two CROs testing the same designs agreed that often. No output of this layer can be more accurate than its labels.
3. **No per-target calibration is emitted, at all.** Four of fourteen per-target intervals in study 1 include chance. A target supplied to either command sets the base rate and nothing else, and the command says so.
4. **15 targets is a small number of independent units.** It is the reason every interval here is wide, and widening them further would be more honest than narrowing them.
5. **Applying the curve to a target unlike the measured fifteen is extrapolation**, and is flagged as such rather than refused, because refusing would just push the user back to the raw score.
6. **Scores outside the fitted range are held flat and flagged**, never extrapolated through, and designs with no score come back empty rather than imputed.
7. **This is a soft signal.** It ranks and allocates. It is not a pass/fail gate, consistent with `docs/SPEC.md` section 8.3.

## 9. Contributing outcomes

The curve sharpens with campaigns, not with cleverness. The file format and the contribution path are specified in [`docs/CALIBRATION_REGISTRY.md`](../../docs/CALIBRATION_REGISTRY.md). No service is built, and none should be until this single-campaign version is in use by someone.
