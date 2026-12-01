# Lessons

Appended each session. Things worth not relearning.

---

## Session 1 — 2026-10-04/05

### Scientific

- **PDB and UniProt numbering differ by the signal peptide, and nothing warns
  you.** 6ARU numbers mature EGFR, P00533 numbers the precursor: a constant +24.
  Derive the offset by alignment and assert the identity agreement (607/609
  here). A pipeline that assumes zero offset produces a Domain III epitope two
  helical turns off, with hotspots that look completely plausible.
- **Check whether the epitope can even support the objective before designing
  for it.** Mouse cross-reactivity is bounded by epitope conservation, which is
  a property of the epitope choice, not of any binder. Domain III is 90.6%
  identical human-to-mouse, so the objective is reachable. Had it been 40%, no
  amount of design effort would have helped and that would have been worth
  knowing on day one.
- **Standard co-folding metrics are pH-blind.** ipTM and PAE carry no
  protonation state, so a pH-selectivity objective cannot be satisfied by
  folding a design well. Histidine is the only standard residue with a pKa
  between 7.4 and 6.5, which makes the charge change across that window exactly
  computable from sequence — a rare case where the honest proxy is also cheap.

### Statistical

- **Pooled AUROC is biased in both directions and the correction is not
  constant.** Expected pooling to inflate everything; measured DockQ inflated by
  up to +0.084 and several ipSAE metrics *deflated* by up to 0.049. Always
  compute both pooled and within-group, per metric.
- **Averaging an ensemble beat learning weights over it.** The plain mean of ten
  predictors scored 0.761 within-target; a leave-one-target-out logistic
  regression over all 27 columns scored 0.726. With 15 independent groups,
  fitting relative reliability overfits while the average transfers. Try the
  dumb aggregate before the model.
- **An AUROC well below 0.5 is a finding, not a bug.** Cross-predictor spread
  scored 0.370: predictive with its sign flipped.
- **Group by the unit of non-independence in the bootstrap too, not just the
  CV.** Resampling designs would have understated the CI; resampling targets is
  the correct unit, and there is a test asserting the grouped interval is not
  narrower than the design-level one.
- **Write the report generator to compute its own narrative.** The first version
  hardcoded the conclusion "pooled AUROC overstates every metric" into both the
  prose and a figure title. The data said otherwise and the report shipped a
  claim its own tables contradicted until it was caught. Conditional text driven
  by the measured values costs little and cannot go stale.

### Engineering

- **pandas 3.0 infers `StringDtype`, not `object`.** A security scan guarded by
  `if df[col].dtype != object: continue` silently skipped every text column, so
  a planted prompt injection validated clean. It would have worked on pandas
  2.x. Guard on the value, not the dtype — and write the negative test, because
  this one failed open and nothing else would have caught it.
- **Make unavailable backends raise, never silently mock.** `BackendUnavailable`
  for a GPU backend at Tier C means a degraded run cannot masquerade as a real
  one. There is a test for this.
- **An empty result must fail loudly.** With production liability caps, every
  fixture design was rejected and the submission came out empty. Shipping an
  empty CSV that "validates" would have been the worst outcome; validation
  refuses it.
- **Long quoted heredocs break in Git Bash when the body has many
  apostrophes.** Use a file-writing tool for long prose instead of fighting the
  shell.
- **The Hugging Face API caps `siblings` at 100,000 files.** A dataset with more
  files silently loses the tail of the listing, which made `tables/` and `docs/`
  look absent when they were simply truncated out. Request documented paths
  directly rather than trusting an index that can be cut off.
- **`rest.uniprot.org` answers HEAD with 403 but GET normally.** A health check
  that only sends HEAD will wrongly report UniProt as down.

### Process

- **Two independent rules agreeing is worth more than one rule deciding.** The
  tier came out C on VRAM by a 4 MiB margin, which is far too thin to hang a
  night on — but the disk guard forced C independently. Reporting both removed
  the judgement call entirely.
- **Verify the spec against the live source before building to it.** docs/SPEC.md
  listed deadlines starting at Challenge 2; Challenge 1 was open and closing in
  two days. It also asserted a Track 3 cap of 20 that no live page confirms.
- **When a cap is unverifiable, pick the value that satisfies every reading.**
  20 designs is valid under both a 20-cap and a 40-cap; 40 is not.

---

## Session 2 — 2026-10-05

### Statistical

- **Put an interval on the difference, not just on each number.** Session 1
  reported CIs on individual AUROCs but stated its conclusions in terms of gaps
  between them. Two of those gaps turned out to straddle zero. A paired
  bootstrap, scoring both metrics on the same resampled targets, is what makes a
  difference of a few hundredths resolvable at all - the marginal intervals are
  far wider than the paired one because both metrics rise and fall together as
  easy targets enter the sample.
- **Correct for the screen.** Reporting the maximum over 30 correlated metrics
  and attaching that metric's naive CI understates the uncertainty twice over.
  Re-selecting the winner inside each replicate showed the nominal winner holds
  only 64 pct of the time and 8 metrics win at least once.
- **Test "does it add anything" conditionally, not marginally.** Cross-predictor
  disagreement looked informative alone. Given the mean it is correlated with,
  it makes held-out prediction worse. The marginal test answers a question
  nobody is asking.
- **A below-chance AUROC with a wide CI is not a finding.** BBF-14 at 0.398
  looked like "worse than chance" until the interval came out as 0.000-0.764.
  Three binders cannot support a claim.
- **ECE hides non-monotonicity.** 0.078 looked respectable while the reliability
  curve inverted above 0.6. Report the Spearman correlation across bins and the
  top-decile rate, and drop bins with almost nothing in them instead of plotting
  them as points.

### Engineering

- **Validate against a published number whenever one exists.** The release
  publishes its own contact counts, which turned a plausible-looking 95.5 pct
  agreement into a found bug: non-protein chains (Cas9 sgRNA, RBX1 zinc) were
  being counted as interface. Agreement went to 100 pct. Nothing else would have
  caught it.
- **Absence is not zero.** 975 of 1309 design models have no binder side chains,
  so hydrogen bonds there are unobservable. Emitting 0 would have described the
  model, not the design. NaN, and say why.
- **Check what a score is computed over.** MMseqs identity is over the aligned
  region only, so a 9-residue match reads as 77 pct identity. Novelty must use
  identity x coverage, and a positive control is mandatory: a silently-empty
  search looks exactly like a set of perfectly novel designs.
- **Profile before optimising, then optimise the inner loop.** sklearn's
  roc_auc_score spends most of its time validating input. An exact rank-sum
  AUROC is 37x faster and made a bootstrap that ran for 25 minutes finish in
  100 seconds.
- **An exact shortcut beats an approximation.** Only atoms near the partner
  chain change SASA on binding, so restricting the computation to that zone is
  ~50x faster and provably identical (verified to 0.000 A^2).
- **A naive VRAM probe lies on Windows.** Allocate-until-OOM reported 18.25 GiB
  on an 8.19 GiB card because the driver oversubscribes into system RAM.
- **Don't claim what you didn't push hard enough to observe.** I measured no
  slowdown up to 6000 MiB, which is inside physical VRAM, so I did not report a
  spill penalty.

### Process

- **A changelog of retractions is a deliverable.** CHANGES.md is the most
  informative file in the study directory: it shows the method working on its
  own earlier output.
- **Keep the downstream documents consistent with the corrected result.** The
  README still carried session 1's withdrawn claims until it was explicitly
  updated. A report that contradicts its own repo is worse than either version.
- **Label every number measured or cited, and never average the two.** It makes
  a compute request auditable instead of persuasive.

## Session 4

### Git

- **A `.gitignore` miss is cheap to make and expensive to carry.** 543 MB of
  MMseqs2 databases, tool archives and cached structures sat in 17 commits of
  history against 1.7 MB of tracked source. Untracking them (session 2) does
  not remove them; only a history rewrite does, and only while the history is
  private. `git filter-repo --path work/ --invert-paths` took **1.46 seconds**
  and brought `.git` from 544 MB to 1.2 MB. The expensive part was never the
  rewrite -- it was that nobody could do it from a bridged session, so it
  waited two sessions and nearly got pushed.
- **Do the rewrite before the first push, not after.** The window is exactly
  as long as the history stays private. Session 3 correctly ordered the
  remote *after* the rewrite for this reason.
- **A rewrite invalidates every SHA anyone wrote down.** Three citations went
  stale: two in docs/SPEC.md and one in a submission `provenance.json`, which is
  the one that matters -- a provenance record pointing at a commit that no
  longer exists is worse than no provenance record. `filter-repo` leaves
  `.git/filter-repo/commit-map`; use it rather than re-deriving by hand.

### Tooling

- **Do not write backslash escapes through a quoted shell heredoc.** On this
  setup `\b` inside a Python string arrived as a literal 0x08 and `"\n"`
  arrived as a real newline, producing a regex that silently matched nothing
  and a source file that would not parse. Build escapes with `chr(92)` or
  write the script to a file first. Both instances were caught within a
  minute -- one by the linter, one by a failing test -- which is the argument
  for running both after every mechanical edit, not at the end.
- **A global search-and-replace needs a diff review, not just a test run.**
  Replacing `CHANGES.md` with `CHANGEstats.md` in an earlier pass also turned
  `DATA_NOTES.md` into `DATA_NOTEstats.md`, inside a generated report, where
  no test could see it. It survived two sessions.
- **A generator that fights a pre-commit hook will lose once per run.** The
  report writers appended a trailing blank line and `end-of-file-fixer`
  removed it, so every regeneration produced a spurious diff. Fix the
  generator, not the file.

## Session 5 — the calibration layer

### Scientific

- **Check the brief's premise against the data before building on it.** The
  brief for this feature said the reliability curve inverts above 0.6 and that
  ranking by raw score therefore lands in an anti-calibrated regime. The first
  half is study 1's number and is right; the second does not follow. The
  inversion belongs to study 1's *fitted logistic model probability*, not to
  the raw confidence score, whose observed rate rises across all ten deciles.
  Half an hour of looking at the deciles before writing any code changed what
  the default selection policy should be. A premise inherited from your own
  earlier work is exactly the kind nobody re-checks.
- **Flat is not inverted, and they call for different remedies.** A flat band
  means the score cannot order those designs, so any tie-break is defensible
  and the question is empirical. An inverted band would mean the score orders
  them backwards, which makes taking the top actively wrong. The brief's remedy
  was written for the second case and the data showed the first.
- **A monotone recalibration cannot reorder a ranking.** Obvious once stated,
  and it was not stated anywhere in the brief, which asked for the
  recalibrated selection to be compared against "the naive strategy, top-K by
  raw score" as though they could differ. They cannot. What recalibration buys
  is the number attached to the ranking.

### Statistical

- **Report the trivial floor next to the headline, or the headline lies.** A
  constant equal to the base rate has an expected calibration error of exactly
  zero: it is perfectly calibrated in aggregate and useless. Quoting ECE alone
  would have made this layer look far better than it is. The Brier skill
  against that floor is +0.079, and that number is what belongs in the README.
- **Aggregate calibration can hide per-group calibration completely.** Pooled
  held-out ECE 0.041; per-target held-out ECE from 0.034 to 0.532. The pooled
  number is not wrong, it is answering a question nobody asked.
- **An interval that resamples the fit does not cover a new group.** Resampling
  targets gives the uncertainty in the *average* curve, which shrinks like
  one over root fifteen. What a user needs is the spread for *one* target,
  which does not shrink at all. The first construction covered 11 of 15 and
  looked fine until it was replayed; carrying a per-target multiplicative error
  measured by replay brought it to 15 of 15.
- **Validate a point estimate, not just its interval.** The interval covered
  while the point estimate under-counted by a quarter at every budget, in the
  same direction. Coverage alone would never have caught it.

### Engineering

- **Do not interpolate a step function to make it look smoother.** Isotonic
  regression supports fourteen levels on this data; interpolating between knots
  handed back a distinct probability for nearly every one of 1,320 designs,
  implying a resolution the fit does not have, and destroyed the plateaus the
  selection policies read to decide where a tie-break is a policy choice.
- **A policy that silently returns fewer wells than the budget is unusable.**
  The `spread` rule filled only the bands above the mean and quietly handed
  back eleven wells when asked for twenty. A test that asserted every policy
  spends the whole budget caught it.
- **Put the artefact in the package, the fit in the studies.** `binderkit
  calibrate` loads a committed JSON and needs no network, no GPU and no study
  code; `binderkit study calibration` refits it from the release. The same
  split keeps `src/` from importing `studies/`.

## Session 6 — the campaign report

### Statistical

- **Any "best of N" statistic needs a null that is also a best of N.** The
  selection fingerprint screens every numeric column for how well a threshold
  on it reproduces the ordering, then reports the winner. A fixed bar of 0.60
  AUROC called a *random* ordering "partly explained by `ipsae_mean`" because
  the best of four columns reached 0.613 by chance. The bar is now the 99th
  percentile of the best-of-N AUROC over 500 permutations of the ordering, with
  the whole screen re-run inside each permutation. The constant was not too low
  — it was the wrong kind of object.
- **Permute once per replicate, not once per column.** Sharing one permutation
  across the columns inside a replicate keeps their correlation, and correlated
  candidates inflate a maximum less than independent ones do. Permuting each
  column separately would have assumed independence and set the bar too high,
  which is the opposite error and just as wrong.
- **Choose a threshold from the cost of each error, and write down which costs
  what.** The percentile went to 99 from 95 not because 95 "felt loose" but
  because the two errors are not symmetric: missing a weak signal costs a
  sentence saying the ordering is unexplained by the table, which is the
  truthful fallback anyway, while a false alarm puts doubt into a report about
  a campaign where nothing of the kind happened, and the reader cannot check.
  The asymmetry is in a comment next to the constant, so the next person can
  disagree with the reasoning rather than guessing at it.
- **Conditioning changes the answer, so do it before reporting.** On the
  scratch campaign a column correlated with the real rule reached AUROC 0.873
  and would have been reported as a second explanation. Residualised on the
  leader it falls to 0.329. Reporting both raw maxima would have been two
  findings where there is one.
- **A Wilson interval does not cover the thing that matters most here.** The
  conditional hit rate's interval covers the binomial sampling error of the
  designs ordered — not the choice of what to order, not the target's base
  rate, not the label ceiling. The condition is part of the number, so it is
  written into the sentence rather than placed near it.

### Engineering

- **Test a false-alarm rate, not one draw.** The first test of the fingerprint
  checked a single random ordering with one seed and passed while the method
  was wrong. Replacing it with twenty seeds and an assertion on how many were
  attributed to a column is what made the winner's curse visible, and it is the
  test that will catch the next regression in the null.
- **Parse a recorded threshold; never evaluate it.** A filter record is a file
  someone else wrote. `parse_threshold` matches a closed list of six
  comparisons and a bare number, and returns `None` for anything else so the
  caller reports it as unparsed. `binderkit.registry` imports the same function,
  so the report and the contribution format cannot drift on what a threshold is.
- **An unmeasured outcome is NaN, never zero.** A design with no recorded
  result is not a failure. Carrying it as `0` would quietly deflate every hit
  rate in the report, and the bug would look like a disappointing campaign
  rather than a bug.
- **A verdict roll-up should take the worst, not the mean.** Averaging five
  section verdicts would let four passes bury one stop. `worst()` is three
  lines and is the reason a missing filter record stops the whole page rather
  than costing it a fifth of a grade.
- **"Self-contained" is a property worth asserting in a test.** The page's
  value is that it survives being attached to an email, so a test counts
  scripts, images, links and external `src`/`href` attributes and requires zero
  of each. It is easier to add an asset by accident than to notice one later.
- **Normalise line endings before committing, or the diff hides the change.**
  Writing a file from Python on Windows turned a 40-line change to
  `calibration.py` into a 1,156-line diff. The repo is already mixed, so the
  rule for now is to match whatever the committed version of the file uses and
  not to fix the mix in a commit about something else.
