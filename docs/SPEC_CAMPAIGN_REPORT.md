# SPEC — the campaign report, and the calibration engine under it

Status: not implemented. This document replaces `SPEC_CALIBRATION_LAYER.md` as the lead brief; the calibration work described there becomes the engine, not the product.

## 0. Context for the implementing agent

Read `docs/SPEC.md`, `docs/LIMITATIONS.md` and `docs/WRITEUP.md` first. Everything in them still binds.

This is the first thing in the repo someone else will *act on*. A number someone spends money against is a more dangerous artefact than a number in a README, so every caveat in `LIMITATIONS.md` must survive into the tool's output rather than its documentation.

Small, reviewable commits. Never backdate. Never claim a result the code has not produced.

## 1. Evidence that this is wanted

This is not an invented need. The field has stated it.

- A 2026 review of AI protein design concludes that hit rates are conditional, that success rates across papers are not cleanly comparable, and that the next step is "**tougher accounting: clearer disclosure of filtering steps and failures**." (Current Opinion in Structural Biology review, discussed at https://x.com/AllThingsApx/article/2046256047199781026)
- A CRO writing publicly about what it sees in production: "RFdiffusion, BindCraft and ProteinMPNN optimize for structure and binding, not for developability. The headline numbers, '90% of designs bind', are correct in their context and misleading out of it. In production binder design campaigns, the wet-lab hit rate for raw output is a small fraction of the published rate." (https://www.ranomics.com/de-novo-protein-design-failure-modes)
- The same CRO's advice to buyers: "**Ask whether developability filters are applied before delivery. A list of 1,000 designs without filters is much less useful than 100 filtered designs.**" (https://www.ranomics.com/ai-driven-protein-design)
- OpenAI's 24 November 2026 preprint reporting 35 of 322 designed minibinders binding states the same caveat unprompted: hit rates depend on how strict the filtering was and how binding is defined. Boltz-2, OpenDDE and ESMFold2 were the filters.

Read together: **filtering determines the hit rate, nobody reports filtering in a comparable way, and both sellers and buyers have said so in public.** That is a reporting-standard gap, and this repo holds the one public dataset where filter scores and adjudicated outcomes are both present.

## 2. The user, their day, the friction

**The user.** A protein engineer at a biotech or an academic group with a design pipeline and a fixed assay budget.

**Their day.** Generate backbones, design sequences, fold, filter, pick, order, wait weeks, get results, repeat. A typical chain is tens of thousands of backbones narrowed to a few hundred ordered.

**Two recurring frictions, every campaign:**
1. *Which of these do I order, and how do I justify the list to whoever holds the budget?* Today the justification is "they scored highest."
2. *What do I write down about how I filtered, so that my hit rate means something to anyone else, including me next quarter?* Today: nothing standard, which is exactly what the sources above complain about.

The second is the one nobody serves.

## 3. The artifact

Three design laws, taken from why FastQC and MultiQC became universal despite computing nothing you could not compute yourself:

1. **A declared position in the workflow.** This runs after filtering and before ordering. Say that in the README's first line.
2. **A verdict, not a number.** Every section of the report ends in pass, caution or stop, with a reason.
3. **One self-contained file a human can forward.** A single HTML page, no assets, openable in any browser, attachable to an email.

## 4. What to build

### 4.1 `binderkit report` — the lead feature

Input: the campaign's design table, with whatever score columns exist, plus a record of the filters applied and their thresholds. Accept a partial record; infer what can be inferred and mark the rest unknown.

The report contains:
- **The filter ledger.** Each stage, the threshold, how many entered, how many survived. This is the artefact the field asked for.
- **The conditional hit rate**, if outcomes are known, with a Wilson interval, stated against the filtering that produced it rather than in isolation.
- **Where this campaign sits** against the reference distribution from the 1,320-design dataset, per target where comparable.
- **A selection fingerprint**: what the ordered subset looks like it was selected on, inferred from the score distributions of ordered versus unordered designs. This answers the buyer-side question above, and it works even when the filter record is missing.
- **Calibration of the primary ranking score on this campaign**, if outcomes are known.
- A verdict per section.

### 4.2 `binderkit calibrate` — the engine

Isotonic regression mapping score to observed binding rate, fitted on the retained 1,320 designs. **Fit and validate with target-grouped cross-validation**, holding out whole targets, for the same reason the rest of the repo resamples whole targets. Report held-out calibration error, never in-sample. Intervals from the existing grouped bootstrap; do not write a second resampling path.

### 4.3 `binderkit select` — the order sheet

Given a budget of K wells, return the K designs to order, the expected number of true binders with an interval, the same expectation for naive top-K, and the random-selection floor.

Selection is not a sort. Where the calibration is flat or inverted, ranking within that band carries no information and concentrating budget at the top is wrong. Implement the policy explicitly, document it, make it switchable, and never hide it inside a sort.

Export the chosen set as a CSV shaped for a synthesis order, plus a one-paragraph justification the user can paste into a request.

### 4.4 The hero figure

The reliability diagram: fitted curve against the diagonal, the inversion above 0.6 visible, bin counts shown, intervals drawn. Readable at thumbnail size, standing alone without the README.

### 4.5 Later, only once the above is in use

A **versioned public registry** of campaigns carrying both filter records and outcomes, so the reference distribution sharpens. Design the file format now; build the service only when someone outside this repo has run `report`.

## 5. Honesty constraints — these go in the output, not only the docs

1. **Selection bias.** The release states ipSAE was the metric designs were selected on, so the calibration is fitted on an already-filtered pool. It does not transfer to an unscreened pipeline, and the operating point least of all. Print this whenever `select` runs.
2. **The label ceiling.** Two CROs agreed 89% of the time. No output can be more accurate than its labels. State it beside any expectation.
3. **Per-target point estimates are refused.** Four of fourteen per-target intervals include chance. A supplied target sets the base rate and nothing else.
4. **Out of range is flagged**, never extrapolated.
5. **New targets.** The mapping was measured on 15 targets; applying it elsewhere is extrapolation and is labelled as such.
6. **The selection fingerprint is an inference**, not a disclosure. It says what the ordering looks consistent with, never what someone did.
7. **Soft signal, never a hard filter.**

## 6. Acceptance criteria

- `report` produces one self-contained HTML file with no external assets.
- `report` runs with outcomes absent, emitting the ledger and fingerprint and marking the rest unavailable.
- Held-out, target-grouped calibration error is in the README next to the command that produces it.
- The expected-binders claim is validated by replaying real outcomes on held-out targets: predicted expectation must cover realised count within its interval across folds. If it does not, report that and do not ship the claim.
- Every constraint in section 5 appears in the output of the relevant command.
- Tests cover the grouped CV split, the interval path, the out-of-range flag, the per-target refusal, and the fingerprint on a synthetic campaign with a known selection rule.
- No existing README number changes.

## 7. What not to do

- Do not fit calibration without grouping by target.
- Do not imply this works on a raw, unscreened pool.
- Do not present the fingerprint as a claim about anyone's conduct.
- Do not silently drop designs the calibration cannot handle.
- Do not expand into design generation. The repo is Tier C and says so.
