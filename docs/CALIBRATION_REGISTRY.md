# The calibration registry — file format and contribution path

Status: **format specified, validator implemented, no service built.**

`docs/SPEC_CALIBRATION_LAYER.md` section 2.4 is explicit about the order: design
the file format and the contribution path now, and do not build the service
until the single-campaign version is in use by someone. That is where this
stands. `binderkit.registry` can read, write and check a contribution file
today; nothing uploads anything anywhere, and nothing will until someone has a
reason to.

## Why a registry at all

The curve in `src/binderkit/data/calibration_ipsae_v1.json` is fitted on one
campaign: 1,320 designs, 15 targets, two CROs, 2026. Every limitation of that
curve traces back to the same root — **15 targets is a small number of
independent units**. It is why the intervals in `studies/calibration/REPORT.md`
are wide, why no per-target calibration is emitted, and why the Brier skill
against a constant is +0.079 rather than something worth acting on
target-by-target.

None of that is fixed by a better estimator. It is fixed by more campaigns, and
specifically by more *targets*. One contributed campaign of 200 designs against
3 new targets moves the curve more than a thousand more designs against the
same fifteen would.

## What a contribution is

One file per campaign, JSON, one record per design, carrying **the in-silico
score and the adjudicated outcome, and nothing that identifies the molecule.**

Sequences are deliberately not part of the format. A contributor should be able
to sharpen a public curve without publishing their designs, and a registry that
demands sequences will receive nothing. The cost is that no one can re-derive a
score from a contribution, which is why `score_method` has to be specific
enough to stand on its own.

```json
{
  "schema": "binderkit-calibration-contribution/1",
  "campaign_id": "yourlab-2027-01",
  "contributor": "a name or handle you are willing to have cited",
  "licence": "CC BY 4.0",
  "submitted": "2027-01-15",
  "score_method": {
    "name": "ipsae_min",
    "predictor": "boltz2",
    "version": "2.1.0",
    "n_seeds": 5,
    "aggregation": "min across seeds",
    "notes": "co-folded in complex; monomer folds not used"
  },
  "assay": {
    "method": "yeast display, 2 replicates",
    "readout": "binding at 100 nM",
    "adjudication": "both replicates positive",
    "n_vendors": 1,
    "vendor_agreement": null
  },
  "selection": {
    "pre_filtered_on": "ipsae_min_boltz2 > 0.5",
    "pool_before_filter": 9400,
    "notes": "the pool scored here is already screened; see section 'Selection'"
  },
  "designs": [
    {"target": "CD20", "score": 0.731, "bound": true,  "design_key": "d0001"},
    {"target": "CD20", "score": 0.402, "bound": false, "design_key": "d0002"}
  ]
}
```

### Required fields

| field | why it is required |
|---|---|
| `schema` | so a future format change is detectable rather than silent |
| `campaign_id` | the unit of contribution, and what gets credited |
| `licence` | a contribution with no licence cannot be redistributed, so it cannot be used |
| `score_method.name` + `.predictor` + `.version` | **a score is meaningless without them.** `ipsae_min` from two predictor versions are two different quantities, and merging them would quietly blur the curve |
| `assay.adjudication` | how a yes/no was reached from the raw readout. The repository's own label is model-adjudicated over two assays that disagree 11% of the time; another campaign's "bound" may mean something else |
| `selection.pre_filtered_on` | **the single most important field**, and the one most likely to be left out. See below |
| `designs[].target` | the unit of independence. Every fit groups by it |
| `designs[].score`, `designs[].bound` | the measurement |

`design_key` is optional and is for the contributor's own bookkeeping; it is
never interpreted.

### Selection

A contribution describing a pool that was already filtered on the same score
being calibrated is still useful — the shipped curve is exactly that — but it
**must say so**, because it changes what the curve means. A curve fitted across
contributions that silently mix screened and unscreened pools would be worse
than no curve, since the operating point would be an average of two
incompatible regimes and nobody could tell.

So `selection.pre_filtered_on` is required, and `null` is a valid value meaning
"nothing was filtered", not "we did not record it". The validator rejects a
missing key and accepts an explicit `null`.

## Validating a contribution before sending it

```bash
python -c "from binderkit.registry import validate_file; import sys; \
           r = validate_file('my_campaign.json'); print(r.render()); \
           sys.exit(0 if r.ok else 1)"
```

The checks are in `src/binderkit/registry.py` and are deliberately dull: the
schema tag, the required fields, score and outcome types, at least
`MIN_DESIGNS_PER_TARGET` designs on each target, both outcome classes present
somewhere, and no field that looks like a sequence. They catch the mistakes
that would otherwise be found after merging, which is too late.

## The contribution path

1. Export your campaign in the format above and run the validator.
2. Open a pull request adding the file under `registry/campaigns/`, with the
   licence stated in the file and in the pull request.
3. The fit is re-run with the contribution included, by the same command as
   now. The held-out, target-grouped error and the coverage replay in
   `studies/calibration/REPORT.md` are regenerated and must not get worse for
   the contribution to be merged, or the regression must be explained.
4. The artefact's `version` is bumped and the campaigns behind it are listed in
   it. **A curve always names the campaigns it was fitted on**; a user who
   acts on a number is entitled to know what it was measured on.

No account, no upload endpoint, no service. A pull request is a contribution
path, and it has the property a service would have to be built to match: the
change is reviewable and the history is public.

## What would make a service worth building

Not volume. The signal to build one is **a second contributor who has already
used the single-campaign version and come back**. Until then the service is
infrastructure for a user base of zero, and this repository already has enough
code that is not yet earning its keep.
