"""Turn `results.json` into `docs/overath-comparison.md`.

**The verdict is computed, not chosen.** `verdict()` applies the three
conditions in `docs/plan-v0.3-overath.md` section 6 -- improves on both
reference scores under both splits, paired CI excludes zero, and the margin
clears the measured noise floor -- and returns PASS only if all three hold.
Writing the rule as code, committed with the plan, is what stops the bar from
moving once the numbers are in.

The noise floor is read from the data, not hardcoded: it is the paired
difference between the two reference scores, which are both legitimate
one-number rules, so the gap between them is what "no real improvement" looks
like on this dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
DOC = HERE.parent.parent / "docs" / "overath-comparison.md"

PRIMARY_K = "20"


def _fmt(v, nd=4):
    if v is None:
        return "n/a"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return "n/a" if f != f else f"{f:.{nd}f}"


def _ci(block):
    return f"[{_fmt(block['ci_lo'])}, {_fmt(block['ci_hi'])}]"


def noise_floor(results: dict, k: str = PRIMARY_K) -> float:
    """Half-width of the paired CI between the two reference scores.

    Both are one-number rules a practitioner might legitimately use, so the
    spread between them is the dataset's own answer to "how big is a
    difference that means nothing". Reported before the model's result is
    interpreted, as the plan requires.
    """
    b = results["noise_floor_between_reference_scores"]["precision_at_k"][k]
    return max(abs(float(b["ci_lo"])), abs(float(b["ci_hi"])))


def verdict(results: dict, model_key: str, k: str = PRIMARY_K) -> dict:
    """Apply the pre-registered bar. All three conditions, or it is not a win."""
    floor = noise_floor(results, k)
    entry = results["models"][model_key]
    checks, detail = [], {}
    for ref, block in entry["vs"].items():
        p = block["precision_at_k"][k]
        beats = float(p["difference"]) > 0
        excl = bool(p["excludes_zero"])
        clears = float(p["difference"]) > floor
        detail[ref] = {
            "difference": p["difference"],
            "ci": (p["ci_lo"], p["ci_hi"]),
            "beats": beats,
            "ci_excludes_zero": excl,
            "clears_noise_floor": clears,
        }
        checks.append(beats and excl and clears)
    return {
        "model": model_key,
        "noise_floor": floor,
        "per_reference": detail,
        "passes": bool(checks) and all(checks),
    }


def overall_verdict(results: dict, k: str = PRIMARY_K) -> dict:
    """PASS only if some model clears the bar under **both** splits."""
    per_model = {m: verdict(results, m, k) for m in results["models"]}
    families = {}
    for key, v in per_model.items():
        name, split = key.split("__")
        families.setdefault(name, {})[split] = v["passes"]
    winners = [n for n, s in families.items() if s.get("LOCO") and s.get("LOTO")]
    return {"per_model": per_model, "models_passing_both_splits": winners,
            "passes": bool(winners)}


def _dataset_section(r: dict) -> list[str]:
    d, imp = r["dataset"], r["dataset"]["imposed_1_in_11"]
    L = [
        "## 1. The dataset, and what is wrong with its base rate",
        "",
        f"`final_dataset.csv`, the released Overath et al. 2025 table. "
        f"**{d['n_labelled']} labelled designs** "
        f"({d['n_unlabelled_dropped']} unlabelled rows dropped), "
        f"**{d['n_binders']} binders = {d['base_rate']:.1%}**, "
        f"{d['n_targets']} targets, {d['n_campaigns']} campaigns.",
        "",
        "### The 1:11 construction artifact",
        "",
        f"**{imp['n_campaigns']} of {d['n_campaigns']} campaigns have an exactly "
        f"1:10 binder:non-binder ratio** -- `n = 11 x positives`, zero remainder -- "
        f"covering **{imp['n_rows']} of {d['n_labelled']} rows "
        f"({imp['fraction_of_rows']:.0%})**:",
        "",
    ]
    L += [f"- `{c}`" for c in imp["campaigns"]]
    L += [
        "",
        "A base rate landing on exactly 1/11 across campaigns of size 2123, 132, 99,",
        "99, 77, 66, 33, 33, 22 and 22 is not a measurement. Those campaigns were",
        "subsampled to a fixed ratio by whoever assembled the dataset.",
        "",
        "Three consequences, all of which constrain what this study can claim:",
        "",
        f"1. The pooled {d['base_rate']:.1%} base rate is **partly manufactured**. It is not",
        "   an estimate of any real campaign's hit rate, and it is not comparable to",
        "   binderkit's own 26.8%.",
        "2. **Average precision's floor is the base rate**, so on 71% of these rows the",
        "   AP floor is a curatorial choice. Every AP below is printed with its floor.",
        "3. **Absolute precision@K does not transfer.** Positive density in the pool was",
        "   set by the curators. Only the **paired difference** against a reference",
        "   score on the identical rows is interpretable, because the imposed density",
        "   cancels. That is why the primary endpoint is a difference.",
        "",
    ]
    return L


def _coverage_section(r: dict) -> list[str]:
    L = [
        "## 2. The two descriptors this upgrade was waiting for",
        "",
        "The gating question was whether Rosetta ΔG/ΔSASA and interface shape",
        "complementarity are in the released table or only derivable from structure",
        "dumps. They are in the table, at full coverage, for all five structure",
        "sources. Nothing had to be recomputed from structures.",
        "",
        "| descriptor | source | column | non-null |",
        "|---|---|---|---|",
    ]
    for row in r["descriptor_coverage"]:
        L.append(
            f"| {row['descriptor']} | {row['source']} | `{row['column']}` | "
            f"{int(row['non_null'])} |"
        )
    L.append("")
    return L


def _split_section(r: dict) -> list[str]:
    g = r["split_geometry"]
    L = [
        "## 3. Why the split is campaign, not target",
        "",
        "`source` (campaigns) and `target_id` (targets) **do not nest**, so holding out",
        "a target does not hold out a campaign:",
        "",
        "Campaigns spanning more than one target:",
        "",
    ]
    L += [f"- `{k}` -> {v} targets" for k, v in g["campaigns_spanning_multiple_targets"].items()] or ["- none"]
    L += ["", "Targets spanning more than one campaign:", ""]
    L += [f"- `{k}` -> {v} campaigns" for k, v in g["targets_spanning_multiple_campaigns"].items()] or ["- none"]
    L += [
        "",
        "Combined with the 1:11 artifact -- which makes campaign identity readable",
        "straight off the base rate -- this is why **leave-one-campaign-out is the",
        "headline split** and leave-one-target-out is reported as secondary.",
        "`tests/test_overath_leakage.py` proves the guard fires, including on the",
        "target-folding case above.",
        "",
    ]
    return L


def _reference_section(r: dict) -> list[str]:
    L = [
        "## 4. The bar: the one-number rules, and the noise floor",
        "",
        "| score | P@10 | P@20 | P@50 | AUROC (within) | AP (within) | AP floor |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, blk in r["references"].items():
        pk = blk["precision_at_k"]
        s = blk["secondary"]
        L.append(
            f"| `{name}` | {_fmt(pk['10']['precision'],3)} | "
            f"{_fmt(pk['20']['precision'],3)} | {_fmt(pk['50']['precision'],3)} | "
            f"{_fmt(s['auroc_within_target'],4)} | "
            f"{_fmt(s['ap_within_target'],3)} | {_fmt(s['ap_floor_pooled'],3)} |"
        )
    nf = r["noise_floor_between_reference_scores"]
    L += [
        "",
        "Target counts behind each precision@K: "
        + ", ".join(
            f"K={k}: {int(list(r['references'].values())[0]['precision_at_k'][k]['n_targets'])} targets"
            for k in ("10", "20", "50")
        )
        + ".",
        "",
        "### The noise floor, measured before any model result",
        "",
        "Both reference scores are legitimate one-number rules, so the paired",
        "difference between *them* is what 'no real improvement' looks like here.",
        "",
        "| endpoint | difference | 95% CI | excludes zero |",
        "|---|---|---|---|",
    ]
    for k in ("10", "20", "50"):
        b = nf["precision_at_k"][k]
        L.append(
            f"| precision@{k} | {_fmt(b['difference'])} | {_ci(b)} | "
            f"{'yes' if b['excludes_zero'] else 'no'} |"
        )
    b = nf["auroc_within_target"]
    L.append(
        f"| AUROC (within) | {_fmt(b['difference'])} | {_ci(b)} | "
        f"{'yes' if b['excludes_zero'] else 'no'} |"
    )
    L += [
        "",
        f"**Noise floor on the primary endpoint (precision@{PRIMARY_K}): "
        f"{_fmt(noise_floor(r))}.** A model must beat both references by more than",
        "this, with a CI excluding zero, to count as a win.",
        "",
    ]
    return L


def _model_section(r: dict) -> list[str]:
    L = [
        "## 5. The models",
        "",
        f"{r['n_models_tried']} models were tried, both pre-registered, both reported:",
        "L2-regularised logistic regression and gradient boosting, each under both",
        "splits. No third model was fitted.",
        "",
        "| model | split | n scored | P@10 | P@20 | P@50 | AUROC | AP |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, e in r["models"].items():
        name, split = key.split("__")
        pk, s = e["precision_at_k"], e["secondary"]
        L.append(
            f"| `{name}` | {split} | {e['n_scored']} | "
            f"{_fmt(pk['10']['precision'],3)} | {_fmt(pk['20']['precision'],3)} | "
            f"{_fmt(pk['50']['precision'],3)} | {_fmt(s['auroc_within_target'],4)} | "
            f"{_fmt(s['ap_within_target'],3)} |"
        )
    L += ["", "### Paired differences on the primary endpoint", "",
          "| model | split | vs | ΔP@20 | 95% CI | excl. 0 | clears floor |",
          "|---|---|---|---|---|---|---|"]
    floor = noise_floor(r)
    for key, e in r["models"].items():
        name, split = key.split("__")
        for ref, blk in e["vs"].items():
            p = blk["precision_at_k"][PRIMARY_K]
            L.append(
                f"| `{name}` | {split} | `{ref}` | {_fmt(p['difference'])} | "
                f"{_ci(p)} | {'yes' if p['excludes_zero'] else 'no'} | "
                f"{'yes' if float(p['difference']) > floor else 'no'} |"
            )
    L += ["", "### Top-20 overlap, reported whatever the metrics say", "",
          "How many of the model's top 20 are designs the reference already picked.",
          "An improvement on an unchanged top twenty has not changed any decision.",
          "", "| model | split | vs | mean overlap / 20 | targets |",
          "|---|---|---|---|---|"]
    for key, e in r["models"].items():
        name, split = key.split("__")
        for ref, ov in e["overlap"].items():
            L.append(
                f"| `{name}` | {split} | `{ref}` | {_fmt(ov['mean_overlap'],2)} | "
                f"{ov['n_targets']} |"
            )
    L.append("")
    return L


def _verdict_section(r: dict) -> list[str]:
    v = overall_verdict(r)
    L = ["## 6. The verdict, by the pre-registered rule", "",
         "Computed by `report.verdict()`, which applies the three conditions in",
         "`docs/plan-v0.3-overath.md` section 6. Not chosen after the fact.", ""]
    L.append(f"**{'PASS' if v['passes'] else 'FAIL'}**"
             + (f" -- {', '.join(v['models_passing_both_splits'])} clears the bar under both splits."
                if v["passes"] else
                " -- no model beat both one-number rules by more than the noise floor, "
                "with a CI excluding zero, under both splits."))
    L += ["", "| model | split | passes |", "|---|---|---|"]
    for key, pv in v["per_model"].items():
        name, split = key.split("__")
        L.append(f"| `{name}` | {split} | {'yes' if pv['passes'] else 'no'} |")
    L.append("")
    return L


def _mechanism_section(m: dict) -> list[str]:
    """Why the combination cannot reorder, and what did replicate."""
    w = m["why_it_cannot_reorder"]
    ra = w["rank_agreement_with_ipsae"]
    d = m["interaction_vs_ipsae_ranking"]
    f1 = m["max_f1"]
    tc = m["threshold_convergence"]
    sh = m["shape_complementarity"]
    L = [
        "## 6b. Why it could not reorder -- and what *did* replicate",
        "",
        "### Overath's interaction is close to a monotone rescaling of ipSAE",
        "",
        f"`af3_rosetta_interface_dG_SASA_ratio` is **negative for every design** "
        f"in the release (all-negative: {w['ratio_all_negative']}), and its magnitude "
        f"spans only {w['abs_ratio_min']:.2f} to {w['abs_ratio_max']:.2f} "
        f"(mean {w['abs_ratio_mean']:.2f}, sd {w['abs_ratio_sd']:.2f}).",
        "",
        "Multiplying a non-negative score by a quantity that never changes sign and",
        "varies by well under an order of magnitude is close to a monotone rescaling,",
        "and the plan opens on the theorem that a monotone function of one score",
        "cannot reorder at all. The rank agreement confirms it:",
        "",
        f"- Spearman with `af3_ipSAE_min`, pooled: **{ra['spearman_pooled']:.4f}**",
        f"- Median **within-target** Spearman: **{ra['within_target_median']:.4f}** "
        f"(minimum {ra['within_target_min']:.4f} over {ra['n_targets']} targets)",
        "",
        "Within-target rank agreement is the one that matters: reordering inside a",
        "target is the only thing that changes which twenty get ordered for it.",
        "",
        "### Tested directly, as the spec asks",
        "",
        "| endpoint | interaction | ipSAE alone | difference | 95% CI |",
        "|---|---|---|---|---|",
    ]
    for k in (10, 20, 50):
        b = d[f"precision_at_{k}"]
        L.append(
            f"| precision@{k} | {_fmt(b['interaction'],4)} | {_fmt(b['ipsae'],4)} | "
            f"{_fmt(b['difference'])} | {_ci(b)} |"
        )
    b = d["auroc_within_target"]
    L += [
        f"| AUROC (within) | {_fmt(b['interaction'],4)} | {_fmt(b['ipsae'],4)} | "
        f"{_fmt(b['difference'])} | {_ci(b)} |",
        "",
        f"Top-20 overlap with ipSAE: **{_fmt(d['top_20_overlap']['mean_overlap'],2)}/20** "
        f"over {d['top_20_overlap']['n_targets']} targets. Every ranking difference is",
        "inside the noise floor.",
        "",
        "### But Overath's claim replicates in the terms they made it",
        "",
        "Their endpoint was **max-F1 at a threshold**, not a ranking, and on that",
        "endpoint the interaction does help:",
        "",
        "| score | max-F1 | threshold | precision | recall | n flagged |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("af3_ipSAE_min", "interaction", "dG_SASA_ratio_alone", "interface_sc_alone"):
        e = f1[name]
        L.append(
            f"| `{name}` | {_fmt(e['f1'],4)} | {_fmt(e['threshold'],4)} | "
            f"{_fmt(e['precision'],3)} | {_fmt(e['recall'],3)} | {e['n_flagged']} |"
        )
    oi = m["overath_reported_interaction_threshold"]
    L += [
        "",
        f"**Interaction minus ipSAE on max-F1: {_fmt(f1['interaction_minus_ipsae'])}.** "
        "So the combination is real -- it just acts on the cut, not the order.",
        "",
        f"Overath report a max-F1 threshold of **{oi['threshold']}** on the signed "
        f"product. Applied here it gives F1 {_fmt(oi['f1'],3)} "
        f"(precision {_fmt(oi['precision'],3)}, recall {_fmt(oi['recall'],3)}, "
        f"{oi['n_flagged']} flagged), against a local optimum of "
        f"{_fmt(f1['interaction']['f1'],3)} at {_fmt(f1['interaction']['threshold'],3)}. "
        "Their threshold transfers, but it is not quite the optimum on their own",
        "released table.",
        "",
        "**max-F1 here is fitted on all the data**, so it is an upper bound, not an",
        "out-of-sample number. It is reported only to test Overath's claim in their",
        "own terms. The pre-registered endpoint is precision@K, evaluated out-of-fold.",
        "",
        "### The threshold that converges from three directions",
        "",
        f"- Overath report: **{tc['overath_reported']}**",
        f"- binderkit ships: **{tc['binderkit_shipped']}** (chosen a different way, on "
        "different data)",
        f"- measured here on the released table: **{_fmt(tc['measured_here'],4)}**",
        "",
        f"All three land within **{_fmt(tc['spread'],4)}** of each other. Three independent",
        "routes to the same operating point on `ipSAE_min` is the most positive result",
        "in this study, and it is a *calibration* result, not a ranking one -- which is",
        "where binderkit claimed its contribution was in the first place.",
        "",
        "### Shape complementarity, reported again as required",
        "",
        "The plan required this reported whatever it said, because binderkit's own",
        f"prior attempt made things worse (AP {sh['prior_result_on_binderkit_data']['ap_before']} "
        f"-> {sh['prior_result_on_binderkit_data']['ap_after']}, "
        f"{sh['prior_result_on_binderkit_data']['delta']}) on 1,320 designs.",
        "",
        "| endpoint | ipSAE x sc | ipSAE | difference | 95% CI | excl. 0 |",
        "|---|---|---|---|---|---|",
    ]
    for label, key in (("precision@20", "precision_at_20"), ("AUROC (within)", "auroc_within_target")):
        b = sh[key]
        L.append(
            f"| {label} | {_fmt(b['product'],4)} | {_fmt(b['ipsae'],4)} | "
            f"{_fmt(b['difference'])} | {_ci(b)} | "
            f"{'yes' if b['excludes_zero'] else 'no'} |"
        )
    L += [
        "",
        "**It replicates, and on precision@20 the harm is now distinguishable** "
        "(CI excludes zero) on 3,669 designs rather than 1,320. Multiplying confidence",
        "by shape complementarity makes the top twenty worse. That is twice now, on two",
        "datasets, and it should be treated as a finding rather than an accident.",
        "",
    ]
    return L


def build(results_path: Path | None = None) -> str:
    r = json.loads((results_path or HERE / "results.json").read_text())
    mech_path = HERE / "mechanism.json"
    m = json.loads(mech_path.read_text()) if mech_path.exists() else None
    L = [
        "# Overath comparison -- binderkit v0.3",
        "",
        "Generated by `studies/overath/report.py` from `studies/overath/results.json`.",
        "Pre-registration: [`plan-v0.3-overath.md`](plan-v0.3-overath.md), committed",
        "before any model here was fitted.",
        "",
        "Overath et al. 2025, *Predicting Experimental Success in De Novo Binder",
        "Design: A Meta-Analysis of 3,766 Experimentally Characterised Binders*,",
        "bioRxiv `2025.08.14.670059`.",
        "",
        "**No novelty claim on the ranking question.** Overath asked it first, on more",
        "data. binderkit's claim remains the calibration and the workflow position.",
        "",
    ]
    L += _dataset_section(r)
    L += _coverage_section(r)
    L += _split_section(r)
    L += _reference_section(r)
    L += _model_section(r)
    L += _verdict_section(r)
    if m:
        L += _mechanism_section(m)
    L += [
        "## 7. What was screened, and the correction it needs",
        "",
        f"**{r['n_features_screened']} feature/sign combinations** were scored as",
        f"standalone rankers (`single_feature_results.csv`), and "
        f"**{r['n_models_tried']} models** were fitted. The current binderkit headline",
        "screened 30 metrics with winner stability 0.638 and 8 distinct winners over",
        "2,000 bootstraps; any claim about a *best* feature here carries the same",
        "selection effect and must widen its interval to pay for it. The verdict above",
        "does not depend on a feature search: the model and its features were fixed in",
        "the plan before fitting.",
        "",
    ]
    text = "\n".join(L)
    DOC.write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    build()
    print("wrote", DOC)
