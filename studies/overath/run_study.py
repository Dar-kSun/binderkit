"""Run the pre-registered v0.3 study. Nothing here chooses what to report.

The endpoint, the bar, the split and the stopping rule are fixed by
`docs/plan-v0.3-overath.md`, committed before this file was written. This module
computes those numbers and writes them out whichever way they come.

Order of operations matters and is deliberate:

1. **The noise floor is measured first**, from the paired difference between
   the two reference scores -- both of which are legitimate one-number rules.
   It is read before the model's result is interpreted, as the plan requires,
   so "is this bigger than noise" cannot be answered after seeing the answer.
2. The models are then fitted and compared against both references.
3. The top-20 overlap is computed whatever the metrics say, because a
   precision gain on an unchanged top twenty has not changed any decision.

Run with `python -m studies.overath.run_study <path-to-final_dataset.csv>`.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from studies.retrospective.stats import average_precision

from . import data, evaluate, features, models

log = logging.getLogger(__name__)

HERE = Path(__file__).parent
K_VALUES = (10, 20, 50)


def _describe_dataset(ds: data.Dataset) -> dict:
    imposed = data.imposed_ratio_campaigns(ds)
    return {
        "n_labelled": len(ds),
        "n_unlabelled_dropped": ds.n_unlabelled,
        "n_binders": int(ds.y.sum()),
        "base_rate": ds.base_rate,
        "n_targets": int(len(np.unique(ds.target))),
        "n_campaigns": int(len(np.unique(ds.campaign))),
        "imposed_1_in_11": {
            "n_campaigns": len(imposed),
            "n_rows": int(imposed["n"].sum()) if len(imposed) else 0,
            "fraction_of_rows": float(imposed["n"].sum() / len(ds)) if len(imposed) else 0.0,
            "campaigns": imposed["group"].tolist(),
        },
    }


def _campaigns_straddling_targets(ds: data.Dataset) -> dict:
    """Campaigns appearing under more than one target, and vice versa.

    This is the diagnostic that justifies the headline split. It is reported
    rather than asserted, because the fact that the two groupings cross is a
    property of the dataset, not a bug to fix.
    """
    df = pd.DataFrame({"campaign": ds.campaign, "target": ds.target})
    per_campaign = df.groupby("campaign")["target"].nunique()
    per_target = df.groupby("target")["campaign"].nunique()
    return {
        "campaigns_spanning_multiple_targets": per_campaign[per_campaign > 1].to_dict(),
        "targets_spanning_multiple_campaigns": per_target[per_target > 1].to_dict(),
    }


def _coverage_report(ds: data.Dataset) -> list[dict]:
    """Proof the two headline descriptors are populated, not merely present."""
    out = []
    for name, tpl in [
        ("interface_dG", data.INTERFACE_DG),
        ("interface_dSASA", data.INTERFACE_DSASA),
        ("dG_SASA_ratio", data.DG_SASA_RATIO),
        ("interface_sc", data.SHAPE_COMPLEMENTARITY),
    ]:
        cov = data.coverage(ds.frame, tpl)
        for _, r in cov.iterrows():
            out.append({"descriptor": name, **r.to_dict()})
    return out


def _single_feature_table(ds: data.Dataset, X: pd.DataFrame) -> pd.DataFrame:
    """Every candidate feature as a standalone ranker, with AP's floor.

    The floor is the base rate, not 0.5, and it is printed next to every AP so
    an AP of 0.11 on a 10.7% base rate is not mistaken for signal. Features
    whose prior result in this repo was negative are marked, so shape
    complementarity is reported again rather than quietly dropped.
    """
    rows = []
    n_screened = 0
    for col in X.columns:
        s = X[col].to_numpy(dtype=float)
        for sign, tag in ((1.0, ""), (-1.0, " (negated)")):
            n_screened += 1
            rows.append(
                {
                    "feature": col + tag,
                    "auroc_within_target": evaluate.auroc_within(ds.y, sign * s, ds.target),
                    "ap_within_target": evaluate.mean_within_target_ap(ds.y, sign * s, ds.target),
                    "ap_pooled": average_precision(ds.y, sign * s),
                    "ap_floor_pooled": ds.base_rate,
                    "prior_negative_in_repo": col in features.PRIOR_NEGATIVE,
                }
            )
    out = pd.DataFrame(rows).sort_values("auroc_within_target", ascending=False)
    out.attrs["n_screened"] = n_screened
    return out.reset_index(drop=True)


def _endpoint_block(ds: data.Dataset, score: np.ndarray, name: str) -> dict:
    """The full endpoint set for one score: primary, then secondary."""
    block = {"name": name, "precision_at_k": {}}
    for k in K_VALUES:
        p = evaluate.precision_at_k(ds.y, score, ds.target, k)
        block["precision_at_k"][str(k)] = {
            "precision": p.precision,
            "expected_binders": p.expected_binders,
            "n_targets": p.n_targets,
            "per_target": p.per_target,
        }
    block["secondary"] = {
        "auroc_within_target": evaluate.auroc_within(ds.y, score, ds.target),
        "ap_within_target": evaluate.mean_within_target_ap(ds.y, score, ds.target),
        "ap_pooled": average_precision(ds.y, score),
        "ap_floor_pooled": ds.base_rate,
    }
    return block


def _paired_vs(ds: data.Dataset, a: np.ndarray, b: np.ndarray, na: str, nb: str) -> dict:
    """Paired differences on the primary endpoint, plus AUROC as secondary."""
    out = {"precision_at_k": {}}
    for k in K_VALUES:
        r = evaluate.paired_difference(
            ds.y, a, b, ds.target,
            name_a=na, name_b=nb,
            stat=lambda y, s, g, _k=k: evaluate.mean_precision_at_k(y, s, g, _k),
        )
        out["precision_at_k"][str(k)] = {
            "stat_a": r.stat_a, "stat_b": r.stat_b, "difference": r.difference,
            "ci_lo": r.ci_lo, "ci_hi": r.ci_hi,
            "sign_consistency": r.sign_consistency,
            "excludes_zero": r.excludes_zero, "n_replicates": r.n_replicates,
        }
    r = evaluate.paired_difference(
        ds.y, a, b, ds.target, name_a=na, name_b=nb, stat=evaluate.auroc_within
    )
    out["auroc_within_target"] = {
        "stat_a": r.stat_a, "stat_b": r.stat_b, "difference": r.difference,
        "ci_lo": r.ci_lo, "ci_hi": r.ci_hi, "excludes_zero": r.excludes_zero,
    }
    return out


def run(csv_path: str | Path) -> dict:
    ds = data.load(csv_path)
    X = features.build(ds.frame)
    refs = features.reference_scores(ds.frame)

    results: dict = {
        "plan": "docs/plan-v0.3-overath.md",
        "dataset": _describe_dataset(ds),
        "split_geometry": _campaigns_straddling_targets(ds),
        "descriptor_coverage": _coverage_report(ds),
        "n_models_tried": len(models.MODEL_NAMES),
    }

    # 1. The noise floor, measured and read before any model result.
    ref_names = list(refs)
    floor = _paired_vs(ds, refs[ref_names[0]], refs[ref_names[1]], *ref_names)
    results["noise_floor_between_reference_scores"] = floor

    # 2. The reference scores themselves.
    results["references"] = {n: _endpoint_block(ds, s, n) for n, s in refs.items()}

    # 3. The models, under both splits.
    results["models"] = {}
    for split_name, fold_groups in (("LOCO", ds.campaign), ("LOTO", ds.target)):
        for model_name in models.MODEL_NAMES:
            # Under LOTO the leakage unit is the fold label itself: LOTO does
            # not guarantee campaign separation (see split_geometry), and the
            # plan reports LOTO as secondary for exactly that reason.
            leak_unit = ds.campaign if split_name == "LOCO" else fold_groups
            oof = models.out_of_fold_scores(
                X, ds.y, fold_groups, leak_unit, model=model_name
            )
            key = f"{model_name}__{split_name}"
            n_scored = int(np.isfinite(oof).sum())
            entry = _endpoint_block(ds, oof, key)
            entry["n_scored"] = n_scored
            entry["n_unscored"] = int(len(ds) - n_scored)
            entry["vs"] = {
                rn: _paired_vs(ds, oof, rs, key, rn) for rn, rs in refs.items()
            }
            entry["overlap"] = {
                rn: evaluate.top_k_overlap(oof, rs, ds.target, ds.y, 20)
                for rn, rs in refs.items()
            }
            results["models"][key] = entry

    # 4. Standalone features, with the screening count for the correction.
    single = _single_feature_table(ds, X)
    results["n_features_screened"] = single.attrs["n_screened"]
    single.to_csv(HERE / "single_feature_results.csv", index=False)

    data.group_summary(ds.y, ds.campaign).to_csv(HERE / "per_campaign.csv", index=False)
    data.group_summary(ds.y, ds.target).to_csv(HERE / "per_target.csv", index=False)
    models.coefficients(X, ds.y).to_csv(HERE / "coefficients_full_fit.csv", index=False)

    (HERE / "results.json").write_text(json.dumps(results, indent=2, default=float))
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if len(sys.argv) < 2:
        sys.exit("usage: python -m studies.overath.run_study <final_dataset.csv>")
    run(sys.argv[1])
    print("wrote", HERE / "results.json")
