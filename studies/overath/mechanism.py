"""Why the combination does not reorder, and the threshold that does converge.

This module exists because the headline result needs an explanation rather than
just a sign. The multi-feature models lost, and Overath's best interaction --
`ipSAE_min x (interface dG / dSASA)` -- turned out to rank almost identically to
`ipSAE_min` alone. That could be a fluke of this dataset or it could be
mechanical, and the difference matters for whether anyone should try again.

It is mechanical. `*_rosetta_interface_dG_SASA_ratio` is **negative for every
design in the release**, with a narrow spread (|ratio| 1.04 to 4.21, sd 0.45
about a mean of 2.65). Multiplying a non-negative score by a quantity that
never changes sign and varies by well under an order of magnitude is close to a
monotone rescaling, and `docs/plan-v0.3-overath.md` opens on the theorem that a
monotone function of one score cannot reorder at all.

The separate finding here is that Overath's claim **does** replicate in the
terms they made it. Their endpoint was max-F1 at a threshold, not a ranking, and
the interaction does improve max-F1. Both things are true at once, and the
distinction between them is the one binderkit exists to draw: a better cut is
not a better order. "How many should I order" and "which twenty" are different
questions, and this combination answers only the first.

Run with `python -m studies.overath.mechanism <final_dataset.csv>`.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from . import data, evaluate, features

log = logging.getLogger(__name__)

HERE = Path(__file__).parent

#: binderkit's shipped operating point, chosen on its own data by a different
#: route (docs/CALIBRATION_REGISTRY.md).
BINDERKIT_SHIPPED_THRESHOLD = 0.6347

#: The threshold Overath report for AF3 `ipSAE_min`.
OVERATH_REPORTED_THRESHOLD = 0.61

#: The threshold Overath report for the interaction, on the signed product.
OVERATH_REPORTED_INTERACTION_THRESHOLD = -1.5


def max_f1(y: np.ndarray, score: np.ndarray) -> dict:
    """Threshold maximising F1, scanning every distinct value of `score`.

    **Fitted on all the data**, so it is an upper bound and not an
    out-of-sample number. It is reported only to test Overath's stated claim in
    the terms they stated it; the pre-registered endpoint is precision@K, which
    is evaluated out-of-fold.
    """
    s = np.asarray(score, dtype=float)
    ok = np.isfinite(s)
    s, yy = s[ok], np.asarray(y)[ok]
    best = {"f1": 0.0, "threshold": None, "precision": None, "recall": None, "n_flagged": 0}
    for thr in np.unique(np.round(s, 4)):
        pred = s >= thr
        tp = int((pred & (yy == 1)).sum())
        if tp == 0:
            continue
        fp = int((pred & (yy == 0)).sum())
        fn = int((~pred & (yy == 1)).sum())
        prec, rec = tp / (tp + fp), tp / (tp + fn)
        f1 = 2 * prec * rec / (prec + rec)
        if f1 > best["f1"]:
            best = {
                "f1": f1, "threshold": float(thr), "precision": prec,
                "recall": rec, "n_flagged": tp + fp,
            }
    return best


def rank_agreement(a: np.ndarray, b: np.ndarray, groups: np.ndarray) -> dict:
    """Pooled and within-target Spearman between two scores.

    Within-target is the one that matters: reordering *within* a target is the
    only thing that changes which twenty get ordered for that target.
    """
    rho, p = spearmanr(a, b)
    within = []
    for g in np.unique(groups):
        m = groups == g
        if m.sum() > 2:
            r = spearmanr(a[m], b[m]).statistic
            if r == r:
                within.append(float(r))
    return {
        "spearman_pooled": float(rho),
        "spearman_p": float(p),
        "pearson_pooled": float(np.corrcoef(a, b)[0, 1]),
        "within_target_median": float(np.median(within)) if within else float("nan"),
        "within_target_min": float(np.min(within)) if within else float("nan"),
        "n_targets": len(within),
    }


def run(csv_path: str | Path) -> dict:
    ds = data.load(csv_path)
    X = features.build(ds.frame)

    ipsae = X[features.AF3_IPSAE].to_numpy(dtype=float)
    raw_product = X[features.INTERACTION].to_numpy(dtype=float)
    interaction = -raw_product  # the direction in which higher is better
    ratio = X["af3_rosetta_interface_dG_SASA_ratio"].to_numpy(dtype=float)
    sc = X["af3_rosetta_interface_sc"].to_numpy(dtype=float)

    out: dict = {
        "why_it_cannot_reorder": {
            "ratio_all_negative": bool((ratio < 0).all()),
            "abs_ratio_min": float(np.abs(ratio).min()),
            "abs_ratio_max": float(np.abs(ratio).max()),
            "abs_ratio_sd": float(np.abs(ratio).std()),
            "abs_ratio_mean": float(np.abs(ratio).mean()),
            "rank_agreement_with_ipsae": rank_agreement(ipsae, interaction, ds.target),
        }
    }

    # The interaction tested directly against ipSAE, as the spec requires.
    direct = {}
    for k in (10, 20, 50):
        r = evaluate.paired_difference(
            ds.y, interaction, ipsae, ds.target,
            name_a="interaction", name_b=features.AF3_IPSAE,
            stat=lambda y, s, g, _k=k: evaluate.mean_precision_at_k(y, s, g, _k),
        )
        direct[f"precision_at_{k}"] = {
            "interaction": r.stat_a, "ipsae": r.stat_b, "difference": r.difference,
            "ci_lo": r.ci_lo, "ci_hi": r.ci_hi, "excludes_zero": r.excludes_zero,
        }
    r = evaluate.paired_difference(
        ds.y, interaction, ipsae, ds.target,
        name_a="interaction", name_b=features.AF3_IPSAE, stat=evaluate.auroc_within,
    )
    direct["auroc_within_target"] = {
        "interaction": r.stat_a, "ipsae": r.stat_b, "difference": r.difference,
        "ci_lo": r.ci_lo, "ci_hi": r.ci_hi, "excludes_zero": r.excludes_zero,
    }
    direct["top_20_overlap"] = evaluate.top_k_overlap(interaction, ipsae, ds.target, ds.y, 20)
    out["interaction_vs_ipsae_ranking"] = direct

    # Overath's own endpoint, in their terms.
    out["max_f1"] = {
        "af3_ipSAE_min": max_f1(ds.y, ipsae),
        "interaction": max_f1(ds.y, interaction),
        "dG_SASA_ratio_alone": max_f1(ds.y, -ratio),
        "interface_sc_alone": max_f1(ds.y, sc),
    }
    out["max_f1"]["interaction_minus_ipsae"] = (
        out["max_f1"]["interaction"]["f1"] - out["max_f1"]["af3_ipSAE_min"]["f1"]
    )

    # Overath's reported interaction threshold, on the signed product.
    pred = raw_product <= OVERATH_REPORTED_INTERACTION_THRESHOLD
    tp = int((pred & (ds.y == 1)).sum())
    fp = int((pred & (ds.y == 0)).sum())
    fn = int((~pred & (ds.y == 1)).sum())
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    out["overath_reported_interaction_threshold"] = {
        "threshold": OVERATH_REPORTED_INTERACTION_THRESHOLD,
        "f1": 2 * prec * rec / (prec + rec),
        "precision": prec, "recall": rec, "n_flagged": tp + fp,
    }

    # The threshold convergence, which is the one thing that did line up.
    out["threshold_convergence"] = {
        "overath_reported": OVERATH_REPORTED_THRESHOLD,
        "binderkit_shipped": BINDERKIT_SHIPPED_THRESHOLD,
        "measured_here": out["max_f1"]["af3_ipSAE_min"]["threshold"],
        "spread": max(
            OVERATH_REPORTED_THRESHOLD, BINDERKIT_SHIPPED_THRESHOLD,
            out["max_f1"]["af3_ipSAE_min"]["threshold"],
        ) - min(
            OVERATH_REPORTED_THRESHOLD, BINDERKIT_SHIPPED_THRESHOLD,
            out["max_f1"]["af3_ipSAE_min"]["threshold"],
        ),
    }

    # Shape complementarity, reported again whatever it says.
    shape = {}
    r = evaluate.paired_difference(
        ds.y, ipsae * sc, ipsae, ds.target, name_a="ipsae_x_sc", name_b=features.AF3_IPSAE,
        stat=lambda y, s, g: evaluate.mean_precision_at_k(y, s, g, 20),
    )
    shape["precision_at_20"] = {
        "product": r.stat_a, "ipsae": r.stat_b, "difference": r.difference,
        "ci_lo": r.ci_lo, "ci_hi": r.ci_hi, "excludes_zero": r.excludes_zero,
    }
    r = evaluate.paired_difference(
        ds.y, ipsae * sc, ipsae, ds.target, name_a="ipsae_x_sc",
        name_b=features.AF3_IPSAE, stat=evaluate.auroc_within,
    )
    shape["auroc_within_target"] = {
        "product": r.stat_a, "ipsae": r.stat_b, "difference": r.difference,
        "ci_lo": r.ci_lo, "ci_hi": r.ci_hi, "excludes_zero": r.excludes_zero,
    }
    shape["prior_result_on_binderkit_data"] = {
        "ap_before": 0.582, "ap_after": 0.521, "delta": -0.061,
        "note": "replicated here on 3,669 designs rather than 1,320",
    }
    out["shape_complementarity"] = shape

    (HERE / "mechanism.json").write_text(json.dumps(out, indent=2, default=float))
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if len(sys.argv) < 2:
        sys.exit("usage: python -m studies.overath.mechanism <final_dataset.csv>")
    run(sys.argv[1])
    print("wrote", HERE / "mechanism.json")
