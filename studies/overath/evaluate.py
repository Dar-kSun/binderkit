"""The primary endpoint and its interval.

`docs/plan-v0.3-overath.md` section 3 pre-registers **mean within-target
precision@K, paired against a reference score on the identical rows**, as the
single primary endpoint. AUROC and average precision are secondary and do not
decide success.

Why a *difference* and not an absolute: section 2b of the plan records that ten
of the twenty campaigns were subsampled to an exact 1:10 binder ratio, 71% of
the rows. Positive density in the candidate pool was therefore set by whoever
assembled the dataset, so an absolute precision@20 from this table does not
transfer to a real campaign. On the identical rows, that imposed density
cancels out of the paired difference, which is what makes the difference the
interpretable quantity and the absolute a description of this table only.

Every interval here routes through `studies.retrospective.stats`, so the repo
keeps one definition of "resample whole targets with replacement" to audit.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from studies.retrospective.stats import (
    average_precision,
    grouped_resample,
    mean_within_target_auroc,
)

log = logging.getLogger(__name__)

N_BOOT = 2000
RNG_SEED = 20261209

#: A target contributes to precision@K only with this many scored designs and
#: at least one binder (plan section 4a). precision@20 is undefined below 20
#: designs and meaningless with no positive to find.
MIN_POSITIVES = 1


@dataclass
class PrecisionAtK:
    """Mean within-target precision@K, with the target count that produced it."""

    k: int
    precision: float
    expected_binders: float
    n_targets: int
    per_target: dict = field(default_factory=dict)


def eligible_targets(y: np.ndarray, groups: np.ndarray, k: int) -> list:
    """Targets with at least `k` designs and at least one binder.

    Declared in the plan before any result was seen. On this dataset it
    excludes `IL10Ra` (n=22, 2 binders) and `pMHC_NY1` (n=41, 1 binder) from
    precision@50, and the count of what survives is reported next to every
    number, because precision@50 over four targets is a different claim from
    precision@10 over fourteen.
    """
    out = []
    for g in np.unique(groups):
        m = groups == g
        if m.sum() >= k and y[m].sum() >= MIN_POSITIVES:
            out.append(g)
    return out


def _top_k_idx(s: np.ndarray, k: int) -> np.ndarray:
    """Indices of the top `k` by score, ties broken by position for stability."""
    return np.argsort(-s, kind="mergesort")[:k]


def precision_at_k(y: np.ndarray, s: np.ndarray, groups: np.ndarray, k: int) -> PrecisionAtK:
    """Mean within-target precision@K over eligible targets.

    NaN when no target is eligible, rather than a misleading 0.0.
    """
    vals, per_target = [], {}
    for g in eligible_targets(y, groups, k):
        m = groups == g
        yg, sg = y[m], s[m]
        hits = int(yg[_top_k_idx(sg, k)].sum())
        per_target[str(g)] = {"hits": hits, "precision": hits / k, "n": int(m.sum())}
        vals.append(hits / k)
    if not vals:
        return PrecisionAtK(k, float("nan"), float("nan"), 0, {})
    mean = float(np.mean(vals))
    return PrecisionAtK(k, mean, mean * k, len(vals), per_target)


def mean_precision_at_k(y: np.ndarray, s: np.ndarray, groups: np.ndarray, k: int) -> float:
    """Scalar form, for passing as a `stat` to the bootstrap."""
    return precision_at_k(y, s, groups, k).precision


def mean_within_target_ap(y: np.ndarray, s: np.ndarray, groups: np.ndarray) -> float:
    """Average precision inside each target, averaged. Floor is the base rate."""
    vals = []
    for g in np.unique(groups):
        m = groups == g
        if y[m].sum() == 0 or y[m].sum() == m.sum():
            continue
        v = average_precision(y[m], s[m])
        if v == v:
            vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")


@dataclass
class PairedResult:
    """A paired difference on the primary endpoint, with its interval."""

    name_a: str
    name_b: str
    stat_a: float
    stat_b: float
    difference: float
    ci_lo: float
    ci_hi: float
    sign_consistency: float
    n_replicates: int

    @property
    def excludes_zero(self) -> bool:
        return (self.ci_lo > 0) or (self.ci_hi < 0)


def paired_difference(
    y: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    groups: np.ndarray,
    *,
    name_a: str,
    name_b: str,
    stat,
    n_boot: int = N_BOOT,
    seed: int = RNG_SEED,
) -> PairedResult:
    """CI on `stat(a) - stat(b)`, resampling whole targets once per replicate.

    Both scores are evaluated on the identical resample, so the target draw
    cancels and the interval is on the difference rather than on either score
    alone -- which is much narrower, because both scores rise and fall together
    as easy or hard targets enter the sample.

    Rows where **either** score is NaN are dropped from both, so the comparison
    is always on the same design set. The plan's section 4 requires this: two
    features evaluated on different design sets are not directly comparable.
    """
    valid = ~(np.isnan(score_a) | np.isnan(score_b))
    y, score_a, score_b, groups = y[valid], score_a[valid], score_b[valid], groups[valid]

    point_a = stat(y, score_a, groups)
    point_b = stat(y, score_b, groups)

    diffs = []
    for idx, relabelled in grouped_resample(groups, n_boot=n_boot, seed=seed):
        va = stat(y[idx], score_a[idx], relabelled)
        vb = stat(y[idx], score_b[idx], relabelled)
        if va == va and vb == vb:
            diffs.append(va - vb)

    if not diffs:
        return PairedResult(name_a, name_b, point_a, point_b, *([float("nan")] * 3), 0.0, 0)

    arr = np.asarray(diffs)
    point = point_a - point_b
    lo, hi = np.percentile(arr, [2.5, 97.5])
    sign = float(np.mean(np.sign(arr) == np.sign(point))) if point != 0 else 0.0
    return PairedResult(
        name_a, name_b, point_a, point_b, float(point),
        float(lo), float(hi), sign, len(arr),
    )


def top_k_overlap(
    score_a: np.ndarray, score_b: np.ndarray, groups: np.ndarray, y: np.ndarray, k: int
) -> dict:
    """How many of A's top K are designs B already picked, per target.

    **This number is reported whatever the metrics say.** If the overlap is
    19/20 the model has not changed the decision, and a precision improvement
    on an unchanged top twenty would be an artifact of reordering designs
    nobody was going to order anyway.
    """
    per_target, overlaps = {}, []
    for g in eligible_targets(y, groups, k):
        m = groups == g
        a_top = set(np.flatnonzero(m)[_top_k_idx(score_a[m], k)])
        b_top = set(np.flatnonzero(m)[_top_k_idx(score_b[m], k)])
        n = len(a_top & b_top)
        per_target[str(g)] = n
        overlaps.append(n)
    return {
        "k": k,
        "mean_overlap": float(np.mean(overlaps)) if overlaps else float("nan"),
        "n_targets": len(overlaps),
        "per_target": per_target,
    }


def auroc_within(y: np.ndarray, s: np.ndarray, groups: np.ndarray) -> float:
    """Secondary endpoint, kept so the work stays comparable to Overath's."""
    return mean_within_target_auroc(y, s, groups)
