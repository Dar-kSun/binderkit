"""Spending a fixed well budget (`docs/SPEC_CALIBRATION_LAYER.md` section 2.2).

The brief's instruction is the whole design of this module: *"Implement the
selection rule explicitly, document it, and make it switchable. Do not hide a
policy decision inside a sort."* So every rule is a named function with its
argument written down, the choice of default is justified by a measured replay
rather than by taste, and the command prints which rule it used.

Two facts about this problem, both measured in `studies/calibration/REPORT.md`,
shape every rule here.

**A monotone recalibration cannot reorder anything.** The curve is monotone by
construction, so the top K designs by recalibrated probability are the same
designs as the top K by raw score. Any policy that differs from the naive one
has to differ *inside* a band the curve maps to a single probability, where the
score carries no information the calibration is willing to use.

**Spreading inside that band lost binders on the replay.** The brief
anticipated that spreading the budget across a flat band would be the honest
action. On leave-one-target-out replay of the real outcomes it was not: at
twenty wells per target, `banded` recovered 125 of the 354 measured binders
against 135 for concentrating at the top. That is why `topk` is the default and
`banded` is not, and the report states the difference and its interval rather
than the policy the brief guessed at.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: The budget policies, in the order they are documented.
POLICIES = ("topk", "banded", "spread", "naive", "random")

DEFAULT_POLICY = "topk"


@dataclass
class Selection:
    """Which designs to order, and why those."""

    indices: np.ndarray
    policy: str
    #: One sentence, built from the actual numbers, naming what the rule did.
    rationale: str
    #: Distinct calibrated probability levels the budget landed in.
    n_bands_touched: int
    #: Designs sharing the probability of the last band the budget reached.
    marginal_band_size: int


def _bands(p: np.ndarray) -> list[np.ndarray]:
    """Row indices grouped by calibrated probability, highest band first.

    A band is a *plateau* of the fitted curve: a set of designs the calibration
    assigns the same probability, and therefore cannot order. Rounding to nine
    decimals so float noise in the interpolation does not split a plateau.
    """
    keyed = np.round(np.asarray(p, dtype=float), 9)
    levels = np.unique(keyed[~np.isnan(keyed)])[::-1]
    return [np.flatnonzero(keyed == v) for v in levels]


def _even_spread(idx: np.ndarray, score: np.ndarray, k: int) -> np.ndarray:
    """`k` designs spanning the band's raw-score range, evenly spaced.

    The minimum-assumption tie-break inside a plateau. Taking the band's
    highest raw scores assumes the score still orders designs there, which is
    the assumption the plateau says is unsupported; taking them at random
    throws away the only structure available. Even spacing over the band's own
    score range commits to neither.
    """
    order = idx[np.argsort(-score[idx], kind="mergesort")]
    if k >= len(order):
        return order
    pos = np.round(np.linspace(0, len(order) - 1, k)).astype(int)
    return order[np.unique(pos)]


def select(
    p: np.ndarray,
    score: np.ndarray,
    k: int,
    *,
    policy: str = DEFAULT_POLICY,
    seed: int = 0,
) -> Selection:
    """Choose `k` designs under a named policy.

    Parameters
    ----------
    p
        Recalibrated probability per design. NaN rows are never selected: a
        design whose score is missing has not been shown to be a bad bet, but
        the tool will not spend a well on a number it does not have.
    score
        The raw score, used for ordering inside a band and by `naive`.
    k
        The well budget.
    policy
        One of `POLICIES`:

        ``topk``
            Highest recalibrated probability first, raw score breaking ties.
            Maximises the expected count if the probabilities are right, and is
            the default because the replay supports it.
        ``banded``
            Fill whole probability bands from the top; where the budget runs
            out mid-band, take an even spread of that band's score range
            instead of its top. Same expected count as ``topk`` -- identical
            probabilities are selected -- but a different set of designs.
        ``spread``
            An even spread across *every* band whose probability exceeds the
            mean recalibrated probability over the input, not only the marginal
            one. Lower expected count, maximal decorrelation of failure modes
            (`docs/SPEC.md` section 16.3).
        ``naive``
            Top K by raw score, which is what a user does today. Reported for
            comparison.
        ``random``
            Uniform without replacement, the floor.
    seed
        Seed for ``random``. Recorded so a run is reproducible.

    Returns
    -------
    Selection

    Raises
    ------
    ValueError
        On an unknown policy or a non-positive budget.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; choose from {POLICIES}")
    if k <= 0:
        raise ValueError(f"--n-wells must be positive, got {k}")

    p = np.asarray(p, dtype=float)
    score = np.asarray(score, dtype=float)
    usable = np.flatnonzero(~np.isnan(p))
    k_eff = min(k, len(usable))

    if policy == "random":
        rng = np.random.default_rng(seed)
        chosen = rng.choice(usable, size=k_eff, replace=False)
        return Selection(
            np.sort(chosen),
            policy,
            f"{k_eff} of {len(usable)} scored designs drawn uniformly at random, seed {seed}. "
            "This is the floor any ranking must beat, not a recommendation.",
            len(np.unique(np.round(p[chosen], 9))),
            len(usable),
        )

    if policy == "naive":
        ordered = usable[np.argsort(-score[usable], kind="mergesort")]
        chosen = ordered[:k_eff]
        return Selection(
            np.sort(chosen),
            policy,
            f"top {k_eff} of {len(usable)} by raw score, ignoring the calibration. "
            "Because the calibration is monotone this is the same set as `topk`.",
            len(np.unique(np.round(p[chosen], 9))),
            len(usable),
        )

    bands = _bands(p)

    if policy == "topk":
        ordered = usable[np.lexsort((-score[usable], -p[usable]))]
        chosen = ordered[:k_eff]
        touched = len(np.unique(np.round(p[chosen], 9)))
        marginal = 0
        if len(chosen):
            last = int(chosen[-1])
            for band in bands:
                if last in band:
                    marginal = int(len(np.intersect1d(band, usable)))
                    break
        return Selection(
            np.sort(chosen),
            policy,
            f"top {k_eff} of {len(usable)} by recalibrated probability, spanning {touched} "
            f"probability band(s); the last band reached holds {marginal} designs the "
            "calibration cannot order, and the raw score broke the tie.",
            touched,
            marginal,
        )

    if policy == "banded":
        picked: list[np.ndarray] = []
        left = k_eff
        marginal = 0
        for band in bands:
            band = np.intersect1d(band, usable)
            if left <= 0 or len(band) == 0:
                continue
            if len(band) <= left:
                picked.append(band)
                left -= len(band)
            else:
                picked.append(_even_spread(band, score, left))
                marginal = len(band)
                left = 0
        chosen = np.concatenate(picked) if picked else np.array([], dtype=int)
        touched = len(np.unique(np.round(p[chosen], 9))) if len(chosen) else 0
        return Selection(
            np.sort(chosen),
            policy,
            f"{len(chosen)} designs: whole probability bands from the top, then an even "
            f"spread across the {marginal}-design band the budget ran out in rather than "
            "its highest-scoring corner. The expected count is identical to `topk` because "
            "the same probabilities are selected; only the designs differ.",
            touched,
            marginal,
        )

    # policy == "spread"
    usable_bands = [np.intersect1d(b, usable) for b in bands]
    usable_bands = [b for b in usable_bands if len(b)]
    mean_p = float(np.nanmean(p[usable]))
    above = [b for b in usable_bands if float(np.nanmean(p[b])) > mean_p]
    if not above:
        above = usable_bands[:1]

    picked: list[np.ndarray] = []
    taken: set[int] = set()
    left = k_eff
    per = max(1, k_eff // len(above))
    for band in above:
        take = min(per, left, len(band))
        if take <= 0:
            break
        got = _even_spread(band, score, take)
        picked.append(got)
        taken.update(got.tolist())
        left -= len(got)

    # The budget is always spent in full: a rule that quietly returns eleven
    # wells when asked for twenty is a rule nobody can check. Any remainder
    # fills from the remaining bands in descending probability, which is the
    # same thing `topk` would have done with those wells.
    if left > 0:
        for band in usable_bands:
            rest = np.array([i for i in band if i not in taken], dtype=int)
            if not len(rest) or left <= 0:
                continue
            got = _even_spread(rest, score, min(left, len(rest)))
            picked.append(got)
            taken.update(got.tolist())
            left -= len(got)

    chosen = np.concatenate(picked) if picked else np.array([], dtype=int)
    return Selection(
        np.sort(chosen),
        "spread",
        f"{len(chosen)} designs spread evenly across {len(above)} probability band(s) above "
        f"the mean recalibrated probability of {mean_p:.3f}, about {per} per band"
        + (
            f", with {k_eff - sum(min(per, len(b)) for b in above)} well(s) topped up from "
            "the bands below"
            if left == 0 and sum(min(per, len(b)) for b in above) < k_eff
            else ""
        )
        + ". Deliberately lower expected count in exchange for decorrelated failure modes; "
        "see docs/SPEC.md section 16.3.",
        len(np.unique(np.round(p[chosen], 9))) if len(chosen) else 0,
        int(np.median([len(b) for b in above])),
    )


# --------------------------------------------------------------------------
# What the budget is expected to return
# --------------------------------------------------------------------------


@dataclass
class Expectation:
    """Expected true binders in a selection, with an interval that was checked.

    The interval is validated by replay on held-out targets, and the coverage
    it achieved is reported in `studies/calibration/REPORT.md`. It is wide. The
    width is the finding, not a defect in the arithmetic: a new target's own
    base rate is the dominant unknown and 15 measured targets do not pin it
    down.
    """

    #: The headline expectation: `point_raw` scaled by `replay_factor`.
    point: float
    lo: float
    hi: float
    n_selected: int
    policy: str
    #: Whether a base rate was supplied, which is what sets the width.
    base_rate_supplied: bool
    #: The unscaled sum of the recalibrated probabilities.
    point_raw: float = float("nan")
    #: Median realised-over-expected ratio from the held-out replay. Above 1
    #: because the sum of probabilities under-counted on every budget tested.
    replay_factor: float = float("nan")


def expected_binders(
    p_selected: np.ndarray,
    *,
    count_ratios: list[float],
    policy: str,
    base_rate_supplied: bool,
    n_boot: int = 2000,
    seed: int = 0,
) -> Expectation:
    """Expected count and its interval for a chosen set of designs.

    The sum of the recalibrated probabilities is the expected count if they are
    right. Measured by replay, they are not: summed over the fifteen held-out
    targets it came to 104 against 135 binders actually found at twenty wells,
    an under-count of about a quarter, in the same direction at every budget
    tested. The top K designs for one target sit at the very top of the score
    range, where the curve is pulled down both by shrinkage and by averaging
    over targets whose top bands differ.

    So the headline point estimate is **scaled by the median replay ratio**,
    `point_raw * replay_factor`, and the unscaled sum is kept beside it. This
    is a measured bias correction and it is named rather than folded in
    silently; `studies/calibration/REPORT.md` reports both and the error of
    each.

    The interval carries the two things that make a point estimate wrong, in
    the order they matter. First, **a per-target multiplicative error**: during
    fitting, the expected count was compared with the realised count on each
    held-out target in turn, and those ratios are stored in the artefact. A
    replicate draws one of them, which is the same thing as asking "what if
    your target behaves like one of the fifteen we measured". Second,
    **binomial noise** on the K wells themselves. Both are resampled per
    replicate and the interval is the 2.5th to 97.5th percentile.

    An interval built only from the curve's own bootstrap under-covered on
    replay: it reached 11 of 15 held-out targets at a nominal 95%, because the
    curve's *shape* varies by target more than resampling targets admits. The
    ratio draw is what fixes that, and the fixed version covered 15 of 15 at
    twenty wells.

    Parameters
    ----------
    p_selected
        Recalibrated probabilities of the selected designs.
    count_ratios
        Realised-over-expected ratios from the held-out replay, one per
        measured target, for this budget.
    policy
        Recorded on the result so the number cannot be quoted for the wrong
        rule.
    base_rate_supplied
        Recorded, because the width means something different either way.
    n_boot
        Replicates.
    seed
        Seed.

    Returns
    -------
    Expectation
    """
    p = np.asarray(p_selected, dtype=float)
    p = p[~np.isnan(p)]
    raw = float(p.sum())
    if len(p) == 0 or not count_ratios:
        return Expectation(
            raw,
            float("nan"),
            float("nan"),
            len(p),
            policy,
            base_rate_supplied,
            point_raw=raw,
            replay_factor=float("nan"),
        )

    rng = np.random.default_rng(seed)
    ratios = np.asarray(count_ratios, dtype=float)
    factor = float(np.median(ratios))
    draws = np.empty(n_boot, dtype=int)
    for b in range(n_boot):
        q = np.clip(p * rng.choice(ratios), 0.0, 1.0)
        draws[b] = int(rng.binomial(1, q).sum())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return Expectation(
        min(raw * factor, float(len(p))),
        float(lo),
        float(hi),
        len(p),
        policy,
        base_rate_supplied,
        point_raw=raw,
        replay_factor=factor,
    )


def random_floor(p_all: np.ndarray, k: int) -> float:
    """Expected binders from spending the budget at random.

    The mean probability times the budget. Printed as the floor beneath every
    policy, because an enrichment is only meaningful against one.
    """
    p = np.asarray(p_all, dtype=float)
    p = p[~np.isnan(p)]
    if len(p) == 0:
        return float("nan")
    return float(np.mean(p) * min(k, len(p)))
