"""The two pre-registered models, fitted out-of-fold under a group split.

`docs/plan-v0.3-overath.md` section 5 fixes these: L2-regularised logistic
regression first, gradient boosting second, both reported whether or not they
win. Nothing else is tried, and the count of what was tried is reported.

Everything that learns from data -- imputation, scaling, the fit itself -- is
inside the fold. `data.assert_no_campaign_leakage` runs on **every** fold, not
once at the top, because campaign identity is directly readable from base rate
in this dataset (ten campaigns were subsampled to an exact 1:10 ratio) and a
model that picked up on it would score beautifully and be worthless.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .data import assert_no_campaign_leakage

log = logging.getLogger(__name__)

RNG_SEED = 20261209

#: The models tried, for the selection-correction count the plan requires.
MODEL_NAMES = ("logistic_l2", "gradient_boosting")


def _logistic(seed: int):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        # L2 is the default penalty; C=1.0 is the default strength. Stated
        # rather than tuned, because tuning on this data with no outer split
        # would be the selection effect the plan warns about.
        LogisticRegression(max_iter=5000, random_state=seed),
    )


def _boosting(seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier

    # Handles NaN natively, so no imputer. Shallow and small on purpose: the
    # training fold can be as small as ~1,500 rows with ~90 positives.
    return HistGradientBoostingClassifier(
        max_depth=3,
        max_iter=200,
        learning_rate=0.05,
        min_samples_leaf=20,
        random_state=seed,
    )


BUILDERS = {"logistic_l2": _logistic, "gradient_boosting": _boosting}


def out_of_fold_scores(
    X: pd.DataFrame,
    y: np.ndarray,
    fold_groups: np.ndarray,
    campaign: np.ndarray,
    *,
    model: str = "logistic_l2",
    seed: int = RNG_SEED,
) -> np.ndarray:
    """Out-of-fold probabilities under leave-one-group-out.

    Parameters
    ----------
    fold_groups
        What defines a fold -- campaign for LOCO, target for LOTO.
    campaign
        Always the campaign labels, **regardless of `fold_groups`**, so the
        leakage assertion checks the stricter condition even when folding by
        target. Under LOTO this is expected to raise unless the caller has
        chosen to fold by a label that respects campaigns, which is exactly the
        thing worth discovering rather than assuming.

    Returns
    -------
    numpy.ndarray
        Probability per row, NaN where the fold could not be fitted (a fold
        whose training rows are single-class), so callers mask rather than
        silently receive a default.
    """
    from sklearn.model_selection import LeaveOneGroupOut

    if model not in BUILDERS:
        raise KeyError(f"unknown model {model!r}; have {sorted(BUILDERS)}")

    Xv = X.to_numpy(dtype=float)
    oof = np.full(len(y), np.nan)
    n_skipped = 0

    for train_idx, test_idx in LeaveOneGroupOut().split(Xv, y, fold_groups):
        if len(np.unique(y[train_idx])) < 2:
            n_skipped += 1
            continue
        assert_no_campaign_leakage(campaign, train_idx, test_idx)
        est = BUILDERS[model](seed)
        est.fit(Xv[train_idx], y[train_idx])
        oof[test_idx] = est.predict_proba(Xv[test_idx])[:, 1]

    if n_skipped:
        log.info("%s: %d fold(s) skipped as single-class in training", model, n_skipped)
    return oof


def coefficients(
    X: pd.DataFrame, y: np.ndarray, *, seed: int = RNG_SEED
) -> pd.DataFrame:
    """Standardised logistic coefficients on the full data, for reading only.

    These are **not** a result. They are fitted on everything, so they cannot
    be used to claim a feature predicts anything; they are here to show which
    way the fit leans and whether the interaction term carries any weight at
    all. Every claim in the write-up comes from the out-of-fold numbers.
    """
    est = _logistic(seed)
    est.fit(X.to_numpy(dtype=float), y)
    coefs = est.named_steps["logisticregression"].coef_[0]
    return (
        pd.DataFrame({"feature": list(X.columns), "coefficient": coefs})
        .assign(abs_coefficient=lambda d: d["coefficient"].abs())
        .sort_values("abs_coefficient", ascending=False)
        .reset_index(drop=True)
    )
