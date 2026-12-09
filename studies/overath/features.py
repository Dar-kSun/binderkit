"""Feature construction, fixed by `docs/plan-v0.3-overath.md` section 5.

The feature set is small on purpose. Flexflag, in this same portfolio, found
that 29 features and ESM-2 embeddings both lost to a one-number rule, and that
ESM-2 actively hurt on new data (-0.065 [-0.131, -0.002]). Every feature here
is named in the pre-registration, and nothing was added after seeing a result.

The two reference scores -- the things the model has to beat -- are built here
too, so the comparison is between objects constructed by the same code.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .data import IPSAE_PREDICTORS

log = logging.getLogger(__name__)

#: Overath's best single feature, and one of the two reference scores.
AF3_IPSAE = "af3_ipSAE_min"

#: The interaction Overath report as their best, max-F1 at -1.5.
#: ipSAE_min x (interface dG / dSASA).
INTERACTION = "af3_ipsae_x_dG_SASA"

#: Model features, in the pre-registered order.
MODEL_FEATURES = (
    AF3_IPSAE,
    "af3_rosetta_interface_dG_SASA_ratio",
    INTERACTION,
    "af3_rosetta_interface_sc",
    "af3_iptm_avg",
    "af3_pDockQ2_min",
    "af3_LIS",
    "af3_ipae",
    "ipsae_std_across",
    "A_length",
)

#: Features whose prior result in this repo was negative, reported either way.
PRIOR_NEGATIVE = ("af3_rosetta_interface_sc",)


def _zscore(x: pd.Series) -> pd.Series:
    """Standardise, label-free. Constant columns return zeros rather than NaN."""
    sd = x.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.zeros(len(x)), index=x.index)
    return (x - x.mean()) / sd


def consensus_ipsae(frame: pd.DataFrame) -> pd.Series:
    """Mean of the per-predictor `ipSAE_min` z-scores -- the local `ipsae_mean`.

    binderkit's headline is `ipsae_mean`, a consensus over predictors. That
    exact column does not exist in the Overath release, so the pre-registration
    declared this recipe **before** any result was seen: z-score each
    predictor's `ipSAE_min`, then average across `af3`, `boltz1` and `colab`.
    `af2` carries no ipSAE block in the release.

    The z-scoring uses **no labels**, so it leaks nothing. It is a per-column
    affine map, which cannot change the within-predictor ordering; it only puts
    the three predictors on a comparable scale before averaging, which is what
    makes the average a consensus rather than a weighted vote decided by whose
    variance happened to be larger.
    """
    cols = [f"{p}_ipSAE_min" for p in IPSAE_PREDICTORS if f"{p}_ipSAE_min" in frame.columns]
    if not cols:
        raise KeyError("no per-predictor ipSAE_min columns found")
    z = pd.concat([_zscore(frame[c]) for c in cols], axis=1)
    return z.mean(axis=1)


def ipsae_disagreement(frame: pd.DataFrame) -> pd.Series:
    """Standard deviation of `ipSAE_min` across predictors, per design.

    The spec notes this sits at 0.333 pooled in binderkit's own data -- signal
    pointing *backwards*, not absent signal. It is entered as a model feature so
    the fit can use its sign, and it is **not** reported as a standalone ranker.
    """
    cols = [f"{p}_ipSAE_min" for p in IPSAE_PREDICTORS if f"{p}_ipSAE_min" in frame.columns]
    return frame[cols].std(axis=1, ddof=0)


def build(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the model matrix, with the derived columns added.

    The interaction term is formed from the **precomputed** ratio column rather
    than by dividing dG by dSASA, because the release ships
    `*_rosetta_interface_dG_SASA_ratio` directly and recomputing it would risk
    a sign or unit disagreement with Overath's own definition.
    """
    out = frame.copy()
    out[INTERACTION] = out[AF3_IPSAE] * out["af3_rosetta_interface_dG_SASA_ratio"]
    out["ipsae_std_across"] = ipsae_disagreement(out)

    missing = [c for c in MODEL_FEATURES if c not in out.columns]
    if missing:
        raise KeyError(f"model features missing from table: {missing}")
    return out[list(MODEL_FEATURES)]


def reference_scores(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """The one-number rules the model must beat, both of them.

    `consensus_ipsae` stands in for binderkit's `ipsae_mean` headline;
    `af3_ipSAE_min` is Overath's own best single feature. The pre-registration
    requires the model to beat **both**, so neither can be quietly dropped if
    it turns out to be the stronger one.
    """
    return {
        "consensus_ipsae": consensus_ipsae(frame).to_numpy(dtype=float),
        AF3_IPSAE: frame[AF3_IPSAE].to_numpy(dtype=float),
    }
