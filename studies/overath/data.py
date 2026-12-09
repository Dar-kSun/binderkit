"""Loader for the released Overath et al. 2025 table, and the leakage rule.

Overath et al. 2025, *Predicting Experimental Success in De Novo Binder Design:
A Meta-Analysis of 3,766 Experimentally Characterised Binders*, bioRxiv
`2025.08.14.670059`. The released table is one row per design with 312 columns:
confidence and docking metrics from four predictors (AF2 initial guess,
ColabFold, Boltz-1, AF3) plus Rosetta interface descriptors for five structure
sources, and a pass/fail `binder` label.

The file is 82 MB and is **not committed**; `.gitignore` excludes it and
`docs/COMPUTE.md` records where it came from. Every entry point takes a path.

Two things in this module are load-bearing and are the reason it exists
separately from the model:

1. **`assert_no_campaign_leakage` is written before any model and tested.**
   `source` carries 20 campaigns and `target_id` carries 15 targets, and
   **they do not nest**: EGFR appears in both `Cao et al EGFR` and the
   `maxall4_EGFR` designs; IL7Ra appears in `Cao et al IL7Ra` and
   `IL7Ra Watson et al`. So a leave-one-target-out split does *not* imply a
   leave-one-campaign-out split, and campaign identity is directly readable
   from base rate (see 2).

2. **The 1:11 construction artifact is detected, not assumed away.**
   `imposed_ratio_campaigns` finds campaigns whose positive count divides the
   row count exactly 11 ways. Ten of the twenty do, covering 71% of rows. A
   base rate landing on exactly 1/11 ten times is a curatorial choice, so the
   pooled base rate is not an estimate of anything and average precision's
   floor on those campaigns is imposed rather than observed. Callers report it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

#: The label column. Strings "True"/"False" in the released file.
LABEL = "binder"

#: The campaign column, and the mandatory grouping for the headline split.
CAMPAIGN = "source"

#: The target column, used for the per-target endpoint.
TARGET = "target_id"

#: Structure sources carrying a full Rosetta descriptor block.
STRUCTURE_SOURCES = ("input", "af2", "colab", "boltz1", "af3")

#: Predictors carrying an ipSAE block. `af2` has none in the release.
IPSAE_PREDICTORS = ("af3", "boltz1", "colab")

#: The two descriptors this upgrade was waiting for, per structure source.
#: Verified at 3669/3669 non-null for every source but `af2` (3667).
DG_SASA_RATIO = "{src}_rosetta_interface_dG_SASA_ratio"
SHAPE_COMPLEMENTARITY = "{src}_rosetta_interface_sc"
INTERFACE_DG = "{src}_rosetta_interface_dG"
INTERFACE_DSASA = "{src}_rosetta_interface_dSASA"


class CampaignLeakageError(AssertionError):
    """Raised when a fold's training rows share a campaign with its test rows."""


@dataclass(frozen=True)
class Dataset:
    """The loaded table, with the columns the study depends on already checked.

    Attributes
    ----------
    frame
        One row per labelled design. Rows with a missing label are dropped on
        load, and `n_unlabelled` records how many.
    y
        Integer 0/1 label, aligned to `frame`.
    campaign, target
        Group labels, aligned to `frame`.
    n_unlabelled
        Rows dropped for having no label. 7 in the released file.
    """

    frame: pd.DataFrame
    y: np.ndarray
    campaign: np.ndarray
    target: np.ndarray
    n_unlabelled: int

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def base_rate(self) -> float:
        """Pooled positive rate. **Partly manufactured** -- see module docstring."""
        return float(self.y.mean())


def load(path: str | Path) -> Dataset:
    """Load the released table, dropping unlabelled rows.

    The label arrives as the strings "True"/"False". Anything that is neither,
    after stripping, is treated as unlabelled and dropped rather than silently
    coerced to False, which would invent non-binders.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. The Overath table is 82 MB and is not committed; "
            "see docs/COMPUTE.md for where it came from."
        )
    frame = pd.read_csv(path, low_memory=False)

    for col in (LABEL, CAMPAIGN, TARGET):
        if col not in frame.columns:
            raise KeyError(f"required column {col!r} missing from {path}")

    raw = frame[LABEL].astype("string").str.strip()
    keep = raw.isin(["True", "False"])
    n_unlabelled = int((~keep).sum())
    if n_unlabelled:
        log.info("dropping %d rows with no usable label", n_unlabelled)

    frame = frame.loc[keep].reset_index(drop=True)
    y = raw.loc[keep].eq("True").to_numpy().astype(int)

    return Dataset(
        frame=frame,
        y=y,
        campaign=frame[CAMPAIGN].to_numpy(),
        target=frame[TARGET].to_numpy(),
        n_unlabelled=n_unlabelled,
    )


def assert_no_campaign_leakage(
    campaign: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray
) -> None:
    """Fail if any training row shares a campaign with any test row.

    Called on **every** fold of every fit in this study, not once at the top.
    A model that learned "designs from campaign X bind more often" would score
    beautifully and be worthless, and campaign identity is directly readable
    from base rate in this dataset, so this is the assertion that has to hold.

    Raises
    ------
    CampaignLeakageError
        Naming the shared campaigns, so the failure is diagnosable rather than
        just loud.
    """
    shared = set(np.asarray(campaign)[train_idx]) & set(np.asarray(campaign)[test_idx])
    if shared:
        raise CampaignLeakageError(
            f"{len(shared)} campaign(s) in both train and test: {sorted(shared)}"
        )


def group_summary(y: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    """Per-group size, positives and base rate, plus the 1:11 artifact flag.

    `imposed_1_in_11` marks groups where `n == 11 * positives` exactly. That is
    the signature of subsampling to a fixed ratio, and where it is set the base
    rate -- and therefore average precision's floor -- is a curatorial choice
    rather than a measurement.
    """
    out = (
        pd.DataFrame({"group": groups, "y": y})
        .groupby("group")["y"]
        .agg(n="size", positives="sum")
        .reset_index()
    )
    out["base_rate"] = out["positives"] / out["n"]
    out["imposed_1_in_11"] = out["positives"] * 11 == out["n"]
    return out.sort_values("n", ascending=False).reset_index(drop=True)


def imposed_ratio_campaigns(ds: Dataset) -> pd.DataFrame:
    """The campaigns whose base rate is an exact 1:10 binder:non-binder split."""
    summary = group_summary(ds.y, ds.campaign)
    return summary.loc[summary["imposed_1_in_11"]].reset_index(drop=True)


def coverage(frame: pd.DataFrame, template: str, sources=STRUCTURE_SOURCES) -> pd.DataFrame:
    """Non-null counts for a templated column family, one row per source.

    Used to prove the two headline descriptors are actually populated rather
    than merely present in the header, which is the check that decided this
    upgrade could go ahead at all.
    """
    rows = []
    for src in sources:
        col = template.format(src=src)
        rows.append(
            {
                "source": src,
                "column": col,
                "present": col in frame.columns,
                "non_null": int(frame[col].notna().sum()) if col in frame.columns else 0,
            }
        )
    return pd.DataFrame(rows)
