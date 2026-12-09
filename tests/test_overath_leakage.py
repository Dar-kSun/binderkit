"""The campaign-leakage guard, and proof that it fires.

`docs/plan-v0.3-overath.md` section 4 requires the assertion to be written
before the model and to have a test that proves it fires. An assertion nobody
has seen fail is indistinguishable from `pass`.

The substantive risk these tests encode: `source` (20 campaigns) and
`target_id` (15 targets) **do not nest** in the Overath release. EGFR appears
in both `Cao et al EGFR` and the `maxall4_EGFR` designs; IL7Ra appears in
`Cao et al IL7Ra` and `IL7Ra Watson et al`. So folding by target can leave a
campaign straddling the split, and ten campaigns were subsampled to an exact
1:10 binder ratio, which makes campaign identity readable from base rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from studies.overath.data import (
    CampaignLeakageError,
    assert_no_campaign_leakage,
    group_summary,
)


def test_clean_split_passes():
    campaign = np.array(["A", "A", "B", "B", "C", "C"])
    assert_no_campaign_leakage(campaign, np.array([0, 1, 2, 3]), np.array([4, 5]))


def test_shared_campaign_raises():
    campaign = np.array(["A", "A", "B", "B"])
    with pytest.raises(CampaignLeakageError):
        assert_no_campaign_leakage(campaign, np.array([0, 1, 2]), np.array([3, 2]))


def test_error_names_the_shared_campaign():
    """A guard that fires without saying why costs an afternoon to diagnose."""
    campaign = np.array(["Cao et al EGFR", "Cao et al EGFR", "Mdm2 Watson et al"])
    with pytest.raises(CampaignLeakageError, match="Cao et al EGFR"):
        assert_no_campaign_leakage(campaign, np.array([0, 2]), np.array([1]))


def test_target_fold_can_leak_a_campaign():
    """The reason the headline split is campaign and not target.

    One campaign spanning two targets: folding by target puts that campaign on
    both sides. This is the real geometry of the Overath table, not a contrived
    case, and it is why `out_of_fold_scores` checks campaigns even when the
    folds are targets.
    """
    campaign = np.array(["Cao et al EGFR"] * 4)
    target = np.array(["EGFR", "EGFR", "EGFR_variant", "EGFR_variant"])
    train = np.flatnonzero(target == "EGFR")
    test = np.flatnonzero(target == "EGFR_variant")
    with pytest.raises(CampaignLeakageError):
        assert_no_campaign_leakage(campaign, train, test)


def test_group_summary_flags_the_1_in_11_artifact():
    """`n == 11 * positives` is the signature of a fixed-ratio subsample."""
    y = np.array([1] + [0] * 10 + [1, 0, 0])
    groups = np.array(["imposed"] * 11 + ["natural"] * 3)
    out = group_summary(y, groups).set_index("group")
    assert bool(out.loc["imposed", "imposed_1_in_11"]) is True
    assert bool(out.loc["natural", "imposed_1_in_11"]) is False
    assert out.loc["imposed", "base_rate"] == pytest.approx(1 / 11)


def test_group_summary_does_not_flag_an_empty_group():
    """0 positives satisfies `0 * 11 == 0` only when n is 0, which cannot occur."""
    y = np.array([0, 0, 0])
    out = group_summary(y, np.array(["z"] * 3))
    assert bool(out.loc[0, "imposed_1_in_11"]) is False


def test_features_require_the_two_headline_descriptors():
    """Missing descriptors must fail loudly, not be silently imputed to zero."""
    from studies.overath.features import build

    frame = pd.DataFrame({"af3_ipSAE_min": [0.5], "A_length": [60]})
    with pytest.raises(KeyError):
        build(frame)
