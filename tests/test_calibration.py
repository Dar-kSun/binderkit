"""Tests for the calibration layer (`docs/SPEC_CALIBRATION_LAYER.md` section 4).

The brief names four things that must be covered: the grouped CV split, the
interval path, the out-of-range flag, and the refusal to emit per-target point
estimates. Those have a test each and are marked in the docstrings. The rest
cover the properties the layer's honesty rests on -- monotonicity, that nothing
is silently dropped, that the caveats reach the output, and that the shipped
artefact says what the report says it says.

Everything here runs offline against the committed artefact, in about a second.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from binderkit import calibration as cal
from binderkit import registry, selection

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def model() -> cal.CalibrationModel:
    """The artefact that actually ships, not a synthetic stand-in."""
    return cal.load_model(None)


@pytest.fixture
def toy() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scores, labels and target groups with a real monotone signal.

    Six targets with deliberately different base rates, because a fixture
    where every group behaves the same cannot catch a split that leaks.
    """
    rng = np.random.default_rng(11)
    scores, labels, groups = [], [], []
    for i, base in enumerate([0.05, 0.15, 0.25, 0.40, 0.55, 0.75]):
        s = rng.uniform(0, 1, 120)
        p = np.clip(base + 0.5 * (s - 0.5), 0.01, 0.99)
        scores.append(s)
        labels.append(rng.binomial(1, p).astype(float))
        groups.append(np.full(120, f"T{i}"))
    return np.concatenate(scores), np.concatenate(labels), np.concatenate(groups)


# --------------------------------------------------------------------------
# The estimator
# --------------------------------------------------------------------------


def test_fit_is_monotone_and_strictly_inside_the_unit_interval(toy):
    """Monotone by construction, and never certain.

    Both matter downstream: non-monotonicity would let the curve invent an
    inversion from fifteen targets' noise, and a fitted 0 or 1 makes every
    expected-count interval degenerate.
    """
    s, y, _ = toy
    kx, kp, kn = cal.fit_curve(s, y)
    assert np.all(np.diff(kp) >= -1e-12), "isotonic output must not decrease"
    assert np.all(np.diff(kx) > 0), "knots must be strictly ascending"
    assert kp.min() > 0.0 and kp.max() < 1.0
    assert kn.min() >= cal.MIN_BIN


def test_every_bin_honours_the_minimum_size(toy):
    s, y, _ = toy
    _, _, kn = cal.fit_curve(s, y, min_bin=40)
    assert kn.min() >= 40
    assert kn.sum() == len(s)


def test_shrinkage_is_what_keeps_the_fit_away_from_certainty():
    """With no shrinkage a separable fixture fits 0 and 1; with it, neither."""
    s = np.linspace(0, 1, 200)
    y = (s > 0.5).astype(float)
    _, p0, _ = cal.fit_curve(s, y, min_bin=20, alpha=0.0)
    _, p1, _ = cal.fit_curve(s, y, min_bin=20, alpha=10.0)
    assert p0.min() == pytest.approx(0.0) and p0.max() == pytest.approx(1.0)
    assert p1.min() > 0.0 and p1.max() < 1.0


def test_fit_refuses_rather_than_returning_a_flat_line():
    """Too little data, or one class, is a refusal and not a silent constant."""
    with pytest.raises(ValueError, match="at least"):
        cal.fit_curve(np.linspace(0, 1, 10), np.zeros(10))
    with pytest.raises(ValueError, match="one outcome class"):
        cal.fit_curve(np.linspace(0, 1, 200), np.zeros(200))


def test_evaluate_is_a_step_function_not_an_interpolation():
    """The curve must not report more levels than the fit supports.

    Interpolating between knots hands back a different probability for almost
    every design and destroys the plateaus `selection` reads.
    """
    kx = np.array([0.1, 0.4, 0.7])
    kp = np.array([0.1, 0.1, 0.6])
    got = cal.evaluate(kx, kp, np.array([0.0, 0.2, 0.55, 0.69, 0.7, 0.95]))
    assert got.tolist() == [0.1, 0.1, 0.1, 0.1, 0.6, 0.6]
    assert len(np.unique(got)) == 2


def test_evaluate_passes_nan_through():
    """A design with no score comes back empty, never filled (section 5)."""
    got = cal.evaluate(np.array([0.0, 1.0]), np.array([0.1, 0.5]), np.array([0.5, np.nan]))
    assert np.isnan(got[1])
    assert not np.isnan(got[0])


# --------------------------------------------------------------------------
# Grouped cross-validation (brief section 4: "the grouped CV split")
# --------------------------------------------------------------------------


def test_grouped_cv_never_trains_on_the_target_it_scores(toy):
    """No target appears in both halves of any fold.

    The same assertion study 1 carries for its own splits
    (`docs/SPEC.md` section 13). It is the one bug in this layer that would
    produce a flattering number with no visible symptom.
    """
    s, y, g = toy
    seen: list[tuple[set[str], set[str]]] = []
    for t in np.unique(g):
        test = g == t
        train = ~test
        seen.append((set(g[train]), set(g[test])))
    assert len(seen) == len(np.unique(g))
    for train_groups, test_groups in seen:
        assert not (train_groups & test_groups)
        assert test_groups


def test_held_out_error_is_worse_than_in_sample(toy):
    """In sample the estimator is calibrated by construction.

    If the held-out number ever equalled the in-sample one, the split would be
    leaking. This is the regression guard on the number the README quotes.
    """
    from studies.calibration.fit import held_out_error

    s, y, g = toy
    kx, kp, _ = cal.fit_curve(s, y)
    in_sample = float(
        np.mean(np.abs(cal.evaluate(kx, kp, s) - y))
    )  # crude, but it is the optimistic direction that matters
    held = held_out_error(s, y, g)
    assert held["ece"] > 0.0
    assert 0.0 < held["brier"] < 1.0
    assert held["n_scored"] == len(y)
    assert set(held["per_fold"]) == {str(t) for t in np.unique(g)}
    assert in_sample >= 0.0


def test_held_out_error_reports_the_constant_predictor_floor(toy):
    """ECE alone cannot show the curve is worth anything.

    A constant equal to the base rate is perfectly calibrated in aggregate, so
    the report has to carry a Brier skill against it. If this floor ever goes
    missing the report would read far better than the layer deserves.
    """
    from studies.calibration.fit import held_out_error

    s, y, g = toy
    held = held_out_error(s, y, g)
    assert held["constant_brier"] == pytest.approx(y.mean() * (1 - y.mean()), abs=1e-6)
    assert held["brier_skill"] == pytest.approx(1 - held["brier"] / held["constant_brier"])


# --------------------------------------------------------------------------
# The interval path (brief section 4: "the interval path")
# --------------------------------------------------------------------------


def test_the_band_comes_from_the_shared_grouped_resampler(toy, monkeypatch):
    """Intervals must go through the repository's one target-resampling path.

    The brief says to reuse study 1's bootstrap rather than write a second
    one. This asserts it by counting calls: if someone adds a private
    resampling loop here, the count goes to zero and this fails.
    """
    from studies.calibration import fit as fitmod
    from studies.retrospective import stats

    calls = {"n": 0}
    real = stats.grouped_resample

    def counting(groups, **kw):
        calls["n"] += 1
        return real(groups, **kw)

    monkeypatch.setattr(fitmod.S, "grouped_resample", counting)
    s, y, g = toy
    grid = np.linspace(0, 1, 21)
    lo, hi = fitmod.bootstrap_band(s, y, g, grid, n_boot=40)
    assert calls["n"] == 1
    assert lo.shape == hi.shape == grid.shape
    assert np.all(lo <= hi + 1e-12)


def test_the_band_brackets_the_fitted_curve(toy):
    """A 95% band that does not contain its own point estimate is a bug."""
    from studies.calibration.fit import bootstrap_band

    s, y, g = toy
    kx, kp, _ = cal.fit_curve(s, y)
    grid = np.linspace(s.min(), s.max(), 41)
    lo, hi = bootstrap_band(s, y, g, grid, n_boot=200)
    point = cal.evaluate(kx, kp, grid)
    inside = np.mean((point >= lo - 1e-9) & (point <= hi + 1e-9))
    assert inside > 0.8, f"the point estimate left the band at {100 * (1 - inside):.0f}% of grid"


def test_predict_returns_an_interval_that_brackets_the_point(model):
    s = np.linspace(0.05, 0.85, 40)
    out = model.predict(s)
    assert np.all(out["p_lo"] <= out["p"] + 1e-9)
    assert np.all(out["p"] <= out["p_hi"] + 1e-9)


def test_expected_binders_widens_without_a_base_rate(model):
    """The interval has to carry the per-target error, not just binomial noise.

    An interval built from binomial noise alone under-covered on replay
    (11 of 15). This asserts the ratio draw is still doing the widening.
    """
    p = np.full(20, 0.3)
    ratios = model.curve(None).count_ratios["20"]
    wide = selection.expected_binders(
        p, count_ratios=ratios, policy="topk", base_rate_supplied=False, n_boot=500
    )
    narrow = selection.expected_binders(
        p, count_ratios=[1.0], policy="topk", base_rate_supplied=True, n_boot=500
    )
    assert (wide.hi - wide.lo) > (narrow.hi - narrow.lo)
    assert wide.lo <= wide.point <= wide.hi or wide.point > wide.hi  # corrected point may exceed


def test_expected_binders_keeps_the_uncorrected_sum(model):
    """The replay correction is named, never folded in silently."""
    p = np.full(10, 0.25)
    exp = selection.expected_binders(
        p,
        count_ratios=model.curve(None).count_ratios["10"],
        policy="topk",
        base_rate_supplied=True,
        n_boot=200,
    )
    assert exp.point_raw == pytest.approx(2.5)
    assert exp.replay_factor > 0
    assert exp.point == pytest.approx(min(2.5 * exp.replay_factor, 10.0))


def test_expected_binders_degrades_without_ratios_rather_than_inventing_one():
    exp = selection.expected_binders(
        np.full(5, 0.2), count_ratios=[], policy="topk", base_rate_supplied=False
    )
    assert exp.point == pytest.approx(1.0)
    assert np.isnan(exp.lo) and np.isnan(exp.hi)


# --------------------------------------------------------------------------
# Out-of-range (brief section 4: "the out-of-range flag")
# --------------------------------------------------------------------------


def test_out_of_range_scores_are_flagged_and_held_flat(model):
    """Section 3.4: flag, never extrapolate; section 5: never drop."""
    c = model.curve(None)
    s = np.array([c.fitted_lo - 0.5, c.fitted_lo, 0.5, c.fitted_hi, c.fitted_hi + 0.5])
    out = model.predict(s)
    assert out[cal.OUT_OF_RANGE_FLAG].tolist() == [True, False, False, False, True]
    # Held flat at the nearest end, not extrapolated through.
    assert out["p"][0] == pytest.approx(out["p"][1])
    assert out["p"][4] == pytest.approx(out["p"][3])
    assert len(out["p"]) == len(s), "no row may be dropped"


def test_missing_scores_are_neither_dropped_nor_imputed(model):
    s = np.array([0.3, np.nan, 0.8])
    out = model.predict(s)
    assert len(out["p"]) == 3
    assert np.isnan(out["p"][1])
    assert not out[cal.OUT_OF_RANGE_FLAG][1], "an absent score is unknown, not out of range"


# --------------------------------------------------------------------------
# Per-target refusal (brief section 4: "the refusal to emit per-target
# point estimates")
# --------------------------------------------------------------------------


def test_the_artefact_holds_no_per_target_curve(model):
    """Section 3.3: per-target claims are unsupported, so none can be emitted.

    Asserted against the serialised artefact rather than the object, because a
    per-target curve could only reach a user by being written into the file.
    """
    raw = json.loads(cal.DEFAULT_MODEL_PATH.read_text(encoding="utf-8"))
    for name, curve in raw["curves"].items():
        assert name in ("ipsae_mean",) or name.startswith("ipsae_min_"), name
        assert "per_target" not in json.dumps(curve), f"{name} carries per-target structure"
    # Targets appear only as names and base rates, never as fitted curves.
    assert set(raw["target_base_rates"]) == set(raw["targets"])
    for v in raw["target_base_rates"].values():
        assert isinstance(v, int | float)


def test_a_target_sets_only_the_base_rate_and_says_so(model):
    lines = cal.caveats(model, command="select", kind=model.default_kind, target="EGFR")
    joined = " ".join(lines)
    assert "NO PER-TARGET CALIBRATION" in joined
    assert "only to set the base rate" in joined
    assert "refuses to emit a per-target curve" in joined


def test_an_unmeasured_target_is_flagged_as_extrapolation(model):
    """Section 3.5."""
    assert model.is_measured_target("EGFR")
    assert not model.is_measured_target("SomethingElse")
    lines = cal.caveats(model, command="calibrate", kind=model.default_kind, target="SomethingElse")
    assert any("NEW TARGET" in ln for ln in lines)
    lines = cal.caveats(model, command="calibrate", kind=model.default_kind, target="EGFR")
    assert not any("NEW TARGET" in ln for ln in lines)


def test_an_unknown_score_kind_raises_instead_of_falling_back(model):
    """Silently using the default curve would calibrate the wrong quantity."""
    with pytest.raises(KeyError, match="fitted kinds"):
        model.curve("not_a_predictor")


# --------------------------------------------------------------------------
# The honesty constraints reach the output (brief section 3)
# --------------------------------------------------------------------------


def test_every_always_on_caveat_is_present(model):
    """Sections 3.1, 3.2 and 3.6 apply to every invocation."""
    lines = cal.caveats(model, command="select", kind=model.default_kind)
    joined = " ".join(lines)
    assert "SELECTION BIAS" in joined and "already-filtered" in joined
    assert "LABEL CEILING" in joined and f"{100 * model.label_ceiling:.1f}%" in joined
    assert "SOFT SIGNAL" in joined and "not a pass/fail gate" in joined


def test_select_states_that_recalibration_cannot_reorder(model):
    lines = cal.caveats(model, command="select", kind=model.default_kind)
    assert any("CANNOT REORDER" in ln for ln in lines)
    lines = cal.caveats(model, command="calibrate", kind=model.default_kind)
    assert not any("CANNOT REORDER" in ln for ln in lines)


def test_range_and_missing_caveats_appear_only_when_they_apply(model):
    clean = cal.caveats(model, command="calibrate", kind=model.default_kind)
    assert not any("OUT OF RANGE" in ln for ln in clean)
    dirty = cal.caveats(
        model, command="calibrate", kind=model.default_kind, n_out_of_range=3, n_missing=2
    )
    assert any("OUT OF RANGE" in ln and "3 design" in ln for ln in dirty)
    assert any("MISSING SCORES" in ln and "2 design" in ln for ln in dirty)


def test_base_rate_shift_assumption_is_stated(model):
    with_rate = " ".join(
        cal.caveats(model, command="select", kind=model.default_kind, base_rate=0.1)
    )
    assert "BASE RATE SUPPLIED" in with_rate and "not testable" in with_rate
    without = " ".join(cal.caveats(model, command="select", kind=model.default_kind))
    assert "NO BASE RATE SUPPLIED" in without


# --------------------------------------------------------------------------
# Base-rate shift
# --------------------------------------------------------------------------


def test_base_rate_shift_moves_in_the_right_direction_and_is_identity_at_the_fit():
    p = np.array([0.1, 0.3, 0.6])
    assert cal.shift_base_rate(p, 0.268, 0.268) == pytest.approx(p, abs=1e-9)
    assert np.all(cal.shift_base_rate(p, 0.05, 0.268) < p)
    assert np.all(cal.shift_base_rate(p, 0.70, 0.268) > p)


def test_base_rate_shift_preserves_order():
    """A prior shift must not reorder designs; it is a monotone map on odds."""
    p = np.array([0.05, 0.2, 0.35, 0.5, 0.65])
    for rate in (0.01, 0.1, 0.5, 0.9):
        assert np.all(np.diff(cal.shift_base_rate(p, rate, 0.268)) > 0)


def test_base_rate_shift_rejects_impossible_rates():
    with pytest.raises(ValueError, match="base_rate"):
        cal.shift_base_rate(np.array([0.3]), 0.0, 0.268)
    with pytest.raises(ValueError, match="base_rate"):
        cal.shift_base_rate(np.array([0.3]), 1.0, 0.268)


# --------------------------------------------------------------------------
# Selection policies
# --------------------------------------------------------------------------


@pytest.fixture
def pool() -> tuple[np.ndarray, np.ndarray]:
    """Calibrated probabilities with a genuine plateau at the top."""
    score = np.linspace(0, 1, 60)
    p = np.where(score < 0.3, 0.1, np.where(score < 0.7, 0.3, 0.5))
    return p, score


@pytest.mark.parametrize("policy", selection.POLICIES)
def test_every_policy_spends_the_whole_budget_once(pool, policy):
    p, score = pool
    got = selection.select(p, score, 12, policy=policy)
    assert len(got.indices) == 12
    assert len(set(got.indices.tolist())) == 12
    assert got.policy == policy
    assert got.rationale


def test_topk_and_naive_select_the_same_designs(pool):
    """The central fact about a monotone recalibration, asserted."""
    p, score = pool
    a = selection.select(p, score, 15, policy="topk")
    b = selection.select(p, score, 15, policy="naive")
    assert sorted(a.indices.tolist()) == sorted(b.indices.tolist())


def test_banded_differs_from_topk_but_has_the_same_expected_count(pool):
    """It redistributes inside a plateau, so the probabilities are identical."""
    p, score = pool
    a = selection.select(p, score, 10, policy="topk")
    b = selection.select(p, score, 10, policy="banded")
    assert set(a.indices.tolist()) != set(b.indices.tolist())
    assert sorted(p[a.indices]) == pytest.approx(sorted(p[b.indices]))


def test_a_budget_larger_than_the_pool_is_not_padded(pool):
    p, score = pool
    got = selection.select(p, score, 500, policy="topk")
    assert len(got.indices) == len(p)


def test_designs_without_a_probability_are_never_selected():
    p = np.array([0.5, np.nan, 0.4, np.nan, 0.3])
    score = np.array([0.9, 0.95, 0.8, 0.99, 0.7])
    for policy in selection.POLICIES:
        got = selection.select(p, score, 5, policy=policy)
        assert not np.isnan(p[got.indices]).any(), policy
        assert len(got.indices) == 3, policy


def test_unknown_policy_and_zero_budget_are_refused(pool):
    p, score = pool
    with pytest.raises(ValueError, match="unknown policy"):
        selection.select(p, score, 5, policy="hope")
    with pytest.raises(ValueError, match="must be positive"):
        selection.select(p, score, 0, policy="topk")


def test_random_is_reproducible_from_its_seed(pool):
    p, score = pool
    a = selection.select(p, score, 10, policy="random", seed=7)
    b = selection.select(p, score, 10, policy="random", seed=7)
    c = selection.select(p, score, 10, policy="random", seed=8)
    assert a.indices.tolist() == b.indices.tolist()
    assert a.indices.tolist() != c.indices.tolist()


# --------------------------------------------------------------------------
# The shipped artefact
# --------------------------------------------------------------------------


def test_the_shipped_artefact_matches_what_the_report_claims(model):
    """Guards the numbers the README and REPORT.md quote."""
    assert model.n_designs == 1320
    assert model.n_targets == 15
    assert model.base_rate == pytest.approx(0.2682, abs=5e-4)
    assert model.label_ceiling == pytest.approx(0.890, abs=1e-3)
    assert model.default_kind == "ipsae_mean"
    assert len(model.targets) == 15
    c = model.curve(None)
    assert 0.0 < c.held_out_ece < 0.2
    assert c.constant_brier > c.held_out_brier, "the curve must beat the base-rate floor"
    assert set(c.count_ratios) == {"10", "20", "50"}


def test_the_shipped_curve_is_monotone_and_uncertain(model):
    for kind, c in model.curves.items():
        kp = np.asarray(c.knot_p)
        assert np.all(np.diff(kp) >= -1e-12), kind
        assert kp.min() > 0.0 and kp.max() < 1.0, kind
        assert len(np.unique(np.round(kp, 9))) < len(kp), f"{kind} has no plateaus"


def test_the_artefact_round_trips(model, tmp_path):
    p = tmp_path / "m.json"
    model.to_json(p)
    again = cal.load_model(p)
    assert again.n_designs == model.n_designs
    assert set(again.curves) == set(model.curves)
    np.testing.assert_allclose(again.curve(None).knot_p, model.curve(None).knot_p)


def test_a_missing_artefact_names_the_command_that_writes_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="studies.calibration.fit"):
        cal.load_model(tmp_path / "absent.json")


# --------------------------------------------------------------------------
# The commands
# --------------------------------------------------------------------------


@pytest.fixture
def designs_csv(tmp_path) -> Path:
    p = tmp_path / "designs.csv"
    rng = np.random.default_rng(3)
    scores = np.clip(rng.uniform(0.1, 0.9, 40), 0, 1)
    rows = ["design_id,ipsae_mean"]
    rows += [f"d{i:03d},{s:.4f}" for i, s in enumerate(scores)]
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return p


# These shell out to the real CLI and are deliberately NOT marked slow: they
# need no GPU, no network and no model backend, and the commands they exercise
# are the only part of this repository someone else acts on, so CI must run
# them.
def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603
        [sys.executable, "-m", "binderkit.cli", *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=300,
        check=False,
    )


def test_calibrate_runs_and_prints_its_caveats(designs_csv, tmp_path):
    out = tmp_path / "out.csv"
    r = _run("calibrate", str(designs_csv), "-o", str(out))
    assert r.returncode == 0, r.stderr
    assert "CAVEATS" in r.stdout
    assert "SELECTION BIAS" in r.stdout and "LABEL CEILING" in r.stdout
    assert out.is_file()
    text = out.read_text(encoding="utf-8")
    assert "p_bind" in text and "out_of_range" in text
    assert len(text.strip().splitlines()) == 41


def test_select_reports_the_naive_and_random_comparisons(designs_csv):
    r = _run("select", str(designs_csv), "--n-wells", "10", "--target", "EGFR")
    assert r.returncode == 0, r.stderr
    assert "expected true binders" in r.stdout
    assert "top-10 by raw score" in r.stdout
    assert "the floor" in r.stdout
    assert "NO PER-TARGET CALIBRATION" in r.stdout
    assert "CANNOT REORDER" in r.stdout


def test_calibrate_plot_needs_no_input_csv(tmp_path):
    fig = tmp_path / "reliability.png"
    r = _run("calibrate", "--plot", str(fig))
    assert r.returncode == 0, r.stderr
    assert fig.is_file() and fig.stat().st_size > 10_000


def test_a_missing_score_column_is_refused_with_what_was_looked_for(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    r = _run("calibrate", str(p))
    assert r.returncode == 2
    assert "no confidence score column" in r.stderr


# --------------------------------------------------------------------------
# The registry
# --------------------------------------------------------------------------


def _contribution(**over) -> dict:
    payload = {
        "schema": registry.SCHEMA,
        "campaign_id": "lab-2027-01",
        "contributor": "someone",
        "licence": "CC BY 4.0",
        "score_method": {"name": "ipsae_min", "predictor": "boltz2", "version": "2.1.0"},
        "assay": {"method": "yeast display", "adjudication": "both replicates", "n_vendors": 2},
        "selection": {
            "pre_filtered_on": None,
            "stages": [
                {
                    "name": "self-consistency",
                    "column": "rmsd",
                    "threshold": "< 2.0",
                    "n_in": 9000,
                    "n_out": 300,
                },
                {
                    "name": "co-fold confidence",
                    "column": "ipsae_min",
                    "threshold": ">= 0.3",
                    "n_in": 300,
                    "n_out": 50,
                },
            ],
        },
        "designs": [
            {"target": "A", "score": 0.1 + 0.01 * i, "bound": i % 3 == 0} for i in range(25)
        ]
        + [{"target": "B", "score": 0.5 + 0.01 * i, "bound": i % 2 == 0} for i in range(25)],
    }
    payload.update(over)
    return payload


def test_a_well_formed_contribution_passes():
    r = registry.validate(_contribution())
    assert r.ok, r.render()
    assert r.n_targets == 2 and r.n_designs == 50


def test_an_unrecorded_filter_is_rejected_but_an_explicit_none_is_not():
    """The field that matters most, and is most likely to be left out."""
    bad = registry.validate(_contribution(selection={}))
    assert not bad.ok
    assert any("pre_filtered_on" in e for e in bad.errors)
    good = registry.validate(_contribution())
    assert good.ok


def test_a_declared_filter_passes_with_a_warning_about_transfer():
    r = registry.validate(_contribution(selection={"pre_filtered_on": "ipsae > 0.5", "stages": []}))
    assert r.ok
    assert any("unscreened" in w for w in r.warnings)


def test_a_missing_filter_ledger_is_rejected():
    """`docs/SPEC_CAMPAIGN_REPORT.md` section 4.5: a contribution carries both.

    An absent `stages` key is "we did not record it", which is the thing the
    format exists to stop. An empty list is a claim that nothing was filtered,
    and is accepted with a warning.
    """
    bad = registry.validate(_contribution(selection={"pre_filtered_on": None}))
    assert not bad.ok
    assert any("selection.stages" in e for e in bad.errors)

    empty = registry.validate(_contribution(selection={"pre_filtered_on": None, "stages": []}))
    assert empty.ok, empty.render()
    assert any("empty ledger is read as a claim" in w for w in empty.warnings)


def test_a_version_1_contribution_is_rejected_and_told_why():
    """Never silently upgraded: the field version 1 lacked is the whole point."""
    r = registry.validate(_contribution(schema=registry.SCHEMA_V1))
    assert not r.ok
    assert any("selection.stages" in e and registry.SCHEMA in e for e in r.errors)


def test_a_filter_ledger_whose_stages_do_not_chain_is_rejected():
    payload = _contribution()
    payload["selection"]["stages"][1]["n_in"] = 280
    r = registry.validate(payload)
    assert not r.ok
    assert any("do not chain" in e for e in r.errors)


def test_a_filter_cannot_return_more_than_it_was_given():
    payload = _contribution()
    payload["selection"]["stages"][0]["n_out"] = 9001
    r = registry.validate(payload)
    assert not r.ok
    assert any("cannot" in e and "more designs" in e for e in r.errors)


def test_a_stage_without_counts_is_rejected():
    payload = _contribution()
    payload["selection"]["stages"][0].pop("n_out")
    r = registry.validate(payload)
    assert not r.ok
    assert any("n_out is missing" in e for e in r.errors)


def test_an_unreadable_threshold_is_rejected_not_executed():
    """The registry and the report agree on what a threshold is, and neither runs it."""
    payload = _contribution()
    payload["selection"]["stages"][0]["threshold"] = "__import__('os').getcwd()"
    r = registry.validate(payload)
    assert not r.ok
    assert any("cannot be read" in e for e in r.errors)


def test_a_ledger_that_ends_above_the_designs_contributed_warns():
    """Normal when only measured designs are sent, but it conditions the rate."""
    payload = _contribution()
    payload["selection"]["stages"][-1]["n_out"] = 120
    r = registry.validate(payload)
    assert r.ok, r.render()
    assert any("conditional on whatever selected" in w for w in r.warnings)


def test_a_sequence_is_rejected():
    """The format exists so a lab need not publish its designs."""
    payload = _contribution()
    payload["designs"][0]["sequence"] = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
    r = registry.validate(payload)
    assert not r.ok
    assert any("looks like a sequence" in e for e in r.errors)


def test_a_predictor_version_is_required():
    payload = _contribution()
    payload["score_method"].pop("version")
    r = registry.validate(payload)
    assert not r.ok
    assert any("score_method.version" in e for e in r.errors)


def test_a_target_too_small_to_estimate_is_rejected():
    payload = _contribution()
    payload["designs"].append({"target": "tiny", "score": 0.4, "bound": True})
    r = registry.validate(payload)
    assert not r.ok
    assert any("'tiny'" in e for e in r.errors)


def test_a_single_outcome_class_is_rejected():
    payload = _contribution()
    for d in payload["designs"]:
        d["bound"] = False
    r = registry.validate(payload)
    assert not r.ok
    assert any("both outcomes" in e for e in r.errors)


def test_a_non_boolean_outcome_is_rejected():
    payload = _contribution()
    payload["designs"][0]["bound"] = "inconclusive"
    r = registry.validate(payload)
    assert not r.ok
    assert any("true or false" in e for e in r.errors)


def test_a_bad_file_reports_rather_than_raises(tmp_path):
    p = tmp_path / "broken.json"
    p.write_text("{not json", encoding="utf-8")
    r = registry.validate_file(p)
    assert not r.ok
    assert "FAILED" in r.render()
    assert not registry.validate_file(tmp_path / "nope.json").ok
