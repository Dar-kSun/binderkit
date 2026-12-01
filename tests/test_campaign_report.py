"""Tests for `binderkit report` (`docs/SPEC_CAMPAIGN_REPORT.md` section 6).

The acceptance criteria name four things for this file: that the report is one
self-contained HTML file with no external assets, that it runs with outcomes
absent, that the fingerprint works on a synthetic campaign with a **known**
selection rule, and that the honesty constraints reach the output. Each has a
test, marked in its docstring.

The fingerprint tests are the load-bearing ones. It is the only part of this
repository that makes an inference about how someone selected designs, so it
is tested against orderings whose rule is known by construction: an exact
threshold, a top-K, a correlated decoy, a rule on a column that is then
removed from the table, and no rule at all. A fingerprint that cannot tell
those apart would be making claims it cannot support.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from binderkit import calibration as cal
from binderkit import campaign as camp
from binderkit.report_html import render

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def model() -> cal.CalibrationModel:
    return cal.load_model(None)


@pytest.fixture
def synthetic() -> pd.DataFrame:
    """300 designs with a primary score, a correlated decoy and a noise column.

    `decoy` is built to correlate with `ipsae_mean` at about r = 0.9, which is
    the case the fingerprint has to get right: it will separate the ordered set
    well, and must collapse once the real cut is regressed out.
    """
    rng = np.random.default_rng(42)
    n = 300
    score = rng.uniform(0.05, 0.95, n)
    return pd.DataFrame(
        {
            "design_id": [f"d{i:03d}" for i in range(n)],
            "ipsae_mean": score,
            "decoy": score + rng.normal(0, 0.12, n),
            "noise": rng.uniform(0, 1, n),
            "binder_length": rng.integers(50, 120, n).astype(float),
        }
    )


def _record(**over) -> camp.CampaignRecord:
    payload = {
        "campaign_id": "test",
        "target": "EGFR",
        "score_col": "ipsae_mean",
        "ordered_col": "ordered",
        "stages": [
            {
                "name": "co-fold confidence",
                "column": "ipsae_mean",
                "threshold": ">= 0.7",
                "n_in": 1000,
                "n_out": 300,
            }
        ],
    }
    payload.update(over)
    return camp.CampaignRecord.from_dict(payload)


# --------------------------------------------------------------------------
# The fingerprint, against orderings whose rule is known by construction
# --------------------------------------------------------------------------


def test_fingerprint_recovers_an_exact_threshold(synthetic):
    """Acceptance: the fingerprint on a campaign with a known selection rule."""
    df = synthetic.copy()
    df["ordered"] = df["ipsae_mean"] >= 0.8
    fp = camp.build_fingerprint(
        df, df["ordered"].to_numpy(), declared_columns=["ipsae_mean"], exclude={"ordered"}
    )
    assert fp.best == "ipsae_mean"
    top = fp.columns[0]
    assert top.auroc == pytest.approx(1.0)
    assert top.implied_cut == pytest.approx(0.8, abs=0.02)
    assert top.cut_purity == pytest.approx(1.0)
    assert fp.verdict == camp.PASS


def test_fingerprint_recovers_a_top_k_cut(synthetic):
    df = synthetic.copy()
    df["ordered"] = False
    df.loc[df["ipsae_mean"].nlargest(40).index, "ordered"] = True
    fp = camp.build_fingerprint(
        df, df["ordered"].to_numpy(), declared_columns=["ipsae_mean"], exclude={"ordered"}
    )
    assert fp.best == "ipsae_mean"
    assert fp.columns[0].is_exact_top_k
    assert fp.columns[0].auroc == pytest.approx(1.0)


def test_fingerprint_demotes_a_column_that_only_correlates(synthetic):
    """The distinction between an actual cut and a column that tracks one.

    `decoy` correlates with the real cut and will separate the ordered set
    well. Once the real cut is regressed out it must fall back toward chance,
    or the report would name a column nobody used.
    """
    df = synthetic.copy()
    df["ordered"] = df["ipsae_mean"] >= 0.75
    fp = camp.build_fingerprint(
        df, df["ordered"].to_numpy(), declared_columns=["ipsae_mean"], exclude={"ordered"}
    )
    assert fp.best == "ipsae_mean"
    decoy = next(c for c in fp.columns if c.column == "decoy")
    assert decoy.auroc > 0.85, "the decoy should look informative before conditioning"
    assert decoy.auroc_given_best < 0.65, "and uninformative after it"


def test_fingerprint_reports_a_tie_rather_than_picking_a_winner(synthetic):
    """Two columns that are the same quantity cannot be told apart, and it says so."""
    df = synthetic.copy()
    df["ipsae_copy"] = df["ipsae_mean"]
    df["ordered"] = df["ipsae_mean"] >= 0.7
    fp = camp.build_fingerprint(
        df, df["ordered"].to_numpy(), declared_columns=[], exclude={"ordered"}
    )
    assert "ipsae_copy" in fp.tied_with_best or fp.best == "ipsae_copy"
    assert "cannot be told apart" in fp.reason


def test_a_random_ordering_is_almost_never_attributed_to_a_column(synthetic):
    """The false-alarm rate, measured rather than demonstrated on one lucky draw.

    The fingerprint reports the best of several columns, so some random
    orderings will clear any fixed bar; the question is how often. Twenty
    random orderings, and the bar is a permutation null at the 99th
    percentile, so at most one or two should be called even partly explained.
    An earlier version used a constant bar of 0.60 and called one in four.
    """
    called = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        df = synthetic.copy()
        df["ordered"] = False
        df.loc[rng.choice(len(df), 40, replace=False), "ordered"] = True
        fp = camp.build_fingerprint(
            df, df["ordered"].to_numpy(), declared_columns=["ipsae_mean"], exclude={"ordered"}
        )
        assert fp.verdict in (camp.CAUTION, camp.PASS, camp.STOP)
        assert np.isfinite(fp.null_auroc_p95)
        assert fp.null_auroc_p95 > 0.55, "the chance bar must be above 0.5 for a best-of-N"
        if "not explained by any score column" not in fp.reason:
            called.append((seed, fp.best, round(fp.columns[0].auroc, 3)))
    assert len(called) <= 2, f"too many random orderings attributed to a column: {called}"


def test_a_random_ordering_never_reaches_a_stop(synthetic):
    """A false STOP would say a campaign's hit rate is unquotable when it is not."""
    for seed in range(20):
        rng = np.random.default_rng(seed)
        df = synthetic.copy()
        df["ordered"] = False
        df.loc[rng.choice(len(df), 40, replace=False), "ordered"] = True
        fp = camp.build_fingerprint(
            df, df["ordered"].to_numpy(), declared_columns=["ipsae_mean"], exclude={"ordered"}
        )
        assert fp.verdict != camp.STOP, f"seed {seed} produced a STOP on a random ordering"


def test_an_undeclared_cut_is_a_stop_and_the_hit_rate_becomes_unquotable(synthetic, model):
    """The case the report exists for: a real selection nobody wrote down."""
    df = synthetic.copy()
    df["ordered"] = df["ipsae_mean"] >= 0.75
    rng = np.random.default_rng(3)
    df["bound"] = np.where(df["ordered"], rng.binomial(1, 0.5, len(df)).astype(float), np.nan)
    record = _record(
        stages=[
            {
                "name": "length",
                "column": "binder_length",
                "threshold": ">= 50",
                "n_in": 1000,
                "n_out": 300,
            }
        ],
        outcome_col="bound",
    )
    report = camp.analyse(df, record, model, score_col="ipsae_mean", score_kind="ipsae_mean")
    assert report.fingerprint.verdict == camp.STOP
    assert "does not describe" in report.fingerprint.reason
    assert report.hit_rate.verdict == camp.STOP
    assert "not comparable" in report.hit_rate.reason
    assert report.verdict == camp.STOP


def test_the_fingerprint_never_claims_anyone_did_anything(synthetic, model):
    """Section 5.6 and section 7: an inference about a table, not about conduct.

    Asserted by banning the verbs that would turn it into an accusation. A
    phrasing change that reintroduces one should have to argue with a test.
    """
    df = synthetic.copy()
    df["ordered"] = df["ipsae_mean"] >= 0.75
    for declared in ([], ["ipsae_mean"], ["binder_length"]):
        fp = camp.build_fingerprint(
            df, df["ordered"].to_numpy(), declared_columns=declared, exclude={"ordered"}
        )
        low = fp.reason.lower()
        for word in (
            "you selected",
            "they selected",
            "hid",
            "concealed",
            "failed to disclose",
            "misleading",
            "dishonest",
            "cherry",
        ):
            assert word not in low, f"{word!r} in: {fp.reason}"
        assert "consistent with" in low or "not explained" in low


def test_the_fingerprint_caveat_reaches_the_output(synthetic, model):
    df = synthetic.copy()
    df["ordered"] = df["ipsae_mean"] >= 0.75
    report = camp.analyse(df, _record(), model, score_col="ipsae_mean", score_kind="ipsae_mean")
    assert any("INFERENCE, NOT A DISCLOSURE" in c for c in report.caveats)


# --------------------------------------------------------------------------
# The ledger
# --------------------------------------------------------------------------


def test_a_missing_record_is_a_stop_not_a_crash(synthetic, model):
    """Acceptance: `report` runs with the record absent."""
    df = synthetic.copy()
    df["ordered"] = df["ipsae_mean"] >= 0.8
    record = camp.CampaignRecord(campaign_id="bare", ordered_col="ordered")
    report = camp.analyse(df, record, model, score_col="ipsae_mean", score_kind="ipsae_mean")
    assert report.ledger.verdict == camp.STOP
    assert "No filter record" in report.ledger.reason
    assert report.hit_rate.verdict == camp.UNAVAILABLE
    assert report.calibration.verdict == camp.UNAVAILABLE
    assert report.fingerprint.verdict == camp.STOP  # the cut is real and undeclared


def test_a_ledger_that_does_not_add_up_is_caught(synthetic):
    df = synthetic.copy()
    df["ordered"] = True
    record = camp.CampaignRecord.from_dict(
        {
            "ordered_col": "ordered",
            "stages": [
                {"name": "a", "threshold": ">= 1", "n_in": 100, "n_out": 300},
                {"name": "b", "threshold": ">= 2", "n_in": 50, "n_out": 10},
            ],
        }
    )
    ledger = camp.build_ledger(record, df, df["ordered"].to_numpy())
    assert ledger.verdict == camp.STOP
    assert len(ledger.inconsistencies) >= 2
    assert "300 survivors from 100 entrants" in " ".join(ledger.inconsistencies)


def test_missing_counts_are_recovered_from_the_table(synthetic):
    df = synthetic.copy()
    df["ordered"] = True
    record = camp.CampaignRecord.from_dict(
        {
            "ordered_col": "ordered",
            "stages": [
                {"name": "confidence", "column": "ipsae_mean", "threshold": ">= 0.5"},
            ],
        }
    )
    ledger = camp.build_ledger(record, df, df["ordered"].to_numpy())
    expected = int((df["ipsae_mean"] >= 0.5).sum())
    assert ledger.stages[0].n_out == expected
    assert "recovered from the table" in (ledger.stages[0].note or "")


@pytest.mark.parametrize(
    ("threshold", "op"),
    [(">= 0.5", "ge"), ("<= 0.5", "le"), ("> 0.5", "gt"), ("< 0.5", "lt"), ("0.5", "ge")],
)
def test_thresholds_are_parsed_not_executed(synthetic, threshold, op):
    s = synthetic["ipsae_mean"]
    got = camp._apply_threshold(s, threshold)
    want = {"ge": s >= 0.5, "le": s <= 0.5, "gt": s > 0.5, "lt": s < 0.5}[op]
    assert got.equals(want)


def test_an_unparseable_threshold_is_reported_not_guessed(synthetic):
    assert camp._apply_threshold(synthetic["ipsae_mean"], "top 10%") is None
    assert camp._apply_threshold(synthetic["ipsae_mean"], "__import__('os')") is None


# --------------------------------------------------------------------------
# The hit rate and the campaign calibration
# --------------------------------------------------------------------------


def test_too_few_outcomes_is_a_count_not_a_rate(synthetic, model):
    df = synthetic.head(60).copy()
    df["ordered"] = False
    df.loc[df.index[:5], "ordered"] = True
    df["bound"] = np.where(df["ordered"], 1.0, np.nan)
    report = camp.analyse(
        df,
        _record(outcome_col="bound"),
        model,
        score_col="ipsae_mean",
        score_kind="ipsae_mean",
    )
    assert report.hit_rate.verdict == camp.STOP
    assert "too few for a rate" in report.hit_rate.reason


def test_unmeasured_designs_never_count_as_failures(synthetic, model):
    """An untested design must not become evidence against the method."""
    df = synthetic.copy()
    df["ordered"] = df.index < 40
    df["bound"] = np.nan
    df.loc[df.index < 20, "bound"] = 1.0
    report = camp.analyse(
        df,
        _record(outcome_col="bound"),
        model,
        score_col="ipsae_mean",
        score_kind="ipsae_mean",
    )
    assert report.hit_rate.n_measured == 20
    assert report.hit_rate.n_bound == 20
    assert report.hit_rate.rate == pytest.approx(1.0)


def test_the_hit_rate_always_carries_its_conditional_clause(synthetic, model):
    df = synthetic.copy()
    df["ordered"] = df["ipsae_mean"] >= 0.7
    rng = np.random.default_rng(1)
    df["bound"] = np.where(df["ordered"], rng.binomial(1, 0.3, len(df)).astype(float), np.nan)
    report = camp.analyse(
        df,
        _record(outcome_col="bound"),
        model,
        score_col="ipsae_mean",
        score_kind="ipsae_mean",
    )
    assert "ipsae_mean >= 0.7" in report.hit_rate.conditional_on
    assert "conditional on" in report.hit_rate.reason


def test_a_campaign_that_beats_the_reference_is_not_congratulated(synthetic, model):
    """A rate above the reference is a statement about two filterings."""
    df = synthetic.copy()
    df["ordered"] = df["ipsae_mean"] >= 0.7
    df["bound"] = np.where(df["ordered"], 1.0, np.nan)
    report = camp.analyse(
        df,
        _record(outcome_col="bound"),
        model,
        score_col="ipsae_mean",
        score_kind="ipsae_mean",
    )
    assert report.hit_rate.differs_from_reference
    assert report.hit_rate.verdict in (camp.CAUTION, camp.STOP)
    assert "two different filterings" in report.hit_rate.reason


def test_out_of_range_scores_stop_the_reference_comparison(model):
    """Section 5.4: flagged, and at scale the reference stops speaking at all."""
    scores = np.full(200, 7.5)  # plainly a different scale
    ref = camp.build_reference(model, scores, "ipsae_mean", "EGFR")
    assert ref.verdict == camp.STOP
    assert ref.n_out_of_range == 200
    assert "cannot speak to this campaign" in ref.reason


def test_an_unmeasured_target_is_flagged_in_the_report(model):
    scores = np.linspace(0.2, 0.8, 100)
    ref = camp.build_reference(model, scores, "ipsae_mean", "SomeNovelTarget")
    assert ref.verdict == camp.CAUTION
    assert not ref.target_is_measured
    assert "extrapolation" in ref.reason


# --------------------------------------------------------------------------
# Verdict roll-up
# --------------------------------------------------------------------------


def test_the_overall_verdict_is_the_worst_section():
    assert camp.worst(camp.PASS, camp.CAUTION, camp.STOP) == camp.STOP
    assert camp.worst(camp.PASS, camp.UNAVAILABLE) == camp.UNAVAILABLE
    assert camp.worst(camp.PASS, camp.PASS) == camp.PASS
    assert camp.worst(camp.CAUTION, camp.UNAVAILABLE) == camp.CAUTION


# --------------------------------------------------------------------------
# The HTML file
# --------------------------------------------------------------------------


@pytest.fixture
def rendered(synthetic, model, tmp_path) -> Path:
    df = synthetic.copy()
    df["ordered"] = df["ipsae_mean"] >= 0.75
    rng = np.random.default_rng(5)
    df["bound"] = np.where(df["ordered"], rng.binomial(1, 0.4, len(df)).astype(float), np.nan)
    record = _record(outcome_col="bound")
    report = camp.analyse(df, record, model, score_col="ipsae_mean", score_kind="ipsae_mean")
    out = tmp_path / "report.html"
    render(
        report,
        df["ipsae_mean"].to_numpy(),
        df["ordered"].to_numpy(),
        model,
        out,
    )
    return out


def test_the_page_is_self_contained(rendered):
    """Acceptance: one HTML file, no external assets.

    No script, no image, no stylesheet link, and no `src`/`href` pointing
    anywhere. The figures are inline SVG, so the file still renders on a
    machine with no network in five years, which is the property that makes it
    forwardable.
    """
    text = rendered.read_text(encoding="utf-8")
    assert "<script" not in text.lower()
    assert "<img" not in text.lower()
    assert "<link" not in text.lower()
    refs = [u for u in re.findall(r'(?:src|href)\s*=\s*"([^"]+)"', text) if not u.startswith("#")]
    assert refs == [], f"external references: {refs}"
    assert "<svg" in text
    assert text.lstrip().startswith("<!doctype html>")


def test_the_page_declares_where_it_sits_in_the_workflow(rendered):
    """Section 3 law 1: a declared position, stated on the page itself."""
    text = rendered.read_text(encoding="utf-8")
    assert "after filtering" in text and "before ordering" in text


def test_every_section_carries_a_verdict_badge(rendered):
    text = rendered.read_text(encoding="utf-8")
    badges = re.findall(r'<span class="badge \w+">([A-Z ]+)</span>', text)
    # one per section plus the overall verdict in the title
    assert len(badges) >= 6
    assert set(badges) <= {"PASS", "CAUTION", "STOP", "NOT AVAILABLE"}


def test_the_page_carries_the_caveats(rendered):
    text = rendered.read_text(encoding="utf-8")
    for tag in ("SELECTION BIAS", "LABEL CEILING", "SOFT SIGNAL", "INFERENCE, NOT A DISCLOSURE"):
        assert tag in text, tag


def test_user_text_is_escaped_into_the_page(synthetic, model, tmp_path):
    """A campaign name is user input and lands in the title."""
    df = synthetic.copy()
    df["ordered"] = df["ipsae_mean"] >= 0.8
    record = _record(campaign_id='<script>alert("x")</script>')
    report = camp.analyse(df, record, model, score_col="ipsae_mean", score_kind="ipsae_mean")
    out = tmp_path / "x.html"
    render(report, df["ipsae_mean"].to_numpy(), df["ordered"].to_numpy(), model, out)
    text = out.read_text(encoding="utf-8")
    assert "<script" not in text.lower()
    assert "&lt;script&gt;" in text


# --------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------


def _campaign_files(tmp_path: Path, *, with_outcomes: bool) -> tuple[Path, Path]:
    rng = np.random.default_rng(9)
    n = 200
    score = rng.uniform(0.1, 0.9, n)
    ordered = score >= 0.72
    df = pd.DataFrame(
        {
            "design_id": [f"d{i:03d}" for i in range(n)],
            "ipsae_mean": score,
            "binder_length": rng.integers(50, 120, n),
            "ordered": ordered,
        }
    )
    if with_outcomes:
        df["bound"] = np.where(ordered, rng.binomial(1, 0.35, n).astype(float), np.nan)
    csv = tmp_path / "campaign.csv"
    df.to_csv(csv, index=False)
    record = {
        "campaign_id": "cli-test",
        "target": "EGFR",
        "score_col": "ipsae_mean",
        "ordered_col": "ordered",
        "stages": [
            {
                "name": "confidence",
                "column": "ipsae_mean",
                "threshold": ">= 0.72",
                "n_in": 5000,
                "n_out": 200,
            }
        ],
    }
    if with_outcomes:
        record["outcome_col"] = "bound"
    rec = tmp_path / "record.json"
    rec.write_text(json.dumps(record), encoding="utf-8")
    return csv, rec


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603
        [sys.executable, "-m", "binderkit.cli", *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=300,
        check=False,
    )


def test_report_runs_end_to_end(tmp_path):
    csv, rec = _campaign_files(tmp_path, with_outcomes=True)
    out = tmp_path / "r.html"
    r = _run("report", str(csv), "--record", str(rec), "-o", str(out))
    assert r.returncode == 0, r.stderr
    assert out.is_file()
    assert "OVERALL:" in r.stdout
    assert "Filter ledger" in r.stdout and "Selection fingerprint" in r.stdout


def test_report_runs_with_outcomes_absent(tmp_path):
    """Acceptance: the ledger and fingerprint still come out; the rest is marked."""
    csv, rec = _campaign_files(tmp_path, with_outcomes=False)
    out = tmp_path / "r.html"
    r = _run("report", str(csv), "--record", str(rec), "-o", str(out))
    assert r.returncode == 0, r.stderr
    text = out.read_text(encoding="utf-8")
    assert "NOT AVAILABLE" in text
    assert "Filter ledger" in text and "Selection fingerprint" in text
    assert "no hit rate" in text.lower()


def test_report_runs_with_no_record_at_all(tmp_path):
    csv, _ = _campaign_files(tmp_path, with_outcomes=False)
    out = tmp_path / "r.html"
    r = _run("report", str(csv), "--ordered-col", "ordered", "-o", str(out))
    assert r.returncode == 0, r.stderr
    assert "STOP" in r.stdout
    assert out.is_file()


def test_an_unparseable_record_is_refused_with_the_path(tmp_path):
    csv, _ = _campaign_files(tmp_path, with_outcomes=False)
    bad = tmp_path / "bad.json"
    bad.write_text("{nope", encoding="utf-8")
    r = _run("report", str(csv), "--record", str(bad))
    assert r.returncode == 2
    assert "could not parse" in r.stderr


def test_select_writes_an_order_sheet_and_a_justification(tmp_path):
    """Section 4.3: a CSV shaped for a synthesis order, plus a paragraph."""
    csv, _ = _campaign_files(tmp_path, with_outcomes=False)
    sheet = tmp_path / "order.csv"
    r = _run("select", str(csv), "--n-wells", "20", "--target", "EGFR", "-o", str(sheet))
    assert r.returncode == 0, r.stderr
    assert "THE PARAGRAPH TO PASTE INTO THE REQUEST" in r.stdout
    assert sheet.is_file()
    header = sheet.read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == ["order", "design_id", "raw_score", "p_bind", "out_of_range"]
    note = sheet.with_suffix(".txt")
    assert note.is_file()
    body = note.read_text(encoding="utf-8")
    # The paragraph has to survive being pasted without the caveat block.
    assert "95% interval" in body
    assert "at random" in body
    assert "pre-screened" in body
    assert "agree" in body
