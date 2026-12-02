"""Tests for the guided path: `binderkit app`, `prepare`, and what they stand on.

The three modules under test exist to let somebody else's table through
(`binderkit.schema`, `binderkit.intake`) and hand back one page
(`binderkit.bundle`). That makes them the parts of this repository most likely
to be wrong about data nobody here has seen, so the tests are written against
tables deliberately unlike this repo's own: European CSVs, spreadsheet
headers, `Y`/`N` flags, `Not Bound` outcomes, metrics on the wrong scale and
metrics running the wrong way.

Two of these are regression tests for bugs found while building it, and both
are marked. The important one is `test_a_measured_non_binder_is_not_read_as
_unmeasured`: `"not bound"` with a space matched neither spelling list, so a
design measured as a failure was read as *never measured* and left the
denominator of the hit rate.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from binderkit import app as appmod
from binderkit import bundle, intake, schema
from binderkit import calibration as cal
from binderkit import campaign as camp

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def model() -> cal.CalibrationModel:
    return cal.load_model(None)


@pytest.fixture
def foreign() -> pd.DataFrame:
    """A campaign table written the way somebody else would write one.

    Not one column name matches anything this repository uses, the flags are
    `Y`/`N`, the outcomes are `Bound` / `Not Bound`, and the score is ipSAE
    from a named predictor rather than the ten-predictor mean.
    """
    rng = np.random.default_rng(4)
    pool = rng.beta(2.2, 2.2, 8000)
    kept = pool[pool >= 0.55][:400]
    n = len(kept)
    sent = np.zeros(n, bool)
    sent[np.argsort(-kept)[:30]] = True
    return pd.DataFrame(
        {
            "Design Name": [f"CAMP-{i:04d}" for i in range(n)],
            "iPSAE (Boltz-2)": np.round(kept, 4),
            "pLDDT": np.round(rng.normal(82, 6, n).clip(45, 99), 2),
            "Binder Length": rng.integers(55, 110, n),
            "Sent For Synthesis": ["Y" if s else "N" for s in sent],
            "SPR Result": [
                ("Bound" if rng.random() < 0.3 else "Not Bound") if s else "" for s in sent
            ],
            "Antigen": ["EGFR"] * n,
        }
    )


# --------------------------------------------------------------------------
# The crosswalk
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("ipSAE (mean)", "ipsae_mean"),
        ("iPSAE_Mean", "ipsae_mean"),
        ("ipsae average", "ipsae_mean"),
        ("Boltz-2 ipSAE", "boltz2_ipsae"),
        ("is_binder", "bound"),
        ("Binds?", "bound"),
        ("  Design   Name ", "design_name"),
        ("﻿score", "score"),
    ],
)
def test_headers_normalise_to_comparable_form(header, expected):
    assert schema.normalise(header) == expected


def test_a_zero_is_a_value_not_noise():
    """Regression: `0` was dropped as a noise word, and the same normaliser
    now reads values, so every measured failure became a blank."""
    assert schema.normalise("0") == "0"
    assert "0" in schema.FALSY


def test_the_crosswalk_maps_a_foreign_table(foreign, model):
    colmap = schema.propose(foreign, sorted(model.curves))
    assert colmap.column("score") == "iPSAE (Boltz-2)"
    assert colmap.column("design_id") == "Design Name"
    assert colmap.column("ordered") == "Sent For Synthesis"
    assert colmap.column("outcome") == "SPR Result"
    assert colmap.column("target") == "Antigen"
    for field in ("score", "ordered", "outcome"):
        assert schema.at_least(colmap.confidence(field), schema.STRONG)


def test_a_named_predictor_picks_its_own_curve(model):
    kind, why = schema.curve_for("iPSAE (Boltz-2)", sorted(model.curves))
    assert kind == "ipsae_min_boltz2"
    assert "boltz2" in why


def test_ipsae_without_a_predictor_is_not_assigned_a_curve(model):
    """The ten per-predictor curves differ, so the tool asks instead of picking."""
    kind, why = schema.curve_for("ipsae_min", sorted(model.curves))
    assert kind is None
    assert "which predictor" in why


def test_a_recognised_but_uncalibratable_metric_is_refused_not_mapped(model):
    """Honesty constraint 5.5: ipTM is recognised, named, and not calibrated."""
    df = pd.DataFrame(
        {"design_id": [f"d{i}" for i in range(40)], "iptm": np.linspace(0.2, 0.9, 40)}
    )
    colmap = schema.propose(df, sorted(model.curves))
    match = colmap.matches["score"]
    assert match.column == "iptm"
    assert match.family == "ipTM"
    assert match.curve is None
    assert any("No curve was fitted for ipTM" in w for w in match.warnings)


def test_a_metric_that_runs_the_other_way_is_flagged(model):
    df = pd.DataFrame(
        {"design_id": [f"d{i}" for i in range(40)], "interface_pae": np.linspace(3, 20, 40)}
    )
    colmap = schema.propose(df, sorted(model.curves))
    match = colmap.matches["score"]
    assert match.family == "PAE"
    assert any("lower is better" in w for w in match.warnings)


def test_a_flag_column_is_not_offered_as_a_score():
    """Value evidence, not name evidence: `score` holding two values is a flag."""
    df = pd.DataFrame({"score": [0, 1] * 30, "ipsae_mean": np.linspace(0.3, 0.9, 60)})
    colmap = schema.propose(df, ["ipsae_mean"])
    assert colmap.column("score") == "ipsae_mean"


def test_a_sequence_column_is_never_a_score():
    df = pd.DataFrame(
        {"sequence": ["ACDEFGHIKLMNPQRSTVWY" * 2] * 40, "confidence": np.linspace(0.2, 0.9, 40)}
    )
    colmap = schema.propose(df, ["ipsae_mean"])
    assert colmap.column("score") == "confidence"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Bound", 1.0),
        ("bound", 1.0),
        ("Y", 1.0),
        ("yes", 1.0),
        ("1", 1.0),
        ("Not Bound", 0.0),
        ("not-bound", 0.0),
        ("NOT_BOUND", 0.0),
        ("non-binder", 0.0),
        ("N", 0.0),
        ("0", 0.0),
        ("", np.nan),
        ("untested", np.nan),
    ],
)
def test_yes_and_no_are_read_however_they_are_spelled(value, expected):
    got = schema.read_flags(pd.Series([value]))[0]
    assert (np.isnan(got) and np.isnan(expected)) or got == expected


def test_a_measured_non_binder_is_not_read_as_unmeasured(model):
    """Regression, and the most expensive bug here if it came back.

    `"not bound"` with a space matched neither spelling list, so those designs
    read as never measured: they left the denominator and the hit rate rose.
    """
    df = pd.DataFrame(
        {
            "design_id": [f"d{i}" for i in range(40)],
            "ipsae_mean": np.linspace(0.4, 0.9, 40),
            "ordered": [True] * 40,
            "bound": ["Bound"] * 10 + ["Not Bound"] * 30,
        }
    )
    record = camp.CampaignRecord(
        campaign_id="x", score_col="ipsae_mean", ordered_col="ordered", outcome_col="bound"
    )
    report = camp.analyse(df, record, model, score_col="ipsae_mean", score_kind="ipsae_mean")
    assert report.hit_rate.n_measured == 40
    assert report.hit_rate.n_bound == 10
    assert report.hit_rate.rate == pytest.approx(0.25)


# --------------------------------------------------------------------------
# Reading the file
# --------------------------------------------------------------------------


def test_a_semicolon_csv_is_read_and_the_delimiter_reported(foreign, tmp_path):
    path = tmp_path / "euro.csv"
    foreign.to_csv(path, sep=";", index=False)
    df, reading = intake.read_table(path)
    assert len(df) == len(foreign)
    assert reading.delimiter == ";"
    assert any("delimiter" in n for n in reading.notes)


def test_a_tab_separated_export_is_read(foreign, tmp_path):
    path = tmp_path / "export.txt"
    foreign.to_csv(path, sep="\t", index=False)
    df, reading = intake.read_table(path)
    assert list(df.columns) == list(foreign.columns)
    assert reading.delimiter == "\t"


def test_parquet_is_read(foreign, tmp_path):
    path = tmp_path / "designs.parquet"
    foreign.to_parquet(path)
    df, reading = intake.read_table(path)
    assert reading.format == "parquet"
    assert len(df) == len(foreign)


def test_a_spreadsheet_export_is_tidied_and_every_change_reported(tmp_path):
    path = tmp_path / "messy.csv"
    path.write_text(
        "Design\nName,ipsae_mean,Unnamed: 3\n", encoding="utf-8"
    )  # header with a newline in it
    rows = "".join(f"d{i},0.{500 + i},\n" for i in range(40))
    path.write_text("Design Name,ipsae_mean,Unnamed: 3\n" + rows, encoding="utf-8")
    df, reading = intake.read_table(path)
    assert "Unnamed: 3" not in df.columns
    assert any("empty column" in n for n in reading.notes)


def test_duplicate_headers_are_numbered_not_dropped(tmp_path):
    path = tmp_path / "dupes.csv"
    rows = "".join(f"d{i},0.5,0.6\n" for i in range(40))
    path.write_text("name,ipsae_mean,ipsae_mean\n" + rows, encoding="utf-8")
    df, _ = intake.read_table(path)
    assert len(df.columns) == 3
    assert len(set(df.columns)) == 3, "two columns of the same name cannot both be addressed"


def test_an_empty_file_is_refused_with_its_name(tmp_path):
    path = tmp_path / "nothing.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(intake.IntakeError, match="nothing.csv"):
        intake.read_table(path)


def test_a_one_column_read_warns_that_the_delimiter_is_probably_wrong(tmp_path):
    path = tmp_path / "odd.csv"
    rows = "".join(f"d{i}|0.5\n" for i in range(40))
    path.write_text("name~ipsae_mean\n" + rows, encoding="utf-8")
    _, reading = intake.read_table(path)
    assert any("delimiter was guessed wrong" in w for w in reading.warnings)


# --------------------------------------------------------------------------
# Suggesting the filter stages
# --------------------------------------------------------------------------


def test_a_real_cut_is_suggested_with_its_threshold():
    rng = np.random.default_rng(12)
    pool = rng.beta(2, 2, 6000)
    df = pd.DataFrame({"ipsae_mean": pool[pool >= 0.6]})
    found = intake.suggest_stages(df)
    assert any(s.threshold == ">= 0.6" for s in found)
    assert all("coincidence" in s.evidence for s in found)


def test_an_unfiltered_table_is_mostly_left_alone():
    """Not *never*: a boundary can land on a round number by chance, and the
    evidence sentence is there so a person can reject it. The bar is that this
    is rare enough that the form stays answerable."""
    rng = np.random.default_rng(99)
    total = 0
    for _ in range(10):
        df = pd.DataFrame(
            {
                "ipsae_mean": rng.beta(2, 2, 400),
                "plddt": rng.normal(78, 9, 400).clip(20, 100),
                "sasa": rng.gamma(5, 180, 400),
                "ddg": -rng.gamma(3, 12, 400),
            }
        )
        total += len(intake.suggest_stages(df))
    assert total <= 10, f"{total} false suggestions over 10 unfiltered tables of 4 columns"


def test_a_suggestion_is_not_a_declaration():
    """`declared` is False until a human says otherwise, and the note says so."""
    s = intake.StageSuggestion(
        column="ipsae_mean", threshold=">= 0.6", n_in=None, n_out=100, evidence="..."
    )
    assert s.to_stage(confirmed_by_user=False).declared is False
    assert "not confirmed" in s.to_stage(confirmed_by_user=False).note
    assert s.to_stage(confirmed_by_user=True).declared is True


def test_suggested_thresholds_parse_as_the_report_reads_them():
    """A suggestion the report cannot parse would be a dead end."""
    rng = np.random.default_rng(3)
    pool = rng.beta(3, 3, 6000)
    df = pd.DataFrame({"ipsae_mean": pool[pool >= 0.55]})
    for s in intake.suggest_stages(df):
        assert camp.parse_threshold(s.threshold) is not None


def test_no_suggestions_from_a_table_too_small_to_support_one():
    df = pd.DataFrame({"ipsae_mean": np.linspace(0.6, 0.9, 20)})
    assert intake.suggest_stages(df) == []


# --------------------------------------------------------------------------
# The plan
# --------------------------------------------------------------------------


def test_a_plan_round_trips_through_json(tmp_path, foreign, model):
    _, reading = intake.read_table(foreign.to_csv(index=False).encode(), name="c.csv")
    plan, _, suggestions = intake.propose_plan(foreign, reading, sorted(model.curves))
    plan.record.stages = [s.to_stage(confirmed_by_user=True) for s in suggestions]
    path = plan.to_json(tmp_path / "plan.json")
    back = intake.Plan.from_file(path)
    assert back.record.campaign_id == plan.record.campaign_id
    assert back.record.score_col == plan.record.score_col
    assert back.record.ordered_col == plan.record.ordered_col
    assert len(back.record.stages) == len(plan.record.stages)
    assert back.outputs.to_dict() == plan.outputs.to_dict()


def test_a_proposed_plan_declares_no_stages(foreign, model):
    """The proposal describes columns. It never claims a filter was applied."""
    _, reading = intake.read_table(foreign.to_csv(index=False).encode(), name="c.csv")
    plan, _, suggestions = intake.propose_plan(foreign, reading, sorted(model.curves))
    assert plan.record.stages == []
    assert suggestions, "this fixture does carry a cut, so there is something to decline"


def test_a_plain_record_still_works_as_a_plan(tmp_path):
    """`--record` files written before plans existed must keep working."""
    path = tmp_path / "record.json"
    path.write_text(
        json.dumps(
            {
                "campaign_id": "old",
                "score_col": "ipsae_mean",
                "stages": [{"name": "s", "column": "ipsae_mean", "threshold": ">= 0.6"}],
            }
        ),
        encoding="utf-8",
    )
    plan = intake.Plan.from_file(path)
    assert plan.record.campaign_id == "old"
    assert len(plan.record.stages) == 1
    assert plan.outputs.report is True


# --------------------------------------------------------------------------
# The bundle
# --------------------------------------------------------------------------


@pytest.fixture
def built(tmp_path, foreign, model):
    _, reading = intake.read_table(foreign.to_csv(index=False).encode(), name="campaign.csv")
    plan, _, suggestions = intake.propose_plan(
        foreign, reading, sorted(model.curves), campaign_id="pilot"
    )
    plan.record.stages = [s.to_stage(confirmed_by_user=True) for s in suggestions]
    plan.record.n_generated = 8000
    plan.outputs = intake.Outputs(order_sheet=20, probabilities=True, reliability=True)
    return bundle.build(foreign, plan, model, tmp_path, input_name="campaign.csv"), tmp_path


def test_everything_asked_for_arrives_in_one_page(built):
    result, _ = built
    text = result.html.read_text(encoding="utf-8")
    for heading in (
        "Filter ledger",
        "Selection fingerprint",
        "Order sheet",
        "probability of binding",
        "The reference curve itself",
        "How this page was produced",
    ):
        assert heading in text


def test_the_bundled_page_is_still_self_contained(built):
    """The whole point of the format: one file, openable from an attachment."""
    result, _ = built
    text = result.html.read_text(encoding="utf-8")
    assert "<script" not in text
    assert 'src="http' not in text and 'href="http' not in text
    assert "@import" not in text


def test_every_figure_in_the_page_keeps_its_own_element_ids(built):
    """Regression: inlined matplotlib figures reused ids like `text_7`, so a
    later figure was drawn with an earlier one's glyphs and clipped to its
    axes. The y-axis label of the reliability diagram disappeared."""
    import re

    result, _ = built
    text = result.html.read_text(encoding="utf-8")
    ids = re.findall(r'id="([^"]+)"', text)
    assert len(ids) == len(set(ids)), "duplicate element ids across the inlined figures"
    referenced = set(re.findall(r"url\(#([^)]+)\)", text)) | set(
        re.findall(r'xlink:href="#([^"]+)"', text)
    )
    assert not referenced - set(ids), "a figure refers to an element that is not in the page"


def test_the_page_is_byte_identical_when_built_twice(tmp_path, foreign, model):
    """So that a reader can diff two reports and see only what changed."""
    pages = []
    for i in (0, 1):
        out = tmp_path / f"run{i}"
        plan = intake.Plan(
            record=camp.CampaignRecord(
                campaign_id="pilot",
                score_col="iPSAE (Boltz-2)",
                score_kind="ipsae_min_boltz2",
                ordered_col="Sent For Synthesis",
            ),
            outputs=intake.Outputs(reliability=True, plan=False, csv_files=False),
        )
        pages.append(bundle.build(foreign, plan, model, out).html.read_text(encoding="utf-8"))
    # The date line is the one thing that legitimately moves.
    strip = lambda p: "\n".join(line for line in p.splitlines() if "generated 20" not in line)  # noqa: E731
    assert strip(pages[0]) == strip(pages[1])


def test_the_order_sheet_and_the_plan_are_written_beside_the_page(built):
    result, outdir = built
    names = {f.name for f in result.files}
    assert any(n.endswith("_order_sheet.csv") for n in names)
    assert any(n.endswith("_order_sheet.txt") for n in names)
    assert any(n.endswith("_probabilities.csv") for n in names)
    assert any(n.endswith("_plan.json") for n in names)
    sheet = next(f for f in result.files if f.name.endswith("_order_sheet.csv"))
    assert len(pd.read_csv(sheet)) == 20


def test_the_plan_written_beside_the_page_reproduces_it(built, foreign, model, tmp_path):
    result, _ = built
    plan = intake.Plan.from_file(result.plan)
    again = bundle.build(foreign, plan, model, tmp_path / "again")
    assert again.verdict == result.verdict
    assert [v for _, v in again.sections] == [v for _, v in result.sections]


def test_the_lead_says_what_to_do_next(built):
    result, _ = built
    text = result.html.read_text(encoding="utf-8")
    assert "What to do next" in text
    assert "Forward this file as it is" in text


def test_a_campaign_with_no_applicable_curve_still_gets_a_report(tmp_path, model):
    """The ledger, the fingerprint and the hit rate need no calibration at all."""
    rng = np.random.default_rng(8)
    n = 200
    iptm = rng.uniform(0.2, 0.9, n)
    df = pd.DataFrame(
        {
            "design_id": [f"d{i}" for i in range(n)],
            "iptm": iptm,
            "ordered": iptm >= np.quantile(iptm, 0.9),
        }
    )
    plan = intake.Plan(
        record=camp.CampaignRecord(
            campaign_id="noshape",
            score_col="iptm",
            ordered_col="ordered",
            stages=[
                camp.FilterStage(name="s", column="iptm", threshold=">= 0.2", n_in=2000, n_out=n)
            ],
        ),
        outputs=intake.Outputs(probabilities=True, reliability=True),
    )
    result = bundle.build(df, plan, model, tmp_path)
    text = result.html.read_text(encoding="utf-8")
    assert "Filter ledger" in text
    assert "NO CALIBRATION CURVE APPLIES TO IPTM" in text
    assert any("no fitted calibration curve applies" in w for w in result.warnings)
    # and nothing that needs one was produced
    assert not any(f.name.endswith("_probabilities.csv") for f in result.files)


def test_a_table_with_no_identifiable_score_is_refused_with_candidates(tmp_path, model):
    df = pd.DataFrame({"thing": np.linspace(0.2, 0.9, 60), "other": np.linspace(1, 60, 60)})
    plan = intake.Plan(record=camp.CampaignRecord(campaign_id="x"))
    with pytest.raises(bundle.BundleError, match="no column could be identified"):
        bundle.build(df, plan, model, tmp_path)


def test_a_named_score_column_that_is_absent_is_refused_by_name(tmp_path, model):
    df = pd.DataFrame({"ipsae_mean": np.linspace(0.2, 0.9, 60)})
    plan = intake.Plan(record=camp.CampaignRecord(campaign_id="x", score_col="nope"))
    with pytest.raises(bundle.BundleError, match="nope"):
        bundle.build(df, plan, model, tmp_path)


def test_declined_suggestions_are_recorded_in_the_page(tmp_path, foreign, model):
    plan = intake.Plan(
        record=camp.CampaignRecord(
            campaign_id="x", score_col="iPSAE (Boltz-2)", score_kind="ipsae_min_boltz2"
        ),
        declined=[
            {"column": "iPSAE (Boltz-2)", "threshold": ">= 0.55", "evidence": "stops dead there"}
        ],
    )
    result = bundle.build(foreign, plan, model, tmp_path)
    text = result.html.read_text(encoding="utf-8")
    assert "did not confirm" in text
    assert "stops dead there" in text


# --------------------------------------------------------------------------
# The server
# --------------------------------------------------------------------------


@pytest.fixture
def server(tmp_path):
    httpd, url = appmod.make_server(tmp_path / "out", port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield url, httpd
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


def _post(url: str, body: bytes, **headers: str) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=body, method="POST")  # noqa: S310 - loopback only
    for k, v in headers.items():
        req.add_header(k.replace("_", "-"), v)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_the_page_is_served(server):
    url, _ = server
    with urllib.request.urlopen(url, timeout=30) as r:  # noqa: S310
        body = r.read().decode("utf-8")
    assert "Drop your table here" in body
    assert "Where this sits in your workflow" in body


def test_a_request_from_another_name_is_refused(server):
    """A page on another site can reach 127.0.0.1; the Host header is what
    stops it being answered."""
    url, _ = server
    req = urllib.request.Request(url, method="GET")  # noqa: S310
    req.add_header("Host", "evil.example.com")
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=30)  # noqa: S310
    assert exc.value.code == 403


def test_inspect_then_build_produces_the_files(server, foreign):
    url, httpd = server
    status, payload = _post(
        url + "inspect",
        foreign.to_csv(index=False).encode(),
        Content_Type="application/octet-stream",
        X_Filename="my%20campaign.csv",
    )
    assert status == 200, payload
    assert payload["n_rows"] == len(foreign)
    assert {f["field"]: f["column"] for f in payload["fields"]}["score"] == "iPSAE (Boltz-2)"
    assert payload["score_kind"] == "ipsae_min_boltz2"
    assert payload["suggestions"], "the fixture carries a cut at 0.55"

    plan = {
        "campaign_id": "served",
        "score_col": "iPSAE (Boltz-2)",
        "score_kind": "ipsae_min_boltz2",
        "ordered_col": "Sent For Synthesis",
        "outcome_col": "SPR Result",
        "n_generated": 8000,
        "stages": [
            {
                "name": "cut",
                "column": "iPSAE (Boltz-2)",
                "threshold": ">= 0.55",
                "n_in": 8000,
                "n_out": len(foreign),
            }
        ],
        "outputs": {"report": True, "order_sheet": 20, "reliability": False},
    }
    status, built = _post(url + "build", json.dumps(plan).encode(), Content_Type="application/json")
    assert status == 200, built
    assert built["verdict"] in (camp.PASS, camp.CAUTION, camp.STOP, camp.UNAVAILABLE)
    assert len(built["sections"]) == 5
    report = next(f for f in built["files"] if f["is_report"])
    with urllib.request.urlopen(url.rstrip("/") + report["url"], timeout=60) as r:  # noqa: S310
        page = r.read().decode("utf-8")
    assert "Order sheet" in page
    assert Path(built["outdir"]).is_dir()


def test_building_before_uploading_is_a_sentence_not_a_traceback(server):
    url, _ = server
    status, payload = _post(url + "build", b"{}", Content_Type="application/json")
    assert status == 400
    assert "no table has been uploaded" in payload["error"]


def test_an_unreadable_upload_is_reported_to_the_page(server):
    url, _ = server
    status, payload = _post(
        url + "inspect", b"", Content_Type="application/octet-stream", X_Filename="x.csv"
    )
    assert status == 400
    assert "error" in payload


def test_a_result_this_process_did_not_write_is_not_served(server):
    url, _ = server
    for name in ("../../etc/passwd", "secrets.txt"):
        req = urllib.request.Request(url + "result/" + name)  # noqa: S310
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req, timeout=30)  # noqa: S310
        assert exc.value.code == 404


# --------------------------------------------------------------------------
# The command line
# --------------------------------------------------------------------------


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603
        [sys.executable, "-m", "binderkit.cli", *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=300,
        check=False,
    )


def test_prepare_writes_a_plan_with_suggestions_kept_separate(tmp_path, foreign):
    csv = tmp_path / "campaign.csv"
    foreign.to_csv(csv, index=False)
    out = tmp_path / "plan.json"
    r = _run("prepare", str(csv), "-o", str(out))
    assert r.returncode == 0, r.stderr
    assert "COLUMNS, AS READ" in r.stdout
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["stages"] == []
    assert payload["suggested_stages"], "the fixture carries a cut"
    assert "NOT DECLARED" in payload["suggested_stages"][0]["note"]
    assert payload["score_col"] == "iPSAE (Boltz-2)"


def test_report_reads_a_prepared_plan_end_to_end(tmp_path, foreign):
    csv = tmp_path / "campaign.csv"
    foreign.to_csv(csv, index=False)
    plan_path = tmp_path / "plan.json"
    assert _run("prepare", str(csv), "-o", str(plan_path)).returncode == 0
    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    payload["stages"] = [
        {k: v for k, v in s.items() if k != "evidence"} for s in payload.pop("suggested_stages")
    ]
    payload["stages"][0]["n_in"] = 8000
    payload["n_generated"] = 8000
    plan_path.write_text(json.dumps(payload), encoding="utf-8")

    out = tmp_path / "report.html"
    r = _run("report", str(csv), "--record", str(plan_path), "-o", str(out), "--order-sheet", "20")
    assert r.returncode == 0, r.stderr
    assert "OVERALL:" in r.stdout
    text = out.read_text(encoding="utf-8")
    assert "Order sheet" in text
    assert "iPSAE (Boltz-2)" in text


def test_report_still_runs_on_a_table_with_no_plan_at_all(tmp_path, foreign):
    """The crosswalk is what makes this possible: no flags, foreign headers."""
    csv = tmp_path / "campaign.csv"
    foreign.to_csv(csv, index=False)
    out = tmp_path / "report.html"
    r = _run("report", str(csv), "-o", str(out))
    assert r.returncode == 0, r.stderr
    assert "STOP" in r.stdout  # no filter record was declared, and that is the verdict
    assert out.is_file()
