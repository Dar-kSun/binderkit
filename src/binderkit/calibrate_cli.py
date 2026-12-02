"""`binderkit report`, `calibrate` and `select` (`docs/SPEC_CAMPAIGN_REPORT.md`).

Kept out of `cli.py` because these are the only commands in this repository
whose output someone else will *act on*, and their argument handling, their
refusals and their caveat printing are worth reading in one place.

All three share a front half: read a CSV, find the score column, match it to a
fitted curve, recalibrate, and print the caveats that apply. They differ at the
end. `calibrate` writes a per-design table. `select` spends a well budget,
states what it expects back, and writes an order sheet with a paragraph that
can be pasted into a request. `report` is the lead feature: it judges a whole
campaign and writes one self-contained HTML page a person can forward.
"""

from __future__ import annotations

import argparse
import logging
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from binderkit import calibration as cal
from binderkit import campaign as camp
from binderkit import selection as sel

log = logging.getLogger("binderkit.calibrate")

#: Column names searched for a confidence score, in order, when `--score-col`
#: is not given. All are ipSAE-family, because that is what the curves are
#: fitted on; a column outside this family must be named explicitly and is
#: warned about.
SCORE_COL_CANDIDATES = (
    "ipsae_mean",
    "ipsae",
    "ipsae_min",
    "confidence",
    "score",
)


class UsageError(Exception):
    """A problem with the invocation, reported without a traceback."""


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------


def resolve_score_column(df: pd.DataFrame, explicit: str | None) -> str:
    """Find the score column, or say exactly what was looked for and found.

    Raises
    ------
    UsageError
        When no candidate is present. Guessing a numeric column would
        calibrate an arbitrary quantity against wet-lab binding.
    """
    if explicit:
        if explicit not in df.columns:
            raise UsageError(
                f"--score-col {explicit!r} is not in the input. Columns: "
                f"{', '.join(map(str, df.columns))}"
            )
        return explicit
    for c in SCORE_COL_CANDIDATES:
        if c in df.columns:
            return c
    for c in df.columns:
        if str(c).startswith("ipsae_min_"):
            return str(c)
    raise UsageError(
        "no confidence score column found. Looked for "
        f"{', '.join(SCORE_COL_CANDIDATES)} and any `ipsae_min_*`. Pass --score-col."
    )


def resolve_kind(model: cal.CalibrationModel, score_col: str, explicit: str | None) -> str:
    """Decide which fitted curve applies to this column.

    A column whose name matches a fitted kind uses that kind. Anything else
    must be stated with `--score-kind`, and is warned about: silently reusing
    the default curve would calibrate one predictor's scores on another
    predictor's mapping, which is the kind of error that leaves no trace in the
    output.
    """
    if explicit:
        model.curve(explicit)  # raises with the available kinds listed
        return explicit
    if score_col in model.curves:
        return score_col
    raise UsageError(
        f"the score column {score_col!r} does not match a fitted calibration. "
        f"Fitted kinds: {', '.join(sorted(model.curves))}. Pass --score-kind to say which "
        "curve your scores are on; the tool will not guess, because calibrating one "
        "predictor's scores against another's mapping is a silent error."
    )


def read_designs(path: Path) -> pd.DataFrame:
    """Read the input CSV.

    Raises
    ------
    UsageError
        On an unreadable or empty file.
    """
    if not path.is_file():
        raise UsageError(f"no such file: {path}")
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001 - report the parse failure plainly
        raise UsageError(f"could not read {path}: {type(exc).__name__}: {exc}") from exc
    if df.empty:
        raise UsageError(f"{path} has no rows")
    return df


def _design_ids(df: pd.DataFrame) -> pd.Series:
    for c in ("design_id", "full_name", "name", "id", "design"):
        if c in df.columns:
            return df[c].astype(str)
    return pd.Series([f"row{i}" for i in range(len(df))], index=df.index)


def _base_rate(
    model: cal.CalibrationModel, target: str | None, explicit: float | None
) -> tuple[float | None, str]:
    """The base rate to condition on, and a line saying where it came from.

    A target name is **never** used to pick a per-target curve, only to look up
    a historical rate, and only when that target is one of the measured
    fifteen. `docs/SPEC_CALIBRATION_LAYER.md` section 3.3.
    """
    if explicit is not None:
        if not 0.0 < explicit < 1.0:
            raise UsageError(f"--base-rate must be in (0, 1), got {explicit}")
        return explicit, f"base rate {explicit:.3f}, supplied on the command line"
    if target is not None and target in model.target_base_rates:
        r = model.target_base_rates[target]
        return r, (
            f"base rate {r:.3f}, the rate measured for {target!r} in the fitted campaign. "
            "This is a historical rate for that target, not a calibration of it."
        )
    return None, (
        f"no base rate: probabilities are at the campaign average of {model.base_rate:.3f}"
    )


# --------------------------------------------------------------------------
# calibrate
# --------------------------------------------------------------------------


def run_calibrate(args: argparse.Namespace) -> int:
    """Recalibrate a CSV of designs, and optionally draw the reliability diagram."""
    model = cal.load_model(args.model)

    if args.plot and not args.input:
        from binderkit.calibration_plot import reliability_diagram

        out = Path(args.plot)
        reliability_diagram(model, args.score_kind, out)
        print(f"wrote {out}")
        return 0

    if not args.input:
        raise UsageError("give an input CSV, or --plot PATH to draw the curve on its own")

    df = read_designs(Path(args.input))
    score_col = resolve_score_column(df, args.score_col)
    kind = resolve_kind(model, score_col, args.score_kind)
    base_rate, base_line = _base_rate(model, args.target, args.base_rate)

    scores = pd.to_numeric(df[score_col], errors="coerce").to_numpy(dtype=float)
    pred = model.predict(scores, kind=kind, base_rate=base_rate)

    out = pd.DataFrame(
        {
            "design_id": _design_ids(df),
            "raw_score": scores,
            "p_bind": pred["p"],
            "p_bind_lo": pred["p_lo"],
            "p_bind_hi": pred["p_hi"],
            "out_of_range": pred[cal.OUT_OF_RANGE_FLAG],
        }
    )
    n_oor = int(out["out_of_range"].sum())
    n_missing = int(np.isnan(scores).sum())

    c = model.curve(kind)
    print()
    print(f"binderkit calibrate -- model {model.version}, curve `{kind}`")
    print(
        f"  {len(df)} design(s), score column {score_col!r}, fitted range "
        f"[{c.fitted_lo:.3f}, {c.fitted_hi:.3f}]"
    )
    print(f"  {base_line}")
    print()
    head = out.head(args.head)
    with pd.option_context("display.width", 110, "display.max_columns", 20):
        print(
            head.to_string(
                index=False,
                float_format=lambda v: "" if pd.isna(v) else f"{v:.3f}",
            )
        )
    if len(out) > len(head):
        print(f"  ... {len(out) - len(head)} more row(s)")
    print()
    print(
        f"  recalibrated probability: {np.nanmin(out['p_bind']):.3f} to "
        f"{np.nanmax(out['p_bind']):.3f} (median {np.nanmedian(out['p_bind']):.3f})"
    )

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.output, index=False)
        print(f"  wrote {args.output}")

    if args.plot:
        from binderkit.calibration_plot import reliability_diagram

        reliability_diagram(model, kind, Path(args.plot))
        print(f"  wrote {args.plot}")

    print(
        cal.format_caveats(
            cal.caveats(
                model,
                command="calibrate",
                kind=kind,
                target=args.target,
                base_rate=base_rate,
                n_out_of_range=n_oor,
                n_missing=n_missing,
            )
        )
    )
    return 0


# --------------------------------------------------------------------------
# select
# --------------------------------------------------------------------------


def _ratios_for_budget(curve: cal.CalibrationCurve, k: int) -> tuple[list[float], str]:
    """Replay ratios for the nearest validated budget, and a note if it is not K.

    The expected-count interval was validated at the budgets in
    `studies/calibration/fit.py`. For a budget between them the nearest
    validated set is used and the output says so, rather than implying the
    interval was checked at K.
    """
    if not curve.count_ratios:
        return [], "no replay ratios in the artefact: no interval can be given"
    budgets = sorted(int(b) for b in curve.count_ratios)
    if k in budgets:
        return curve.count_ratios[str(k)], ""
    nearest = min(budgets, key=lambda b: abs(b - k))
    return curve.count_ratios[str(nearest)], (
        f"The interval uses the replay ratios measured at {nearest} wells, the nearest "
        f"budget validated; coverage was checked at {', '.join(map(str, budgets))} wells, "
        f"not at {k}."
    )


def run_select(args: argparse.Namespace) -> int:
    """Spend a well budget, and say what it is expected to return."""
    model = cal.load_model(args.model)
    df = read_designs(Path(args.input))
    score_col = resolve_score_column(df, args.score_col)
    kind = resolve_kind(model, score_col, args.score_kind)
    base_rate, base_line = _base_rate(model, args.target, args.base_rate)

    scores = pd.to_numeric(df[score_col], errors="coerce").to_numpy(dtype=float)
    pred = model.predict(scores, kind=kind, base_rate=base_rate)
    p = pred["p"]
    ids = _design_ids(df)
    c = model.curve(kind)
    ratios, ratio_note = _ratios_for_budget(c, args.n_wells)

    chosen = sel.select(p, scores, args.n_wells, policy=args.policy, seed=args.seed)
    exp = sel.expected_binders(
        p[chosen.indices],
        count_ratios=ratios,
        policy=args.policy,
        base_rate_supplied=base_rate is not None,
        seed=args.seed,
    )

    # The comparisons the brief requires: what the user does today, and the floor.
    naive = sel.select(p, scores, args.n_wells, policy="naive", seed=args.seed)
    naive_exp = sel.expected_binders(
        p[naive.indices],
        count_ratios=ratios,
        policy="naive",
        base_rate_supplied=base_rate is not None,
        seed=args.seed,
    )
    floor = sel.random_floor(p, args.n_wells)
    overlap = len(np.intersect1d(chosen.indices, naive.indices))

    print()
    print(f"binderkit select -- model {model.version}, curve `{kind}`, policy `{args.policy}`")
    print(
        f"  {len(df)} design(s) in, {len(chosen.indices)} well(s) out of a budget of {args.n_wells}"
    )
    print(f"  {base_line}")
    print()
    print("THE DESIGNS TO ORDER")
    picked = pd.DataFrame(
        {
            "design_id": ids.to_numpy()[chosen.indices],
            "raw_score": scores[chosen.indices],
            "p_bind": p[chosen.indices],
            "out_of_range": pred[cal.OUT_OF_RANGE_FLAG][chosen.indices],
        }
    ).sort_values(["p_bind", "raw_score"], ascending=False)
    picked.insert(0, "order", np.arange(1, len(picked) + 1))
    with pd.option_context("display.width", 110):
        print(
            picked.head(args.head).to_string(
                index=False, float_format=lambda v: "" if pd.isna(v) else f"{v:.3f}"
            )
        )
    if len(picked) > args.head:
        print(f"  ... {len(picked) - args.head} more")
    print()
    print(f"WHY THESE: {chosen.rationale}")
    print()
    print("WHAT TO EXPECT BACK")
    print(
        f"  {args.policy:<8} expected true binders  {exp.point:6.1f}   "
        f"95% interval [{exp.lo:.0f}, {exp.hi:.0f}]"
    )
    print(
        f"  {'naive':<8} top-{args.n_wells} by raw score     {naive_exp.point:6.1f}   "
        f"95% interval [{naive_exp.lo:.0f}, {naive_exp.hi:.0f}]   "
        f"({overlap}/{len(chosen.indices)} designs shared with `{args.policy}`)"
    )
    print(f"  {'random':<8} the floor              {floor:6.1f}")
    print()
    print(
        f"  The point estimate is the sum of the recalibrated probabilities "
        f"({exp.point_raw:.1f}) scaled by {exp.replay_factor:.2f}, the median "
        "realised-over-expected ratio measured by replaying this budget on each held-out "
        "target. The unscaled sum under-counted by about a quarter on every budget tested."
    )
    if ratio_note:
        print(f"  {ratio_note}")

    justification = _justification(
        model=model,
        n_in=len(df),
        chosen=chosen,
        exp=exp,
        floor=floor,
        overlap=overlap,
        k=args.n_wells,
        target=args.target,
        base_rate=base_rate,
    )
    print()
    print("THE PARAGRAPH TO PASTE INTO THE REQUEST")
    print()
    for line in textwrap.wrap(justification, width=86):
        print(f"  {line}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _write_order_sheet(picked, out_path, justification)
        print()
        print(f"  wrote {out_path}")
        print(f"  wrote {out_path.with_suffix('.txt')}  (the paragraph above)")

    lines = cal.caveats(
        model,
        command="select",
        kind=kind,
        target=args.target,
        base_rate=base_rate,
        n_out_of_range=int(pred[cal.OUT_OF_RANGE_FLAG][chosen.indices].sum()),
        n_missing=int(np.isnan(scores).sum()),
    )
    lines.append(
        "INTERVAL WIDTH IS THE RESULT. These intervals are wide, and on some targets they "
        "run from zero to the whole budget. One of the fifteen measured targets returned no "
        "binders in its top twenty and another returned twenty, so that is what fifteen "
        "targets support. A narrower interval here would be a fabrication. See "
        "studies/calibration/REPORT.md section 4 for the measured coverage."
    )
    print(cal.format_caveats(lines))
    return 0


def _justification(
    *,
    model: cal.CalibrationModel,
    n_in: int,
    chosen: sel.Selection,
    exp: sel.Expectation,
    floor: float,
    overlap: int,
    k: int,
    target: str | None,
    base_rate: float | None,
) -> str:
    """One paragraph the user can paste into a budget request.

    `docs/SPEC_CAMPAIGN_REPORT.md` section 4.3 asks for this, and it is the
    part most likely to be quoted out of context, so it carries its own
    conditions inside the sentence rather than relying on the caveat block
    surviving a copy and paste. Written to be defensible to whoever holds the
    budget, which means naming the floor and the interval, not only the point
    estimate.
    """
    where = f" against {target}" if target else ""
    basis = (
        f"a base rate of {base_rate:.1%} supplied for this target"
        if base_rate is not None
        else f"the campaign-average base rate of {model.base_rate:.1%}, as no "
        "target-specific rate was supplied"
    )
    same = (
        "the same designs top-K by raw score would have chosen"
        if overlap == len(chosen.indices)
        else f"{overlap} of which top-K by raw score would also have chosen"
    )
    return (
        f"We are ordering {len(chosen.indices)} of {n_in} designs{where}, selected under the "
        f"`{chosen.policy}` rule — {same}. Using a score-to-probability mapping measured on "
        f"{model.n_designs} published de novo designs against {model.n_targets} targets with "
        f"adjudicated wet-lab outcomes, and {basis}, we expect {exp.point:.1f} true binders "
        f"from these {k} wells, with a 95% interval of {exp.lo:.0f} to {exp.hi:.0f}. "
        f"Choosing {k} designs at random from the same pool would be expected to return "
        f"{floor:.1f}. The interval is wide because the dominant unknown is this target's own "
        f"base rate, which the mapping cannot know; it was validated by replaying real "
        f"outcomes on targets the mapping had never seen. The underlying labels are "
        f"adjudicated across two assays that agree {model.label_ceiling:.0%} of the time, "
        f"which bounds how accurate any of this can be, and the designs the mapping was "
        f"fitted on were themselves pre-screened, so these probabilities would read too high "
        f"on an unscreened pool."
    )


def _write_order_sheet(picked: pd.DataFrame, path: Path, justification: str) -> None:
    """Write the order sheet, and the justification beside it.

    The CSV is shaped for a synthesis order: the identifier first, then the
    evidence, then the flag. It deliberately does **not** carry the interval
    columns, because a synthesis order is a list of things to make and a
    per-row interval invites someone to re-rank by it.
    """
    cols = [c for c in ("order", "design_id", "raw_score", "p_bind", "out_of_range") if c in picked]
    picked[cols].to_csv(path, index=False)
    path.with_suffix(".txt").write_text(
        "\n".join(textwrap.wrap(justification, width=86)) + "\n", encoding="utf-8"
    )


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


def run_report(args: argparse.Namespace) -> int:
    """Judge a campaign and write one self-contained HTML page.

    Shares its whole body with `binderkit app`: both read a plan, both call
    `bundle.build`. The page and the command cannot drift apart, and a plan
    written by one is run by the other.
    """
    from binderkit import bundle, intake

    model = cal.load_model(args.model)
    df, reading = intake.read_table(Path(args.input))
    for note in reading.notes:
        log.debug("intake: %s", note)
    for warn in reading.warnings:
        log.warning("%s", warn)

    plan = (
        intake.Plan.from_file(Path(args.record))
        if args.record
        else intake.Plan(record=camp.CampaignRecord(campaign_id=Path(args.input).stem))
    )
    plan.reading = [*reading.notes, *reading.warnings, *plan.reading]

    # Command-line values win over the plan, so a user can run against a plan
    # they have not finished editing.
    record = plan.record
    if args.campaign_id:
        record.campaign_id = args.campaign_id
    if args.target:
        record.target = args.target
    if args.ordered_col:
        record.ordered_col = args.ordered_col
    if args.outcome_col:
        record.outcome_col = args.outcome_col
    if args.score_col:
        record.score_col = args.score_col
    if args.score_kind:
        record.score_kind = args.score_kind
    if args.base_rate is not None:
        if not 0.0 < args.base_rate < 1.0:
            raise UsageError(f"--base-rate must be in (0, 1), got {args.base_rate}")
        record.base_rate = args.base_rate
    if args.n_generated is not None:
        record.n_generated = args.n_generated

    if args.order_sheet is not None:
        plan.outputs.order_sheet = args.order_sheet
    if args.with_probabilities:
        plan.outputs.probabilities = True
    if args.with_reliability:
        plan.outputs.reliability = True
    if args.no_extra_files:
        plan.outputs.csv_files = False
        plan.outputs.plan = False

    out = Path(args.output) if args.output else None
    outdir = out.parent if out else Path.cwd()
    result = bundle.build(
        df,
        plan,
        model,
        outdir,
        input_name=Path(args.input).name,
        html_path=out,
    )

    print()
    print(f"binderkit report -- {record.campaign_id}")
    print(
        f"  {len(df)} design(s), score column {record.score_col!r}, reference model {model.version}"
    )
    print()
    for title, verdict in result.sections:
        print(f"  {verdict.upper():<12} {title}")
    print()
    print(f"  OVERALL: {result.verdict.upper()}")
    for warn in result.warnings:
        print(f"  note: {warn}")
    print()
    for path in result.files:
        print(f"  wrote {path}")
    print()
    print(
        "  The page is self-contained: no scripts, no external assets, no network. It can "
        "be attached to an email."
    )
    return 0


# --------------------------------------------------------------------------
# Parsers
# --------------------------------------------------------------------------


def _add_shared(p: argparse.ArgumentParser) -> None:
    p.add_argument("--score-col", default=None, help="score column in the input CSV")
    p.add_argument(
        "--score-kind",
        default=None,
        help="which fitted curve the scores are on (default: match the column name)",
    )
    p.add_argument(
        "--target",
        default=None,
        help="target name; used ONLY to look up a historical base rate, never to calibrate",
    )
    p.add_argument(
        "--base-rate",
        type=float,
        default=None,
        help="known base rate for this target, in (0, 1)",
    )
    p.add_argument("--model", default=None, help="path to a calibration artefact")
    p.add_argument("-o", "--output", default=None, help="write the result to this CSV")
    p.add_argument("--head", type=int, default=15, help="rows to print (default 15)")


def add_parsers(sub: argparse._SubParsersAction) -> None:
    """Attach `calibrate` and `select` to the top-level parser."""
    c = sub.add_parser(
        "calibrate",
        help="turn confidence scores into measured probabilities of binding",
        description=(
            "Recalibrate a CSV of designs against the mapping measured on 1,320 designs "
            "with wet-lab outcomes. Prints the caveats that apply to the result."
        ),
    )
    c.add_argument("input", nargs="?", default=None, help="CSV of designs")
    _add_shared(c)
    c.add_argument(
        "--plot",
        nargs="?",
        const="calibration.png",
        default=None,
        metavar="PATH",
        help="write the reliability diagram; works with no input CSV",
    )
    c.set_defaults(func=run_calibrate)

    s = sub.add_parser(
        "select",
        help="spend a well budget and state what it is expected to return",
        description=(
            "Choose which designs to order from a fixed budget, with the expected number "
            "of true binders, the same number for ranking by raw score, and the random "
            "floor."
        ),
    )
    s.add_argument("input", help="CSV of designs")
    s.add_argument("--n-wells", type=int, required=True, help="the well budget")
    s.add_argument(
        "--policy",
        default=sel.DEFAULT_POLICY,
        choices=sel.POLICIES,
        help=f"selection rule (default {sel.DEFAULT_POLICY}; see binderkit/selection.py)",
    )
    s.add_argument("--seed", type=int, default=0, help="seed for the random policy")
    _add_shared(s)
    s.set_defaults(func=run_select)

    r = sub.add_parser(
        "report",
        help="judge a filtered campaign and write one self-contained HTML page",
        description=(
            "Runs after filtering and before ordering. Produces the filter ledger, the "
            "selection fingerprint, a comparison against 1,320 designs with wet-lab "
            "outcomes, and the conditional hit rate if outcomes are known, each ending in "
            "pass, caution or stop."
        ),
    )
    r.add_argument("input", help="the campaign's design table, as CSV")
    r.add_argument(
        "--record",
        default=None,
        help="JSON or YAML record of the filters applied; a partial record is fine",
    )
    r.add_argument("--campaign-id", default=None, help="name for the report")
    r.add_argument(
        "--ordered-col",
        default=None,
        help="boolean column marking the designs that were ordered",
    )
    r.add_argument(
        "--outcome-col",
        default=None,
        help="column holding the measured binding outcome, if the assay has returned",
    )
    r.add_argument(
        "--n-generated",
        type=int,
        default=None,
        help="how many designs existed before any filtering",
    )
    r.add_argument(
        "--order-sheet",
        type=int,
        default=None,
        metavar="N",
        help="also put an order sheet for a budget of N wells in the page",
    )
    r.add_argument(
        "--with-probabilities",
        action="store_true",
        help="also put every design's probability of binding in the page",
    )
    r.add_argument(
        "--with-reliability",
        action="store_true",
        help="also put the reference curve's reliability diagram in the page",
    )
    r.add_argument(
        "--no-extra-files",
        action="store_true",
        help="write only the page, not the CSVs and the plan beside it",
    )
    _add_shared(r)
    r.set_defaults(func=run_report)


def dispatch(args: argparse.Namespace) -> int:
    """Run the chosen command, turning a `UsageError` into a clean exit."""
    try:
        return int(args.func(args))
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
