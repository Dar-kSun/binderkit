"""One page with everything the user asked for (`docs/EASY_START.md`).

`binderkit report`, `calibrate` and `select` each answer one question and print
to a terminal. Someone who has just been handed a plate of results wants all
three, in one thing they can read and forward, and does not want to run three
commands and reconcile them.

So this module runs the analysis once and assembles whichever pieces were
asked for into the single self-contained page `report_html` already knows how
to write: the five judged sections, then the order sheet, the per-design
probabilities and the reliability diagram as further sections, then one
"how this page was produced" section carrying the column mapping and the exact
command that repeats it.

Two rules hold here that are worth stating.

**The extra sections carry no verdict.** A verdict is a judgement about a
campaign. An order sheet is a list of things to make, and stamping PASS on it
would read as approval of the designs.

**The lead paragraph says what the page says, not what the tool is.** It is
built from the section verdicts, not written by hand, so it cannot drift away
from them -- and when the overall verdict is `stop` it says so first, before
anything that looks like a result.
"""

from __future__ import annotations

import html
import logging
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from binderkit import calibration as cal
from binderkit import campaign as camp
from binderkit import intake, report_html, schema
from binderkit import selection as sel

log = logging.getLogger(__name__)

#: Rows of a long table shown in the page. The whole table goes to the CSV
#: beside it; a page with twenty thousand rows in it is a page nobody opens.
MAX_TABLE_ROWS = 60


class BundleError(ValueError):
    """Something the user has to fix before a result can be produced."""


@dataclass
class BundleResult:
    """What was written, and the one-line summary of it."""

    html: Path | None
    files: list[Path] = field(default_factory=list)
    verdict: str = camp.PASS
    #: `(section title, verdict)` for every judged section.
    sections: list[tuple[str, str]] = field(default_factory=list)
    headline: str = ""
    warnings: list[str] = field(default_factory=list)
    plan: Path | None = None


# --------------------------------------------------------------------------
# Resolving the input
# --------------------------------------------------------------------------


def resolve_columns(
    df: pd.DataFrame, plan: intake.Plan, model: cal.CalibrationModel
) -> tuple[str, str | None, list[str]]:
    """Settle the score column and its curve, filling gaps from the crosswalk.

    What the plan states always wins. Where it is silent, `binderkit.schema`
    proposes, and a proposal is accepted **only** at `strong` confidence or
    better: the report's other four sections work on any numeric column, but
    pushing an unrecognised column through a fitted curve is the silent error
    `resolve_kind` exists to refuse.

    Returns
    -------
    (score_col, score_kind, warnings)
        `score_kind` is None when no fitted curve applies, which is not fatal:
        the ledger, the fingerprint and the hit rate do not need one.
    """
    warnings: list[str] = []
    record = plan.record
    colmap = schema.propose(df, sorted(model.curves))

    score_col = record.score_col
    if score_col and score_col not in df.columns:
        raise BundleError(
            f"the plan names {score_col!r} as the score column, and the table has no such "
            f"column. Columns present: {', '.join(map(str, df.columns))}"
        )
    if not score_col:
        match = colmap.matches.get("score")
        if match and match.usable:
            score_col = match.column
            warnings.append(
                f"score column read as {score_col!r}: {match.name_reason}; {match.value_reason}"
            )
            warnings.extend(match.warnings)
        else:
            offered = ", ".join(
                f"{m.column!r}" for m in schema.fallback_score_candidates(df, limit=6)
            )
            raise BundleError(
                "no column could be identified as the confidence score the designs were "
                "ranked on. Name it explicitly (--score-col, or `score` in the plan). "
                + (f"Columns whose values look like a score: {offered}." if offered else "")
            )

    score_kind = record.score_kind
    if score_kind:
        model.curve(score_kind)  # raises, listing the fitted kinds
    else:
        kind, why = schema.curve_for(score_col, sorted(model.curves))
        if kind:
            score_kind = kind
            warnings.append(f"calibration curve {kind!r}: {why}")
        else:
            warnings.append(
                f"no fitted calibration curve applies to {score_col!r}: {why}. The filter "
                "ledger, the selection fingerprint and the conditional hit rate do not "
                "need one and are unaffected; the comparison against the reference and "
                "any probability are left out rather than guessed."
            )

    for field_name in ("ordered", "outcome"):
        current = getattr(record, f"{field_name}_col")
        if current and current not in df.columns:
            warnings.append(
                f"the plan names {current!r} as the {field_name} column and the table has "
                "no such column, so that part of the report reads as not available"
            )
        elif not current:
            match = colmap.matches.get(field_name)
            if match and match.usable:
                setattr(record, f"{field_name}_col", match.column)
                warnings.append(
                    f"{field_name} column read as {match.column!r}: {match.name_reason}; "
                    f"{match.value_reason}"
                )
    return str(score_col), score_kind, warnings


# --------------------------------------------------------------------------
# The lead: what this page says, in the user's language
# --------------------------------------------------------------------------

_VERDICT_LEAD = {
    camp.STOP: (
        "Do not quote a number out of this page yet.",
        "At least one section found something that makes the rest unquotable. "
        "The section marked STOP says what, and what would fix it.",
    ),
    camp.CAUTION: (
        "Readable, with a caveat you have to carry with it.",
        "Nothing here is broken, and at least one section is weaker than it looks. "
        "The sections marked CAUTION say which.",
    ),
    camp.UNAVAILABLE: (
        "Partly answerable: the plate has not come back.",
        "The sections that need measured outcomes say NOT AVAILABLE rather than "
        "guessing. Run this again when the assay returns and they fill in.",
    ),
    camp.PASS: (
        "This campaign's numbers are quotable, with the conditions stated below.",
        "Every section cleared its bar. The caveats at the foot of the page still "
        "apply to all of them.",
    ),
}


def _next_steps(report: camp.CampaignReport, plan: intake.Plan) -> list[str]:
    """What to do about this report, from the section verdicts alone."""
    steps: list[str] = []
    if report.ledger.verdict == camp.STOP and not plan.record.stages:
        steps.append(
            "Write down the filters you applied, with the threshold and how many designs "
            "survived each one. That is the one thing in this report nothing can compute "
            "for you, and the hit rate is not comparable with anyone else's without it."
        )
    if report.ledger.verdict == camp.CAUTION:
        steps.append(
            "Fill in the missing counts in the filter ledger: how many designs entered "
            "each stage, not only how many came out."
        )
    if report.ledger.inconsistencies:
        steps.append(
            "Reconcile the ledger: the stage counts contradict each other, and the list "
            "in that section says where."
        )
    if report.fingerprint.verdict == camp.STOP:
        steps.append(
            "The ordering looks like it followed a rule that is not in your filter record. "
            "Either add that rule to the record, or state in writing that the ordering was "
            "made on information this table does not hold."
        )
    if report.hit_rate.verdict == camp.UNAVAILABLE:
        steps.append(
            "Run this again when the plate comes back, with the measured outcome column "
            "named: the last two sections fill in, and the campaign becomes a test of the "
            "reference curve rather than only a user of it."
        )
    if report.reference.verdict in (camp.CAUTION, camp.STOP):
        steps.append(
            "Treat the comparison against the reference as indicative only: this "
            "campaign's scores sit where that curve has little or no measured support."
        )
    steps.append(
        "Forward this file as it is. It has no external assets, so it opens from an email "
        "attachment on a machine that has never seen this repository."
    )
    return steps


def _lead_html(report: camp.CampaignReport, plan: intake.Plan) -> str:
    """The plain-language block above the sections."""
    title, body = _VERDICT_LEAD.get(report.verdict, _VERDICT_LEAD[camp.PASS])
    counts: dict[str, int] = {}
    for _, section in report.sections:
        counts[section.verdict] = counts.get(section.verdict, 0) + 1
    tally = ", ".join(
        f"{n} {report_html._VERDICT_STYLE[v][1].lower()}"
        for v, n in sorted(counts.items(), key=lambda kv: -camp._SEVERITY.get(kv[0], 0))
    )
    steps = "".join(f"<li>{html.escape(s)}</li>" for s in _next_steps(report, plan))
    return (
        '<div class="lead">'
        f"<p><strong>{html.escape(title)}</strong> {html.escape(body)}</p>"
        f'<p class="small">Five sections: {html.escape(tally)}. Each one ends in a verdict '
        "and the reason for it, and the worst of them is the verdict on the page.</p>"
        "<h3>What to do next</h3>"
        f"<ol>{steps}</ol>"
        "</div>"
    )


# --------------------------------------------------------------------------
# The extra sections
# --------------------------------------------------------------------------


def _table(df: pd.DataFrame, *, numeric_format: str = "{:.3f}") -> str:
    """A DataFrame as an HTML table, numbers right-aligned, long tables trimmed."""
    shown = df.head(MAX_TABLE_ROWS)
    heads = "".join(
        f'<th class="num">{html.escape(str(c))}</th>'
        if pd.api.types.is_numeric_dtype(df[c])
        else f"<th>{html.escape(str(c))}</th>"
        for c in df.columns
    )
    rows = []
    for _, row in shown.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            if isinstance(v, (bool, np.bool_)):
                cells.append(f"<td>{'yes' if v else 'no'}</td>")
            elif isinstance(v, (int, np.integer)):
                cells.append(f'<td class="num">{v:,}</td>')
            elif isinstance(v, (float, np.floating)):
                cells.append(
                    f'<td class="num">{"&mdash;" if pd.isna(v) else numeric_format.format(v)}</td>'
                )
            else:
                cells.append(f"<td>{html.escape(str(v))}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    more = (
        f'<p class="small">Showing the first {MAX_TABLE_ROWS} of {len(df):,} rows. '
        "The CSV beside this page holds all of them.</p>"
        if len(df) > MAX_TABLE_ROWS
        else ""
    )
    return f"<table><thead><tr>{heads}</tr></thead><tbody>{''.join(rows)}</tbody></table>{more}"


def _order_sheet_section(
    df: pd.DataFrame,
    model: cal.CalibrationModel,
    *,
    score_col: str,
    score_kind: str,
    n_wells: int,
    base_rate: float | None,
    target: str | None,
    policy: str = sel.DEFAULT_POLICY,
) -> tuple[str, pd.DataFrame, str]:
    """The K designs to order, what to expect back, and the paragraph to paste."""
    from binderkit.calibrate_cli import _design_ids, _justification, _ratios_for_budget

    scores = pd.to_numeric(df[score_col], errors="coerce").to_numpy(dtype=float)
    pred = model.predict(scores, kind=score_kind, base_rate=base_rate)
    p = pred["p"]
    curve = model.curve(score_kind)
    ratios, ratio_note = _ratios_for_budget(curve, n_wells)

    chosen = sel.select(p, scores, n_wells, policy=policy, seed=0)
    exp = sel.expected_binders(
        p[chosen.indices],
        count_ratios=ratios,
        policy=policy,
        base_rate_supplied=base_rate is not None,
        seed=0,
    )
    naive = sel.select(p, scores, n_wells, policy="naive", seed=0)
    naive_exp = sel.expected_binders(
        p[naive.indices],
        count_ratios=ratios,
        policy="naive",
        base_rate_supplied=base_rate is not None,
        seed=0,
    )
    floor = sel.random_floor(p, n_wells)
    overlap = len(np.intersect1d(chosen.indices, naive.indices))

    ids = _design_ids(df).to_numpy()
    picked = pd.DataFrame(
        {
            "design": ids[chosen.indices],
            "score": scores[chosen.indices],
            "probability of binding": p[chosen.indices],
            "outside the fitted range": pred[cal.OUT_OF_RANGE_FLAG][chosen.indices],
        }
    ).sort_values(["probability of binding", "score"], ascending=False)
    picked.insert(0, "order", np.arange(1, len(picked) + 1))

    justification = _justification(
        model=model,
        n_in=len(df),
        chosen=chosen,
        exp=exp,
        floor=floor,
        overlap=overlap,
        k=n_wells,
        target=target,
        base_rate=base_rate,
    )

    expect = (
        "<table><thead><tr><th>rule</th>"
        '<th class="num">expected true binders</th><th class="num">95% interval</th>'
        "</tr></thead><tbody>"
        f'<tr class="highlight"><td><code>{html.escape(policy)}</code>, used here</td>'
        f'<td class="num">{exp.point:.1f}</td><td class="num">{exp.lo:.0f} to {exp.hi:.0f}</td></tr>'
        f"<tr><td>top-{n_wells} by raw score, for comparison</td>"
        f'<td class="num">{naive_exp.point:.1f}</td>'
        f'<td class="num">{naive_exp.lo:.0f} to {naive_exp.hi:.0f}</td></tr>'
        f'<tr><td>{n_wells} at random, the floor</td><td class="num">{floor:.1f}</td>'
        '<td class="num">&mdash;</td></tr>'
        "</tbody></table>"
        f'<p class="small">{overlap} of these {len(chosen.indices)} designs are ones ranking '
        f"by raw score would also have chosen. Why these: {html.escape(chosen.rationale)}"
        + (f" {html.escape(ratio_note)}" if ratio_note else "")
        + "</p>"
    )
    body = (
        f"<h3>What to expect back from {n_wells} wells</h3>"
        + expect
        + "<h3>The designs to order</h3>"
        + _table(picked)
        + "<h3>The paragraph to paste into the budget request</h3>"
        + f'<blockquote class="quote">{html.escape(justification)}</blockquote>'
    )
    return body, picked, justification


def _probabilities_section(
    df: pd.DataFrame,
    model: cal.CalibrationModel,
    *,
    score_col: str,
    score_kind: str,
    base_rate: float | None,
) -> tuple[str, pd.DataFrame]:
    """Every design's recalibrated probability of binding, with its interval."""
    from binderkit.calibrate_cli import _design_ids

    scores = pd.to_numeric(df[score_col], errors="coerce").to_numpy(dtype=float)
    pred = model.predict(scores, kind=score_kind, base_rate=base_rate)
    out = pd.DataFrame(
        {
            "design": _design_ids(df),
            "score": scores,
            "probability of binding": pred["p"],
            "low": pred["p_lo"],
            "high": pred["p_hi"],
            "outside the fitted range": pred[cal.OUT_OF_RANGE_FLAG],
        }
    ).sort_values("probability of binding", ascending=False)
    curve = model.curve(score_kind)
    note = (
        f'<p class="small">Curve <code>{html.escape(score_kind)}</code>, fitted over scores '
        f"{curve.fitted_lo:.3f} to {curve.fitted_hi:.3f}. "
        f"{int(pred[cal.OUT_OF_RANGE_FLAG].sum()):,} design(s) fall outside that range and "
        "are flagged rather than extrapolated. A recalibrated probability does not reorder "
        "anything: the top of this table is the top by raw score.</p>"
    )
    return note + _table(out), out


def _provenance_section(
    plan: intake.Plan,
    warnings: list[str],
    *,
    score_col: str,
    score_kind: str | None,
    input_name: str,
) -> str:
    """The mapping, the choices and the command that repeats this page.

    A report somebody forwards is read by a person who was not there when it
    ran. This section is for them: which of the user's columns was read as
    what, which suggested filters were declined, and the one command that
    produces the page again.
    """
    rows = []
    for label, value in (
        ("confidence score", score_col),
        ("calibration curve", score_kind or "none applied"),
        ("ordered designs", plan.record.ordered_col),
        ("measured outcome", plan.record.outcome_col),
        ("target", plan.record.target),
        ("base rate", None if plan.record.base_rate is None else f"{plan.record.base_rate:.3f}"),
        (
            "designs generated before filtering",
            None if plan.record.n_generated is None else f"{plan.record.n_generated:,}",
        ),
    ):
        shown = (
            f"<code>{html.escape(str(value))}</code>"
            if value
            else '<span class="unknown">not stated</span>'
        )
        rows.append(f"<tr><td>{html.escape(label)}</td><td>{shown}</td></tr>")
    mapping = (
        # Not "your column": three of these rows are values rather than
        # column names, and a heading that is wrong for half a table is worse
        # than a vaguer one that is right for all of it.
        "<table><thead><tr><th>read as</th><th>what the report used</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )

    notes = ""
    if plan.mapping_notes:
        items = "".join(f"<li>{html.escape(n)}</li>" for n in plan.mapping_notes)
        notes += f"<h3>How each column was identified</h3><ul>{items}</ul>"
    if plan.reading:
        items = "".join(f"<li>{html.escape(n)}</li>" for n in plan.reading)
        notes += f"<h3>What the reader changed on the way in</h3><ul>{items}</ul>"
    if warnings:
        items = "".join(f"<li>{html.escape(w)}</li>" for w in warnings)
        notes += f"<h3>Choices the tool made for you</h3><ul>{items}</ul>"
    if plan.declined:
        items = "".join(
            f"<li><code>{html.escape(str(d.get('column')))} {html.escape(str(d.get('threshold')))}"
            f"</code> &mdash; {html.escape(str(d.get('evidence', '')))}</li>"
            for d in plan.declined
        )
        notes += (
            "<h3>Thresholds the table suggested and you did not confirm</h3>"
            f"<ul>{items}</ul>"
            '<p class="small">Kept here on purpose. These are not in the ledger, because a '
            "stage in a ledger is a statement about what was done and only you can make "
            "it. They are recorded so a reader can see they were considered.</p>"
        )

    command = f"binderkit report {_shell_quote(input_name)} --record plan.json -o report.html"
    return (
        mapping
        + notes
        + "<h3>How to produce this page again</h3>"
        + f"<pre class='cmd'>{html.escape(command)}</pre>"
        + '<p class="small">The plan file beside this page holds every choice above, so the '
        "command repeats it exactly. Edit the plan and run it again to change anything.</p>"
    )


def _shell_quote(name: str) -> str:
    return f'"{name}"' if " " in name else name


# --------------------------------------------------------------------------
# Building
# --------------------------------------------------------------------------


def build(
    df: pd.DataFrame,
    plan: intake.Plan,
    model: cal.CalibrationModel,
    outdir: Path,
    *,
    input_name: str = "designs.csv",
    stem: str | None = None,
    html_path: Path | None = None,
) -> BundleResult:
    """Run the analysis once and write everything the plan asked for.

    Raises
    ------
    BundleError
        When the score column cannot be settled. Everything else degrades into
        a section that says what is missing, because a report that refuses to
        run is a report nobody sees.
    """
    score_col, score_kind, warnings = resolve_columns(df, plan, model)
    record = plan.record
    outputs = plan.outputs
    stem = stem or (record.campaign_id or "campaign").replace(" ", "_")
    outdir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []

    # The analysis needs *a* curve to compare against the reference, so when
    # no curve applies the default is used and the reference section is told
    # to say so rather than silently standing on the wrong mapping.
    analysis_kind = score_kind or model.default_kind
    report = camp.analyse(df, record, model, score_col=score_col, score_kind=analysis_kind)
    if score_kind is None:
        report.reference.verdict = camp.UNAVAILABLE
        report.reference.reason = (
            f"No fitted curve applies to `{score_col}`, so this campaign cannot be placed "
            "against the reference. The sections that need no curve are unaffected."
        )
        report.calibration.verdict = camp.UNAVAILABLE
        report.calibration.reason = (
            f"No fitted curve applies to `{score_col}`, so there is no predicted rate to "
            "test this campaign's outcomes against."
        )
        report.caveats.insert(
            0,
            f"NO CALIBRATION CURVE APPLIES TO {score_col.upper()}. The score was used for "
            "the ledger, the fingerprint and the hit rate, all of which are distribution "
            "comparisons that need no curve. No probability anywhere in this page comes "
            "from it.",
        )

    scores = pd.to_numeric(df[score_col], errors="coerce").to_numpy(dtype=float)
    ordered = camp.read_flag_column(df, record.ordered_col)

    extras: list[tuple[str, str, str]] = []

    if outputs.order_sheet and score_kind:
        wells = int(outputs.order_sheet)
        if wells < 1:
            warnings.append("the well budget must be at least 1; no order sheet was written")
        elif wells > len(df):
            warnings.append(
                f"the well budget ({wells}) is larger than the table ({len(df)} designs), "
                "so every design would be ordered and no order sheet was written"
            )
        else:
            body, picked, justification = _order_sheet_section(
                df,
                model,
                score_col=score_col,
                score_kind=score_kind,
                n_wells=wells,
                base_rate=record.base_rate,
                target=record.target,
            )
            extras.append(
                (
                    f"Order sheet — {wells} wells",
                    "Which designs to order from this budget, what to expect back, and the "
                    "paragraph to send to whoever holds the budget.",
                    body,
                )
            )
            if outputs.csv_files:
                path = outdir / f"{stem}_order_sheet.csv"
                picked.to_csv(path, index=False)
                files.append(path)
                just_path = outdir / f"{stem}_order_sheet.txt"
                just_path.write_text(
                    "\n".join(textwrap.wrap(justification, width=86)) + "\n", encoding="utf-8"
                )
                files.append(just_path)
    elif outputs.order_sheet and not score_kind:
        warnings.append(
            "no order sheet: choosing a budget needs a probability, and no fitted curve "
            f"applies to {score_col!r}"
        )

    if outputs.probabilities and score_kind:
        body, table = _probabilities_section(
            df, model, score_col=score_col, score_kind=score_kind, base_rate=record.base_rate
        )
        extras.append(
            (
                "Every design, with its probability of binding",
                "The confidence score turned into a measured probability, with the interval "
                "around it and a flag where the score falls outside what the curve has seen.",
                body,
            )
        )
        if outputs.csv_files:
            path = outdir / f"{stem}_probabilities.csv"
            table.to_csv(path, index=False)
            files.append(path)
    elif outputs.probabilities and not score_kind:
        warnings.append(f"no probability table: no fitted curve applies to {score_col!r}")

    if outputs.reliability and score_kind:
        from binderkit.calibration_plot import reliability_svg

        extras.append(
            (
                "The reference curve itself",
                "What the score-to-probability mapping used above actually looks like, "
                "measured on 1,320 published designs with wet-lab outcomes.",
                f"<figure>{reliability_svg(model, score_kind)}</figure>",
            )
        )

    extras.append(
        (
            "How this page was produced",
            "Which of your columns was read as what, what the tool decided for you, and "
            "the command that produces this page again.",
            _provenance_section(
                plan,
                warnings,
                score_col=score_col,
                score_kind=score_kind,
                input_name=input_name,
            ),
        )
    )

    html_path = html_path or (outdir / f"{stem}_report.html")
    report_html.render(
        report,
        scores,
        ordered,
        model,
        html_path,
        lead=_lead_html(report, plan),
        extras=extras,
    )
    files.append(html_path)

    plan_path: Path | None = None
    if outputs.plan:
        plan.record.score_col = score_col
        plan.record.score_kind = score_kind
        plan.columns = {
            **plan.columns,
            "score": score_col,
            **({"score_kind": score_kind} if score_kind else {}),
            **({"ordered": record.ordered_col} if record.ordered_col else {}),
            **({"outcome": record.outcome_col} if record.outcome_col else {}),
        }
        plan_path = plan.to_json(outdir / f"{stem}_plan.json")
        files.append(plan_path)

    return BundleResult(
        html=html_path,
        files=files,
        verdict=report.verdict,
        sections=[(title, section.verdict) for title, section in report.sections],
        headline=_VERDICT_LEAD.get(report.verdict, _VERDICT_LEAD[camp.PASS])[0],
        warnings=warnings,
        plan=plan_path,
    )
