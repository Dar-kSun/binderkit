"""Reading a campaign and judging it (`docs/SPEC_CAMPAIGN_REPORT.md` section 4.1).

**Declared position in the workflow: this runs after filtering and before
ordering.** It does not generate, fold, filter or rank. It takes a design table
that has already been filtered, together with whatever record exists of how,
and produces the thing the field has asked for in public and nobody ships: a
statement of what was filtered out, what the surviving hit rate is *conditional
on that filtering*, and what the ordered subset looks like it was selected on.

Why that last one matters. A hit rate quoted without its filtering is not
comparable to any other hit rate, and the filter record is the part that goes
missing. So this module does not rely on the record being complete. The
**selection fingerprint** reads the ordering back out of the score
distributions themselves, which works whether or not anyone wrote the filters
down.

What the fingerprint is not
---------------------------
It is an inference about a *table*, never a claim about a person
(`docs/SPEC_CAMPAIGN_REPORT.md` sections 5.6 and 7). Its output says what an
ordering is *consistent with*; it cannot distinguish a deliberate cut from a
correlated one, and when two score columns are correlated it says so rather
than picking a winner. Every phrase it emits is built in `_fingerprint_verdict`
and is worded to survive being read by the person whose campaign it describes.

Verdicts
--------
Every section ends in one of `PASS`, `CAUTION`, `STOP` or `UNAVAILABLE`, with
a reason built from the numbers. The rules are written down in this module
rather than decided in the renderer, so they can be read and argued with in
one place.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from binderkit import calibration as cal

log = logging.getLogger(__name__)

PASS = "pass"
CAUTION = "caution"
STOP = "stop"
UNAVAILABLE = "unavailable"

#: Worst-first, for rolling section verdicts up into an overall one.
_SEVERITY = {STOP: 3, CAUTION: 2, UNAVAILABLE: 1, PASS: 0}

#: Below this many measured outcomes, a hit rate's interval is too wide to
#: compare with anything, and saying so is more useful than printing it.
MIN_OUTCOMES_FOR_A_RATE = 10

#: A score column whose AUROC for predicting "ordered" clears this is
#: separating the ordered set well enough to be worth naming.
FINGERPRINT_STRONG = 0.90

#: Two columns whose AUROCs differ by less than this cannot be told apart as
#: explanations, so both are named and neither is called the cause.
FINGERPRINT_TIE = 0.03

#: Permutation replicates behind the fingerprint's null. The bar an AUROC has
#: to clear is **not** a constant: the fingerprint reports the *maximum* over
#: however many score columns a table happens to carry, and a maximum over
#: correlated candidates is biased upward. On four columns and forty ordered
#: designs, a purely random ordering reaches about 0.61 by chance, which a
#: fixed bar of 0.60 would have reported as a partial explanation. So the bar
#: is measured per table, by permuting the ordering and re-running the whole
#: selection inside each replicate -- the same correction
#: `stats.selection_corrected_bootstrap` applies to study 1's headline.
FINGERPRINT_PERMUTATIONS = 500
FINGERPRINT_NULL_SEED = 0

#: Percentile of the null maximum the observed best must clear, i.e. a
#: permutation p-value of 0.01 rather than the usual 0.05. The two errors here
#: are not symmetric. Missing a weak selection signal costs a sentence saying
#: the ordering is unexplained, which is the truthful fallback anyway. Falsely
#: announcing one puts "conditional on a selection only partly visible in this
#: table" into a report about a campaign where nothing of the kind happened,
#: and the person reading it cannot check. At the 95th percentile one random
#: ordering in twenty draws that sentence; at the 99th, one in a hundred.
FINGERPRINT_NULL_PERCENTILE = 99

#: Fraction of a campaign's scores that may fall outside the reference curve's
#: fitted range before the reference stops being able to speak to it.
MAX_OUT_OF_RANGE = 0.25


def worst(*verdicts: str) -> str:
    """The most severe of several verdicts."""
    return max(verdicts, key=lambda v: _SEVERITY.get(v, 0)) if verdicts else PASS


# --------------------------------------------------------------------------
# The record
# --------------------------------------------------------------------------


@dataclass
class FilterStage:
    """One filtering step, as recorded or as inferred from the table."""

    name: str
    column: str | None = None
    threshold: str | None = None
    n_in: int | None = None
    n_out: int | None = None
    #: True when the user wrote this stage down; False when it was recovered
    #: from the table. The distinction is printed, because an inferred stage is
    #: evidence about the data and a declared one is evidence about intent.
    declared: bool = True
    note: str | None = None

    @property
    def survival(self) -> float | None:
        """Fraction surviving the stage, or None when the counts are absent."""
        if self.n_in and self.n_out is not None and self.n_in > 0:
            return self.n_out / self.n_in
        return None


@dataclass
class CampaignRecord:
    """What the user told us about their campaign. Every field may be absent.

    A partial record is the normal case and is not an error: the point of the
    report is to be useful to someone who did not keep one, so missing fields
    become `unknown` in the ledger rather than a refusal to run.
    """

    campaign_id: str = "unnamed-campaign"
    target: str | None = None
    score_col: str | None = None
    ordered_col: str | None = None
    outcome_col: str | None = None
    score_kind: str | None = None
    base_rate: float | None = None
    n_generated: int | None = None
    stages: list[FilterStage] = field(default_factory=list)
    notes: str | None = None

    @classmethod
    def from_file(cls, path: Path | str) -> CampaignRecord:
        """Read a record from JSON or YAML.

        Raises
        ------
        ValueError
            On an unparseable file, naming the path, because a silently
            ignored record would produce a report that says "no filters
            declared" about a campaign that declared them.
        """
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        try:
            if p.suffix.lower() in (".yaml", ".yml"):
                import yaml

                payload = yaml.safe_load(text)
            else:
                payload = json.loads(text)
        except Exception as exc:  # noqa: BLE001 - report which file and why
            raise ValueError(f"could not parse {p}: {type(exc).__name__}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"{p} must contain a mapping at the top level")
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CampaignRecord:
        """Build a record from a parsed mapping, ignoring unknown keys."""
        stages = []
        for raw in payload.get("stages") or []:
            if not isinstance(raw, dict):
                continue
            stages.append(
                FilterStage(
                    name=str(raw.get("name") or raw.get("column") or "unnamed stage"),
                    column=raw.get("column"),
                    threshold=(None if raw.get("threshold") is None else str(raw["threshold"])),
                    n_in=raw.get("n_in"),
                    n_out=raw.get("n_out"),
                    declared=True,
                    note=raw.get("note"),
                )
            )
        return cls(
            campaign_id=str(payload.get("campaign_id") or "unnamed-campaign"),
            target=payload.get("target"),
            score_col=payload.get("score_col"),
            ordered_col=payload.get("ordered_col"),
            outcome_col=payload.get("outcome_col"),
            score_kind=payload.get("score_kind"),
            base_rate=payload.get("base_rate"),
            n_generated=payload.get("n_generated"),
            stages=stages,
            notes=payload.get("notes"),
        )


# --------------------------------------------------------------------------
# Section results
# --------------------------------------------------------------------------


@dataclass
class Section:
    """A report section's verdict and the sentence behind it."""

    verdict: str
    reason: str


@dataclass
class Ledger(Section):
    """The filter ledger: what entered each stage and what survived."""

    stages: list[FilterStage] = field(default_factory=list)
    n_in_table: int = 0
    n_ordered: int | None = None
    n_generated: int | None = None
    inconsistencies: list[str] = field(default_factory=list)

    @property
    def overall_survival(self) -> float | None:
        """Survivors as a fraction of everything generated, where known."""
        if self.n_generated and self.n_ordered is not None and self.n_generated > 0:
            return self.n_ordered / self.n_generated
        return None


@dataclass
class HitRate(Section):
    """The conditional hit rate, stated against the filtering that produced it."""

    n_measured: int = 0
    n_bound: int = 0
    rate: float = float("nan")
    lo: float = float("nan")
    hi: float = float("nan")
    reference_rate: float = float("nan")
    #: True when the interval excludes the reference campaign's rate.
    differs_from_reference: bool = False
    conditional_on: str = "an undescribed selection"


@dataclass
class ColumnFingerprint:
    """How well one score column explains which designs were ordered."""

    column: str
    auroc: float
    #: Lowest value of this column among ordered designs.
    implied_cut: float
    #: Fraction of designs at or above `implied_cut` that were ordered. 1.0
    #: means a clean threshold with nothing left behind.
    cut_purity: float
    #: True when the ordered set is exactly the top-K by this column.
    is_exact_top_k: bool
    median_ordered: float
    median_not_ordered: float
    #: AUROC once the best-explaining column is regressed out. A column that
    #: only looked informative because it correlates with the real cut falls to
    #: about 0.5 here.
    auroc_given_best: float = float("nan")
    declared: bool = False


@dataclass
class Fingerprint(Section):
    """What the ordering looks consistent with, inferred from the table alone."""

    columns: list[ColumnFingerprint] = field(default_factory=list)
    best: str | None = None
    #: Columns tied with the best one, which cannot be told apart from it.
    tied_with_best: list[str] = field(default_factory=list)
    declared_columns: list[str] = field(default_factory=list)
    n_ordered: int = 0
    n_total: int = 0
    #: High percentile of the best-of-all-columns AUROC under a random
    #: ordering of the same size. The bar the observed best has to clear.
    null_auroc_p95: float = float("nan")
    n_columns_screened: int = 0


@dataclass
class ReferenceComparison(Section):
    """Where this campaign's scores sit against the reference distribution."""

    n_scored: int = 0
    n_out_of_range: int = 0
    fitted_lo: float = float("nan")
    fitted_hi: float = float("nan")
    campaign_median: float = float("nan")
    reference_median: float = float("nan")
    #: Expected binder rate the reference curve gives this campaign's scores.
    reference_expected_rate: float = float("nan")
    target_is_measured: bool = False


@dataclass
class CampaignCalibration(Section):
    """Does the reference curve describe this campaign's measured outcomes?"""

    bins: list[dict[str, float]] = field(default_factory=list)
    n_measured: int = 0
    predicted_rate: float = float("nan")
    observed_rate: float = float("nan")
    observed_lo: float = float("nan")
    observed_hi: float = float("nan")
    covered: bool = False


@dataclass
class CampaignReport:
    """Everything the renderer needs, and the overall verdict."""

    record: CampaignRecord
    model_version: str
    score_col: str
    score_kind: str
    n_designs: int
    ledger: Ledger
    fingerprint: Fingerprint
    reference: ReferenceComparison
    hit_rate: HitRate
    calibration: CampaignCalibration
    caveats: list[str] = field(default_factory=list)

    @property
    def sections(self) -> list[tuple[str, Section]]:
        return [
            ("Filter ledger", self.ledger),
            ("Selection fingerprint", self.fingerprint),
            ("Against the reference", self.reference),
            ("Conditional hit rate", self.hit_rate),
            ("Calibration on this campaign", self.calibration),
        ]

    @property
    def verdict(self) -> str:
        """The worst section verdict. A report is as good as its weakest part."""
        return worst(*(s.verdict for _, s in self.sections))


# --------------------------------------------------------------------------
# Pieces
# --------------------------------------------------------------------------


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    """AUROC by the rank-sum identity, NaN when it is undefined."""
    ok = ~(np.isnan(s) | np.isnan(y))
    y, s = y[ok], s[ok]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(s).rank().to_numpy()
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _residualise(x: np.ndarray, on: np.ndarray) -> np.ndarray:
    """Residuals of `x` after a linear fit on `on`; NaN where either is absent."""
    ok = ~(np.isnan(x) | np.isnan(on))
    out = np.full(x.shape, np.nan, dtype=float)
    if ok.sum() < 3:
        return out
    a = np.vstack([on[ok], np.ones(int(ok.sum()))]).T
    coef, *_ = np.linalg.lstsq(a, x[ok], rcond=None)
    out[ok] = x[ok] - (a @ coef)
    return out


def numeric_score_columns(df: pd.DataFrame, exclude: set[str]) -> list[str]:
    """Numeric columns that could plausibly be a score, in table order.

    Columns that are constant carry no information about an ordering and are
    left out; so are identifier-looking ones, which would otherwise show up as
    perfect explanations of an ordering that was simply done in table order.
    """
    out = []
    for c in df.columns:
        if c in exclude:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().sum() < 10:
            continue
        if s.nunique(dropna=True) < 3:
            continue
        if str(c).lower() in ("rank", "index", "row", "id", "order", "n", "idx"):
            continue
        out.append(str(c))
    return out


def build_ledger(record: CampaignRecord, df: pd.DataFrame, ordered: np.ndarray | None) -> Ledger:
    """Resolve the declared stages against the table and check they add up.

    Where a stage names a column and a threshold but no counts, the counts are
    recovered from the table and the stage is marked inferred. Where the
    counts contradict each other -- more survivors than entrants, or a stage
    whose entrants do not match the previous stage's survivors -- that is
    recorded and the ledger stops, because a ledger that does not add up
    cannot support a conditional hit rate.
    """
    stages: list[FilterStage] = []
    problems: list[str] = []

    for st in record.stages:
        s = FilterStage(
            name=st.name,
            column=st.column,
            threshold=st.threshold,
            n_in=st.n_in,
            n_out=st.n_out,
            declared=True,
            note=st.note,
        )
        if s.n_out is None and s.column and s.column in df.columns and s.threshold:
            survivors = _apply_threshold(df[s.column], s.threshold)
            if survivors is not None:
                s.n_out = int(survivors.sum())
                s.n_in = s.n_in if s.n_in is not None else int(survivors.notna().sum())
                s.note = (s.note or "") + " counts recovered from the table"
                s.declared = True
        if s.n_in is not None and s.n_out is not None and s.n_out > s.n_in:
            problems.append(f"stage {s.name!r} records {s.n_out} survivors from {s.n_in} entrants")
        stages.append(s)

    for a, b in zip(stages, stages[1:], strict=False):
        if a.n_out is not None and b.n_in is not None and a.n_out != b.n_in:
            problems.append(f"{a.name!r} leaves {a.n_out} but {b.name!r} starts from {b.n_in}")

    n_ordered = int(ordered.sum()) if ordered is not None else None
    last_out = next((s.n_out for s in reversed(stages) if s.n_out is not None), None)
    if last_out is not None and last_out < len(df):
        problems.append(
            f"the last recorded stage leaves {last_out} designs but the table holds {len(df)}"
        )

    n_generated = record.n_generated or (stages[0].n_in if stages else None)

    if not stages:
        verdict, reason = (
            STOP,
            "No filter record. The hit rate below cannot be compared with anyone "
            "else's, because the population it is a rate over is not described. This "
            "is the gap the report exists to close, and closing it takes a record, "
            "not a computation.",
        )
    elif problems:
        verdict, reason = (
            STOP,
            f"The ledger does not add up ({len(problems)} inconsistency(s) below). "
            "A hit rate over a population whose size is in dispute means nothing.",
        )
    elif any(s.n_in is None or s.n_out is None for s in stages):
        verdict, reason = (
            CAUTION,
            "The record names the stages but not all of their counts, and the table "
            "did not supply the rest. The survival of each stage is what makes one "
            "campaign's rate comparable with another's.",
        )
    elif any(s.threshold is None for s in stages):
        verdict, reason = (
            CAUTION,
            "Some stages have no threshold recorded. A named stage without its cut "
            "says what was done but not how hard.",
        )
    else:
        verdict, reason = (
            PASS,
            f"{len(stages)} stage(s), each with a threshold and counts that add up. "
            "The hit rate below can be quoted with this ledger attached.",
        )

    return Ledger(
        verdict=verdict,
        reason=reason,
        stages=stages,
        n_in_table=len(df),
        n_ordered=n_ordered,
        n_generated=n_generated,
        inconsistencies=problems,
    )


def parse_threshold(threshold: str) -> tuple[str, float] | None:
    """Parse a textual threshold such as `">= 0.6"` into an operator and a value.

    Deliberately understands only the six comparisons and a bare number, which
    is read as `>=`. A record is not a place to execute arbitrary expressions,
    so nothing here evaluates the string: it is matched against a closed list
    and a threshold that does not match is returned as `None` for the caller to
    report as unparsed rather than guessed at.

    `binderkit.registry` uses this to check a contributed filter record without
    needing the table it was applied to, so the report and the registry agree
    on what a threshold is.

    Parameters
    ----------
    threshold
        The recorded threshold, for example `">= 0.6"`, `"< 120"` or `"0.6"`.

    Returns
    -------
    tuple of (str, float), or None
        The operator -- one of `>=`, `<=`, `==`, `!=`, `>`, `<` -- and the
        number it compares against. `None` when the string is not one of those
        forms.
    """
    text = str(threshold).strip()
    for op in (">=", "<=", "==", "!=", ">", "<"):
        if text.startswith(op):
            try:
                return op, float(text[len(op) :].strip())
            except ValueError:
                return None
    try:
        return ">=", float(text)
    except ValueError:
        return None


def _apply_threshold(series: pd.Series, threshold: str) -> pd.Series | None:
    """Evaluate a parsed threshold against a column, or None if unparseable."""
    parsed = parse_threshold(threshold)
    if parsed is None:
        return None
    op, value = parsed
    s = pd.to_numeric(series, errors="coerce")
    return {
        ">=": s >= value,
        "<=": s <= value,
        ">": s > value,
        "<": s < value,
        "==": s == value,
        "!=": s != value,
    }[op]


def _null_best_auroc(
    columns: list[str],
    df: pd.DataFrame,
    n_ordered: int,
    *,
    n_perm: int = FINGERPRINT_PERMUTATIONS,
    seed: int = FINGERPRINT_NULL_SEED,
) -> float:
    """The best-of-all-columns AUROC a *random* ordering of this size reaches.

    Re-runs the whole screen inside every permutation, so the returned bar
    covers the fact that the fingerprint reports a maximum over however many
    columns the table carries. One permutation is shared across columns per
    replicate, which preserves the correlation between them -- correlated
    candidates inflate a maximum less than independent ones, and assuming
    independence would set the bar too high.

    Computed from precomputed ranks rather than by re-sorting: AUROC under a
    permutation is a rank sum over a random subset, so five hundred replicates
    over a dozen columns is milliseconds.

    Returns
    -------
    float
        The `FINGERPRINT_NULL_PERCENTILE`th percentile of the null maximum, or
        NaN if it cannot be formed.
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    if n_ordered <= 0 or n_ordered >= n or not columns:
        return float("nan")

    prepared: list[tuple[np.ndarray, np.ndarray]] = []
    for c in columns:
        s = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        valid = np.flatnonzero(~np.isnan(s))
        if len(valid) < 4:
            continue
        ranks = pd.Series(s[valid]).rank().to_numpy()
        # Map row index -> position within this column's valid rows.
        lookup = np.full(n, -1, dtype=int)
        lookup[valid] = np.arange(len(valid))
        prepared.append((lookup, ranks))
    if not prepared:
        return float("nan")

    maxima = np.empty(n_perm)  # one entry per permuted ordering
    for b in range(n_perm):
        chosen = rng.choice(n, size=n_ordered, replace=False)
        best = 0.0
        for lookup, ranks in prepared:
            pos = lookup[chosen]
            pos = pos[pos >= 0]
            n_pos = len(pos)
            n_neg = len(ranks) - n_pos
            if n_pos == 0 or n_neg == 0:
                continue
            auroc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
            best = max(best, float(auroc))
        maxima[b] = best
    return float(np.percentile(maxima, FINGERPRINT_NULL_PERCENTILE))


def build_fingerprint(
    df: pd.DataFrame,
    ordered: np.ndarray | None,
    *,
    declared_columns: list[str],
    exclude: set[str],
) -> Fingerprint:
    """Infer what the ordered subset looks like it was selected on.

    For each numeric column: how well it separates ordered from unordered
    designs (AUROC), the cut its ordered values imply, how clean that cut is,
    and whether the ordered set is exactly the top K by it. The best column is
    then regressed out of every other, which is what distinguishes a real cut
    from a column that merely correlates with one.
    """
    if ordered is None or ordered.sum() == 0 or ordered.all():
        return Fingerprint(
            verdict=UNAVAILABLE,
            reason=(
                "No ordered subset is marked in the table, so there is no ordering to "
                "read back. Mark the designs you ordered with a boolean column and name "
                "it as `ordered_col`."
            ),
            n_ordered=int(ordered.sum()) if ordered is not None else 0,
            n_total=len(df),
        )

    y = ordered.astype(int)
    cols: list[ColumnFingerprint] = []
    for c in numeric_score_columns(df, exclude):
        s = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        auroc = _auroc(y, s)
        if not np.isfinite(auroc):
            continue
        ordered_vals = s[(y == 1) & ~np.isnan(s)]
        rest = s[(y == 0) & ~np.isnan(s)]
        if len(ordered_vals) == 0:
            continue
        cut = float(ordered_vals.min())
        above = s >= cut
        purity = float(y[above & ~np.isnan(s)].mean()) if above.any() else float("nan")
        exact = bool(np.isclose(purity, 1.0) and len(ordered_vals) + len(rest) > len(ordered_vals))
        cols.append(
            ColumnFingerprint(
                column=c,
                auroc=auroc,
                implied_cut=cut,
                cut_purity=purity,
                is_exact_top_k=exact,
                median_ordered=float(np.median(ordered_vals)),
                median_not_ordered=float(np.median(rest)) if len(rest) else float("nan"),
                declared=c in declared_columns,
            )
        )

    cols.sort(key=lambda r: -r.auroc)
    best = cols[0] if cols else None
    tied: list[str] = []
    if best is not None:
        best_s = pd.to_numeric(df[best.column], errors="coerce").to_numpy(dtype=float)
        for r in cols:
            if r.column == best.column:
                r.auroc_given_best = float("nan")
                continue
            s = pd.to_numeric(df[r.column], errors="coerce").to_numpy(dtype=float)
            r.auroc_given_best = _auroc(y, _residualise(s, best_s))
            if abs(r.auroc - best.auroc) < FINGERPRINT_TIE:
                tied.append(r.column)

    null_bar = _null_best_auroc([r.column for r in cols], df, int(y.sum()))
    verdict, reason = _fingerprint_verdict(
        best, tied, declared_columns, int(y.sum()), null_bar, len(cols)
    )
    return Fingerprint(
        verdict=verdict,
        reason=reason,
        columns=cols,
        best=best.column if best else None,
        tied_with_best=tied,
        declared_columns=declared_columns,
        n_ordered=int(y.sum()),
        n_total=len(df),
        null_auroc_p95=null_bar,
        n_columns_screened=len(cols),
    )


def _fingerprint_verdict(
    best: ColumnFingerprint | None,
    tied: list[str],
    declared: list[str],
    n_ordered: int,
    null_bar: float,
    n_screened: int,
) -> tuple[str, str]:
    """Turn the fingerprint into a verdict and a sentence.

    Every sentence here describes the **table**. None of them describes what
    anyone did or meant to do (`docs/SPEC_CAMPAIGN_REPORT.md` sections 5.6 and
    7): an ordering can look exactly like a threshold on a column nobody looked
    at, because that column correlates with one they did.
    """
    if best is None:
        return (
            CAUTION,
            "No numeric column in the table carries enough information to say what the "
            "ordering is consistent with.",
        )

    tie_note = (
        f" {', '.join(tied)} separate the ordered set about as well and cannot be told "
        "apart from it here."
        if tied
        else ""
    )
    shape = (
        f"an exact top-{n_ordered} cut at {best.implied_cut:.4g}"
        if best.is_exact_top_k
        else f"a cut near {best.implied_cut:.4g} ({100 * best.cut_purity:.0f}% of designs "
        "at or above it were ordered)"
    )

    if np.isfinite(null_bar) and best.auroc <= null_bar:
        return (
            CAUTION,
            f"The ordering is not explained by any score column present. The best, "
            f"`{best.column}`, separates ordered from unordered designs at AUROC "
            f"{best.auroc:.3f}, and a **random** ordering of the same size reaches "
            f"{null_bar:.3f} as the best of these {n_screened} columns in "
            f"{100 - FINGERPRINT_NULL_PERCENTILE}% of permutations, by chance alone. "
            "Something not in this table decided it -- a column that was dropped, a "
            "diversity rule, or a person. That is not a problem in itself, but it means "
            "the hit rate below is conditional on something nobody can see.",
        )

    if best.auroc >= FINGERPRINT_STRONG and best.declared:
        return (
            PASS,
            f"The ordering is consistent with {shape} on `{best.column}` (AUROC "
            f"{best.auroc:.3f}), which the record declares as a filter.{tie_note} The "
            "ledger and the table agree.",
        )

    if best.auroc >= FINGERPRINT_STRONG and not best.declared:
        undeclared = (
            "the record declares no filters at all"
            if not declared
            else f"the record declares {', '.join('`' + c + '`' for c in declared)} instead"
        )
        return (
            STOP,
            f"The ordering is consistent with {shape} on `{best.column}` (AUROC "
            f"{best.auroc:.3f}), and {undeclared}.{tie_note} Whatever the reason, the hit "
            "rate below is conditional on a selection this record does not describe, so "
            "it is not comparable with a rate reported over a differently selected pool. "
            "Add the stage to the record, or say in the report that the ordering was made "
            "on grounds the table cannot show.",
        )

    bar = (
        f" A random ordering of the same size clears {null_bar:.3f} as the best of these "
        f"{n_screened} columns only {100 - FINGERPRINT_NULL_PERCENTILE}% of the time, so "
        "this is above chance but short of a clean cut."
        if np.isfinite(null_bar)
        else ""
    )
    return (
        CAUTION,
        f"The ordering is partly explained by `{best.column}` (AUROC {best.auroc:.3f}), "
        f"consistent with {shape} applied loosely or alongside something else."
        f"{tie_note}{bar} The hit rate below is conditional on a selection only partly "
        "visible in this table.",
    )


def build_reference(
    model: cal.CalibrationModel,
    scores: np.ndarray,
    kind: str,
    target: str | None,
) -> ReferenceComparison:
    """Where this campaign's scores sit against the 1,320-design reference."""
    ok = ~np.isnan(scores)
    c = model.curve(kind)
    n_oor = int(np.sum(ok & ((scores < c.fitted_lo) | (scores > c.fitted_hi))))
    frac_oor = n_oor / max(int(ok.sum()), 1)
    p = cal.evaluate(np.asarray(c.knot_x), np.asarray(c.knot_p), scores[ok])
    ref_median = float(np.median(c.knot_x))
    measured = model.is_measured_target(target)

    if ok.sum() == 0:
        verdict, reason = STOP, "No design in this campaign has a usable score."
    elif frac_oor > MAX_OUT_OF_RANGE:
        verdict, reason = (
            STOP,
            f"{100 * frac_oor:.0f}% of this campaign's scores fall outside the range the "
            f"reference was fitted on ([{c.fitted_lo:.3f}, {c.fitted_hi:.3f}]). The "
            "reference cannot speak to this campaign; either the scores are on a "
            "different scale, or the pool is unlike anything measured.",
        )
    elif target is not None and not measured:
        verdict, reason = (
            CAUTION,
            f"{target!r} is not among the {model.n_targets} targets the reference was "
            "measured on, so every comparison below is an extrapolation to a target "
            f"unlike those. {n_oor} design(s) also fall outside the fitted score range.",
        )
    elif n_oor:
        verdict, reason = (
            CAUTION,
            f"{n_oor} of {int(ok.sum())} design(s) score outside the fitted range and are "
            "held flat at the nearest end rather than extrapolated.",
        )
    else:
        verdict, reason = (
            PASS,
            f"All {int(ok.sum())} scored designs lie inside the range the reference was "
            "fitted on, so the comparison below is interpolation rather than "
            "extrapolation.",
        )

    return ReferenceComparison(
        verdict=verdict,
        reason=reason,
        n_scored=int(ok.sum()),
        n_out_of_range=n_oor,
        fitted_lo=c.fitted_lo,
        fitted_hi=c.fitted_hi,
        campaign_median=float(np.median(scores[ok])) if ok.any() else float("nan"),
        reference_median=ref_median,
        reference_expected_rate=float(np.mean(p)) if len(p) else float("nan"),
        target_is_measured=measured,
    )


def build_hit_rate(
    outcomes: np.ndarray | None,
    ordered: np.ndarray | None,
    model: cal.CalibrationModel,
    ledger: Ledger,
    fingerprint: Fingerprint,
) -> HitRate:
    """The hit rate among measured designs, stated against its filtering.

    The verdict is about whether the number *means* anything, not about whether
    it is good: a high rate over an undescribed selection is less useful than a
    low rate over a described one.
    """
    conditional_on = _conditional_phrase(ledger, fingerprint)
    if outcomes is None:
        return HitRate(
            verdict=UNAVAILABLE,
            reason=(
                "No outcome column, so there is no hit rate. The ledger and the "
                "fingerprint above are reported regardless, and are the parts that are "
                "useful before the assay comes back."
            ),
            reference_rate=model.base_rate,
            conditional_on=conditional_on,
        )

    mask = ~np.isnan(outcomes)
    if ordered is not None and ordered.any():
        mask = mask & ordered
    n = int(mask.sum())
    k = int(np.nansum(outcomes[mask])) if n else 0
    rate = k / n if n else float("nan")
    lo, hi = cal.wilson_interval(k, n)
    ref = model.base_rate
    differs = bool(n and (hi < ref or lo > ref))

    if n < MIN_OUTCOMES_FOR_A_RATE:
        verdict = STOP
        reason = (
            f"{n} measured outcome(s) is too few for a rate: the 95% interval runs "
            f"{lo:.2f} to {hi:.2f}, which is consistent with almost anything. Reported "
            "as a count, not a rate."
        )
    elif ledger.verdict == STOP or fingerprint.verdict == STOP:
        verdict = STOP
        reason = (
            f"{k} of {n} bound ({100 * rate:.1f}%, 95% CI {100 * lo:.1f}-{100 * hi:.1f}%), "
            f"conditional on {conditional_on}. **This rate is not comparable with any "
            "other published rate**, because the selection it is a rate over is not "
            "described. Fix the section above and this number becomes quotable."
        )
    elif differs:
        direction = "above" if rate > ref else "below"
        verdict = CAUTION if rate > ref else PASS
        reason = (
            f"{k} of {n} bound ({100 * rate:.1f}%, 95% CI {100 * lo:.1f}-{100 * hi:.1f}%), "
            f"conditional on {conditional_on}. That is {direction} the reference "
            f"campaign's {100 * ref:.1f}% and the interval excludes it. The reference "
            "pool was itself pre-screened, so a rate above it is a statement about two "
            "different filterings, not about two different design methods."
        )
    else:
        verdict = PASS
        reason = (
            f"{k} of {n} bound ({100 * rate:.1f}%, 95% CI {100 * lo:.1f}-{100 * hi:.1f}%), "
            f"conditional on {conditional_on}. The interval includes the reference "
            f"campaign's {100 * ref:.1f}%, so the two **cannot be distinguished at this "
            "sample size**."
        )

    return HitRate(
        verdict=verdict,
        reason=reason,
        n_measured=n,
        n_bound=k,
        rate=rate,
        lo=lo,
        hi=hi,
        reference_rate=ref,
        differs_from_reference=differs,
        conditional_on=conditional_on,
    )


def _conditional_phrase(ledger: Ledger, fingerprint: Fingerprint) -> str:
    """The clause every hit rate in this report is quoted with."""
    parts = []
    for s in ledger.stages:
        if s.threshold and s.column:
            parts.append(f"{s.column} {s.threshold}")
        elif s.threshold:
            parts.append(f"{s.name} {s.threshold}")
        else:
            parts.append(s.name)
    if parts:
        return "; ".join(parts)
    if fingerprint.best and fingerprint.verdict in (STOP, CAUTION):
        return f"an undeclared selection consistent with a cut on {fingerprint.best}"
    return "an undescribed selection"


def build_campaign_calibration(
    model: cal.CalibrationModel,
    scores: np.ndarray,
    outcomes: np.ndarray | None,
    kind: str,
    ordered: np.ndarray | None,
) -> CampaignCalibration:
    """Does the reference curve describe what this campaign actually measured?

    A campaign with outcomes is a chance to test the reference rather than only
    consume it. Deliberately coarse: the comparison is the predicted mean rate
    against the observed one with a Wilson interval, plus per-band counts. A
    campaign of a few hundred designs cannot support a full reliability curve,
    and drawing one would invite reading structure into four points.
    """
    if outcomes is None:
        return CampaignCalibration(
            verdict=UNAVAILABLE,
            reason="No outcomes, so the reference curve cannot be checked against this campaign.",
        )
    mask = ~np.isnan(outcomes) & ~np.isnan(scores)
    if ordered is not None and ordered.any():
        mask = mask & ordered
    n = int(mask.sum())
    if n < MIN_OUTCOMES_FOR_A_RATE:
        return CampaignCalibration(
            verdict=STOP,
            reason=f"{n} measured outcome(s) with a score: too few to check a calibration.",
            n_measured=n,
        )

    c = model.curve(kind)
    p = cal.evaluate(np.asarray(c.knot_x), np.asarray(c.knot_p), scores[mask])
    y = outcomes[mask]
    predicted = float(np.mean(p))
    observed = float(np.mean(y))
    lo, hi = cal.wilson_interval(int(y.sum()), n)
    covered = bool(lo <= predicted <= hi)

    bins = []
    for level in np.unique(np.round(p, 9)):
        m = np.round(p, 9) == level
        k = int(y[m].sum())
        blo, bhi = cal.wilson_interval(k, int(m.sum()))
        bins.append(
            {
                "predicted": float(level),
                "n": int(m.sum()),
                "observed": k / int(m.sum()),
                "obs_lo": blo,
                "obs_hi": bhi,
            }
        )

    if covered:
        verdict = PASS
        reason = (
            f"The reference curve predicts {100 * predicted:.1f}% for this campaign's "
            f"scores; {100 * observed:.1f}% bound (95% CI {100 * lo:.1f}-"
            f"{100 * hi:.1f}%, n={n}). The prediction falls inside the interval, so the "
            "reference is consistent with this campaign."
        )
    else:
        verdict = CAUTION
        direction = "over" if predicted > observed else "under"
        reason = (
            f"The reference curve predicts {100 * predicted:.1f}% for this campaign's "
            f"scores; {100 * observed:.1f}% bound (95% CI {100 * lo:.1f}-"
            f"{100 * hi:.1f}%, n={n}). The reference {direction}-predicts this campaign "
            "and the interval excludes it. Expect `select`'s expectations to be "
            f"{direction}-stated here by roughly the same factor, and treat a base rate "
            "from this campaign's own history as better evidence than the reference."
        )
    return CampaignCalibration(
        verdict=verdict,
        reason=reason,
        bins=bins,
        n_measured=n,
        predicted_rate=predicted,
        observed_rate=observed,
        observed_lo=lo,
        observed_hi=hi,
        covered=covered,
    )


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def read_flag_column(df: pd.DataFrame, name: str | None) -> np.ndarray | None:
    """Read a boolean-ish column, accepting 0/1, true/false and yes/no.

    Public because the report command needs the same reading of the `ordered`
    column that the analysis used; two readings of one column would be a quiet
    way for the figure and the verdict to disagree.
    """
    if not name or name not in df.columns:
        return None
    s = df[name]
    if s.dtype == bool:
        return s.to_numpy()
    lowered = s.astype(str).str.strip().str.lower()
    truthy = {"true", "1", "yes", "y", "t"}
    falsy = {"false", "0", "no", "n", "f", "", "nan", "none"}
    if set(lowered.unique()) <= truthy | falsy:
        return lowered.isin(truthy).to_numpy()
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(bool).to_numpy()


def _outcome_column(df: pd.DataFrame, name: str | None) -> np.ndarray | None:
    """Read outcomes as 0/1 with NaN for unmeasured.

    An unmeasured design must not become a failure: that would turn every
    design nobody tested into evidence against the method.
    """
    if not name or name not in df.columns:
        return None
    s = df[name]
    if s.dtype == bool:
        return s.astype(float).to_numpy()
    lowered = s.astype(str).str.strip().str.lower()
    out = np.full(len(s), np.nan)
    out[lowered.isin({"true", "1", "yes", "y", "t", "bound", "binder"})] = 1.0
    out[lowered.isin({"false", "0", "no", "n", "f", "not_bound", "non-binder"})] = 0.0
    if np.isnan(out).all():
        numeric = pd.to_numeric(s, errors="coerce")
        out = np.where(numeric.isna(), np.nan, (numeric > 0).astype(float))
    return out


def analyse(
    df: pd.DataFrame,
    record: CampaignRecord,
    model: cal.CalibrationModel,
    *,
    score_col: str,
    score_kind: str,
) -> CampaignReport:
    """Build the whole report from a table, a record and the reference model."""
    scores = pd.to_numeric(df[score_col], errors="coerce").to_numpy(dtype=float)
    ordered = read_flag_column(df, record.ordered_col)
    outcomes = _outcome_column(df, record.outcome_col)

    declared_columns = [s.column for s in record.stages if s.column]
    exclude = {c for c in (record.ordered_col, record.outcome_col) if c}

    ledger = build_ledger(record, df, ordered)
    fingerprint = build_fingerprint(df, ordered, declared_columns=declared_columns, exclude=exclude)
    reference = build_reference(model, scores, score_kind, record.target)
    hit_rate = build_hit_rate(outcomes, ordered, model, ledger, fingerprint)
    campaign_cal = build_campaign_calibration(model, scores, outcomes, score_kind, ordered)

    caveats = cal.caveats(
        model,
        command="report",
        kind=score_kind,
        target=record.target,
        base_rate=record.base_rate,
        n_out_of_range=reference.n_out_of_range,
        n_missing=int(np.isnan(scores).sum()),
    )
    caveats.append(
        "THE FINGERPRINT IS AN INFERENCE, NOT A DISCLOSURE. It reads the ordering back out "
        "of the score distributions in this table. It says what an ordering is consistent "
        "with; it cannot distinguish a deliberate cut from a correlated one, it cannot see "
        "a column that is not here, and it says nothing about anyone's conduct."
    )
    return CampaignReport(
        record=record,
        model_version=model.version,
        score_col=score_col,
        score_kind=score_kind,
        n_designs=len(df),
        ledger=ledger,
        fingerprint=fingerprint,
        reference=reference,
        hit_rate=hit_rate,
        calibration=campaign_cal,
        caveats=caveats,
    )
