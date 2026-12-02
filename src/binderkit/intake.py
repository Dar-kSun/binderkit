"""Getting a stranger's table in, and proposing a plan for it (`docs/EASY_START.md`).

Three jobs, in the order a user meets them.

1. **Read the file they actually have.** Not `designs.csv` with the column
   names this repo happens to use: a CSV with semicolons because it came out of
   Excel in a European locale, a tab-separated export, a sheet from a
   spreadsheet, a Parquet file from a pipeline. `read_table` sniffs the
   delimiter, tidies the header and *reports every change it made*, because a
   reader that silently repairs its input is a reader you cannot debug.

2. **Propose what each column is**, by handing the table to
   `binderkit.schema`.

3. **Propose where they filtered.** This is the part the field says nobody
   records (`docs/SPEC_CAMPAIGN_REPORT.md` section 1), and asking somebody to
   write a JSON file from memory is why. A filtered column leaves a mark in the
   table: the values stop dead at the threshold instead of tapering off. So
   `suggest_stages` looks for that mark and offers what it finds as a question
   -- *did you cut here?* -- which is a far easier thing to answer than a blank
   file.

The honesty line in this module is the same one `FilterStage.declared` draws.
A suggestion is **evidence about the table**. Only a human saying "yes, I cut
there" makes it a declaration about the campaign, and only declarations enter
the ledger. Nothing here writes a stage into a record by itself; see
`docs/LIMITATIONS.md`.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from binderkit import campaign as camp
from binderkit import schema

log = logging.getLogger(__name__)

#: Extensions `read_table` will open, with how.
CSV_LIKE = (".csv", ".tsv", ".tab", ".txt", ".dat")
EXCEL_LIKE = (".xlsx", ".xlsm", ".xls")
PARQUET_LIKE = (".parquet", ".pq")

#: A table with fewer rows than this cannot support any of the report's
#: statistics. It is still read, and the report still says so section by
#: section, but the intake warns up front rather than at the end.
MIN_USEFUL_ROWS = 20


class IntakeError(ValueError):
    """A file this module cannot read, with the reason in the message.

    A `ValueError` so that the CLI's own handler reports it as a message
    without a traceback, the same as every other bad-input refusal.
    """


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


@dataclass
class Reading:
    """What was read, and everything the reader changed on the way in."""

    path: str
    n_rows: int
    n_columns: int
    #: `csv`, `excel`, `parquet` or `json`.
    format: str
    delimiter: str | None = None
    #: Human-readable notes: a renamed header, a dropped empty column, the
    #: delimiter that was guessed. Shown to the user, and carried into the plan.
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        delim = f", delimiter {self.delimiter!r}" if self.delimiter else ""
        return f"{self.n_rows:,} rows x {self.n_columns} columns ({self.format}{delim})"


def _sniff_delimiter(sample: str, suffix: str) -> tuple[str, str]:
    """Guess a delimiter, and say how it was guessed.

    `csv.Sniffer` is the standard library's answer and is right on ordinary
    exports. When it fails -- it raises on a single-column file, among others
    -- the fallback counts candidate characters in the header line, which is
    what a person does by eye.
    """
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return dialect.delimiter, "guessed by csv.Sniffer"
    except csv.Error:
        header = sample.splitlines()[0] if sample.splitlines() else ""
        counts = {d: header.count(d) for d in (",", ";", "\t", "|")}
        best = max(counts, key=lambda d: counts[d])
        if counts[best] > 0:
            return best, f"counted {counts[best]} of them in the header line"
        default = "\t" if suffix in (".tsv", ".tab") else ","
        return default, "nothing to go on, so the extension's usual delimiter"


def _tidy_columns(df: pd.DataFrame, reading: Reading) -> pd.DataFrame:
    """Strip, de-duplicate and drop junk headers, recording every change.

    Spreadsheet exports arrive with a trailing unnamed column, headers with
    newlines in them, and sometimes two columns of the same name. Each is fixed
    and each fix is written into `reading.notes`.
    """
    renames: dict[Any, str] = {}
    for col in df.columns:
        clean = " ".join(str(col).replace("﻿", "").split())
        if clean != str(col):
            renames[col] = clean
    if renames:
        df = df.rename(columns=renames)
        reading.notes.append(f"tidied {len(renames)} header(s) with stray whitespace")

    empty = [
        c
        for c in df.columns
        if df[c].isna().all() or (str(c).lower().startswith("unnamed") and df[c].isna().all())
    ]
    if empty:
        df = df.drop(columns=empty)
        reading.notes.append(f"dropped {len(empty)} empty column(s): {', '.join(map(str, empty))}")

    seen: dict[str, int] = {}
    final: list[str] = []
    collisions = 0
    for col in df.columns:
        name = str(col)
        if name in seen:
            seen[name] += 1
            collisions += 1
            final.append(f"{name}.{seen[name]}")
        else:
            seen[name] = 0
            final.append(name)
    if collisions:
        df.columns = final
        reading.notes.append(
            f"{collisions} duplicate header(s) numbered, so each column can be named"
        )
    return df


def read_table(
    source: Path | str | bytes, *, name: str | None = None
) -> tuple[pd.DataFrame, Reading]:
    """Read a design table in whatever shape it arrived in.

    Parameters
    ----------
    source
        A path, or the file's bytes when it came from an upload.
    name
        The original filename, required when `source` is bytes, because the
        extension decides how it is read.

    Raises
    ------
    IntakeError
        When the format is not one of the supported ones, when an optional
        dependency for it is missing, or when the file parses to nothing. The
        message names the file and what to do instead.
    """
    label = name or (str(source) if not isinstance(source, bytes) else "<upload>")
    suffix = Path(label).suffix.lower()
    raw: bytes
    if isinstance(source, bytes):
        raw = source
    else:
        p = Path(source)
        if not p.is_file():
            raise IntakeError(f"no such file: {p}")
        raw = p.read_bytes()
    if not raw.strip():
        raise IntakeError(f"{label} is empty")

    if suffix in EXCEL_LIKE:
        try:
            df = pd.read_excel(io.BytesIO(raw))
        except ImportError as exc:
            raise IntakeError(
                f"{label} is a spreadsheet, and reading one needs `openpyxl`, which this "
                "package does not require. Either `pip install openpyxl`, or save the "
                "sheet as CSV and pass that: both give the same table."
            ) from exc
        except Exception as exc:  # noqa: BLE001 - report the parse failure plainly
            raise IntakeError(f"could not read {label}: {type(exc).__name__}: {exc}") from exc
        reading = Reading(path=label, n_rows=len(df), n_columns=len(df.columns), format="excel")
        reading.notes.append("read the first sheet of the workbook")
    elif suffix in PARQUET_LIKE:
        try:
            df = pd.read_parquet(io.BytesIO(raw))
        except Exception as exc:  # noqa: BLE001
            raise IntakeError(f"could not read {label}: {type(exc).__name__}: {exc}") from exc
        reading = Reading(path=label, n_rows=len(df), n_columns=len(df.columns), format="parquet")
    elif suffix == ".json":
        try:
            payload = json.loads(raw.decode("utf-8-sig"))
            df = pd.DataFrame(payload if isinstance(payload, list) else payload.get("designs", []))
        except Exception as exc:  # noqa: BLE001
            raise IntakeError(f"could not read {label}: {type(exc).__name__}: {exc}") from exc
        reading = Reading(path=label, n_rows=len(df), n_columns=len(df.columns), format="json")
        reading.notes.append("read a list of records")
    else:
        if suffix and suffix not in CSV_LIKE:
            log.warning("%s has an unfamiliar extension; reading it as text", label)
        text = raw.decode("utf-8-sig", errors="replace")
        delimiter, how = _sniff_delimiter(text[:65536], suffix)
        try:
            df = pd.read_csv(io.StringIO(text), sep=delimiter, engine="python")
        except Exception as exc:  # noqa: BLE001
            raise IntakeError(f"could not read {label}: {type(exc).__name__}: {exc}") from exc
        reading = Reading(
            path=label,
            n_rows=len(df),
            n_columns=len(df.columns),
            format="csv",
            delimiter=delimiter,
        )
        reading.notes.append(f"delimiter {delimiter!r}: {how}")
        if suffix not in CSV_LIKE and suffix:
            reading.notes.append(f"{suffix!r} is not a familiar extension; read as delimited text")

    df = _tidy_columns(df, reading)
    reading.n_rows, reading.n_columns = len(df), len(df.columns)
    if df.empty:
        raise IntakeError(f"{label} parsed to zero rows")
    if len(df.columns) < 2:
        reading.warnings.append(
            f"only one column was found ({df.columns[0]!r}), which usually means the "
            "delimiter was guessed wrong. Check the file, or save it as a plain CSV."
        )
    if len(df) < MIN_USEFUL_ROWS:
        reading.warnings.append(
            f"{len(df)} rows is below the {MIN_USEFUL_ROWS} the report's statistics need. "
            "It will run, and each section will say what it could not compute."
        )
    log.info("read %s: %s", label, reading.summary())
    return df, reading


# --------------------------------------------------------------------------
# Suggesting the filter stages
# --------------------------------------------------------------------------

#: The "nice" step sizes a human picks a threshold on. A cut is announced only
#: when the boundary sits on one of these, at a step *coarser* than the spacing
#: of the data near that boundary -- which is what makes hitting it surprising.
NICE_STEPS = (
    0.01,
    0.02,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
)

#: How close to the round number the boundary must sit, in units of the local
#: spacing of the values near it. Three, because a threshold's surviving
#: minimum lands about one spacing above the cut by construction -- the cut
#: removed everything below, so the nearest survivor is the next value along --
#: and those gaps are exponential, so one in twenty of them is past three.
MAX_GAP_SPACINGS = 3.0

#: How much coarser than that spacing the round step must be. This is what
#: makes the match evidence rather than arithmetic: a boundary accepted within
#: three spacings of a multiple of `step` would land there by chance with
#: probability about `6 * spacing / step`, so sixteen puts that at about one in
#: three before the taper test, and the reported strength is its reciprocal.
MIN_STEP_SPACINGS = 16.0

#: Fraction of the column's range counted as "at the edge" when measuring
#: whether values pile against a boundary.
EDGE_WIDTH = 0.04

#: Least mass the edge band may hold, relative to the band beside it, before
#: the distribution is called tapered rather than cut. Half, which sounds
#: lenient and is not: an unfiltered tail holds a small fraction of the band
#: inside it -- a normal tail about a tenth -- while a truncated edge holds
#: roughly as much. Measured over synthetic campaigns, half catches 95% of
#: real cuts against 4% of column edges in tables where nothing was filtered;
#: at 0.9 the false rate halves but one real cut in five is missed, and a
#: missed cut leaves the user with the blank form this feature exists to
#: replace.
EDGE_RATIO = 0.5

#: No suggestion is offered on a column with fewer values than this: the edge
#: test is a statement about the shape of a distribution.
MIN_ROWS_FOR_A_SUGGESTION = 40

#: At most this many suggestions are offered. Six questions is a form someone
#: fills in; twenty is a form they abandon.
MAX_SUGGESTIONS = 6


@dataclass
class StageSuggestion:
    """A filter stage the table looks like it went through, offered as a question.

    This is **not** a finding about the campaign. It says the values of one
    column stop just above a round number instead of tapering off, which is
    what a threshold leaves behind -- and also what a pipeline's own internal
    limit, a clipped metric or a coincidence leaves behind. The user confirms
    or rejects it; only a confirmed suggestion becomes a declared stage.
    """

    column: str
    threshold: str
    n_in: int | None
    n_out: int | None
    #: The sentence shown beside the checkbox.
    evidence: str
    #: Bigger is more surprising; used only to order and trim the list.
    strength: float = 0.0

    @property
    def confidence(self) -> str:
        return schema.STRONG if self.strength >= 6.0 else schema.WEAK

    def to_stage(self, *, confirmed_by_user: bool) -> camp.FilterStage:
        """Turn this into a ledger stage. Only ever called on confirmation."""
        return camp.FilterStage(
            name=f"{self.column} {self.threshold}",
            column=self.column,
            threshold=self.threshold,
            n_in=self.n_in,
            n_out=self.n_out,
            declared=confirmed_by_user,
            note=(
                "confirmed by the user from a suggested threshold"
                if confirmed_by_user
                else "inferred from the table, not confirmed by anyone"
            ),
        )


def _local_spacing(values: np.ndarray, *, at_low_end: bool) -> float:
    """How finely the values are spaced near the boundary being tested.

    The mean gap between the distinct values nearest the edge. This is the
    scale a coincidence works on: if the data near the edge is spaced 0.01
    apart, the lowest value landing within 0.001 of a round number is luck
    worth noting. The mean rather than the median, because these gaps are
    exponential and the distance from a real cut to its nearest survivor is one
    *mean* gap; and distinct values rather than a percentile, because a boundary
    with many designs sitting exactly on it -- an integer column, a clipped
    metric -- would otherwise measure as zero spacing and be skipped, and that
    is the case with the most evidence of a cut, not the least.
    """
    unique = np.unique(values)
    if len(unique) < 2:
        return 0.0
    k = max(3, int(0.05 * len(unique)))
    edge = unique[:k] if at_low_end else unique[-k:]
    gaps = np.diff(edge)
    return float(np.mean(gaps)) if gaps.size else 0.0


def _edge_counts(values: np.ndarray, *, at_low_end: bool) -> tuple[int, int]:
    """How many designs sit in the extreme band, and in the band next to it."""
    lo, hi = float(values.min()), float(values.max())
    span = hi - lo
    if span <= 0:
        return 0, 0
    width = span * EDGE_WIDTH
    if at_low_end:
        first = ((values >= lo) & (values < lo + width)).sum()
        second = ((values >= lo + width) & (values < lo + 2 * width)).sum()
    else:
        first = ((values <= hi) & (values > hi - width)).sum()
        second = ((values <= hi - width) & (values > hi - 2 * width)).sum()
    return int(first), int(second)


def _looks_cut(first: int, second: int) -> bool:
    """True when the edge band is not far emptier than the one beside it."""
    if second <= 0:
        return False
    return first >= EDGE_RATIO * second


def _round_boundary(boundary: float, spacing: float, *, at_low_end: bool) -> tuple[float, float]:
    """The roundest number the boundary sits on, and how coarse that step is.

    Returns `(threshold, step)`, or `(nan, 0)` when the boundary does not sit
    on any step coarser than the data's own spacing. Only steps coarser than
    the spacing are considered: on data spaced 0.1 apart, landing on a multiple
    of 0.01 is not evidence of anything.
    """
    best = (float("nan"), 0.0)
    if not np.isfinite(boundary) or spacing <= 0:
        return best
    for step in NICE_STEPS:
        if step < MIN_STEP_SPACINGS * spacing:
            continue
        candidate = (
            np.floor(boundary / step) * step if at_low_end else np.ceil(boundary / step) * step
        )
        if at_low_end and candidate == 0.0:
            continue  # ">= 0" is not a filter
        if abs(boundary - candidate) <= MAX_GAP_SPACINGS * spacing:
            best = (float(candidate), step)
    return best


def suggest_stages(
    df: pd.DataFrame,
    colmap: schema.ColumnMap | None = None,
    *,
    n_generated: int | None = None,
) -> list[StageSuggestion]:
    """Columns whose values stop just above a round number, offered as questions.

    Two pieces of evidence, both explainable in the interface:

    1. The lowest (or highest) value sits just on a round number -- at a step
       at least sixteen times coarser than the spacing of the data near it, so
       that landing there is unlikely by chance rather than guaranteed.
    2. There is about as much data against that boundary as just inside it.
       A column nobody cut tapers off instead, and fails this.

    `n_out` is the table's own row count, which is what the stage can honestly
    claim: the designs a filter removed are not in the file, so how many
    *entered* is unknowable from the table and the user is asked separately
    (`n_generated`).
    """
    skip = set()
    if colmap is not None:
        for name in ("ordered", "outcome", "design_id", "target"):
            col = colmap.column(name)
            if col:
                skip.add(col)

    out: list[StageSuggestion] = []
    if len(df) < MIN_ROWS_FOR_A_SUGGESTION:
        return out

    for col in df.columns:
        if col in skip or schema.is_sequence_column(col):
            continue
        values = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
        if len(values) < MIN_ROWS_FOR_A_SUGGESTION or len(np.unique(values)) < 10:
            continue

        for at_low_end in (True, False):
            boundary = float(values.min() if at_low_end else values.max())
            # A boundary at the scale's own limit is the scale, not a filter:
            # every confidence score stops at 1.
            if boundary in (0.0, 1.0, 100.0) and not at_low_end:
                continue
            if at_low_end and boundary == 0.0:
                continue
            spacing = _local_spacing(values, at_low_end=at_low_end)
            threshold, step = _round_boundary(boundary, spacing, at_low_end=at_low_end)
            if not np.isfinite(threshold) or step <= 0:
                continue
            first, second = _edge_counts(values, at_low_end=at_low_end)
            if not _looks_cut(first, second):
                continue
            op = ">=" if at_low_end else "<="
            # How unlikely the boundary is to have landed there by chance,
            # times how cut rather than tapered the edge looks. The first
            # factor is capped: a boundary on a multiple of 50 is rarer than
            # one on a multiple of 2, but not so much rarer that it should
            # outrank a clean cut on a finely spaced score column.
            strength = min(step / (6 * spacing), 25.0) * min(first / max(second, 1), 2.0)
            out.append(
                StageSuggestion(
                    column=str(col),
                    threshold=f"{op} {threshold:g}",
                    n_in=n_generated,
                    n_out=int(len(values)),
                    evidence=(
                        f"{col!r} stops at {boundary:g} and goes no further, which sits on "
                        f"{threshold:g} -- a multiple of {step:g}, where the values near "
                        f"that edge are only {spacing:.3g} apart, so landing there is "
                        f"about a 1-in-{max(1, round(step / (6 * spacing)))} coincidence. "
                        f"{first} design(s) sit against that edge against {second} in the "
                        "band beside it, which is what a cut leaves behind; a column "
                        "nobody cut tapers off instead."
                    ),
                    strength=float(strength),
                )
            )
    out.sort(key=lambda s: (-s.strength, s.column))
    return out[:MAX_SUGGESTIONS]


# --------------------------------------------------------------------------
# The plan
# --------------------------------------------------------------------------

PLAN_SCHEMA = "binderkit-plan/1"


@dataclass
class Outputs:
    """What the user asked to get back. Every piece is optional but the report."""

    report: bool = True
    #: Well budget for the order sheet, or None for no order sheet.
    order_sheet: int | None = None
    probabilities: bool = False
    reliability: bool = True
    #: Write the plan beside the result, so the run can be repeated.
    plan: bool = True
    #: Also write the tables as CSV files beside the page.
    csv_files: bool = True

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Outputs:
        wells = payload.get("order_sheet")
        return cls(
            report=bool(payload.get("report", True)),
            order_sheet=(int(wells) if wells else None),
            probabilities=bool(payload.get("probabilities", False)),
            reliability=bool(payload.get("reliability", True)),
            plan=bool(payload.get("plan", True)),
            csv_files=bool(payload.get("csv_files", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "report": self.report,
            "order_sheet": self.order_sheet,
            "probabilities": self.probabilities,
            "reliability": self.reliability,
            "plan": self.plan,
            "csv_files": self.csv_files,
        }


@dataclass
class Plan:
    """Everything needed to produce a result, in one reviewable file.

    A plan is the record `binderkit report --record` already reads, plus the
    column mapping and the chosen outputs. Keeping it one file rather than
    three means the thing the guided page writes is the same thing the command
    line reads, and a run is repeatable by someone who never opened the page.
    """

    record: camp.CampaignRecord
    columns: dict[str, str] = field(default_factory=dict)
    outputs: Outputs = field(default_factory=Outputs)
    #: Suggestions that were offered and *not* taken, kept so the report can
    #: say what the user declined rather than losing it.
    declined: list[dict[str, Any]] = field(default_factory=list)
    reading: list[str] = field(default_factory=list)
    #: One line per field saying which column was read as it and on what
    #: evidence. Carried into the report, so a reader who was not there can see
    #: whether the tool read the table the way the user meant it.
    mapping_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        rec = self.record
        return {
            "schema": PLAN_SCHEMA,
            "campaign_id": rec.campaign_id,
            "target": rec.target,
            "score_col": rec.score_col,
            "score_kind": rec.score_kind,
            "ordered_col": rec.ordered_col,
            "outcome_col": rec.outcome_col,
            "base_rate": rec.base_rate,
            "n_generated": rec.n_generated,
            "notes": rec.notes,
            "stages": [
                {
                    "name": s.name,
                    "column": s.column,
                    "threshold": s.threshold,
                    "n_in": s.n_in,
                    "n_out": s.n_out,
                    "note": s.note,
                }
                for s in rec.stages
            ],
            "columns": self.columns,
            "outputs": self.outputs.to_dict(),
            "declined_suggestions": self.declined,
            "reading": self.reading,
            "mapping_notes": self.mapping_notes,
        }

    def to_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Plan:
        record = camp.CampaignRecord.from_dict(payload)
        columns = dict(payload.get("columns") or {})
        # A `columns` block may carry the mapping under canonical field names.
        # Those win over the top-level keys only where the top level is silent,
        # so an edited file always beats a generated one.
        record.score_col = record.score_col or columns.get("score")
        record.score_kind = record.score_kind or columns.get("score_kind")
        record.ordered_col = record.ordered_col or columns.get("ordered")
        record.outcome_col = record.outcome_col or columns.get("outcome")
        record.target = record.target or columns.get("target")
        return cls(
            record=record,
            columns=columns,
            outputs=Outputs.from_dict(payload.get("outputs") or {}),
            declined=list(payload.get("declined_suggestions") or []),
            reading=list(payload.get("reading") or []),
            mapping_notes=list(payload.get("mapping_notes") or []),
        )

    @classmethod
    def from_file(cls, path: Path | str) -> Plan:
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        try:
            if p.suffix.lower() in (".yaml", ".yml"):
                import yaml

                payload = yaml.safe_load(text)
            else:
                payload = json.loads(text)
        except Exception as exc:  # noqa: BLE001 - name the file and the reason
            raise IntakeError(f"could not parse {p}: {type(exc).__name__}: {exc}") from exc
        if not isinstance(payload, dict):
            raise IntakeError(f"{p} must contain a mapping at the top level")
        return cls.from_dict(payload)


def propose_plan(
    df: pd.DataFrame,
    reading: Reading,
    available_curves: list[str] | None = None,
    *,
    campaign_id: str | None = None,
) -> tuple[Plan, schema.ColumnMap, list[StageSuggestion]]:
    """Propose a whole plan for a table: the mapping, the stages, the outputs.

    The proposed plan carries **no stages**. Suggestions are returned beside
    it, for a human to confirm, because a stage in a ledger is a claim about
    what somebody did.
    """
    colmap = schema.propose(df, available_curves or [])
    suggestions = suggest_stages(df, colmap)
    record = camp.CampaignRecord(
        campaign_id=campaign_id or Path(reading.path).stem or "unnamed-campaign",
        target=colmap.column("target") and _single_target(df, colmap.column("target")),
        score_col=colmap.column("score"),
        score_kind=colmap.matches["score"].curve if "score" in colmap.matches else None,
        ordered_col=colmap.column("ordered"),
        outcome_col=colmap.column("outcome"),
    )
    outputs = Outputs(
        report=True,
        order_sheet=None,
        probabilities=False,
        reliability=True,
    )
    plan = Plan(
        record=record,
        columns=colmap.to_dict(),
        outputs=outputs,
        reading=[*reading.notes, *reading.warnings],
        mapping_notes=colmap.explain(),
    )
    return plan, colmap, suggestions


def _single_target(df: pd.DataFrame, column: str) -> str | None:
    """The target name, when the table holds exactly one."""
    values = df[column].dropna().astype(str).str.strip()
    unique = [v for v in values.unique() if v]
    return unique[0] if len(unique) == 1 else None
