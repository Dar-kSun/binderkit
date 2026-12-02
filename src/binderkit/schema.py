"""Reading somebody else's column names (`docs/EASY_START.md`).

Every campaign table in this field holds the same handful of quantities under
different names. One group writes `ipsae_mean`, another `ipSAE (mean)`, another
`iPSAE_boltz2`; the ordered subset is `ordered`, `picked`, `selected` or
`synthesised`; the assay result is `bound`, `hit`, `is_binder` or `label`.
Before this module the tool refused anything it did not recognise by exact
name, which meant the first thing a new user met was an error about column
names.

The method, and where it comes from
-----------------------------------
This is a **crosswalk onto a controlled vocabulary**: a small set of canonical
fields, each with a list of alias spellings, and a normaliser that makes
`ipSAE (mean)` and `ipsae_mean` the same string. It is the same shape as the
mapping step in clinical data work -- OMOP CDM ETL, CDISC SDTM annotation --
where arbitrary source columns are mapped onto a fixed model by a reviewable
table rather than by code. Two properties of those systems are the ones worth
copying, and both are here:

1. **The mapping is evidence-based, not name-based alone.** A column called
   `score` whose values run 0 to 100 is not a confidence score in [0, 1], and
   saying so beats mapping it and producing a calibrated-looking wrong answer.
   So every match carries *name evidence* and *value evidence*, and the
   confidence is the weaker of the two.
2. **The mapping is an artefact.** What was mapped to what is written into the
   plan file and printed in the report, so a run can be read back and repeated.
   That idea is Frictionless Data's Table Schema; this is not that format, only
   the same discipline.

What this module will not do
----------------------------
It maps *names*, never *scales*. The fitted calibration curves are ipSAE-family
only (`docs/SPEC_CAMPAIGN_REPORT.md` section 5.5), so a column recognised as
pLDDT, ipTM or PAE is named, described and then **refused for calibration**
rather than pushed through the ipSAE curve. Recognising a metric is not the
same as having measured it, and a crosswalk that quietly equated the two would
be the most expensive bug in the repository.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

#: Confidence in one match, worst to best. `weak` means the tool has a guess
#: worth showing a human and will not act on it unattended.
NONE = "none"
WEAK = "weak"
STRONG = "strong"
EXACT = "exact"
_RANK = {NONE: 0, WEAK: 1, STRONG: 2, EXACT: 3}


def weaker(a: str, b: str) -> str:
    """The lower of two confidences: a match is only as good as its weakest leg."""
    return a if _RANK.get(a, 0) <= _RANK.get(b, 0) else b


def at_least(conf: str, floor: str) -> bool:
    """True when `conf` is `floor` or better."""
    return _RANK.get(conf, 0) >= _RANK.get(floor, 0)


# --------------------------------------------------------------------------
# Normalising a column name
# --------------------------------------------------------------------------

#: Noise words that appear in exported headers and carry no meaning for the
#: mapping. Dropped before comparison so `ipSAE (mean) [-]` meets `ipsae_mean`.
_NOISE = frozenset(
    {
        "the",
        "value",
        "values",
        "val",
        "col",
        "column",
        "metric",
    }
)

#: Spellings that mean the same token. Applied after splitting, so
#: `is_binder` and `binder` reduce alike, and `boltz-2` meets `boltz2`.
_SYNONYM = {
    "is": "",
    "has": "",
    "flag": "",
    "avg": "mean",
    "average": "mean",
    "ave": "mean",
    "ensemble": "mean",
    "pooled": "mean",
    "synthesized": "synthesised",
    "ordering": "ordered",
    "order": "ordered",
    "picks": "picked",
    "pick": "picked",
    "select": "selected",
    "selection": "selected",
    "shortlisted": "selected",
    "shortlist": "selected",
    "binds": "bound",
    "binding": "bound",
    "binder": "bound",
    "bind": "bound",
    "hits": "hit",
    "ipsae": "ipsae",
    "boltz": "boltz2",
    "alphafold3": "af3",
    "alphafold": "af3",
    "openfold3": "of3",
    "openfold": "of3",
    "rosettafold3": "rf3",
    "rosettafold": "rf3",
    "esmfold2": "ef2",
    "esmfold": "ef2",
    "protenix": "ptxv2",
    "chai": "chai1",
    "opendde": "odde",
}


def normalise(name: object) -> str:
    """Reduce a header to comparable form: `"ipSAE (mean) "` -> `"ipsae_mean"`.

    Lowercases, turns every run of non-alphanumeric characters into a single
    underscore, drops noise words, rejoins a stray version number with the word
    before it so `Boltz-2` becomes one token, and applies the synonym table.
    """
    text = re.sub(r"[^0-9a-z]+", "_", str(name).strip().lower()).strip("_")
    raw_tokens = [t for t in text.split("_") if t and t not in _NOISE]

    merged: list[str] = []
    for tok in raw_tokens:
        if tok.isdigit() and merged and not merged[-1].isdigit():
            merged[-1] += tok
        else:
            merged.append(tok)

    out = [t for t in (_SYNONYM.get(t, t) for t in merged) if t]
    return "_".join(out)


def tokens(name: object) -> set[str]:
    """The normalised tokens of a header, as a set."""
    return {t for t in normalise(name).split("_") if t}


# --------------------------------------------------------------------------
# The metric families
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MetricFamily:
    """One recognisable in-silico metric, and whether this repo can calibrate it.

    `curve` is the fitted calibration kind this family maps onto, or `None`
    when no curve was ever fitted for it. `None` is the common case and is not
    a defect: the release this repo measures reports ipSAE-family scores, so
    those are the only scores whose relationship to wet-lab binding has been
    measured here.
    """

    name: str
    #: Tokens that identify the family in a header.
    markers: tuple[str, ...]
    #: Plain-language description, shown to the user beside the column.
    description: str
    #: Expected numeric range, used as value evidence.
    expected: tuple[float, float]
    higher_is_better: bool
    #: Fitted curve family, or None when this metric cannot be calibrated here.
    curve_family: str | None = None
    #: Why it cannot be, in a sentence the user reads.
    refusal: str | None = None


#: The ipSAE family is the only calibratable one, because it is the only one
#: the 1,320-design release reports alongside adjudicated outcomes.
FAMILIES: tuple[MetricFamily, ...] = (
    MetricFamily(
        name="ipSAE",
        markers=("ipsae",),
        description="interface predicted aligned error, co-folding confidence",
        expected=(0.0, 1.0),
        higher_is_better=True,
        curve_family="ipsae",
    ),
    MetricFamily(
        name="ipTM",
        markers=("iptm",),
        description="interface predicted TM-score",
        expected=(0.0, 1.0),
        higher_is_better=True,
        refusal=(
            "No curve was fitted for ipTM here. Study 1 measured ipSAE-family scores, "
            "and ipTM is a different quantity on the same scale, which is exactly the "
            "case where pushing it through the ipSAE curve would look right and be wrong."
        ),
    ),
    MetricFamily(
        name="pTM",
        markers=("ptm",),
        description="predicted TM-score of the whole complex",
        expected=(0.0, 1.0),
        higher_is_better=True,
        refusal="No curve was fitted for pTM here.",
    ),
    MetricFamily(
        name="pLDDT",
        markers=("plddt",),
        description="per-residue confidence, usually 0-100 or 0-1",
        expected=(0.0, 100.0),
        higher_is_better=True,
        refusal=(
            "No curve was fitted for pLDDT here, and pLDDT is reported on two different "
            "scales (0-1 and 0-100) by different tools, so even its range is ambiguous."
        ),
    ),
    MetricFamily(
        name="PAE",
        markers=("pae",),
        description="predicted aligned error, in angstroms; lower is better",
        expected=(0.0, 35.0),
        higher_is_better=False,
        refusal=(
            "No curve was fitted for PAE here, and PAE runs the other way: lower is "
            "better. A calibration curve read backwards is worse than no curve."
        ),
    ),
    MetricFamily(
        name="RMSD",
        markers=("rmsd",),
        description="deviation from the designed model, in angstroms; lower is better",
        expected=(0.0, 30.0),
        higher_is_better=False,
        refusal="No curve was fitted for RMSD here, and lower is better.",
    ),
    MetricFamily(
        name="interface energy",
        markers=("ddg", "dg", "dsasa", "rosetta"),
        description="computed interface energy or energy per buried area",
        expected=(-200.0, 50.0),
        higher_is_better=False,
        refusal=(
            "No curve was fitted for interface energy here. Study 2 found none of "
            "thirteen geometry metrics improved on confidence additively, and the one "
            "published positive result uses energy as a *product* with confidence, "
            "which this repo has not replicated yet."
        ),
    ),
)

#: Predictor tokens, mapped to the suffix of the fitted per-predictor curves.
#: The release co-folds every design with ten predictors and the curves are
#: fitted per predictor, so `ipsae_boltz2` and `ipsae_mean` are different
#: curves and must not be interchanged.
PREDICTORS: dict[str, str] = {
    "ptxv2": "ptxv2",
    "afm3": "afm3",
    "af3": "af3of3",
    "af3of3": "af3of3",
    "boltz2": "boltz2",
    "chai1": "chai1",
    "of3": "of3",
    "odde": "odde",
    "ef2fast": "ef2fast",
    "ef2full": "ef2full",
    "ef2": "ef2full",
    "rf3": "rf3",
}


def identify_family(column: object) -> MetricFamily | None:
    """The metric family a header names, or None if it names none of them."""
    toks = tokens(column)
    for fam in FAMILIES:
        if any(m in toks for m in fam.markers):
            return fam
    return None


def identify_predictor(column: object) -> str | None:
    """The structure predictor a header names, if any."""
    toks = tokens(column)
    for tok, suffix in PREDICTORS.items():
        if tok in toks:
            return suffix
    return None


def curve_for(column: object, available: list[str]) -> tuple[str | None, str]:
    """Which fitted curve a column's name points at, and why.

    Returns `(kind, reason)`. `kind` is None when the column does not name a
    calibratable metric, or names ipSAE without saying which predictor and
    without saying it is a mean -- in which case the caller must ask, because
    the ten per-predictor curves differ and picking one silently would be a
    guess about the user's pipeline.
    """
    fam = identify_family(column)
    if fam is None:
        return None, "the column name does not name a metric this repo has a curve for"
    if fam.curve_family is None:
        return None, fam.refusal or f"no curve was fitted for {fam.name}"
    predictor = identify_predictor(column)
    if predictor:
        kind = f"ipsae_min_{predictor}"
        if kind in available:
            return kind, f"the name says ipSAE from {predictor}, which has its own fitted curve"
        return (
            "ipsae_mean" if "ipsae_mean" in available else None,
            f"the name says ipSAE from {predictor}, which has no curve of its own; "
            "the 10-predictor mean curve is the nearest fitted one",
        )
    toks = tokens(column)
    if "mean" in toks and "ipsae_mean" in available:
        return "ipsae_mean", "the name says ipSAE averaged over predictors"
    if normalise(column) == "ipsae" and "ipsae_mean" in available:
        return "ipsae_mean", "the name says ipSAE without naming a predictor"
    return None, (
        "the name says ipSAE but not which predictor it came from. The ten "
        "per-predictor curves differ, so say which with --score-kind rather than "
        "letting the tool pick one"
    )


# --------------------------------------------------------------------------
# The canonical fields
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldSpec:
    """One canonical field of a campaign table, and how to recognise it."""

    name: str
    #: Normalised alias spellings, best first. An exact hit on any of these is
    #: an `exact` name match.
    aliases: tuple[str, ...]
    #: What the field is for, in the user's language.
    description: str
    #: What a value of this field should look like: `score`, `flag`, `label`,
    #: `identifier` or `text`.
    shape: str
    required: bool = False


FIELDS: tuple[FieldSpec, ...] = (
    FieldSpec(
        name="score",
        aliases=(
            "ipsae_mean",
            "ipsae",
            "confidence",
            "score",
            "interface_confidence",
            "ranking_score",
            "ranking",
        ),
        description="the confidence score the designs were ranked on",
        shape="score",
        required=True,
    ),
    FieldSpec(
        name="design_id",
        aliases=(
            "design_id",
            "design",
            "id",
            "name",
            "full_name",
            "identifier",
            "label_id",
            "construct",
            "variant",
        ),
        description="the name of each design, so the report can list them",
        shape="identifier",
    ),
    FieldSpec(
        name="ordered",
        aliases=(
            "ordered",
            "picked",
            "selected",
            "synthesised",
            "synthesis",
            "sent",
            "tested",
            "assayed",
            "screened",
            "made",
            "submitted",
            "chosen",
            "to_ordered",
            "in_plate",
            "plated",
        ),
        description="which designs you actually ordered or sent to the assay",
        shape="flag",
    ),
    FieldSpec(
        name="outcome",
        aliases=(
            "bound",
            "hit",
            "outcome",
            "result",
            "measured",
            "experimental",
            "label",
            "active",
            "positive",
        ),
        description="the measured result from the assay, once the plate is back",
        shape="label",
    ),
    FieldSpec(
        name="target",
        aliases=("target", "antigen", "protein", "receptor", "target_name"),
        description="the target each design was made against",
        shape="text",
    ),
)

FIELDS_BY_NAME = {f.name: f for f in FIELDS}

#: Headers that must never be mapped or screened: a sequence column is not a
#: score, and the fingerprint has no business treating a residue count as a
#: selection rule. Kept small and explicit.
_SEQUENCE_TOKENS = frozenset({"sequence", "seq", "fasta", "aa", "peptide", "mutations"})


def is_sequence_column(column: object) -> bool:
    """True for a column that holds sequences rather than measurements."""
    return bool(tokens(column) & _SEQUENCE_TOKENS)


# --------------------------------------------------------------------------
# Value evidence
# --------------------------------------------------------------------------

#: Values that mean yes and no, **after normalisation**, so that `"Not Bound"`,
#: `"not-bound"` and `"NOT_BOUND"` are one value and `"Y"` is one of them.
#: Shared with `binderkit.campaign`, which reads the ordered and outcome
#: columns for the report: before this was shared, `"not bound"` with a space
#: matched neither set and a design measured as a non-binder was read as
#: *unmeasured*, which quietly removes failures from a hit rate.
TRUTHY = frozenset(
    {
        "true",
        "1",
        "yes",
        "y",
        "t",
        "bound",
        "hit",
        "ordered",
        "pass",
        "positive",
        "pos",
        "active",
        "selected",
        "picked",
    }
)
FALSY = frozenset(
    {
        "false",
        "0",
        "no",
        "n",
        "f",
        "not_bound",
        "non_bound",
        "unbound",
        "miss",
        "fail",
        "negative",
        "neg",
        "inactive",
        "none_bound",
    }
)
BLANK = frozenset({"", "nan", "null", "na", "n_a", "non", "untested", "not_tested", "unmeasured"})

_TRUTHY, _FALSY, _BLANK = TRUTHY, FALSY, BLANK


def normalise_values(series: pd.Series) -> pd.Series:
    """Normalise a column's values with the same rules as its header.

    One normaliser for both means a column called `Binds?` holding `Not Bound`
    is read the way a person reads it, without a second table of spellings
    that can fall out of step with the first.
    """
    return series.astype(str).map(normalise)


def read_flags(series: pd.Series) -> np.ndarray:
    """A column as 1.0 / 0.0 / NaN, where NaN means *not stated*.

    Text first, because text is unambiguous: `yes`, `bound`, `Y`. A column
    that is entirely numeric and says nothing in words is read as "nonzero is
    true". Anything else stays NaN, and every caller has to decide what an
    unstated value means -- which is the whole point, because for an ordered
    flag it means no and for an outcome it means nobody measured it.
    """
    text = normalise_values(series)
    out = np.full(len(series), np.nan)
    out[text.isin(TRUTHY).to_numpy()] = 1.0
    out[text.isin(FALSY).to_numpy()] = 0.0
    said_nothing = np.isnan(out) & ~text.isin(BLANK).to_numpy()
    if said_nothing.any():
        numeric = pd.to_numeric(series, errors="coerce")
        usable = said_nothing & numeric.notna().to_numpy()
        out[usable] = (numeric.to_numpy()[usable] > 0).astype(float)
    return out


@dataclass
class ColumnStats:
    """What a column's values actually look like. Computed once, reused."""

    column: str
    n: int
    n_numeric: int
    n_missing: int
    n_unique: int
    boolean_like: bool
    lo: float = float("nan")
    hi: float = float("nan")
    median: float = float("nan")

    @property
    def numeric_fraction(self) -> float:
        usable = self.n - self.n_missing
        return self.n_numeric / usable if usable else 0.0


def column_stats(series: pd.Series) -> ColumnStats:
    """Summarise one column's values."""
    text = normalise_values(series)
    blank = text.isin(BLANK) | series.isna()
    numeric = pd.to_numeric(series, errors="coerce")
    present = text[~blank]
    boolean_like = bool(len(present)) and set(present.unique()) <= (TRUTHY | FALSY)
    finite = numeric[numeric.notna()]
    return ColumnStats(
        column=str(series.name),
        n=len(series),
        n_numeric=int(numeric.notna().sum()),
        n_missing=int(blank.sum()),
        n_unique=int(present.nunique()),
        boolean_like=boolean_like,
        lo=float(finite.min()) if len(finite) else float("nan"),
        hi=float(finite.max()) if len(finite) else float("nan"),
        median=float(finite.median()) if len(finite) else float("nan"),
    )


def _value_evidence(spec: FieldSpec, st: ColumnStats) -> tuple[str, str]:
    """How well a column's *values* fit a field, and a sentence saying so."""
    if spec.shape == "score":
        if st.numeric_fraction < 0.5:
            return NONE, "the values are mostly not numbers"
        if st.n_unique < 3:
            return NONE, f"only {st.n_unique} distinct value(s): that is a flag, not a score"
        if st.lo >= 0.0 and st.hi <= 1.0:
            return EXACT, f"numeric and inside [0, 1] ({st.lo:.3f} to {st.hi:.3f})"
        if st.lo >= 0.0 and st.hi <= 100.0:
            return WEAK, (
                f"numeric but runs {st.lo:.2f} to {st.hi:.2f}, outside [0, 1]; "
                "the fitted curves are on [0, 1]"
            )
        return WEAK, f"numeric but runs {st.lo:.2f} to {st.hi:.2f}"
    if spec.shape in ("flag", "label"):
        if st.boolean_like:
            return EXACT, "every value is yes/no-like"
        if st.n_unique <= 2 and st.numeric_fraction > 0.9:
            return STRONG, f"{st.n_unique} distinct numeric value(s), which reads as a flag"
        return NONE, f"{st.n_unique} distinct values: too many for a yes/no column"
    if spec.shape == "identifier":
        if st.n == 0:
            return NONE, "empty column"
        unique_fraction = st.n_unique / st.n
        if unique_fraction > 0.95:
            return EXACT, "nearly every value is distinct, as an identifier should be"
        if unique_fraction > 0.5:
            return WEAK, f"only {unique_fraction:.0%} of values are distinct"
        return NONE, f"only {unique_fraction:.0%} of values are distinct: not an identifier"
    if st.n_unique == 0:
        return NONE, "empty column"
    return STRONG, f"{st.n_unique} distinct value(s)"


def _name_evidence(spec: FieldSpec, column: object) -> tuple[str, str]:
    """How well a column's *name* fits a field, and a sentence saying so."""
    norm = normalise(column)
    if norm in spec.aliases:
        return EXACT, f"the header reads as {norm!r}, a known spelling of {spec.name}"
    if spec.shape == "score":
        # Any metric this module can name is score-shaped, whether or not a
        # curve was ever fitted for it. Recognising pLDDT as the thing being
        # ranked on is useful; calibrating it is refused separately.
        fam = identify_family(column)
        if fam is not None:
            return STRONG, f"the header names {fam.name}, which is a {fam.description}"
    toks = tokens(column)
    for alias in spec.aliases:
        alias_toks = {t for t in alias.split("_") if t}
        if alias_toks and alias_toks <= toks:
            return STRONG, f"the header contains {alias!r}"
    for alias in spec.aliases:
        alias_toks = {t for t in alias.split("_") if t}
        if alias_toks & toks:
            return WEAK, f"the header shares a word with {alias!r}"
    return NONE, "the header does not resemble any known spelling"


# --------------------------------------------------------------------------
# A proposed mapping
# --------------------------------------------------------------------------


@dataclass
class Match:
    """One proposed field -> column mapping, with the evidence behind it."""

    field: str
    column: str | None
    confidence: str
    name_reason: str = ""
    value_reason: str = ""
    #: Set for the score field: the metric the column names, if recognised.
    family: str | None = None
    #: Set for the score field: the fitted curve the column points at.
    curve: str | None = None
    curve_reason: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        """True when this match is good enough to act on without asking."""
        return self.column is not None and at_least(self.confidence, STRONG)

    def summary(self) -> str:
        """One line for a human: what was mapped, how sure, and why."""
        if self.column is None:
            return f"{self.field}: not found"
        return (
            f"{self.field}: {self.column!r} ({self.confidence}) -- "
            f"{self.name_reason}; {self.value_reason}"
        )


@dataclass
class ColumnMap:
    """The resolved mapping for one table, and the evidence for every field.

    Written into the plan file and printed in the report, so that a reader can
    see which of their columns was read as what, and a later run can repeat it
    exactly.
    """

    matches: dict[str, Match] = field(default_factory=dict)
    #: Headers changed on the way in, old -> new, where the reader had to.
    renamed: dict[str, str] = field(default_factory=dict)

    def column(self, field_name: str) -> str | None:
        m = self.matches.get(field_name)
        return m.column if m else None

    def confidence(self, field_name: str) -> str:
        m = self.matches.get(field_name)
        return m.confidence if m else NONE

    def to_dict(self) -> dict[str, Any]:
        """The mapping as it is written into a plan file."""
        out: dict[str, Any] = {}
        for name, m in self.matches.items():
            if m.column is None:
                continue
            out[name] = m.column
        if self.matches.get("score") and self.matches["score"].curve:
            out["score_kind"] = self.matches["score"].curve
        return out

    def explain(self) -> list[str]:
        """Every field's mapping as a line, for printing or for the report."""
        return [self.matches[f.name].summary() for f in FIELDS if f.name in self.matches]


def propose(df: pd.DataFrame, available_curves: list[str] | None = None) -> ColumnMap:
    """Propose a column mapping for a table, with evidence for each field.

    Every field is matched against every column; the strongest match wins, and
    a column already claimed by a stronger field is not offered to a weaker
    one. Nothing here is binding: the caller shows the proposal to the user, or
    -- in an unattended run -- acts only on the matches whose confidence is
    `strong` or better.
    """
    curves = available_curves or []
    stats = {str(c): column_stats(df[c]) for c in df.columns}
    scored: list[tuple[int, int, str, Match]] = []

    for spec in FIELDS:
        for col in df.columns:
            name_conf, name_why = _name_evidence(spec, col)
            if name_conf == NONE:
                continue
            if spec.shape == "score" and is_sequence_column(col):
                continue
            value_conf, value_why = _value_evidence(spec, stats[str(col)])
            if value_conf == NONE:
                continue
            conf = weaker(name_conf, value_conf)
            m = Match(
                field=spec.name,
                column=str(col),
                confidence=conf,
                name_reason=name_why,
                value_reason=value_why,
            )
            if spec.name == "score":
                fam = identify_family(col)
                m.family = fam.name if fam else None
                m.curve, m.curve_reason = curve_for(col, curves)
                if fam and fam.curve_family is None:
                    m.warnings.append(
                        f"This column reads as {fam.name}. {fam.refusal} The report's "
                        "ledger, fingerprint and hit rate do not need a curve and will "
                        "still run; the comparison against the reference and the "
                        "probabilities will not."
                    )
                if fam and not fam.higher_is_better:
                    m.warnings.append(
                        f"{fam.name} runs the other way: lower is better. Anything in this "
                        "repo that treats the score as higher-is-better would read it "
                        "backwards."
                    )
            scored.append((_RANK[conf], _RANK[name_conf], spec.name, m))

    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    taken: set[str] = set()
    out: dict[str, Match] = {}
    for _, _, field_name, m in scored:
        if field_name in out or m.column in taken:
            continue
        out[field_name] = m
        taken.add(str(m.column))

    for spec in FIELDS:
        out.setdefault(
            spec.name,
            Match(
                field=spec.name,
                column=None,
                confidence=NONE,
                name_reason="no column resembled it",
                value_reason="",
            ),
        )
    return ColumnMap(matches=out)


def fallback_score_candidates(df: pd.DataFrame, limit: int = 8) -> list[Match]:
    """Numeric columns that *could* be a confidence score, when nothing matched.

    Offered to a human as a list to choose from, never acted on: the point of
    `resolve_score_column`'s refusal is that calibrating an arbitrary numeric
    column against wet-lab binding is a silent error, and a list the user picks
    from keeps a person in that decision.
    """
    spec = FIELDS_BY_NAME["score"]
    out: list[Match] = []
    for col in df.columns:
        if is_sequence_column(col):
            continue
        st = column_stats(df[col])
        conf, why = _value_evidence(spec, st)
        if conf == NONE:
            continue
        fam = identify_family(col)
        curve, curve_reason = curve_for(col, [])
        out.append(
            Match(
                field="score",
                column=str(col),
                confidence=WEAK,
                name_reason="offered because its values look like a score, not its name",
                value_reason=why,
                family=fam.name if fam else None,
                curve=curve,
                curve_reason=curve_reason,
            )
        )
    # Unit-interval columns first: those are the ones a fitted curve could
    # even be asked about. Then alphabetical, so the list is stable.
    out.sort(key=lambda m: (0 if "inside [0, 1]" in m.value_reason else 1, m.column or ""))
    return out[:limit]
