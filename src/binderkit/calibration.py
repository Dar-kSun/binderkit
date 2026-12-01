"""The calibration layer: turn a confidence score into a measured probability.

See `docs/SPEC_CALIBRATION_LAYER.md`. This module is the *application* of the
mapping that `studies/calibration/fit.py` measures; it never fits anything from
a user's data. The fitted artefact ships with the package, so `binderkit
calibrate` runs offline with no GPU and no download.

What the mapping is
-------------------
Isotonic (monotone) regression of adjudicated wet-lab binding on co-folding
confidence, over 1,320 designs against 15 targets from the Anthropic de novo
binder release (CC BY 4.0). Monotone by choice: a free-form fit would reproduce
every wiggle of a 15-target sample, and this repository has already withdrawn
one conclusion that was a wiggle (`studies/retrospective/CHANGES.md`).

Three deliberate departures from a textbook isotonic fit, all because 15
targets is a small number of independent units:

1. **The scores are binned to at least `min_bin` designs before fitting.** An
   unbinned fit on 1,320 points produces 23 levels, several supported by fewer
   than ten designs.
2. **Each bin's rate is shrunk toward the campaign base rate** by `alpha`
   pseudo-designs. Without it the held-out fit reaches p = 0.000 and p = 1.000
   on some folds -- certainties that 1,320 designs cannot support, and which
   make any downstream interval degenerate.
3. **The reported error is held out by target**, never in sample. In sample the
   fit is calibrated by construction: its ECE is 0.000 and means nothing.

What it is not
--------------
Not a per-target calibration. Four of fourteen per-target intervals in study 1
include chance, so this module **refuses** to emit a per-target curve; a target
is used only to set a base rate, and `caveats()` says so in the output. Not a
filter either: it ranks and allocates (`docs/SPEC.md` section 8.3).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

#: Where the fitted artefact ships, relative to this file.
DEFAULT_MODEL_PATH = Path(__file__).parent / "data" / "calibration_ipsae_v1.json"

#: Minimum designs per bin before fitting. Chosen a priori, not tuned: at 30
#: designs a Wilson interval on a bin rate is at worst about +/-0.17 wide, which
#: is the coarsest level worth drawing. `studies/calibration/REPORT.md` reports
#: the sensitivity to this choice as a check, not as a selection.
MIN_BIN = 30

#: Pseudo-designs of shrinkage toward the base rate, per bin. Also a priori.
ALPHA = 10.0

#: Scores outside the fitted range are flagged, never extrapolated through.
#: Clipping is still applied so a probability is always returned, but the row
#: carries `out_of_range=True` and the caller is told.
OUT_OF_RANGE_FLAG = "out_of_range"


# --------------------------------------------------------------------------
# Small shared statistics
# --------------------------------------------------------------------------


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    The repository's one implementation; `studies.retrospective.stats` imports
    it. Used instead of the normal approximation because a campaign that
    ordered twenty wells and saw three bind is exactly the regime where the
    normal interval collapses or runs past zero and one.

    Parameters
    ----------
    k
        Successes.
    n
        Trials.
    z
        Normal quantile; 1.96 for 95%.

    Returns
    -------
    tuple of float
        Lower and upper bound, clipped to [0, 1]. ``(nan, nan)`` when ``n`` is
        zero, because no interval exists and returning ``(0, 1)`` would imply
        one was computed.
    """
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * float(np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


# --------------------------------------------------------------------------
# The estimator
# --------------------------------------------------------------------------


def fit_curve(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    min_bin: int = MIN_BIN,
    alpha: float = ALPHA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit the monotone score-to-probability map.

    Bins the scores into consecutive groups of at least `min_bin` designs,
    shrinks each group's observed binder rate toward the pooled base rate by
    `alpha` pseudo-designs, then runs pool-adjacent-violators over the group
    rates weighted by group size. The result is monotone non-decreasing and
    strictly inside (0, 1).

    Parameters
    ----------
    scores
        Confidence score per design. NaN is dropped.
    labels
        0/1 measured outcome per design, same length as `scores`.
    min_bin
        Minimum designs per bin. A trailing bin that would fall below this is
        merged into the one before it, so every bin honours the floor.
    alpha
        Shrinkage strength, in pseudo-designs placed at the base rate.

    Returns
    -------
    knot_x : numpy.ndarray
        Bin mean scores, ascending.
    knot_p : numpy.ndarray
        Fitted probability at each knot, monotone non-decreasing.
    knot_n : numpy.ndarray
        Designs behind each knot, so a caller can say how thin the evidence is.

    Raises
    ------
    ValueError
        If fewer than `2 * min_bin` labelled designs survive, or if only one
        outcome class is present -- neither can produce a calibration, and
        returning a flat line would hide that.
    """
    from sklearn.isotonic import IsotonicRegression

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=float)
    ok = ~(np.isnan(scores) | np.isnan(labels))
    scores, labels = scores[ok], labels[ok]
    if len(scores) < 2 * min_bin:
        raise ValueError(f"need at least {2 * min_bin} labelled designs, got {len(scores)}")
    if len(np.unique(labels)) < 2:
        raise ValueError("labels contain only one outcome class; no calibration is defined")

    order = np.argsort(scores, kind="mergesort")
    s_sorted, y_sorted = scores[order], labels[order]
    base_rate = float(y_sorted.mean())

    edges: list[tuple[int, int]] = []
    i = 0
    n = len(s_sorted)
    while i < n:
        j = min(i + min_bin, n)
        # Never split a run of identical scores across two bins: the two bins
        # would then differ only by which tied design landed where.
        while j < n and s_sorted[j] == s_sorted[j - 1]:
            j += 1
        if n - j < min_bin:
            j = n
        edges.append((i, j))
        i = j

    knot_x = np.array([s_sorted[a:b].mean() for a, b in edges])
    knot_n = np.array([b - a for a, b in edges], dtype=float)
    k = np.array([y_sorted[a:b].sum() for a, b in edges], dtype=float)
    shrunk = (k + alpha * base_rate) / (knot_n + alpha)

    iso = IsotonicRegression(out_of_bounds="clip").fit(knot_x, shrunk, sample_weight=knot_n)
    return knot_x, np.asarray(iso.predict(knot_x), dtype=float), knot_n


def evaluate(knot_x: np.ndarray, knot_p: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Read the fitted curve at arbitrary scores, as a step function.

    Isotonic regression **is** a step function, and this evaluates it as one:
    the value for a score is the level of the last knot at or below it. An
    earlier version interpolated between knots, which read more smoothly and
    was wrong in a way that mattered. Interpolation hands back a different
    probability for almost every design, implying the fit distinguishes 1,320
    designs when it supports fourteen levels. Worse, it destroys the plateaus:
    a plateau is the statement "these designs cannot be ordered", and
    `binderkit.selection` reads the plateaus to decide where a tie-break is a
    policy choice rather than a ranking.

    The cost is a boundary: two designs whose scores differ by 0.001 can land
    on different levels. That is what a level boundary means when each level is
    backed by at least `MIN_BIN` designs, and `p_lo`/`p_hi` show how little the
    difference is worth.

    Outside the fitted range the value is held at the nearest end -- the curve
    is **not** extrapolated, and `out_of_range` marks those rows.
    """
    knot_x = np.asarray(knot_x, dtype=float)
    knot_p = np.asarray(knot_p, dtype=float)
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.nan, dtype=float)
    ok = ~np.isnan(x)
    j = np.searchsorted(knot_x, x[ok], side="right") - 1
    out[ok] = knot_p[np.clip(j, 0, len(knot_p) - 1)]
    return out


def evaluate_band(grid_x: np.ndarray, grid_v: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Read a bootstrap band at arbitrary scores, by interpolation.

    The band is stored on a dense grid and is a pointwise envelope over two
    thousand step functions whose boundaries differ, so it is smooth in a way
    an individual curve is not. Interpolating it invents nothing.
    """
    grid_x = np.asarray(grid_x, dtype=float)
    grid_v = np.asarray(grid_v, dtype=float)
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.nan, dtype=float)
    ok = ~np.isnan(x)
    out[ok] = np.interp(x[ok], grid_x, grid_v)
    return out


def shift_base_rate(p: np.ndarray, base_rate: float, fitted_base_rate: float) -> np.ndarray:
    """Move probabilities from the campaign base rate onto a known target rate.

    Prior shift by multiplying the odds. This assumes the *score distribution
    within each outcome class* is the same on the new target as on the fitted
    campaign, and only the mix of the two classes differs. That assumption is
    not testable from the user's data, which is why `caveats()` states it
    wherever a base rate is supplied.

    Parameters
    ----------
    p
        Probabilities from the fitted curve.
    base_rate
        The target's base rate, in (0, 1).
    fitted_base_rate
        The base rate the curve was fitted at.

    Returns
    -------
    numpy.ndarray
        Shifted probabilities.
    """
    if not 0.0 < base_rate < 1.0:
        raise ValueError(f"base_rate must be in (0, 1), got {base_rate}")
    if not 0.0 < fitted_base_rate < 1.0:
        raise ValueError(f"fitted_base_rate must be in (0, 1), got {fitted_base_rate}")
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    ratio = (base_rate / (1 - base_rate)) / (fitted_base_rate / (1 - fitted_base_rate))
    odds = p / (1 - p) * ratio
    return odds / (1 + odds)


# --------------------------------------------------------------------------
# The fitted artefact
# --------------------------------------------------------------------------


@dataclass
class EmpiricalBin:
    """One observed reliability bin, for the figure and for the report.

    Carried in the artefact rather than recomputed, because the tool does not
    ship the per-design outcomes it was fitted on.
    """

    score_lo: float
    score_hi: float
    n: int
    mean_score: float
    observed: float
    obs_lo: float
    obs_hi: float


@dataclass
class CalibrationCurve:
    """A fitted curve for one score column, with its intervals and its limits."""

    score_kind: str
    knot_x: list[float]
    knot_p: list[float]
    knot_n: list[int]
    #: Range of scores the fit saw. Outside it, values are held flat and flagged.
    fitted_lo: float
    fitted_hi: float
    #: Pointwise grouped-bootstrap band, on a fixed grid over the fitted range.
    grid_x: list[float] = field(default_factory=list)
    grid_lo: list[float] = field(default_factory=list)
    grid_hi: list[float] = field(default_factory=list)
    #: Observed rates, for the reliability diagram.
    empirical: list[EmpiricalBin] = field(default_factory=list)
    #: Held-out, target-grouped error of this curve.
    held_out_ece: float = float("nan")
    held_out_brier: float = float("nan")
    #: Brier of predicting the base rate for every design, the honest floor.
    constant_brier: float = float("nan")
    #: Per-target multiplicative error of the expected count at each budget,
    #: measured by replay. `binderkit.selection` draws from these.
    count_ratios: dict[str, list[float]] = field(default_factory=dict)

    @property
    def brier_skill(self) -> float:
        """Fraction of the base-rate predictor's Brier score removed.

        Near zero means the curve adds little *as a probability* even where it
        ranks well, which is a distinction the output has to make rather than
        bury.
        """
        if not np.isfinite(self.constant_brier) or self.constant_brier <= 0:
            return float("nan")
        return 1.0 - self.held_out_brier / self.constant_brier


@dataclass
class CalibrationModel:
    """Everything `calibrate` and `select` need, and nothing they must not have.

    Notably absent: per-design data, and any per-target curve. The first is not
    ours to redistribute design by design; the second is unsupported (see the
    module docstring).
    """

    version: str
    fitted_at: str
    fitted_commit: str
    dataset: str
    dataset_licence: str
    label: str
    #: Fraction of designs the two CROs called the same way: the ceiling on
    #: anything this model can be asked to achieve.
    label_ceiling: float
    n_designs: int
    n_targets: int
    targets: list[str]
    base_rate: float
    #: Observed per-target base rates, the spread a new target is drawn from.
    target_base_rates: dict[str, float]
    min_bin: int
    alpha: float
    n_boot: int
    seed: int
    #: The metric designs in the fitted pool were themselves selected on, which
    #: is why the pool is not an unscreened one.
    selected_on: str
    curves: dict[str, CalibrationCurve]
    default_kind: str

    # -- persistence -----------------------------------------------------

    def to_json(self, path: Path) -> None:
        """Write the artefact. Plain JSON so a reviewer can read it."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> CalibrationModel:
        """Read an artefact written by `to_json`."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        curves = {}
        for kind, c in raw["curves"].items():
            emp = [EmpiricalBin(**b) for b in c.pop("empirical", [])]
            curves[kind] = CalibrationCurve(**c, empirical=emp)
        raw["curves"] = curves
        return cls(**raw)

    # -- use -------------------------------------------------------------

    def curve(self, kind: str | None = None) -> CalibrationCurve:
        """The curve for `kind`, or the default one.

        Raises
        ------
        KeyError
            With the available kinds listed, because a silent fallback to the
            default curve would calibrate one predictor's scores against
            another's.
        """
        k = kind or self.default_kind
        if k not in self.curves:
            raise KeyError(f"no calibration for {k!r}; fitted kinds: {sorted(self.curves)}")
        return self.curves[k]

    def predict(
        self,
        scores: np.ndarray,
        *,
        kind: str | None = None,
        base_rate: float | None = None,
    ) -> dict[str, np.ndarray]:
        """Recalibrate scores, with intervals and an out-of-range flag.

        Parameters
        ----------
        scores
            Confidence scores, on the same scale as the fitted `kind`.
        kind
            Which fitted curve to use. Defaults to `default_kind`.
        base_rate
            A known base rate for the target, if any. When given, the
            probabilities are prior-shifted onto it (`shift_base_rate`).

        Returns
        -------
        dict
            `p`, `p_lo`, `p_hi` and `out_of_range`, each one entry per input
            row. Rows whose score is NaN come back as NaN rather than as the
            base rate: `docs/SPEC_CALIBRATION_LAYER.md` section 5 forbids
            quietly dropping or filling designs the calibration cannot handle.
        """
        c = self.curve(kind)
        x = np.asarray(scores, dtype=float)
        kx, kp = np.asarray(c.knot_x), np.asarray(c.knot_p)

        p = evaluate(kx, kp, x)
        lo = (
            evaluate_band(np.asarray(c.grid_x), np.asarray(c.grid_lo), x)
            if c.grid_x
            else np.full(x.shape, np.nan)
        )
        hi = (
            evaluate_band(np.asarray(c.grid_x), np.asarray(c.grid_hi), x)
            if c.grid_x
            else np.full(x.shape, np.nan)
        )

        if base_rate is not None:
            keep = ~np.isnan(p)
            for arr in (p, lo, hi):
                m = keep & ~np.isnan(arr)
                arr[m] = shift_base_rate(arr[m], base_rate, self.base_rate)

        out_of_range = np.zeros(x.shape, dtype=bool)
        known = ~np.isnan(x)
        out_of_range[known] = (x[known] < c.fitted_lo) | (x[known] > c.fitted_hi)
        return {"p": p, "p_lo": lo, "p_hi": hi, OUT_OF_RANGE_FLAG: out_of_range}

    def is_measured_target(self, target: str | None) -> bool:
        """Whether a target name is one of the ones the curve was measured on."""
        if target is None:
            return False
        return target in set(self.targets)


def load_model(path: Path | str | None = None) -> CalibrationModel:
    """Load the packaged artefact, or one given explicitly.

    Raises
    ------
    FileNotFoundError
        With the command that writes it, because an absent artefact means the
        fit has not been run, not that the tool is broken.
    """
    p = Path(path) if path is not None else DEFAULT_MODEL_PATH
    if not p.is_file():
        raise FileNotFoundError(
            f"no calibration artefact at {p}. Run `python -m studies.calibration.fit` "
            "to fit it from the published release."
        )
    return CalibrationModel.from_json(p)


# --------------------------------------------------------------------------
# Honesty constraints (docs/SPEC_CALIBRATION_LAYER.md section 3)
# --------------------------------------------------------------------------


def caveats(
    model: CalibrationModel,
    *,
    command: str,
    kind: str,
    target: str | None = None,
    base_rate: float | None = None,
    n_out_of_range: int = 0,
    n_missing: int = 0,
) -> list[str]:
    """The caveats that apply to this invocation, as lines to print.

    These are not documentation. Section 3 of the brief requires each one in
    the **output** of the command it applies to, because a user who will spend
    money on twenty wells will read the terminal and not the repository. The
    numbers are read from the artefact so they cannot drift from the fit.
    """
    c = model.curve(kind)
    lines: list[str] = []

    # 3.6 -- soft signal, never a hard filter. First, because it frames the rest.
    lines.append(
        "SOFT SIGNAL. This ranks and allocates. It is not a pass/fail gate, and a "
        "design below any probability here has not been shown not to bind."
    )

    # 3.1 -- selection bias in the fitted pool.
    lines.append(
        f"SELECTION BIAS. The {model.n_designs} designs behind this curve were themselves "
        f"selected on {model.selected_on}, so the curve is fitted on an already-filtered "
        "pool. It does not transfer to an unscreened pipeline, and the probabilities in "
        "particular will be too high there."
    )

    # 3.2 -- the label ceiling, next to any expectation.
    lines.append(
        f"LABEL CEILING. The outcome is {model.label}, adjudicated over two CRO assays that "
        f"agreed on {100 * model.label_ceiling:.1f}% of designs. No number here can be more "
        "accurate than its labels."
    )

    # 3.3 -- per-target claims are unsupported.
    if target is not None:
        lines.append(
            f"NO PER-TARGET CALIBRATION. {target!r} is used only to set the base rate. "
            "Four of fourteen per-target intervals in study 1 include chance, so this tool "
            "refuses to emit a per-target curve."
        )

    # 3.5 -- a target unlike the measured 15 is extrapolation.
    if target is not None and not model.is_measured_target(target):
        lines.append(
            f"NEW TARGET. {target!r} is not one of the {model.n_targets} targets measured "
            f"({', '.join(model.targets)}). Applying the curve to it is extrapolation."
        )

    if base_rate is not None:
        lines.append(
            f"BASE RATE SUPPLIED ({base_rate:.3f}). Probabilities are prior-shifted from the "
            f"campaign rate of {model.base_rate:.3f}. That assumes the score distribution "
            "within binders and within non-binders is the same on your target as on the "
            "fitted campaign; only the mix differs. The assumption is not testable from "
            "your data."
        )
    else:
        rates = sorted(model.target_base_rates.values())
        lines.append(
            "NO BASE RATE SUPPLIED. Probabilities are at the campaign average of "
            f"{model.base_rate:.3f}. Measured per-target rates ran from "
            f"{100 * rates[0]:.0f}% to {100 * rates[-1]:.0f}%, and that unknown dominates "
            "every interval here. Pass --base-rate if you have campaign history."
        )

    # 3.4 -- range.
    if n_out_of_range:
        lines.append(
            f"OUT OF RANGE. {n_out_of_range} design(s) scored outside the fitted range "
            f"[{c.fitted_lo:.3f}, {c.fitted_hi:.3f}]. Their probability is held flat at the "
            "nearest end rather than extrapolated, and the row is flagged."
        )
    if n_missing:
        lines.append(
            f"MISSING SCORES. {n_missing} design(s) have no score. They are returned with an "
            "empty probability rather than dropped or filled."
        )

    # What the probability is worth as a probability, as opposed to as a rank.
    if np.isfinite(c.brier_skill):
        lines.append(
            f"HELD-OUT ERROR. Target-grouped ECE {c.held_out_ece:.3f}, Brier "
            f"{c.held_out_brier:.3f} against {c.constant_brier:.3f} for predicting the base "
            f"rate for every design -- a Brier skill of {c.brier_skill:.3f}. The curve's "
            "value is in ranking and allocation; as a probability for one target it is "
            "barely better than the base rate."
        )

    if command == "select":
        lines.append(
            "MONOTONE RECALIBRATION CANNOT REORDER. A monotone curve maps the score order "
            "onto itself, so top-K by recalibrated probability is the same set of designs "
            "as top-K by raw score. What recalibration changes is the number attached to "
            "the set, and which designs are picked inside a band the curve maps flat."
        )

    return lines


def format_caveats(lines: list[str], width: int = 88) -> str:
    """Wrap caveat lines into a block for a terminal."""
    import textwrap

    out = ["", "-" * width, "CAVEATS -- these apply to every number above", "-" * width]
    for ln in lines:
        out.append(textwrap.fill(ln, width=width, subsequent_indent="  "))
        out.append("")
    return "\n".join(out).rstrip() + "\n"
