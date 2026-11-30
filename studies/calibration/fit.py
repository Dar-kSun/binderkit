"""Fit, validate and publish the calibration layer (`docs/SPEC_CALIBRATION_LAYER.md`).

This is the evidence step. It fits the score-to-probability mapping on the
1,320 retained designs, measures how wrong it is on targets it has never seen,
replays the well-budget policies against the real outcomes, and writes three
things:

* `src/binderkit/data/calibration_ipsae_v1.json` -- the artefact `binderkit
  calibrate` and `binderkit select` load. It carries curves, intervals,
  empirical bins, held-out error and the per-target count ratios, and no
  per-design data.
* `studies/calibration/summary.json` -- every number the report quotes.
* `studies/calibration/REPORT.md` and its figures.

Discipline, inherited from study 1 and not relaxed:

* Every split holds out **whole targets**. Designs against one target share the
  antigen, the assay batch and the base rate.
* Every interval comes from `studies.retrospective.stats.grouped_resample`,
  the repository's single target-resampling path.
* The data is loaded through study 1's own `build_table`, so the retained pool
  is the same 1,320 designs and cannot drift from the published numbers.
* Nothing is reported in sample. In sample this estimator is calibrated by
  construction and its error is 0.000.

Run with `binderkit study calibration`.
"""

from __future__ import annotations

import json
import logging
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from binderkit import calibration as cal
from binderkit import selection as sel
from studies.retrospective import stats as S  # noqa: N812 - matches the other studies
from studies.retrospective.run_study import GROUP, LABEL, PREDICTORS, build_table, fetch_summary

log = logging.getLogger(__name__)

HERE = Path(__file__).parent
FIG_DIR = HERE / "figures"
ARTEFACT = Path(__file__).resolve().parents[2] / "src" / "binderkit" / "data"
ARTEFACT_NAME = "calibration_ipsae_v1.json"

MODEL_VERSION = "ipsae-v1"
DATASET = "Anthropic/claude-protein-binder-design :: tables/design_summary.csv"
DATASET_LICENCE = "CC BY 4.0"
#: The release states ipSAE was the metric designs were selected on, so the
#: fitted pool is already filtered. Carried into every caveat block.
SELECTED_ON = "ipSAE (the release's own design-selection metric)"

#: Budgets the expected-count machinery is validated at. A budget outside these
#: interpolates the ratios of the nearest one, and `select` says so.
BUDGETS = (10, 20, 50)

N_BOOT_CURVE = 2000
N_BOOT_POLICY = 2000
SEED = 0

#: Grid the bootstrap band is evaluated on.
N_GRID = 101


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def load_pool(force_download: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """The retained design pool and the score columns to calibrate.

    Returns
    -------
    df : pandas.DataFrame
        One row per labelled design, with `ipsae_mean` and each available
        `ipsae_min_<predictor>`.
    kinds : list of str
        Score columns a calibration is fitted for.
    """
    df = build_table(fetch_summary(force=force_download))
    kinds = ["ipsae_mean"] + [
        f"ipsae_min_{p}" for p in PREDICTORS if f"ipsae_min_{p}" in df.columns
    ]
    log.info(
        "pool: %d designs, %d targets, base rate %.4f, %d score columns",
        len(df),
        df[GROUP].nunique(),
        df[LABEL].mean(),
        len(kinds),
    )
    return df, kinds


# --------------------------------------------------------------------------
# Held-out error
# --------------------------------------------------------------------------


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Occupancy-weighted expected calibration error, study 1's definition."""
    return S.expected_calibration_error(y.astype(float), p, n_bins=n_bins)


def _brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def leave_one_target_out_probabilities(
    s: np.ndarray, y: np.ndarray, g: np.ndarray, *, min_bin: int, alpha: float
) -> np.ndarray:
    """Out-of-fold probabilities, each fold holding out one whole target.

    The only split that answers "what would this curve have said about a target
    we had not measured?". Folds whose training half cannot be fitted leave NaN
    rather than a default, so the caller masks instead of silently scoring a
    fallback.
    """
    oof = np.full(len(y), np.nan)
    for t in np.unique(g):
        test = g == t
        train = ~test
        try:
            kx, kp, _ = cal.fit_curve(s[train], y[train], min_bin=min_bin, alpha=alpha)
        except ValueError as exc:
            log.warning("fold %s not fitted: %s", t, exc)
            continue
        oof[test] = cal.evaluate(kx, kp, s[test])
    return oof


def held_out_error(
    s: np.ndarray,
    y: np.ndarray,
    g: np.ndarray,
    *,
    min_bin: int = cal.MIN_BIN,
    alpha: float = cal.ALPHA,
) -> dict:
    """Target-grouped held-out calibration error, and the floor it beats.

    The floor is predicting the campaign base rate for every design. It has an
    ECE of exactly zero -- a constant is perfectly calibrated in aggregate --
    so ECE alone cannot show the curve is worth anything. The Brier skill score
    against that floor is the number that can.
    """
    oof = leave_one_target_out_probabilities(s, y, g, min_bin=min_bin, alpha=alpha)
    keep = ~np.isnan(oof)
    yk, pk, gk = y[keep].astype(float), oof[keep], g[keep]
    const = np.full(keep.sum(), yk.mean())
    per_fold = {}
    for t in np.unique(gk):
        m = gk == t
        per_fold[str(t)] = {
            "n": int(m.sum()),
            "observed_rate": float(yk[m].mean()),
            "mean_predicted": float(pk[m].mean()),
            "ece": float(_ece(yk[m], pk[m])),
        }
    return {
        "n_scored": int(keep.sum()),
        "ece": float(_ece(yk, pk)),
        "brier": _brier(yk, pk),
        "constant_brier": _brier(yk, const),
        "brier_skill": float(1.0 - _brier(yk, pk) / _brier(yk, const)),
        "p_min": float(pk.min()),
        "p_max": float(pk.max()),
        "per_fold": per_fold,
        "per_fold_ece_lo": float(min(v["ece"] for v in per_fold.values())),
        "per_fold_ece_hi": float(max(v["ece"] for v in per_fold.values())),
        "oof": oof,
    }


def sensitivity(s: np.ndarray, y: np.ndarray, g: np.ndarray) -> list[dict]:
    """Held-out error across the two estimator settings, as a robustness check.

    Declared a check and not a selection: `cal.MIN_BIN` and `cal.ALPHA` are
    fixed a priori in the module that uses them, and this table exists so a
    reader can see the result does not hang on them. Picking the best row here
    and shipping it would be exactly the selection bias study 1 corrects for.
    """
    rows = []
    for min_bin in (20, 30, 50):
        for alpha in (0.0, 5.0, 10.0, 20.0):
            h = held_out_error(s, y, g, min_bin=min_bin, alpha=alpha)
            rows.append(
                {
                    "min_bin": min_bin,
                    "alpha": alpha,
                    "ece": h["ece"],
                    "brier": h["brier"],
                    "p_min": h["p_min"],
                    "p_max": h["p_max"],
                    "is_shipped": min_bin == cal.MIN_BIN and alpha == cal.ALPHA,
                }
            )
    return rows


# --------------------------------------------------------------------------
# The bootstrap band
# --------------------------------------------------------------------------


def bootstrap_band(
    s: np.ndarray,
    y: np.ndarray,
    g: np.ndarray,
    grid: np.ndarray,
    *,
    min_bin: int = cal.MIN_BIN,
    alpha: float = cal.ALPHA,
    n_boot: int = N_BOOT_CURVE,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Pointwise 95% band on the fitted curve, resampling whole targets.

    Uses `stats.grouped_resample`, the repository's only target-resampling
    path. The band covers uncertainty in the *average* curve over the 15
    measured targets; it does **not** cover how far one new target departs from
    that average, which is a larger quantity and is handled separately by
    `count_ratios`.
    """
    curves = []
    for idx, _relabelled in S.grouped_resample(g, n_boot=n_boot, seed=seed):
        try:
            kx, kp, _ = cal.fit_curve(s[idx], y[idx], min_bin=min_bin, alpha=alpha)
        except ValueError:
            continue
        curves.append(cal.evaluate(kx, kp, grid))
    arr = np.vstack(curves)
    lo, hi = np.percentile(arr, [2.5, 97.5], axis=0)
    log.info("curve band from %d of %d replicates", len(curves), n_boot)
    return lo, hi


# --------------------------------------------------------------------------
# Validating the expected-count claim by replay
# --------------------------------------------------------------------------


def count_ratios(
    s: np.ndarray,
    y: np.ndarray,
    g: np.ndarray,
    k: int,
    *,
    exclude: str | None = None,
    use_base_rate: bool = False,
    min_bin: int = cal.MIN_BIN,
    alpha: float = cal.ALPHA,
) -> list[float]:
    """Realised-over-expected count per target, each measured out of fold.

    For every target in turn: fit the curve without it, select `k` designs for
    it, and divide the binders actually measured among them by the expected
    count the curve predicted. The spread of these ratios is how wrong the
    expected count was on targets the curve had not seen, which is what
    `selection.expected_binders` resamples.

    `exclude` removes one further target, so the ratios used to interval a
    held-out target's prediction are themselves free of that target. Without
    it the coverage check would be scoring the interval against data the
    interval was built from.
    """
    out: list[float] = []
    pool = np.unique(g) if exclude is None else np.array([t for t in np.unique(g) if t != exclude])
    for u in pool:
        test = g == u
        train = ~test if exclude is None else (~test) & (g != exclude)
        try:
            kx, kp, _ = cal.fit_curve(s[train], y[train], min_bin=min_bin, alpha=alpha)
        except ValueError:
            continue
        base = float(y[train].mean())
        p = cal.evaluate(kx, kp, s[test])
        if use_base_rate:
            rate = float(y[test].mean())
            rate = float(np.clip(rate, 1.0 / (2 * test.sum()), 1 - 1.0 / (2 * test.sum())))
            p = cal.shift_base_rate(p, rate, base)
        chosen = sel.select(p, s[test], k, policy="topk").indices
        expected = float(p[chosen].sum())
        if expected > 0.5:
            out.append(float(y[test][chosen].sum()) / expected)
    return out


def validate_expectation(
    s: np.ndarray, y: np.ndarray, g: np.ndarray, *, n_boot: int = N_BOOT_POLICY, seed: int = SEED
) -> dict:
    """Does the expected-binders interval cover the realised count?

    `docs/SPEC_CALIBRATION_LAYER.md` section 4 makes this the gate on shipping
    the claim at all: replay the real outcomes on held-out targets and check
    coverage across folds. Run in both modes, because they are different
    claims: with a base rate supplied the point estimate is a real prediction,
    and without one it is the campaign average wearing a per-target label.
    """
    result: dict = {"nominal": 0.95, "modes": {}}
    for use_base in (True, False):
        per_k = {}
        for k in BUDGETS:
            rows = []
            for t in np.unique(g):
                test = g == t
                train = ~test
                kx, kp, _ = cal.fit_curve(s[train], y[train])
                base = float(y[train].mean())
                p = cal.evaluate(kx, kp, s[test])
                if use_base:
                    rate = float(y[test].mean())
                    rate = float(np.clip(rate, 1.0 / (2 * test.sum()), 1 - 1.0 / (2 * test.sum())))
                    p = cal.shift_base_rate(p, rate, base)
                chosen = sel.select(p, s[test], k, policy="topk").indices
                ratios = count_ratios(s, y, g, k, exclude=t, use_base_rate=use_base)
                exp = sel.expected_binders(
                    p[chosen],
                    count_ratios=ratios,
                    policy="topk",
                    base_rate_supplied=use_base,
                    n_boot=n_boot,
                    seed=seed,
                )
                realised = int(y[test][chosen].sum())
                rows.append(
                    {
                        "target": str(t),
                        "n_designs": int(test.sum()),
                        "base_rate": float(y[test].mean()),
                        "point": exp.point,
                        "point_raw": exp.point_raw,
                        "replay_factor": exp.replay_factor,
                        "lo": exp.lo,
                        "hi": exp.hi,
                        "realised": realised,
                        "covered": bool(exp.lo <= realised <= exp.hi),
                    }
                )
            cov = sum(r["covered"] for r in rows)
            per_k[str(k)] = {
                "n_folds": len(rows),
                "n_covered": cov,
                "coverage": cov / len(rows),
                "mean_width": float(np.mean([r["hi"] - r["lo"] for r in rows])),
                "mean_abs_error": float(np.mean([abs(r["point"] - r["realised"]) for r in rows])),
                "mean_abs_error_raw": float(
                    np.mean([abs(r["point_raw"] - r["realised"]) for r in rows])
                ),
                "total_point": float(sum(r["point"] for r in rows)),
                "total_point_raw": float(sum(r["point_raw"] for r in rows)),
                "total_realised": int(sum(r["realised"] for r in rows)),
                "median_replay_factor": float(np.median([r["replay_factor"] for r in rows])),
                "folds": rows,
            }
        result["modes"]["base_rate_supplied" if use_base else "base_rate_unknown"] = per_k
    return result


# --------------------------------------------------------------------------
# Does the budget policy matter?
# --------------------------------------------------------------------------


def replay_policies(s: np.ndarray, y: np.ndarray, g: np.ndarray) -> dict:
    """Realised binders per policy, per held-out target, per budget.

    The one measurement that decides the default. Each policy spends the same
    budget on the same designs with the same out-of-fold curve, and the
    difference in realised binders is resampled over targets so the comparison
    carries an interval rather than a preference.
    """
    out: dict = {}
    for k in BUDGETS:
        per_target: dict[str, dict[str, int]] = {}
        realised_by_policy: dict[str, np.ndarray] = {}
        expected_by_policy: dict[str, float] = {}
        rows = []
        for t in np.unique(g):
            test = g == t
            kx, kp, _ = cal.fit_curve(s[~test], y[~test])
            p = cal.evaluate(kx, kp, s[test])
            row: dict[str, float] = {"target": str(t), "base_rate": float(y[test].mean())}
            for policy in sel.POLICIES:
                chosen = sel.select(p, s[test], k, policy=policy, seed=SEED).indices
                row[policy] = int(y[test][chosen].sum())
                row[f"expected_{policy}"] = float(p[chosen].sum())
            rows.append(row)
            per_target[str(t)] = {pol: int(row[pol]) for pol in sel.POLICIES}
        frame = pd.DataFrame(rows)
        for policy in sel.POLICIES:
            realised_by_policy[policy] = frame[policy].to_numpy(dtype=float)
            expected_by_policy[policy] = float(frame[f"expected_{policy}"].sum())

        # Paired grouped bootstrap on the per-target realised counts: the unit
        # of independence is the target, and both policies are scored on the
        # same resample so the target draw cancels.
        targets = frame["target"].to_numpy()
        comparisons = {}
        for policy in ("banded", "spread", "naive", "random"):
            diffs = []
            a = realised_by_policy["topk"]
            b = realised_by_policy[policy]
            for idx, _ in S.grouped_resample(targets, n_boot=N_BOOT_POLICY, seed=SEED):
                # Per target, so the number is comparable across budgets. The
                # divisor is the number of draws, not the number of distinct
                # targets drawn: a replicate that happens to draw nine targets
                # still represents a campaign of fifteen.
                diffs.append(float(a[idx].sum() - b[idx].sum()) / len(idx))
            arr = np.asarray(diffs)
            point = float((a.sum() - b.sum()) / len(a))
            lo, hi = np.percentile(arr, [2.5, 97.5])
            comparisons[f"topk_minus_{policy}"] = {
                "per_target_difference": point,
                "ci_lo": float(lo),
                "ci_hi": float(hi),
                "distinguishable": bool(lo > 0 or hi < 0),
                "total_topk": int(a.sum()),
                f"total_{policy}": int(b.sum()),
            }
        out[str(k)] = {
            "totals": {pol: int(realised_by_policy[pol].sum()) for pol in sel.POLICIES},
            "expected_totals": expected_by_policy,
            "n_targets": len(frame),
            "per_target": per_target,
            "comparisons": comparisons,
        }
    return out


def band_informativeness(
    s: np.ndarray, y: np.ndarray, g: np.ndarray, thresholds: tuple[float, ...]
) -> list[dict]:
    """Within-target AUROC of the score *inside* the bands it ranks highest.

    The claim the `banded` policy rests on, tested rather than assumed. If the
    score still orders designs inside its own top band, spreading the budget
    there throws information away; if it does not, concentrating there is a bet
    on noise. Reported with a grouped-bootstrap interval, and declared
    indistinguishable from chance when the interval contains 0.5.
    """
    rows = []
    for thr in thresholds:
        m = s >= thr
        if m.sum() < 20:
            continue
        yb, sb, gb = y[m].astype(float), s[m], g[m]
        point = S.mean_within_target_auroc(yb, sb, gb)
        vals = []
        for idx, relabelled in S.grouped_resample(gb, n_boot=N_BOOT_CURVE, seed=SEED):
            v = S.mean_within_target_auroc(yb[idx], sb[idx], relabelled)
            if v == v:
                vals.append(v)
        lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"), float("nan"))
        n_targets = sum(1 for t in np.unique(gb) if len(np.unique(yb[gb == t])) > 1)
        rows.append(
            {
                "threshold": float(thr),
                "n_designs": int(m.sum()),
                "n_targets_scored": n_targets,
                "binder_rate": float(yb.mean()),
                "within_target_auroc": float(point),
                "ci_lo": float(lo),
                "ci_hi": float(hi),
                "includes_chance": bool(lo <= 0.5 <= hi),
            }
        )
    return rows


# --------------------------------------------------------------------------
# Assembling the artefact
# --------------------------------------------------------------------------


def _git_commit() -> str:
    try:
        return subprocess.run(  # noqa: S603
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance must not stop the fit
        return "unknown"


def build_curve(
    kind: str, s: np.ndarray, y: np.ndarray, g: np.ndarray, budgets=BUDGETS
) -> tuple[cal.CalibrationCurve, dict]:
    """Fit one curve and everything the tool needs beside it."""
    kx, kp, kn = cal.fit_curve(s, y)
    lo_s, hi_s = float(np.nanmin(s)), float(np.nanmax(s))
    grid = np.linspace(lo_s, hi_s, N_GRID)
    band_lo, band_hi = bootstrap_band(s, y, g, grid)
    held = held_out_error(s, y, g)

    bins, dropped = S.calibration_bins(y.astype(float), s, n_bins=10, min_n=5)
    empirical = [
        cal.EmpiricalBin(b.lo, b.hi, b.n, b.mean_predicted, b.observed, b.obs_lo, b.obs_hi)
        for b in bins
    ]

    ratios = {str(k): count_ratios(s, y, g, k) for k in budgets}

    curve = cal.CalibrationCurve(
        score_kind=kind,
        knot_x=[float(v) for v in kx],
        knot_p=[float(v) for v in kp],
        knot_n=[int(v) for v in kn],
        fitted_lo=lo_s,
        fitted_hi=hi_s,
        grid_x=[float(v) for v in grid],
        grid_lo=[float(v) for v in band_lo],
        grid_hi=[float(v) for v in band_hi],
        empirical=empirical,
        held_out_ece=held["ece"],
        held_out_brier=held["brier"],
        constant_brier=held["constant_brier"],
        count_ratios=ratios,
    )
    detail = {
        "kind": kind,
        "n_levels": int(len(np.unique(np.round(kp, 9)))),
        "n_knots": int(len(kx)),
        "fitted_lo": lo_s,
        "fitted_hi": hi_s,
        "held_out": {k: v for k, v in held.items() if k != "oof"},
        "dropped_empirical_bins": [
            {"lo": b.lo, "hi": b.hi, "n": b.n, "observed": b.observed} for b in dropped
        ],
        "count_ratio_range": {k: [float(min(v)), float(max(v))] for k, v in ratios.items() if v},
    }
    return curve, detail


def score_deciles(s: np.ndarray, y: np.ndarray) -> list[dict]:
    """Observed binder rate per score decile, lowest first.

    The direct check on whether the raw score's reliability inverts at the top,
    independent of any fitted model. Every number the report quotes about the
    inversion comes from here (`docs/SPEC.md` section 12.1 rule 3).
    """
    ok = ~np.isnan(s)
    s, y = s[ok], y[ok]
    order = np.argsort(s, kind="mergesort")
    rows = []
    for d, chunk in enumerate(np.array_split(order, 10)):
        rows.append(
            {
                "decile": d + 1,
                "n": int(len(chunk)),
                "score_lo": float(s[chunk].min()),
                "score_hi": float(s[chunk].max()),
                "observed_rate": float(y[chunk].mean()),
            }
        )
    return rows


def top_plateau(curve: cal.CalibrationCurve, s: np.ndarray) -> dict:
    """The highest flat band of the fitted curve, and how many designs it holds.

    The honest form of "the top of the curve carries no further information":
    not that it inverts, but that it is constant over a stated score range.
    """
    kp = np.round(np.asarray(curve.knot_p), 9)
    kx = np.asarray(curve.knot_x)
    top = kp[-1]
    start = float(kx[kp == top].min())
    n = int(np.sum(~np.isnan(s) & (s >= start)))
    return {
        "probability": float(top),
        "score_from": start,
        "n_designs": n,
        "fraction_of_pool": n / int(np.sum(~np.isnan(s))),
    }


def main(force_download: bool = False) -> int:
    """Fit, validate, publish. Returns 0, or 1 if the coverage gate fails."""
    from studies.calibration.report import render

    df, kinds = load_pool(force_download=force_download)
    y = df[LABEL].to_numpy(dtype=float)
    g = df[GROUP].to_numpy()
    default_kind = "ipsae_mean"

    curves: dict[str, cal.CalibrationCurve] = {}
    details: list[dict] = []
    for kind in kinds:
        s = df[kind].to_numpy(dtype=float)
        ok = ~np.isnan(s)
        if ok.sum() < len(s):
            log.info("%s: %d designs have no score", kind, int((~ok).sum()))
        curve, detail = build_curve(kind, s[ok], y[ok], g[ok])
        curves[kind] = curve
        details.append(detail)
        log.info(
            "%-20s levels=%2d held-out ECE=%.4f Brier=%.4f skill=%+.4f",
            kind,
            detail["n_levels"],
            curve.held_out_ece,
            curve.held_out_brier,
            curve.brier_skill,
        )

    s0 = df[default_kind].to_numpy(dtype=float)
    target_rates = {str(t): float(y[g == t].mean()) for t in np.unique(g)}

    log.info("validating the expected-binders claim by replay")
    coverage = validate_expectation(s0, y, g)
    log.info("replaying the budget policies")
    policies = replay_policies(s0, y, g)
    log.info("testing whether the score orders designs inside its own top bands")
    bands = band_informativeness(s0, y, g, (0.70, 0.772, 0.822))
    log.info("estimator sensitivity")
    sens = sensitivity(s0, y, g)

    from studies.retrospective.run_study import vendor_agreement

    va = vendor_agreement(fetch_summary())

    model = cal.CalibrationModel(
        version=MODEL_VERSION,
        fitted_at=datetime.now(UTC).strftime("%Y-%m-%d"),
        fitted_commit=_git_commit(),
        dataset=DATASET,
        dataset_licence=DATASET_LICENCE,
        label=LABEL,
        label_ceiling=float(va["agreement"]),
        n_designs=int(len(df)),
        n_targets=int(df[GROUP].nunique()),
        targets=sorted(str(t) for t in np.unique(g)),
        base_rate=float(y.mean()),
        target_base_rates=target_rates,
        min_bin=cal.MIN_BIN,
        alpha=cal.ALPHA,
        n_boot=N_BOOT_CURVE,
        seed=SEED,
        selected_on=SELECTED_ON,
        curves=curves,
        default_kind=default_kind,
    )
    ARTEFACT.mkdir(parents=True, exist_ok=True)
    model.to_json(ARTEFACT / ARTEFACT_NAME)
    log.info("wrote %s", ARTEFACT / ARTEFACT_NAME)

    summary = {
        "model_version": MODEL_VERSION,
        "fitted_commit": model.fitted_commit,
        "n_designs": model.n_designs,
        "n_targets": model.n_targets,
        "base_rate": model.base_rate,
        "label_ceiling": model.label_ceiling,
        "default_kind": default_kind,
        "min_bin": cal.MIN_BIN,
        "alpha": cal.ALPHA,
        "n_boot": N_BOOT_CURVE,
        "curves": details,
        "coverage": coverage,
        "policies": policies,
        "band_informativeness": bands,
        "score_deciles": score_deciles(s0, y),
        "top_plateau": top_plateau(curves[default_kind], s0),
        "sensitivity": sens,
        "target_base_rates": target_rates,
        "budgets": list(BUDGETS),
    }
    (HERE / "summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8"
    )
    log.info("wrote %s", HERE / "summary.json")

    render(model, summary)

    gate = coverage["modes"]["base_rate_supplied"]["20"]
    ok = gate["n_covered"] >= 13  # 13/15 is the lower end consistent with 95%
    log.info(
        "coverage gate at 20 wells, base rate supplied: %d/%d covered -> %s",
        gate["n_covered"],
        gate["n_folds"],
        "PASS" if ok else "FAIL",
    )
    return 0 if ok else 1
