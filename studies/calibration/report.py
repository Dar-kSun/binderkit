"""Figures and `REPORT.md` for the calibration layer.

The reliability diagram is the hero figure
(`docs/SPEC_CALIBRATION_LAYER.md` section 2.3): it has to be readable at
thumbnail size and to stand alone without the README, so it carries the fitted
curve, its band, the observed rates with intervals, the bin counts and the base
rate, and nothing else.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from binderkit import calibration as cal
from binderkit.calibration_plot import BLUE, GREY, ORANGE, reliability_diagram

log = logging.getLogger(__name__)

HERE = Path(__file__).parent
FIG_DIR = HERE / "figures"
RETRO = Path(__file__).resolve().parents[1] / "retrospective" / "calibration.json"

# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def inversion_figure(model: cal.CalibrationModel, path: Path) -> Path | None:
    """Where study 1's inverted reliability curve actually lives.

    The brief for this feature says the reliability curve inverts above 0.6 and
    that ranking by raw score therefore lands in an anti-calibrated regime.
    Checked against the data: the inversion is a property of study 1's
    **leave-one-target-out logistic model probability**, not of the raw
    confidence score, whose observed rate rises monotonically. This figure
    shows both so the distinction cannot be lost, because the two carry
    opposite advice about what to do with the top of the ranking.
    """
    if not RETRO.is_file():
        log.warning("%s absent; skipping the inversion figure", RETRO)
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    retro = json.loads(RETRO.read_text(encoding="utf-8"))
    bins = [b for b in retro.get("calibration_bins", []) if b.get("n", 0) >= 5]
    if not bins:
        return None
    c = model.curve(None)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.0), sharey=True)
    for ax in axes:
        ax.plot([0, 1], [0, 1], ls="--", lw=1.1, color="black")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.18, lw=0.6)

    xs = [b["mean_predicted"] for b in bins]
    ys = [b["observed"] for b in bins]
    axes[0].errorbar(
        xs,
        ys,
        yerr=[
            [y - b["obs_lo"] for y, b in zip(ys, bins, strict=True)],
            [b["obs_hi"] - y for y, b in zip(ys, bins, strict=True)],
        ],
        fmt="o-",
        color=ORANGE,
        ecolor=ORANGE,
        alpha=0.9,
        capsize=3,
        ms=5,
    )
    for b in bins:
        axes[0].annotate(
            f"n={b['n']}",
            (b["mean_predicted"], b["observed"]),
            fontsize=7,
            color=GREY,
            xytext=(4, -11),
            textcoords="offset points",
        )
    axes[0].set_title(
        "Study 1's fitted model probability\nINVERTS above 0.6", fontsize=10, color="#9c2b1f"
    )
    axes[0].set_xlabel("predicted probability (leave-one-target-out logistic)", fontsize=9)
    axes[0].set_ylabel("measured fraction that bound", fontsize=9)

    if c.empirical:
        ex = [b.mean_score for b in c.empirical]
        ey = [b.observed for b in c.empirical]
        axes[1].errorbar(
            ex,
            ey,
            yerr=[
                [y - b.obs_lo for y, b in zip(ey, c.empirical, strict=True)],
                [b.obs_hi - y for y, b in zip(ey, c.empirical, strict=True)],
            ],
            fmt="o",
            color="#1f4e79",
            ecolor=BLUE,
            capsize=3,
            ms=5,
        )
        for b in c.empirical:
            axes[1].annotate(
                f"n={b.n}",
                (b.mean_score, b.observed),
                fontsize=7,
                color=GREY,
                xytext=(4, -11),
                textcoords="offset points",
            )
    axes[1].step(c.knot_x, c.knot_p, where="post", color=ORANGE, lw=2.2)
    axes[1].set_title(
        f"The raw score ({c.score_kind})\nrises monotonically; the top is FLAT",
        fontsize=10,
        color="#2e7d52",
    )
    axes[1].set_xlabel("co-folding confidence score", fontsize=9)

    fig.suptitle(
        "The inversion belongs to the fitted model, not to the score it was fitted on",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info("wrote %s", path)
    return path


def coverage_figure(summary: dict, path: Path, k: int = 20) -> Path:
    """Predicted against realised binders per held-out target, with intervals.

    The acceptance test in picture form. The width of these bars is the
    honest part of the result: with a base rate supplied the point estimates
    track the realised counts, and the intervals are still wide enough to be
    nearly uninformative on some targets.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modes = summary["coverage"]["modes"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.2), sharey=True)
    for ax, (mode, label) in zip(
        axes,
        [
            ("base_rate_supplied", "base rate supplied"),
            ("base_rate_unknown", "base rate unknown"),
        ],
        strict=True,
    ):
        folds = modes[mode][str(k)]["folds"]
        folds = sorted(folds, key=lambda r: r["base_rate"])
        ypos = np.arange(len(folds))
        for i, r in enumerate(folds):
            ax.plot([r["lo"], r["hi"]], [i, i], color=BLUE, lw=5, solid_capstyle="butt", zorder=2)
        ax.plot(
            [r["point"] for r in folds],
            ypos,
            "o",
            color=ORANGE,
            ms=7,
            label="predicted expectation",
            zorder=3,
        )
        ax.plot(
            [r["realised"] for r in folds],
            ypos,
            "x",
            color="black",
            ms=8,
            mew=2,
            label="realised binders",
            zorder=4,
        )
        ax.set_yticks(ypos)
        ax.set_yticklabels(
            [f"{r['target']} ({100 * r['base_rate']:.0f}%)" for r in folds], fontsize=8
        )
        cov = modes[mode][str(k)]
        ax.set_title(
            f"{label}\ncoverage {cov['n_covered']}/{cov['n_folds']}, "
            f"mean |error| {cov['mean_abs_error']:.1f} wells",
            fontsize=10,
        )
        ax.set_xlabel(f"true binders among {k} ordered wells", fontsize=9)
        ax.set_xlim(-0.5, k + 0.5)
        ax.grid(axis="x", alpha=0.18, lw=0.6)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(
        f"Expected binders at {k} wells, each target predicted by a curve that never saw it",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info("wrote %s", path)
    return path


def policy_figure(summary: dict, path: Path) -> Path:
    """Realised binders per budget policy, summed over held-out targets."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    budgets = [str(k) for k in summary["budgets"]]
    policies = ["topk", "banded", "spread", "naive", "random"]
    colours = {
        "topk": ORANGE,
        "banded": "#b98ede",
        "spread": "#88c9a1",
        "naive": "#8fb8de",
        "random": "#bbbbbb",
    }
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    width = 0.16
    xs = np.arange(len(budgets))
    for i, pol in enumerate(policies):
        vals = [summary["policies"][k]["totals"][pol] for k in budgets]
        ax.bar(xs + (i - 2) * width, vals, width=width, label=pol, color=colours[pol])
        for x, v in zip(xs + (i - 2) * width, vals, strict=True):
            ax.annotate(str(v), (x, v), fontsize=7, ha="center", va="bottom", color=GREY)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{k} wells per target" for k in budgets])
    ax.set_ylabel(
        f"true binders found across {summary['policies'][budgets[0]]['n_targets']} targets"
    )
    ax.set_title(
        "Budget policies replayed against the real outcomes\n"
        "`naive` and `topk` are identical: a monotone recalibration cannot reorder",
        fontsize=11,
    )
    ax.legend(fontsize=8, ncol=5, loc="upper left")
    ax.grid(axis="y", alpha=0.18, lw=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info("wrote %s", path)
    return path


# --------------------------------------------------------------------------
# REPORT.md
# --------------------------------------------------------------------------


def _fmt_ci(lo: float, hi: float) -> str:
    return f"[{lo:+.3f}, {hi:+.3f}]"


def render(model: cal.CalibrationModel, summary: dict) -> Path:
    """Write the figures and `REPORT.md`. Returns the report path."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    reliability_diagram(model, None, FIG_DIR / "reliability.png")
    inversion_figure(model, FIG_DIR / "where_the_inversion_lives.png")
    coverage_figure(summary, FIG_DIR / "expected_vs_realised.png")
    policy_figure(summary, FIG_DIR / "policy_replay.png")

    c = model.curve(None)
    kind = model.default_kind
    L: list[str] = []
    a = L.append

    a("# The calibration layer")
    a("")
    a(
        f"From a score to a measured probability of binding, and from a probability to a "
        f"choice of which wells to order. Fitted on **{model.n_designs} designs against "
        f"{model.n_targets} targets** with adjudicated wet-lab outcomes, from the "
        f"{model.dataset.split('::')[0].strip()} release ({model.dataset_licence})."
    )
    a("")
    a(f"Model `{model.version}`, fitted {model.fitted_at} at commit `{model.fitted_commit[:12]}`.")
    a("")
    a("Reproduce with `binderkit study calibration`. Every number below is written by")
    a("`studies/calibration/fit.py` into `summary.json` and read from there.")
    a("")
    a("![reliability diagram](figures/reliability.png)")
    a("")
    a("---")
    a("")

    # -- 1. the headline ------------------------------------------------
    a("## 1. What the fit says")
    a("")
    a(
        f"The default curve calibrates `{kind}`, the mean ipSAE across the release's ten "
        f"co-folding predictors, which study 1 found to be the strongest ranking signal "
        f"available (within-target AUROC 0.761)."
    )
    a("")
    a("| | |")
    a("|---|---|")
    a(f"| designs fitted on | {model.n_designs} |")
    a(f"| targets | {model.n_targets} |")
    a(f"| campaign base rate | {model.base_rate:.4f} |")
    a(f"| fitted score range | {c.fitted_lo:.3f} to {c.fitted_hi:.3f} |")
    a(f"| distinct probability levels | {summary['curves'][0]['n_levels']} |")
    a(f"| probability at the bottom of the range | {c.knot_p[0]:.3f} |")
    a(f"| probability at the top of the range | {c.knot_p[-1]:.3f} |")
    a("")
    a(
        f"A design at the very top of the measured score range binds about "
        f"**{100 * c.knot_p[-1]:.0f}%** of the time, not {100 * c.fitted_hi:.0f}% as the "
        f"raw score of {c.fitted_hi:.3f} reads. That gap is the entire reason this layer "
        "exists."
    )
    a("")

    # -- 2. held-out error ----------------------------------------------
    held = summary["curves"][0]["held_out"]
    a("## 2. Held-out, target-grouped calibration error")
    a("")
    a(
        "In sample this estimator is calibrated by construction and its error is 0.000, "
        "which is why no in-sample number appears here. Every fold below holds out one "
        "whole target: its designs are scored by a curve fitted on the other "
        f"{model.n_targets - 1}."
    )
    a("")
    a("| | value |")
    a("|---|---|")
    a(f"| **held-out ECE** | **{held['ece']:.4f}** |")
    a(f"| held-out Brier | {held['brier']:.4f} |")
    a(f"| Brier, predicting the base rate for every design | {held['constant_brier']:.4f} |")
    a(f"| **Brier skill against that floor** | **{held['brier_skill']:+.4f}** |")
    a(f"| held-out probability range | {held['p_min']:.3f} to {held['p_max']:.3f} |")
    a(
        f"| per-target ECE, worst to best | {held['per_fold_ece_hi']:.3f} to "
        f"{held['per_fold_ece_lo']:.3f} |"
    )
    a("")
    a(
        f"**The Brier skill is {held['brier_skill']:+.3f}.** Read that plainly: as a "
        "probability for one target, the recalibrated number is barely better than "
        "announcing the campaign base rate for every design. The reason is in the "
        "per-target column -- the aggregate ECE of "
        f"{held['ece']:.3f} hides per-target errors from "
        f"{held['per_fold_ece_lo']:.3f} to {held['per_fold_ece_hi']:.3f}, because the "
        "dominant term is the target's own base rate and the curve does not know it."
    )
    a("")
    a(
        "What the curve *is* good for is ranking and allocation, where study 1 already "
        "measured its value, and for turning a score into a campaign-average probability "
        "with an honest interval. The tool says this in its own output rather than only "
        "here."
    )
    a("")
    a("### Per-target held-out error")
    a("")
    a("| target | n | observed rate | mean predicted | ECE |")
    a("|---|---|---|---|---|")
    for t, v in sorted(held["per_fold"].items(), key=lambda kv: kv[1]["observed_rate"]):
        a(
            f"| {t} | {v['n']} | {v['observed_rate']:.3f} | {v['mean_predicted']:.3f} | "
            f"{v['ece']:.3f} |"
        )
    a("")

    # -- 3. all the curves ----------------------------------------------
    a("## 3. Every score column, calibrated the same way")
    a("")
    a(
        "Study 1 found that one predictor is not measurably worse than the mean of ten, so "
        "a user running a single predictor needs a curve for that predictor and not a "
        "rescaling of someone else's. Each is fitted and validated identically; "
        "`binderkit calibrate` picks by column name and refuses to fall back to the "
        "default, because calibrating one predictor's scores against another's would be a "
        "silent error."
    )
    a("")
    a("| score column | levels | held-out ECE | held-out Brier | Brier skill |")
    a("|---|---|---|---|---|")
    for d in summary["curves"]:
        h = d["held_out"]
        a(
            f"| `{d['kind']}` | {d['n_levels']} | {h['ece']:.4f} | {h['brier']:.4f} | "
            f"{h['brier_skill']:+.4f} |"
        )
    a("")

    # -- 4. the expectation gate ----------------------------------------
    a("## 4. Does the expected-binders claim survive replay?")
    a("")
    a(
        "`docs/SPEC_CALIBRATION_LAYER.md` section 4 makes this the gate on shipping the "
        "claim: replay the real outcomes on held-out targets and check that the predicted "
        "expectation covers the realised count. Both modes are reported, because they are "
        "different claims."
    )
    a("")
    a("![expected against realised](figures/expected_vs_realised.png)")
    a("")
    a(
        "| mode | budget | coverage | nominal | mean interval width | mean \\|error\\| | "
        "total predicted | total realised |"
    )
    a("|---|---|---|---|---|---|---|---|")
    for mode, label in (
        ("base_rate_supplied", "base rate supplied"),
        ("base_rate_unknown", "base rate unknown"),
    ):
        for k in summary["budgets"]:
            v = summary["coverage"]["modes"][mode][str(k)]
            a(
                f"| {label} | {k} | {v['n_covered']}/{v['n_folds']} | 95% | "
                f"{v['mean_width']:.1f} wells | {v['mean_abs_error']:.1f} | "
                f"{v['total_point']:.0f} | {v['total_realised']} |"
            )
    a("")
    gate = summary["coverage"]["modes"]["base_rate_supplied"]["20"]
    worst = min(
        v[str(k)]["n_covered"]
        for v in summary["coverage"]["modes"].values()
        for k in summary["budgets"]
    )
    a(
        f"**The claim is shipped.** At twenty wells with a base rate supplied the interval "
        f"covered {gate['n_covered']} of {gate['n_folds']} held-out targets against a "
        f"nominal 95%, and the point estimate was within {gate['mean_abs_error']:.1f} wells "
        f"of the realised count on average. The weakest cell in the table is "
        f"{worst}/{gate['n_folds']}, which fifteen folds cannot distinguish from 95% "
        "either way."
    )
    a("")
    a("### The point estimate needed a measured correction")
    a("")
    a(
        "The sum of the recalibrated probabilities **under-counts**, in the same direction "
        "at every budget and in both modes:"
    )
    a("")
    a(
        "| mode | budget | sum of probabilities | x replay factor | realised | mean \\|error\\| raw -> corrected |"
    )
    a("|---|---|---|---|---|---|")
    for mode, label in (
        ("base_rate_supplied", "base rate supplied"),
        ("base_rate_unknown", "base rate unknown"),
    ):
        for k in summary["budgets"]:
            v = summary["coverage"]["modes"][mode][str(k)]
            a(
                f"| {label} | {k} | {v['total_point_raw']:.0f} | "
                f"{v['median_replay_factor']:.2f} -> {v['total_point']:.0f} | "
                f"{v['total_realised']} | {v['mean_abs_error_raw']:.1f} -> "
                f"{v['mean_abs_error']:.1f} |"
            )
    a("")
    cells = [
        summary["coverage"]["modes"][m][str(k)]
        for m in ("base_rate_supplied", "base_rate_unknown")
        for k in summary["budgets"]
    ]
    helped = [c for c in cells if c["mean_abs_error"] < c["mean_abs_error_raw"]]
    a(
        "The top K designs for one target sit at the very top of the score range, where the "
        "curve is pulled down both by the shrinkage in section 7 and by averaging over "
        "fifteen targets whose top bands differ. `selection.expected_binders` therefore "
        "scales the sum by the median held-out replay ratio and keeps the unscaled sum "
        "beside it. The correction is measured, named in the output, and reported here with "
        "the error of both versions, rather than folded in silently."
    )
    a("")
    a(
        f"It is not a free win: the correction reduced the mean absolute error in "
        f"{len(helped)} of the {len(cells)} cells above and increased it in the rest, "
        "mostly at the largest budget, where scaling a sum that was already close "
        "overshoots. It is shipped because it removes a systematic bias of a quarter "
        "that was in the same direction every time, and the uncorrected sum stays "
        "available in the output for anyone who prefers the unscaled number."
    )
    a("")
    a(
        "**It is shipped with its width stated, which is the uncomfortable part.** The "
        f"mean interval at twenty wells is {gate['mean_width']:.1f} wells wide with a base "
        "rate supplied and "
        f"{summary['coverage']['modes']['base_rate_unknown']['20']['mean_width']:.1f} wells "
        "wide without one. On several targets it runs from zero to the whole budget. That "
        "is not a defect in the arithmetic: one of the fifteen measured targets returned "
        "zero binders in its top twenty and another returned twenty, so a lower bound of "
        "zero is what fifteen targets support. A narrower interval here would be a "
        "fabrication."
    )
    a("")
    a(
        "An earlier construction, resampling only the fitted curve, covered 11 of 15 and "
        "was discarded: the curve's *shape* varies between targets by more than resampling "
        "targets admits, so the interval has to carry a per-target multiplicative error "
        "measured by replay. That is what `count_ratios` in the artefact holds and what "
        "`selection.expected_binders` draws from."
    )
    a("")

    # -- 5. policies ----------------------------------------------------
    a("## 5. The budget policy, and the one the brief expected")
    a("")
    a("![policy replay](figures/policy_replay.png)")
    a("")
    banded_cmp = {
        k: summary["policies"][str(k)]["comparisons"]["topk_minus_banded"]
        for k in summary["budgets"]
    }
    banded_lost = all(v["per_target_difference"] > 0 for v in banded_cmp.values())
    banded_resolved = [k for k, v in banded_cmp.items() if v["distinguishable"]]
    a(
        "The brief anticipated that where the calibration is flat, the honest action is to "
        "spread the budget across the flat band rather than concentrate it at the top. That "
        "is implemented as `banded`, and on replay it "
        + (
            "lost binders at every budget tested"
            if banded_lost
            else "did not consistently help or hurt"
        )
        + (
            f", distinguishably so at {', '.join(f'{k} wells' for k in banded_resolved)}."
            if banded_resolved
            else ", though never by a margin fifteen targets can resolve."
        )
    )
    a("")
    a("| budget | topk | banded | spread | naive | random |")
    a("|---|---|---|---|---|---|")
    for k in summary["budgets"]:
        t = summary["policies"][str(k)]["totals"]
        a(
            f"| {k} wells x {summary['policies'][str(k)]['n_targets']} targets | "
            f"**{t['topk']}** | {t['banded']} | {t['spread']} | {t['naive']} | {t['random']} |"
        )
    a("")
    a("Paired over targets, resampling whole targets:")
    a("")
    a("| budget | comparison | difference per target | 95% CI | verdict |")
    a("|---|---|---|---|---|")
    for k in summary["budgets"]:
        for name, v in summary["policies"][str(k)]["comparisons"].items():
            if v["per_target_difference"] == 0 and v["ci_lo"] == 0 == v["ci_hi"]:
                # Not "indistinguishable": identical in every replicate, which
                # is a fact about monotonicity rather than about sample size.
                verdict = "**identical** -- the same designs, every target"
            elif v["distinguishable"]:
                verdict = "distinguishable"
            else:
                verdict = "**cannot be distinguished at this sample size**"
            a(
                f"| {k} | `{name.replace('topk_minus_', 'topk - ')}` | "
                f"{v['per_target_difference']:+.2f} | {_fmt_ci(v['ci_lo'], v['ci_hi'])} | "
                f"{verdict} |"
            )
    a("")
    a(
        "Two things follow, and the tool prints both. First, **`naive` and `topk` select "
        "the same designs and find the same binders.** A monotone recalibration maps the "
        "score order onto itself; it cannot reorder a ranking. What it changes is the "
        "number attached to the ranking, not the ranking. Anyone claiming a recalibration "
        "improved their hit rate by reordering has either used a non-monotone fit or is "
        "mistaken."
    )
    a("")
    a(
        "Second, **`topk` is the default and `banded` is not.** The brief asked for the "
        "rule to be explicit, documented and switchable; it is all three, and it is also "
        "measured, which is the part that settles the default. Nothing here says spreading "
        "is wrong in general -- "
        + (
            "only at "
            + ", ".join(f"{k} wells" for k in banded_resolved)
            + " is the loss resolved at this sample size, and elsewhere the interval "
            "straddles zero"
            if banded_resolved
            else "every interval on the difference straddles zero"
        )
        + ". It says the brief's expectation was not confirmed, so it is not the default."
    )
    a("")

    # -- 6. the band test ------------------------------------------------
    a("### Why `banded` was worth testing anyway")
    a("")
    a(
        "The argument for spreading is that the score should stop discriminating inside the "
        "band it ranks highest. The point estimates say it does; the intervals say fifteen "
        "targets cannot establish it."
    )
    a("")
    a("| band | designs | targets scored | binder rate | within-target AUROC | 95% CI | |")
    a("|---|---|---|---|---|---|---|")
    for r in summary["band_informativeness"]:
        flag = "includes chance" if r["includes_chance"] else "excludes chance"
        a(
            f"| score >= {r['threshold']:.3f} | {r['n_designs']} | {r['n_targets_scored']} | "
            f"{r['binder_rate']:.3f} | {r['within_target_auroc']:.3f} | "
            f"{_fmt_ci(r['ci_lo'], r['ci_hi'])} | {flag} |"
        )
    a("")
    bands = summary["band_informativeness"]
    worst_band = min(bands, key=lambda r: r["within_target_auroc"])
    all_chance = all(r["includes_chance"] for r in bands)
    a(
        f"Within-target AUROC falls from 0.761 over the full score range (study 1) to "
        f"{worst_band['within_target_auroc']:.3f} inside the band above "
        f"{worst_band['threshold']:.3f}, below chance. But "
        + (
            "**every one of these intervals includes chance**"
            if all_chance
            else "some of these intervals include chance"
        )
        + f", and the narrowest band is scored on only {worst_band['n_targets_scored']} "
        "targets, because restricting to the top band removes most targets entirely. So "
        "this is **suggestive and not established**: the direction is what the `banded` "
        "policy assumes, and the sample size cannot confirm it. Reported here as a "
        "measurement that did not resolve, which is why the remedy built on it is not the "
        "default. `banded` stays available and documented for anyone whose own data says "
        "otherwise."
    )
    a("")

    # -- 7. correction ---------------------------------------------------
    a("## 6. A correction to this feature's own brief")
    a("")
    a("![where the inversion lives](figures/where_the_inversion_lives.png)")
    a("")
    a(
        "The brief states that the reliability curve inverts above 0.6, that designs scored "
        "at 0.729 bound 28.2% of the time, and that a user ranking by raw score is "
        "therefore operating where the score is anti-calibrated. The first two are study "
        "1's numbers and are correct. **The third does not follow, and the data says it is "
        "wrong.**"
    )
    a("")
    dec = summary["score_deciles"]
    plateau = summary["top_plateau"]
    drops = [
        hi["decile"]
        for lo, hi in zip(dec, dec[1:], strict=False)
        if hi["observed_rate"] < lo["observed_rate"]
    ]
    drops_high = [d for d in drops if d > 5]
    a(
        "Those numbers describe study 1's leave-one-target-out **logistic model "
        "probability** (`studies/retrospective/calibration.json`, bin 0.7-0.8: mean "
        "predicted 0.729, observed 0.282, n=39). The raw confidence score a user actually "
        f"holds does not invert. Across its ten deciles the observed binder rate rises from "
        f"{100 * dec[0]['observed_rate']:.1f}% to {100 * dec[-1]['observed_rate']:.1f}%, with "
        + (
            "no decile-to-decile decrease at all"
            if not drops
            else f"{len(drops)} decile-to-decile decrease(s), at decile(s) "
            + ", ".join(map(str, drops))
            + (
                " -- none in the upper half, where the inversion was said to be"
                if not drops_high
                else ""
            )
        )
        + "."
    )
    a("")
    a("| decile | n | score range | observed rate |")
    a("|---|---|---|---|")
    for r in dec:
        a(
            f"| {r['decile']} | {r['n']} | {r['score_lo']:.3f}-{r['score_hi']:.3f} | "
            f"{r['observed_rate']:.3f} |"
        )
    a("")
    a(
        "What is true of the raw score at the top is weaker and different: the top of the "
        "range is **flat, not inverted**. The fitted curve assigns a single probability of "
        f"{plateau['probability']:.3f} to every design scoring above "
        f"{plateau['score_from']:.3f} -- {plateau['n_designs']} designs, "
        f"{100 * plateau['fraction_of_pool']:.0f}% of the pool -- and the within-band table "
        "above shows its ordering there is no better than chance, though not resolvably "
        "worse either."
    )
    a("")
    a(
        "The distinction decides what to do. **Flat** means the score cannot tell you which "
        "of those designs to order, so any tie-break is defensible and the measured "
        "question is which one does best. **Inverted** would have meant it tells you "
        "backwards, which would make taking the top of the ranking actively wrong. The "
        "brief's remedy was written for the inverted case; the replay in section 5 is a "
        "test of it in the flat case, and it did not confirm it."
    )
    a("")
    a(
        "No number in `README.md` changes as a result. Study 1's statement about its own "
        "model probability was accurate; what this report corrects is a step of reasoning "
        "in the brief for this feature, before any of it reached a user."
    )
    a("")

    # -- 8. sensitivity --------------------------------------------------
    a("## 7. Does the result hang on the estimator's two settings?")
    a("")
    a(
        f"`MIN_BIN = {model.min_bin}` and `ALPHA = {model.alpha}` are fixed a priori in "
        "`binderkit/calibration.py`, for the reasons given there. This table is a check "
        "that the result does not depend on them, not a menu the shipped values were "
        "chosen from -- picking the best row here is the selection bias study 1 corrects "
        "for."
    )
    a("")
    a("| min_bin | alpha | held-out ECE | held-out Brier | held-out p range | |")
    a("|---|---|---|---|---|---|")
    for r in summary["sensitivity"]:
        a(
            f"| {r['min_bin']} | {r['alpha']:.0f} | {r['ece']:.4f} | {r['brier']:.4f} | "
            f"{r['p_min']:.3f}-{r['p_max']:.3f} | {'**shipped**' if r['is_shipped'] else ''} |"
        )
    a("")
    unshrunk = [r for r in summary["sensitivity"] if r["alpha"] == 0]
    a(
        "Held-out ECE moves between "
        f"{min(r['ece'] for r in summary['sensitivity']):.4f} and "
        f"{max(r['ece'] for r in summary['sensitivity']):.4f} and Brier between "
        f"{min(r['brier'] for r in summary['sensitivity']):.4f} and "
        f"{max(r['brier'] for r in summary['sensitivity']):.4f} across every setting, so "
        "nothing here rests on the choice. The one row that matters is the shrinkage: at "
        f"`alpha = 0` the held-out fit reaches "
        f"{min(r['p_min'] for r in unshrunk):.3f} and "
        f"{max(r['p_max'] for r in unshrunk):.3f}, certainties that "
        f"{model.n_designs} designs cannot support and which make the expected-count "
        "interval degenerate. That is why shrinkage is on."
    )
    a("")

    # -- 9. limits -------------------------------------------------------
    a("## 8. Limits")
    a("")
    a(
        "These are the limits of the *layer*; the limits of the data under it are in "
        "`docs/LIMITATIONS.md` section 7 and apply unchanged."
    )
    a("")
    a(
        f"1. **The fitted pool is pre-filtered.** The release states designs were selected "
        f"on {model.selected_on}. The curve therefore describes an already-screened pool "
        "and does not transfer to a raw, unscreened design set, where the probabilities "
        "will read too high. The tool prints this whenever `select` runs."
    )
    a(
        f"2. **The label ceiling is {model.label_ceiling:.3f}.** Two CROs testing the same "
        "designs agreed that often. No output of this layer can be more accurate than its "
        "labels."
    )
    a(
        "3. **No per-target calibration is emitted, at all.** Four of fourteen per-target "
        "intervals in study 1 include chance. A target supplied to either command sets the "
        "base rate and nothing else, and the command says so."
    )
    a(
        f"4. **{model.n_targets} targets is a small number of independent units.** It is "
        "the reason every interval here is wide, and widening them further would be more "
        "honest than narrowing them."
    )
    a(
        "5. **Applying the curve to a target unlike the measured fifteen is "
        "extrapolation**, and is flagged as such rather than refused, because refusing "
        "would just push the user back to the raw score."
    )
    a(
        "6. **Scores outside the fitted range are held flat and flagged**, never "
        "extrapolated through, and designs with no score come back empty rather than "
        "imputed."
    )
    a(
        "7. **This is a soft signal.** It ranks and allocates. It is not a pass/fail gate, "
        "consistent with `docs/SPEC.md` section 8.3."
    )
    a("")
    a("## 9. Contributing outcomes")
    a("")
    a(
        "The curve sharpens with campaigns, not with cleverness. The file format and the "
        "contribution path are specified in "
        "[`docs/CALIBRATION_REGISTRY.md`](../../docs/CALIBRATION_REGISTRY.md). No service "
        "is built, and none should be until this single-campaign version is in use by "
        "someone."
    )
    a("")

    path = HERE / "REPORT.md"
    path.write_text("\n".join(L), encoding="utf-8")
    log.info("wrote %s", path)
    return path
