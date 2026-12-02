"""The reliability diagram (`docs/SPEC_CALIBRATION_LAYER.md` section 2.3).

Lives in the package rather than in `studies/` because `binderkit calibrate
--plot` must work from an installed wheel, with no study code and no download.
Everything it draws comes out of the fitted artefact.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from binderkit import calibration as cal

log = logging.getLogger(__name__)

ORANGE = "#d97757"
BLUE = "#8fb8de"
GREY = "#444444"


def reliability_diagram(
    model: cal.CalibrationModel, kind: str | None, path: Path, *, dpi: int = 150
) -> Path:
    """Draw the hero figure and save it as an image file."""
    fig = reliability_figure(model, kind)  # selects the Agg backend
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    log.info("wrote %s", path)
    return path


def reliability_svg(model: cal.CalibrationModel, kind: str | None) -> str:
    """The hero figure as inline SVG, for embedding in a self-contained page."""
    fig = reliability_figure(model, kind)  # selects the Agg backend
    import matplotlib.pyplot as plt

    from binderkit.report_html import inline_svg

    svg = inline_svg(fig)
    plt.close(fig)
    return svg


def reliability_figure(model: cal.CalibrationModel, kind: str | None):  # noqa: ANN201
    """The hero figure: measured binding rate against confidence score.

    Draws, in one panel: the diagonal a perfectly calibrated score would lie
    on; the observed binder rate per score bin with its Wilson interval and
    design count; the fitted monotone curve; the grouped-bootstrap band around
    it; and the campaign base rate. Everything a reader needs to see that the
    score is not a probability, and what it maps to instead.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = model.curve(kind)
    fig, ax = plt.subplots(figsize=(6.4, 6.0))

    ax.plot(
        [0, 1],
        [0, 1],
        ls="--",
        lw=1.2,
        color="black",
        label="if the score were a probability",
        zorder=1,
    )
    ax.axhline(
        model.base_rate,
        ls=":",
        lw=1.2,
        color=GREY,
        label=f"campaign base rate ({model.base_rate:.3f})",
        zorder=1,
    )

    if c.grid_x:
        ax.fill_between(
            c.grid_x,
            c.grid_lo,
            c.grid_hi,
            color=ORANGE,
            alpha=0.22,
            lw=0,
            label="95% band, resampling whole targets",
            zorder=2,
        )
    # Drawn as steps, because that is what the fit is: fourteen levels, each
    # backed by at least MIN_BIN designs, not a smooth curve through 1,320.
    # Extend the last level to the top of the fitted range: the final knot is a
    # bin mean, and the level holds to the highest score the fit actually saw.
    step_x = [*c.knot_x, c.fitted_hi]
    step_p = [*c.knot_p, c.knot_p[-1]]
    ax.step(
        step_x,
        step_p,
        where="post",
        color=ORANGE,
        lw=2.4,
        label="fitted monotone calibration",
        zorder=4,
    )

    if c.empirical:
        xs = np.array([b.mean_score for b in c.empirical])
        ys = np.array([b.observed for b in c.empirical])
        lo = ys - np.array([b.obs_lo for b in c.empirical])
        hi = np.array([b.obs_hi for b in c.empirical]) - ys
        ax.errorbar(
            xs,
            ys,
            yerr=[lo, hi],
            fmt="o",
            ms=5,
            color="#1f4e79",
            ecolor=BLUE,
            elinewidth=1.6,
            capsize=3,
            label="observed rate per score bin (95% Wilson)",
            zorder=5,
        )
        for b in c.empirical:
            ax.annotate(
                f"n={b.n}",
                (b.mean_score, b.observed),
                fontsize=7,
                color=GREY,
                xytext=(4, -11),
                textcoords="offset points",
                zorder=6,
            )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("measured fraction that bound", fontsize=10)
    ax.set_xlabel(
        f"co-folding confidence score ({c.score_kind})\n"
        f"{model.n_designs:,} designs | {model.n_targets} targets | wet-lab outcomes | "
        f"held-out ECE {c.held_out_ece:.3f}",
        fontsize=9,
        labelpad=8,
    )
    ax.set_title("A confidence score is not a probability of binding", fontsize=12.5, pad=12)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)
    ax.grid(alpha=0.18, lw=0.6)
    fig.tight_layout()
    return fig
