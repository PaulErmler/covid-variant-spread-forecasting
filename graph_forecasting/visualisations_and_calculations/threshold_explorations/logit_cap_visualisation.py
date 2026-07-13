"""
Visualise the effect of the MAX_LOGIT_VALUE cap on the proportion_logit feature.

Production caps ONLY the upper bound at +MAX_LOGIT_VALUE (= 6.0); the lower tail
is left uncapped (down to ≈ −13.8 via the epsilon = 1e-6 floor on the proportion).

Produces a 2-row × 5-column figure (one column per aggregation level):
  Row 1 – proportion_logit distribution (log-scale bar chart) per level
  Row 2 – Cap-cause split (capped rows only) per level:
             upper cap p=1 | upper cap overflow  (no lower cap)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    VARIANT_FEATURES_PATH,
    MAX_LOGIT_VALUE,
    LEVEL_FILES,
    IMAGES_BASE_PATH,
)
from visualisations_and_calculations.threshold_explorations.check_logit_cap import (
    load_and_annotate,
    DEFAULT_CAP_LOWER,
    DEFAULT_CAP_UPPER,
)
from visualisations_and_calculations.common.style import (
    COLORS, FONT, GRID_ALPHA, apply_style, save_figure,
)

apply_style()

IMAGES_PATH = IMAGES_BASE_PATH / "logit_cap"

CAP = MAX_LOGIT_VALUE


from visualisations_and_calculations.common.io import load_level_data


def load_all(cap_lower: float = DEFAULT_CAP_LOWER,
             cap_upper: float = DEFAULT_CAP_UPPER) -> pd.DataFrame:
    data = load_level_data(
        VARIANT_FEATURES_PATH, LEVEL_FILES,
        loader=lambda p: load_and_annotate(p, cap_lower=cap_lower, cap_upper=cap_upper),
    )
    frames = []
    for level, df in data.items():
        df["level"] = level
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _make_dist_bins(cap_lower: float, cap_upper: float):
    """Build distribution bins and labels that adapt to the cap values.

    Production caps only the upper bound, so the default (cap_lower = -inf) uses
    an open left tail (a single "≤ …" catch bin) with width-2 inner bins and a
    highlighted "= +cap" bin. A finite cap_lower (exploration mode) falls back to
    a symmetric layout with a highlighted bin at each cap.
    """
    cu = cap_upper
    if not np.isfinite(cap_lower):
        start = cu - 12.0
        inner = list(np.arange(start, cu, 2.0))  # e.g. -6,-4,-2,0,2,4 for cu=6
        bins = [-np.inf] + inner + [cu - 1e-9, cu + 0.0001]
        labels = [f"≤ {start:.0f}"]
        labels += [f"({inner[i]:.0f},\n{inner[i+1]:.0f}]" for i in range(len(inner) - 1)]
        labels += [f"({inner[-1]:.0f},\n{cu:.0f})", f"= +{cu:.0f}\n(cap)"]
        colors = [COLORS.BLUE] * (len(labels) - 1) + [COLORS.RED]
        return bins, labels, colors

    # Finite (symmetric) exploration mode: highlight both caps.
    ticks = sorted({round(v) for v in
                    np.arange(max(cap_lower + 1, -10), min(cap_upper, 11), 1)
                    if cap_lower < v < cap_upper})
    bins   = [cap_lower - 0.0001, cap_lower + 1e-9] + ticks + [cap_upper - 1e-9, cap_upper + 0.0001]
    n_inner = len(bins) - 3
    labels = ([f"={cap_lower:.0f}\n(cap)"]
              + [f"({bins[i]:.0f},\n{bins[i+1]:.0f}]" for i in range(1, n_inner + 1)]
              + [f"={cap_upper:.0f}\n(cap)"])
    colors = ([COLORS.PURPLE]
              + [COLORS.BLUE] * n_inner
              + [COLORS.RED])
    return bins, labels, colors


def _plot_distribution(ax: plt.Axes, sub: pd.DataFrame, level: str,
                       show_ylabel: bool, cap_lower: float, cap_upper: float) -> None:
    """Row 1: log-scale logit distribution for one level."""
    n = len(sub)
    bins, labels, colors = _make_dist_bins(cap_lower, cap_upper)
    counts = pd.cut(sub["proportion_logit"], bins=bins,
                    labels=labels, include_lowest=True).value_counts().sort_index()

    bars = ax.bar(range(len(labels)), counts.values,
                  color=colors, edgecolor="white", linewidth=0.5)

    ax.set_yscale("log")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=FONT.TICK_SMALL)
    ax.set_title(level, fontsize=FONT.TITLE_MEDIUM, fontweight="bold")
    if show_ylabel:
        ax.set_ylabel("Count (log scale)", fontsize=FONT.AXIS_LABEL)
    ax.grid(axis="y", linestyle="--", alpha=GRID_ALPHA)
    ax.spines[["top", "right"]].set_visible(False)

    for bar, cnt in zip(bars, counts.values):
        if cnt == 0:
            continue
        pct = cnt / n * 100
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.2,
                f"{pct:.3f}%", ha="center", va="bottom", fontsize=FONT.TICK_SMALL,
                rotation=90)


def _plot_cap_cause_text(ax: plt.Axes, sub: pd.DataFrame, cap_lower: float,
                         cap_upper: float, show_label: bool) -> None:
    """Row 2: text box summarising the three cap-cause counts for one level."""
    ax.set_axis_off()

    n        = len(sub)
    n_up1    = (sub["cap_cause"] == "upper_cap_p1").sum()
    n_upv    = (sub["cap_cause"] == "upper_cap_overflow").sum()
    n_capped = n_up1 + n_upv

    def _fmt(count):
        return f"{count:,}  ({count/n*100:.3f}%)"

    lines = [
        ("Total capped",                        f"{n_capped:,}  ({n_capped/n*100:.2f}%)", COLORS.DARK),
        ("Upper cap  p = 1",                    _fmt(n_up1), COLORS.RED),
        (f"Upper cap  logit ≥ +{cap_upper:.0f}", _fmt(n_upv), COLORS.AMBER),
        ("Lower cap",                           "none (uncapped)", COLORS.MID_GRAY),
    ]

    y_positions = [0.78, 0.52, 0.30, 0.08]
    for (label, value, color), y in zip(lines, y_positions):
        ax.text(0.05, y + 0.12, label, transform=ax.transAxes,
                fontsize=FONT.ANNOT_LARGE, color=COLORS.MID_GRAY, va="bottom")
        ax.text(0.05, y, value, transform=ax.transAxes,
                fontsize=FONT.AXIS_LABEL, fontweight="bold", color=color, va="bottom")



def plot(df_all: pd.DataFrame,
         cap_lower: float = DEFAULT_CAP_LOWER,
         cap_upper: float = DEFAULT_CAP_UPPER,
         output_filename: str = "logit_cap_analysis.pdf",
         figsize: tuple = (16, 7),
         dpi: int = 300,
         show_plot: bool = False) -> Path:

    levels   = list(LEVEL_FILES.keys())
    fig, axes = plt.subplots(2, len(levels), figsize=figsize)

    fig.suptitle(f"Logit proportion  |  upper cap: +{cap_upper:.0f}  (lower tail uncapped)",
                 fontsize=FONT.TITLE_MEDIUM, fontweight="bold", y=1.01)

    for col, level in enumerate(levels):
        sub         = df_all[df_all["level"] == level]
        show_ylabel = col == 0
        _plot_distribution(axes[0, col], sub, level, show_ylabel, cap_lower, cap_upper)
        _plot_cap_cause_text(axes[1, col], sub, cap_lower, cap_upper, show_ylabel)

    # Row label for top panel only
    fig.text(0.005, 0.73, "Logit proportion\ndistribution", va="center", ha="left",
             fontsize=FONT.AXIS_LABEL, style="italic", rotation=90)

    plt.tight_layout(rect=[0.02, 0.0, 1.0, 1.0])

    return save_figure(fig, IMAGES_PATH, output_filename, dpi, show_plot)


def main(cap_lower: float = DEFAULT_CAP_LOWER,
         cap_upper: float = DEFAULT_CAP_UPPER,
         output_filename: str = "logit_cap_analysis.pdf",
         show_plot: bool = False) -> None:
    print(f"Loading and annotating feature files  (cap=[{cap_lower}, {cap_upper}]) …")
    df_all = load_all(cap_lower=cap_lower, cap_upper=cap_upper)
    print(f"Loaded {len(df_all):,} rows total.\n")
    plot(df_all, cap_lower=cap_lower, cap_upper=cap_upper,
         output_filename=output_filename, show_plot=show_plot)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Visualise logit cap analysis")
    parser.add_argument("--output",     type=str,   default="logit_cap_analysis.pdf")
    parser.add_argument("--cap_lower",  type=float, default=DEFAULT_CAP_LOWER)
    parser.add_argument("--cap_upper",  type=float, default=DEFAULT_CAP_UPPER)
    parser.add_argument("--show", action="store_true", help="Show plot interactively")
    args = parser.parse_args()

    main(cap_lower=args.cap_lower, cap_upper=args.cap_upper,
         output_filename=args.output, show_plot=args.show)
