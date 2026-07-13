"""
Visualise the effect of the PREVALENCE_CONSTANT=10.0 cap on the prevalence feature.

Produces a 2-row × 5-column figure (one column per aggregation level):
  Row 1 – Prevalence distribution (log-scale bar chart) per level
  Row 2 – Cap-cause split (single-variant vs. ratio overflow) per level,
           showing only capped rows
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    VARIANT_FEATURES_PATH,
    PREVALENCE_CONSTANT,
    LEVEL_FILES,
    IMAGES_BASE_PATH,
)
from visualisations_and_calculations.threshold_explorations.check_prevalence_cap import load_and_annotate
from visualisations_and_calculations.common.style import (
    COLORS, FONT, GRID_ALPHA, apply_style, save_figure,
)

apply_style()

IMAGES_PATH = IMAGES_BASE_PATH / "prevalence_cap"

CAP = PREVALENCE_CONSTANT


from visualisations_and_calculations.common.io import load_level_data


def load_all() -> pd.DataFrame:
    data = load_level_data(
        VARIANT_FEATURES_PATH, LEVEL_FILES,
        loader=load_and_annotate,
    )
    frames = []
    for level, df in data.items():
        df["level"] = level
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


DIST_BINS   = [0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 9.9999, 10.0001]
DIST_LABELS = ["(0,\n0.5]", "(0.5,\n1]", "(1,\n2]", "(2,\n3]",
               "(3,\n5]", "(5,\n7]", "(7,\n<10)", "=10\n(cap)"]


def _plot_distribution(ax: plt.Axes, sub: pd.DataFrame, level: str,
                       show_ylabel: bool) -> None:
    """Row 1: log-scale prevalence distribution for one level."""
    n = len(sub)
    counts = pd.cut(sub["prevalence"], bins=DIST_BINS,
                    labels=DIST_LABELS, include_lowest=True).value_counts().sort_index()

    colors = [COLORS.BLUE] * (len(DIST_LABELS) - 1) + [COLORS.AMBER]
    bars = ax.bar(range(len(DIST_LABELS)), counts.values,
                  color=colors, edgecolor="white", linewidth=0.5)

    ax.set_yscale("log")
    ax.set_xticks(range(len(DIST_LABELS)))
    ax.set_xticklabels(DIST_LABELS, fontsize=FONT.TICK_NORMAL)
    ax.set_title(level, fontsize=FONT.TITLE_MEDIUM, fontweight="bold")
    if show_ylabel:
        ax.set_ylabel("Count (log scale)", fontsize=FONT.AXIS_LABEL)
    ax.grid(axis="y", linestyle="--", alpha=GRID_ALPHA)
    ax.spines[["top", "right"]].set_visible(False)

    for bar, cnt in zip(bars, counts.values):
        pct = cnt / n * 100
        if pct >= 0.05:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.2,
                    f"{pct:.1f}%", ha="center", va="bottom", fontsize=FONT.TICK_SMALL)


def _plot_cap_cause(ax: plt.Axes, sub: pd.DataFrame, level: str,
                    show_ylabel: bool) -> None:
    """Row 2: stacked bar of cap causes (capped rows only) for one level."""
    capped = sub[sub["cap_cause"] != "not_capped"]
    n_capped = len(capped)

    if n_capped == 0:
        ax.text(0.5, 0.5, "No capped\nrows", ha="center", va="center",
                transform=ax.transAxes, fontsize=FONT.AXIS_LABEL, color=COLORS.LIGHT_GRAY)
        ax.set_axis_off()
        return

    n_sv = (capped["cap_cause"] == "single_variant").sum()
    n_ro = (capped["cap_cause"] == "ratio_overflow").sum()
    pct_sv = n_sv / n_capped * 100
    pct_ro = n_ro / n_capped * 100

    ax.bar([0], [pct_sv], color=COLORS.RED, label="Single-variant", edgecolor="white")
    ax.bar([0], [pct_ro], color=COLORS.AMBER, label="Ratio ≥ 10",   edgecolor="white",
           bottom=[pct_sv])

    if pct_sv >= 3:
        ax.text(0, pct_sv / 2, f"{pct_sv:.1f}%",
                ha="center", va="center", fontsize=FONT.ANNOT_LARGE, color="white", fontweight="bold")
    if pct_ro >= 3:
        ax.text(0, pct_sv + pct_ro / 2, f"{pct_ro:.1f}%",
                ha="center", va="center", fontsize=FONT.ANNOT_LARGE, color="white", fontweight="bold")

    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(0, 108)
    ax.set_xticks([])
    ax.set_xlabel(f"n={n_capped:,}\n({n_capped/len(sub)*100:.2f}% of rows)",
                  fontsize=FONT.ANNOT_LARGE, color=COLORS.DARK)
    if show_ylabel:
        ax.set_ylabel("Share of capped rows (%)", fontsize=FONT.AXIS_LABEL)
    ax.grid(axis="y", linestyle="--", alpha=GRID_ALPHA)
    ax.spines[["top", "right"]].set_visible(False)


def plot(df_all: pd.DataFrame,
         output_filename: str = "prevalence_cap_analysis.pdf",
         figsize: tuple = (16, 7),
         dpi: int = 300,
         show_plot: bool = False) -> Path:

    levels = list(LEVEL_FILES.keys())
    n_levels = len(levels)

    fig, axes = plt.subplots(2, n_levels, figsize=figsize)

    for col, level in enumerate(levels):
        sub = df_all[df_all["level"] == level]
        show_ylabel = col == 0

        _plot_distribution(axes[0, col], sub, level, show_ylabel)
        _plot_cap_cause(axes[1, col], sub, level, show_ylabel)

    # Shared legend for row 2
    legend_patches = [
        plt.Rectangle((0, 0), 1, 1, fc=COLORS.RED,   label="Capped because of single variant"),
        plt.Rectangle((0, 0), 1, 1, fc=COLORS.AMBER, label="Capped because ratio > 10"),
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=2,
               fontsize=FONT.AXIS_LABEL, frameon=False, bbox_to_anchor=(0.5, -0.02))

    # Row labels
    fig.text(0.005, 0.73, "Prevalence\ndistribution", va="center", ha="left",
             fontsize=FONT.AXIS_LABEL, style="italic", rotation=90)
    fig.text(0.005, 0.25, "Cap cause\n(capped rows)", va="center", ha="left",
             fontsize=FONT.AXIS_LABEL, style="italic", rotation=90)

    plt.tight_layout(rect=[0.02, 0.05, 1.0, 1.0])

    return save_figure(fig, IMAGES_PATH, output_filename, dpi, show_plot)


def main(output_filename: str = "prevalence_cap_analysis.pdf",
         show_plot: bool = False) -> None:
    print("Loading and annotating feature files …")
    df_all = load_all()
    print(f"Loaded {len(df_all):,} rows total.\n")
    plot(df_all, output_filename=output_filename, show_plot=show_plot)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Visualise prevalence cap analysis")
    parser.add_argument("--output", type=str, default="prevalence_cap_analysis.pdf")
    parser.add_argument("--show", action="store_true", help="Show plot interactively")
    args = parser.parse_args()

    main(output_filename=args.output, show_plot=args.show)
