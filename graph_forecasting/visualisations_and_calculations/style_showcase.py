"""
Visual showcase of the thesis plotting style.

Produces a single-page PDF/PNG with:
  - Colour swatches for the full Okabe-Ito data palette
  - A sample bar chart using BLUE + AMBER
  - A sample line plot with annotations
  - Font-size comparison strip

Usage:
    python -m visualisations_and_calculations.style_showcase
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import IMAGES_BASE_PATH
from visualisations_and_calculations.common.style import (
    COLORS, FONT, GRID_ALPHA, DPI, apply_style, save_figure,
)

OUTPUT_DIR = IMAGES_BASE_PATH / "style_showcase"

apply_style()


def _draw_swatches(ax):
    """Panel 1: colour swatches with labels."""
    swatches = [
        ("BLUE",        COLORS.BLUE,        "primary data"),
        ("AMBER",       COLORS.AMBER,       "secondary data"),
        ("RED",         COLORS.RED,         "alert / emphasis"),
        ("PURPLE",      COLORS.PURPLE,      "tertiary"),
        ("SKY_BLUE",    COLORS.SKY_BLUE,    "light accent"),
        ("GREEN",       COLORS.GREEN,       "additional series"),
        ("YELLOW",      COLORS.YELLOW,      "highlights"),
        ("",            None,                ""),
        ("SUBSIDY",     COLORS.SUBSIDY,     "annotation line"),
        ("DATASET_END", COLORS.DATASET_END, "annotation line"),
        ("",            None,                ""),
        ("DARK",        COLORS.DARK,        "main text"),
        ("MID_GRAY",    COLORS.MID_GRAY,    "secondary text"),
        ("LIGHT_GRAY",  COLORS.LIGHT_GRAY,  "de-emphasised"),
        ("MAP_BG",      COLORS.MAP_BG,      "map background"),
        ("MAP_BOUNDARY",COLORS.MAP_BOUNDARY,"map borders"),
    ]
    n = len(swatches)
    for i, (name, color, desc) in enumerate(swatches):
        y = n - 1 - i
        if color is None:
            continue
        rect = mpatches.FancyBboxPatch(
            (0.02, y + 0.1), 0.22, 0.8,
            boxstyle="round,pad=0.02", facecolor=color, edgecolor="none",
        )
        ax.add_patch(rect)
        text_color = "white" if color in (COLORS.DARK, COLORS.MAP_BOUNDARY, COLORS.BLUE,
                                          COLORS.RED, COLORS.GREEN, COLORS.DATASET_END) else COLORS.DARK
        ax.text(0.13, y + 0.5, name, ha="center", va="center",
                fontsize=FONT.TICK_SMALL, color=text_color, fontweight="bold")
        ax.text(0.28, y + 0.62, color, ha="left", va="center",
                fontsize=FONT.TICK_TINY, color=COLORS.DARK, family="monospace")
        ax.text(0.28, y + 0.35, desc, ha="left", va="center",
                fontsize=FONT.TICK_TINY, color=COLORS.MID_GRAY)

    ax.set_xlim(0, 0.7)
    ax.set_ylim(-0.2, n + 0.2)
    ax.set_axis_off()
    ax.set_title("Okabe-Ito Colour Palette\n(colourblind-safe)", fontsize=FONT.TITLE_SMALL)


def _draw_bar_chart(ax):
    """Panel 2: sample bar chart with standard styling."""
    categories = ["Phase 1", "Phase 2", "Phase 3", "Phase 4", "Phase 5"]
    values_a = [42, 67, 55, 78, 35]
    values_b = [30, 50, 45, 60, 28]
    x = np.arange(len(categories))
    w = 0.35

    ax.bar(x - w / 2, values_a, w, color=COLORS.BLUE, alpha=0.85,
           label="Primary (BLUE)", edgecolor="white", linewidth=0.3)
    ax.bar(x + w / 2, values_b, w, color=COLORS.AMBER, alpha=0.85,
           label="Secondary (AMBER)", edgecolor="white", linewidth=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=FONT.TICK_NORMAL)
    ax.set_ylabel("Count", fontsize=FONT.AXIS_LABEL)
    ax.set_title("Sample Bar Chart", fontsize=FONT.TITLE_MEDIUM)
    ax.legend(fontsize=FONT.LEGEND, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=GRID_ALPHA)


def _draw_line_plot(ax):
    """Panel 3: sample line plot with multiple series and annotations."""
    rng = np.random.default_rng(42)
    x = np.arange(10)
    y1 = np.cumsum(rng.normal(3, 1, 10))
    y2 = np.cumsum(rng.normal(2, 0.8, 10))
    y3 = np.cumsum(rng.normal(1.5, 0.6, 10))

    ax.plot(x, y1, color=COLORS.BLUE, linewidth=2.0, marker="o", markersize=4, label="Series A")
    ax.plot(x, y2, color=COLORS.RED, linewidth=2.0, marker="s", markersize=4, label="Series B")
    ax.plot(x, y3, color=COLORS.GREEN, linewidth=2.0, marker="^", markersize=4, label="Series C")

    ax.axvline(5, color=COLORS.SUBSIDY, linestyle="--", linewidth=0.8, alpha=0.7)
    ax.axvline(8, color=COLORS.DATASET_END, linestyle="--", linewidth=0.8, alpha=0.7)

    ax.annotate("Subsidy end", xy=(5, y1[5]), xytext=(5.3, y1[5] + 2),
                fontsize=FONT.ANNOT_SMALL, color=COLORS.SUBSIDY, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))

    ax.set_xlabel("Time step", fontsize=FONT.AXIS_LABEL)
    ax.set_ylabel("Value", fontsize=FONT.AXIS_LABEL)
    ax.set_title("Sample Line Plot", fontsize=FONT.TITLE_MEDIUM)
    ax.legend(fontsize=FONT.LEGEND, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=GRID_ALPHA)
    ax.tick_params(labelsize=FONT.TICK_NORMAL)


def _draw_font_sizes(ax):
    """Panel 4: font-size comparison strip."""
    tiers = [
        ("TITLE_LARGE (14)",  FONT.TITLE_LARGE),
        ("TITLE_MEDIUM (11)", FONT.TITLE_MEDIUM),
        ("TITLE_SMALL (10)",  FONT.TITLE_SMALL),
        ("AXIS_LABEL (9)",    FONT.AXIS_LABEL),
        ("ANNOT_LARGE (8)",   FONT.ANNOT_LARGE),
        ("TICK_NORMAL (7)",   FONT.TICK_NORMAL),
        ("TICK_SMALL (6.5)",  FONT.TICK_SMALL),
        ("TICK_TINY (6)",     FONT.TICK_TINY),
        ("ANNOT_TINY (5.5)",  FONT.ANNOT_TINY),
    ]
    n = len(tiers)
    for i, (label, size) in enumerate(tiers):
        y = n - 1 - i
        ax.text(0.05, y, label, fontsize=size, va="center", color=COLORS.DARK)

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, n)
    ax.set_axis_off()
    ax.set_title("Font Size Tiers", fontsize=FONT.TITLE_MEDIUM)


def _make_figure():
    fig = plt.figure(figsize=(14, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.3)

    _draw_swatches(fig.add_subplot(gs[0, 0]))
    _draw_bar_chart(fig.add_subplot(gs[0, 1]))
    _draw_line_plot(fig.add_subplot(gs[1, 0]))
    _draw_font_sizes(fig.add_subplot(gs[1, 1]))

    fig.suptitle("Thesis Plotting Style Guide", fontsize=FONT.TITLE_LARGE + 2,
                 fontweight="bold", y=0.98)
    return fig


def main(show_plot: bool = False):
    fig = _make_figure()
    save_figure(fig, OUTPUT_DIR, "style_showcase.pdf", show=show_plot)
    fig2 = _make_figure()
    save_figure(fig2, OUTPUT_DIR, "style_showcase.png", show=False)
    print("Done.")


if __name__ == "__main__":
    main(show_plot="--show" in sys.argv)
