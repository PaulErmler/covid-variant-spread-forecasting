"""Per-level distribution of the `proportion_logit` feature under the current rule:

    logit = log(p / (1 - p)),  with p floored at epsilon to avoid log(0),
    upper-capped at MAX_LOGIT_VALUE, and NO lower cap.

One separate figure per regional aggregation level. The figures carry no titles.

The logit is reconstructed from the stored `proportion` column so the plot
reflects the new rule without needing the regenerated feature files.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    VARIANT_FEATURES_PATH,
    MAX_LOGIT_VALUE,
    LEVEL_FILES,
    IMAGES_BASE_PATH,
)
from visualisations_and_calculations.common.io import load_level_data
from visualisations_and_calculations.common.style import (
    COLORS, FONT, GRID_ALPHA, apply_style, save_figure,
)

apply_style()

IMAGES_PATH = IMAGES_BASE_PATH / "logit_cap"
EPSILON = 1e-6
# Shared bins from the natural lower bound (epsilon floor) up to the upper cap.
LOWER_EDGE = float(np.floor(np.log(EPSILON / (1 - EPSILON))))  # ≈ -14
BINS = np.arange(LOWER_EDGE, MAX_LOGIT_VALUE + 0.5, 0.5)


def _new_logit(path: Path) -> pd.DataFrame:
    """Reconstruct proportion_logit under the new rule from the proportion column."""
    p = pd.read_csv(path, usecols=["proportion"])["proportion"]
    floored = p.clip(lower=EPSILON)
    logit = np.log(floored / (1.0 - floored))
    logit = logit.clip(upper=MAX_LOGIT_VALUE)      # upper cap only
    logit[p >= 1.0] = MAX_LOGIT_VALUE              # p == 1 → upper cap
    return pd.DataFrame({"proportion_logit": logit})


def load_all() -> dict:
    return load_level_data(VARIANT_FEATURES_PATH, LEVEL_FILES, loader=_new_logit)


def _plot_level(level: str, sub: pd.DataFrame, dpi: int, show_plot: bool) -> Path:
    """Render one standalone figure (no title) for a single aggregation level."""
    vals = sub["proportion_logit"].to_numpy()
    n = len(vals)

    fig, ax = plt.subplots(figsize=(6, 4))

    # Body of the distribution (below the cap) vs the upper-cap pile.
    capped = vals >= MAX_LOGIT_VALUE
    ax.hist(vals[~capped], bins=BINS, color=COLORS.BLUE,
            edgecolor="white", linewidth=0.3)
    n_cap = int(capped.sum())
    if n_cap:
        ax.bar(MAX_LOGIT_VALUE - 0.25, n_cap, width=0.5, align="edge",
               color=COLORS.RED, edgecolor="white", linewidth=0.3)

    ax.axvline(MAX_LOGIT_VALUE, color=COLORS.RED, linestyle="--", linewidth=1.0)

    ax.set_yscale("log")
    ax.set_xlim(LOWER_EDGE, MAX_LOGIT_VALUE + 0.5)
    ax.set_xlabel("proportion logit", fontsize=FONT.AXIS_LABEL)
    ax.set_ylabel("Count (log scale)", fontsize=FONT.AXIS_LABEL)
    ax.grid(axis="y", linestyle="--", alpha=GRID_ALPHA)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=FONT.TICK_SMALL)

    # Level name + cap fraction as in-panel annotations (no title).
    ax.text(0.04, 0.95, level, transform=ax.transAxes,
            fontsize=FONT.ANNOT_LARGE, fontweight="bold",
            color=COLORS.DARK, va="top", ha="left")
    ax.text(0.04, 0.86, f"cap: {n_cap / n * 100:.2f}%", transform=ax.transAxes,
            fontsize=FONT.ANNOT_SMALL, color=COLORS.RED, va="top", ha="left")

    plt.tight_layout()
    filename = f"proportion_logit_distribution_{level.lower()}.pdf"
    return save_figure(fig, IMAGES_PATH, filename, dpi, show_plot)


def _draw_panel(ax, level: str, sub: pd.DataFrame, show_ylabel: bool, show_xlabel: bool) -> None:
    """Draw a single level's distribution onto a shared-grid axis (no title)."""
    vals = sub["proportion_logit"].to_numpy()
    n = len(vals)

    capped = vals >= MAX_LOGIT_VALUE
    ax.hist(vals[~capped], bins=BINS, color=COLORS.BLUE,
            edgecolor="white", linewidth=0.3)
    n_cap = int(capped.sum())
    if n_cap:
        ax.bar(MAX_LOGIT_VALUE - 0.25, n_cap, width=0.5, align="edge",
               color=COLORS.RED, edgecolor="white", linewidth=0.3)
    ax.axvline(MAX_LOGIT_VALUE, color=COLORS.RED, linestyle="--", linewidth=1.0)

    ax.set_yscale("log")
    ax.set_xlim(LOWER_EDGE, MAX_LOGIT_VALUE + 0.5)
    if show_xlabel:
        ax.set_xlabel("proportion logit", fontsize=FONT.AXIS_LABEL)
    if show_ylabel:
        ax.set_ylabel("Count (log scale)", fontsize=FONT.AXIS_LABEL)
    ax.grid(axis="y", linestyle="--", alpha=GRID_ALPHA)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=FONT.TICK_SMALL)

    ax.text(0.04, 0.95, level, transform=ax.transAxes,
            fontsize=FONT.ANNOT_LARGE, fontweight="bold",
            color=COLORS.DARK, va="top", ha="left")
    ax.text(0.04, 0.84, f"cap: {n_cap / n * 100:.2f}%", transform=ax.transAxes,
            fontsize=FONT.ANNOT_SMALL, color=COLORS.RED, va="top", ha="left")


def plot_panel(data: dict, ncols: int = 2, nrows: int = 3,
               output_filename: str = "proportion_logit_distribution_panel.pdf",
               dpi: int = 300, show_plot: bool = False) -> Path:
    """Save one combined figure laying the levels out on an ncols × nrows grid (no title)."""
    levels = [lv for lv in LEVEL_FILES if lv in data]
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.2 * nrows), sharey=True)
    flat = axes.flatten()

    for i, level in enumerate(levels):
        ax = flat[i]
        # bottom-most populated cell in each column gets the x-label
        show_xlabel = (i + ncols) >= len(levels)
        _draw_panel(ax, level, data[level], show_ylabel=(i % ncols == 0),
                    show_xlabel=show_xlabel)

    # Hide any unused cells.
    for j in range(len(levels), len(flat)):
        flat[j].set_visible(False)

    plt.tight_layout()
    return save_figure(fig, IMAGES_PATH, output_filename, dpi, show_plot)


def plot(data: dict, dpi: int = 300, show_plot: bool = False) -> list:
    """Save one separate figure per level; returns the list of output paths."""
    paths = []
    for level in LEVEL_FILES:
        if level not in data:
            continue
        paths.append(_plot_level(level, data[level], dpi, show_plot))
    return paths


def main(show_plot: bool = False) -> None:
    print("Reconstructing proportion_logit (new rule: no lower cap, upper cap "
          f"= {MAX_LOGIT_VALUE}) per level …")
    data = load_all()
    print(f"Loaded {len(data)} levels.")
    plot(data, show_plot=show_plot)
    plot_panel(data, ncols=2, nrows=3, show_plot=show_plot)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Per-level proportion_logit distribution (new rule)")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    main(show_plot=args.show)
