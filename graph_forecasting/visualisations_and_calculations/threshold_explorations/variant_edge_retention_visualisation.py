"""
Simple retention-rate overview for variant-edge filtering thresholds.

Produces one figure per region (5 rows x 1 column each). Each figure has:

  Row 1 – Line plot: % retained as min_region_variant_count is swept
           (this sub-condition alone, no other filtering)
  Row 2 – Line plot: % retained as min_max_proportion is swept
           (this sub-condition alone, no other filtering)
  Row 3 – Line plot: % retained as min_max_moving_count is swept
           (this sub-condition alone, no other filtering)
  Row 4 – Heatmap:  % retained under Rule 1 for all (rvc, prop) combinations
  Row 5 – Summary:  Rule 1, Rule 2, and combined retention at production defaults

Output: one PDF per region, e.g. variant_edge_retention_overview_County.pdf
"""

import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import numpy as np
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    VARIANT_FEATURES_PATH,
    VARIANT_EDGE_MIN_REGION_VARIANT_COUNT,
    VARIANT_EDGE_MIN_MAX_MOVING_COUNT,
    VARIANT_EDGE_MIN_MAX_PROPORTION,
    LEVEL_FILES_NO_COUNTRY,
    IMAGES_BASE_PATH,
)
from visualisations_and_calculations.common.style import (
    COLORS, FONT, GRID_ALPHA, apply_style, save_figure,
)

apply_style()

IMAGES_PATH = IMAGES_BASE_PATH / "variant_edge_retention"

DEFAULT_RVC  = VARIANT_EDGE_MIN_REGION_VARIANT_COUNT
DEFAULT_PROP = VARIANT_EDGE_MIN_MAX_PROPORTION
DEFAULT_MMC  = VARIANT_EDGE_MIN_MAX_MOVING_COUNT

LEVEL_FILES = LEVEL_FILES_NO_COUNTRY

USECOLS = [
    "region", "date", "lineage",
    "region_variant_count", "moving_max_proportion", "moving_max_moving_count",
]

SWEEP_RVC  = [1, 5, 10, 15, 20, 30, 50, 75, 100]
SWEEP_PROP = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3]
SWEEP_MMC  = [1, 3, 5, 7, 10, 15, 20, 30, 50]

from visualisations_and_calculations.common.io import load_level_data


def _load_level(path: Path):
    import pandas as pd
    return pd.read_csv(path, usecols=USECOLS)


def load_all():
    return load_level_data(VARIANT_FEATURES_PATH, LEVEL_FILES, loader=_load_level)


# sweep helpers

def _sweep_rvc_only(df, sweep_vals):
    """Sweep region_variant_count as a single sub-condition (no AND with proportion)."""
    total = len(df)
    pcts = []
    for v in sweep_vals:
        mask = df["region_variant_count"] > v
        pcts.append(mask.sum() / total * 100)
    return pcts


def _sweep_prop_only(df, sweep_vals):
    """Sweep moving_max_proportion as a single sub-condition (no AND with rvc)."""
    total = len(df)
    pcts = []
    for v in sweep_vals:
        mask = df["moving_max_proportion"] > v
        pcts.append(mask.sum() / total * 100)
    return pcts


def _sweep_mmc_only(df, sweep_vals):
    """Sweep moving_max_moving_count as a single sub-condition."""
    total = len(df)
    pcts = []
    for v in sweep_vals:
        mask = df["moving_max_moving_count"] > v
        pcts.append(mask.sum() / total * 100)
    return pcts


def _heatmap_rule1(df, rvc_vals, prop_vals):
    """2D sweep of Rule 1 (rvc AND prop). Returns matrix[i_rvc, j_prop] = % retained."""
    total = len(df)
    mat = np.zeros((len(rvc_vals), len(prop_vals)))
    for i, rvc in enumerate(rvc_vals):
        mask_rvc = df["region_variant_count"] > rvc
        for j, prop in enumerate(prop_vals):
            mat[i, j] = (mask_rvc & (df["moving_max_proportion"] > prop)).sum() / total * 100
    return mat


def _retention_stats(df):
    """Return (rule1_pct, rule2_pct, combined_pct) at production defaults."""
    total = len(df)
    mask_c1 = (df["region_variant_count"] > DEFAULT_RVC) & (df["moving_max_proportion"] > DEFAULT_PROP)
    mask_c2 = df["moving_max_moving_count"] > DEFAULT_MMC
    return (
        mask_c1.sum() / total * 100,
        mask_c2.sum() / total * 100,
        (mask_c1 | mask_c2).sum() / total * 100,
    )


# plotting

def _plot_sweep(ax, sweep_vals, pcts, default_val, xlabel, show_ylabel):
    ax.plot(sweep_vals, pcts, color=COLORS.BLUE, linewidth=2.0, marker="o", markersize=4)
    ax.axvline(default_val, color=COLORS.DARK, linestyle="--", linewidth=1.0, alpha=0.7)

    default_idx = None
    for i, v in enumerate(sweep_vals):
        if v == default_val:
            default_idx = i
            break
    if default_idx is not None:
        ax.annotate(f"{pcts[default_idx]:.1f}%",
                    xy=(default_val, pcts[default_idx]),
                    xytext=(8, 8), textcoords="offset points",
                    fontsize=FONT.ANNOT_NORMAL, color=COLORS.DARK, fontweight="bold")

    ax.set_xlabel(xlabel, fontsize=FONT.ANNOT_LARGE)
    if show_ylabel:
        ax.set_ylabel("Retained (%)", fontsize=FONT.AXIS_LABEL)
    ax.grid(axis="y", linestyle="--", alpha=GRID_ALPHA)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=FONT.ANNOT_NORMAL)


def _plot_heatmap(ax, mat, rvc_vals, prop_vals, show_ylabel):
    im = ax.imshow(mat, aspect="auto", origin="lower", cmap="YlOrRd_r",
                   vmin=0, vmax=max(mat.max(), 1))

    ax.set_xticks(range(len(prop_vals)))
    ax.set_xticklabels([f"{v}" for v in prop_vals], fontsize=FONT.TICK_TINY, rotation=45, ha="right")
    ax.set_yticks(range(len(rvc_vals)))
    ax.set_yticklabels([f"{int(v)}" for v in rvc_vals], fontsize=FONT.TICK_TINY)

    ax.set_xlabel("Min Max Proportion", fontsize=FONT.ANNOT_LARGE)
    if show_ylabel:
        ax.set_ylabel("Min Region Variant Count", fontsize=FONT.ANNOT_LARGE)

    # Mark production default cell with a border
    try:
        j_def = prop_vals.index(DEFAULT_PROP)
        i_def = rvc_vals.index(DEFAULT_RVC)
        from matplotlib.patches import Rectangle
        rect = Rectangle((j_def - 0.5, i_def - 0.5), 1, 1,
                          linewidth=2.5, edgecolor=COLORS.DARK,
                          facecolor="none", zorder=5)
        ax.add_patch(rect)
    except ValueError:
        pass

    for i in range(len(rvc_vals)):
        for j in range(len(prop_vals)):
            val = mat[i, j]
            text_color = "white" if val < mat.max() * 0.4 else COLORS.DARK
            ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                    fontsize=FONT.ANNOT_TINY, color=text_color)

    ax.spines[["top", "right"]].set_visible(False)


def _plot_summary(ax, rule1_pct, rule2_pct, combined_pct, total_rows):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    n_combined = int(round(combined_pct / 100 * total_rows))

    # Rule 1 and Rule 2 on the left/right
    ax.text(0.22, 0.78, f"{rule1_pct:.1f}%",
            ha="center", va="center", fontsize=FONT.TITLE_LARGE, fontweight="bold",
            color=COLORS.BLUE, transform=ax.transAxes)
    ax.text(0.22, 0.60, "Percentage after applying Rule 1\n(Region Variant Count and\n Moving Max Proportion)",
            ha="center", va="center", fontsize=FONT.ANNOT_NORMAL, color=COLORS.MID_GRAY,
            transform=ax.transAxes)

    ax.text(0.78, 0.78, f"{rule2_pct:.1f}%",
            ha="center", va="center", fontsize=FONT.TITLE_LARGE, fontweight="bold",
            color=COLORS.RED, transform=ax.transAxes)
    ax.text(0.78, 0.60, "Percentage after applying Rule 2\n(Max Moving Count)",
            ha="center", va="center", fontsize=FONT.ANNOT_NORMAL, color=COLORS.MID_GRAY,
            transform=ax.transAxes)

    # Combined in the center
    ax.text(0.5, 0.32, f"{combined_pct:.1f}%",
            ha="center", va="center", fontsize=FONT.TITLE_LARGE, fontweight="bold",
            color=COLORS.DARK, transform=ax.transAxes)
    ax.text(0.5, 0.15, f"Combined (R1 OR R2)\n({n_combined:,} / {total_rows:,} rows)",
            ha="center", va="center", fontsize=FONT.ANNOT_NORMAL, color=COLORS.LIGHT_GRAY,
            transform=ax.transAxes)

    from matplotlib.patches import FancyBboxPatch
    box = FancyBboxPatch((0.04, 0.03), 0.92, 0.92,
                          boxstyle="round,pad=0.03",
                          facecolor=COLORS.SUMMARY_BG, edgecolor=COLORS.SUMMARY_EDGE,
                          linewidth=0.8, transform=ax.transAxes,
                          zorder=0)
    ax.add_patch(box)


# single-region figure (5 rows x 1 column)

def _plot_one_region(level_name: str, df, axes, fig, show_ylabel: bool = True) -> None:
    """Fill a 5x1 axes grid for one region."""
    # Row 0: sweep rvc
    pcts_rvc = _sweep_rvc_only(df, SWEEP_RVC)
    _plot_sweep(axes[0], SWEEP_RVC, pcts_rvc,
                DEFAULT_RVC, "Min Region Variant Count", show_ylabel)
    axes[0].set_title(level_name, fontsize=FONT.TITLE_MEDIUM, fontweight="bold")

    # Row 1: sweep prop
    pcts_prop = _sweep_prop_only(df, SWEEP_PROP)
    _plot_sweep(axes[1], SWEEP_PROP, pcts_prop,
                DEFAULT_PROP, "Min Max Proportion", show_ylabel)

    # Row 2: sweep mmc
    pcts_mmc = _sweep_mmc_only(df, SWEEP_MMC)
    _plot_sweep(axes[2], SWEEP_MMC, pcts_mmc,
                DEFAULT_MMC, "Min Max Moving Count", show_ylabel)

    # Row 3: Rule 1 heatmap
    mat = _heatmap_rule1(df, SWEEP_RVC, SWEEP_PROP)
    _plot_heatmap(axes[3], mat, SWEEP_RVC, SWEEP_PROP, show_ylabel)

    # Row 4: summary
    r1_pct, r2_pct, combined_pct = _retention_stats(df)
    _plot_summary(axes[4], r1_pct, r2_pct, combined_pct, len(df))


def plot_one_region(level_name: str, df,
                    output_path: Path,
                    figsize: tuple = (6, 14),
                    dpi: int = 300,
                    show_plot: bool = False) -> Path:
    """Produce one 5-row figure for a single region and save to output_path."""
    fig, axes = plt.subplots(5, 1, figsize=figsize, squeeze=True,
                             gridspec_kw={"height_ratios": [1, 1, 1, 1.5, 0.7]})
    axes = axes if hasattr(axes, "__len__") else [axes]

    _plot_one_region(level_name, df, axes, fig, show_ylabel=True)

    row_labels = [
        "Sweep:\nRegion Variant\nCount",
        "Sweep:\nMax Proportion",
        "Sweep:\nMax Moving\nCount",
        "Rule 1\nHeatmap",
        "Combined\nRetention",
    ]
    heights = [1, 1, 1, 1.5, 0.7]
    total_h = sum(heights)
    cum = 0
    for row, (label, h) in enumerate(zip(row_labels, heights)):
        y_center = 1 - (cum + h / 2) / total_h
        cum += h
        fig.text(0.01, y_center, label, va="center", ha="left",
                 fontsize=FONT.TABLE_CELL, style="italic", rotation=90)

    legend_handles = [
        mlines.Line2D([], [], color=COLORS.BLUE, linewidth=2, marker="o",
                      markersize=4, label="% retained (sweep)"),
        mlines.Line2D([], [], color=COLORS.DARK, linestyle="--", linewidth=1,
                      label="Value used in Analysis"),
        mpatches.FancyBboxPatch((0, 0), 1, 1, boxstyle="square,pad=0",
                                facecolor="none", edgecolor=COLORS.DARK,
                                linewidth=2, label="Values used in Analysis"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3,
               fontsize=FONT.ANNOT_LARGE, frameon=False, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0.04, 0.02, 1.0, 1.0])

    save_figure(fig, output_path.parent, output_path.name, dpi, show_plot)

    return output_path


# all regions

def plot(level_data: dict,
         output_dir: Optional[Path] = None,
         output_basename: str = "variant_edge_retention_overview",
         dpi: int = 300,
         show_plot: bool = False) -> List[Path]:
    """Produce one plot per region; save to output_dir with names {basename}_{region}.pdf."""
    if output_dir is None:
        output_dir = IMAGES_PATH
    output_dir = Path(output_dir)
    saved = []
    for level_name, df in level_data.items():
        out_path = output_dir / f"{output_basename}_{level_name}.pdf"
        plot_one_region(level_name, df, out_path, dpi=dpi, show_plot=show_plot)
        saved.append(out_path)
    return saved


def main(output_basename: str = "variant_edge_retention_overview",
         output_dir: Optional[str] = None,
         show_plot: bool = False) -> None:
    print("Loading feature files …")
    level_data = load_all()
    if not level_data:
        print("No data loaded.")
        return
    out_dir = Path(output_dir) if output_dir else IMAGES_PATH
    print()
    plot(level_data, output_dir=out_dir, output_basename=output_basename, show_plot=show_plot)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Visualise variant-edge retention overview (one plot per region)")
    parser.add_argument("--output-basename", type=str,
                        default="variant_edge_retention_overview",
                        help="Basename for output files; each region gets {basename}_{region}.pdf")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Directory for PDFs (default: thesis images)")
    parser.add_argument("--show", action="store_true",
                        help="Show each plot interactively")
    args = parser.parse_args()

    main(output_basename=args.output_basename, output_dir=args.output_dir, show_plot=args.show)
