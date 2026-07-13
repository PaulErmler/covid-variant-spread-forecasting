"""D1: graph edges/variants over time, with a cases/sequences panel below.

Top panel    : positive & negative region<->variant edge counts (left y) plus the
               number of variants (right y), all from the actual weekly graphs.
Bottom panel : weekly cases (left y) and available genome sequences (right y).
Pandemic phases are shaded on both panels.

Two figures are produced:
  * ``edges_variants_over_time``         — the active study's graph only.
  * ``edges_variants_filter_comparison`` — the same three series for BOTH the
    filtered and the unfiltered graph overlaid (solid = with filter, dashed =
    without), on log axes so every curve stays legible across the wide count
    range.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from visualisations_and_calculations.dataset_analysis.variant_development_visualisation import (
    load_country_data,
)
from visualisations_and_calculations.common.style import COLORS, FONT, GRID_ALPHA, apply_style, save_figure

from ..config import VARIANT_IMAGES_PATH
from . import graph_stats
from .shared import (
    draw_phase_labels_top,
    draw_phase_spans,
    load_main_phases,
    load_weekly_cases,
    plot_cases_subplot,
)

logger = logging.getLogger(__name__)

# Enlarged text for this figure family — deliberately bigger than the default
# FONT tiers so the plot stays readable at the size it occupies in the thesis.
FS_AXIS_LABEL = 18
FS_TICK = 16
FS_LEGEND = 15
FS_PHASE_LABEL = 17
FS_PHASE_DESC = 13


def _weekly_sequences() -> pd.DataFrame:
    """Total genome sequences per week (Σ count over lineages)."""
    df = load_country_data()
    return (df.groupby("date")["count"].sum()
              .reset_index(name="sequences").sort_values("date"))


def _add_cases_sequences_panel(ax_cases, phases, x_min, x_max) -> None:
    """Bottom panel: weekly cases (left) + genome sequences (right), phase-shaded.

    Filter-independent, so it is identical in both figures. Text is enlarged to
    match the rest of this figure family (``plot_cases_subplot`` sets the smaller
    shared tiers, which are overridden afterwards).
    """
    draw_phase_spans(ax_cases, phases, x_min=x_min, x_max=x_max, draw_labels=False)
    cases = load_weekly_cases()
    cases = cases[(cases["date"] >= x_min) & (cases["date"] <= x_max)]
    plot_cases_subplot(ax_cases, cases)
    ax_cases.set_xlim(x_min, x_max)
    ax_cases.set_ylabel(ax_cases.get_ylabel(), fontsize=FS_AXIS_LABEL)
    ax_cases.tick_params(axis="both", labelsize=FS_TICK)

    ax_seq = ax_cases.twinx()
    seq = _weekly_sequences()
    seq = seq[(seq["date"] >= x_min) & (seq["date"] <= x_max)]
    ax_seq.plot(seq["date"], seq["sequences"], color=COLORS.AMBER, linewidth=1.4,
                label="Sequences")
    ax_seq.set_ylabel("Sequences / week", fontsize=FS_AXIS_LABEL, color=COLORS.AMBER)
    ax_seq.tick_params(axis="y", labelcolor=COLORS.AMBER, labelsize=FS_TICK)
    ax_seq.set_ylim(bottom=0)


def main() -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_style()

    ts = graph_stats.graph_timeseries()
    if ts.empty:
        logger.warning("No graph timeseries; skipping D1.")
        return []
    phases = load_main_phases()
    x_min, x_max = ts["date"].min(), ts["date"].max()

    fig, (ax_top, ax_cases) = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.2]})

    # Top: edges (left) + #variants (right)
    draw_phase_spans(ax_top, phases, x_min=x_min, x_max=x_max, draw_labels=False)
    ax_top.plot(ts["date"], ts["n_pos"], color=COLORS.BLUE, linewidth=1.6,
                label="Positive edges (exist)")
    ax_top.plot(ts["date"], ts["n_neg"], color=COLORS.AMBER, linewidth=1.6,
                label="Negative edges (absent)")
    ax_top.set_ylabel("Region–variant edges", fontsize=FS_AXIS_LABEL)
    ax_top.tick_params(axis="both", labelsize=FS_TICK)
    ax_top.grid(True, linestyle="--", alpha=GRID_ALPHA)
    ax_top.set_xlim(x_min, x_max)

    ax_var = ax_top.twinx()
    ax_var.plot(ts["date"], ts["n_variants"], color=COLORS.PURPLE, linewidth=2.0,
                linestyle="--", label="Variants")
    ax_var.set_ylabel("Number of variants", fontsize=FS_AXIS_LABEL, color=COLORS.PURPLE)
    ax_var.tick_params(axis="y", labelcolor=COLORS.PURPLE, labelsize=FS_TICK)
    ax_var.set_ylim(bottom=0)

    draw_phase_labels_top(ax_top, phases, x_min, x_max,
                          label_fs=FS_PHASE_LABEL, desc_fs=FS_PHASE_DESC)
    h1, l1 = ax_top.get_legend_handles_labels()
    h2, l2 = ax_var.get_legend_handles_labels()
    ax_top.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.01, 0.84),
                  fontsize=FS_LEGEND, framealpha=0.9)
    # No title (caption in LaTeX).

    # Bottom: cases (left) + sequences (right)
    _add_cases_sequences_panel(ax_cases, phases, x_min, x_max)

    fig.tight_layout()
    fig.subplots_adjust(hspace=0.08)
    out = save_figure(fig, VARIANT_IMAGES_PATH / "graph_overview",
                      "edges_variants_over_time.pdf")

    return [p for p in (out, filter_comparison()) if p is not None]


def filter_comparison() -> Path | None:
    """Edges/variants over time for the filtered AND unfiltered graphs overlaid.

    Same layout as `main`'s figure, but the top panel carries both graphs' three
    series (positive edges, negative edges, #variants): solid for the filtered
    graph, dashed for the unfiltered one. Log y-axes keep every curve legible
    across the wide count range (~2 to ~26k). The cases/sequences panel is
    filter-independent, so it is identical to the main figure.
    """
    apply_style()
    filt = graph_stats.graph_timeseries_for(graph_stats.filtered_graph_dir())
    unfilt = graph_stats.graph_timeseries_for(graph_stats.unfiltered_graph_dir())
    if filt.empty or unfilt.empty:
        logger.warning("Missing filtered/unfiltered graph stats; skipping comparison.")
        return None

    phases = load_main_phases()
    x_min = min(filt["date"].min(), unfilt["date"].min())
    x_max = max(filt["date"].max(), unfilt["date"].max())

    fig, (ax_top, ax_cases) = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.2]})

    draw_phase_spans(ax_top, phases, x_min=x_min, x_max=x_max, draw_labels=False)

    handles: dict[str, object] = {}

    def _line(ax, df, col, colour, style, key, label):
        (ln,) = ax.plot(df["date"], df[col], color=colour, linewidth=1.6,
                        linestyle=style, label=label)
        handles[key] = ln

    # Edges on the left (log) axis: colour = sign, line style = filter.
    _line(ax_top, filt, "n_pos", COLORS.BLUE, "-", "pos_f",
          "Positive edges - with filter")
    _line(ax_top, unfilt, "n_pos", COLORS.BLUE, "--", "pos_nf",
          "Positive edges - without filter")
    _line(ax_top, filt, "n_neg", COLORS.AMBER, "-", "neg_f",
          "Negative edges - with filter")
    _line(ax_top, unfilt, "n_neg", COLORS.AMBER, "--", "neg_nf",
          "Negative edges - without filter")
    ax_top.set_yscale("log")
    ax_top.set_ylabel("Region–variant edges (log)", fontsize=FS_AXIS_LABEL)
    ax_top.tick_params(axis="both", labelsize=FS_TICK)
    ax_top.grid(True, which="both", linestyle="--", alpha=GRID_ALPHA)
    ax_top.set_xlim(x_min, x_max)

    # Variants on the right (log) axis.
    ax_var = ax_top.twinx()
    _line(ax_var, filt, "n_variants", COLORS.PURPLE, "-", "var_f",
          "Variants - with filter")
    _line(ax_var, unfilt, "n_variants", COLORS.PURPLE, "--", "var_nf",
          "Variants - without filter")
    ax_var.set_yscale("log")
    ax_var.set_ylabel("Number of variants (log)", fontsize=FS_AXIS_LABEL,
                      color=COLORS.PURPLE)
    ax_var.tick_params(axis="y", labelcolor=COLORS.PURPLE, labelsize=FS_TICK)

    draw_phase_labels_top(ax_top, phases, x_min, x_max,
                          label_fs=FS_PHASE_LABEL, desc_fs=FS_PHASE_DESC,
                          y_label=1.06, y_desc=1.02, va="bottom", draw_desc=False)

    _add_cases_sequences_panel(ax_cases, phases, x_min, x_max)

    # Legend below the figure, centred. Column-major fill (matplotlib default)
    # with ncol=2 keeps the left column = "with filter", right = "without filter".
    order = ["pos_f", "neg_f", "var_f", "pos_nf", "neg_nf", "var_nf"]
    leg = fig.legend([handles[k] for k in order],
                     [handles[k].get_label() for k in order],
                     loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2,
                     fontsize=FS_LEGEND, framealpha=0.9)
    leg.get_frame().set_alpha(0.9)

    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.subplots_adjust(hspace=0.08)
    return save_figure(fig, VARIANT_IMAGES_PATH / "graph_overview",
                       "edges_variants_filter_comparison.pdf")


if __name__ == "__main__":
    main()
