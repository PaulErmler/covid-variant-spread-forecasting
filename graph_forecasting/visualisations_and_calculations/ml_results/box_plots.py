"""
Boxplots of per-prediction case errors, by pandemic phase and overall.

For horizons h0 and h1, renders the distribution of per region-week error values
(MAE, MSE, MALE) as boxplots:
  - by_phase_h{h} : 4 stacked metric rows; one box per model within each phase.
  - overall_h{h}  : grid of metric panels; one box per model, pooled over all phases.

Plus median tables (same region-week unit, so the numbers equal the box medians):
  - median_overall_h{h}.{md,csv}  : model x metric
  - median_by_phase_h{h}.{md,csv} : (phase x model) x metric

Each box summarises one point per region x week: the per-row metric value averaged
across the runs of a single model (the model's typical error at that region-week).
Use --mode avg for this to span all runs; best_val collapses to one run/fold first,
so the mean is that single run. Whiskers are the 5th/95th percentiles, fliers are
hidden so the heavy upper tail doesn't dominate, and the per-box mean is drawn as a
diamond alongside the median line. Honours ML_ANALYSES_NAME / ML_RESULTS_DIR.

Output: <ml_results>/case_prediction[_ensembles]/<mode>/box_plots/
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from visualisations_and_calculations.common.style import (
    COLORS, FONT, GRID_ALPHA, apply_style, save_figure,
)

from .config import METRIC_LABELS, METRIC_LOGY_DEFAULTS, case_images_path
from .shared import (
    AGG_MODES,
    DEFAULT_AGG_MODE,
    MODEL_COLOURS,
    MODEL_DISPLAY,
    MODEL_KEYS,
    _PHASE_DESC_SHORT,
    apply_metric_to_error,
    load_case_tidy,
    load_main_phases,
    order_models,
)
from .tables import _assign_phase, _fmt_metric, _phase_sort_key, render_csv

logger = logging.getLogger(__name__)

# Only the 1- and 2-week-ahead horizons get boxplots (the rest of the suite still
# covers h0-h3). Each horizon yields one by-phase + one overall figure.
BOX_HORIZONS: tuple[int, ...] = (0, 1)
METRICS: tuple[str, ...] = ("mae", "mse", "male")

# Box appearance: hide fliers, clip whiskers to the 5th/95th percentiles.
_WHIS: tuple[float, float] = (5.0, 95.0)

# Enlarged text sizes (all text in the boxplot figures).
FS_AXLABEL = 15
FS_TICK = 14
FS_TITLE = 16
FS_LEGEND = 14

# Per-box mean marker (drawn alongside the median line via showmeans).
_MEAN_PROPS: dict = dict(marker="D", markersize=4, markerfacecolor="white",
                         markeredgecolor=COLORS.MAP_BOUNDARY, markeredgewidth=0.8)

# Group keys that identify one region-week prediction (run dimension excluded, so
# averaging over a group collapses the runs of a single model).
_REGION_WEEK_KEYS: list[str] = ["model_key", "region_code", "region_type", "target_date"]


def _mean_legend_handle() -> Line2D:
    """Legend proxy for the per-box mean diamond."""
    return Line2D([], [], marker="D", linestyle="none", markersize=6,
                  markerfacecolor="white", markeredgecolor=COLORS.MAP_BOUNDARY,
                  label="Mean")


def _phase_label(phase: str, label_map: dict[str, str]) -> str:
    """Short wave name for a 'Phase N' tick label, falling back to 'Phase N'."""
    return label_map.get(phase, phase)


def _clean(vals: np.ndarray, logy: bool) -> np.ndarray:
    """Drop non-finite values; on a log axis also drop non-positive ones."""
    vals = vals[np.isfinite(vals)]
    if logy:
        vals = vals[vals > 0.0]
    return vals


def _style_boxes(bp, colour: str) -> None:
    """Colour a boxplot's boxes/medians/whiskers in one model's colour."""
    for patch in bp["boxes"]:
        patch.set_facecolor(colour)
        patch.set_alpha(0.85)
        patch.set_edgecolor(COLORS.DARK)
        patch.set_linewidth(0.6)
    for med in bp["medians"]:
        med.set_color(COLORS.MAP_BOUNDARY)
        med.set_linewidth(1.1)
    for whisk in bp["whiskers"] + bp["caps"]:
        whisk.set_color(COLORS.MID_GRAY)
        whisk.set_linewidth(0.7)


# Boxplot figures

def _plot_by_phase(work: pd.DataFrame, models: list[str], phases_present: list[str],
                   label_map: dict[str, str], h: int, out_dir: Path) -> Path:
    """One figure per horizon: 4 metric rows; grouped boxes (phase x model)."""
    apply_style()
    n_groups, n_models = len(phases_present), len(models)
    width = float(np.clip(n_groups * n_models * 0.32, 10.0, 24.0))
    # Height scales with the number of metric rows (~2.4 each) so the figure stays
    # compact rather than stretched.
    height = 2.4 * len(METRICS)
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(width, height), sharex=True)

    group_w = 0.8
    box_w = group_w / max(n_models, 1)
    for ax, metric in zip(axes, METRICS):
        logy = METRIC_LOGY_DEFAULTS.get(metric, False)
        for j, model in enumerate(models):
            positions, data = [], []
            for i, phase in enumerate(phases_present):
                vals = _clean(
                    work.loc[(work["phase"] == phase) & (work["model_key"] == model),
                             metric].to_numpy(dtype=float), logy)
                if vals.size == 0:
                    continue
                positions.append(i + (j - (n_models - 1) / 2.0) * box_w)
                data.append(vals)
            if not data:
                continue
            bp = ax.boxplot(data, positions=positions, widths=box_w * 0.9,
                            patch_artist=True, showfliers=False, whis=_WHIS,
                            showmeans=True, meanprops=_MEAN_PROPS,
                            manage_ticks=False)
            _style_boxes(bp, MODEL_COLOURS[model])
        if logy:
            ax.set_yscale("log")
        ax.set_ylabel(metric.upper(), fontsize=FS_AXLABEL)
        ax.tick_params(axis="y", labelsize=FS_TICK)
        ax.grid(True, axis="y", linestyle="--", alpha=GRID_ALPHA)
        ax.set_xlim(-0.5, n_groups - 0.5)

    axes[-1].set_xticks(range(n_groups))
    axes[-1].set_xticklabels([p for p in phases_present],
                             fontsize=FS_TICK)

    # Legend below the panels; one more row (fewer columns) so it never spans
    # wider than the plot itself.
    handles = [Patch(facecolor=MODEL_COLOURS[m], edgecolor=COLORS.DARK,
                     label=MODEL_DISPLAY.get(m, m)) for m in models]
    handles.append(_mean_legend_handle())
    ncol = max(1, -(-len(handles) // 3))   # ceil(n / 3) -> ~3 rows
    fig.legend(handles=handles, loc="lower center", ncol=ncol,
               fontsize=FS_LEGEND, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0, 0.16, 1, 1.0))
    path = save_figure(fig, out_dir, f"by_phase_h{h}.pdf")
    plt.close(fig)
    return path


def _plot_overall(work: pd.DataFrame, models: list[str], h: int, out_dir: Path) -> Path:
    """One figure per horizon: a grid of metric panels; one box per model (no phases)."""
    apply_style()
    width = float(np.clip(len(models) * 1.6, 9.0, 16.0))
    ncols = 2
    nrows = -(-len(METRICS) // ncols)  # ceil
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, 4.5 * nrows), squeeze=False)
    flat_axes = axes.ravel()
    for ax in flat_axes[len(METRICS):]:  # hide any unused panels
        ax.set_visible(False)
    for ax, metric in zip(flat_axes, METRICS):
        logy = METRIC_LOGY_DEFAULTS.get(metric, False)
        positions, data, labels, colours = [], [], [], []
        for k, model in enumerate(models):
            vals = _clean(work.loc[work["model_key"] == model, metric]
                          .to_numpy(dtype=float), logy)
            if vals.size == 0:
                continue
            positions.append(k)
            data.append(vals)
            labels.append(MODEL_DISPLAY.get(model, model))
            colours.append(MODEL_COLOURS[model])
        if data:
            bp = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True,
                            showfliers=False, whis=_WHIS, showmeans=True,
                            meanprops=_MEAN_PROPS, manage_ticks=False)
            for patch, colour in zip(bp["boxes"], colours):
                patch.set_facecolor(colour)
                patch.set_alpha(0.85)
                patch.set_edgecolor(COLORS.DARK)
                patch.set_linewidth(0.6)
            for med in bp["medians"]:
                med.set_color(COLORS.MAP_BOUNDARY)
                med.set_linewidth(1.1)
        if logy:
            ax.set_yscale("log")
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=FS_TICK)
        ax.set_ylabel(METRIC_LABELS.get(metric, metric.upper()), fontsize=FS_AXLABEL)
        ax.tick_params(axis="y", labelsize=FS_TICK)
        ax.set_title(metric.upper(), fontsize=FS_TITLE, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=GRID_ALPHA)

    fig.legend(handles=[_mean_legend_handle()], loc="upper right",
               fontsize=FS_LEGEND, frameon=True)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = save_figure(fig, out_dir, f"overall_h{h}.pdf")
    plt.close(fig)
    return path


# Median tables

def _median_overall(work: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Long frame [model_key, metric, median] over all points per model."""
    rows: list[dict] = []
    for model in models:
        sub = work[work["model_key"] == model]
        for metric in METRICS:
            rows.append({"model_key": model, "metric": metric,
                         "median": float(sub[metric].median())})
    return pd.DataFrame(rows)


def _median_by_phase(work: pd.DataFrame, models: list[str],
                     phases_present: list[str]) -> pd.DataFrame:
    """Long frame [phase, model_key, metric, median] per phase x model."""
    rows: list[dict] = []
    for phase in phases_present:
        pslice = work[work["phase"] == phase]
        for model in models:
            sub = pslice[pslice["model_key"] == model]
            if sub.empty:
                continue
            for metric in METRICS:
                rows.append({"phase": phase, "model_key": model, "metric": metric,
                             "median": float(sub[metric].median())})
    return pd.DataFrame(rows)


def _md_block(section: pd.DataFrame) -> list[str]:
    """Markdown rows = model, cols = metric, for one (sub-)table."""
    header = ["model"] + [m.upper() for m in METRICS]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for model in MODEL_KEYS:
        row = section[section["model_key"] == model]
        if row.empty:
            continue
        cells = [MODEL_DISPLAY.get(model, model)]
        for metric in METRICS:
            r = row[row["metric"] == metric]
            cells.append(_fmt_metric(metric, float(r["median"].iloc[0]), 0.0, show_std=False)
                         if not r.empty else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _render_median_md(long_df: pd.DataFrame, out_path: Path, h: int,
                      by_phase: bool = False) -> None:
    ahead = f"{h + 1} week{'s' if h > 0 else ''} ahead"
    scope = "by pandemic phase" if by_phase else "overall"
    lines = [f"# Case prediction — median error {scope} (h{h}, {ahead})", ""]
    lines.append("Median across region-weeks of each model's run-averaged error for "
                 "each metric; this equals the median line of the corresponding boxplot.")
    lines.append("")
    if by_phase:
        for phase in sorted(long_df["phase"].unique(), key=_phase_sort_key):
            lines.append(f"## {phase}")
            lines.append("")
            lines += _md_block(long_df[long_df["phase"] == phase])
            lines.append("")
    else:
        lines += _md_block(long_df)
        lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    logger.info("Wrote %s", out_path)


# Entry point

def main(mode: str = DEFAULT_AGG_MODE, ensembles: bool = False) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    phases = load_main_phases()
    label_map = {f"Phase {p['phase']}": _PHASE_DESC_SHORT.get(p["description"],
                                                              f"Phase {p['phase']}")
                 for p in phases}
    out_dir = case_images_path(mode, ensembles) / "box_plots"
    paths: list[Path] = []

    for h in BOX_HORIZONS:
        tidy = load_case_tidy(f"case_prediction_h{h}", mode, include_ensembles=ensembles)
        if tidy.empty:
            logger.warning("No data for case_prediction_h%d (mode=%s)", h, mode)
            continue
        work = tidy.reset_index(drop=True).copy()
        for metric in METRICS:
            work[metric] = apply_metric_to_error(work, metric).to_numpy(dtype=float)

        # Collapse the run dimension: one point per region-week = a model's per-run
        # metric averaged across runs. Phase is a function of target_date, so every
        # run of a region-week shares it (the mean never crosses a phase boundary).
        work = (work.groupby(_REGION_WEEK_KEYS, observed=True)[list(METRICS)]
                    .mean().reset_index())
        work["phase"] = _assign_phase(work, phases)

        models = order_models(work["model_key"].unique())
        phases_present = [p for p in sorted(work["phase"].unique(), key=_phase_sort_key)
                          if p != "—"]

        paths.append(_plot_by_phase(work, models, phases_present, label_map, h, out_dir))
        paths.append(_plot_overall(work, models, h, out_dir))

        med_overall = _median_overall(work, models)
        _render_median_md(med_overall, out_dir / f"median_overall_h{h}.md", h)
        render_csv(med_overall, out_dir / f"median_overall_h{h}.csv")

        med_phase = _median_by_phase(work, models, phases_present)
        if not med_phase.empty:
            _render_median_md(med_phase, out_dir / f"median_by_phase_h{h}.md", h,
                              by_phase=True)
            render_csv(med_phase, out_dir / f"median_by_phase_h{h}.csv")
        paths += [out_dir / f"median_overall_h{h}.csv", out_dir / f"median_by_phase_h{h}.csv"]
        logger.info("h%d: wrote by_phase + overall boxplots and median tables", h)

    return [p for p in paths if p]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=AGG_MODES, default=DEFAULT_AGG_MODE,
                        help="Run-aggregation mode (default: best_val).")
    parser.add_argument("--ensembles", action="store_true",
                        help="Add ensemble models (avg mode only) -> separate folder.")
    _a = parser.parse_args()
    main(mode=_a.mode, ensembles=_a.ensembles and _a.mode == "avg")
