"""New-edge-weighted variant-macro metrics over time and by horizon.

Two plot families for the macro metric (see ``weighted_macro``), all-variants
scope only:

  over_time_weighted/{all_edges|first_time}/{metric}/h{H}.pdf
      one line per model of the per-week weighted-macro metric (mean ± std over
      runs), with phase shading and a cases / variant-count panel below — the same
      dual-panel layout as the micro metrics-over-time plots.

  by_horizon_weighted/{all_edges|first_time}/{metric}.pdf
      one line per model of the overall (new-edge-weighted across weeks) value
      against the forecast horizon h0..h3 (mean ± std over runs).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualisations_and_calculations.common.style import COLORS, FONT, GRID_ALPHA, apply_style, save_figure

from ..config import VARIANT_HORIZONS, VARIANT_IMAGES_PATH
from . import graph_stats
from .shared import (
    BASELINE,
    METRICS,
    MODEL_COLOURS,
    MODEL_DISPLAY,
    add_fine_date_grid,
    draw_phase_labels_top,
    draw_phase_spans,
    load_main_phases,
    load_weekly_cases,
    order_models,
    plot_cases_subplot,
)
from .weighted_macro import load_variant_week, over_time as wm_over_time, per_run_overall

import visualisations_and_calculations.dataset_analysis.variant_development_visualisation as vd
from matplotlib.patches import Patch
from .metrics_over_time import OTHER_LABEL, build_variant_cases

logger = logging.getLogger(__name__)

CORE_METRICS: tuple[str, ...] = ("accuracy", "precision", "recall", "f1", "mcc")
# (edge-scope prefix, output subfolder, scope label for the title).
SCOPE_VIEWS: list[tuple[str, str, str]] = [
    ("", "all_edges", "all edges"),
    ("ft_", "first_time", "first-time edges"),
]
# Variant-scope views: all variants + the within-phase top-3 / top-15 sets.
VAR_SCOPES: list[tuple[str, str]] = [
    ("", "all_variants"),
    ("ptop3_", "top3"),
    ("ptop15_", "top15"),
]

# Enlarged fonts for the over-time plots (axis labels / ticks / legend).
OT_AXIS = FONT.AXIS_LABEL + 5
OT_TICK = FONT.TICK_NORMAL + 4
OT_LEG = FONT.LEGEND + 4


def _autoscale(series: list, cfg) -> tuple[float, float]:
    los, his = [], []
    for wide in series:
        mu = wide["mean"].to_numpy(dtype=float)
        sd = wide["std"].to_numpy(dtype=float)
        finite = np.isfinite(mu)
        if finite.any():
            los.append(float(np.nanmin((mu - sd)[finite])))
            his.append(float(np.nanmax((mu + sd)[finite])))
    if not los:
        return cfg.vmin, cfg.vmax
    lo, hi = min(los), max(his)
    pad = max((hi - lo) * 0.08, 1e-3)
    return max(lo - pad, cfg.vmin), min(hi + pad, cfg.vmax)


def _plot_over_time(vw, horizon: int, metric_key: str, out_dir: Path, *,
                    var_cases, var_colours, phases, scope: str = "") -> Path | None:
    apply_style()
    cfg = METRICS[metric_key]
    models = order_models(vw["model_key"].unique())
    if cfg.scope == "ft_":          # "Last" can't predict first-time edges — drop it
        models = [m for m in models if m != BASELINE]
    series = {m: wm_over_time(vw, m, horizon, metric_key, scope) for m in models}
    series = {m: s for m, s in series.items() if not s.empty and s["mean"].notna().any()}
    if not series:
        return None

    all_dates = [s["target_date"] for s in series.values()]
    x_min = min(s.min() for s in all_dates)
    x_max = max(s.max() for s in all_dates)

    fig, (ax_main, ax_bot) = plt.subplots(
        2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [2.2, 2.0]})
    draw_phase_spans(ax_main, phases, x_min=x_min, x_max=x_max, draw_labels=False)
    if cfg.diverging:
        ax_main.axhline(0.0, color=COLORS.LIGHT_GRAY, linewidth=0.8, linestyle="--", zorder=1)

    for model_key, wide in series.items():
        colour = MODEL_COLOURS.get(model_key, COLORS.MID_GRAY)
        x = wide["target_date"]
        mu = wide["mean"].to_numpy(dtype=float)
        sd = wide["std"].to_numpy(dtype=float)
        ax_main.fill_between(x, mu - sd, mu + sd, color=colour, alpha=0.16, linewidth=0)
        ax_main.plot(x, mu, color=colour, linewidth=1.4,
                     label=MODEL_DISPLAY.get(model_key, model_key))

    ax_main.set_ylabel(cfg.label, fontsize=OT_AXIS)
    ax_main.tick_params(axis="x", labelbottom=False)
    ax_main.tick_params(axis="y", labelsize=OT_TICK)
    ax_main.grid(True, linestyle="--", alpha=GRID_ALPHA)
    ax_main.set_xlim(x_min, x_max)
    ax_main.set_ylim(*_autoscale(list(series.values()), cfg))
    draw_phase_labels_top(ax_main, phases, x_min, x_max)

    # Bottom: weekly cases split into per-variant bands (same layered composition
    # as the micro metrics-over-time plots).
    draw_phase_spans(ax_bot, phases, x_min=x_min, x_max=x_max, draw_labels=False)
    pad = pd.Timedelta(days=7)
    est = var_cases[(var_cases.index >= x_min - pad) & (var_cases.index <= x_max + pad)]
    cols = list(est.columns)                 # top-N (desc) then "Other variants"
    ax_bot.stackplot(est.index, [est[c].to_numpy() for c in cols],
                     colors=[var_colours[c] for c in cols], labels=cols,
                     alpha=0.85, linewidth=0)
    ax_bot.set_xlim(x_min, x_max)
    ax_bot.set_ylim(bottom=0)
    ax_bot.set_ylabel("Cases / week", fontsize=OT_AXIS)
    ax_bot.tick_params(axis="both", labelsize=OT_TICK)
    ax_bot.grid(True, linestyle="--", alpha=GRID_ALPHA)
    add_fine_date_grid(ax_main)
    add_fine_date_grid(ax_bot)

    # Model legend first, then the variant-composition band beneath it (bare
    # lineage names, no WHO label suffix).
    handles, labels = ax_main.get_legend_handles_labels()
    fig.tight_layout(rect=[0, 0.20, 1.0, 1.0])
    fig.subplots_adjust(hspace=0.08)
    leg = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.135),
                     ncol=max(1, len(labels)), fontsize=OT_LEG, framealpha=0.9)
    leg.set_zorder(7)
    var_handles = [Patch(facecolor=var_colours[c], alpha=0.85) for c in cols]
    fig.legend(var_handles, list(cols), loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=8, fontsize=OT_LEG - 4, framealpha=0.9,
               title="Variant composition (share of cases)")
    save_figure(fig, out_dir, f"h{horizon}.pdf")
    return out_dir / f"h{horizon}.pdf"


def over_time(horizons: Iterable[int] = VARIANT_HORIZONS,
              metrics: Iterable[str] = CORE_METRICS) -> list[Path]:
    vw = load_variant_week()
    if vw.empty:
        logger.warning("No weighted-macro data; skipping over-time plots.")
        return []
    cases_df = load_weekly_cases()
    var_cases, _variants, var_colours = build_variant_cases(cases_df)
    phases = load_main_phases()
    root = VARIANT_IMAGES_PATH / "over_time_weighted"
    paths: list[Path] = []
    for h in horizons:
        for var_prefix, var_folder in VAR_SCOPES:
            for edge_prefix, folder, _label in SCOPE_VIEWS:
                for metric in metrics:
                    p = _plot_over_time(vw, h, f"{edge_prefix}{metric}",
                                        root / var_folder / folder / metric,
                                        var_cases=var_cases, var_colours=var_colours,
                                        phases=phases, scope=var_prefix)
                    if p:
                        paths.append(p)
    logger.info("Done: %d weighted-macro over-time plots", len(paths))
    return paths


def _plot_by_horizon(vw, metric_key: str, horizons: list[int], out_dir: Path,
                     metric: str) -> Path | None:
    apply_style()
    cfg = METRICS[metric_key]
    models = order_models(vw["model_key"].unique())
    if cfg.scope == "ft_":          # "Last" can't predict first-time edges — drop it
        models = [m for m in models if m != BASELINE]
    fig, ax = plt.subplots(figsize=(7, 5))
    drew = False
    for model in models:
        means, stds, xs = [], [], []
        for h in horizons:
            per_run = per_run_overall(vw, model, h, metric_key)
            if per_run:
                xs.append(h)
                means.append(float(np.mean(per_run)))
                stds.append(float(np.std(per_run, ddof=1)) if len(per_run) > 1 else 0.0)
        if not xs:
            continue
        drew = True
        colour = MODEL_COLOURS.get(model, COLORS.MID_GRAY)
        means_a, stds_a = np.array(means), np.array(stds)
        ax.fill_between(xs, means_a - stds_a, means_a + stds_a, color=colour,
                        alpha=0.16, linewidth=0)
        ax.plot(xs, means_a, marker="o", color=colour, linewidth=1.6,
                label=MODEL_DISPLAY.get(model, model))
    if not drew:
        plt.close(fig)
        return None
    if cfg.diverging:
        ax.axhline(0.0, color=COLORS.LIGHT_GRAY, linewidth=0.8, linestyle="--")
    ax.set_xticks(list(horizons))
    ax.set_xticklabels([f"h{h}\n({h + 1}wk)" for h in horizons])
    ax.set_xlabel("Forecast horizon", fontsize=FONT.AXIS_LABEL)
    ax.set_ylabel(cfg.label, fontsize=FONT.AXIS_LABEL)
    ax.grid(True, linestyle="--", alpha=GRID_ALPHA)
    ax.legend(fontsize=FONT.LEGEND, framealpha=0.9)
    save_figure(fig, out_dir, f"{metric}.pdf")
    return out_dir / f"{metric}.pdf"


def by_horizon(horizons: Iterable[int] = VARIANT_HORIZONS,
               metrics: Iterable[str] = CORE_METRICS) -> list[Path]:
    vw = load_variant_week()
    if vw.empty:
        logger.warning("No weighted-macro data; skipping by-horizon plots.")
        return []
    horizons = list(horizons)
    root = VARIANT_IMAGES_PATH / "by_horizon_weighted"
    paths: list[Path] = []
    for edge_prefix, folder, _label in SCOPE_VIEWS:
        for metric in metrics:
            p = _plot_by_horizon(vw, f"{edge_prefix}{metric}", horizons,
                                 root / folder, metric)
            if p:
                paths.append(p)
    logger.info("Done: %d weighted-macro by-horizon plots", len(paths))
    return paths


def main() -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    return over_time() + by_horizon()


if __name__ == "__main__":
    main()
