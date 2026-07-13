"""Faceted-by-phase line plots of the variant-prediction F1 vs forecast horizon.

The plot companion to the per-phase summary tables (see ``summary_tables``): the
same overall value the tables report, drawn against the forecast horizon h0..h3
with one facet per pandemic phase. Two weightings, each in its own figure and
computed identically to the matching table column so they agree by construction:

  weighted/   — new-edge-weighted variant-macro F1 (Tables 4.1 / 4.2): each
                variant's per-week F1 averaged weighted by its new-edge count
                (``per_run_overall`` on the phase-sliced variant-week frame).
  unweighted/ — overall micro F1 (the plain ``F1`` table column): confusion
                counts pooled over every variant/region, then one F1
                (``pooled_metric`` per run).

One figure per (weighting, variant scope), a 2x2 phase grid sharing one y-axis:

    phase_horizon_lines/{weighted|unweighted}/{all_variants|top15|...}/{metric}.pdf

``all_variants`` mirrors the all-variants table; ``top15`` the within-phase
top-15 one. Values are mean ± std across runs.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualisations_and_calculations.common.style import COLORS, FONT, GRID_ALPHA, apply_style, save_figure

from ..config import VARIANT_HORIZONS, VARIANT_IMAGES_PATH
from ..tables import _assign_phase, _phase_sort_key
from .loader import load_variant_confusion
from .shared import (
    BASELINE,
    METRICS,
    MODEL_COLOURS,
    MODEL_DISPLAY,
    load_main_phases,
    order_models,
    pooled_metric,
)
from .weighted_macro import load_variant_week, per_run_overall

logger = logging.getLogger(__name__)

CORE_METRICS: tuple[str, ...] = ("accuracy", "precision", "recall", "f1", "mcc")

# Variant-scope views: all variants + the within-phase top-3 / top-15 / top-30
# sets. "all_variants" -> Table 4.1, "top15" -> Table 4.2.
VAR_SCOPES: list[tuple[str, str]] = [
    ("", "all_variants"),
    ("ptop3_", "top3"),
    ("ptop15_", "top15"),
    ("ptop30_", "top30"),
]

# Per-model line style: baseline dashed, GNNs solid; a distinct marker each.
MODEL_STYLE: dict[str, dict] = {
    "persistence": {"linestyle": "--", "marker": "o"},
    "variantgnn": {"linestyle": "-", "marker": "s"},
    "variantgnn_lstm": {"linestyle": "-", "marker": "^"},
}

# Enlarged fonts (facet titles / axis labels / ticks / legend).
FS_TITLE = FONT.TITLE_MEDIUM + 3
FS_AXIS = FONT.AXIS_LABEL + 5
FS_TICK = FONT.TICK_NORMAL + 4
FS_LEG = FONT.LEGEND + 4

# One entry per weighting: output subfolder, y-axis prefix, and the per-run value
# getter (returns the list of per-run values the tables average over runs).
RunGetter = Callable[[str, int, int, str], list]


def _phase_label(phase: str) -> str:
    """Facet title — the full 'Phase 4' label as stored."""
    return phase


def _series(runs: RunGetter, model: str, phase: str, horizons: list[int],
            metric_key: str, scope: str) -> tuple[list[int], np.ndarray, np.ndarray]:
    """(xs, means, stds) of the metric vs horizon for one model × phase."""
    xs, means, stds = [], [], []
    for h in horizons:
        per_run = [v for v in runs(model, phase, h, scope) if np.isfinite(v)]
        if per_run:
            xs.append(h)
            means.append(float(np.mean(per_run)))
            stds.append(float(np.std(per_run, ddof=1)) if len(per_run) > 1 else 0.0)
    return xs, np.array(means), np.array(stds)


def _plot_scope(runs: RunGetter, models: list[str], metric_key: str, scope: str,
                ylabel: str, horizons: list[int], phases: list[str],
                out_dir: Path, metric: str) -> Path | None:
    apply_style()
    cfg = METRICS[metric_key]

    # Gather every series first so all facets share one y-scale (both rows alike).
    data: dict[tuple[str, str], tuple] = {}
    lo, hi = np.inf, -np.inf
    for phase in phases:
        for model in models:
            xs, means, stds = _series(runs, model, phase, horizons, metric_key, scope)
            if not xs:
                continue
            data[(phase, model)] = (xs, means, stds)
            lo = min(lo, float(np.min(means - stds)))
            hi = max(hi, float(np.max(means + stds)))
    if not data:
        return None
    pad = max((hi - lo) * 0.08, 1e-3)
    ylim = (max(lo - pad, cfg.vmin), min(hi + pad, cfg.vmax))

    ncols = 2
    nrows = int(np.ceil(len(phases) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.52 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    flat = axes.flatten()

    for ax, phase in zip(flat, phases):
        if cfg.diverging:
            ax.axhline(0.0, color=COLORS.LIGHT_GRAY, linewidth=0.8, linestyle="--", zorder=1)
        for model in models:
            if (phase, model) not in data:
                continue
            xs, means, stds = data[(phase, model)]
            colour = MODEL_COLOURS.get(model, COLORS.MID_GRAY)
            style = MODEL_STYLE.get(model, {"linestyle": "-", "marker": "o"})
            ax.fill_between(xs, means - stds, means + stds, color=colour,
                            alpha=0.16, linewidth=0)
            ax.plot(xs, means, color=colour, linewidth=1.6,
                    label=MODEL_DISPLAY.get(model, model), **style)
        ax.set_title(_phase_label(phase), fontsize=FS_TITLE, fontweight="bold")
        ax.set_xticks(horizons)
        ax.set_ylim(*ylim)
        ax.tick_params(axis="both", labelsize=FS_TICK)
        ax.grid(True, linestyle="--", alpha=GRID_ALPHA)

    # Blank any unused facet cells (keeps a clean 2x2 when <4 phases).
    for ax in flat[len(phases):]:
        ax.set_visible(False)

    # Shared axis labels: x on the bottom row, y on the left column.
    for ax in axes[-1]:
        ax.set_xlabel("Horizon", fontsize=FS_AXIS)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=FS_AXIS)

    handles, labels = flat[0].get_legend_handles_labels()
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.legend(handles, labels, loc="lower center", ncol=max(1, len(labels)),
               fontsize=FS_LEG, framealpha=0.9, bbox_to_anchor=(0.5, 0.0))
    save_figure(fig, out_dir, f"{metric}.pdf")
    return out_dir / f"{metric}.pdf"


def _weighted_getter(vw: pd.DataFrame, metric_key: str) -> RunGetter:
    """New-edge-weighted variant-macro per-run values (Tables 4.1 / 4.2)."""
    def runs(model: str, phase: str, h: int, scope: str) -> list:
        return per_run_overall(vw[vw["phase"] == phase], model, h, metric_key, scope)
    return runs


def _unweighted_getter(cf: pd.DataFrame, metric_key: str) -> RunGetter:
    """Overall micro F1 (pooled counts, no new-edge weighting) per-run values."""
    def runs(model: str, phase: str, h: int, scope: str) -> list:
        mdf = cf[(cf["model_key"] == model) & (cf["horizon"] == h)
                 & (cf["phase"] == phase)]
        return [pooled_metric(r, metric_key, scope)
                for _, r in mdf.groupby("run_idx", observed=True)]
    return runs


def main(horizons: Iterable[int] = VARIANT_HORIZONS,
         metrics: Iterable[str] = ("f1",)) -> list[Path]:
    """Faceted-by-phase F1 line plots — weighted and unweighted, per variant scope.

    Weighted = the new-edge-weighted variant-macro F1 backing the per-phase
    summary tables (Tables 4.1 / 4.2); unweighted = the overall micro F1 (plain
    pooled-count ``F1`` column) that applies no weighting.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    phases_def = load_main_phases()

    vw = load_variant_week()
    if not vw.empty:
        vw = vw.copy()
        vw["phase"] = _assign_phase(vw, phases_def)
    cf = load_variant_confusion()
    if not cf.empty:
        cf = cf.copy()
        cf["phase"] = _assign_phase(cf, phases_def)
    if vw.empty and cf.empty:
        logger.warning("No variant data; skipping phase-horizon line plots.")
        return []

    phase_src = vw if not vw.empty else cf
    phases = [p for p in sorted(phase_src["phase"].unique(), key=_phase_sort_key)
              if p != "—"]
    if not phases:
        logger.warning("No in-phase target dates; skipping phase-horizon line plots.")
        return []

    horizons = list(horizons)
    root = VARIANT_IMAGES_PATH / "phase_horizon_lines"
    # (subfolder, y-axis prefix, getter factory, source frame).
    views = [
        ("weighted", "Weighted ", _weighted_getter, vw),
        ("unweighted", "", _unweighted_getter, cf),
    ]
    paths: list[Path] = []
    for wkey, yprefix, factory, frame in views:
        if frame.empty:
            logger.warning("No %s data; skipping that weighting.", wkey)
            continue
        models = order_models(frame["model_key"].unique())
        for metric in metrics:
            cfg = METRICS[metric]
            mdls = [m for m in models if m != BASELINE] if cfg.scope == "ft_" else models
            getter = factory(frame, metric)
            ylabel = f"{yprefix}{cfg.label}"
            for var_prefix, var_folder in VAR_SCOPES:
                p = _plot_scope(getter, mdls, metric, var_prefix, ylabel, horizons,
                                phases, root / wkey / var_folder, metric)
                if p:
                    paths.append(p)
    logger.info("Done: %d phase-horizon line plots under %s", len(paths), root)
    return paths


if __name__ == "__main__":
    main()
