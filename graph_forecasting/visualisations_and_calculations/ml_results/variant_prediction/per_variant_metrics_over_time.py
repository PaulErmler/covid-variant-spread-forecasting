"""Per-variant edge-prediction metrics over time.

One figure per (lineage × GNN model × horizon), beside the highlight snapshot
frames, showing how the model tracks a single lineage across the timeline. Uses
the median of the runs' binary predictions (per-cell majority vote), the same
median the highlight maps use.

  Top panel    : performance metrics over the lineage's region column (all
                 edges) — accuracy, precision, recall, F1 — with the persistence
                 ("Last") baseline overlaid as dashed lines.
  Middle panel : new-edge metrics over first-time cells (~current) — precision,
                 recall, F1 (the `new_edge_pr_annotation` definition).
  Bottom panel : count of genuinely new edges for the lineage (target & ~current)
                 at each date — a single line that drops to 0 when there are none.

Pandemic-phase shading + top labels behind both panels.

Output:
  snapshot_maps_with_current_highlight/rank{NNN}_{vid}/{model}/h{H}/metrics_over_time.{pdf,png}
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualisations_and_calculations.common.style import (
    COLORS,
    GRID_ALPHA,
    apply_style,
    save_figure,
)

from ..config import VARIANT_HORIZONS, VARIANT_IMAGES_PATH
from .loader import iter_fold_predictions
from .shared import (
    BASELINE,
    GNN_MODELS,
    add_fine_date_grid,
    draw_phase_labels_top,
    draw_phase_spans,
    load_main_phases,
    metric_from_counts,
)
from .snapshot_maps_per_variant import _appears, select_variants

logger = logging.getLogger(__name__)

FOLDER = "snapshot_maps_with_current_highlight"

# Enlarged text sizes (all text in these standalone per-variant figures).
FS_AXIS_LABEL = 14
FS_TICK = 14
FS_LEGEND = 13
FS_PHASE_LABEL = 13
FS_PANEL_LABEL = 18

# (count-metric key, legend label, colour). Precision/recall/F1 keep the same
# colour across both panels so the eye can pair them.
ACC_METRICS: list[tuple[str, str, object]] = [
    ("accuracy", "Accuracy", COLORS.BLUE),
    ("precision", "Precision", COLORS.AMBER),
    ("recall", "Recall", COLORS.GREEN),
    ("f1", "F1", COLORS.RED),
]
NEW_METRICS: list[tuple[str, str, object]] = [
    ("precision", "New-edge precision", COLORS.AMBER),
    ("recall", "New-edge recall", COLORS.GREEN),
    ("f1", "New-edge F1", COLORS.RED),
]


def _break_gaps(x, y):
    """Split a line at date gaps larger than one step.

    Inserts a NaN between consecutive points more than ~1 step (one week) apart,
    so only adjacent datapoints are joined by a continuous line; points separated
    by missing weeks are left unconnected. All original points are preserved, so
    markers are unaffected.
    """
    xs_in = pd.Series(pd.to_datetime(list(x))).reset_index(drop=True)
    y = np.asarray(y, dtype=float)
    if len(xs_in) < 2:
        return list(xs_in), list(y)
    thresh = xs_in.diff().dropna().min() * 1.5   # ~1 week step -> break at >1 gap
    xs, ys = [], []
    for i in range(len(xs_in)):
        if i > 0 and (xs_in.iloc[i] - xs_in.iloc[i - 1]) > thresh:
            xs.append(xs_in.iloc[i - 1] + (xs_in.iloc[i] - xs_in.iloc[i - 1]) / 2)
            ys.append(np.nan)
        xs.append(xs_in.iloc[i])
        ys.append(float(y[i]))
    return xs, ys


def _counts(pl_col, tg_col, sel) -> tuple[int, int, int, int]:
    """(tp, fp, tn, fn) over the cells selected by boolean `sel` in one column."""
    tp = int((pl_col & tg_col & sel).sum())
    fp = int((pl_col & ~tg_col & sel).sum())
    fn = int((~pl_col & tg_col & sel).sum())
    tn = int((~pl_col & ~tg_col & sel).sum())
    return tp, fp, tn, fn


def _series_for_variant(items: list[dict], vid: str) -> pd.DataFrame:
    """Per-target-date accuracy + new-edge metrics for one lineage's column."""
    rows: list[dict] = []
    for it in items:
        if not _appears(it, vid):
            continue
        vj = it["variant_ids"].index(vid)
        pl = np.asarray(it["pred_label"])[:, vj].astype(bool)
        tg = np.asarray(it["target"])[:, vj].astype(bool)
        cur = np.asarray(it["current_exists"])[:, vj].astype(bool)
        all_cells = np.ones_like(pl, dtype=bool)
        first_time = ~cur

        acc_counts = _counts(pl, tg, all_cells)        # all edges
        new_counts = _counts(pl, tg, first_time)       # novel spread only

        row = {"target_date": it["target_date"]}
        for key, _, _ in ACC_METRICS:
            row[f"acc_{key}"] = float(metric_from_counts(key, *acc_counts))
        for key, _, _ in NEW_METRICS:
            row[f"new_{key}"] = float(metric_from_counts(key, *new_counts))
        # Genuinely new edges for this lineage: actual spread into first-time cells.
        row["new_edge_count"] = int((tg & first_time).sum())
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("target_date").reset_index(drop=True)


def _draw_panel(ax, df, metrics, ylabel, phases, x_min, x_max, *,
                prefix: str, top_labels: bool, baseline_df=None) -> None:
    draw_phase_spans(ax, phases, x_min=x_min, x_max=x_max, draw_labels=False)
    x = df["target_date"]
    for key, label, colour in metrics:
        xs, ys = _break_gaps(x, df[f"{prefix}{key}"].to_numpy(dtype=float))
        ax.plot(xs, ys, color=colour, linewidth=1.6, marker="o", markersize=3, label=label)
    # Persistence ("Last") baseline overlaid as dashed lines in the same per-metric
    # colours; one grey proxy handle marks the dashed style in the legend.
    if baseline_df is not None and not baseline_df.empty:
        bx = baseline_df["target_date"]
        for key, _label, colour in metrics:
            xs, ys = _break_gaps(bx, baseline_df[f"{prefix}{key}"].to_numpy(dtype=float))
            ax.plot(xs, ys, color=colour, linewidth=1.3, linestyle="--", alpha=0.9)
        ax.plot([], [], color=COLORS.MID_GRAY, linewidth=1.3, linestyle="--",
                label="Baseline")
    ax.set_ylabel(ylabel, fontsize=FS_AXIS_LABEL)
    ax.tick_params(axis="both", labelsize=FS_TICK)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(x_min, x_max)
    ax.grid(True, linestyle="--", alpha=GRID_ALPHA)
    if top_labels:
        # Phase name above the panel (not inside the plot area); no sub-labels.
        # Phase 4 is dropped — it sits at the far-left edge and crowds the y axis.
        draw_phase_labels_top(ax, phases, x_min, x_max, label_fs=FS_PHASE_LABEL,
                              y_label=1.05, y_desc=1.02, va="bottom", draw_desc=False,
                              skip_phases={"4"})
    ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0),
              fontsize=FS_LEGEND, framealpha=0.9)


def _draw_count_panel(ax, df, phases, x_min, x_max) -> None:
    """Single line: count of genuinely new edges for the lineage per date."""
    draw_phase_spans(ax, phases, x_min=x_min, x_max=x_max, draw_labels=False)
    y = df["new_edge_count"].to_numpy(dtype=float)
    xs, ys = _break_gaps(df["target_date"], y)
    ax.plot(xs, ys, color=COLORS.PURPLE, linewidth=1.6,
            marker="o", markersize=3, label="New edges")
    ax.set_ylabel("New edges (count)", fontsize=FS_AXIS_LABEL)
    ax.tick_params(axis="both", labelsize=FS_TICK)
    ax.set_ylim(0, max(1.0, float(y.max()) if y.size else 1.0) * 1.08)
    ax.set_xlim(x_min, x_max)
    ax.grid(True, linestyle="--", alpha=GRID_ALPHA)
    ax.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0),
              fontsize=FS_LEGEND, framealpha=0.9)


def _plot(df: pd.DataFrame, vid: str, rank: int, model: str, horizon: int,
          phases: list[dict], baseline_df: pd.DataFrame | None = None) -> Path:
    apply_style()
    x_min, x_max = df["target_date"].min(), df["target_date"].max()

    fig, (ax_acc, ax_new, ax_cnt) = plt.subplots(
        3, 1, figsize=(14, 7.65), sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.0, 0.6]})

    _draw_panel(ax_acc, df, ACC_METRICS, "Performance Metrics",
                phases, x_min, x_max, prefix="acc_", top_labels=True,
                baseline_df=baseline_df)
    ax_acc.tick_params(axis="x", labelbottom=False)
    _draw_panel(ax_new, df, NEW_METRICS, "New-edge metrics",
                phases, x_min, x_max, prefix="new_", top_labels=False)
    ax_new.tick_params(axis="x", labelbottom=False)
    _draw_count_panel(ax_cnt, df, phases, x_min, x_max)
    ax_cnt.set_xlabel("Target date", fontsize=FS_AXIS_LABEL)

    add_fine_date_grid(ax_acc)
    add_fine_date_grid(ax_new)
    add_fine_date_grid(ax_cnt)

    # Panel labels (a, b, c) — same style/placement as the other multi-panel
    # thesis figures (top-right corner of each panel).
    for label, ax in zip("abc", (ax_acc, ax_new, ax_cnt)):
        ax.text(0.985, 0.94, label, transform=ax.transAxes, ha="right", va="top",
                fontsize=FS_PANEL_LABEL, fontweight="bold")

    # Angle the date ticks slightly so neighbouring labels don't collide.
    plt.setp(ax_cnt.get_xticklabels(), rotation=25, ha="right",
             rotation_mode="anchor")

    fig.tight_layout(rect=[0, 0, 0.86, 1.0])
    fig.subplots_adjust(hspace=0.08)

    out_dir = VARIANT_IMAGES_PATH / FOLDER / f"rank{rank:03d}_{vid}" / model / f"h{horizon}"
    save_figure(fig, out_dir, "metrics_over_time.pdf")
    return out_dir / "metrics_over_time.pdf"


def main(*, n_top: int = 20, horizons=VARIANT_HORIZONS,
         models: list[str] | None = None, run_idx: int | None = None) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_style()
    phases = load_main_phases()
    selected = select_variants(n_top=n_top, n_total=n_top)
    logger.info("Per-variant metrics over time: %d lineages, median=%s",
                len(selected), run_idx is None)

    candidates = models or list(GNN_MODELS)
    paths: list[Path] = []
    baseline_items: dict[int, list[dict]] = {}
    for model in candidates:
        for h in horizons:
            # Load the (median) prediction grids once per (model, horizon) and
            # derive every lineage's series from them.
            items = list(iter_fold_predictions(model_key=model, horizon=h, run_idx=run_idx))
            if not items:
                logger.warning("No predictions for %s h%d; skipping", model, h)
                continue
            # Persistence baseline grids for this horizon (loaded once, reused
            # across models) for the dashed overlay on the top panel.
            if h not in baseline_items:
                baseline_items[h] = list(iter_fold_predictions(
                    model_key=BASELINE, horizon=h, run_idx=run_idx))
            n = 0
            for vid, rank in selected:
                df = _series_for_variant(items, vid)
                if df.empty:
                    continue
                bdf = _series_for_variant(baseline_items[h], vid)
                paths.append(_plot(df, vid, rank, model, h, phases, baseline_df=bdf))
                n += 1
            logger.info("%s h%d: %d lineage plots", model, h, n)
    logger.info("Done: %d per-variant metric-over-time plots", len(paths))
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-top", type=int, default=20,
                        help="Number of largest-by-spread lineages (default 20).")
    parser.add_argument("--horizon", type=int, action="append",
                        help="Restrict to these horizons (repeatable).")
    parser.add_argument("--model", action="append", help="Restrict to these models.")
    parser.add_argument("--run", type=int, default=None,
                        help="Use a single run index instead of the median over runs.")
    args = parser.parse_args()
    main(n_top=args.n_top,
         horizons=args.horizon if args.horizon else VARIANT_HORIZONS,
         models=args.model, run_idx=args.run)
