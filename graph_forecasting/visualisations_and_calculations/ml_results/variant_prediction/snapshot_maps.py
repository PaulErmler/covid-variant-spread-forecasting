"""D6: prediction-result snapshots (map + variant circle).

Adapts the graph-snapshot visualisation to show a model's predicted region<->
variant spread for one target date. Every edge that *truly* exists at the target
date, plus every wrongly predicted edge, is drawn and coloured by outcome:

  - dark green  : new spread, correctly predicted        (TP, first-time edge)
  - light green : existing spread, correctly kept         (TP, already present)
  - yellow      : existing spread the model dropped       (FN, already present)
  - orange      : new spread the model missed             (FN, first-time edge)
  - red         : predicted spread that didn't happen     (FP)

Two PNGs per target date:
  - {date}.png          : the full five-colour view above.
  - {date}_only_new.png : only the genuinely new edges, green (predicted) vs
                          orange (missed) — the view that matters for novel spread.

Snapshots are produced for the GNN models only (the persistence "Last" baseline
never predicts new edges) and are split **by horizon**, since the horizon governs
how much novel spread is even possible.

Output:
  <variant_images>/snapshot_maps/{model}/h{H}/{phase}/{date}.png
  <variant_images>/snapshot_maps/{model}/h{H}/{phase}/{date}_only_new.png
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from visualisations.graph_visualiser.graph_visualiser import (
    build_centroid_cache,
    compute_fixed_plot_bounds,
    compute_variant_colors,
    compute_variant_positions,
    draw_region_variant_edges,
    get_map_bounds,
    load_shapefiles,
    plot_regions,
    plot_variants,
)

from visualisations_and_calculations.common.style import COLORS, FONT, apply_style

from ..config import VARIANT_HORIZONS, VARIANT_IMAGES_PATH
from .loader import iter_fold_predictions
from .shared import GNN_MODELS, MODEL_DISPLAY, load_main_phases

logger = logging.getLogger(__name__)

# Outcome colours (see module docstring).
DARK_GREEN = COLORS.OUTCOME_TP_NEW     # new spread, correctly predicted
LIGHT_GREEN = COLORS.OUTCOME_TP_KEPT   # existing spread, correctly kept
YELLOW = COLORS.OUTCOME_FN_KEPT        # existing spread the model dropped
ORANGE = COLORS.OUTCOME_FN_NEW         # new spread the model missed
FP_RED = COLORS.OUTCOME_FP             # predicted spread that didn't happen (FP)

EDGE_WIDTH = 1.4
EDGE_ALPHA = 0.95                  # actual/predicted edge opacity

# Snapshot figures: high-res PNGs, larger legend/annotation fonts, annotation +
# legend placed below the map (shared by snapshot_maps_with_current).
SNAPSHOT_DPI = 150
LEGEND_FONTSIZE = FONT.TITLE_LARGE      # 18
ANNOT_FONTSIZE = FONT.TITLE_LARGE       # 18
LEGEND_TITLE_FONTSIZE = FONT.TITLE_LARGE
# Enlarged label for the highlighted lineage(s) in the with-current highlight maps.
HIGHLIGHT_LABEL_FONTSIZE = FONT.TITLE_LARGE


def save_snapshot(fig, out_path, **savefig_kwargs) -> Path:
    """Write a snapshot as both PNG (raster) and PDF (vector) siblings.

    The PDF drops the raster ``dpi`` kwarg. Returns the PNG path — the collection
    pipeline keys on the PNG.
    """
    out_path = Path(out_path)
    fig.savefig(out_path, **savefig_kwargs)
    pdf_kwargs = {k: v for k, v in savefig_kwargs.items() if k != "dpi"}
    fig.savefig(out_path.with_suffix(".pdf"), **pdf_kwargs)
    return out_path


def _phase_of(date, phases) -> str | None:
    for p in phases:
        if p["start"] <= date < p["end"]:
            return f"Phase {p['phase']}"
    return None


def _slug(phase: str) -> str:
    return phase.replace(" ", "_")


def _full_edges(pl, tg, cur, variant_ids):
    """Edge list for the five-colour view (all true edges + false positives)."""
    new = tg & ~cur
    old = tg & cur

    def collect(mask, colour):
        return [(int(r), variant_ids[int(v)], colour, EDGE_WIDTH)
                for r, v in zip(*np.where(mask))]

    # Draw FPs and kept/dropped existing spread first, the novel spread on top.
    return (collect(pl & ~tg, FP_RED)        # FP
            + collect(old & pl, LIGHT_GREEN)     # TP existing
            + collect(old & ~pl, YELLOW)         # FN existing
            + collect(new & ~pl, ORANGE)         # FN new
            + collect(new & pl, DARK_GREEN))     # TP new


def _only_new_edges(pl, tg, cur, variant_ids):
    """Edge list for the only-new view: every genuinely-new edge (predicted or
    missed) plus edges the model wrongly predicted as new spread that did not
    exist before (FP among the not-currently-present cells)."""
    new = tg & ~cur                 # true new spread
    fp_new = pl & ~tg & ~cur        # predicted new spread that didn't happen

    def collect(mask, colour):
        return [(int(r), variant_ids[int(v)], colour, EDGE_WIDTH)
                for r, v in zip(*np.where(mask))]

    # Missed + wrongly-predicted first, correctly-predicted new spread on top.
    return (collect(new & ~pl, ORANGE)        # FN: missed new spread
            + collect(fp_new, FP_RED)          # FP: predicted new spread that didn't happen
            + collect(new & pl, DARK_GREEN))   # TP: correctly predicted new spread


def _legend(ax, only_new: bool) -> None:
    if only_new:
        handles = [
            Line2D([0], [0], color=DARK_GREEN, lw=3.0, label="Correctly predicted new spread"),
            Line2D([0], [0], color=ORANGE, lw=3.0, label="Missed new spread (predicted absence)"),
            Line2D([0], [0], color=FP_RED, lw=3.0, label="Predicted unrecorded new spread"),
        ]
        ncol = 2
    else:
        handles = [
            Line2D([0], [0], color=DARK_GREEN, lw=3.0, label="Correctly predicted new spread"),
            Line2D([0], [0], color=LIGHT_GREEN, lw=3.0, label="Correctly kept existing spread"),
            Line2D([0], [0], color=YELLOW, lw=3.0, label="Missed existing spread (predicted gone)"),
            Line2D([0], [0], color=ORANGE, lw=3.0, label="Missed new spread (predicted absence)"),
            Line2D([0], [0], color=FP_RED, lw=3.0, label="Predicted unrecorded spread"),
        ]
        ncol = 2
    # Legend below the map (and below the metrics annotation), centred. Few columns
    # (stacks taller) so it never grows wider than the map — the circle keeps the
    # full figure width.
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.10),
              fontsize=LEGEND_FONTSIZE, framealpha=0.92, ncol=ncol, borderaxespad=0.0)


def _recall(mask_true, mask_hit) -> float:
    n = int(mask_true.sum())
    return float(int(mask_hit.sum()) / n) if n else float("nan")


def outcome_annotation(pl, tg, cur) -> str:
    """One-line new-edge summary: recall / precision / F1 over first-time cells.

    Accuracy is deliberately omitted: measured over the not-currently-present
    grid it is dominated by true negatives and stays ~100% regardless of skill
    (exactly 100% when there are no new edges), so it is uninformative. Delegates
    to `new_edge_pr_annotation` so the highlighted-variant and snapshot views share
    one definition.
    """
    return new_edge_pr_annotation(pl, tg, cur)


def new_edge_pr_annotation(pl, tg, cur) -> str:
    """New-edge recall / precision / F1 over first-time (~current) cells."""
    sel = ~cur
    tp = int((pl & tg & sel).sum())
    fp = int((pl & ~tg & sel).sum())
    fn = int((~pl & tg & sel).sum())
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")

    def _pct(x):
        return f"{x:.1%}" if np.isfinite(x) else "n/a"

    return (f"New-edge recall: {_pct(rec)}    New-edge precision: {_pct(prec)}    "
            f"New-edge F1: {_pct(f1)}")


def _render(item, model: str, only_new: bool, shapefiles, map_bounds,
            fixed_bounds, out_dir: Path) -> Path:
    region_codes = item["region_codes"]
    region_types = item["region_types"]
    variant_ids = item["variant_ids"]
    pl, tg, cur = item["pred_label"], item["target"], item["current_exists"]
    horizon = item["horizon"]

    centroids = build_centroid_cache(region_codes, region_types, shapefiles)
    positions = compute_variant_positions(variant_ids, map_bounds)
    colours = compute_variant_colors(variant_ids)

    new = tg & ~cur
    new_recall = _recall(new, new & pl)
    if only_new:
        edges = _only_new_edges(pl, tg, cur, variant_ids)
        annot = new_edge_pr_annotation(pl, tg, cur)
        suffix = "_only_new"
        sub = " — new spread only"
    else:
        edges = _full_edges(pl, tg, cur, variant_ids)
        old_recall = _recall(tg & cur, tg & cur & pl)
        parts = []
        parts.append(f"New-edge recall: {new_recall:.1%}" if np.isfinite(new_recall)
                     else "New-edge recall: n/a")
        parts.append(f"Existing-edge recall: {old_recall:.1%}" if np.isfinite(old_recall)
                     else "Existing-edge recall: n/a")
        annot = "    ".join(parts)
        suffix = ""
        sub = ""

    fig, ax = plt.subplots(figsize=(12, 11))
    plot_regions(ax, region_codes, region_types, shapefiles, centroids)
    draw_region_variant_edges(ax, centroids, positions, edges, alpha=EDGE_ALPHA)
    plot_variants(ax, variant_ids, positions, colours, variant_ids)

    xmin, xmax, ymin, ymax = fixed_bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_axis_off()
    ax.set_aspect("equal")

    date_str = item["target_date"].strftime("%Y-%m-%d")
    # Annotation sits *below* the map (outside the axes) so it never overlaps the
    # graph; the legend goes below it.
    ax.text(0.5, -0.03, annot, transform=ax.transAxes, ha="center", va="top",
            fontsize=ANNOT_FONTSIZE, fontweight="bold",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor=COLORS.SUMMARY_EDGE))
    _legend(ax, only_new)

    plt.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.06)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{date_str}{suffix}.png"
    save_snapshot(fig, out_path, dpi=SNAPSHOT_DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_model(model: str, *, horizon: int = 0, run_idx: int = 0) -> list[Path]:
    """Render snapshot PNGs for one model at one horizon (single run)."""
    phases = load_main_phases()
    shapefiles = load_shapefiles()
    map_bounds = get_map_bounds(shapefiles)
    fixed_bounds = compute_fixed_plot_bounds(map_bounds)
    base = VARIANT_IMAGES_PATH / "snapshot_maps" / model / f"h{horizon}"

    paths: list[Path] = []
    n = 0
    for item in iter_fold_predictions(model_key=model, horizon=horizon, run_idx=run_idx):
        phase = _phase_of(item["target_date"], phases)
        if phase is None:                       # outside the defined phases
            continue
        out_dir = base / _slug(phase)
        for only_new in (False, True):
            paths.append(_render(item, model, only_new, shapefiles, map_bounds,
                                 fixed_bounds, out_dir))
        n += 1
    logger.info("%s h%d: rendered %d target dates (%d files)", model, horizon, n, len(paths))
    return paths


def main(*, horizons=VARIANT_HORIZONS, run_idx: int = 0,
         models: list[str] | None = None) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_style()
    # GNN models only — the persistence baseline ("Last") never predicts new spread.
    candidates = models or list(GNN_MODELS)
    paths: list[Path] = []
    for model in candidates:
        for horizon in horizons:
            paths += render_model(model, horizon=horizon, run_idx=run_idx)
    logger.info("Done: %d snapshot PNGs", len(paths))
    return paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--horizon", type=int, action="append",
                        help="Restrict to these horizons (repeatable).")
    parser.add_argument("--run", type=int, default=0)
    parser.add_argument("--median", action="store_true",
                        help="Median the binary predictions across all runs (per-cell "
                             "majority vote) instead of using a single --run.")
    parser.add_argument("--model", action="append", help="Restrict to these models.")
    args = parser.parse_args()
    main(horizons=args.horizon if args.horizon else VARIANT_HORIZONS,
         run_idx=None if args.median else args.run, models=args.model)
