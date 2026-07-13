"""Two-panel prediction snapshots: current state vs predicted state ahead.

Left panel  : the graph as it *currently* is at the source date (existing
              region<->variant spread, coloured by variant).
Right panel : the model's prediction for `horizon`+1 weeks later, using the same
              five-colour outcome scheme as ``snapshot_maps`` (correct/missed/new/
              dropped/false spread).

A `highlight` set draws only the named variants and their edges — every other
variant and edge is hidden — to follow specific lineages through the two panels.

Outputs (GNN models only, per horizon):
  snapshot_maps_with_current/{model}/h{H}/{phase}/{date}.png
  snapshot_maps_with_current_highlight_BA.1.1_BA.2/{model}/h{H}/{phase}/{date}.png
      (only BA.1.1 + BA.2 coloured; phases 6 & 7 only)
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from visualisations.graph_visualiser.graph_visualiser import (
    build_centroid_cache,
    compute_fixed_plot_bounds,
    compute_variant_colors,
    compute_variant_positions,
    get_map_bounds,
    load_shapefiles,
    plot_regions,
    plot_variants,
)

from visualisations_and_calculations.common.style import COLORS, FONT, apply_style

from ..config import VARIANT_HORIZONS, VARIANT_IMAGES_PATH
from .loader import iter_fold_predictions
from .shared import GNN_MODELS, MODEL_DISPLAY, load_main_phases
from .snapshot_maps import (
    ANNOT_FONTSIZE,
    EDGE_ALPHA,
    EDGE_WIDTH,
    HIGHLIGHT_LABEL_FONTSIZE,
    LEGEND_FONTSIZE,
    LEGEND_TITLE_FONTSIZE,
    SNAPSHOT_DPI,
    _full_edges,
    _legend,
    _only_new_edges,
    _phase_of,
    _slug,
    outcome_annotation,
    save_snapshot,
)

logger = logging.getLogger(__name__)

# When highlighting, only the named lineages and their edges are drawn; every
# other variant and edge is hidden. DOT_FADE is a stable fallback dot colour.
DOT_FADE = COLORS.DOT_FADE

# Fixed colour per highlighted lineage, so each keeps the same colour across
# every plot (edges + dots). Variants not listed fall back to a stable palette.
HIGHLIGHT_COLOURS = {
    "BA.1.1": COLORS.BLUE,
    "BA.2": COLORS.PURPLE,
    "BA.2.9": COLORS.GREEN,
}
_HIGHLIGHT_FALLBACK = [COLORS.AMBER, COLORS.SKY_BLUE, COLORS.RED, COLORS.YELLOW]


def _highlight_colour(vid: str) -> str:
    """Stable colour for a highlighted lineage (same across all plots)."""
    if vid in HIGHLIGHT_COLOURS:
        return HIGHLIGHT_COLOURS[vid]
    return _HIGHLIGHT_FALLBACK[sum(map(ord, vid)) % len(_HIGHLIGHT_FALLBACK)]


def _current_edges(cur, variant_ids, colours):
    """Existing region->variant edges, coloured by variant."""
    return [(int(r), variant_ids[int(v)], colours.get(variant_ids[int(v)], COLORS.LIGHT_GRAY), EDGE_WIDTH)
            for r, v in zip(*np.where(cur))]


def _keep_highlighted(edges, highlight, recolour: bool):
    """Keep only the highlighted variants' edges; drop every other edge.

    Kept edges are recoloured to their fixed per-lineage colour when `recolour`
    (the current-spread panel), or keep their incoming colour when not (the
    predicted panel, which stays on the outcome colour scheme). With no highlight
    set, every edge is kept unchanged.
    """
    if not highlight:
        return edges
    return [(r, vid, _highlight_colour(vid) if recolour else colour, w)
            for r, vid, colour, w in edges if vid in highlight]


def _draw_edges_fast(ax, centroids, positions, edges, alpha) -> None:
    """Draw all edges in one LineCollection (far faster than per-edge plot)."""
    segs, cols, widths = [], [], []
    for r, vid, colour, w in edges:
        if r not in centroids or vid not in positions:
            continue
        segs.append((centroids[r], positions[vid]))
        cols.append(colour)
        widths.append(w)
    if segs:
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=widths,
                                         alpha=alpha, zorder=3))


def _dot_colours(variant_ids, base, highlight):
    """Variant dot colours: fixed colour for highlighted lineages, grey rest."""
    if not highlight:
        return base
    return {v: (_highlight_colour(v) if v in highlight else DOT_FADE) for v in variant_ids}


def _draw_panel(ax, item, edges, highlight, shapefiles, centroids, positions,
                fixed_bounds, base_colours, title, *, recolour: bool = False) -> None:
    plot_regions(ax, item["region_codes"], item["region_types"], shapefiles, centroids)
    kept = _keep_highlighted(edges, highlight, recolour)
    _draw_edges_fast(ax, centroids, positions, kept, EDGE_ALPHA)
    shown = sorted(highlight) if highlight else item["variant_ids"]
    plot_variants(ax, item["variant_ids"], positions,
                  _dot_colours(item["variant_ids"], base_colours, highlight), shown,
                  emphasize=highlight, emphasize_fontsize=HIGHLIGHT_LABEL_FONTSIZE)
    xmin, xmax, ymin, ymax = fixed_bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_axis_off()
    ax.set_aspect("equal")
    # No panel title (caption in LaTeX).


def _render_pair(item, model, highlight, shapefiles, map_bounds, fixed_bounds,
                 out_dir: Path, *, only_new: bool = False) -> Path:
    variant_ids = item["variant_ids"]
    pl, tg, cur = item["pred_label"], item["target"], item["current_exists"]
    h = item["horizon"]
    centroids = build_centroid_cache(item["region_codes"], item["region_types"], shapefiles)
    positions = compute_variant_positions(variant_ids, map_bounds)
    base_colours = compute_variant_colors(variant_ids)

    src = item["source_date"].strftime("%Y-%m-%d")
    tgt = item["target_date"].strftime("%Y-%m-%d")

    # Right panel: either the full outcome view or only the genuinely new edges.
    if only_new:
        right_edges = _only_new_edges(pl, tg, cur, variant_ids)
        right_title = f"New spread only — {tgt}  (h{h}, {h + 1}wk ahead)"
    else:
        right_edges = _full_edges(pl, tg, cur, variant_ids)
        right_title = f"Predicted + actual — {tgt}  (h{h}, {h + 1}wk ahead)"

    fig, (ax_cur, ax_pred) = plt.subplots(1, 2, figsize=(22, 11))
    # Left: current spread coloured by lineage (fixed colours when highlighting).
    _draw_panel(ax_cur, item, _current_edges(cur, variant_ids, base_colours), highlight,
                shapefiles, centroids, positions, fixed_bounds, base_colours,
                f"Current spread — {src}", recolour=True)
    # Right: predicted spread keeps the outcome colour scheme.
    _draw_panel(ax_pred, item, right_edges, highlight,
                shapefiles, centroids, positions, fixed_bounds, base_colours, right_title)
    if highlight:
        # Left legend (below the panel) maps each highlighted lineage to its colour.
        handles = [Line2D([0], [0], color=_highlight_colour(v), lw=3.0, label=v)
                   for v in sorted(highlight)]
        ax_cur.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.10),
                      fontsize=LEGEND_FONTSIZE, framealpha=0.92, ncol=max(1, len(handles)),
                      title="Highlighted lineages", title_fontsize=LEGEND_TITLE_FONTSIZE,
                      borderaxespad=0.0)
    _legend(ax_pred, only_new=only_new)   # outcome legend below the predicted panel

    # When highlighting lineage(s), report the recall/accuracy/F1 for those
    # variant column(s) only; otherwise the overall grid.
    cols = [variant_ids.index(v) for v in highlight if v in variant_ids] if highlight else []
    if cols:
        annot = outcome_annotation(pl[:, cols], tg[:, cols], cur[:, cols])
    else:
        annot = outcome_annotation(pl, tg, cur)
    # Annotation sits below the predicted panel (outside the axes) so it never
    # overlaps the graph; the outcome legend goes below it.
    ax_pred.text(0.5, -0.03, annot,
                 transform=ax_pred.transAxes, ha="center", va="top",
                 fontsize=ANNOT_FONTSIZE, fontweight="bold",
                 bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor=COLORS.SUMMARY_EDGE))

    # No figure title (caption in LaTeX); leave room below the panels for the legends.
    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.08, wspace=0.04)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{tgt}.png"
    save_snapshot(fig, out_path, dpi=SNAPSHOT_DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_model(model: str, *, horizon: int, run_idx: int, folder: str,
                 highlight=None, phases_keep=None, only_new: bool = False,
                 appears: str | None = None) -> list[Path]:
    phases = load_main_phases()
    shapefiles = load_shapefiles()
    map_bounds = get_map_bounds(shapefiles)
    fixed_bounds = compute_fixed_plot_bounds(map_bounds)
    base = VARIANT_IMAGES_PATH / folder / model / f"h{horizon}"

    # When highlighting one lineage, only render dates where it actually appears.
    from .snapshot_maps_per_variant import _appears

    paths: list[Path] = []
    for item in iter_fold_predictions(model_key=model, horizon=horizon, run_idx=run_idx):
        phase = _phase_of(item["target_date"], phases)
        if phase is None or (phases_keep and phase not in phases_keep):
            continue
        if appears is not None and not _appears(item, appears):
            continue
        paths.append(_render_pair(item, model, highlight, shapefiles, map_bounds,
                                  fixed_bounds, base / _slug(phase), only_new=only_new))
    logger.info("%s h%d [%s]: %d pairs", model, horizon, folder, len(paths))
    return paths


# Each view = (folder, kwargs for render_model).
VIEWS: dict[str, dict] = {
    # Full outcome view, every variant coloured, all phases.
    "full": {"folder": "snapshot_maps_with_current"},
    # Only BA.1.1 + BA.2 + BA.2.9 coloured (fixed colours), phases 4-7.
    "highlight": {"folder": "snapshot_maps_with_current_highlight_BA.1.1_BA.2_BA.2.9",
                  "highlight": {"BA.1.1", "BA.2", "BA.2.9"},
                  "phases_keep": {"Phase 4", "Phase 5", "Phase 6", "Phase 7"}},
    # Right panel shows only the genuinely new edges (predicted vs missed).
    "new_edges": {"folder": "snapshot_maps_with_current_new_edges", "only_new": True},
}


def _render_selected(selected, models, horizons, run_idx) -> list[Path]:
    """Render one highlighted current-vs-prediction set per (vid, rank) selection."""
    paths: list[Path] = []
    for model in models:
        for h in horizons:
            for vid, rank in selected:
                paths += render_model(
                    model, horizon=h, run_idx=run_idx,
                    folder=f"snapshot_maps_with_current_highlight/rank{rank:03d}_{vid}",
                    highlight={vid}, appears=vid)
    return paths


def main(*, horizons=VARIANT_HORIZONS, run_idx: int = 0,
         models: list[str] | None = None, views: list[str] | None = None,
         per_variant_top: int = 0, per_variant_random: int = 0,
         exclude_top: int = 20, seed: int = 0) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_style()
    candidates = models or list(GNN_MODELS)
    paths: list[Path] = []

    # Per-variant highlighted current-vs-prediction pairs for the N largest
    # variants (one highlighted lineage each, dates where it appears, all horizons).
    if per_variant_top:
        from .snapshot_maps_per_variant import select_variants
        selected = select_variants(n_top=per_variant_top, n_total=per_variant_top)
        logger.info("Per-variant current-vs-prediction: %d largest variants", len(selected))
        paths += _render_selected(selected, candidates, horizons, run_idx)
        logger.info("Done: %d highlighted two-panel PNGs", len(paths))
        return paths

    # Same output layout, but for `per_variant_random` variants drawn at random
    # from *outside* the top `exclude_top` (each keeps its true global rank).
    if per_variant_random:
        from .snapshot_maps_per_variant import select_variants
        selected = select_variants(
            seed=seed, n_top=exclude_top,
            n_total=exclude_top + per_variant_random,
        )[exclude_top:]
        logger.info("Per-variant current-vs-prediction: %d random variants outside top %d",
                    len(selected), exclude_top)
        paths += _render_selected(selected, candidates, horizons, run_idx)
        logger.info("Done: %d highlighted two-panel PNGs", len(paths))
        return paths

    chosen = views or list(VIEWS)
    for model in candidates:
        for h in horizons:
            for view in chosen:
                paths += render_model(model, horizon=h, run_idx=run_idx, **VIEWS[view])
    logger.info("Done: %d two-panel PNGs", len(paths))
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
                             "majority vote) instead of a single --run.")
    parser.add_argument("--model", action="append", help="Restrict to these models.")
    parser.add_argument("--view", action="append", choices=list(VIEWS),
                        help="Restrict to these views (repeatable).")
    parser.add_argument("--per-variant-top", type=int, default=0,
                        help="Instead of the fixed views, render current-vs-prediction "
                             "pairs highlighting each of the N largest variants.")
    parser.add_argument("--per-variant-random", type=int, default=0,
                        help="Render current-vs-prediction pairs highlighting N random "
                             "variants drawn from outside the top --exclude-top.")
    parser.add_argument("--exclude-top", type=int, default=20,
                        help="Top-N variants excluded from the --per-variant-random draw.")
    parser.add_argument("--seed", type=int, default=0,
                        help="RNG seed for the --per-variant-random draw.")
    args = parser.parse_args()
    main(horizons=args.horizon if args.horizon else VARIANT_HORIZONS,
         run_idx=None if args.median else args.run, models=args.model, views=args.view,
         per_variant_top=args.per_variant_top,
         per_variant_random=args.per_variant_random,
         exclude_top=args.exclude_top, seed=args.seed)
