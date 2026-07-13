"""Per-variant two-panel snapshots: one highlighted variant per folder.

For 30 selected variants — the 10 largest by total spread plus 20 random others —
render the current-vs-predicted two-panel view (same as snapshot_maps_with_current)
highlighting just that one variant, for every horizon and every date where the
variant actually appears. Not split by phase; the phase is in each filename.

Each variant's global rank (by total spread, 1 = largest) is in its folder name
and every title. To keep this tractable across thousands of frames, the Germany
base map is drawn once per (variant, horizon) and reused across dates.

Output:
  snapshot_maps_per_variant/rank{NNN}_{variant}/h{H}/{phase}_{date}.png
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
    get_map_bounds,
    load_shapefiles,
    plot_regions,
)

from visualisations_and_calculations.common.style import COLORS, FONT, apply_style

from ..config import VARIANT_HORIZONS, VARIANT_IMAGES_PATH
from . import graph_stats
from .loader import iter_fold_predictions
from .shared import GNN_MODELS, MODEL_DISPLAY, load_main_phases
from .snapshot_maps import (
    EDGE_ALPHA, SNAPSHOT_DPI, _full_edges, _legend, _phase_of, _slug, outcome_annotation,
    save_snapshot,
)
from .snapshot_maps_with_current import (
    _current_edges,
    _dot_colours,
    _draw_edges_fast,
    _highlight_colour,
    _keep_highlighted,
)

logger = logging.getLogger(__name__)

SEED = 0
N_TOP = 10
N_TOTAL = 30
FOLDER = "snapshot_maps_per_variant"


def select_variants(seed: int = SEED, n_top: int = N_TOP,
                    n_total: int = N_TOTAL) -> list[tuple[str, int]]:
    """The n_top largest variants + random others, each with its global rank."""
    totals = graph_stats.variant_edge_totals()
    ranked = sorted(totals, key=lambda v: (-totals[v], v))     # rank 1 = largest
    rank_of = {v: i + 1 for i, v in enumerate(ranked)}
    top, rest = ranked[:n_top], ranked[n_top:]
    k = min(n_total - len(top), len(rest))
    extra = [str(v) for v in np.random.default_rng(seed).choice(rest, size=k, replace=False)] \
        if k > 0 else []
    return [(v, rank_of[v]) for v in top + extra]


def _appears(item, vid: str) -> bool:
    """True if the variant has at least one current or future edge at this date."""
    vids = item["variant_ids"]
    if vid not in vids:
        return False
    j = vids.index(vid)
    return bool(item["current_exists"][:, j].any() or item["target"][:, j].any())


def _draw_dots(ax, vids, positions, colours, label: str) -> None:
    """One scatter for every variant dot; only the highlighted lineage is labelled."""
    xs, ys, cs = [], [], []
    for v in vids:
        if v in positions:
            x, y = positions[v]
            xs.append(x); ys.append(y); cs.append(colours.get(v, COLORS.LIGHT_GRAY))
    if xs:
        ax.scatter(xs, ys, s=40, c=cs, zorder=10, edgecolors="white", linewidths=0.5)
    if label in positions:
        x, y = positions[label]
        ax.annotate(label, (x, y), fontsize=FONT.ANNOT_NORMAL, fontweight="bold",
                    ha="center", va="bottom", xytext=(0, 5), textcoords="offset points",
                    zorder=11)


def _draw_frame(axc, axp, item, vid, centroids, map_bounds) -> None:
    """Draw the dynamic edges + dots for one date onto the reused axes."""
    vids = item["variant_ids"]
    pl, tg, cur = item["pred_label"], item["target"], item["current_exists"]
    positions = compute_variant_positions(vids, map_bounds)
    dots = _dot_colours(vids, compute_variant_colors(vids), {vid})

    # Left: current spread in the lineage's fixed colour (only this lineage shown).
    kept = _keep_highlighted(_current_edges(cur, vids, {}), {vid}, True)
    _draw_edges_fast(axc, centroids, positions, kept, EDGE_ALPHA)
    _draw_dots(axc, [vid], positions, dots, vid)

    # Right: predicted + actual spread in the outcome colours (only this lineage).
    kept = _keep_highlighted(_full_edges(pl, tg, cur, vids), {vid}, False)
    _draw_edges_fast(axp, centroids, positions, kept, EDGE_ALPHA)
    _draw_dots(axp, [vid], positions, dots, vid)


def _clear(ax, base_n: int) -> None:
    """Remove the per-date artists, keeping the static base map."""
    while len(ax.collections) > base_n:
        ax.collections[-1].remove()
    for t in list(ax.texts):
        t.remove()
    if ax.get_legend():
        ax.get_legend().remove()


def render_variant(model, vid, rank, n_variants, *, run_idx, horizons,
                   shapefiles, map_bounds, fixed_bounds, phases) -> list[Path]:
    out: list[Path] = []
    for h in horizons:
        items = [it for it in iter_fold_predictions(model_key=model, horizon=h, run_idx=run_idx)
                 if _appears(it, vid)]
        if not items:
            continue
        rc, rt = items[0]["region_codes"], items[0]["region_types"]
        centroids = build_centroid_cache(rc, rt, shapefiles)

        fig, (axc, axp) = plt.subplots(1, 2, figsize=(22, 11))
        xmin, xmax, ymin, ymax = fixed_bounds
        for ax in (axc, axp):                       # static base map, drawn once
            plot_regions(ax, rc, rt, shapefiles, centroids)
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            ax.set_axis_off()
            ax.set_aspect("equal")
        base = (len(axc.collections), len(axp.collections))
        # No figure suptitle (caption in LaTeX); panel titles identify current vs predicted.
        fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.03, wspace=0.04)

        out_dir = VARIANT_IMAGES_PATH / FOLDER / f"rank{rank:03d}_{vid}" / f"h{h}"
        out_dir.mkdir(parents=True, exist_ok=True)

        for it in items:
            _draw_frame(axc, axp, it, vid, centroids, map_bounds)
            src = it["source_date"].strftime("%Y-%m-%d")
            tgt = it["target_date"].strftime("%Y-%m-%d")
            axc.set_title(f"Current spread — {src}", fontsize=FONT.TITLE_MEDIUM,
                          fontweight="bold", pad=8)
            axp.set_title(f"Predicted + actual — {tgt}  (h{h}, {h + 1}wk ahead)",
                          fontsize=FONT.TITLE_MEDIUM, fontweight="bold", pad=8)
            axc.legend(handles=[Line2D([0], [0], color=_highlight_colour(vid), lw=2.5, label=vid)],
                       loc="upper left", fontsize=FONT.LEGEND, framealpha=0.92,
                       title="Highlighted lineage")
            _legend(axp, only_new=False)
            # Metrics refer to THIS variant only: restrict to its column so the
            # recall/accuracy/F1 describe the highlighted lineage, not the grid.
            vj = it["variant_ids"].index(vid)
            axp.text(0.5, 0.012,
                     outcome_annotation(it["pred_label"][:, vj], it["target"][:, vj],
                                        it["current_exists"][:, vj]),
                     transform=axp.transAxes, ha="center", va="bottom",
                     fontsize=FONT.ANNOT_NORMAL, fontweight="bold",
                     bbox=dict(boxstyle="round", facecolor="white", alpha=0.85,
                               edgecolor=COLORS.SUMMARY_EDGE))
            phase = _phase_of(it["target_date"], phases) or "no_phase"

            path = out_dir / f"{_slug(phase)}_{tgt}.png"
            save_snapshot(fig, path, dpi=SNAPSHOT_DPI, facecolor="white")
            out.append(path)
            _clear(axc, base[0])
            _clear(axp, base[1])
        plt.close(fig)
    return out


def main(*, run_idx: int = 0, horizons=VARIANT_HORIZONS, models: list[str] | None = None,
         seed: int = SEED, n_top: int = N_TOP, n_total: int = N_TOTAL) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_style()
    shapefiles = load_shapefiles()
    map_bounds = get_map_bounds(shapefiles)
    fixed_bounds = compute_fixed_plot_bounds(map_bounds)
    phases = load_main_phases()
    n_variants = len(graph_stats.variant_edge_totals())
    # n_top largest by spread + (n_total - n_top) random others; n_top == n_total
    # gives the n_top largest variants only (no random extras).
    selected = select_variants(seed=seed, n_top=n_top, n_total=n_total)
    logger.info("Selected %d variants (ranks: %s)", len(selected),
                ", ".join(f"{v}#{r}" for v, r in selected))

    paths: list[Path] = []
    for model in (models or list(GNN_MODELS)):
        for vid, rank in selected:
            p = render_variant(model, vid, rank, n_variants, run_idx=run_idx,
                               horizons=horizons, shapefiles=shapefiles,
                               map_bounds=map_bounds, fixed_bounds=fixed_bounds, phases=phases)
            logger.info("%s %s (rank %d): %d plots", model, vid, rank, len(p))
            paths += p
    logger.info("Done: %d per-variant PNGs", len(paths))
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
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-top", type=int, default=N_TOP,
                        help="Number of largest-by-spread variants to always include.")
    parser.add_argument("--n", type=int, default=N_TOTAL,
                        help="Total variants (n-top largest + random others; "
                             "set --n == --n-top for the largest only).")
    args = parser.parse_args()
    main(run_idx=None if args.median else args.run,
         horizons=args.horizon if args.horizon else VARIANT_HORIZONS,
         models=args.model, seed=args.seed, n_top=args.n_top, n_total=args.n)
