"""
Single weekly graph snapshot plotted on a Germany map.

Renders one heterogeneous graph with region centroids, neighbourhood edges,
variant nodes arranged on a circle around the map, and variant-region edges
coloured per variant.

Output: graph_snapshot_<date>.pdf
"""

import argparse
import sys
from pathlib import Path

import torch
import matplotlib.pyplot as plt

project_root = Path(__file__).parent.parent.parent  # graph_forecasting/
sys.path.insert(0, str(project_root))

from config import (
    IMAGES_BASE_PATH,
    GRAPHS_OUTPUT_PATH,
    WEEKLY_GRAPHS_PATH,
    NODE_TYPE_REGION,
    NODE_TYPE_VARIANT,
)
from visualisations_and_calculations.common.style import (
    COLORS, FONT, GRID_ALPHA, apply_style, save_figure,
)

apply_style()

import visualisations.graph_visualiser.graph_visualiser as gv
from visualisations.graph_visualiser.graph_visualiser import (
    _load_shapefiles,
    _build_centroid_cache,
    _compute_variant_positions_dynamic,
    _compute_variant_colors,
    _collect_all_variants,
    _get_map_bounds,
    _compute_fixed_plot_bounds,
    _plot_regions,
    _plot_neighbourhood_edges,
    _plot_variants,
    _plot_variant_region_edges,
)

gv.VARIANT_REGION_EDGE_WIDTH_MIN = 0.35
gv.VARIANT_REGION_EDGE_WIDTH_MAX = 0.35
gv.NEIGHBOURHOOD_EDGE_WIDTH = 0.4
gv.NEIGHBOURHOOD_EDGE_ALPHA = 0.55
# draw_region_variant_edges binds its alpha default at import time, so patch the
# bound default rather than the module constant.
gv.draw_region_variant_edges.__defaults__ = (0.75,)
# Larger variant labels for the standalone thesis snapshot (default is 7).
gv.VARIANT_LABEL_FONTSIZE = 14

IMAGES_PATH = IMAGES_BASE_PATH / "graph_snapshots"

DEFAULT_DATE = "2021-01-31"

# (graphs dir, output-filename suffix) per dataset. The filtered set keeps the
# plain name the thesis references; the unfiltered set gets a "_no_filter" suffix.
DATASETS = {
    "filtered": (WEEKLY_GRAPHS_PATH, ""),
    "unfiltered": (GRAPHS_OUTPUT_PATH / "weekly_no_filter", "_no_filter"),
}


def plot_single_graph(
    date: str = DEFAULT_DATE,
    graphs_path: Path = WEEKLY_GRAPHS_PATH,
    output_filename: str | None = None,
    figsize: tuple = (14, 12),
    dpi: int = 300,
    show_plot: bool = False,
) -> Path:
    """
    Plot a single weekly graph and save as thesis-quality PDF.

    Args:
        date: ISO date string (YYYY-MM-DD, must be a Sunday matching a graph file).
        graphs_path: Directory of weekly graph .pt files to read.
        output_filename: Override the default output filename.
        figsize: Figure dimensions.
        dpi: Output resolution.
        show_plot: Whether to display the plot interactively.

    Returns:
        Path to the saved figure.
    """
    graph_path = graphs_path / f"graph_{date}.pt"
    if not graph_path.exists():
        available = sorted(f.stem.replace("graph_", "") for f in graphs_path.glob("graph_*.pt"))
        raise FileNotFoundError(
            f"No graph for {date}. Available dates (first 10): {available[:10]}"
        )

    print(f"Loading graph for {date} …")
    graph = torch.load(graph_path, weights_only=False)

    print("Loading shapefiles …")
    shapefiles = _load_shapefiles()
    map_bounds = _get_map_bounds(shapefiles)
    fixed_bounds = _compute_fixed_plot_bounds(map_bounds)

    print("Computing variant colours …")
    all_variant_ids = _collect_all_variants(graphs_path)
    variant_colors = _compute_variant_colors(all_variant_ids)

    region_codes = graph[NODE_TYPE_REGION].region_codes
    region_types = graph[NODE_TYPE_REGION].region_types
    centroids = _build_centroid_cache(region_codes, region_types, shapefiles)

    graph_variant_ids = list(graph[NODE_TYPE_VARIANT].variant_ids) if hasattr(graph[NODE_TYPE_VARIANT], "variant_ids") else []
    variant_positions = _compute_variant_positions_dynamic(graph_variant_ids, map_bounds)

    fig, ax = plt.subplots(figsize=figsize)

    _plot_regions(ax, region_codes, region_types, shapefiles, centroids)
    _plot_neighbourhood_edges(ax, graph, centroids)
    _plot_variant_region_edges(
        ax, graph, centroids, variant_positions, variant_colors, graph_variant_ids,
        scale_width_by_proportion=False,
    )
    # Fixed dot size for every variant (no proportion scaling).
    _plot_variants(
        ax, graph_variant_ids, variant_positions, variant_colors, graph_variant_ids,
    )

    xlim_min, xlim_max, ylim_min, ylim_max = fixed_bounds
    ax.set_xlim(xlim_min, xlim_max)
    ax.set_ylim(ylim_min, ylim_max)
    ax.set_axis_off()
    ax.set_aspect("equal")

    date_str = graph.date if hasattr(graph, "date") else date
    ax.set_title(f"Graph: {date_str}", fontsize=FONT.TITLE_LARGE, fontweight="bold", pad=10)

    fname = output_filename or f"graph_snapshot_{date}.pdf"
    output_path = save_figure(fig, IMAGES_PATH, fname, dpi, show_plot)

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render a single weekly graph snapshot for the thesis")
    parser.add_argument("--date", type=str, default=DEFAULT_DATE,
                        help=f"Graph date in YYYY-MM-DD format (default: {DEFAULT_DATE})")
    parser.add_argument("--dataset", choices=[*DATASETS, "both"], default="both",
                        help="Which dataset(s) to render (default: both)")
    parser.add_argument("--show", action="store_true", help="Show plot interactively")

    args = parser.parse_args()

    names = list(DATASETS) if args.dataset == "both" else [args.dataset]
    for name in names:
        graphs_path, suffix = DATASETS[name]
        print(f"\n=== {name} dataset ({graphs_path}) ===")
        plot_single_graph(date=args.date, graphs_path=graphs_path,
                          output_filename=f"graph_snapshot_{args.date}{suffix}.pdf",
                          show_plot=args.show)
