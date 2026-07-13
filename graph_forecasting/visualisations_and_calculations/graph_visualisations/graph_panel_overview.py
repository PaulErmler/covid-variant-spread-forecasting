"""
Six-panel overview of weekly graphs across pandemic phases.

Creates a 3x2 grid where each panel shows the heterogeneous graph for one
representative date:

  Row 1: Second Wave          | Alpha (Third Wave)
  Row 2: Summer Plateau 2021  | Delta (Fourth Wave)
  Row 3: Omicron BA.1/BA.2    | Omicron BA.5

Variant colours are globally consistent across all panels; variant circle
positions are computed per panel (each snapshot has different active variants).

Output: graph_panel_overview.pdf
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

IMAGES_PATH = IMAGES_BASE_PATH / "graph_panel"

# (graphs dir, output-filename suffix) per dataset. The filtered set keeps the
# plain name the thesis references; the unfiltered set gets a "_no_filter" suffix.
DATASETS = {
    "filtered": (WEEKLY_GRAPHS_PATH, ""),
    "unfiltered": (GRAPHS_OUTPUT_PATH / "weekly_no_filter", "_no_filter"),
}


DEFAULT_PANEL_DATES = [
    ("2021-01-31", "Start of 2nd Wave"),
    ("2021-04-04", "Start of 3rd Wave (VOC Alpha)"),
    ("2021-07-04", "Start of Summer Plateau 2021"),
    ("2021-10-17", "Start of 4th Wave (VOC Delta)"),
    ("2022-02-06", "Start of 5th Wave (VOCs Omicron BA.1 & BA.2)"),
    ("2022-08-07", "Start of 6th Wave (VOC Omicron BA.5)"),
]


def _render_graph_on_ax(
    ax: plt.Axes,
    graph,
    shapefiles,
    variant_colors,
    map_bounds,
    fixed_bounds,
    title: str,
) -> None:
    """Draw a single graph snapshot onto the given axes."""
    region_codes = graph[NODE_TYPE_REGION].region_codes
    region_types = graph[NODE_TYPE_REGION].region_types
    centroids = _build_centroid_cache(region_codes, region_types, shapefiles)

    graph_variant_ids = (
        list(graph[NODE_TYPE_VARIANT].variant_ids)
        if hasattr(graph[NODE_TYPE_VARIANT], "variant_ids")
        else []
    )
    variant_positions = _compute_variant_positions_dynamic(graph_variant_ids, map_bounds)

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
    ax.set_title(title, fontsize=FONT.TITLE_SMALL, fontweight="bold", pad=6)


def plot_graph_panel(
    panel_dates: list[tuple[str, str]] | None = None,
    graphs_path: Path = WEEKLY_GRAPHS_PATH,
    output_filename: str = "graph_panel_overview.pdf",
    figsize: tuple = (14, 21),
    dpi: int = 300,
    show_plot: bool = False,
) -> Path:
    """
    Create a 3x2 panel of graph snapshots across pandemic phases.

    Args:
        panel_dates: List of (date, label) tuples for the six panels.
        graphs_path: Directory of weekly graph .pt files to read.
        output_filename: Output filename.
        figsize: Figure dimensions.
        dpi: Output resolution.
        show_plot: Whether to display the plot interactively.

    Returns:
        Path to the saved figure.
    """
    if panel_dates is None:
        panel_dates = DEFAULT_PANEL_DATES

    if len(panel_dates) != 6:
        raise ValueError(f"Expected exactly 6 panel dates, got {len(panel_dates)}")

    print("Loading shapefiles …")
    shapefiles = _load_shapefiles()
    map_bounds = _get_map_bounds(shapefiles)
    fixed_bounds = _compute_fixed_plot_bounds(map_bounds)

    print("Computing globally consistent variant colours …")
    all_variant_ids = _collect_all_variants(graphs_path)
    variant_colors = _compute_variant_colors(all_variant_ids)

    fig, axes = plt.subplots(3, 2, figsize=figsize)

    for idx, (date, label) in enumerate(panel_dates):
        row, col = divmod(idx, 2)
        ax = axes[row, col]

        graph_path = graphs_path / f"graph_{date}.pt"
        if not graph_path.exists():
            ax.set_axis_off()
            ax.text(0.5, 0.5, f"Missing:\n{date}", transform=ax.transAxes,
                    ha="center", va="center", fontsize=FONT.TITLE_SMALL, color=COLORS.RED)
            continue

        print(f"  [{idx + 1}/6] Loading {date} ({label}) …")
        graph = torch.load(graph_path, weights_only=False)

        title = label
        _render_graph_on_ax(ax, graph, shapefiles, variant_colors, map_bounds, fixed_bounds, title)

    plt.tight_layout()

    return save_figure(fig, IMAGES_PATH, output_filename, dpi, show_plot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render a 3×2 panel of weekly graph snapshots for the thesis")
    parser.add_argument("--dates", type=str, nargs=6, metavar="YYYY-MM-DD",
                        help="Override the six panel dates (provide exactly 6)")
    parser.add_argument("--labels", type=str, nargs=6, metavar="LABEL",
                        help="Override the six panel labels (provide exactly 6, same order as --dates)")
    parser.add_argument("--dataset", choices=[*DATASETS, "both"], default="both",
                        help="Which dataset(s) to render (default: both)")
    parser.add_argument("--show", action="store_true", help="Show plot interactively")

    args = parser.parse_args()

    panel_dates = None
    if args.dates:
        labels = args.labels if args.labels else [d for d in args.dates]
        panel_dates = list(zip(args.dates, labels))

    names = list(DATASETS) if args.dataset == "both" else [args.dataset]
    for name in names:
        graphs_path, suffix = DATASETS[name]
        print(f"\n=== {name} dataset ({graphs_path}) ===")
        plot_graph_panel(panel_dates=panel_dates, graphs_path=graphs_path,
                         output_filename=f"graph_panel_overview{suffix}.pdf",
                         show_plot=args.show)
