#!/usr/bin/env python3
"""
Script to run the graph visualiser on weekly graphs.

Usage:
    # Visualize a single graph
    python run_graph_visualiser.py --date 2022-01-16
    
    # Visualize all weekly graphs
    python run_graph_visualiser.py --all
    
    # With options
    python run_graph_visualiser.py --all --scale-edges --min-edges 5 --fixed-positions --scale-dots
"""

import argparse
import torch
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from config import WEEKLY_GRAPHS_PATH, NODE_TYPE_VARIANT
from visualisations_and_calculations.graph_visualiser.graph_visualiser import (
    visualize_graph,
    visualize_all_weekly_graphs,
    create_gif_from_folder,
    _load_shapefiles,
    _compute_variant_colors,
    _collect_all_variants,
    _compute_variant_positions_fixed_dynamic,
    _get_map_bounds,
    _compute_fixed_plot_bounds,
    VisualizationOptions,
    GRAPH_VIS_OUTPUT_PATH,
)


def visualize_single_graph(date: str, output_dir: Path = None, options: VisualizationOptions = None):
    """
    Visualize a single weekly graph by date.
    
    Args:
        date: Date string in YYYY-MM-DD format
        output_dir: Optional output directory
        options: Visualization options
    """
    if options is None:
        options = VisualizationOptions()

    if output_dir is None:
        folder_suffix = options.get_folder_suffix()
        output_dir = GRAPH_VIS_OUTPUT_PATH.parent / f"graph_visualisations_{folder_suffix}"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graph_path = WEEKLY_GRAPHS_PATH / f"graph_{date}.pt"
    if not graph_path.exists():
        print(f"Error: Graph file not found: {graph_path}")
        print(f"\nAvailable graphs:")
        for f in sorted(WEEKLY_GRAPHS_PATH.glob("graph_*.pt"))[:10]:
            print(f"  {f.stem.replace('graph_', '')}")
        print("  ...")
        return
    
    print(f"Loading graph from {graph_path}...")
    graph = torch.load(graph_path, weights_only=False)
    
    print(f"  Date: {graph.date}")
    print(f"  Region nodes: {len(graph['region'].region_codes)}")
    print(f"  Variant nodes: {len(graph[NODE_TYPE_VARIANT].variant_ids)}")

    print("Loading shapefiles...")
    shapefiles = _load_shapefiles()

    map_bounds = _get_map_bounds(shapefiles)
    fixed_bounds = _compute_fixed_plot_bounds(map_bounds)

    # Colours must be consistent across all graphs, so scan them all first
    print("Collecting variants from all graphs for consistent colors...")
    all_variant_ids = _collect_all_variants(WEEKLY_GRAPHS_PATH)
    print(f"  Found {len(all_variant_ids)} unique variants across all graphs")

    variant_colors = _compute_variant_colors(all_variant_ids)

    # Per-date positions with slot reuse
    variant_positions = None
    if options.fixed_variant_positions:
        print("Computing dynamic slot positions...")
        positions_per_date = _compute_variant_positions_fixed_dynamic(
            WEEKLY_GRAPHS_PATH, map_bounds
        )
        variant_positions = positions_per_date.get(date, {})

    output_path = output_dir / f"graph_{date}.png"
    print(f"Saving visualization to {output_path}...")
    
    visualize_graph(
        graph=graph,
        variant_colors=variant_colors,
        shapefiles=shapefiles,
        output_path=output_path,
        options=options,
        variant_positions=variant_positions,
        fixed_bounds=fixed_bounds
    )
    
    print(f"Done! Visualization saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize weekly COVID-19 variant graphs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic visualization
  python run_graph_visualiser.py --date 2022-01-16
  
  # All graphs with edge width scaled by proportion
  python run_graph_visualiser.py --all --scale-edges
  
  # Only show variants with at least 5 edges
  python run_graph_visualiser.py --all --min-edges 5
  
  # Fixed positions (staggered by first appearance)
  python run_graph_visualiser.py --all --fixed-positions
  
  # Scale dot size by proportion
  python run_graph_visualiser.py --all --scale-dots
  
  # All options combined
  python run_graph_visualiser.py --all --scale-edges --min-edges 3 --fixed-positions --scale-dots
  
  # Create GIF only from existing images (uses options to infer folder)
  python run_graph_visualiser.py --gif-only --scale-edges --min-edges 3 --fixed-positions --scale-dots
"""
    )
    parser.add_argument(
        "--date",
        type=str,
        help="Date of the graph to visualize (YYYY-MM-DD format, must be a Sunday)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Visualize all weekly graphs"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for visualizations"
    )
    
    # Visualization options
    parser.add_argument(
        "--scale-edges",
        action="store_true",
        help="Scale edge line thickness by proportion"
    )
    parser.add_argument(
        "--proportion-col",
        type=str,
        default="proportion",
        help="Name of the proportion column for scaling (default: 'proportion')"
    )
    parser.add_argument(
        "--min-edges",
        type=int,
        default=0,
        help="Minimum number of edges for a variant to be displayed (default: 0)"
    )
    parser.add_argument(
        "--fixed-positions",
        action="store_true",
        help="Use fixed variant positions across plots (staggered by first appearance)"
    )
    parser.add_argument(
        "--scale-dots",
        action="store_true",
        help="Scale variant dot size by proportion"
    )
    parser.add_argument(
        "--no-gif",
        action="store_true",
        help="Skip GIF creation"
    )
    parser.add_argument(
        "--gif-duration",
        type=int,
        default=500,
        help="Duration of each GIF frame in milliseconds (default: 500)"
    )
    parser.add_argument(
        "--gif-only",
        action="store_true",
        help="Create GIF only from existing images (folder inferred from other options)"
    )
    
    args = parser.parse_args()

    # Build options first (folder name is inferred from them)
    options = VisualizationOptions(
        scale_edge_width_by_proportion=args.scale_edges,
        proportion_column=args.proportion_col,
        min_variant_edges=args.min_edges,
        fixed_variant_positions=args.fixed_positions,
        scale_dot_size_by_proportion=args.scale_dots,
        create_gif=not args.no_gif,
        gif_frame_duration_ms=args.gif_duration
    )

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        folder_suffix = options.get_folder_suffix()
        output_dir = GRAPH_VIS_OUTPUT_PATH.parent / f"graph_visualisations_{folder_suffix}"

    if args.gif_only:
        print(f"Creating GIF from existing images in {output_dir}...")
        if not output_dir.exists():
            print(f"Error: Directory does not exist: {output_dir}")
            print("Make sure to run with the same options used to generate the plots.")
            return
        gif_path = create_gif_from_folder(
            input_dir=output_dir,
            duration_ms=args.gif_duration,
            verbose=True
        )
        print(f"Done! GIF saved to {gif_path}")
        return

    if args.all:
        visualize_all_weekly_graphs(output_dir=output_dir, options=options, verbose=True)
    elif args.date:
        visualize_single_graph(args.date, output_dir=output_dir, options=options)
    else:
        print("No arguments provided. Visualizing sample graph (2022-01-16)...")
        print("Use --date YYYY-MM-DD to visualize a specific graph")
        print("Use --all to visualize all weekly graphs")
        print("Use --help to see all options\n")
        visualize_single_graph("2022-01-16", options=options)


if __name__ == "__main__":
    main()
