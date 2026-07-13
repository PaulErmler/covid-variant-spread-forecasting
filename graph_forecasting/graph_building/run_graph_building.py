#!/usr/bin/env python3
"""
Script to build daily and weekly graphs from COVID-19 data.

This script:
1. Creates a RegionSelector with configured granularity
2. Builds daily graphs (all days) and weekly graphs (Sundays only)
3. Saves graphs to data/output/graphs/daily and data/output/graphs/weekly

Configuration:
- Edit the create_region_selector() function to change region selection
- Set output_daily and output_weekly flags below
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# Add parent directory to path to import config
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from graph_building.utilities.region_selector import RegionSelector
from graph_building.graph_builder import GraphBuilder
from config import (
    GRAPH_START_DATE, GRAPH_END_DATE, GRAPHS_OUTPUT_PATH, HOLDOUT_PHASE,
    VARIANT_EDGE_MIN_REGION_VARIANT_COUNT,
    VARIANT_EDGE_MIN_MAX_PROPORTION,
    VARIANT_EDGE_MIN_MAX_MOVING_COUNT,
)
from visualisations_and_calculations.map_visualiser import plot_region_selection


# CONFIGURATION - Edit these settings

def create_region_selector() -> RegionSelector:
    """
    Create a RegionSelector with the desired configuration.
    
    Edit this function to change the region selection strategy.
    
    Returns:
        Configured RegionSelector instance.
    """
    selector = RegionSelector()
    
    # ROR-level granularity for the four highest-sequencing states
    # (matches visualisations_and_calculations.state_groups.TOP_SEQ_STATES)
    print("Adding RORs for Bayern, Baden-Württemberg, NRW, and Rheinland-Pfalz...")
    selector.add_subregions("state", 9, "ror")  # Bayern
    selector.add_subregions("state", 8, "ror")  # Baden-Württemberg
    selector.add_subregions("state", 5, "ror")  # Nordrhein-Westfalen
    selector.add_subregions("state", 7, "ror")  # Rheinland-Pfalz

    # Coarse state-level granularity for the remaining 12 Bundesländer
    print("Filling remaining states at state level...")
    selector.fill("state")
    
    return selector


# Output configuration
OUTPUT_DAILY = False   # Default: skip daily graphs (thesis suite uses weekly only)
OUTPUT_WEEKLY = True   # Default: build weekly graphs
VERBOSE = True         # Set to False to suppress progress output

# No-filter ruleset: thresholds < 0 admit every candidate edge, because the
# builder compares non-negative quantities with a strict ">".
NO_FILTER_THRESHOLDS = {
    "min_region_variant_count": -1.0,
    "min_max_proportion": -1.0,
    "min_max_moving_count": -1.0,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build weekly/daily region<->variant graphs. Use --no-filter together "
            "with --weekly-subdir to build an alternate edge-filter dataset into its "
            "own folder without touching the existing graphs."
        ),
    )
    p.add_argument(
        "--no-filter", action="store_true",
        help="Disable the variant edge filter: keep every observed region-variant edge.",
    )
    p.add_argument(
        "--weekly-subdir", default="weekly",
        help="Subfolder under data/output/graphs for weekly graphs (default: weekly; "
             "e.g. weekly_no_filter for an alternate dataset).",
    )
    p.add_argument(
        "--daily-subdir", default="daily",
        help="Subfolder under data/output/graphs for daily graphs (default: daily).",
    )
    p.add_argument(
        "--include-daily", action="store_true",
        help="Also build daily graphs (default: weekly only).",
    )
    p.add_argument(
        "--no-weekly", action="store_true",
        help="Skip weekly graphs.",
    )
    return p.parse_args()


def write_ruleset_manifest(out_dir: Path, thresholds: dict, no_filter: bool,
                           saved_files: dict, output_weekly: bool, output_daily: bool) -> None:
    """Record the dataset's edge-filter ruleset alongside its graphs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "graph_dir": str(out_dir),
        "no_filter": no_filter,
        "edge_filter": thresholds,
        "graph_start_date": GRAPH_START_DATE,
        "graph_end_date": GRAPH_END_DATE,
        "num_weekly_graphs": len(saved_files.get("weekly", [])) if output_weekly else 0,
        "num_daily_graphs": len(saved_files.get("daily", [])) if output_daily else 0,
        "built_at": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "ruleset.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote ruleset manifest: {out_dir / 'ruleset.json'}")


def run_build(no_filter: bool = False, weekly_subdir: str = "weekly",
              daily_subdir: str = "daily", include_daily: bool = False,
              no_weekly: bool = False):
    """Build one graph dataset for a single edge-filter ruleset.

    Separated from CLI parsing so callers (e.g. the full pipeline) can build
    several rulesets in one process.
    """
    output_daily = OUTPUT_DAILY or include_daily
    output_weekly = OUTPUT_WEEKLY and not no_weekly
    weekly_dir = GRAPHS_OUTPUT_PATH / weekly_subdir
    daily_dir = GRAPHS_OUTPUT_PATH / daily_subdir
    thresholds = dict(NO_FILTER_THRESHOLDS) if no_filter else {
        "min_region_variant_count": VARIANT_EDGE_MIN_REGION_VARIANT_COUNT,
        "min_max_proportion": VARIANT_EDGE_MIN_MAX_PROPORTION,
        "min_max_moving_count": VARIANT_EDGE_MIN_MAX_MOVING_COUNT,
    }

    print("GRAPH BUILDING CONFIGURATION")
    print(f"Start date: {GRAPH_START_DATE}")
    print(f"End date: {GRAPH_END_DATE}")
    print(f"Holdout phase: {HOLDOUT_PHASE}")
    print(f"No filter: {no_filter}")
    print(f"Edge thresholds: {thresholds}")
    print(f"Output weekly: {output_weekly} -> {weekly_dir}")
    print(f"Output daily: {output_daily} -> {daily_dir}")

    print("\n[1/3] Creating region selector...")
    selector = create_region_selector()
    
    selected = selector.get_selected_regions()
    print(f"\nRegion selection summary:")
    for region_type, codes in selected.items():
        print(f"  {region_type}: {len(codes)} regions")
    
    total_regions = sum(len(codes) for codes in selected.values())
    print(f"  Total: {total_regions} regions")
    
    print("\nVerifying region selection is complete...")
    selector.is_complete()
    print("Region selection is complete.")
    
    print("\nPlotting region selection...")
    GRAPHS_OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    plot_filename = "region_selection.png"
    plot_path = plot_region_selection(
        selector,
        output_filename=str(GRAPHS_OUTPUT_PATH / plot_filename)
    )
    print(f"Region selection plot saved to: {plot_path}")
    
    print("\n[2/3] Initializing graph builder...")
    builder = GraphBuilder(
        region_selector=selector,
        variant_edge_thresholds=thresholds,
        weekly_dir=weekly_dir,
        daily_dir=daily_dir,
    )
    print("Graph builder initialized successfully.")
    
    print("\n[3/3] Building graphs...")

    saved_files = builder.build_all_graphs(
        output_daily=output_daily,
        output_weekly=output_weekly,
        verbose=VERBOSE
    )

    # Record the ruleset alongside the dataset's graphs.
    if output_weekly:
        write_ruleset_manifest(weekly_dir, thresholds, no_filter,
                               saved_files, output_weekly, output_daily)
    if output_daily:
        write_ruleset_manifest(daily_dir, thresholds, no_filter,
                               saved_files, output_weekly, output_daily)

    print("BUILD COMPLETE")

    if output_daily:
        print(f"Daily graphs saved: {len(saved_files['daily'])} files")
        if saved_files['daily']:
            print(f"  Directory: {Path(saved_files['daily'][0]).parent}")

    if output_weekly:
        print(f"Weekly graphs saved: {len(saved_files['weekly'])} files")
        if saved_files['weekly']:
            print(f"  Directory: {Path(saved_files['weekly'][0]).parent}")

    print("\nDone!")


def main():
    args = parse_args()
    run_build(
        no_filter=args.no_filter,
        weekly_subdir=args.weekly_subdir,
        daily_subdir=args.daily_subdir,
        include_daily=args.include_daily,
        no_weekly=args.no_weekly,
    )


if __name__ == "__main__":
    main()

