"""
Visualize ROR aggregation: show two RORs with their county subregions and
mobility edges before and after aggregation.

This creates a side-by-side comparison for the thesis methodology section.
"""

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple, Dict
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    COUNTY_SHAPEFILE_PATH,
    ROR_SHAPEFILE_PATH,
    STATE_SHAPEFILE_PATH,
    REGION_MAPPING_CSV_PATH,
    MOBILITY_EDGE_LIST_PATH,
    COUNTY_CODE,
    ROR_CODE,
    ROR_NAME,
    IMAGES_BASE_PATH,
)

from visualisations_and_calculations.common.style import (
    COLORS, FONT, GRID_ALPHA, PALETTE, apply_style, save_figure,
)

apply_style()

IMAGES_PATH = IMAGES_BASE_PATH / "ror_aggregation"


def load_shapefiles() -> Dict[str, gpd.GeoDataFrame]:
    """Load and prepare shapefiles."""
    county = gpd.read_file(COUNTY_SHAPEFILE_PATH)
    county['COUNTY_CODE'] = (county['SN_KRG'].astype(int) // 1000).astype(int)
    
    ror = gpd.read_file(ROR_SHAPEFILE_PATH)
    ror['ROR_CODE'] = ror['SN_ROR'].astype(int)
    
    state = gpd.read_file(STATE_SHAPEFILE_PATH)
    # Filter out water areas
    if 'GF' in state.columns:
        if 9 in state['GF'].values:
            state = state.loc[state['GF'] == 9]
        elif 4 in state['GF'].values:
            state = state.loc[state['GF'] == 4]
    
    return {"county": county, "ror": ror, "state": state}


def load_region_mapping() -> pd.DataFrame:
    """Load region mapping CSV."""
    return pd.read_csv(REGION_MAPPING_CSV_PATH)


def get_counties_for_ror(ror_code: int, region_mapping: pd.DataFrame) -> List[int]:
    """Get all county codes that belong to a ROR."""
    return region_mapping[region_mapping[ROR_CODE] == ror_code][COUNTY_CODE].unique().tolist()


def get_ror_name(ror_code: int, region_mapping: pd.DataFrame) -> str:
    """Get the name of a ROR."""
    matches = region_mapping[region_mapping[ROR_CODE] == ror_code]
    if len(matches) > 0 and ROR_NAME in matches.columns:
        return str(matches.iloc[0][ROR_NAME])
    return f"ROR {ror_code}"


def load_mobility_sample(
    county_codes: List[int], 
    sample_date: str = "2021-06-15",
    ror_info: Dict = None,
    use_synthetic: bool = True
) -> pd.DataFrame:
    """
    Load a sample of mobility data for the given counties.
    
    Args:
        county_codes: List of county codes to filter
        sample_date: Date to sample (format: YYYY-MM-DD)
        ror_info: Dictionary with ROR info (used for synthetic data generation)
        use_synthetic: If True, always use synthetic data for cleaner visualization
    
    Returns:
        DataFrame with columns: start, end, weight
    """
    if use_synthetic:
        return _generate_synthetic_mobility(county_codes, ror_info)

    try:
        df = pd.read_csv(MOBILITY_EDGE_LIST_PATH, nrows=500000)  # Limit for speed

        if 'day_idx' in df.columns:
            df['day_idx'] = pd.to_datetime(df['day_idx'])
            df = df[df['day_idx'] == sample_date]

        df = df[
            (df['start'].isin(county_codes)) &
            (df['end'].isin(county_codes))
        ]

        return df[['start', 'end', 'weight']].copy()
    except Exception as e:
        print(f"Warning: Could not load mobility data: {e}")
        return _generate_synthetic_mobility(county_codes, ror_info)


def _generate_synthetic_mobility(county_codes: List[int], ror_info: Dict = None) -> pd.DataFrame:
    """
    Generate synthetic mobility data for demonstration.
    
    Creates partial connectivity within each ROR (~50% of edges) and only 2 cross-ROR connections.
    All edges have uniform weight.
    """
    edges = []
    np.random.seed(42)  # For reproducibility
    
    if ror_info is None:
        # Fallback: random edges (~50% connectivity)
        for start in county_codes:
            for end in county_codes:
                if start != end and np.random.random() > 0.5:
                    edges.append({'start': start, 'end': end, 'weight': 100})
        return pd.DataFrame(edges)

    ror_counties = {}
    for ror_code, info in ror_info.items():
        ror_counties[ror_code] = info['counties']

    # Partial connectivity within each ROR (~50% of possible edges)
    for ror_code, counties in ror_counties.items():
        for start in counties:
            for end in counties:
                if start != end and np.random.random() > 0.5:
                    edges.append({'start': start, 'end': end, 'weight': 100})

    # Only 2 cross-ROR connections
    ror_list = list(ror_counties.keys())
    if len(ror_list) >= 2:
        ror1_counties = ror_counties[ror_list[0]]
        ror2_counties = ror_counties[ror_list[1]]

        if len(ror1_counties) >= 1 and len(ror2_counties) >= 1:
            edges.append({'start': ror1_counties[0], 'end': ror2_counties[0], 'weight': 100})
            edges.append({'start': ror2_counties[0], 'end': ror1_counties[0], 'weight': 100})

            if len(ror1_counties) >= 2 and len(ror2_counties) >= 2:
                edges.append({'start': ror1_counties[-1], 'end': ror2_counties[-1], 'weight': 100})
                edges.append({'start': ror2_counties[-1], 'end': ror1_counties[-1], 'weight': 100})
    
    return pd.DataFrame(edges)


def get_region_centroid(gdf: gpd.GeoDataFrame, code: int, code_col: str) -> Tuple[float, float]:
    """Get the centroid of a region."""
    region = gdf[gdf[code_col] == code]
    if len(region) > 0:
        centroid = region.geometry.centroid.iloc[0]
        return (centroid.x, centroid.y)
    return (0, 0)


def aggregate_mobility_to_ror(
    mobility_df: pd.DataFrame, 
    region_mapping: pd.DataFrame,
    ror_codes: List[int]
) -> pd.DataFrame:
    """
    Aggregate county-level mobility to ROR level.
    
    Args:
        mobility_df: DataFrame with county-level edges (start, end, weight)
        region_mapping: Region mapping with COUNTY_CODE and ROR_CODE
        ror_codes: List of ROR codes to consider
    
    Returns:
        DataFrame with ROR-level edges (start_ror, end_ror, weight)
    """
    county_to_ror = dict(zip(
        region_mapping[COUNTY_CODE],
        region_mapping[ROR_CODE]
    ))

    mobility_df = mobility_df.copy()
    mobility_df['start_ror'] = mobility_df['start'].map(county_to_ror)
    mobility_df['end_ror'] = mobility_df['end'].map(county_to_ror)

    mobility_df = mobility_df[
        (mobility_df['start_ror'].isin(ror_codes)) &
        (mobility_df['end_ror'].isin(ror_codes))
    ]

    aggregated = mobility_df.groupby(['start_ror', 'end_ror'])['weight'].sum().reset_index()
    
    return aggregated


def plot_ror_aggregation(
    ror_codes: List[int] = [501, 502],  # Default: two adjacent RORs
    output_filename: str = "ror_aggregation_comparison.pdf",
    figsize: tuple = (14, 7),
    dpi: int = 300,
    show_plot: bool = False,
    sample_date: str = "2021-06-15",
) -> Path:
    """
    Create a side-by-side visualization showing:
    - Left: Counties with county-level mobility edges
    - Right: Aggregated RORs with ROR-level mobility edges
    
    Args:
        ror_codes: List of ROR codes to visualize (default: 2 adjacent RORs)
        output_filename: Output filename
        figsize: Figure size
        dpi: Resolution
        show_plot: Whether to display the plot
        sample_date: Date to sample mobility data
    
    Returns:
        Path to saved figure
    """
    print(f"Creating ROR aggregation visualization for RORs: {ror_codes}")

    shapefiles = load_shapefiles()
    region_mapping = load_region_mapping()

    all_county_codes = []
    ror_info = {}
    for ror_code in ror_codes:
        counties = get_counties_for_ror(ror_code, region_mapping)
        all_county_codes.extend(counties)
        ror_info[ror_code] = {
            'name': get_ror_name(ror_code, region_mapping),
            'counties': counties
        }
    
    print(f"  Found {len(all_county_codes)} counties in {len(ror_codes)} RORs")

    # Synthetic mobility for cleaner visualization
    mobility_df = load_mobility_sample(all_county_codes, sample_date, ror_info=ror_info, use_synthetic=True)
    print(f"  Loaded {len(mobility_df)} mobility edges")

    ror_mobility = aggregate_mobility_to_ror(mobility_df, region_mapping, ror_codes)
    print(f"  Aggregated to {len(ror_mobility)} ROR-level edges")

    county_gdf = shapefiles['county'][shapefiles['county']['COUNTY_CODE'].isin(all_county_codes)]
    ror_gdf = shapefiles['ror'][shapefiles['ror']['ROR_CODE'].isin(ror_codes)]

    bounds = county_gdf.total_bounds  # [minx, miny, maxx, maxy]
    padding = 0.1 * max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    xlim = (bounds[0] - padding, bounds[2] + padding)
    ylim = (bounds[1] - padding, bounds[3] + padding)
    
    # One palette colour per ROR
    ror_colors = {code: PALETTE[i % len(PALETTE)] for i, code in enumerate(ror_codes)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Left panel: county-level
    # Explicit sizes exceed the FONT tier scale on purpose for this standalone
    # methodology figure.
    ax1.set_title("Before Aggregation\n(County Level)", fontsize=30, fontweight='bold')

    for ror_code, info in ror_info.items():
        ror_counties = county_gdf[county_gdf['COUNTY_CODE'].isin(info['counties'])]
        ror_counties.plot(
            ax=ax1,
            color=ror_colors[ror_code],
            edgecolor=COLORS.MAP_INNER,
            linewidth=0.8,
            alpha=0.7,
        )
    
    ror_gdf.boundary.plot(ax=ax1, color='black', linewidth=2, linestyle='-')

    if len(mobility_df) > 0:
        for _, row in mobility_df.iterrows():
            start_centroid = get_region_centroid(county_gdf, int(row['start']), 'COUNTY_CODE')
            end_centroid = get_region_centroid(county_gdf, int(row['end']), 'COUNTY_CODE')
            
            if start_centroid != (0, 0) and end_centroid != (0, 0):
                line, = ax1.plot(
                    [start_centroid[0], end_centroid[0]],
                    [start_centroid[1], end_centroid[1]],
                    color=COLORS.MID_GRAY,
                    linewidth=1.0,
                    alpha=0.6,
                    zorder=1,
                    linestyle='--',
                )
                line.set_dash_capstyle('round')
                line.set_dashes([5, 3])  # 5 points on, 3 points off
    
    ax1.set_xlim(xlim)
    ax1.set_ylim(ylim)
    ax1.set_axis_off()
    
    # Right panel: ROR-level
    ax2.set_title("After Aggregation\n(ROR Level)", fontsize=30, fontweight='bold')

    for ror_code in ror_codes:
        ror_region = ror_gdf[ror_gdf['ROR_CODE'] == ror_code]
        ror_region.plot(
            ax=ax2,
            color=ror_colors[ror_code],
            edgecolor='black',
            linewidth=2,
            alpha=0.7,
        )
    
    if len(ror_mobility) > 0:
        # Track drawn edges to avoid duplicates
        drawn_edges = set()
        drawn_self_loops = set()

        # Inter-region edges
        for _, row in ror_mobility.iterrows():
            start_ror = int(row['start_ror'])
            end_ror = int(row['end_ror'])

            if start_ror == end_ror:
                continue

            start_centroid = get_region_centroid(ror_gdf, start_ror, 'ROR_CODE')
            end_centroid = get_region_centroid(ror_gdf, end_ror, 'ROR_CODE')

            if start_centroid == (0, 0) or end_centroid == (0, 0):
                continue

            # Skip if already drawn in either direction
            edge_key = tuple(sorted([start_ror, end_ror]))
            if edge_key in drawn_edges:
                continue
            drawn_edges.add(edge_key)

            line, = ax2.plot(
                [start_centroid[0], end_centroid[0]],
                [start_centroid[1], end_centroid[1]],
                color=COLORS.MID_GRAY,
                linewidth=2.5,
                alpha=0.8,
                zorder=2,
                linestyle='--',
            )
            line.set_dash_capstyle('round')
            line.set_dashes([8, 4])  # 8 points on, 4 points off
        
        # Self-loops via Wedge ring + arrow.
        # Based on https://naysan.ca/2020/07/04/how-to-draw-an-arrow-that-loops-with-matplotlib/
        from matplotlib.collections import PatchCollection
        
        for _, row in ror_mobility.iterrows():
            start_ror = int(row['start_ror'])
            end_ror = int(row['end_ror'])
            
            if start_ror != end_ror:
                continue
            
            if start_ror in drawn_self_loops:
                continue
            drawn_self_loops.add(start_ror)
            
            centroid = get_region_centroid(ror_gdf, start_ror, 'ROR_CODE')
            if centroid == (0, 0):
                continue

            # Size the loop relative to plot dimensions
            loop_radius = (bounds[2] - bounds[0]) * 0.05
            ring_width = loop_radius * 0.08

            loop_center = (centroid[0], centroid[1] + loop_radius * 0.9)

            # Ring opens at the bottom left
            ring = mpatches.Wedge(
                loop_center,
                loop_radius,
                theta1=-30,
                theta2=180,
                width=ring_width,
            )

            # Arrowhead triangle at the loop end, pointing down
            arrow_scale = loop_radius * 0.25
            xcent = loop_center[0] - loop_radius + (ring_width / 2)
            arrow = plt.Polygon([
                [xcent - arrow_scale * 0.6, loop_center[1]],
                [xcent + arrow_scale * 0.6, loop_center[1]],
                [xcent, loop_center[1] - arrow_scale],
            ])

            p = PatchCollection(
                [ring, arrow],
                facecolor=COLORS.MID_GRAY,
                edgecolor=COLORS.MID_GRAY,
                alpha=0.8,
                zorder=3,
            )
            ax2.add_collection(p)
    
    ax2.set_xlim(xlim)
    ax2.set_ylim(ylim)
    ax2.set_axis_off()

    legend_elements = [
        Line2D([0], [0], color=COLORS.MID_GRAY, linewidth=2.5, linestyle='--', label='Inter-region mobility'),
        mpatches.Patch(facecolor=COLORS.MID_GRAY, edgecolor=COLORS.MID_GRAY, alpha=0.8, label='Within-region mobility'),
        Line2D([0], [0], color='black', linewidth=2, linestyle='-', label='ROR boundary'),
    ]
    
    fig.legend(
        handles=legend_elements,
        loc='lower center',
        ncol=len(legend_elements),
        bbox_to_anchor=(0.5, 0.02),
        fontsize=24,
        handlelength=3.0,
        handletextpad=0.8,
        columnspacing=2.0,
        borderpad=0.8,
        frameon=True,
        fancybox=True,
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.16)
    
    return save_figure(fig, IMAGES_PATH, output_filename, dpi, show_plot)


def find_adjacent_rors(region_mapping: pd.DataFrame) -> List[Tuple[int, int]]:
    """
    Find pairs of adjacent RORs that share county boundaries.
    Uses heuristics based on region mapping.
    """
    ror_codes = region_mapping[ROR_CODE].unique()

    # Known likely-adjacent pairs within the same state
    known_pairs = [
        (501, 502),
        (101, 102),   # Brandenburg
        (601, 602),   # Hessen
        (901, 902),   # NRW
    ]

    valid_pairs = [
        (a, b) for a, b in known_pairs
        if a in ror_codes and b in ror_codes
    ]

    if valid_pairs:
        return valid_pairs

    # Fallback: first two RORs
    return [(ror_codes[0], ror_codes[1])]


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Visualize ROR aggregation with mobility edges")
    parser.add_argument('--ror1', type=int, default=None, help='First ROR code')
    parser.add_argument('--ror2', type=int, default=None, help='Second ROR code')
    parser.add_argument('--output', type=str, default='ror_aggregation_comparison.pdf', help='Output filename')
    parser.add_argument('--show', action='store_true', help='Show plot interactively')
    parser.add_argument('--date', type=str, default='2021-06-15', help='Sample date for mobility')
    
    args = parser.parse_args()

    if args.ror1 and args.ror2:
        ror_codes = [args.ror1, args.ror2]
    else:
        # Auto-select adjacent RORs
        region_mapping = load_region_mapping()
        pairs = find_adjacent_rors(region_mapping)
        if pairs:
            ror_codes = list(pairs[0])
            print(f"Auto-selected ROR pair: {ror_codes}")
        else:
            print("Error: Could not find suitable ROR pairs")
            sys.exit(1)
    
    plot_ror_aggregation(
        ror_codes=ror_codes,
        output_filename=args.output,
        show_plot=args.show,
        sample_date=args.date,
    )

