"""
Map visualizer for displaying selected regions from RegionSelector.

This module provides functionality to visualize region selections on a map of Germany,
with different colors for different region types (county, AMR, ROR, state).
Each region type gets its own legend section with different shades per state.
"""

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch, Rectangle
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import colorsys
import sys

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
from config import (
    COUNTY_SHAPEFILE_PATH,
    AMR_SHAPEFILE_PATH,
    ROR_SHAPEFILE_PATH,
    STATE_SHAPEFILE_PATH,
    PLOTS_OUTPUT_PATH,
    REGION_MAPPING_CSV_PATH,
    COUNTY_CODE, COUNTY_NAME,
    AMR_CODE, AMR_NAME,
    ROR_CODE, ROR_NAME,
    STATE_CODE, STATE_NAME,
)
from graph_building.utilities.region_selector import RegionSelector


# Base colors for each region type
REGION_TYPE_COLORS = {
    "county": "#2E86AB",
    "amr": "#A23B72",
    "ror": "#F18F01",
    "state": "#ffffff",
}

# Plotting configuration for each region type
PLOT_CONFIG = {
    "state": {"linewidth": 0.8, "alpha": 0.6},
    "ror": {"linewidth": 0.5, "alpha": 1.0},
    "amr": {"linewidth": 0.5, "alpha": 1.0},
    "county": {"linewidth": 0.3, "alpha": 1.0},
}

# Order for plotting (largest to smallest)
REGION_TYPE_ORDER = ["state", "ror", "amr", "county"]


def plot_region_selection(
    region_selector: RegionSelector,
    output_filename: Optional[str] = None,
    figsize: tuple = (16, 10),
    dpi: int = 300,
    show_plot: bool = False,
) -> Path:
    """
    Create a map visualization of the currently selected regions.
    
    Each region type gets its own legend section with different shades per state.
    If all counties in a state are selected, they are shown under the state name.
    
    Args:
        region_selector: RegionSelector instance with selected regions
        output_filename: Optional filename for saving the plot. If None, generates
                        a filename based on the selection.
        figsize: Figure size tuple (width, height) in inches
        dpi: Resolution for saved plot
        show_plot: Whether to display the plot (plt.show())
    
    Returns:
        Path to the saved plot file
    """
    selected_regions = region_selector.get_selected_regions()
    shapefiles = _load_shapefiles()
    region_mapping = region_selector.region_mapping

    # Map on left, legend on right
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 1], wspace=0.1)
    ax_map = fig.add_subplot(gs[0])
    ax_legend = fig.add_subplot(gs[1])

    _plot_background(ax_map, shapefiles["county"], region_selector)
    legend_data = _plot_regions_by_state(
        ax_map, shapefiles, selected_regions, region_selector, region_mapping
    )
    _create_state_grouped_legend(ax_legend, legend_data, region_selector)

    ax_map.set_axis_off()
    ax_map.set_title("Selected Regions Map", fontsize=16, fontweight='bold', pad=20)

    PLOTS_OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    filename = _generate_filename(selected_regions, output_filename)
    output_path = PLOTS_OUTPUT_PATH / filename
    
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    
    if show_plot:
        plt.show()
    else:
        plt.close()
    
    print(f"Map visualization saved to: {output_path}")
    return output_path


def _load_shapefiles() -> Dict[str, gpd.GeoDataFrame]:
    """Load and prepare all shapefiles with standardized code columns."""
    county = gpd.read_file(COUNTY_SHAPEFILE_PATH)
    county['_COUNTY_CODE'] = county['SN_KRG'].astype(int) // 1000
    
    amr = gpd.read_file(AMR_SHAPEFILE_PATH)
    amr['_AMR_CODE'] = amr['SN_AMR'].astype(int) # TODO: This is the wrong shapefile 
    
    ror = gpd.read_file(ROR_SHAPEFILE_PATH)
    ror['_ROR_CODE'] = ror['SN_ROR'].astype(int)
    
    state = gpd.read_file(STATE_SHAPEFILE_PATH)
    state['_STATE_CODE'] = state['AGS'].astype(int)
    
    # Filter out water areas from state shapefile
    if 'GF' in state.columns:
        # VG5000 scheme: 9 = Land, 8 = Water
        if 9 in state['GF'].values:
            state = state.loc[state['GF'] == 9]
        # VG250 scheme: 4 = Land, 2 = Water
        elif 4 in state['GF'].values:
            state = state.loc[state['GF'] == 4]
    
    return {"county": county, "amr": amr, "ror": ror, "state": state}


def _plot_background(ax, county_gdf: gpd.GeoDataFrame, region_selector: RegionSelector):
    """Plot unselected counties in light gray as background."""
    all_covered_codes = region_selector.get_all_selected_region_codes()
    covered_county_codes = set(int(code) for code in all_covered_codes.get("county", []))
    
    unselected_counties = county_gdf[~county_gdf['_COUNTY_CODE'].isin(covered_county_codes)]
    if len(unselected_counties) > 0:
        unselected_counties.plot(
            ax=ax, color='lightgray', edgecolor='white', 
            linewidth=0.3, alpha=0.5
        )


def _plot_regions_by_state(
    ax,
    shapefiles: Dict[str, gpd.GeoDataFrame],
    selected_regions: Dict[str, List],
    region_selector: RegionSelector,
    region_mapping: pd.DataFrame,
) -> Dict[str, Dict[int, Dict]]:
    """
    Plot selected regions grouped by state with different shades.
    
    Returns:
        Dictionary with legend data: {region_type: {state_code: {name, color, codes}}}
    """
    legend_data = {rt: {} for rt in REGION_TYPE_ORDER}

    for region_type in REGION_TYPE_ORDER:
        if region_type not in selected_regions or not selected_regions[region_type]:
            continue

        codes = [int(code) for code in selected_regions[region_type]]
        gdf = shapefiles[region_type]
        code_col = f"_{region_type.upper()}_CODE"

        state_groups = _group_by_state(codes, region_type, region_mapping)

        state_list = sorted(state_groups.keys())
        shades = _generate_color_shades(REGION_TYPE_COLORS[region_type], len(state_list))

        for idx, state_code in enumerate(state_list):
            state_codes = state_groups[state_code]
            state_name = _get_state_name(state_code, region_mapping)

            region_subset = gdf[gdf[code_col].isin(state_codes)]
            if len(region_subset) > 0:
                config = PLOT_CONFIG[region_type]
                region_subset.plot(
                    ax=ax,
                    color=shades[idx],
                    edgecolor='white',
                    linewidth=config["linewidth"],
                    alpha=config["alpha"],
                )

                legend_data[region_type][state_code] = {
                    "name": state_name,
                    "color": shades[idx],
                    "codes": state_codes,
                }
    
    return legend_data


def _group_by_state(
    codes: List[int], 
    region_type: str, 
    region_mapping: pd.DataFrame
) -> Dict[int, List[int]]:
    """Group region codes by their state."""
    state_groups = {}
    
    if region_type == "state":
        for code in codes:
            state_groups[code] = [code]
    else:
        code_col_map = {
            "county": COUNTY_CODE,
            "amr": AMR_CODE,
            "ror": ROR_CODE,
        }
        code_col = code_col_map[region_type]
        
        for code in codes:
            matches = region_mapping[region_mapping[code_col] == code]
            if len(matches) > 0:
                state_code = int(matches.iloc[0][STATE_CODE])
                if state_code not in state_groups:
                    state_groups[state_code] = []
                state_groups[state_code].append(code)
    
    return state_groups


def _get_state_name(state_code: int, region_mapping: pd.DataFrame) -> str:
    """Get the name of a state by its code."""
    matches = region_mapping[region_mapping[STATE_CODE] == state_code]
    if len(matches) > 0:
        return str(matches.iloc[0][STATE_NAME])
    return f"State {state_code}"


def _generate_color_shades(base_color: str, count: int) -> List[str]:
    """Generate visually distinct shades from a base color."""
    if count <= 1:
        return [base_color]
    
    rgb = mcolors.to_rgb(base_color)
    hls = colorsys.rgb_to_hls(*rgb)
    
    shades = []
    for idx in range(count):
        # Vary lightness from 0.4 to 0.8
        lightness = 0.4 + (0.4 * idx / max(1, count - 1))
        shade_rgb = colorsys.hls_to_rgb(hls[0], lightness, hls[2])
        shades.append(mcolors.to_hex(shade_rgb))
    
    return shades


def _create_state_grouped_legend(
    ax, 
    legend_data: Dict[str, Dict[int, Dict]], 
    region_selector: RegionSelector
):
    """Create a detailed legend grouped by region type and state."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Selected Regions", fontsize=14, fontweight='bold', ha='right')
    
    y_pos = 0.98
    line_height = 0.035
    section_spacing = 0.02
    
    for region_type in REGION_TYPE_ORDER:
        state_data = legend_data.get(region_type, {})
        if not state_data:
            continue
        
        ax.text(0.05, y_pos, region_type.upper() + ' Level',
               fontsize=11, fontweight='bold', va='top', transform=ax.transAxes)
        y_pos -= line_height * 1.3
        
        # Group counties: if all counties in a state are selected, show state name
        if region_type == "county":
            state_data = _aggregate_county_legend(state_data, region_selector)
        
        for state_code in sorted(state_data.keys()):
            entry = state_data[state_code]
            state_name = entry["name"]
            color = entry["color"]

            ax.add_patch(Rectangle(
                (0.05, y_pos - 0.012),
                0.08,
                0.024,
                facecolor=color,
                edgecolor='white',
                linewidth=0.5,
                transform=ax.transAxes,
            ))

            ax.text(0.16, y_pos, state_name, fontsize=9, va='center', ha='left', transform=ax.transAxes)
            y_pos -= line_height

            # Bail out when the legend column runs out of vertical space
            if y_pos < 0.05:
                ax.text(0.05, y_pos, "...", fontsize=10, style='italic', transform=ax.transAxes)
                return
        
        y_pos -= section_spacing


def _aggregate_county_legend(
    county_state_data: Dict[int, Dict],
    region_selector: RegionSelector
) -> Dict[int, Dict]:
    """
    Aggregate county legend entries: if all counties in a state are selected,
    show state name instead of individual county names.
    """
    # Selected counties, including those implied by hierarchy
    all_selected_codes = region_selector.get_all_selected_region_codes()
    selected_counties = set(int(code) for code in all_selected_codes.get("county", []))

    aggregated_data = {}
    for state_code, entry in county_state_data.items():
        state_counties = set(int(code) for code in region_selector.state_to_counties.get(state_code, []))

        if state_counties and state_counties.issubset(selected_counties):
            aggregated_data[state_code] = entry
        else:
            aggregated_data[state_code] = entry

    return aggregated_data


def _generate_filename(
    selected_regions: Dict[str, List],
    output_filename: Optional[str]
) -> str:
    """Generate a descriptive filename based on selection."""
    if output_filename:
        return output_filename if output_filename.endswith('.png') else f"{output_filename}.png"
    
    parts = []
    for region_type in REGION_TYPE_ORDER:
        if region_type in selected_regions and selected_regions[region_type]:
            parts.append(f"{region_type}{len(selected_regions[region_type])}")
    
    suffix = "_".join(parts) if parts else "empty"
    return f"region_selection_{suffix}.png"
