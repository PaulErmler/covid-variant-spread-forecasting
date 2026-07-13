"""
Graph visualiser for visualizing COVID-19 variant heterogeneous graphs.

This module visualizes weekly graphs with:
- Regions plotted on a map with centroids marked
- Neighbourhood edges between regions
- Variants positioned on a circle around the map
- Edges between variants and regions
"""

import torch
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from PIL import Image
import sys

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
from config import (
    COUNTY_SHAPEFILE_PATH,
    AMR_SHAPEFILE_PATH,
    ROR_SHAPEFILE_PATH,
    STATE_SHAPEFILE_PATH,
    PLOTS_OUTPUT_PATH,
    WEEKLY_GRAPHS_PATH,
    EDGE_TYPE_NEIGHBOURHOOD,
    EDGE_TYPE_REGION_HAS_VARIANT,
    NODE_TYPE_REGION,
    NODE_TYPE_VARIANT,
)


# Output directory for graph visualizations
GRAPH_VIS_OUTPUT_PATH = PLOTS_OUTPUT_PATH / "graph_visualisations"

# Styling configuration
REGION_FILL_COLOR = "#E8E8E8"
REGION_EDGE_COLOR = "#CCCCCC"
REGION_CENTROID_COLOR = "#2E86AB"
REGION_CENTROID_SIZE = 15
NEIGHBOURHOOD_EDGE_COLOR = "#999999"
NEIGHBOURHOOD_EDGE_WIDTH = 0.3
NEIGHBOURHOOD_EDGE_ALPHA = 0.4
VARIANT_REGION_EDGE_WIDTH_MIN = 0.2
VARIANT_REGION_EDGE_WIDTH_MAX = 2.0
VARIANT_REGION_EDGE_ALPHA = 0.6
VARIANT_DOT_SIZE_MIN = 40
VARIANT_DOT_SIZE_MAX = 400
VARIANT_DOT_SIZE_DEFAULT = 40
VARIANT_LABEL_FONTSIZE = 7


@dataclass
class VisualizationOptions:
    """Options for customizing graph visualization."""
    # Edge thickness based on proportion
    scale_edge_width_by_proportion: bool = False
    proportion_column: str = "proportion"
    
    # Minimum edges for variant to be shown
    min_variant_edges: int = 0
    
    # Fixed positions across plots (staggered by first appearance)
    fixed_variant_positions: bool = False
    variant_first_appearance: Optional[Dict[str, str]] = None  # variant -> date
    
    # Scale dot size by proportion
    scale_dot_size_by_proportion: bool = False
    
    # GIF options
    create_gif: bool = True
    gif_frame_duration_ms: int = 500  # Duration per frame in milliseconds
    
    def get_folder_suffix(self) -> str:
        """Generate a folder name suffix based on enabled options."""
        parts = []
        
        if self.scale_edge_width_by_proportion:
            parts.append("scale_edges")
        
        if self.min_variant_edges > 0:
            parts.append(f"min_edges_{self.min_variant_edges}")
        
        if self.fixed_variant_positions:
            parts.append("fixed_pos")
        
        if self.scale_dot_size_by_proportion:
            parts.append("scale_dots")
        
        if not parts:
            return "default"
        
        return "_".join(parts)


def _load_shapefiles() -> Dict[str, gpd.GeoDataFrame]:
    """Load and prepare all shapefiles with standardized code columns."""
    county = gpd.read_file(COUNTY_SHAPEFILE_PATH)
    county['_COUNTY_CODE'] = county['SN_KRG'].astype(int) // 1000
    
    amr = gpd.read_file(AMR_SHAPEFILE_PATH)
    amr['_AMR_CODE'] = amr['SN_AMR'].astype(int)
    
    ror = gpd.read_file(ROR_SHAPEFILE_PATH)
    ror['_ROR_CODE'] = ror['SN_ROR'].astype(int)
    
    state = gpd.read_file(STATE_SHAPEFILE_PATH)
    state['_STATE_CODE'] = state['AGS'].astype(int)
    
    # Filter out water areas from state shapefile
    if 'GF' in state.columns:
        if 9 in state['GF'].values:
            state = state.loc[state['GF'] == 9]
        elif 4 in state['GF'].values:
            state = state.loc[state['GF'] == 4]
    
    return {"county": county, "amr": amr, "ror": ror, "state": state}


def _get_code_column(region_type: str) -> str:
    """Get the code column name for a region type."""
    return f"_{region_type.upper()}_CODE"


def _get_region_centroid(
    region_code: int,
    region_type: str,
    shapefiles: Dict[str, gpd.GeoDataFrame]
) -> Optional[Tuple[float, float]]:
    """Get the centroid coordinates for a region."""
    if region_type not in shapefiles:
        return None
    
    gdf = shapefiles[region_type]
    code_col = _get_code_column(region_type)
    
    matches = gdf[gdf[code_col] == region_code]
    if len(matches) == 0:
        return None
    
    centroid = matches.geometry.centroid.iloc[0]
    return (centroid.x, centroid.y)


def _build_centroid_cache(
    region_codes: List[int],
    region_types: List[str],
    shapefiles: Dict[str, gpd.GeoDataFrame]
) -> Dict[int, Tuple[float, float]]:
    """Build a cache of region centroids indexed by node index."""
    centroids = {}
    for idx, (code, rtype) in enumerate(zip(region_codes, region_types)):
        centroid = _get_region_centroid(int(code), rtype, shapefiles)
        if centroid is not None:
            centroids[idx] = centroid
    return centroids


def _get_map_bounds(shapefiles: Dict[str, gpd.GeoDataFrame]) -> Tuple[float, float, float, float]:
    """Get the combined bounding box of all shapefiles."""
    county_gdf = shapefiles["county"]
    return county_gdf.total_bounds


def _compute_variant_positions_dynamic(
    variant_ids: List[str],
    map_bounds: Tuple[float, float, float, float],
    radius_factor: float = 0.6
) -> Dict[str, Tuple[float, float]]:
    """
    Compute positions for variants evenly spread on a circle (per-graph).
    
    Args:
        variant_ids: List of variant IDs to position
        map_bounds: Tuple of (minx, miny, maxx, maxy)
        radius_factor: Factor to multiply map size for circle radius
    
    Returns:
        Dictionary mapping variant ID to (x, y) position
    """
    minx, miny, maxx, maxy = map_bounds
    center_x = (minx + maxx) / 2
    center_y = (miny + maxy) / 2
    
    map_width = maxx - minx
    map_height = maxy - miny
    radius = max(map_width, map_height) * radius_factor
    
    positions = {}
    sorted_variants = sorted(variant_ids)
    num_variants = len(sorted_variants)
    
    if num_variants == 0:
        return positions
    
    for idx, variant_id in enumerate(sorted_variants):
        angle = np.pi / 2 - (2 * np.pi * idx / num_variants)
        x = center_x + radius * np.cos(angle)
        y = center_y + radius * np.sin(angle)
        positions[variant_id] = (x, y)
    
    return positions


def _compute_variant_positions_fixed_dynamic(
    graphs_dir: Path,
    map_bounds: Tuple[float, float, float, float],
    radius_factor: float = 0.6
) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """
    Compute variant positions with dynamic slot allocation per graph.
    
    Processes graphs chronologically. When a variant first appears, it gets
    placed in the largest available gap. When a variant disappears, its slot
    is freed for new variants. Each variant keeps its position while active.
    
    Args:
        graphs_dir: Path to directory containing graph files
        map_bounds: Tuple of (minx, miny, maxx, maxy)
        radius_factor: Factor to multiply map size for circle radius
    
    Returns:
        Dictionary mapping date -> {variant_id -> (x, y) position}
    """
    minx, miny, maxx, maxy = map_bounds
    center_x = (minx + maxx) / 2
    center_y = (miny + maxy) / 2
    
    map_width = maxx - minx
    map_height = maxy - miny
    radius = max(map_width, map_height) * radius_factor
    
    def normalize_angle(a):
        """Normalize angle to [0, 2π)"""
        while a < 0:
            a += 2 * np.pi
        while a >= 2 * np.pi:
            a -= 2 * np.pi
        return a
    
    def angle_to_xy(angle):
        """Convert angle to (x, y) coordinates."""
        return (center_x + radius * np.cos(angle), center_y + radius * np.sin(angle))
    
    def find_largest_gap_midpoint(active_angles: List[float]) -> float:
        """Find the midpoint of the largest gap between active variants."""
        if not active_angles:
            return np.pi / 2  # Start at top
        
        if len(active_angles) == 1:
            return normalize_angle(active_angles[0] + np.pi)
        
        sorted_angles = sorted(active_angles)
        
        max_gap = 0
        best_midpoint = 0
        
        for i in range(len(sorted_angles)):
            a1 = sorted_angles[i]
            a2 = sorted_angles[(i + 1) % len(sorted_angles)]
            
            if i == len(sorted_angles) - 1:
                gap = (2 * np.pi - a1) + a2
                midpoint = normalize_angle(a1 + gap / 2)
            else:
                gap = a2 - a1
                midpoint = a1 + gap / 2
            
            if gap > max_gap:
                max_gap = gap
                best_midpoint = midpoint
        
        return best_midpoint
    
    graph_files = sorted(graphs_dir.glob("graph_*.pt"))
    
    variants_per_date = {}  # date -> set of variant_ids
    for graph_file in graph_files:
        graph = torch.load(graph_file, weights_only=False)
        date = graph.date if hasattr(graph, 'date') else graph_file.stem.replace('graph_', '')
        if hasattr(graph[NODE_TYPE_VARIANT], 'variant_ids'):
            variants_per_date[date] = set(graph[NODE_TYPE_VARIANT].variant_ids)
        else:
            variants_per_date[date] = set()
    
    # Track variant angles (assigned when first appearing among active variants)
    variant_angles = {}  # variant_id -> angle (current assignment)
    positions_per_date = {}  # date -> {variant_id -> (x, y)}
    
    sorted_dates = sorted(variants_per_date.keys())
    prev_variants = set()
    
    for date in sorted_dates:
        current_variants = variants_per_date[date]
        
        # Find variants that left (free their slots)
        departed = prev_variants - current_variants
        for v in departed:
            if v in variant_angles:
                del variant_angles[v]
        
        # Find new variants that need positions
        new_variants = current_variants - prev_variants
        
        # Get currently active angles (excluding departed)
        active_angles = list(variant_angles.values())
        
        # Assign positions to new variants (sorted for determinism)
        for variant_id in sorted(new_variants):
            angle = find_largest_gap_midpoint(active_angles)
            variant_angles[variant_id] = angle
            active_angles.append(angle)
        
        positions_per_date[date] = {}
        for variant_id in current_variants:
            if variant_id in variant_angles:
                positions_per_date[date][variant_id] = angle_to_xy(variant_angles[variant_id])
        
        prev_variants = current_variants
    
    return positions_per_date


def _compute_variant_colors(variant_ids: List[str]) -> Dict[str, str]:
    """Assign colors to variants using a colormap."""
    cmap = plt.cm.get_cmap('tab20')
    colors = {}
    
    sorted_variants = sorted(variant_ids)
    for idx, variant_id in enumerate(sorted_variants):
        color_idx = idx % 20
        rgba = cmap(color_idx)
        hex_color = '#{:02x}{:02x}{:02x}'.format(
            int(rgba[0] * 255),
            int(rgba[1] * 255),
            int(rgba[2] * 255)
        )
        colors[variant_id] = hex_color
    
    return colors


def _collect_all_variants(graphs_dir: Path) -> List[str]:
    """Scan all weekly graphs and collect unique variant IDs."""
    all_variants = set()
    
    graph_files = sorted(graphs_dir.glob("graph_*.pt"))
    for graph_file in graph_files:
        try:
            graph = torch.load(graph_file, weights_only=False)
            if hasattr(graph[NODE_TYPE_VARIANT], 'variant_ids'):
                all_variants.update(graph[NODE_TYPE_VARIANT].variant_ids)
        except Exception as e:
            print(f"Warning: Could not load {graph_file}: {e}")
    
    return sorted(all_variants)


def _collect_variant_first_appearances(graphs_dir: Path) -> Dict[str, str]:
    """
    Scan all weekly graphs and determine first appearance date for each variant.
    
    Returns:
        Dictionary mapping variant ID to first appearance date (YYYY-MM-DD)
    """
    first_appearances = {}
    
    graph_files = sorted(graphs_dir.glob("graph_*.pt"))
    for graph_file in graph_files:
        try:
            graph = torch.load(graph_file, weights_only=False)
            date = graph.date if hasattr(graph, 'date') else graph_file.stem.replace('graph_', '')
            
            if hasattr(graph[NODE_TYPE_VARIANT], 'variant_ids'):
                for variant_id in graph[NODE_TYPE_VARIANT].variant_ids:
                    if variant_id not in first_appearances:
                        first_appearances[variant_id] = date
        except Exception as e:
            print(f"Warning: Could not load {graph_file}: {e}")
    
    return first_appearances


def _count_variant_edges(graph) -> Dict[str, int]:
    """Count the number of edges for each variant in the graph."""
    edge_counts = {}
    
    if EDGE_TYPE_REGION_HAS_VARIANT not in graph.edge_types:
        return edge_counts
    
    edge_index = graph[EDGE_TYPE_REGION_HAS_VARIANT].edge_index
    if edge_index.numel() == 0:
        return edge_counts
    
    variant_ids = graph[NODE_TYPE_VARIANT].variant_ids
    
    for e in range(edge_index.shape[1]):
        variant_idx = edge_index[1, e].item()
        if variant_idx < len(variant_ids):
            variant_id = variant_ids[variant_idx]
            edge_counts[variant_id] = edge_counts.get(variant_id, 0) + 1
    
    return edge_counts


def _get_variant_proportions(graph, proportion_column: str = "proportion") -> Dict[str, float]:
    """
    Get the maximum proportion for each variant from edge features.
    
    Args:
        graph: HeteroData graph object
        proportion_column: Name of the proportion column in edge features
    
    Returns:
        Dictionary mapping variant ID to max proportion
    """
    proportions = {}
    
    if EDGE_TYPE_REGION_HAS_VARIANT not in graph.edge_types:
        return proportions
    
    edge_data = graph[EDGE_TYPE_REGION_HAS_VARIANT]
    if not hasattr(edge_data, 'edge_attr') or edge_data.edge_attr is None:
        return proportions
    
    edge_index = edge_data.edge_index
    edge_attr = edge_data.edge_attr
    
    if edge_index.numel() == 0:
        return proportions
    
    # Find the proportion column index (exact match)
    feature_columns = graph.variant_edge_feature_columns if hasattr(graph, 'variant_edge_feature_columns') else []
    prop_idx = None
    for idx, col in enumerate(feature_columns):
        if col == proportion_column:
            prop_idx = idx
            break
    
    if prop_idx is None:
        return proportions
    
    variant_ids = graph[NODE_TYPE_VARIANT].variant_ids
    
    for e in range(edge_index.shape[1]):
        variant_idx = edge_index[1, e].item()
        if variant_idx < len(variant_ids):
            variant_id = variant_ids[variant_idx]
            prop_value = edge_attr[e, prop_idx].item()
            if variant_id not in proportions or prop_value > proportions[variant_id]:
                proportions[variant_id] = prop_value
    
    return proportions


def _get_edge_proportions(graph, proportion_column: str = "proportion") -> Dict[int, float]:
    """
    Get proportion value for each edge.
    
    Args:
        graph: HeteroData graph object
        proportion_column: Name of the proportion column in edge features
    
    Returns:
        Dictionary mapping edge index to proportion value
    """
    edge_props = {}
    
    if EDGE_TYPE_REGION_HAS_VARIANT not in graph.edge_types:
        return edge_props
    
    edge_data = graph[EDGE_TYPE_REGION_HAS_VARIANT]
    if not hasattr(edge_data, 'edge_attr') or edge_data.edge_attr is None:
        return edge_props
    
    edge_attr = edge_data.edge_attr
    
    # Find the proportion column index (exact match)
    feature_columns = graph.variant_edge_feature_columns if hasattr(graph, 'variant_edge_feature_columns') else []
    prop_idx = None
    for idx, col in enumerate(feature_columns):
        if col == proportion_column:
            prop_idx = idx
            break
    
    if prop_idx is None:
        return edge_props
    
    for e in range(edge_attr.shape[0]):
        edge_props[e] = edge_attr[e, prop_idx].item()
    
    return edge_props


def _plot_regions(
    ax: plt.Axes,
    region_codes: List[int],
    region_types: List[str],
    shapefiles: Dict[str, gpd.GeoDataFrame],
    centroids: Dict[int, Tuple[float, float]]
):
    """Plot region polygons and centroids."""
    regions_by_type: Dict[str, List[int]] = {}
    for code, rtype in zip(region_codes, region_types):
        if rtype not in regions_by_type:
            regions_by_type[rtype] = []
        regions_by_type[rtype].append(int(code))
    
    for region_type, codes in regions_by_type.items():
        if region_type not in shapefiles:
            continue
        
        gdf = shapefiles[region_type]
        code_col = _get_code_column(region_type)
        
        region_subset = gdf[gdf[code_col].isin(codes)]
        if len(region_subset) > 0:
            region_subset.plot(
                ax=ax,
                color=REGION_FILL_COLOR,
                edgecolor=REGION_EDGE_COLOR,
                linewidth=0.5,
                alpha=0.8
            )
    
    for idx, (x, y) in centroids.items():
        ax.scatter(x, y, s=REGION_CENTROID_SIZE, c=REGION_CENTROID_COLOR, 
                   zorder=5, edgecolors='white', linewidths=0.3)


def _plot_neighbourhood_edges(
    ax: plt.Axes,
    graph,
    centroids: Dict[int, Tuple[float, float]]
):
    """Plot neighbourhood edges between regions."""
    if EDGE_TYPE_NEIGHBOURHOOD not in graph.edge_types:
        return
    
    edge_index = graph[EDGE_TYPE_NEIGHBOURHOOD].edge_index
    if edge_index.numel() == 0:
        return
    
    num_edges = edge_index.shape[1]
    
    for e in range(num_edges):
        src_idx = edge_index[0, e].item()
        dst_idx = edge_index[1, e].item()
        
        if src_idx in centroids and dst_idx in centroids:
            src_x, src_y = centroids[src_idx]
            dst_x, dst_y = centroids[dst_idx]
            
            ax.plot(
                [src_x, dst_x], [src_y, dst_y],
                color=NEIGHBOURHOOD_EDGE_COLOR,
                linewidth=NEIGHBOURHOOD_EDGE_WIDTH,
                alpha=NEIGHBOURHOOD_EDGE_ALPHA,
                zorder=2
            )


def _plot_variants(
    ax: plt.Axes,
    variant_ids: List[str],
    variant_positions: Dict[str, Tuple[float, float]],
    variant_colors: Dict[str, str],
    variants_to_show: List[str],
    variant_proportions: Optional[Dict[str, float]] = None,
    scale_dot_size: bool = False,
    emphasize: Optional[set] = None,
    emphasize_fontsize: Optional[float] = None,
):
    """
    Plot variant dots on the circle.
    
    Args:
        ax: Matplotlib axes
        variant_ids: All variant IDs for iteration
        variant_positions: Dictionary mapping variant ID to position
        variant_colors: Dictionary mapping variant ID to color
        variants_to_show: Variant IDs to actually display
        variant_proportions: Optional dict of variant proportions for scaling
        scale_dot_size: Whether to scale dot size by proportion
    """
    variants_to_show_set = set(variants_to_show)

    # Variants sit on a circle; its centre is the centroid of the positions.
    # Labels are rotated to radiate outward from it so dense arcs stay legible
    # and no label is ever upside-down.
    _pts = list(variant_positions.values())
    _cx = sum(p[0] for p in _pts) / len(_pts) if _pts else 0.0
    _cy = sum(p[1] for p in _pts) / len(_pts) if _pts else 0.0

    for variant_id in variant_ids:
        if variant_id not in variant_positions:
            continue

        if variant_id not in variants_to_show_set:
            continue

        x, y = variant_positions[variant_id]
        color = variant_colors.get(variant_id, '#888888')

        if scale_dot_size and variant_proportions and variant_id in variant_proportions:
            prop = min(max(variant_proportions[variant_id], 0.0), 1.0)
            size = VARIANT_DOT_SIZE_MIN + (VARIANT_DOT_SIZE_MAX - VARIANT_DOT_SIZE_MIN) * prop
        else:
            size = VARIANT_DOT_SIZE_DEFAULT

        ax.scatter(x, y, s=size, c=color,
                   zorder=10, edgecolors='white', linewidths=0.5)

        # Rotate the label to point radially outward from the circle centre;
        # flip it on the left half so it reads left-to-right (never upside-down).
        ang = np.arctan2(y - _cy, x - _cx)
        deg = float(np.degrees(ang))
        off = 6.0
        if -90.0 <= deg <= 90.0:
            rot, ha = deg, 'left'
        else:
            rot, ha = deg + 180.0, 'right'
        # Emphasised variants (e.g. the highlighted lineage in a snapshot) get a
        # larger, bold label so they stand out from the surrounding names.
        emph = bool(emphasize and variant_id in emphasize and emphasize_fontsize)
        ax.annotate(
            variant_id,
            (x, y),
            xytext=(float(np.cos(ang)) * off, float(np.sin(ang)) * off),
            textcoords='offset points',
            fontsize=emphasize_fontsize if emph else VARIANT_LABEL_FONTSIZE,
            fontweight='bold' if emph else 'normal',
            ha=ha,
            va='center',
            rotation=rot,
            rotation_mode='anchor',
            zorder=12 if emph else 11,  # labels in front of dots
        )


def draw_region_variant_edges(
    ax: plt.Axes,
    centroids: Dict[int, Tuple[float, float]],
    variant_positions: Dict[str, Tuple[float, float]],
    edges,
    alpha: float = VARIANT_REGION_EDGE_ALPHA,
):
    """Draw region->variant edges given an explicit edge list.

    `edges`: iterable of (region_idx, variant_id, colour, width). Endpoints are
    the region centroid and the variant's circle position; missing endpoints are
    skipped. Shared by the snapshot view and the prediction-result view.
    """
    for region_idx, variant_id, color, width in edges:
        if region_idx not in centroids or variant_id not in variant_positions:
            continue
        rx, ry = centroids[region_idx]
        vx, vy = variant_positions[variant_id]
        ax.plot([rx, vx], [ry, vy], color=color, linewidth=width, alpha=alpha, zorder=3)


def _plot_variant_region_edges(
    ax: plt.Axes,
    graph,
    centroids: Dict[int, Tuple[float, float]],
    variant_positions: Dict[str, Tuple[float, float]],
    variant_colors: Dict[str, str],
    variants_to_show: List[str],
    scale_width_by_proportion: bool = False,
    proportion_column: str = "proportion"
):
    """Build the snapshot's variant-coloured edge list and draw it."""
    if EDGE_TYPE_REGION_HAS_VARIANT not in graph.edge_types:
        return

    edge_index = graph[EDGE_TYPE_REGION_HAS_VARIANT].edge_index
    if edge_index.numel() == 0:
        return

    variant_ids = graph[NODE_TYPE_VARIANT].variant_ids
    variants_to_show_set = set(variants_to_show)

    edge_proportions = {}
    max_proportion = 1.0
    if scale_width_by_proportion:
        edge_proportions = _get_edge_proportions(graph, proportion_column)
        if edge_proportions:
            max_proportion = max(max(edge_proportions.values()), 0.001)

    mid_width = (VARIANT_REGION_EDGE_WIDTH_MIN + VARIANT_REGION_EDGE_WIDTH_MAX) / 2
    edges = []
    for e in range(edge_index.shape[1]):
        region_idx = edge_index[0, e].item()
        variant_idx = edge_index[1, e].item()
        if variant_idx >= len(variant_ids):
            continue
        variant_id = variant_ids[variant_idx]
        if variant_id not in variants_to_show_set:
            continue
        color = variant_colors.get(variant_id, '#888888')
        if scale_width_by_proportion and e in edge_proportions:
            width = VARIANT_REGION_EDGE_WIDTH_MIN + (VARIANT_REGION_EDGE_WIDTH_MAX - VARIANT_REGION_EDGE_WIDTH_MIN) * (edge_proportions[e] / max_proportion)
        else:
            width = mid_width
        edges.append((region_idx, variant_id, color, width))

    draw_region_variant_edges(ax, centroids, variant_positions, edges)


def _compute_fixed_plot_bounds(
    map_bounds: Tuple[float, float, float, float],
    radius_factor: float = 0.6,
    padding_factor: float = 0.15
) -> Tuple[float, float, float, float]:
    """
    Compute fixed plot bounds that include the variant circle with padding.
    
    Args:
        map_bounds: Tuple of (minx, miny, maxx, maxy) for the map
        radius_factor: Same factor used for variant circle radius
        padding_factor: Additional padding as fraction of total size
    
    Returns:
        Tuple of (xlim_min, xlim_max, ylim_min, ylim_max)
    """
    minx, miny, maxx, maxy = map_bounds
    center_x = (minx + maxx) / 2
    center_y = (miny + maxy) / 2
    
    map_width = maxx - minx
    map_height = maxy - miny
    radius = max(map_width, map_height) * radius_factor
    
    # Total extent includes the variant circle
    total_half_width = radius + map_width * padding_factor
    total_half_height = radius + map_height * padding_factor
    
    # Make it square-ish to avoid distortion
    total_half_size = max(total_half_width, total_half_height)
    
    return (
        center_x - total_half_size,
        center_x + total_half_size,
        center_y - total_half_size,
        center_y + total_half_size
    )


def visualize_graph(
    graph,
    variant_colors: Dict[str, str],
    shapefiles: Dict[str, gpd.GeoDataFrame],
    output_path: Path,
    options: Optional[VisualizationOptions] = None,
    variant_positions: Optional[Dict[str, Tuple[float, float]]] = None,
    fixed_bounds: Optional[Tuple[float, float, float, float]] = None,
    figsize: Tuple[int, int] = (14, 12),
    dpi: int = 150
):
    """
    Visualize a single graph and save to file.
    
    Args:
        graph: HeteroData graph object
        variant_colors: Dictionary mapping variant ID to color (for consistency)
        shapefiles: Dictionary of loaded shapefiles
        output_path: Path to save the visualization
        options: VisualizationOptions for customizing the plot
        variant_positions: Pre-computed variant positions (for fixed positioning)
        fixed_bounds: Fixed plot bounds (xlim_min, xlim_max, ylim_min, ylim_max) for consistent framing
        figsize: Figure size tuple
        dpi: Resolution for saved plot
    """
    if options is None:
        options = VisualizationOptions()
    
    fig, ax = plt.subplots(figsize=figsize)

    region_codes = graph[NODE_TYPE_REGION].region_codes
    region_types = graph[NODE_TYPE_REGION].region_types

    centroids = _build_centroid_cache(region_codes, region_types, shapefiles)

    _plot_regions(ax, region_codes, region_types, shapefiles, centroids)
    _plot_neighbourhood_edges(ax, graph, centroids)

    graph_variant_ids = []
    if hasattr(graph[NODE_TYPE_VARIANT], 'variant_ids'):
        graph_variant_ids = list(graph[NODE_TYPE_VARIANT].variant_ids)

    if options.min_variant_edges > 0:
        edge_counts = _count_variant_edges(graph)
        variants_to_show = [v for v in graph_variant_ids 
                          if edge_counts.get(v, 0) >= options.min_variant_edges]
    else:
        variants_to_show = graph_variant_ids

    map_bounds = _get_map_bounds(shapefiles)
    if options.fixed_variant_positions and variant_positions is not None:
        positions = variant_positions
    else:
        positions = _compute_variant_positions_dynamic(variants_to_show, map_bounds)

    variant_proportions = None
    if options.scale_dot_size_by_proportion:
        variant_proportions = _get_variant_proportions(graph, options.proportion_column)

    _plot_variant_region_edges(
        ax, graph, centroids, positions, variant_colors, variants_to_show,
        scale_width_by_proportion=options.scale_edge_width_by_proportion,
        proportion_column=options.proportion_column
    )

    _plot_variants(
        ax, variants_to_show, positions, variant_colors, variants_to_show,
        variant_proportions=variant_proportions,
        scale_dot_size=options.scale_dot_size_by_proportion
    )

    # Fixed axis limits keep framing consistent across all plots
    if fixed_bounds is not None:
        xlim_min, xlim_max, ylim_min, ylim_max = fixed_bounds
        ax.set_xlim(xlim_min, xlim_max)
        ax.set_ylim(ylim_min, ylim_max)

    ax.set_axis_off()
    ax.set_aspect('equal')

    date_str = graph.date if hasattr(graph, 'date') else 'Unknown'
    holdout_str = " [HOLDOUT]" if hasattr(graph, 'is_holdout') and graph.is_holdout else ""
    ax.set_title(f"Graph: {date_str}{holdout_str}", fontsize=14, fontweight='bold', pad=10)
    
    # Use fixed margins instead of tight_layout to ensure consistent sizing
    plt.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.02)
    
    # Save with fixed bounds (no bbox_inches='tight' to maintain consistency)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=dpi, facecolor='white')
    plt.close()


def visualize_all_weekly_graphs(
    output_dir: Optional[Path] = None,
    options: Optional[VisualizationOptions] = None,
    verbose: bool = True
) -> List[Path]:
    """
    Visualize all weekly graphs and save to output directory.
    
    The output directory will have a suffix based on the enabled options.
    For example: graph_visualisations_scale_edges_min_edges_5
    
    Args:
        output_dir: Base output directory for visualizations
        options: VisualizationOptions for customizing the plots
        verbose: Whether to print progress information
    
    Returns:
        List of paths to saved visualization files
    """
    if options is None:
        options = VisualizationOptions()

    if output_dir is None:
        folder_suffix = options.get_folder_suffix()
        output_dir = GRAPH_VIS_OUTPUT_PATH.parent / f"graph_visualisations_{folder_suffix}"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("Loading shapefiles...")
    shapefiles = _load_shapefiles()

    # Fixed bounds keep framing consistent across all plots
    map_bounds = _get_map_bounds(shapefiles)
    fixed_bounds = _compute_fixed_plot_bounds(map_bounds)
    if verbose:
        print("  Computed fixed plot bounds for consistent framing")

    # Colours must be consistent across all graphs, so scan them all first
    if verbose:
        print("Scanning graphs for variants...")
    all_variant_ids = _collect_all_variants(WEEKLY_GRAPHS_PATH)
    if verbose:
        print(f"  Found {len(all_variant_ids)} unique variants")

    variant_colors = _compute_variant_colors(all_variant_ids)

    # Per-date positions with slot reuse
    positions_per_date = None
    if options.fixed_variant_positions:
        if verbose:
            print("Computing dynamic slot positions (variants get largest gap, slots freed when they leave)...")
        positions_per_date = _compute_variant_positions_fixed_dynamic(
            WEEKLY_GRAPHS_PATH, map_bounds
        )

    graph_files = sorted(WEEKLY_GRAPHS_PATH.glob("graph_*.pt"))
    
    if verbose:
        print(f"\nVisualizing {len(graph_files)} weekly graphs...")
    
    saved_files = []
    
    for i, graph_file in enumerate(graph_files):
        try:
            graph = torch.load(graph_file, weights_only=False)
            date_str = graph.date if hasattr(graph, 'date') else graph_file.stem.replace('graph_', '')
            
            output_path = output_dir / f"graph_{date_str}.png"
            
            # Get positions for this specific date if using fixed mode
            variant_positions = None
            if options.fixed_variant_positions and positions_per_date is not None:
                variant_positions = positions_per_date.get(date_str, {})
            
            visualize_graph(
                graph=graph,
                variant_colors=variant_colors,
                shapefiles=shapefiles,
                output_path=output_path,
                options=options,
                variant_positions=variant_positions,
                fixed_bounds=fixed_bounds
            )
            
            saved_files.append(output_path)
            
            if verbose:
                holdout_str = " [HOLDOUT]" if hasattr(graph, 'is_holdout') and graph.is_holdout else ""
                print(f"  [{i+1}/{len(graph_files)}] {date_str}{holdout_str}")
                
        except Exception as e:
            print(f"Error visualizing {graph_file}: {e}")
            raise
    
    if verbose:
        print(f"\nCompleted! Saved {len(saved_files)} visualizations to {output_dir}")

    if saved_files and options.create_gif:
        gif_path = _create_gif(
            saved_files, 
            output_dir, 
            duration_ms=options.gif_frame_duration_ms,
            verbose=verbose
        )
    
    return saved_files


def create_gif_from_folder(
    input_dir: Path,
    output_path: Optional[Path] = None,
    duration_ms: int = 500,
    verbose: bool = True
) -> Path:
    """
    Create a GIF from existing PNG images in a folder.
    
    Args:
        input_dir: Directory containing PNG images named graph_YYYY-MM-DD.png
        output_path: Path for the output GIF. Defaults to input_dir/graph_animation.gif
        duration_ms: Duration of each frame in milliseconds
        verbose: Whether to print progress
    
    Returns:
        Path to the created GIF file
    """
    input_dir = Path(input_dir)
    
    if not input_dir.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    
    # Find all PNG files sorted by name (date order)
    image_paths = sorted(input_dir.glob("graph_*.png"))
    
    if not image_paths:
        raise ValueError(f"No graph_*.png files found in {input_dir}")
    
    if output_path is None:
        output_path = input_dir / "graph_animation.gif"
    
    return _create_gif(image_paths, output_path.parent, duration_ms, verbose)


def _create_gif(
    image_paths: List[Path],
    output_dir: Path,
    duration_ms: int = 500,
    verbose: bool = True
) -> Path:
    """
    Create an animated GIF from a list of image files.
    
    Args:
        image_paths: List of paths to PNG images (in order)
        output_dir: Directory to save the GIF
        duration_ms: Duration of each frame in milliseconds
        verbose: Whether to print progress
    
    Returns:
        Path to the created GIF file
    """
    if not image_paths:
        return None
    
    if verbose:
        print(f"\nCreating GIF from {len(image_paths)} images...")
    
    images = []
    for img_path in image_paths:
        img = Image.open(img_path)
        # GIF doesn't support RGBA well; flatten onto a white background
        if img.mode == 'RGBA':
            background = Image.new('RGB', img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[3])
            img = background
        elif img.mode != 'RGB':
            img = img.convert('RGB')
        images.append(img)

    gif_path = output_dir / "graph_animation.gif"
    
    images[0].save(
        gif_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0  # 0 means loop forever
    )
    
    if verbose:
        print(f"  GIF saved to: {gif_path}")
    
    return gif_path


# Public aliases for the geometry/layout helpers, reused by the thesis
# prediction-snapshot visualisation (ml_results.variant_prediction.snapshot_maps).
load_shapefiles = _load_shapefiles
build_centroid_cache = _build_centroid_cache
get_map_bounds = _get_map_bounds
compute_variant_positions = _compute_variant_positions_dynamic
compute_fixed_plot_bounds = _compute_fixed_plot_bounds
plot_regions = _plot_regions
plot_variants = _plot_variants
compute_variant_colors = _compute_variant_colors


if __name__ == "__main__":
    """
    Example usage: Visualize all weekly graphs with custom options.
    """
    options = VisualizationOptions(
        scale_edge_width_by_proportion=False,
        min_variant_edges=0,
        fixed_variant_positions=False,
        scale_dot_size_by_proportion=False
    )
    visualize_all_weekly_graphs(options=options, verbose=True)
