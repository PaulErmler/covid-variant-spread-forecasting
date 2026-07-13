"""
Map visualisation of cross-state LMR (AMR) and SPR (ROR) conflicts.

Two-panel figure:
  Left  — Germany with cross-state LMRs highlighted, one colour per region.
  Right — Germany with cross-state SPRs highlighted, one colour per region.

State boundaries are overlaid in both panels to make the cross-state nature
of the highlighted regions immediately visible.
"""

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    COUNTY_SHAPEFILE_PATH,
    STATE_SHAPEFILE_PATH,
    REGION_MAPPING_CSV_PATH,
    COUNTY_CODE,
    AMR_CODE,
    AMR_NAME,
    ROR_CODE,
    ROR_NAME,
    STATE_CODE,
    IMAGES_BASE_PATH,
)
from visualisations_and_calculations.common.style import (
    COLORS, FONT, GRID_ALPHA, PALETTE, apply_style, save_figure,
)

apply_style()

IMAGES_PATH = IMAGES_BASE_PATH / "cross_state_regions"

def _palette_color(i: int):
    """Colour i from the shared categorical palette."""
    return PALETTE[i % len(PALETTE)]


def load_data():
    region_mapping = pd.read_csv(REGION_MAPPING_CSV_PATH)
    for col in [COUNTY_CODE, AMR_CODE, ROR_CODE]:
        if col in region_mapping.columns:
            region_mapping[col] = pd.to_numeric(region_mapping[col], errors="coerce")

    county_gdf = gpd.read_file(COUNTY_SHAPEFILE_PATH)
    county_gdf["COUNTY_CODE"] = (county_gdf["SN_KRG"].astype(int) // 1000).astype(int)

    state_gdf = gpd.read_file(STATE_SHAPEFILE_PATH)
    if "GF" in state_gdf.columns:
        if 9 in state_gdf["GF"].values:
            state_gdf = state_gdf[state_gdf["GF"] == 9]
        elif 4 in state_gdf["GF"].values:
            state_gdf = state_gdf[state_gdf["GF"] == 4]

    state_gdf = state_gdf.to_crs(county_gdf.crs)
    return region_mapping, county_gdf, state_gdf


def find_cross_state_codes(region_mapping: pd.DataFrame, region_code_col: str) -> list:
    """Return sorted list of region codes whose counties span more than one state."""
    cross = [
        code
        for code, grp in region_mapping.groupby(region_code_col)
        if grp[STATE_CODE].dropna().nunique() > 1
    ]
    return sorted(cross)


def _draw_panel(
    ax: plt.Axes,
    county_gdf: gpd.GeoDataFrame,
    state_gdf: gpd.GeoDataFrame,
    region_mapping: pd.DataFrame,
    region_code_col: str,
    region_name_col: str,
    region_prefix: str,
    title: str,
) -> None:
    cross_codes = find_cross_state_codes(region_mapping, region_code_col)
    color_map = {
        code: _palette_color(i) for i, code in enumerate(cross_codes)
    }

    county_to_region = dict(zip(region_mapping[COUNTY_CODE], region_mapping[region_code_col]))
    region_to_name = (
        region_mapping[[region_code_col, region_name_col]]
        .drop_duplicates(subset=[region_code_col])
        .set_index(region_code_col)[region_name_col]
        .to_dict()
    )

    gdf = county_gdf.copy()
    gdf["region_code"] = gdf["COUNTY_CODE"].map(county_to_region)
    gdf["is_conflict"] = gdf["region_code"].isin(cross_codes)

    gdf[~gdf["is_conflict"]].plot(
        ax=ax,
        color=COLORS.MAP_BG,
        edgecolor=COLORS.MAP_INNER,
        linewidth=0.25,
    )

    # One pass per region to control colour
    for code in cross_codes:
        gdf[gdf["region_code"] == code].plot(
            ax=ax,
            color=color_map[code],
            edgecolor=COLORS.MAP_INNER,
            linewidth=0.25,
        )

    state_gdf.boundary.plot(ax=ax, color=COLORS.MAP_BOUNDARY, linewidth=1.3, zorder=3)

    ax.set_title(title, fontsize=FONT.TITLE_MEDIUM, fontweight="bold", pad=8)
    ax.set_axis_off()

    handles = [
        mpatches.Patch(
            facecolor=color_map[code],
            edgecolor=COLORS.DARK,
            linewidth=0.5,
            label=f"{region_prefix}\u00a0{int(code)}\u00a0\u2013\u00a0{region_to_name.get(code, '')}",
        )
        for code in cross_codes
    ]

    ax.legend(
        handles=handles,
        loc="lower left",
        fontsize=FONT.TICK_SMALL,
        title="Cross-state regions",
        title_fontsize=FONT.TABLE_CELL,
        frameon=True,
        framealpha=0.92,
        ncol=1,
        handlelength=1.2,
        handleheight=1.0,
        borderpad=0.6,
    )


def plot_cross_state_map(
    output_filename: str = "cross_state_region_conflicts.pdf",
    figsize: tuple = (14, 8),
    dpi: int = 300,
    show_plot: bool = False,
) -> Path:
    """
    Create a two-panel map showing cross-state LMR and SPR conflicts.

    Args:
        output_filename: Output filename (saved to thesis images and plots dir).
        figsize: Figure size in inches.
        dpi: Output resolution.
        show_plot: Whether to display the plot interactively.

    Returns:
        Path to the saved figure.
    """
    print("Loading shapefiles and region mapping...")
    region_mapping, county_gdf, state_gdf = load_data()

    n_lmr = len(find_cross_state_codes(region_mapping, AMR_CODE))
    n_spr = len(find_cross_state_codes(region_mapping, ROR_CODE))
    print(f"  Cross-state LMRs: {n_lmr}  |  Cross-state SPRs: {n_spr}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    _draw_panel(
        ax=ax1,
        county_gdf=county_gdf,
        state_gdf=state_gdf,
        region_mapping=region_mapping,
        region_code_col=AMR_CODE,
        region_name_col=AMR_NAME,
        region_prefix="LMR",
        title=f"Cross-State LMRs\n({n_lmr} of 223 Labour Market Regions)",
    )

    _draw_panel(
        ax=ax2,
        county_gdf=county_gdf,
        state_gdf=state_gdf,
        region_mapping=region_mapping,
        region_code_col=ROR_CODE,
        region_name_col=ROR_NAME,
        region_prefix="SPR",
        title=f"Cross-State SPRs\n({n_spr} of 96 Spatial Planning Regions)",
    )

    plt.tight_layout()

    return save_figure(fig, IMAGES_PATH, output_filename, dpi, show_plot)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Map visualisation of cross-state LMR / SPR conflicts."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="cross_state_region_conflicts.pdf",
        help="Output filename.",
    )
    parser.add_argument("--show", action="store_true", help="Show plot interactively.")
    args = parser.parse_args()

    plot_cross_state_map(output_filename=args.output, show_plot=args.show)
