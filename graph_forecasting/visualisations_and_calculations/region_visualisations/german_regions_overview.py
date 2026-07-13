"""
Visualize all German region types: Counties, SPRs (RORs), and LMRs (AMRs).

Creates a 3-panel figure showing each region type with their boundaries.
Prints the count of each region type to console.
"""

import geopandas as gpd
import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    PROJECT_ROOT,
    AMR_SHAPEFILE_PATH,
    ROR_SHAPEFILE_PATH,
    IMAGES_BASE_PATH,
)

from visualisations_and_calculations.common.style import (
    COLORS, FONT, GRID_ALPHA, apply_style, save_figure,
)

apply_style()

# Use VG250_KRS (Kreise) from official VG250 dataset - direct county level
VG250_PATH = PROJECT_ROOT / "data" / "input" / "maps" / "vg250_01-01.gk3.shape.ebenen" / "vg250_ebenen_0101"
COUNTY_SHAPEFILE_PATH = VG250_PATH / "VG250_KRS.shp"

IMAGES_PATH = IMAGES_BASE_PATH / "german_regions"


def load_shapefiles():
    """Load and prepare all shapefiles with standardized code columns."""
    county = gpd.read_file(COUNTY_SHAPEFILE_PATH)

    # AGS is a 5-digit county code
    county['_COUNTY_CODE'] = county['AGS'].astype(str).str[:5].astype(int)

    # Reproject to match the other shapefiles (EPSG:25832 - UTM 32N)
    amr = gpd.read_file(AMR_SHAPEFILE_PATH)
    target_crs = amr.crs
    county = county.to_crs(target_crs)
    
    amr['_AMR_CODE'] = amr['SN_AMR'].astype(int)
    
    ror = gpd.read_file(ROR_SHAPEFILE_PATH)
    ror['_ROR_CODE'] = ror['SN_ROR'].astype(int)
    
    return {
        "county": county,
        "amr": amr,
        "ror": ror,
    }


def plot_german_regions(
    output_filename: str = "german_regions_overview.pdf",
    figsize: tuple = (15, 6),
    dpi: int = 300,
    show_plot: bool = False,
) -> Path:
    """
    Create a 3-panel visualization showing Counties, SPRs, and LMRs.
    
    Args:
        output_filename: Output filename
        figsize: Figure size
        dpi: Resolution
        show_plot: Whether to display the plot
    
    Returns:
        Path to saved figure
    """
    print("Loading shapefiles...")
    shapefiles = load_shapefiles()

    n_counties = shapefiles['county']['_COUNTY_CODE'].nunique()
    n_rors = shapefiles['ror']['_ROR_CODE'].nunique()
    n_amrs = shapefiles['amr']['_AMR_CODE'].nunique()
    
    print("GERMAN REGION COUNTS")
    print(f"Counties (Landkreise):                                    {n_counties}")
    print(f"LMRs (Arbeitsmarktregionen / Labour Market Regions):      {n_amrs}")
    print(f"SPRs (Raumordnungsregionen / Spatial Planning Regions):   {n_rors}")

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    region_color = COLORS.MAP_REGION
    boundary_color = COLORS.DARK

    ax1 = axes[0]
    shapefiles['county'].plot(
        ax=ax1,
        color=region_color,
        edgecolor=boundary_color,
        linewidth=0.5,
        alpha=0.7,
    )
    ax1.set_title("Counties", fontsize=FONT.TITLE_LARGE, fontweight='bold')
    ax1.set_axis_off()
    
    ax2 = axes[1]
    shapefiles['amr'].plot(
        ax=ax2,
        color=region_color,
        edgecolor=boundary_color,
        linewidth=0.5,
        alpha=0.7,
    )
    ax2.set_title("LMRs", fontsize=FONT.TITLE_LARGE, fontweight='bold')
    ax2.set_axis_off()
    
    ax3 = axes[2]
    shapefiles['ror'].plot(
        ax=ax3,
        color=region_color,
        edgecolor=boundary_color,
        linewidth=0.5,
        alpha=0.7,
    )
    ax3.set_title("SPRs", fontsize=FONT.TITLE_LARGE, fontweight='bold')
    ax3.set_axis_off()
    
    plt.tight_layout()
    
    return save_figure(fig, IMAGES_PATH, output_filename, dpi, show_plot)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Visualize German region types")
    parser.add_argument('--output', type=str, default='german_regions_overview.pdf', 
                        help='Output filename')
    parser.add_argument('--show', action='store_true', help='Show plot interactively')
    
    args = parser.parse_args()
    
    plot_german_regions(
        output_filename=args.output,
        show_plot=args.show,
    )

