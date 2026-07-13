"""
Centralised thesis plotting style: colours, palette, fonts, and save helpers.

One canonical categorical palette (matplotlib ``tab20`` extended with
``tab20b``) backs every figure. ``PRIMARY`` picks four anchor hues from it;
few-series plots use those anchors, differentiated by lighter/darker tones via
``tint``/``shade`` (e.g. a model vs. its LSTM variant). Many-category plots draw
from ``categorical``/``PALETTE`` so the same category reads the same everywhere.

Usage::

    from visualisations_and_calculations.common.style import COLORS, FONT, apply_style, save_figure

    apply_style()          # call once before first plot
    fig, ax = plt.subplots(...)
    ...
    save_figure(fig, OUTPUT_DIR, "my_plot.pdf")
"""

from pathlib import Path

import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

# Canonical categorical palette
# tab20 (20) + tab20b (20) → the single 20–30 colour palette for many-category
# plots. tab20 pairs each hue as (dark, light); the dark hues are the anchors.
_TAB20 = [mcolors.to_hex(c) for c in cm.get_cmap("tab20").colors]
_TAB20B = [mcolors.to_hex(c) for c in cm.get_cmap("tab20b").colors]
PALETTE = (_TAB20 + _TAB20B)[:30]


class COLORS:
    """Thesis colour palette. Data hues are anchored to ``tab20``."""

    # Primary data series (tab20 anchors)
    BLUE       = _TAB20[0]   # primary data (cases, rates, uncapped)
    AMBER      = _TAB20[2]   # secondary data (orange; sequenced, overflow)
    GREEN      = _TAB20[4]   # additional series
    RED        = _TAB20[6]   # alert / emphasis
    PURPLE     = _TAB20[8]   # tertiary
    SKY_BLUE   = _TAB20[1]   # light-blue accent
    BROWN      = _TAB20[10]  # extra highlight hue
    YELLOW     = "#F0E442"   # highlights, sparse use (no pure yellow in tab20)

    # Whole categorical palette; also the rcParams prop_cycle.
    CYCLE = PALETTE

    # Annotation lines
    SUBSIDY     = "#CC8800"  # subsidy milestone lines
    DATASET_END = "#2255AA"  # dataset boundary lines

    # Text / neutral shades
    DARK       = "#333333"  # main text, annotations, default markers
    MID_GRAY   = "#555555"  # secondary text
    LIGHT_GRAY = "#888888"  # de-emphasised text, phase separators
    ERROR_BAR  = "#666666"  # error-bar colour
    NEUTRAL    = "#cccccc"  # muted background series / grid
    OTHER_GRAY = "#b3b3b3"  # "Other" aggregate category

    # Map elements
    MAP_BG       = "#d9d9d9"  # unselected regions
    MAP_BOUNDARY = "#111111"  # state / outer boundaries
    MAP_INNER    = "#ffffff"  # county edges
    MAP_REGION   = "#ffffff"  # region fill (german_regions_overview)

    # Prediction-outcome colours (variant snapshot maps)
    OUTCOME_TP_NEW  = GREEN      # new spread, correctly predicted
    OUTCOME_TP_KEPT = "#8FD9C4"  # existing spread, correctly kept
    OUTCOME_FN_KEPT = YELLOW     # existing spread the model dropped
    OUTCOME_FN_NEW  = AMBER      # new spread the model missed
    OUTCOME_FP      = "#FF0000"  # predicted spread that didn't happen
    DOT_FADE        = "#DDDDDD"  # faded region dots

    # Table elements
    TABLE_HEADER  = BLUE
    TABLE_ALT_ROW = "#dce9f5"
    TABLE_SPACER  = "#f5f5f5"
    TABLE_EDGE    = "#cccccc"

    # Summary box
    SUMMARY_BG   = "#F5F8FC"
    SUMMARY_EDGE = "#CCCCCC"


# Primary anchors & tone helpers
# Four anchors from the palette (blue, orange, green, purple) — the model
# families already use these hues. PRIMARY_LIGHT is each anchor's tab20 light
# partner; tint()/shade() give finer tones.
PRIMARY       = (COLORS.BLUE, COLORS.AMBER, COLORS.GREEN, COLORS.PURPLE)
PRIMARY_LIGHT = (_TAB20[1], _TAB20[3], _TAB20[5], _TAB20[9])

# Sequential / diverging cmaps for quantitative maps (centralised literals).
CMAP_SEQUENTIAL = "OrRd"
CMAP_DIVERGING = "RdYlGn"


def tint(colour, factor: float):
    """Blend *colour* toward white (0 = unchanged, 1 = white)."""
    r, g, b = mcolors.to_rgb(colour)
    return (r + (1 - r) * factor, g + (1 - g) * factor, b + (1 - b) * factor)


def shade(colour, factor: float):
    """Blend *colour* toward black (0 = unchanged, 1 = black)."""
    r, g, b = mcolors.to_rgb(colour)
    return (r * (1 - factor), g * (1 - factor), b * (1 - factor))


def categorical(n: int) -> list:
    """First *n* palette colours (cycles if n > len(PALETTE))."""
    return [PALETTE[i % len(PALETTE)] for i in range(n)]


def categorical_map(keys, *, other_label: str | None = None,
                    other_colour=COLORS.OTHER_GRAY) -> dict:
    """Map each key to a distinct palette colour, in order.

    An ``other_label`` key (if present) gets *other_colour* instead of a palette
    slot, so aggregate "Other" categories stay a consistent neutral grey.
    """
    real = [k for k in keys if k != other_label]
    out = {k: PALETTE[i % len(PALETTE)] for i, k in enumerate(real)}
    if other_label is not None and other_label in keys:
        out[other_label] = other_colour
    return out


# Font-size tiers

class FONT:
    """Font-size presets.  Scripts pick the tier appropriate for their density."""

    # Titles
    TITLE_LARGE  = 18    # standalone / map figures
    TITLE_MEDIUM = 14    # multi-panel subplot titles
    TITLE_SMALL  = 13    # small subplots, graph panels

    # Axis labels
    AXIS_LABEL = 12

    # Tick labels
    TICK_NORMAL = 10
    TICK_SMALL  = 9
    TICK_TINY   = 8

    # Annotations & data labels
    ANNOT_LARGE  = 11
    ANNOT_NORMAL = 10
    ANNOT_SMALL  = 9
    ANNOT_TINY   = 8

    # Legend
    LEGEND = 10

    # Tables
    TABLE_CELL   = 10
    TABLE_HEADER = 9.5


# Miscellaneous constants

GRID_ALPHA = 0.3
DPI = 300


# LaTeX geometry
# Measured from the thesis class/preamble with \the\textwidth / \the\textheight.
# TeX points: 72.27 pt = 1 in. Size figures to the space they occupy in the
# document and \includegraphics{} them at native size (no width=) so matplotlib's
# pt font sizes match the document exactly.
TEXTWIDTH_PT = 398.33858
TEXTHEIGHT_PT = 563.36456
_PT_PER_IN = 72.27

# Thesis body font size (\documentclass[12pt]{...}); matplotlib font.size matches
# it so the FONT tiers land at true document points.
BODY_PT = 12


def figure_size(width_frac: float = 1.0, aspect: float = 0.618,
                width_pt: float = TEXTWIDTH_PT) -> tuple[float, float]:
    """figsize (inches) for a figure spanning ``width_frac`` of \\textwidth.

    ``aspect`` is height/width (default golden ratio). Pair with
    ``\\includegraphics{fig.pdf}`` at native size — no ``width=`` — so the figure
    is not rescaled and matplotlib's pt fonts survive into the document.
    """
    w_in = (width_pt * width_frac) / _PT_PER_IN
    return (w_in, w_in * aspect)


def figure_size_h(height_frac: float = 1.0, aspect: float = 0.618,
                  height_pt: float = TEXTHEIGHT_PT) -> tuple[float, float]:
    """figsize (inches) constrained by height (``height_frac`` of \\textheight).

    Use for tall/full-page figures where height is the binding dimension.
    ``aspect`` is height/width.
    """
    h_in = (height_pt * height_frac) / _PT_PER_IN
    return (h_in / aspect, h_in)


# Global style application

def apply_style() -> None:
    """Apply thesis rcParams defaults.  Call once before creating figures."""
    plt.rcParams.update({
        "figure.dpi":        DPI,
        "savefig.dpi":       DPI,
        "savefig.bbox":      "tight",
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         False,        # scripts add grid selectively
        "axes.titleweight":  "bold",
        "axes.prop_cycle":   plt.cycler(color=COLORS.CYCLE),
        "legend.framealpha": 0.9,
        # Font sizes in true document points. font.size = thesis body pt so the
        # FONT tiers (and any pt value) render at that size — provided the figure
        # is included at native size, not rescaled. Tiers stay the source of truth
        # for the named roles below.
        "font.size":         BODY_PT,
        "axes.titlesize":    FONT.TITLE_MEDIUM,
        "axes.labelsize":    FONT.AXIS_LABEL,
        "xtick.labelsize":   FONT.TICK_NORMAL,
        "ytick.labelsize":   FONT.TICK_NORMAL,
        "legend.fontsize":   FONT.LEGEND,
    })


# Save helper

def save_figure(
    fig,
    output_dir: Path,
    filename: str,
    dpi: int = DPI,
    show: bool = False,
) -> Path:
    """Save *fig* as both PDF and PNG to *output_dir*, creating dirs as needed.

    The *filename* determines the primary format.  A sibling file in the other
    format (PDF↔PNG) is always saved alongside it.  Returns the primary path.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(filename).stem
    primary_path = output_dir / filename
    fig.savefig(primary_path, dpi=dpi, bbox_inches="tight")
    print(f"Saved to: {primary_path}")

    ext = Path(filename).suffix.lower()
    sibling_ext = ".png" if ext == ".pdf" else ".pdf"
    sibling_path = output_dir / f"{stem}{sibling_ext}"
    fig.savefig(sibling_path, dpi=dpi, bbox_inches="tight")
    print(f"Saved to: {sibling_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)
    return primary_path
