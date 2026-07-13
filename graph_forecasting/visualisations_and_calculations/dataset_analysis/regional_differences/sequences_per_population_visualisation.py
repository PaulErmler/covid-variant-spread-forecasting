"""
Sequences per population: bar charts at state and SPR (ROR) level.

Two separate figures:
  - sequences_per_population_states.pdf — sequences per 100k inhabitants
    for each federal state (16 bars).
  - sequences_per_population_sprs.pdf — sequences per 100k inhabitants
    for each Spatial Planning Region (SPR / Raumordnungsregion, 96 bars).

Bars are sorted in descending order within each plot.  A horizontal
reference line marks the corresponding national mean
(total sequences in that aggregation / total population).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from config import (
    VARIANT_AGGREGATED_DIR,
    STATE_AGGREGATED_VARIANT_DATA_FILENAME,
    ROR_AGGREGATED_VARIANT_DATA_FILENAME,
    REGION_FEATURES_OUTPUT_PATH,
    STATE_REGION_FEATURES_OUTPUT_FILENAME,
    ROR_REGION_FEATURES_OUTPUT_FILENAME,
    REGION_MAPPING_CSV_PATH,
    IMAGES_BASE_PATH,
    GRAPH_START_DATE,
    GRAPH_END_DATE,
    CALENDAR_YEAR_WEEK_COL,
)
from visualisations_and_calculations.common.states import (
    TOP_SEQ_STATES,
    TOP_SEQ_STATE_BASE_COLOR,
)
from visualisations_and_calculations.common.style import (
    COLORS, FONT, GRID_ALPHA, apply_style, save_figure,
)

apply_style()

IMAGES_PATH = (
    IMAGES_BASE_PATH
    / "dataset_analysis"
    / "regional_differences"
    / "sequences_per_population"
)

PER_CAPITA_UNIT = 100_000  # bars expressed as sequences per 100k inhabitants

# Per-state colour scheme for the SPR chart.  Each highlighted state gets a
# distinct solid colour; the highlight set is the four federal states with
# the highest sequencing density (TOP_SEQ_STATES: NRW, RLP, BW, BY).
HIGHLIGHTED_STATE_COLOR: dict[str, str] = {
    # German state name -> bar/legend colour
    name: TOP_SEQ_STATE_BASE_COLOR[state_id]
    for state_id, (name, _rors) in TOP_SEQ_STATES.items()
}

OTHER_SPR_COLOR = COLORS.LIGHT_GRAY
MEAN_LINE_COLOR = COLORS.DARK


# Data loading

def _filter_timeframe(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        (df[CALENDAR_YEAR_WEEK_COL] >= GRAPH_START_DATE)
        & (df[CALENDAR_YEAR_WEEK_COL] <= GRAPH_END_DATE)
    ]


def load_state_breakdown() -> pd.DataFrame:
    """Sequences and population per federal state."""
    variants = _filter_timeframe(
        pd.read_csv(VARIANT_AGGREGATED_DIR / STATE_AGGREGATED_VARIANT_DATA_FILENAME)
    )
    seq = (
        variants.groupby(["region", "region_name"])["count"]
        .sum()
        .reset_index()
        .rename(columns={"region": "state_id", "count": "sequences"})
    )
    pop = (
        pd.read_csv(
            REGION_FEATURES_OUTPUT_PATH / STATE_REGION_FEATURES_OUTPUT_FILENAME,
            usecols=["state_id", "total_pop"],
        )
        .drop_duplicates()
    )
    return seq.merge(pop, on="state_id", how="left")


def load_ror_breakdown() -> pd.DataFrame:
    """Sequences and population per Spatial Planning Region (ROR / SPR)."""
    variants = _filter_timeframe(
        pd.read_csv(VARIANT_AGGREGATED_DIR / ROR_AGGREGATED_VARIANT_DATA_FILENAME)
    )
    seq = (
        variants.groupby(["region", "region_name"])["count"]
        .sum()
        .reset_index()
        .rename(columns={"region": "ROR_CODE", "count": "sequences"})
    )
    pop = (
        pd.read_csv(
            REGION_FEATURES_OUTPUT_PATH / ROR_REGION_FEATURES_OUTPUT_FILENAME,
            usecols=["ROR_CODE", "total_pop"],
        )
        .drop_duplicates()
    )
    # SPRs nest within states; pick the (single) state per ROR via the mapping.
    mapping = pd.read_csv(
        REGION_MAPPING_CSV_PATH,
        usecols=["ROR_CODE", "STATE_NAME"],
    ).drop_duplicates()
    ror_to_state = (
        mapping.groupby("ROR_CODE")["STATE_NAME"].first().reset_index()
    )
    return seq.merge(pop, on="ROR_CODE", how="left").merge(
        ror_to_state, on="ROR_CODE", how="left",
    )


# Plotting

def _draw_bar_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    *,
    color,
    annotate: bool,
    xlabel: str,
    extra_legend_handles: list | None = None,
    mean_line_color: str = COLORS.RED,
) -> None:
    """Render a sorted bar chart of *sequences per PER_CAPITA_UNIT inhabitants*.

    *df* must contain `region_name`, `sequences`, and `total_pop`.
    *color* may be a single colour, a sequence of colours aligned with the
    sorted bars, or a callable that maps a sorted-row mapping to a colour.
    """
    df = df.copy()
    df["per_capita"] = df["sequences"] / df["total_pop"] * PER_CAPITA_UNIT
    df = df.sort_values("per_capita", ascending=False).reset_index(drop=True)

    x = np.arange(len(df))
    if callable(color):
        bar_colors = [color(idx, row) for idx, row in df.iterrows()]
    else:
        bar_colors = color
    ax.bar(x, df["per_capita"], color=bar_colors, edgecolor=COLORS.DARK, linewidth=0.4)

    national_mean = df["sequences"].sum() / df["total_pop"].sum() * PER_CAPITA_UNIT
    ax.axhline(
        national_mean,
        color=mean_line_color, linestyle="--", linewidth=1.2,
        label=f"Mean ({national_mean:,.0f}/100k)",
    )

    ax.set_ylabel(
        f"Sequences per {PER_CAPITA_UNIT:,} inhabitants",
        fontsize=FONT.AXIS_LABEL,
    )
    ax.set_xlabel(xlabel, fontsize=FONT.AXIS_LABEL)
    ax.set_xticks(x)
    label_fs = FONT.TICK_NORMAL if annotate else FONT.TICK_TINY
    ax.set_xticklabels(
        df["region_name"], rotation=90, ha="center", fontsize=label_fs,
    )
    ax.tick_params(axis="y", labelsize=FONT.TICK_SMALL)
    ax.set_xlim(-0.6, len(df) - 0.4)
    ax.set_ylim(0, df["per_capita"].max() * 1.18)
    ax.yaxis.grid(True, linestyle="--", alpha=GRID_ALPHA)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    if extra_legend_handles:
        for h in extra_legend_handles:
            handles.append(h)
            labels.append(h.get_label())
    ax.legend(handles, labels, loc="upper right", fontsize=FONT.LEGEND)

    if annotate:
        for xi, val in zip(x, df["per_capita"]):
            ax.text(
                xi, val, f"{val:,.0f}",
                ha="center", va="bottom",
                fontsize=FONT.ANNOT_SMALL, color=COLORS.DARK,
            )


def plot_state_chart(
    state_df: pd.DataFrame,
    *,
    output_filename: str = "sequences_per_population_states.pdf",
    show_plot: bool = False,
) -> Path:
    """Bar chart of sequences per 100k inhabitants per federal state."""
    fig, ax = plt.subplots(figsize=(14, 6))
    _draw_bar_panel(
        ax, state_df,
        color=COLORS.BLUE, annotate=True,
        xlabel="Federal state (sorted by sequences per 100k)",
    )
    fig.tight_layout()
    return save_figure(fig, IMAGES_PATH, output_filename, show=show_plot)


def plot_spr_chart(
    ror_df: pd.DataFrame,
    *,
    output_filename: str = "sequences_per_population_sprs.pdf",
    show_plot: bool = False,
) -> Path:
    """Bar chart of sequences per 100k inhabitants per Spatial Planning Region.

    Each highlighted federal state in ``HIGHLIGHTED_STATE_COLOR`` gets its
    own solid colour; non-highlighted SPRs are plotted in light grey.
    """
    def _color_for(_idx, row):
        return HIGHLIGHTED_STATE_COLOR.get(row["STATE_NAME"], OTHER_SPR_COLOR)

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=color, label=name)
        for name, color in HIGHLIGHTED_STATE_COLOR.items()
    ]
    legend_handles.append(
        plt.Rectangle((0, 0), 1, 1, color=OTHER_SPR_COLOR, label="Other SPRs")
    )

    fig, ax = plt.subplots(figsize=(18, 7))
    _draw_bar_panel(
        ax, ror_df,
        color=_color_for, annotate=False,
        xlabel="Spatial Planning Region (sorted by sequences per 100k)",
        extra_legend_handles=legend_handles,
        mean_line_color=MEAN_LINE_COLOR,
    )
    fig.tight_layout()
    return save_figure(fig, IMAGES_PATH, output_filename, show=show_plot)


# Stats summary

def write_stats(
    state_df: pd.DataFrame,
    ror_df: pd.DataFrame,
    *,
    filename: str = "sequences_per_population_stats.md",
) -> Path:
    IMAGES_PATH.mkdir(parents=True, exist_ok=True)
    out = IMAGES_PATH / filename

    def _summary(df: pd.DataFrame, label: str) -> list[str]:
        d = df.copy()
        d["per_capita"] = d["sequences"] / d["total_pop"] * PER_CAPITA_UNIT
        d = d.sort_values("per_capita", ascending=False)
        national = d["sequences"].sum() / d["total_pop"].sum() * PER_CAPITA_UNIT
        lines = [
            f"## {label}",
            "",
            f"- Total sequences (this aggregation): {int(d['sequences'].sum()):,}",
            f"- Total population: {int(d['total_pop'].sum()):,}",
            f"- National mean: {national:,.1f} sequences per {PER_CAPITA_UNIT:,}",
            f"- Top region: **{d.iloc[0]['region_name']}** "
            f"({d.iloc[0]['per_capita']:,.0f}/100k, "
            f"{int(d.iloc[0]['sequences']):,} sequences)",
            f"- Bottom region: **{d.iloc[-1]['region_name']}** "
            f"({d.iloc[-1]['per_capita']:,.0f}/100k, "
            f"{int(d.iloc[-1]['sequences']):,} sequences)",
            f"- Top/bottom ratio: "
            f"{d.iloc[0]['per_capita'] / d.iloc[-1]['per_capita']:.1f}×",
            "",
        ]
        return lines

    lines: list[str] = ["# Sequences per Population — Summary", ""]
    lines += _summary(state_df, "Federal States")
    lines += _summary(ror_df, "Spatial Planning Regions (SPR)")

    out.write_text("\n".join(lines))
    print(f"Saved: {out}")
    return out


# Entry point

def main(show_plot: bool = False) -> None:
    print("Loading state-level sequence and population data ...")
    state_df = load_state_breakdown()
    print(f"  {len(state_df)} states.")

    print("Loading SPR-level sequence and population data ...")
    ror_df = load_ror_breakdown()
    print(f"  {len(ror_df)} SPRs.")

    print("Plotting state-level sequences-per-population bar chart ...")
    plot_state_chart(state_df, show_plot=show_plot)
    print("Plotting SPR-level sequences-per-population bar chart ...")
    plot_spr_chart(ror_df, show_plot=show_plot)
    write_stats(state_df, ror_df)


if __name__ == "__main__":
    main()
