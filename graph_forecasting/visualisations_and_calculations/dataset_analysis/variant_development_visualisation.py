"""
Variant development over time: stacked area charts of variant proportions
and absolute weekly sequence counts.

Eight outputs (proportion-based + absolute-count versions):
  1-4. National / highlighted / state grid / state grid+cases (proportions).
  5-8. Same four plots with raw weekly sequence counts (absolute_counts/).

Output: variant_development_*.pdf in the variant_development/ folder,
        plus absolute-count variants in variant_development/absolute_counts/.
"""

import argparse
import sys
import textwrap
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    CALENDAR_YEAR_WEEK_COL,
    COUNTRY_AGGREGATED_VARIANT_DATA_FILENAME,
    COUNTRY_REGION_FEATURES_OUTPUT_FILENAME,
    GRAPH_END_DATE,
    GRAPH_START_DATE,
    PHASES_CSV_PATH,
    REGION_FEATURES_OUTPUT_PATH,
    ROR_AGGREGATED_VARIANT_DATA_FILENAME,
    ROR_REGION_FEATURES_OUTPUT_FILENAME,
    STATE_AGGREGATED_VARIANT_DATA_FILENAME,
    STATE_REGION_FEATURES_OUTPUT_FILENAME,
    IMAGES_BASE_PATH,
    VARIANT_AGGREGATED_DIR,
)
from visualisations_and_calculations.common.plotting import format_month_axis
from visualisations_and_calculations.common.state_names import to_english_state
from visualisations_and_calculations.common.style import (
    COLORS,
    FONT,
    GRID_ALPHA,
    apply_style,
    categorical,
    categorical_map,
    save_figure,
)

apply_style()

IMAGES_PATH = IMAGES_BASE_PATH / "dataset_analysis" / "variant_development"
IMAGES_PATH_ABSOLUTE = IMAGES_PATH / "absolute_counts"
TOP_N_VARIANTS = 30
HIGHLIGHT_N = 8

HOLDOUT_START_DATE = datetime.fromisocalendar(2022, 22, 1)  # Phase 8 start
DATASET_END_DATE = datetime.fromisocalendar(2023, 12, 1)    # GRAPH_END_DATE

# WHO common names for major variants (used in highlighted legend)
WHO_NAMES: dict[str, str] = {
    "B.1.1.7": "Alpha",
    "BA.1.1": "Beta BA.1.1",
    "B.1.617.2": "Delta",
    "BA.1": "Omicron BA.1",
    "BA.2": "Omicron BA.2",
    "BA.5": "Omicron BA.5",
    "BA.5.1": "Omicron BA.5.1",
    "BA.5.2": "Omicron BA.5.2",
    "BA.5.2.1": "Omicron BA.5.2.1",
}


# Helpers

def _yearweek_to_date(yw: str) -> datetime:
    """Convert 'YYYY-WW' string to the Monday of that ISO week."""
    year_str, week_str = yw.split("-")
    return datetime.fromisocalendar(int(year_str), int(week_str), 1)


def _variant_label(lineage: str) -> str:
    """Return 'lineage (WHO name)' if a WHO name exists, else just lineage."""
    who = WHO_NAMES.get(lineage)
    return f"{lineage} ({who})" if who else lineage


def _draw_milestone_lines(ax: plt.Axes, *, label_holdout: bool = False) -> None:
    """Draw vertical lines for holdout start and dataset end."""
    ax.axvline(
        x=HOLDOUT_START_DATE, color=COLORS.RED,
        linestyle="--", linewidth=1.2, alpha=0.8,
    )
    if label_holdout:
        ax.text(
            HOLDOUT_START_DATE, ax.get_ylim()[1] * 0.97,
            " Holdout start", color=COLORS.RED,
            fontsize=FONT.TITLE_MEDIUM, fontweight="bold",
            va="top", ha="left",
        )
    ax.axvline(
        x=DATASET_END_DATE, color=COLORS.DATASET_END,
        linestyle="--", linewidth=1.2, alpha=0.8,
    )


def _apply_enhanced_style(ax: plt.Axes) -> None:
    """Add full grid on both axes and a frame (all 4 spines visible)."""
    ax.grid(True, axis="both", alpha=GRID_ALPHA, linestyle="--")
    for spine in ax.spines.values():
        spine.set_visible(True)


# Data loading

def _filter_timeframe(df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows within GRAPH_START_DATE .. GRAPH_END_DATE (string compare)."""
    return df[
        (df[CALENDAR_YEAR_WEEK_COL] >= GRAPH_START_DATE)
        & (df[CALENDAR_YEAR_WEEK_COL] <= GRAPH_END_DATE)
    ]


def load_country_data() -> pd.DataFrame:
    """Load country-level aggregated variant data, filtered and with date col."""
    path = VARIANT_AGGREGATED_DIR / COUNTRY_AGGREGATED_VARIANT_DATA_FILENAME
    df = _filter_timeframe(pd.read_csv(path))
    df["date"] = df[CALENDAR_YEAR_WEEK_COL].apply(_yearweek_to_date)
    return df


def load_state_data() -> pd.DataFrame:
    """Load state-level aggregated variant data, filtered and with date col."""
    path = VARIANT_AGGREGATED_DIR / STATE_AGGREGATED_VARIANT_DATA_FILENAME
    df = _filter_timeframe(pd.read_csv(path))
    df["date"] = df[CALENDAR_YEAR_WEEK_COL].apply(_yearweek_to_date)
    return df


def load_weekly_cases() -> pd.DataFrame:
    """Load weekly COVID-19 case counts (7-day sum, one row per week).

    Returns DataFrame with columns: ``week`` (str "YYYY-WW") and ``date``
    (datetime) and ``cases`` (float).
    """
    path = REGION_FEATURES_OUTPUT_PATH / COUNTRY_REGION_FEATURES_OUTPUT_FILENAME
    df = pd.read_csv(
        path, usecols=["isSunday", "year-week", "newly_infected_7d_sum"],
    )
    df = df[df["isSunday"] == 1].copy()
    df = df.rename(columns={"year-week": "week", "newly_infected_7d_sum": "cases"})
    df = df[(df["week"] >= GRAPH_START_DATE) & (df["week"] <= GRAPH_END_DATE)]
    df["date"] = df["week"].apply(_yearweek_to_date)
    return df[["week", "date", "cases"]].sort_values("date").reset_index(drop=True)


def load_state_weekly_cases() -> pd.DataFrame:
    """Load weekly COVID-19 case counts per state, normalised by population.

    Returns DataFrame with columns: ``state_id`` (int), ``week`` (str),
    ``date`` (datetime), ``cases`` (float), ``cases_per_pop`` (float).
    """
    path = REGION_FEATURES_OUTPUT_PATH / STATE_REGION_FEATURES_OUTPUT_FILENAME
    df = pd.read_csv(
        path,
        usecols=[
            "state_id", "isSunday", "year-week",
            "newly_infected_7d_sum", "total_pop",
        ],
    )
    df = df[df["isSunday"] == 1].copy()
    df = df.rename(columns={
        "year-week": "week",
        "newly_infected_7d_sum": "cases",
    })
    df = df[(df["week"] >= GRAPH_START_DATE) & (df["week"] <= GRAPH_END_DATE)]
    df["date"] = df["week"].apply(_yearweek_to_date)
    df["cases_per_pop"] = df["cases"] / df["total_pop"]
    return (
        df[["state_id", "week", "date", "cases", "cases_per_pop"]]
        .sort_values(["state_id", "date"])
        .reset_index(drop=True)
    )


def load_state_populations() -> dict[int, float]:
    """Return a mapping of state_id -> total_pop (one value per state)."""
    path = REGION_FEATURES_OUTPUT_PATH / STATE_REGION_FEATURES_OUTPUT_FILENAME
    df = pd.read_csv(path, usecols=["state_id", "total_pop"])
    return df.drop_duplicates().set_index("state_id")["total_pop"].to_dict()


def load_ror_data() -> pd.DataFrame:
    """Load ROR (SPR) level aggregated variant data, filtered and with date col."""
    path = VARIANT_AGGREGATED_DIR / ROR_AGGREGATED_VARIANT_DATA_FILENAME
    df = _filter_timeframe(pd.read_csv(path))
    df["date"] = df[CALENDAR_YEAR_WEEK_COL].apply(_yearweek_to_date)
    return df


def load_ror_weekly_cases() -> pd.DataFrame:
    """Load weekly COVID-19 case counts per ROR (SPR), normalised by population.

    Returns DataFrame with columns: ``ror_code`` (int), ``week`` (str),
    ``date`` (datetime), ``cases`` (float), ``cases_per_pop`` (float).
    """
    path = REGION_FEATURES_OUTPUT_PATH / ROR_REGION_FEATURES_OUTPUT_FILENAME
    df = pd.read_csv(
        path,
        usecols=[
            "ROR_CODE", "isSunday", "year-week",
            "newly_infected_7d_sum", "total_pop",
        ],
    )
    df = df[df["isSunday"] == 1].copy()
    df = df.rename(columns={
        "ROR_CODE": "ror_code",
        "year-week": "week",
        "newly_infected_7d_sum": "cases",
    })
    df = df[(df["week"] >= GRAPH_START_DATE) & (df["week"] <= GRAPH_END_DATE)]
    df["date"] = df["week"].apply(_yearweek_to_date)
    df["cases_per_pop"] = df["cases"] / df["total_pop"]
    return (
        df[["ror_code", "week", "date", "cases", "cases_per_pop"]]
        .sort_values(["ror_code", "date"])
        .reset_index(drop=True)
    )


# Data preparation

def get_top_variants(df: pd.DataFrame, top_n: int = TOP_N_VARIANTS) -> list[str]:
    """Return the *top_n* lineage names ranked by total sequence count."""
    totals = df.groupby("lineage")["count"].sum().sort_values(ascending=False)
    return totals.head(top_n).index.tolist()


def build_pivot(df: pd.DataFrame, variants: list[str]) -> pd.DataFrame:
    """Pivot table: index=date, columns=variant (ordered), values=count."""
    subset = df[df["lineage"].isin(variants)]
    pivot = subset.pivot_table(
        index="date", columns="lineage", values="count", fill_value=0,
    )
    return pivot.reindex(columns=variants, fill_value=0).sort_index()


def normalize_pivot(pivot: pd.DataFrame, total_sequences: int) -> pd.DataFrame:
    """Divide all values by *total_sequences* to get proportions."""
    return pivot / total_sequences


def normalize_pivot_per_week(pivot: pd.DataFrame) -> pd.DataFrame:
    """Normalise each row (week) so values sum to 1 (proportion within week)."""
    row_sums = pivot.sum(axis=1)
    # Avoid division by zero for weeks with no sequences
    row_sums = row_sums.replace(0, np.nan)
    return pivot.div(row_sums, axis=0).fillna(0)


def get_first_appearances(
    df: pd.DataFrame, variants: list[str],
) -> dict[str, datetime]:
    """Map each variant to its earliest date in *df*."""
    subset = df[df["lineage"].isin(variants)]
    return subset.groupby("lineage")["date"].min().to_dict()


# Colour helpers

def build_color_map_full(variants: list[str]) -> dict[str, tuple]:
    """Distinct palette colour per variant."""
    return categorical_map(variants)


def build_color_map_distinct(variants: list[str]) -> dict[str, tuple]:
    """Distinct palette colour per stacked variant band."""
    return categorical_map(variants)


def build_color_map_highlighted(
    variants: list[str], highlight_n: int = HIGHLIGHT_N,
) -> dict[str, tuple]:
    """Top *highlight_n* get palette colours; the rest grey shades."""
    color_map: dict[str, tuple] = {}
    highlight_colors = categorical(highlight_n)
    for i, v in enumerate(variants[:highlight_n]):
        color_map[v] = highlight_colors[i]
    n_grey = len(variants) - highlight_n
    if n_grey > 0:
        greys = np.linspace(0.35, 0.75, n_grey)
        for i, v in enumerate(variants[highlight_n:]):
            color_map[v] = (greys[i], greys[i], greys[i])
    return color_map


# Core renderer

def _plot_stacked_area(
    ax: plt.Axes,
    pivot: pd.DataFrame,
    color_map: dict[str, tuple],
    first_appearances: dict[str, datetime],
    title: str,
    *,
    show_vlines: bool = True,
    x_limits: tuple | None = None,
    y_limit: float | None = None,
    label_holdout: bool = False,
) -> None:
    """Render a normalised stacked area chart on *ax*."""
    variants = pivot.columns.tolist()
    colors = [color_map[v] for v in variants]

    ax.stackplot(
        pivot.index,
        [pivot[v].values for v in variants],
        labels=variants,
        colors=colors,
        alpha=0.7,
    )

    if show_vlines:
        for v in variants:
            if v in first_appearances:
                ax.axvline(
                    x=first_appearances[v],
                    color=color_map[v],
                    linestyle="--",
                    alpha=0.6,
                    linewidth=0.8,
                )

    ax.set_title(title, fontsize=FONT.TITLE_MEDIUM, fontweight="bold")
    ax.set_ylabel("Proportion of Total Sequences", fontsize=FONT.TITLE_MEDIUM)

    if y_limit is not None:
        ax.set_ylim(0, y_limit)

    if x_limits:
        ax.set_xlim(x_limits)
    else:
        ax.set_xlim(pivot.index.min(), pivot.index.max())

    format_month_axis(ax)
    ax.tick_params(axis="x", labelsize=FONT.TITLE_SMALL, rotation=45)
    ax.tick_params(axis="y", labelsize=FONT.TITLE_SMALL)
    for label in ax.get_xticklabels():
        label.set_ha("right")

    _draw_milestone_lines(ax)
    _apply_enhanced_style(ax)


# Case-count subplot renderer

def _plot_cases_subplot(
    ax: plt.Axes,
    cases_df: pd.DataFrame,
    *,
    value_col: str = "cases",
    ylabel: str = "Cases (7-day)",
    x_limits: tuple | None = None,
    y_limits: tuple | None = None,
) -> None:
    """Small area chart of weekly COVID-19 cases on *ax* (shared x-axis)."""
    ax.fill_between(
        cases_df["date"], cases_df[value_col],
        color=COLORS.BLUE, alpha=0.35,
    )
    ax.plot(
        cases_df["date"], cases_df[value_col],
        color=COLORS.BLUE, linewidth=0.8,
    )
    ax.set_ylabel(ylabel, fontsize=FONT.TITLE_MEDIUM)
    ax.tick_params(axis="y", labelsize=FONT.TITLE_SMALL)
    ax.tick_params(axis="x", labelsize=FONT.TITLE_SMALL, rotation=45)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    format_month_axis(ax)
    _draw_milestone_lines(ax)
    _apply_enhanced_style(ax)
    if x_limits:
        ax.set_xlim(x_limits)
    if y_limits:
        ax.set_ylim(y_limits)


# Core renderer – absolute counts

def _plot_stacked_area_absolute(
    ax: plt.Axes,
    pivot: pd.DataFrame,
    color_map: dict[str, tuple],
    title: str,
    *,
    ylabel: str = "Sequences per Week",
    x_limits: tuple | None = None,
    y_limit: float | None = None,
    label_holdout: bool = False,
) -> None:
    """Render a stacked area chart of raw weekly counts on *ax*."""
    variants = pivot.columns.tolist()
    colors = [color_map[v] for v in variants]

    ax.stackplot(
        pivot.index,
        [pivot[v].values for v in variants],
        labels=variants,
        colors=colors,
        alpha=0.7,
    )

    ax.set_title(title, fontsize=FONT.TITLE_MEDIUM, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=FONT.TITLE_MEDIUM)

    if y_limit is not None:
        ax.set_ylim(0, y_limit)

    if x_limits:
        ax.set_xlim(x_limits)
    else:
        ax.set_xlim(pivot.index.min(), pivot.index.max())

    format_month_axis(ax)
    ax.tick_params(axis="x", labelsize=FONT.TITLE_SMALL, rotation=45)
    ax.tick_params(axis="y", labelsize=FONT.TITLE_SMALL)
    for label in ax.get_xticklabels():
        label.set_ha("right")

    _draw_milestone_lines(ax, label_holdout=label_holdout)
    _apply_enhanced_style(ax)


# Plot 1 – National stacked area (all colours)

def plot_national(
    df: pd.DataFrame,
    cases_df: pd.DataFrame,
    variants: list[str],
    color_map: dict[str, tuple],
    figsize: tuple = (16, 10),
    show_plot: bool = False,
    output_filename: str = "variant_development_national.pdf",
) -> Path:
    """Full-colour stacked area chart of top variants nationally,
    with a small case-count subplot below sharing the x-axis."""
    pivot = build_pivot(df, variants)
    total_seq = int(df["count"].sum())
    pivot_norm = normalize_pivot(pivot, total_seq)

    first_app = get_first_appearances(df, variants)

    fig, (ax_main, ax_cases) = plt.subplots(
        2, 1, figsize=figsize, sharex=True,
        gridspec_kw={"height_ratios": [2.8, 1.3]},
    )

    _plot_stacked_area(
        ax_main, pivot_norm, color_map, first_app,
        title="",
    )
    # Hide x-tick labels on main axes (shared with cases subplot)
    ax_main.tick_params(axis="x", labelbottom=False)

    _plot_cases_subplot(ax_cases, cases_df)
    ax_cases.set_xlabel("Date", fontsize=FONT.TITLE_MEDIUM)

    handles, labels = ax_main.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        ncol=1,
        fontsize=FONT.TITLE_SMALL,
        frameon=True,
    )

    fig.tight_layout()
    fig.subplots_adjust(hspace=0.08)

    return save_figure(fig, IMAGES_PATH, output_filename, show=show_plot)


# Plot 1b – National stacked area with pandemic phase labels

def plot_national_phases(
    df: pd.DataFrame,
    cases_df: pd.DataFrame,
    variants: list[str],
    color_map: dict[str, tuple],
    figsize: tuple = (16, 10),
    show_plot: bool = False,
    output_filename: str = "variant_development_national_phases.pdf",
    highlight_n: int | None = None,
) -> Path:
    """Proportion-based stacked area chart with pandemic phase labels
    and a case-count subplot below.

    If *highlight_n* is set, only the top *highlight_n* variants get distinct
    colours (rest greyed) and the legend lists just those plus a single
    "Other variants" entry.
    """
    pivot = build_pivot(df, variants)
    total_seq = int(df["count"].sum())

    # Aggregate all lineages outside the top-N into a single "Other variants" layer
    weekly_total = df.groupby("date")["count"].sum().sort_index()
    other_counts = (
        weekly_total.reindex(pivot.index, fill_value=0) - pivot.sum(axis=1)
    ).clip(lower=0)
    pivot = pivot.assign(**{"Other variants": other_counts})
    if highlight_n is not None:
        color_map = build_color_map_highlighted(variants, highlight_n)
    color_map = {**color_map, "Other variants": (0.65, 0.65, 0.65)}

    pivot_norm = normalize_pivot(pivot, total_seq)

    first_app = get_first_appearances(df, variants)
    phases = _load_main_phases()

    fig, (ax_main, ax_cases) = plt.subplots(
        2, 1, figsize=figsize, sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.3]},
    )

    ylabel_fs = 18
    tick_fs = 15
    legend_fs = 15
    phase_label_fs = 18

    _plot_stacked_area(
        ax_main, pivot_norm, color_map, first_app,
        title="",
        show_vlines=False,
        label_holdout=False,
    )
    ax_main.tick_params(axis="x", labelbottom=False)
    ax_main.yaxis.label.set_fontsize(ylabel_fs)
    ax_main.tick_params(axis="y", labelsize=tick_fs)

    # Draw phase spans on both axes; labels sit above the plot, no sub-descriptions
    x_min, x_max = pivot_norm.index.min(), pivot_norm.index.max()
    _draw_phase_spans(
        ax_main, phases, x_min=x_min, x_max=x_max,
        label_above=True, draw_descriptions=False, label_fontsize=phase_label_fs,
    )
    _plot_cases_subplot(ax_cases, cases_df)
    _draw_phase_spans(
        ax_cases, phases, x_min=x_min, x_max=x_max, draw_labels=False,
    )
    ax_cases.yaxis.label.set_fontsize(ylabel_fs)
    ax_cases.tick_params(axis="both", labelsize=tick_fs)
    ax_cases.set_xlabel("Date", fontsize=ylabel_fs)

    all_handles, all_labels = ax_main.get_legend_handles_labels()
    if highlight_n is not None:
        handle_map = dict(zip(all_labels, all_handles))
        handles, labels = [], []
        for v in variants[:highlight_n]:
            if v in handle_map:
                handles.append(handle_map[v])
                labels.append(_variant_label(v))
        handles.append(Patch(facecolor=(0.65, 0.65, 0.65)))
        labels.append("Other variants")
    else:
        handles, labels = all_handles, all_labels
    fig.legend(
        handles, labels,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        ncol=1,
        fontsize=legend_fs,
        frameon=True,
    )

    fig.tight_layout()
    fig.subplots_adjust(hspace=0.08)

    return save_figure(fig, IMAGES_PATH, output_filename, show=show_plot)


# Plot 2 – Highlighted variant version

def plot_national_highlighted(
    df: pd.DataFrame,
    cases_df: pd.DataFrame,
    variants: list[str],
    highlight_n: int = HIGHLIGHT_N,
    figsize: tuple = (16, 10),
    show_plot: bool = False,
    output_filename: str = "variant_development_highlighted.pdf",
) -> Path:
    """Stacked area: top *highlight_n* in colour, rest in grey,
    with a small case-count subplot below sharing the x-axis."""
    pivot = build_pivot(df, variants)
    total_seq = int(df["count"].sum())
    pivot_norm = normalize_pivot(pivot, total_seq)

    color_map = build_color_map_highlighted(variants, highlight_n)
    first_app = get_first_appearances(df, variants)

    fig, (ax_main, ax_cases) = plt.subplots(
        2, 1, figsize=figsize, sharex=True,
        gridspec_kw={"height_ratios": [2.8, 1.3]},
    )

    _plot_stacked_area(
        ax_main, pivot_norm, color_map, first_app,
        title="",
        show_vlines=False,
    )
    ax_main.tick_params(axis="x", labelbottom=False)

    # Add vertical lines only for highlighted variants
    for v in variants[:highlight_n]:
        if v in first_app:
            ax_main.axvline(
                x=first_app[v],
                color=color_map[v],
                linestyle="--",
                alpha=0.7,
                linewidth=1.0,
            )

    _plot_cases_subplot(ax_cases, cases_df)
    ax_cases.set_xlabel("Date", fontsize=FONT.TITLE_MEDIUM)

    # Legend: highlighted variants (with WHO names) + grey "Other"
    highlighted_handles = []
    highlighted_labels = []
    all_handles, all_labels = ax_main.get_legend_handles_labels()
    handle_map = dict(zip(all_labels, all_handles))
    for v in variants[:highlight_n]:
        if v in handle_map:
            highlighted_handles.append(handle_map[v])
            highlighted_labels.append(_variant_label(v))
    highlighted_handles.append(
        Patch(facecolor=(0.55, 0.55, 0.55), alpha=0.7),
    )
    n_other = len(variants) - highlight_n
    highlighted_labels.append(f"Other ({n_other} variants)")

    fig.legend(
        highlighted_handles, highlighted_labels,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        ncol=1,
        fontsize=FONT.TITLE_SMALL,
        frameon=True,
    )

    fig.tight_layout()
    fig.subplots_adjust(hspace=0.08)

    return save_figure(fig, IMAGES_PATH, output_filename, show=show_plot)


# Plot 3 – State-level grid

def plot_state_grid(
    df_state: pd.DataFrame,
    variants: list[str],
    color_map: dict[str, tuple],
    figsize: tuple = (24, 24),
    show_plot: bool = False,
    output_filename: str = "variant_development_states.pdf",
) -> Path:
    """4-column grid of stacked area subplots, one per German state."""

    x_limits = (df_state["date"].min(), df_state["date"].max())

    state_totals = (
        df_state.groupby(["region", "region_name"])["count"]
        .sum()
        .reset_index()
        .sort_values("count", ascending=False)
    )

    n_states = len(state_totals)
    n_cols = 4
    n_rows = (n_states + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    axes_flat = axes.flatten()

    for idx, (_, row) in enumerate(state_totals.iterrows()):
        ax = axes_flat[idx]
        state_id = row["region"]
        state_name = to_english_state(row["region_name"])
        total_seq = int(row["count"])

        state_df = df_state[df_state["region"] == state_id]
        pivot = build_pivot(state_df, variants)
        pivot_norm = normalize_pivot(pivot, total_seq)
        first_app = get_first_appearances(state_df, variants)

        _plot_stacked_area(
            ax, pivot_norm, color_map, first_app,
            title=f"{state_name} ({total_seq:,} seq.)",
            show_vlines=False,
            x_limits=x_limits,
            y_limit=0.05,
        )
        ax.title.set_fontsize(FONT.TITLE_SMALL)

        if idx % n_cols != 0:
            ax.set_ylabel("")
        ax.set_xlabel("")

    for idx in range(n_states, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=min(6, len(labels)),
        fontsize=FONT.LEGEND,
        frameon=True,
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.04, hspace=0.4)

    return save_figure(fig, IMAGES_PATH, output_filename, show=show_plot)


# Plot 4 – State-level grid with per-state case timeline

def plot_state_grid_with_cases(
    df_state: pd.DataFrame,
    state_cases_df: pd.DataFrame,
    variants: list[str],
    color_map: dict[str, tuple],
    figsize: tuple = (24, 32),
    show_plot: bool = False,
    output_filename: str = "variant_development_states_cases.pdf",
) -> Path:
    """4-column grid where each state has a stacked-area plot *and* a small
    case-count timeline below it, sharing the x-axis."""

    x_limits = (df_state["date"].min(), df_state["date"].max())

    state_totals = (
        df_state.groupby(["region", "region_name"])["count"]
        .sum()
        .reset_index()
        .sort_values("count", ascending=False)
    )

    n_states = len(state_totals)
    n_cols = 4
    n_rows = (n_states + n_cols - 1) // n_cols

    # Each state gets 2 rows: variant area (tall) + cases (short)
    from matplotlib.gridspec import GridSpec

    total_grid_rows = n_rows * 2  # variant row + cases row per state row
    height_ratios = []
    for _ in range(n_rows):
        height_ratios.extend([4, 1])  # variant : cases = 4:1

    # Compute global y-limit for cases/population across all states
    cases_y_max = state_cases_df["cases_per_pop"].max() * 1.05
    cases_y_lim = (0, cases_y_max)

    fig = plt.figure(figsize=figsize)
    gs = GridSpec(
        total_grid_rows, n_cols, figure=fig,
        height_ratios=height_ratios, hspace=0.35, wspace=0.3,
    )

    first_variant_ax = None

    for idx, (_, row) in enumerate(state_totals.iterrows()):
        grid_row = idx // n_cols
        grid_col = idx % n_cols
        variant_row = grid_row * 2
        cases_row = variant_row + 1

        ax_variant = fig.add_subplot(gs[variant_row, grid_col])
        ax_case = fig.add_subplot(gs[cases_row, grid_col], sharex=ax_variant)

        state_id = row["region"]
        state_name = to_english_state(row["region_name"])
        total_seq = int(row["count"])

        state_df = df_state[df_state["region"] == state_id]
        pivot = build_pivot(state_df, variants)
        pivot_norm = normalize_pivot(pivot, total_seq)
        first_app = get_first_appearances(state_df, variants)

        _plot_stacked_area(
            ax_variant, pivot_norm, color_map, first_app,
            title=f"{state_name} ({total_seq:,} seq.)",
            show_vlines=False,
            x_limits=x_limits,
            y_limit=0.05,
        )
        ax_variant.tick_params(axis="x", labelbottom=False)
        ax_variant.title.set_fontsize(FONT.TITLE_SMALL)
        if grid_col != 0:
            ax_variant.set_ylabel("")

        # Cases timeline (normalised by population, consistent y-axis)
        s_cases = state_cases_df[state_cases_df["state_id"] == state_id]
        _plot_cases_subplot(
            ax_case, s_cases,
            value_col="cases_per_pop",
            ylabel="Cases/pop",
            x_limits=x_limits,
            y_limits=cases_y_lim,
        )
        ax_case.tick_params(axis="x", labelsize=FONT.TICK_TINY)
        if grid_col != 0:
            ax_case.set_ylabel("")
        ax_case.set_xlabel("")

        if first_variant_ax is None:
            first_variant_ax = ax_variant

    for idx in range(n_states, n_rows * n_cols):
        grid_row = idx // n_cols
        grid_col = idx % n_cols
        variant_row = grid_row * 2
        cases_row = variant_row + 1
        fig.add_subplot(gs[variant_row, grid_col]).set_visible(False)
        fig.add_subplot(gs[cases_row, grid_col]).set_visible(False)

    if first_variant_ax is not None:
        handles, labels = first_variant_ax.get_legend_handles_labels()
        fig.legend(
            handles, labels,
            loc="center",
            bbox_to_anchor=(0.5, 0.005),
            ncol=min(6, len(labels)),
            fontsize=FONT.LEGEND,
            frameon=True,
        )

    fig.subplots_adjust(bottom=0.03)

    return save_figure(fig, IMAGES_PATH, output_filename, show=show_plot)


# Plot 5 – National absolute counts (all colours)

def plot_national_absolute(
    df: pd.DataFrame,
    cases_df: pd.DataFrame,
    variants: list[str],
    color_map: dict[str, tuple],
    figsize: tuple = (16, 10),
    show_plot: bool = False,
    output_filename: str = "variant_development_national_absolute.pdf",
) -> Path:
    """Stacked area chart of raw weekly sequence counts nationally,
    with a case-count subplot below."""
    pivot = build_pivot(df, variants)

    fig, (ax_main, ax_cases) = plt.subplots(
        2, 1, figsize=figsize, sharex=True,
        gridspec_kw={"height_ratios": [2.8, 1.3]},
    )

    _plot_stacked_area_absolute(ax_main, pivot, color_map, title="")
    ax_main.tick_params(axis="x", labelbottom=False)

    _plot_cases_subplot(ax_cases, cases_df)
    ax_cases.set_xlabel("Date", fontsize=FONT.TITLE_MEDIUM)

    handles, labels = ax_main.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        ncol=1,
        fontsize=FONT.TITLE_SMALL,
        frameon=True,
    )

    fig.tight_layout()
    fig.subplots_adjust(hspace=0.08)

    return save_figure(fig, IMAGES_PATH_ABSOLUTE, output_filename, show=show_plot)


# Plot 5b – National absolute counts with pandemic phase labels

def _load_main_phases() -> list[dict]:
    """Load main pandemic phases (no subphases) from phases.csv."""
    df = pd.read_csv(PHASES_CSV_PATH)
    df["phase"] = df["phase"].astype(str)
    # Keep only main phases (numeric, no letter suffix)
    main = df[~df["phase"].str.contains("[a-z]", regex=True)].copy()
    result = []
    for _, row in main.iterrows():
        start = _yearweek_to_date(row["start_date"])
        # Extend end to the Monday of the following week so that consecutive
        # phase spans are contiguous (no 1-week gap from ISO-week Monday alignment).
        end = _yearweek_to_date(row["end_date"]) + timedelta(days=7)
        result.append({
            "phase": row["phase"],
            "description": row["description"],
            "start": start,
            "end": end,
        })
    return result


def _draw_phase_spans(
    ax: plt.Axes,
    phases: list[dict],
    *,
    x_min: datetime | None = None,
    x_max: datetime | None = None,
    draw_labels: bool = True,
    label_above: bool = False,
    draw_descriptions: bool = True,
    label_fontsize: float | None = None,
) -> None:
    """Draw alternating shaded spans and (optionally) phase labels.

    With ``label_above`` the "Phase N" labels sit just above the axes instead of
    inside the plot; ``draw_descriptions`` toggles the italic sub-descriptions.
    """
    phase_colors = [
        (0.78, 0.78, 0.78),  # darker grey
        (0.92, 0.92, 0.92),  # lighter grey
    ]
    label_fs = label_fontsize if label_fontsize is not None else FONT.TICK_NORMAL
    y_top = ax.get_ylim()[1]
    for i, p in enumerate(phases):
        start = max(p["start"], x_min) if x_min else p["start"]
        end = min(p["end"], x_max) if x_max else p["end"]
        if start >= end:
            continue
        ax.axvspan(start, end, alpha=0.25, color=phase_colors[i % 2], zorder=0)
        ax.axvline(x=start, color=COLORS.LIGHT_GRAY, linestyle=":", linewidth=0.8, alpha=0.6)
        if not draw_labels:
            continue
        mid = start + (end - start) / 2
        if label_above:
            ax.text(
                mid, 1.02,
                f"Phase {p['phase']}",
                transform=ax.get_xaxis_transform(),
                ha="center", va="bottom",
                fontsize=label_fs, fontweight="bold",
                color=COLORS.DARK,
            )
        else:
            ax.text(
                mid, y_top * 0.99,
                f"Phase {p['phase']}",
                ha="center", va="top",
                fontsize=label_fs, fontweight="bold",
                color=COLORS.DARK,
            )
        if not draw_descriptions:
            continue
        desc = p["description"]
        # Strip the wave number prefix for brevity
        desc = desc.replace("Second Covid-19 Wave", "2nd Wave")
        desc = desc.replace("Third Covid-19 Wave (VOC Alpha)", "Alpha")
        desc = desc.replace("Summer Plateau 2021", "Summer\nPlateau")
        desc = desc.replace("Fourth Covid-19 Wave (VOC Delta)", "Delta")
        desc = desc.replace("Fifth Covid-19 Wave (VOC Omicron BA.1/BA.2)", "Omicron\nBA.1/BA.2")
        desc = desc.replace("Sixth Covid-19 Wave (VOC Omnikron BA.5)", "Omicron\nBA.5+")
        ax.text(
            mid, y_top * 0.92,
            desc,
            ha="center", va="top",
            fontsize=FONT.TICK_SMALL, fontstyle="italic",
            color=COLORS.MID_GRAY,
        )


def plot_national_absolute_phases(
    df: pd.DataFrame,
    cases_df: pd.DataFrame,
    variants: list[str],
    color_map: dict[str, tuple],
    figsize: tuple = (16, 10),
    show_plot: bool = False,
    output_filename: str = "variant_development_national_absolute_phases.pdf",
) -> Path:
    """Stacked area chart of raw weekly sequence counts nationally,
    with pandemic phase labels and a case-count subplot below."""
    pivot = build_pivot(df, variants)
    phases = _load_main_phases()

    fig, (ax_main, ax_cases) = plt.subplots(
        2, 1, figsize=figsize, sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.3]},
    )

    _plot_stacked_area_absolute(ax_main, pivot, color_map, title="")
    ax_main.tick_params(axis="x", labelbottom=False)

    x_min, x_max = pivot.index.min(), pivot.index.max()
    _draw_phase_spans(ax_main, phases, x_min=x_min, x_max=x_max)
    for p in phases:
        start = max(p["start"], x_min)
        end = min(p["end"], x_max)
        if start < end:
            ax_cases.axvspan(start, end, alpha=0.15,
                             color=(0.85, 0.85, 0.85), zorder=0)
            ax_cases.axvline(x=start, color=COLORS.LIGHT_GRAY, linestyle=":",
                             linewidth=0.8, alpha=0.6)

    _plot_cases_subplot(ax_cases, cases_df)
    ax_cases.set_xlabel("Date", fontsize=FONT.TITLE_MEDIUM)

    handles, labels = ax_main.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        ncol=1,
        fontsize=FONT.TITLE_SMALL,
        frameon=True,
    )

    fig.tight_layout()
    fig.subplots_adjust(hspace=0.08)

    return save_figure(fig, IMAGES_PATH_ABSOLUTE, output_filename, show=show_plot)


# Plot 6 – Highlighted absolute counts

def plot_national_highlighted_absolute(
    df: pd.DataFrame,
    cases_df: pd.DataFrame,
    variants: list[str],
    highlight_n: int = HIGHLIGHT_N,
    figsize: tuple = (16, 10),
    show_plot: bool = False,
    output_filename: str = "variant_development_highlighted_absolute.pdf",
) -> Path:
    """Stacked area of raw counts: top *highlight_n* in colour, rest grey,
    with a case-count subplot below."""
    pivot = build_pivot(df, variants)
    color_map = build_color_map_highlighted(variants, highlight_n)

    fig, (ax_main, ax_cases) = plt.subplots(
        2, 1, figsize=figsize, sharex=True,
        gridspec_kw={"height_ratios": [2.8, 1.3]},
    )

    _plot_stacked_area_absolute(ax_main, pivot, color_map, title="")
    ax_main.tick_params(axis="x", labelbottom=False)

    _plot_cases_subplot(ax_cases, cases_df)
    ax_cases.set_xlabel("Date", fontsize=FONT.TITLE_MEDIUM)

    highlighted_handles = []
    highlighted_labels = []
    all_handles, all_labels = ax_main.get_legend_handles_labels()
    handle_map = dict(zip(all_labels, all_handles))
    for v in variants[:highlight_n]:
        if v in handle_map:
            highlighted_handles.append(handle_map[v])
            highlighted_labels.append(_variant_label(v))
    highlighted_handles.append(
        Patch(facecolor=(0.55, 0.55, 0.55), alpha=0.7),
    )
    n_other = len(variants) - highlight_n
    highlighted_labels.append(f"Other ({n_other} variants)")

    fig.legend(
        highlighted_handles, highlighted_labels,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        ncol=1,
        fontsize=FONT.TITLE_SMALL,
        frameon=True,
    )

    fig.tight_layout()
    fig.subplots_adjust(hspace=0.08)

    return save_figure(fig, IMAGES_PATH_ABSOLUTE, output_filename, show=show_plot)


# Plot 7 – State-level grid absolute counts

def plot_state_grid_absolute(
    df_state: pd.DataFrame,
    variants: list[str],
    color_map: dict[str, tuple],
    figsize: tuple = (24, 24),
    show_plot: bool = False,
    output_filename: str = "variant_development_states_absolute.pdf",
    shared_y: bool = False,
) -> Path:
    """4-column grid of stacked area subplots showing raw counts per state."""

    x_limits = (df_state["date"].min(), df_state["date"].max())

    state_totals = (
        df_state.groupby(["region", "region_name"])["count"]
        .sum()
        .reset_index()
        .sort_values("count", ascending=False)
    )

    n_states = len(state_totals)
    n_cols = 4
    n_rows = (n_states + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=figsize, squeeze=False, sharey=shared_y,
    )
    axes_flat = axes.flatten()

    for idx, (_, row) in enumerate(state_totals.iterrows()):
        ax = axes_flat[idx]
        state_id = row["region"]
        state_name = to_english_state(row["region_name"])
        total_seq = int(row["count"])

        state_df = df_state[df_state["region"] == state_id]
        pivot = build_pivot(state_df, variants)

        _plot_stacked_area_absolute(
            ax, pivot, color_map,
            title=f"{state_name}\n({total_seq:,} seq.)",
            x_limits=x_limits,
        )
        ax.title.set_fontsize(FONT.TITLE_LARGE)
        ax.yaxis.label.set_fontsize(FONT.AXIS_LABEL)
        ax.tick_params(axis="x", labelsize=FONT.TICK_NORMAL)
        ax.tick_params(axis="y", labelsize=FONT.TICK_NORMAL)

        if idx % n_cols != 0:
            ax.set_ylabel("")
        ax.set_xlabel("")

    for idx in range(n_states, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.13, hspace=0.55)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=min(6, len(labels)),
        fontsize=FONT.LEGEND,
        frameon=True,
    )

    return save_figure(fig, IMAGES_PATH_ABSOLUTE, output_filename, show=show_plot)


# Plot 8 – State-level grid with cases, absolute counts

def plot_state_grid_with_cases_absolute(
    df_state: pd.DataFrame,
    state_cases_df: pd.DataFrame,
    variants: list[str],
    color_map: dict[str, tuple],
    figsize: tuple = (24, 32),
    show_plot: bool = False,
    output_filename: str = "variant_development_states_cases_absolute.pdf",
) -> Path:
    """4-column grid: raw-count stacked area + case timeline per state."""

    x_limits = (df_state["date"].min(), df_state["date"].max())

    state_totals = (
        df_state.groupby(["region", "region_name"])["count"]
        .sum()
        .reset_index()
        .sort_values("count", ascending=False)
    )

    n_states = len(state_totals)
    n_cols = 4
    n_rows = (n_states + n_cols - 1) // n_cols

    from matplotlib.gridspec import GridSpec

    total_grid_rows = n_rows * 2
    height_ratios = []
    for _ in range(n_rows):
        height_ratios.extend([4, 1])

    cases_y_max = state_cases_df["cases_per_pop"].max() * 1.05
    cases_y_lim = (0, cases_y_max)

    fig = plt.figure(figsize=figsize)
    gs = GridSpec(
        total_grid_rows, n_cols, figure=fig,
        height_ratios=height_ratios, hspace=0.35, wspace=0.3,
    )

    first_variant_ax = None

    for idx, (_, row) in enumerate(state_totals.iterrows()):
        grid_row = idx // n_cols
        grid_col = idx % n_cols
        variant_row = grid_row * 2
        cases_row = variant_row + 1

        ax_variant = fig.add_subplot(gs[variant_row, grid_col])
        ax_case = fig.add_subplot(gs[cases_row, grid_col], sharex=ax_variant)

        state_id = row["region"]
        state_name = to_english_state(row["region_name"])
        total_seq = int(row["count"])

        state_df = df_state[df_state["region"] == state_id]
        pivot = build_pivot(state_df, variants)

        _plot_stacked_area_absolute(
            ax_variant, pivot, color_map,
            title=f"{state_name} ({total_seq:,} seq.)",
            x_limits=x_limits,
        )
        ax_variant.tick_params(axis="x", labelbottom=False)
        ax_variant.title.set_fontsize(FONT.TITLE_SMALL)
        if grid_col != 0:
            ax_variant.set_ylabel("")

        s_cases = state_cases_df[state_cases_df["state_id"] == state_id]
        _plot_cases_subplot(
            ax_case, s_cases,
            value_col="cases_per_pop",
            ylabel="Cases/pop",
            x_limits=x_limits,
            y_limits=cases_y_lim,
        )
        ax_case.tick_params(axis="x", labelsize=FONT.TICK_TINY)
        if grid_col != 0:
            ax_case.set_ylabel("")
        ax_case.set_xlabel("")

        if first_variant_ax is None:
            first_variant_ax = ax_variant

    for idx in range(n_states, n_rows * n_cols):
        grid_row = idx // n_cols
        grid_col = idx % n_cols
        variant_row = grid_row * 2
        cases_row = variant_row + 1
        fig.add_subplot(gs[variant_row, grid_col]).set_visible(False)
        fig.add_subplot(gs[cases_row, grid_col]).set_visible(False)

    if first_variant_ax is not None:
        handles, labels = first_variant_ax.get_legend_handles_labels()
        fig.legend(
            handles, labels,
            loc="center",
            bbox_to_anchor=(0.5, 0.005),
            ncol=min(6, len(labels)),
            fontsize=FONT.LEGEND,
            frameon=True,
        )

    fig.subplots_adjust(bottom=0.03)

    return save_figure(fig, IMAGES_PATH_ABSOLUTE, output_filename, show=show_plot)


# Plot 9 – 3x2 grid: top-3 and bottom-3 states by sequence count

def plot_state_grid_top_bottom(
    df_state: pd.DataFrame,
    state_cases_df: pd.DataFrame,
    variants: list[str],
    color_map: dict[str, tuple],
    figsize: tuple = (18, 14),
    show_plot: bool = False,
    output_filename: str = "variant_development_states_top_bottom.pdf",
) -> Path:
    """3-column x 2-row grid: top row = 3 states with most sequences,
    bottom row = 3 states with fewest sequences.  Each cell contains a
    stacked-area variant plot (absolute counts) and a small case-count
    subplot below it."""

    from matplotlib.gridspec import GridSpec

    x_limits = (df_state["date"].min(), df_state["date"].max())

    state_totals = (
        df_state.groupby(["region", "region_name"])["count"]
        .sum()
        .reset_index()
        .sort_values("count", ascending=False)
    )

    top3 = state_totals.head(3)
    bottom3 = state_totals.tail(3).iloc[::-1]  # least → most within bottom
    selected = pd.concat([top3, bottom3], ignore_index=True)

    n_cols = 3
    n_rows = 2  # top row, bottom row

    # Each state row has a variant sub-row + cases sub-row
    total_grid_rows = n_rows * 2
    height_ratios = [1.8, 1] * n_rows

    cases_y_max = state_cases_df["cases_per_pop"].max() * 1.05
    cases_y_lim = (0, cases_y_max)

    fig = plt.figure(figsize=figsize)
    gs = GridSpec(
        total_grid_rows, n_cols, figure=fig,
        height_ratios=height_ratios, hspace=0.15, wspace=0.3,
    )

    first_variant_ax = None

    for idx, (_, row) in enumerate(selected.iterrows()):
        grid_row = idx // n_cols
        grid_col = idx % n_cols
        variant_row = grid_row * 2
        cases_row = variant_row + 1

        ax_variant = fig.add_subplot(gs[variant_row, grid_col])
        ax_case = fig.add_subplot(gs[cases_row, grid_col], sharex=ax_variant)

        state_id = row["region"]
        state_name = to_english_state(row["region_name"])
        total_seq = int(row["count"])

        state_df = df_state[df_state["region"] == state_id]
        pivot = build_pivot(state_df, variants)

        _plot_stacked_area_absolute(
            ax_variant, pivot, color_map,
            title=f"{state_name} ({total_seq:,} seq.)",
            x_limits=x_limits,
            label_holdout=False,
        )
        ax_variant.tick_params(axis="x", labelbottom=False)
        ax_variant.title.set_fontsize(FONT.TITLE_MEDIUM)
        if grid_col != 0:
            ax_variant.set_ylabel("")

        s_cases = state_cases_df[state_cases_df["state_id"] == state_id]
        _plot_cases_subplot(
            ax_case, s_cases,
            value_col="cases_per_pop",
            ylabel="Cases/pop",
            x_limits=x_limits,
            y_limits=cases_y_lim,
        )
        ax_case.tick_params(axis="x", labelsize=FONT.TICK_SMALL)
        if grid_col != 0:
            ax_case.set_ylabel("")
        ax_case.set_xlabel("")

        if first_variant_ax is None:
            first_variant_ax = ax_variant

    if first_variant_ax is not None:
        handles, labels = first_variant_ax.get_legend_handles_labels()
        fig.legend(
            handles, labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.01),
            ncol=min(6, len(labels)),
            fontsize=FONT.LEGEND,
            frameon=True,
        )

    fig.subplots_adjust(bottom=0.08)

    return save_figure(fig, IMAGES_PATH, output_filename, show=show_plot)


# Plot 10 – 4x4 compact grid with larger text

def plot_state_grid_with_cases_compact(
    df_state: pd.DataFrame,
    state_cases_df: pd.DataFrame,
    variants: list[str],
    color_map: dict[str, tuple],
    figsize: tuple = (24, 22),
    show_plot: bool = False,
    output_filename: str = "variant_development_states_cases_compact.pdf",
) -> Path:
    """4-column x 4-row grid with reduced height per variant row and
    increased text sizes for better readability at print size.
    Variant subplot shows absolute sequence counts."""

    from matplotlib.gridspec import GridSpec

    x_limits = (df_state["date"].min(), df_state["date"].max())

    state_totals = (
        df_state.groupby(["region", "region_name"])["count"]
        .sum()
        .reset_index()
        .sort_values("count", ascending=False)
    )

    n_states = len(state_totals)
    n_cols = 4
    n_rows = (n_states + n_cols - 1) // n_cols

    total_grid_rows = n_rows * 2
    height_ratios = []
    for _ in range(n_rows):
        height_ratios.extend([1.8, 1])  # compact variant:cases ratio

    cases_y_max = state_cases_df["cases_per_pop"].max() * 1.05
    cases_y_lim = (0, cases_y_max)

    # Larger font sizes for this compact plot
    title_fs = 14
    ylabel_fs = 13
    tick_fs = 11
    xtick_fs = 9
    legend_fs = 10

    fig = plt.figure(figsize=figsize)
    gs = GridSpec(
        total_grid_rows, n_cols, figure=fig,
        height_ratios=height_ratios, hspace=0.15, wspace=0.3,
    )

    first_variant_ax = None

    for idx, (_, row) in enumerate(state_totals.iterrows()):
        grid_row = idx // n_cols
        grid_col = idx % n_cols
        variant_row = grid_row * 2
        cases_row = variant_row + 1

        ax_variant = fig.add_subplot(gs[variant_row, grid_col])
        ax_case = fig.add_subplot(gs[cases_row, grid_col], sharex=ax_variant)

        state_id = row["region"]
        state_name = to_english_state(row["region_name"])
        total_seq = int(row["count"])

        state_df = df_state[df_state["region"] == state_id]
        pivot = build_pivot(state_df, variants)

        _plot_stacked_area_absolute(
            ax_variant, pivot, color_map,
            title=f"{state_name} ({total_seq:,} seq.)",
            x_limits=x_limits,
            label_holdout=False,
        )
        ax_variant.tick_params(axis="x", labelbottom=False)
        ax_variant.title.set_fontsize(title_fs)
        ax_variant.yaxis.label.set_fontsize(ylabel_fs)
        ax_variant.tick_params(axis="y", labelsize=tick_fs)
        if grid_col != 0:
            ax_variant.set_ylabel("")

        s_cases = state_cases_df[state_cases_df["state_id"] == state_id]
        _plot_cases_subplot(
            ax_case, s_cases,
            value_col="cases_per_pop",
            ylabel="Cases/pop",
            x_limits=x_limits,
            y_limits=cases_y_lim,
        )
        ax_case.tick_params(axis="x", labelsize=xtick_fs)
        ax_case.yaxis.label.set_fontsize(ylabel_fs)
        ax_case.tick_params(axis="y", labelsize=tick_fs)
        if grid_col != 0:
            ax_case.set_ylabel("")
        ax_case.set_xlabel("")

        if first_variant_ax is None:
            first_variant_ax = ax_variant

    for idx in range(n_states, n_rows * n_cols):
        grid_row = idx // n_cols
        grid_col = idx % n_cols
        variant_row = grid_row * 2
        cases_row = variant_row + 1
        fig.add_subplot(gs[variant_row, grid_col]).set_visible(False)
        fig.add_subplot(gs[cases_row, grid_col]).set_visible(False)

    if first_variant_ax is not None:
        handles, labels = first_variant_ax.get_legend_handles_labels()
        fig.legend(
            handles, labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.01),
            ncol=min(6, len(labels)),
            fontsize=legend_fs,
            frameon=True,
        )

    fig.subplots_adjust(bottom=0.06)

    return save_figure(fig, IMAGES_PATH, output_filename, show=show_plot)


# Plot 11 – State-level grid, sequences per capita

def plot_state_grid_per_capita(
    df_state: pd.DataFrame,
    df_country: pd.DataFrame,
    state_pops: dict[int, float],
    variants: list[str],
    color_map: dict[str, tuple],
    figsize: tuple = (24, 24),
    show_plot: bool = False,
    output_filename: str = "variant_development_states_per_capita.pdf",
) -> Path:
    """4-column grid of stacked area subplots showing sequences per capita
    per week, with a shared global y-axis across all states."""
    x_limits = (df_state["date"].min(), df_state["date"].max())

    state_totals = (
        df_state.groupby(["region", "region_name"])["count"]
        .sum()
        .reset_index()
        .sort_values("count", ascending=False)
    )

    # Pre-compute per-capita pivots and find global y-limit
    per_capita_pivots: dict[int, pd.DataFrame] = {}
    global_y_max = 0.0
    for _, row in state_totals.iterrows():
        state_id = row["region"]
        state_df = df_state[df_state["region"] == state_id]
        pivot = build_pivot(state_df, variants)
        pop = state_pops.get(state_id, 1.0)
        pivot_pc = pivot / pop
        per_capita_pivots[state_id] = pivot_pc
        week_max = pivot_pc.sum(axis=1).max()
        if week_max > global_y_max:
            global_y_max = week_max

    y_limit = global_y_max * 1.05

    n_states = len(state_totals)
    n_cols = 4
    n_rows = (n_states + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    axes_flat = axes.flatten()

    for idx, (_, row) in enumerate(state_totals.iterrows()):
        ax = axes_flat[idx]
        state_id = row["region"]
        state_name = to_english_state(row["region_name"])
        total_seq = int(row["count"])

        _plot_stacked_area_absolute(
            ax, per_capita_pivots[state_id], color_map,
            title=f"{state_name} ({total_seq:,} seq.)",
            ylabel="Seq. per Capita per Week",
            x_limits=x_limits,
            y_limit=y_limit,
        )
        ax.title.set_fontsize(FONT.TITLE_SMALL)

        if idx % n_cols != 0:
            ax.set_ylabel("")
        ax.set_xlabel("")

    for idx in range(n_states, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=min(6, len(labels)),
        fontsize=FONT.LEGEND,
        frameon=True,
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.04, hspace=0.4)

    return save_figure(fig, IMAGES_PATH_ABSOLUTE, output_filename, show=show_plot)


# Plot 12 – Cases-only 4x4 state grid

def plot_state_grid_cases_only(
    state_cases_df: pd.DataFrame,
    state_totals: pd.DataFrame,
    figsize: tuple = (20, 22),
    show_plot: bool = False,
    output_filename: str = "variant_development_states_cases_only.pdf",
) -> Path:
    """4-column grid showing only the per-state case timeline (cases/pop)."""

    x_limits = (state_cases_df["date"].min(), state_cases_df["date"].max())
    cases_y_max = state_cases_df["cases_per_pop"].max() * 1.05
    cases_y_lim = (0, cases_y_max)

    title_fs = 14
    ylabel_fs = 13
    tick_fs = 11
    xtick_fs = 9

    n_states = len(state_totals)
    n_cols = 4
    n_rows = (n_states + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    axes_flat = axes.flatten()

    for idx, (_, row) in enumerate(state_totals.iterrows()):
        ax = axes_flat[idx]
        state_id = row["region"]
        state_name = to_english_state(row["region_name"])

        s_cases = state_cases_df[state_cases_df["state_id"] == state_id]
        total_cases = int(s_cases["cases"].sum())
        _plot_cases_subplot(
            ax, s_cases,
            value_col="cases_per_pop",
            ylabel="Cases/pop",
            x_limits=x_limits,
            y_limits=cases_y_lim,
        )
        ax.set_title(
            f"{state_name} ({total_cases:,} cases)",
            fontsize=title_fs, fontweight="bold",
        )
        ax.yaxis.label.set_fontsize(ylabel_fs)
        ax.tick_params(axis="y", labelsize=tick_fs)
        ax.tick_params(axis="x", labelsize=xtick_fs)
        if idx % n_cols != 0:
            ax.set_ylabel("")
        ax.set_xlabel("")

    for idx in range(n_states, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.tight_layout()
    fig.subplots_adjust(hspace=0.45)

    return save_figure(fig, IMAGES_PATH, output_filename, show=show_plot)


# Plot 13 – Sequences-only 4x4 state grid (absolute counts)

def plot_state_grid_sequences_only(
    df_state: pd.DataFrame,
    variants: list[str],
    color_map: dict[str, tuple],
    figsize: tuple = (20, 22),
    show_plot: bool = False,
    output_filename: str = "variant_development_states_sequences_only.pdf",
    shared_y: bool = True,
) -> Path:
    """4-column grid showing only the variant stacked area (absolute counts).

    With ``shared_y`` (default) every row shares one linear y-axis, so sequence
    volumes are comparable across the states within a row while each row is still
    scaled to its own maximum."""

    # Give every variant a genuinely distinct colour for this dense 30-band grid,
    # rather than the tab20 pairs that read as duplicates.
    color_map = build_color_map_distinct(variants)

    x_limits = (df_state["date"].min(), df_state["date"].max())

    state_totals = (
        df_state.groupby(["region", "region_name"])["count"]
        .sum()
        .reset_index()
        .sort_values("count", ascending=False)
    )

    title_fs = 21
    ylabel_fs = 20
    tick_fs = 18
    xtick_fs = 16
    legend_fs = 17

    n_states = len(state_totals)
    n_cols = 4
    n_rows = (n_states + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=figsize, squeeze=False,
        sharey="row" if shared_y else False,
    )
    axes_flat = axes.flatten()

    for idx, (_, row) in enumerate(state_totals.iterrows()):
        ax = axes_flat[idx]
        state_id = row["region"]
        state_name = to_english_state(row["region_name"])
        total_seq = int(row["count"])

        state_df = df_state[df_state["region"] == state_id]
        pivot = build_pivot(state_df, variants)

        # Wrap long state names onto up to 2 lines (taller, not wider) so the
        # larger title font doesn't collide between adjacent columns.
        title = "\n".join(textwrap.wrap(
            f"{state_name} ({total_seq:,} seq.)", width=22,
            break_long_words=False, break_on_hyphens=False, max_lines=2,
        ))
        _plot_stacked_area_absolute(
            ax, pivot, color_map,
            title=title,
            x_limits=x_limits,
            label_holdout=False,
        )
        ax.title.set_fontsize(title_fs)
        ax.yaxis.label.set_fontsize(ylabel_fs)
        ax.tick_params(axis="y", labelsize=tick_fs)
        ax.tick_params(axis="x", labelsize=xtick_fs)
        # Keep the y-label only on the left column; with a shared y-axis matplotlib
        # already hides the inner panels' tick labels.
        if idx % n_cols != 0:
            ax.set_ylabel("")
        ax.set_xlabel("")

    for idx in range(n_states, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=min(6, len(labels)),
        fontsize=legend_fs,
        frameon=True,
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.05, hspace=0.45)

    return save_figure(fig, IMAGES_PATH, output_filename, show=show_plot)


# Plot 14 – Cases-only grid for BW SPRs

BW_STATE_ID = 8  # Baden-Württemberg state code


def plot_bw_spr_cases_only(
    ror_cases_df: pd.DataFrame,
    df_ror: pd.DataFrame,
    figsize: tuple = (18, 22),
    show_plot: bool = False,
    output_filename: str = "variant_development_bw_spr_cases_only.pdf",
) -> Path:
    """3-column x 4-row grid showing per-SPR case timeline for BW."""

    # Filter to BW SPRs (codes 8xx)
    bw_ror_codes = sorted(
        df_ror[df_ror["region"].astype(str).str.startswith("8")]["region"].unique(),
    )
    bw_cases = ror_cases_df[ror_cases_df["ror_code"].isin(bw_ror_codes)]

    spr_case_totals = (
        bw_cases.groupby("ror_code")["cases"].sum()
        .reset_index()
        .sort_values("cases", ascending=False)
    )

    ror_names = (
        df_ror[df_ror["region"].isin(bw_ror_codes)][["region", "region_name"]]
        .drop_duplicates()
        .set_index("region")["region_name"]
        .to_dict()
    )

    x_limits = (bw_cases["date"].min(), bw_cases["date"].max())
    cases_y_max = bw_cases["cases_per_pop"].max() * 1.05
    cases_y_lim = (0, cases_y_max)

    title_fs = 14
    ylabel_fs = 13
    tick_fs = 11
    xtick_fs = 9

    n_sprs = len(spr_case_totals)
    n_cols = 3
    n_rows = (n_sprs + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    axes_flat = axes.flatten()

    for idx, (_, row) in enumerate(spr_case_totals.iterrows()):
        ax = axes_flat[idx]
        ror_code = row["ror_code"]
        spr_name = ror_names.get(ror_code, str(ror_code))
        total_cases = int(row["cases"])

        s_cases = bw_cases[bw_cases["ror_code"] == ror_code]
        _plot_cases_subplot(
            ax, s_cases,
            value_col="cases_per_pop",
            ylabel="Cases/pop",
            x_limits=x_limits,
            y_limits=cases_y_lim,
        )
        ax.set_title(
            f"{spr_name} ({total_cases:,} cases)",
            fontsize=title_fs, fontweight="bold",
        )
        ax.yaxis.label.set_fontsize(ylabel_fs)
        ax.tick_params(axis="y", labelsize=tick_fs)
        ax.tick_params(axis="x", labelsize=xtick_fs)
        if idx % n_cols != 0:
            ax.set_ylabel("")
        ax.set_xlabel("")

    for idx in range(n_sprs, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.tight_layout()
    fig.subplots_adjust(hspace=0.45)

    return save_figure(fig, IMAGES_PATH, output_filename, show=show_plot)


# Plot 15 – Sequences-only grid for BW SPRs (absolute counts)

def plot_bw_spr_sequences_only(
    df_ror: pd.DataFrame,
    variants: list[str],
    color_map: dict[str, tuple],
    figsize: tuple = (18, 22),
    show_plot: bool = False,
    output_filename: str = "variant_development_bw_spr_sequences_only.pdf",
) -> Path:
    """3-column x 4-row grid showing variant stacked area (absolute counts)
    for Baden-Württemberg SPRs."""

    # Filter to BW SPRs (codes 8xx)
    bw_df = df_ror[df_ror["region"].astype(str).str.startswith("8")]
    x_limits = (bw_df["date"].min(), bw_df["date"].max())

    spr_totals = (
        bw_df.groupby(["region", "region_name"])["count"]
        .sum()
        .reset_index()
        .sort_values("count", ascending=False)
    )

    title_fs = 14
    ylabel_fs = 13
    tick_fs = 11
    xtick_fs = 9
    legend_fs = 10

    n_sprs = len(spr_totals)
    n_cols = 3
    n_rows = (n_sprs + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    axes_flat = axes.flatten()

    for idx, (_, row) in enumerate(spr_totals.iterrows()):
        ax = axes_flat[idx]
        ror_code = row["region"]
        spr_name = row["region_name"]
        total_seq = int(row["count"])

        spr_df = bw_df[bw_df["region"] == ror_code]
        pivot = build_pivot(spr_df, variants)

        _plot_stacked_area_absolute(
            ax, pivot, color_map,
            title=f"{spr_name} ({total_seq:,} seq.)",
            x_limits=x_limits,
            label_holdout=False,
        )
        ax.title.set_fontsize(title_fs)
        ax.yaxis.label.set_fontsize(ylabel_fs)
        ax.tick_params(axis="y", labelsize=tick_fs)
        ax.tick_params(axis="x", labelsize=xtick_fs)
        if idx % n_cols != 0:
            ax.set_ylabel("")
        ax.set_xlabel("")

    for idx in range(n_sprs, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=min(6, len(labels)),
        fontsize=legend_fs,
        frameon=True,
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.05, hspace=0.45)

    return save_figure(fig, IMAGES_PATH, output_filename, show=show_plot)


# Metadata

def _write_metadata(
    stem: str,
    *,
    top_n: int,
    highlight_n: int,
    n_lineages: int,
    total_seq: int,
    date_min: str,
    date_max: str,
    n_states: int,
) -> Path:
    """Write a short markdown file describing the generated plots."""
    IMAGES_PATH.mkdir(parents=True, exist_ok=True)
    out = IMAGES_PATH / f"{stem}_metadata.md"
    lines = [
        "# Variant Development Visualisations",
        "",
        f"**Data range:** {date_min} to {date_max}",
        f"**Graph date filter:** {GRAPH_START_DATE} to {GRAPH_END_DATE}",
        f"**Total sequences (country):** {total_seq:,}",
        f"**Unique lineages:** {n_lineages}",
        f"**States:** {n_states}",
        "",
        "## Plots",
        "",
        f"| File | Description |",
        f"|------|-------------|",
        f"| `{stem}_national` | Top {top_n} variants, stacked area, all colours, with case timeline |",
        f"| `{stem}_highlighted` | Top {top_n} variants, {highlight_n} highlighted, rest grey, with case timeline |",
        f"| `{stem}_states` | Top {top_n} variants by state (4-column grid) |",
        f"| `{stem}_states_cases` | Top {top_n} variants by state with per-state case timeline |",
        "",
        "### Absolute counts (subfolder `absolute_counts/`)",
        "",
        f"| File | Description |",
        f"|------|-------------|",
        f"| `{stem}_national_absolute` | Top {top_n} variants, raw weekly counts, with case timeline |",
        f"| `{stem}_highlighted_absolute` | Top {top_n} variants (raw counts), {highlight_n} highlighted, rest grey |",
        f"| `{stem}_states_absolute` | Top {top_n} variants raw counts by state (4-column grid) |",
        f"| `{stem}_states_cases_absolute` | Top {top_n} variants raw counts by state with case timeline |",
        f"| `{stem}_states_per_capita` | Top {top_n} variants seq/capita by state, shared y-axis |",
    ]
    out.write_text("\n".join(lines) + "\n")
    print(f"Saved: {out}")
    return out


# Entry point

def main(
    output_name: str = "variant_development",
    top_n: int = TOP_N_VARIANTS,
    highlight_n: int = HIGHLIGHT_N,
    show_plot: bool = False,
) -> None:
    """Generate all variant development plots and a metadata file."""
    print("Loading country-level variant data ...")
    df_country = load_country_data()
    n_lineages = df_country["lineage"].nunique()
    total_seq = int(df_country["count"].sum())
    date_min = df_country["date"].min().strftime("%Y-%m-%d")
    date_max = df_country["date"].max().strftime("%Y-%m-%d")
    print(f"  {n_lineages} unique lineages, {total_seq:,} total sequences.")

    print("Loading weekly COVID-19 case counts ...")
    cases_df = load_weekly_cases()
    print(f"  {len(cases_df)} weeks of case data.")

    print("Loading state-level variant data ...")
    df_state = load_state_data()
    n_states = df_state["region_name"].nunique()
    print(f"  {n_states} states.")

    print("Loading state-level weekly case counts ...")
    state_cases_df = load_state_weekly_cases()
    print(f"  {len(state_cases_df)} state-week rows.")

    print("Loading state populations ...")
    state_pops = load_state_populations()
    print(f"  {len(state_pops)} states with population data.")

    # Compute variant list and colour map once for consistency across all plots
    variants = get_top_variants(df_country, top_n)
    color_map = build_color_map_full(variants)

    stem = Path(output_name).stem

    print("\n[1/16] National stacked area chart ...")
    plot_national(
        df_country, cases_df, variants, color_map,
        show_plot=show_plot,
        output_filename=f"{stem}_national.pdf",
    )

    print("\n[1b/16] National stacked area with phase labels ...")
    plot_national_phases(
        df_country, cases_df, variants, color_map,
        show_plot=show_plot,
        output_filename=f"{stem}_national_phases.pdf",
    )

    print("\n[1c/16] National phases with only top-15 highlighted ...")
    plot_national_phases(
        df_country, cases_df, variants, color_map,
        show_plot=show_plot,
        output_filename=f"{stem}_national_phases_15.pdf",
        highlight_n=15,
    )

    print("\n[2/16] Highlighted variant chart ...")
    plot_national_highlighted(
        df_country, cases_df, variants, highlight_n=highlight_n,
        show_plot=show_plot,
        output_filename=f"{stem}_highlighted.pdf",
    )

    print("\n[3/15] State-level grid ...")
    plot_state_grid(
        df_state, variants, color_map,
        show_plot=show_plot,
        output_filename=f"{stem}_states.pdf",
    )

    print("\n[4/15] State-level grid with case counts ...")
    plot_state_grid_with_cases(
        df_state, state_cases_df, variants, color_map,
        show_plot=show_plot,
        output_filename=f"{stem}_states_cases.pdf",
    )

    print("\n[5/16] National absolute counts ...")
    plot_national_absolute(
        df_country, cases_df, variants, color_map,
        show_plot=show_plot,
        output_filename=f"{stem}_national_absolute.pdf",
    )

    print("\n[5b/16] National absolute counts with phase labels ...")
    plot_national_absolute_phases(
        df_country, cases_df, variants, color_map,
        show_plot=show_plot,
        output_filename=f"{stem}_national_absolute_phases.pdf",
    )

    print("\n[6/16] Highlighted absolute counts ...")
    plot_national_highlighted_absolute(
        df_country, cases_df, variants, highlight_n=highlight_n,
        show_plot=show_plot,
        output_filename=f"{stem}_highlighted_absolute.pdf",
    )

    print("\n[7/15] State-level grid absolute counts ...")
    plot_state_grid_absolute(
        df_state, variants, color_map,
        show_plot=show_plot,
        output_filename=f"{stem}_states_absolute.pdf",
    )

    plot_state_grid_absolute(
        df_state, variants, color_map,
        show_plot=show_plot,
        output_filename=f"{stem}_states_absolute_shared_y.pdf",
        shared_y=True,
    )

    print("\n[8/15] State-level grid with cases, absolute counts ...")
    plot_state_grid_with_cases_absolute(
        df_state, state_cases_df, variants, color_map,
        show_plot=show_plot,
        output_filename=f"{stem}_states_cases_absolute.pdf",
    )

    print("\n[9/15] Top-3 / bottom-3 states grid ...")
    plot_state_grid_top_bottom(
        df_state, state_cases_df, variants, color_map,
        show_plot=show_plot,
        output_filename=f"{stem}_states_top_bottom.pdf",
    )

    print("\n[10/15] Compact 4x4 state grid (larger text) ...")
    plot_state_grid_with_cases_compact(
        df_state, state_cases_df, variants, color_map,
        show_plot=show_plot,
        output_filename=f"{stem}_states_cases_compact.pdf",
    )

    print("\n[11/15] State-level grid per capita ...")
    plot_state_grid_per_capita(
        df_state, df_country, state_pops, variants, color_map,
        show_plot=show_plot,
        output_filename=f"{stem}_states_per_capita.pdf",
    )

    # Pre-compute state_totals for the cases-only plot
    state_totals = (
        df_state.groupby(["region", "region_name"])["count"]
        .sum()
        .reset_index()
        .sort_values("count", ascending=False)
    )

    print("\n[12/15] Cases-only state grid ...")
    plot_state_grid_cases_only(
        state_cases_df, state_totals,
        show_plot=show_plot,
        output_filename=f"{stem}_states_cases_only.pdf",
    )

    print("\n[13/15] Sequences-only state grid ...")
    plot_state_grid_sequences_only(
        df_state, variants, color_map,
        show_plot=show_plot,
        output_filename=f"{stem}_states_sequences_only.pdf",
    )

    print("\nLoading ROR (SPR) level data ...")
    df_ror = load_ror_data()
    ror_cases_df = load_ror_weekly_cases()
    print(f"  {df_ror['region'].nunique()} RORs in variant data, "
          f"{len(ror_cases_df)} ROR-week rows in case data.")

    print("\n[14/15] BW SPR cases-only grid ...")
    plot_bw_spr_cases_only(
        ror_cases_df, df_ror,
        show_plot=show_plot,
        output_filename=f"{stem}_bw_spr_cases_only.pdf",
    )

    print("\n[15/15] BW SPR sequences-only grid ...")
    plot_bw_spr_sequences_only(
        df_ror, variants, color_map,
        show_plot=show_plot,
        output_filename=f"{stem}_bw_spr_sequences_only.pdf",
    )

    _write_metadata(
        stem, top_n=top_n, highlight_n=highlight_n,
        n_lineages=n_lineages, total_seq=total_seq,
        date_min=date_min, date_max=date_max, n_states=n_states,
    )

    print("\nAll variant development plots complete.")


# Public re-exports for visualisations_and_calculations.ml_results.*
# The ml_results sub-package reuses the same pandemic-phase / cases-bottom-panel
# layout defined here. Keep the internal names underscored to avoid touching
# ~20 call sites here, but expose stable aliases for downstream use.
load_main_phases = _load_main_phases
draw_phase_spans = _draw_phase_spans
plot_cases_subplot = _plot_cases_subplot


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stacked area charts of SARS-CoV-2 variant proportions over time.",
    )
    parser.add_argument(
        "--output", type=str, default="variant_development",
        help="Base output filename (extensions appended)",
    )
    parser.add_argument(
        "--top-n", type=int, default=TOP_N_VARIANTS,
        help="Number of top variants to show",
    )
    parser.add_argument(
        "--highlight-n", type=int, default=HIGHLIGHT_N,
        help="Number of variants to highlight with distinct colours",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Show plots interactively",
    )
    args = parser.parse_args()

    main(
        output_name=args.output, top_n=args.top_n,
        highlight_n=args.highlight_n, show_plot=args.show,
    )
