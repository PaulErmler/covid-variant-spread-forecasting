"""
Regional COVID-19 metric map visualisations.

For each of five metrics (cases, sequences, cases/population,
sequences/population, sequences/cases) this script produces:
  - Dot/bubble maps at 4 aggregation levels (county, LMR, SPR, state).
  - Choropleth/heatmaps at the same 4 levels.
  - Per-phase variants of each plot (2x3 grid for the 6 main phases).
  - Per-plot markdown with every region's value.
  - Summary statistics markdown per metric.

Output directory:
    IMAGES_BASE_PATH / dataset_analysis / regional_metrics
"""

import argparse
import multiprocessing as mp
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from config import (
    AMR_CODE,
    AMR_NAME,
    AMR_SHAPEFILE_PATH,
    COUNTY_AGGREGATED_VARIANT_DATA_FILENAME,
    COUNTY_CODE,
    COUNTY_NAME,
    COUNTY_REGION_FEATURES_OUTPUT_FILENAME,
    COUNTY_SHAPEFILE_PATH,
    AMR_AGGREGATED_VARIANT_DATA_FILENAME,
    GRAPH_END_DATE,
    GRAPH_START_DATE,
    PHASES_CSV_PATH,
    REGION_FEATURES_OUTPUT_PATH,
    REGION_MAPPING_CSV_PATH,
    ROR_AGGREGATED_VARIANT_DATA_FILENAME,
    ROR_CODE,
    ROR_NAME,
    ROR_SHAPEFILE_PATH,
    STATE_AGGREGATED_VARIANT_DATA_FILENAME,
    STATE_CODE,
    STATE_NAME,
    STATE_SHAPEFILE_PATH,
    IMAGES_BASE_PATH,
    VARIANT_AGGREGATED_DIR,
)
from visualisations_and_calculations.common.style import (
    COLORS,
    FONT,
    apply_style,
    save_figure,
)

apply_style()

OUTPUT_BASE = IMAGES_BASE_PATH / "dataset_analysis" / "regional_metrics"

# Metrics

METRIC_COLS = [
    "cases",
    "sequences",
    "cases_per_pop",
    "sequences_per_pop",
    "sequences_per_case",
]

METRIC_DISPLAY = {
    "cases": "Total Cases",
    "sequences": "Total Sequences",
    "cases_per_pop": "Cases / Population",
    "sequences_per_pop": "Sequences / Population",
    "sequences_per_case": "Sequences / Cases",
}

# Upper bounds for colorbar capping (None = auto)
METRIC_VMAX_CAP = {
    "sequences_per_case": 0.1,
}

# Fixed legend tick values + labels for specific metrics (last may use "+" suffix)
METRIC_LEGEND_TICKS: Dict[str, list] = {
    "sequences_per_case": [0.01, 0.05, 0.1],
}
METRIC_LEGEND_LABELS: Dict[str, list] = {
    "sequences_per_case": ["0.01", "0.05", "0.1+"],
}


# Level registry

def _county_code_transform(s):
    return (s.astype(int) // 1000).astype(int)


def _int_transform(s):
    return s.astype(int)


def _state_filter(gdf):
    if 9 in gdf["GF"].values:
        return gdf[gdf["GF"] == 9]
    return gdf[gdf["GF"] == 4]


@dataclass
class LevelConfig:
    name: str
    display_name: str
    shapefile_path: Path
    shape_code_col: str
    shape_code_transform: Callable
    shape_filter: Optional[Callable]
    mapping_code_col: str
    mapping_name_col: str
    seq_filename: str


LEVELS = {
    "county": LevelConfig(
        name="county",
        display_name="County",
        shapefile_path=COUNTY_SHAPEFILE_PATH,
        shape_code_col="SN_KRG",
        shape_code_transform=_county_code_transform,
        shape_filter=None,
        mapping_code_col=COUNTY_CODE,
        mapping_name_col=COUNTY_NAME,
        seq_filename=COUNTY_AGGREGATED_VARIANT_DATA_FILENAME,
    ),
    "lmr": LevelConfig(
        name="lmr",
        display_name="LMR",
        shapefile_path=AMR_SHAPEFILE_PATH,
        shape_code_col="SN_AMR",
        shape_code_transform=_int_transform,
        shape_filter=None,
        mapping_code_col=AMR_CODE,
        mapping_name_col=AMR_NAME,
        seq_filename=AMR_AGGREGATED_VARIANT_DATA_FILENAME,
    ),
    "spr": LevelConfig(
        name="spr",
        display_name="SPR",
        shapefile_path=ROR_SHAPEFILE_PATH,
        shape_code_col="SN_ROR",
        shape_code_transform=_int_transform,
        shape_filter=None,
        mapping_code_col=ROR_CODE,
        mapping_name_col=ROR_NAME,
        seq_filename=ROR_AGGREGATED_VARIANT_DATA_FILENAME,
    ),
    "state": LevelConfig(
        name="state",
        display_name="State",
        shapefile_path=STATE_SHAPEFILE_PATH,
        shape_code_col="AGS",
        shape_code_transform=_int_transform,
        shape_filter=_state_filter,
        mapping_code_col=STATE_CODE,
        mapping_name_col=STATE_NAME,
        seq_filename=STATE_AGGREGATED_VARIANT_DATA_FILENAME,
    ),
}


# Geodata loading

def load_geodata(level: LevelConfig) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(level.shapefile_path)
    if level.shape_filter is not None:
        gdf = level.shape_filter(gdf)
    gdf["region_code"] = level.shape_code_transform(gdf[level.shape_code_col])
    return gdf


def load_state_boundaries(ref_crs) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(STATE_SHAPEFILE_PATH)
    gdf = _state_filter(gdf)
    return gdf.to_crs(ref_crs)


def load_county_background(ref_crs) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(COUNTY_SHAPEFILE_PATH)
    return gdf.to_crs(ref_crs)


# Phase loading

def load_main_phases() -> pd.DataFrame:
    df = pd.read_csv(PHASES_CSV_PATH)
    df["phase"] = df["phase"].astype(str)
    main = df[df["phase"].isin(["3", "4", "5", "6", "7", "8"])].copy()
    return main.sort_values("start_date").reset_index(drop=True)


# Data loading

def load_county_weekly() -> pd.DataFrame:
    """Load county-level weekly cases + population (all weeks in analysis window)."""
    path = REGION_FEATURES_OUTPUT_PATH / COUNTY_REGION_FEATURES_OUTPUT_FILENAME
    df = pd.read_csv(
        path,
        usecols=["COUNTY_CODE", "year-week", "isSunday",
                 "newly_infected_7d_sum", "total_pop"],
    )
    df = df[df["isSunday"] == 1].copy()
    df = df[
        (df["year-week"] >= GRAPH_START_DATE)
        & (df["year-week"] <= GRAPH_END_DATE)
    ]
    df["COUNTY_CODE"] = df["COUNTY_CODE"].astype(int)
    return df


def aggregate_county_to_window(
    county_weekly: pd.DataFrame,
    start_week: str,
    end_week: str,
) -> pd.DataFrame:
    """Sum cases and get population for a week range."""
    sub = county_weekly[
        (county_weekly["year-week"] >= start_week)
        & (county_weekly["year-week"] <= end_week)
    ]
    agg = (
        sub.groupby("COUNTY_CODE")
        .agg(cases=("newly_infected_7d_sum", "sum"),
             population=("total_pop", "first"))
        .reset_index()
    )
    return agg


def aggregate_cases_to_level(
    county_df: pd.DataFrame,
    level: LevelConfig,
    region_mapping: pd.DataFrame,
) -> pd.DataFrame:
    if level.name == "county":
        return county_df.rename(columns={"COUNTY_CODE": "region_code"})
    merged = county_df.merge(
        region_mapping[["COUNTY_CODE", level.mapping_code_col]].drop_duplicates(),
        on="COUNTY_CODE",
        how="left",
    )
    agg = (
        merged.groupby(level.mapping_code_col)
        .agg(cases=("cases", "sum"), population=("population", "sum"))
        .reset_index()
        .rename(columns={level.mapping_code_col: "region_code"})
    )
    agg["region_code"] = agg["region_code"].astype(int)
    return agg


def load_sequence_data(level: LevelConfig) -> pd.DataFrame:
    """Load the full sequence CSV for a level (called once per level)."""
    path = VARIANT_AGGREGATED_DIR / level.seq_filename
    df = pd.read_csv(path, usecols=["region", "CALENDAR_YEAR_WEEK", "count"])
    df = df[
        (df["CALENDAR_YEAR_WEEK"] >= GRAPH_START_DATE)
        & (df["CALENDAR_YEAR_WEEK"] <= GRAPH_END_DATE)
    ]
    df["region"] = df["region"].astype(int)
    return df


def aggregate_sequences(
    seq_raw: pd.DataFrame,
    start_week: str,
    end_week: str,
) -> pd.DataFrame:
    """Aggregate pre-loaded sequence data to a week window."""
    sub = seq_raw[
        (seq_raw["CALENDAR_YEAR_WEEK"] >= start_week)
        & (seq_raw["CALENDAR_YEAR_WEEK"] <= end_week)
    ]
    agg = sub.groupby("region")["count"].sum().reset_index()
    agg.columns = ["region_code", "sequences"]
    return agg


def compute_metrics(
    cases_pop: pd.DataFrame,
    seq: pd.DataFrame,
) -> pd.DataFrame:
    df = cases_pop.merge(seq, on="region_code", how="left")
    df["sequences"] = df["sequences"].fillna(0)
    df["cases_per_pop"] = df["cases"] / df["population"]
    df["sequences_per_pop"] = df["sequences"] / df["population"]
    df["sequences_per_case"] = df["sequences"] / df["cases"]
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


# Plot helpers

def _nice_round(x: float) -> float:
    """Round *x* to the nearest 'nice' number (1, 2, or 5 times a power of 10)."""
    if x == 0:
        return 0.0
    exp = np.floor(np.log10(abs(x)))
    base = 10.0 ** exp
    candidates = np.array([1, 2, 5, 10]) * base
    return float(candidates[np.argmin(np.abs(candidates - abs(x)))] * np.sign(x))


def _nice_legend_values(values: pd.Series, n: int = 4) -> np.ndarray:
    """Return up to *n* nicely-rounded representative values spanning the data range."""
    vals = values.dropna()
    if len(vals) == 0:
        return np.array([])
    vmin, vmax = float(vals.min()), float(vals.max())
    if vmax <= vmin:
        return np.array([_nice_round(vmin)])
    raw = np.linspace(vmin, vmax, n + 2)[1:-1]
    nice = np.array([_nice_round(v) for v in raw])
    nice = np.append(nice, _nice_round(vmax))
    nice = np.unique(nice)
    nice = nice[(nice >= vmin) & (nice <= vmax)]
    if len(nice) > n:
        idx = np.round(np.linspace(0, len(nice) - 1, n)).astype(int)
        nice = nice[idx]
    return nice


def _dot_sizes(
    values: pd.Series,
    level_name: str,
    global_vmin: Optional[float] = None,
    global_vmax: Optional[float] = None,
) -> pd.Series:
    max_sz = 150 if level_name == "county" else 400
    min_sz = 3 if level_name == "county" else 20
    vmin = global_vmin if global_vmin is not None else values.min()
    vmax = global_vmax if global_vmax is not None else values.max()
    if vmax > vmin:
        clamped = values.clip(upper=vmax)
        return min_sz + (clamped - vmin) / (vmax - vmin) * (max_sz - min_sz)
    return pd.Series(min_sz, index=values.index)


def _add_size_legend(
    target,
    values: pd.Series,
    level_name: str,
    metric_col: str,
    n_sizes: int = 4,
    global_vmin: Optional[float] = None,
    global_vmax: Optional[float] = None,
    **legend_kwargs,
) -> None:
    """Add a dot-size legend to *target* (an Axes or Figure).

    Creates proxy scatter artists for nicely-rounded representative values
    and places them in a legend.
    """
    # Use fixed legend ticks if defined for this metric, else auto-compute
    if metric_col in METRIC_LEGEND_TICKS:
        nice_vals = np.array(METRIC_LEGEND_TICKS[metric_col])
        labels = METRIC_LEGEND_LABELS[metric_col]
    else:
        nice_vals = _nice_legend_values(values, n=n_sizes)
        labels = None
    if len(nice_vals) == 0:
        return
    sizes = _dot_sizes(
        pd.Series(nice_vals),
        level_name,
        global_vmin=global_vmin,
        global_vmax=global_vmax,
    )

    def _fmt(v: float) -> str:
        if abs(v) >= 1_000:
            return f"{v:,.0f}"
        if abs(v) >= 1:
            return f"{v:.1f}"
        return f"{v:.4g}"

    if labels is None:
        labels = [_fmt(v) for v in nice_vals]

    handles = [
        plt.scatter([], [], s=float(s), color=COLORS.BLUE, alpha=0.6,
                    edgecolors="white", linewidth=0.3, label=lbl)
        for lbl, s in zip(labels, sizes)
    ]
    defaults = dict(
        loc="lower right",
        title=METRIC_DISPLAY.get(metric_col, metric_col),
        fontsize=FONT.LEGEND,
        title_fontsize=FONT.ANNOT_NORMAL,
        framealpha=0.9,
        labelspacing=1.2,
        borderpad=1.0,
    )
    defaults.update(legend_kwargs)
    target.legend(handles=handles, **defaults)


def _get_metric_vmax(metric_col: str, vals: pd.Series) -> float:
    """Get capped vmax for a metric."""
    vmax = vals.max() if len(vals) else 1
    cap = METRIC_VMAX_CAP.get(metric_col)
    if cap:
        vmax = min(vmax, cap)
    return vmax


def plot_dot_map(
    ax: plt.Axes,
    gdf: gpd.GeoDataFrame,
    metrics_df: pd.DataFrame,
    metric_col: str,
    level_name: str,
    centroids_xy: pd.DataFrame,
    county_bg: gpd.GeoDataFrame,
    state_gdf: gpd.GeoDataFrame,
    title: str,
    show_legend: bool = False,
    global_vmin: Optional[float] = None,
    global_vmax: Optional[float] = None,
    title_fontsize: float = FONT.TITLE_MEDIUM,
) -> Optional[pd.Series]:
    """Draw a dot/bubble map.

    *centroids_xy* is a DataFrame with columns [region_code, cx, cy]
    pre-computed from the level geodata.

    Returns the metric values used for sizing (for collecting across phases),
    or ``None`` when no data is available.
    """
    county_bg.plot(
        ax=ax, color=COLORS.MAP_BG,
        edgecolor=COLORS.MAP_INNER, linewidth=0.15,
        rasterized=True,
    )
    state_gdf.boundary.plot(
        ax=ax, color=COLORS.MAP_BOUNDARY, linewidth=1.0, zorder=3,
    )
    merged = centroids_xy.merge(
        metrics_df[["region_code", metric_col]], on="region_code", how="inner",
    ).dropna(subset=[metric_col])
    if merged.empty:
        ax.set_title(title, fontsize=title_fontsize, fontweight="bold", pad=6)
        ax.set_axis_off()
        return None
    # Apply metric cap for single-plot case (phase plots pass pre-capped vmax)
    if global_vmax is None:
        cap = METRIC_VMAX_CAP.get(metric_col)
        if cap:
            global_vmax = min(float(merged[metric_col].max()), cap)
            global_vmin = global_vmin if global_vmin is not None else float(merged[metric_col].min())
    sizes = _dot_sizes(merged[metric_col], level_name,
                       global_vmin=global_vmin, global_vmax=global_vmax)
    ax.scatter(
        merged["cx"], merged["cy"],
        s=sizes, color=COLORS.BLUE, alpha=0.6,
        edgecolors="white", linewidth=0.3, zorder=4,
    )
    if show_legend:
        _add_size_legend(ax, merged[metric_col], level_name, metric_col,
                         global_vmin=global_vmin, global_vmax=global_vmax)
    ax.set_title(title, fontsize=title_fontsize, fontweight="bold", pad=6)
    ax.set_axis_off()
    return merged[metric_col]


def plot_choropleth(
    ax: plt.Axes,
    gdf: gpd.GeoDataFrame,
    metrics_df: pd.DataFrame,
    metric_col: str,
    state_gdf: gpd.GeoDataFrame,
    title: str,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    add_colorbar: bool = True,
    cmap: str = "OrRd",
    norm=None,
) -> None:
    plot_gdf = gdf.merge(
        metrics_df[["region_code", metric_col]], on="region_code", how="left",
    )
    legend_kwds = {
        "shrink": 0.6,
        "label": METRIC_DISPLAY.get(metric_col, metric_col),
        "pad": 0.02,
    }

    plot_kwargs = dict(
        column=metric_col, ax=ax, cmap=cmap,
        legend=add_colorbar,
        legend_kwds=legend_kwds if add_colorbar else None,
        missing_kwds={"color": COLORS.MAP_BG},
        edgecolor=COLORS.MAP_INNER, linewidth=0.15, rasterized=True,
    )
    if norm is not None:
        plot_kwargs["norm"] = norm
    else:
        plot_kwargs["vmin"] = vmin
        plot_kwargs["vmax"] = vmax
    plot_gdf.plot(**plot_kwargs)
    state_gdf.boundary.plot(
        ax=ax, color=COLORS.MAP_BOUNDARY, linewidth=1.0, zorder=3,
    )
    ax.set_title(title, fontsize=FONT.TITLE_MEDIUM, fontweight="bold", pad=6)
    ax.set_axis_off()


# Figure builders

def create_single_dot(
    level_name: str,
    display_name: str,
    gdf: gpd.GeoDataFrame,
    metrics_df: pd.DataFrame,
    metric_col: str,
    centroids_xy: pd.DataFrame,
    county_bg: gpd.GeoDataFrame,
    state_gdf: gpd.GeoDataFrame,
    output_dir: Path,
    filename_stem: str,
    show_legend: bool = False,
) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8, 10))
    title = f"{METRIC_DISPLAY[metric_col]} \u2014 {display_name} Level"
    plot_dot_map(ax, gdf, metrics_df, metric_col, level_name,
                 centroids_xy, county_bg, state_gdf, title,
                 show_legend=show_legend)
    fig.tight_layout()
    save_figure(fig, output_dir, f"{filename_stem}.pdf")


def create_single_choropleth(
    display_name: str,
    gdf: gpd.GeoDataFrame,
    metrics_df: pd.DataFrame,
    metric_col: str,
    state_gdf: gpd.GeoDataFrame,
    output_dir: Path,
    filename_stem: str,
) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8, 10))
    title = f"{METRIC_DISPLAY[metric_col]} \u2014 {display_name} Level"
    vals = metrics_df[metric_col].dropna()
    vmax = _get_metric_vmax(metric_col, vals)
    plot_choropleth(ax, gdf, metrics_df, metric_col, state_gdf, title,
                    vmin=0, vmax=vmax, add_colorbar=False)
    norm = Normalize(vmin=0, vmax=vmax)
    sm = ScalarMappable(cmap="OrRd", norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.04, location="bottom")
    cbar.set_label(METRIC_DISPLAY.get(metric_col, metric_col), fontsize=FONT.AXIS_LABEL)
    cbar.ax.tick_params(labelsize=FONT.TICK_NORMAL)
    fig.tight_layout()
    save_figure(fig, output_dir, f"{filename_stem}.pdf")


def create_phase_dot(
    level_name: str,
    display_name: str,
    gdf: gpd.GeoDataFrame,
    phase_metrics: Dict[str, pd.DataFrame],
    metric_col: str,
    centroids_xy: pd.DataFrame,
    county_bg: gpd.GeoDataFrame,
    state_gdf: gpd.GeoDataFrame,
    phases_df: pd.DataFrame,
    output_dir: Path,
    filename_stem: str,
    show_legend: bool = False,
) -> None:
    # Shared vmin/vmax across all phases for consistent dot sizing
    all_vals = pd.concat(
        [pm[metric_col] for pm in phase_metrics.values()],
        ignore_index=True,
    ).dropna()
    global_vmin = float(all_vals.min()) if len(all_vals) else 0.0
    global_vmax = float(all_vals.max()) if len(all_vals) else 1.0
    cap = METRIC_VMAX_CAP.get(metric_col)
    if cap:
        global_vmax = min(global_vmax, cap)

    # 2 columns x 3 rows (portrait) \u2014 suits Germany's tall aspect ratio
    fig, axes = plt.subplots(3, 2, figsize=(12, 20))
    fig.subplots_adjust(left=0.02, right=0.98,
                        bottom=0.07 if show_legend else 0.02,
                        top=0.98, wspace=0.05, hspace=0.10)
    axes_flat = axes.flatten()
    for i, (_, row) in enumerate(phases_df.iterrows()):
        p = str(row["phase"])
        # Phase number only — full descriptions collide in the narrow two-column layout.
        label = f"Phase {p}"
        plot_dot_map(
            axes_flat[i], gdf, phase_metrics[p], metric_col,
            level_name, centroids_xy, county_bg, state_gdf, label,
            show_legend=False,
            global_vmin=global_vmin, global_vmax=global_vmax,
            title_fontsize=FONT.TITLE_LARGE,
        )

    if show_legend:
        _add_size_legend(
            fig, all_vals, level_name, metric_col,
            global_vmin=global_vmin, global_vmax=global_vmax,
            loc="lower center", ncol=5,
            bbox_to_anchor=(0.5, 0.005),
            fontsize=FONT.ANNOT_LARGE,
            title_fontsize=FONT.TITLE_MEDIUM,
        )

    save_figure(fig, output_dir, f"{filename_stem}.pdf")


def create_phase_choropleth(
    display_name: str,
    gdf: gpd.GeoDataFrame,
    phase_metrics: Dict[str, pd.DataFrame],
    metric_col: str,
    state_gdf: gpd.GeoDataFrame,
    phases_df: pd.DataFrame,
    output_dir: Path,
    filename_stem: str,
) -> None:
    # Compute shared vmin/vmax across all phases, apply cap
    all_vals = pd.concat(
        [pm[metric_col] for pm in phase_metrics.values()],
        ignore_index=True,
    ).dropna()
    vmax = _get_metric_vmax(metric_col, all_vals)

    fig, axes = plt.subplots(2, 3, figsize=(18, 16))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.10, top=0.92,
                        wspace=0.05, hspace=0.12)
    axes_flat = axes.flatten()
    for i, (_, row) in enumerate(phases_df.iterrows()):
        p = str(row["phase"])
        label = f"Phase {p}: {row['description']}"
        plot_choropleth(
            axes_flat[i], gdf, phase_metrics[p], metric_col,
            state_gdf, label,
            vmin=0, vmax=vmax, add_colorbar=False,
        )

    cbar_ax = fig.add_axes([0.25, 0.03, 0.50, 0.02])  # [left, bottom, width, height]
    norm = Normalize(vmin=0, vmax=vmax)
    sm = ScalarMappable(cmap="OrRd", norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label(METRIC_DISPLAY.get(metric_col, metric_col), fontsize=FONT.AXIS_LABEL)
    cbar.ax.tick_params(labelsize=FONT.TICK_NORMAL)

    fig.suptitle(
        f"{METRIC_DISPLAY[metric_col]} by Phase \u2014 {display_name} Level",
        fontsize=FONT.TITLE_LARGE, fontweight="bold",
    )
    save_figure(fig, output_dir, f"{filename_stem}.pdf")


# Per-plot data markdown

def _build_region_name_lookup(
    region_mapping: pd.DataFrame,
    level: LevelConfig,
) -> Dict[int, str]:
    sub = (
        region_mapping[[level.mapping_code_col, level.mapping_name_col]]
        .drop_duplicates(subset=[level.mapping_code_col])
    )
    return dict(zip(
        sub[level.mapping_code_col].astype(int),
        sub[level.mapping_name_col],
    ))


def write_plot_data_md(
    metrics_df: pd.DataFrame,
    metric_col: str,
    level: LevelConfig,
    name_lookup: Dict[int, str],
    timeframe: str,
    output_dir: Path,
    filename_stem: str,
) -> None:
    """Write a markdown file listing the metric value for every region."""
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = METRIC_VMAX_CAP.get(metric_col)

    df = metrics_df[["region_code", metric_col]].copy()
    df["region_name"] = df["region_code"].map(name_lookup)
    df = df.sort_values(metric_col, ascending=False, na_position="last")

    vals = df[metric_col].dropna()
    n_capped = int((vals > cap).sum()) if cap else 0

    lines = [
        f"# {METRIC_DISPLAY[metric_col]} \u2014 {level.display_name} Level",
        "",
        f"**Metric:** {metric_col}",
        f"**Timeframe:** {timeframe}",
        f"**Aggregation level:** {level.display_name} ({len(df)} regions)",
    ]
    if cap:
        lines.append(f"**Plot colorbar capped at:** {cap}")
        if n_capped:
            lines.append(f"**Regions exceeding cap:** {n_capped}")
    lines += [
        "",
        "## Summary",
        "",
        f"- **Mean:** {vals.mean():.6g}" if len(vals) else "- **Mean:** N/A",
        f"- **Median:** {vals.median():.6g}" if len(vals) else "- **Median:** N/A",
        f"- **Std:** {vals.std():.6g}" if len(vals) else "- **Std:** N/A",
        f"- **Min:** {vals.min():.6g}" if len(vals) else "- **Min:** N/A",
        f"- **Max:** {vals.max():.6g}" if len(vals) else "- **Max:** N/A",
        "",
        "## Per-Region Values",
        "",
        f"| Code | Name | {METRIC_DISPLAY[metric_col]} | Capped |" if cap
        else f"| Code | Name | {METRIC_DISPLAY[metric_col]} |",
        "|-----:|------|------:|:------:|" if cap
        else "|-----:|------|------:|",
    ]
    for _, row in df.iterrows():
        code = int(row["region_code"])
        name = row.get("region_name", "")
        if pd.isna(name):
            name = ""
        v = row[metric_col]
        v_str = f"{v:.6g}" if pd.notna(v) else "N/A"
        if cap:
            capped = "yes" if (pd.notna(v) and v > cap) else ""
            lines.append(f"| {code} | {name} | {v_str} | {capped} |")
        else:
            lines.append(f"| {code} | {name} | {v_str} |")

    out = output_dir / f"{filename_stem}.md"
    out.write_text("\n".join(lines) + "\n")


def _clamped_timeframe(prow: pd.Series) -> str:
    """Return the effective timeframe string, clamped to the analysis window."""
    start = max(prow["start_date"], GRAPH_START_DATE)
    end = min(prow["end_date"], GRAPH_END_DATE)
    return f"{start} \u2013 {end}"


def write_phase_plot_data_md(
    phase_metrics: Dict[str, pd.DataFrame],
    metric_col: str,
    level: LevelConfig,
    name_lookup: Dict[int, str],
    phases_df: pd.DataFrame,
    output_dir: Path,
    filename_stem: str,
) -> None:
    """Write a markdown file with all phase summaries first, then per-region details."""
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = METRIC_VMAX_CAP.get(metric_col)

    lines = [
        f"# {METRIC_DISPLAY[metric_col]} by Phase \u2014 {level.display_name} Level",
        "",
        f"**Metric:** {metric_col}",
        f"**Aggregation level:** {level.display_name}",
    ]
    if cap:
        lines.append(f"**Plot colorbar capped at:** {cap}")
    lines += [
        "",
        "## Phase Summaries",
        "",
        "| Phase | Timeframe | N Regions | Mean | Median | Std | Min | Max |",
        "|-------|-----------|----------:|-----:|-------:|----:|----:|----:|",
    ]

    phase_details: List[Tuple[str, str, str, pd.DataFrame]] = []
    for _, prow in phases_df.iterrows():
        p = str(prow["phase"])
        desc = prow["description"]
        tf = _clamped_timeframe(prow)
        df = phase_metrics[p][["region_code", metric_col]].copy()
        df["region_name"] = df["region_code"].map(name_lookup)
        df = df.sort_values(metric_col, ascending=False, na_position="last")
        vals = df[metric_col].dropna()

        if len(vals):
            lines.append(
                f"| {p}: {desc} | {tf} | {len(vals)} | {vals.mean():.6g} "
                f"| {vals.median():.6g} | {vals.std():.6g} | {vals.min():.6g} "
                f"| {vals.max():.6g} |"
            )
        else:
            lines.append(f"| {p}: {desc} | {tf} | 0 | N/A | N/A | N/A | N/A | N/A |")

        phase_details.append((p, desc, tf, df))

    lines += ["", "---", ""]
    for p, desc, tf, df in phase_details:
        vals = df[metric_col].dropna()
        n_capped = int((vals > cap).sum()) if cap else 0
        lines += [
            f"## Phase {p}: {desc}",
            "",
            f"**Timeframe:** {tf}",
        ]
        if cap and n_capped:
            lines.append(f"**Regions exceeding cap ({cap}):** {n_capped}")
        lines += [
            "",
            f"| Code | Name | {METRIC_DISPLAY[metric_col]} | Capped |" if cap
            else f"| Code | Name | {METRIC_DISPLAY[metric_col]} |",
            "|-----:|------|------:|:------:|" if cap
            else "|-----:|------|------:|",
        ]
        for _, row in df.iterrows():
            code = int(row["region_code"])
            name = row.get("region_name", "")
            if pd.isna(name):
                name = ""
            v = row[metric_col]
            v_str = f"{v:.6g}" if pd.notna(v) else "N/A"
            if cap:
                capped = "yes" if (pd.notna(v) and v > cap) else ""
                lines.append(f"| {code} | {name} | {v_str} | {capped} |")
            else:
                lines.append(f"| {code} | {name} | {v_str} |")
        lines.append("")

    out = output_dir / f"{filename_stem}.md"
    out.write_text("\n".join(lines) + "\n")


# Stats markdown

def write_metric_stats(
    metric_col: str,
    level_data: Dict[str, Dict],
    phases_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Write a markdown summary for one metric across all levels and phases."""
    output_dir.mkdir(parents=True, exist_ok=True)

    def _row(name: str, vals: pd.Series) -> str:
        v = vals.dropna()
        if len(v) == 0:
            return f"| {name} | 0 | N/A | N/A | N/A | N/A | N/A |"
        return (
            f"| {name} | {len(v)} | {v.mean():.6g} | {v.median():.6g} "
            f"| {v.std():.6g} | {v.min():.6g} | {v.max():.6g} |"
        )

    hdr = "| Level | N Regions | Mean | Median | Std | Min | Max |"
    sep = "|-------|----------:|-----:|-------:|----:|----:|----:|"

    lines = [
        f"# {METRIC_DISPLAY[metric_col]} \u2014 Regional Statistics",
        "",
        f"**Analysis timeframe:** {GRAPH_START_DATE} \u2013 {GRAPH_END_DATE}",
        "",
        "## Overall Statistics",
        "",
        hdr,
        sep,
    ]
    for lname, ld in level_data.items():
        lines.append(_row(lname, ld["overall"][metric_col]))

    lines += ["", "## Per-Phase Statistics", ""]
    for _, prow in phases_df.iterrows():
        p = str(prow["phase"])
        lines += [
            f"### Phase {p}: {prow['description']}",
            "",
            hdr,
            sep,
        ]
        for lname, ld in level_data.items():
            lines.append(_row(lname, ld["phases"][p][metric_col]))
        lines.append("")

    out = output_dir / f"{metric_col}_stats.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"Saved: {out}")


# Parallel worker
# Module-level shared data, set before pool creation and inherited via fork.

_S: Dict = {}


def _init_worker():
    """Re-apply style in each forked worker."""
    matplotlib.use("Agg")
    apply_style()


def _run_plot_task(task: Tuple) -> str:
    """Execute one plot task. Returns a status string."""
    kind = task[0]
    try:
        if kind == "single_dot":
            _, level_name, display_name, metric_col, out_dir, stem = task
            create_single_dot(
                level_name, display_name,
                _S["geodata"][level_name], _S["metrics"][level_name]["overall"],
                metric_col, _S["centroids"][level_name],
                _S["county_bg"], _S["state_gdf"], Path(out_dir), stem,
                show_legend=_S.get("show_legend", False),
            )
        elif kind == "phase_dot":
            _, level_name, display_name, metric_col, out_dir, stem = task
            create_phase_dot(
                level_name, display_name,
                _S["geodata"][level_name], _S["metrics"][level_name]["phases"],
                metric_col, _S["centroids"][level_name],
                _S["county_bg"], _S["state_gdf"], _S["phases_df"],
                Path(out_dir), stem,
                show_legend=_S.get("show_legend", False),
            )
        elif kind == "single_choro":
            _, level_name, display_name, metric_col, out_dir, stem = task
            create_single_choropleth(
                display_name,
                _S["geodata"][level_name], _S["metrics"][level_name]["overall"],
                metric_col, _S["state_gdf"], Path(out_dir), stem,
            )
        elif kind == "phase_choro":
            _, level_name, display_name, metric_col, out_dir, stem = task
            create_phase_choropleth(
                display_name,
                _S["geodata"][level_name], _S["metrics"][level_name]["phases"],
                metric_col, _S["state_gdf"], _S["phases_df"],
                Path(out_dir), stem,
            )
        return f"OK: {kind} {stem}"
    except Exception as e:
        return f"FAIL: {kind} {task} — {e}"


# Main orchestrator

def main(show: bool = False, workers: int = 0, legend: bool = True) -> None:
    global _S

    print("Loading shared data ...")
    region_mapping = pd.read_csv(REGION_MAPPING_CSV_PATH)
    for col in [COUNTY_CODE, AMR_CODE, ROR_CODE, STATE_CODE]:
        if col in region_mapping.columns:
            region_mapping[col] = pd.to_numeric(
                region_mapping[col], errors="coerce"
            ).astype(int)

    phases_df = load_main_phases()
    print(f"  {len(phases_df)} main phases loaded.")

    geodata: Dict[str, gpd.GeoDataFrame] = {}
    centroids: Dict[str, pd.DataFrame] = {}
    for name, cfg in LEVELS.items():
        geodata[name] = load_geodata(cfg)
    ref_crs = geodata["county"].crs
    for name in geodata:
        geodata[name] = geodata[name].to_crs(ref_crs)
        c = geodata[name].geometry.centroid
        centroids[name] = pd.DataFrame({
            "region_code": geodata[name]["region_code"].values,
            "cx": c.x.values,
            "cy": c.y.values,
        })

    state_gdf = load_state_boundaries(ref_crs)
    county_bg = load_county_background(ref_crs)
    print("  Geodata and centroids loaded.")

    print("Loading county weekly data ...")
    county_weekly = load_county_weekly()
    print(f"  {len(county_weekly):,} weekly rows.")

    overall_county = aggregate_county_to_window(
        county_weekly, GRAPH_START_DATE, GRAPH_END_DATE,
    )
    phase_county: Dict[str, pd.DataFrame] = {}
    for _, prow in phases_df.iterrows():
        p = str(prow["phase"])
        start = max(prow["start_date"], GRAPH_START_DATE)
        end = min(prow["end_date"], GRAPH_END_DATE)
        phase_county[p] = aggregate_county_to_window(county_weekly, start, end)

    # Free memory — no longer needed
    del county_weekly

    # Pre-compute all metrics
    all_metrics: Dict[str, Dict] = {}

    for level_name, level_cfg in LEVELS.items():
        print(f"  Computing metrics: {level_cfg.display_name} ...")

        seq_raw = load_sequence_data(level_cfg)

        cases_pop = aggregate_cases_to_level(
            overall_county, level_cfg, region_mapping,
        )
        seq = aggregate_sequences(seq_raw, GRAPH_START_DATE, GRAPH_END_DATE)
        overall_metrics = compute_metrics(cases_pop, seq)

        phase_metrics: Dict[str, pd.DataFrame] = {}
        for _, prow in phases_df.iterrows():
            p = str(prow["phase"])
            start = max(prow["start_date"], GRAPH_START_DATE)
            end = min(prow["end_date"], GRAPH_END_DATE)
            cp = aggregate_cases_to_level(
                phase_county[p], level_cfg, region_mapping,
            )
            sq = aggregate_sequences(seq_raw, start, end)
            phase_metrics[p] = compute_metrics(cp, sq)

        all_metrics[level_name] = {
            "overall": overall_metrics,
            "phases": phase_metrics,
        }

    # Build region name lookups
    name_lookups: Dict[str, Dict[int, str]] = {}
    for level_name, level_cfg in LEVELS.items():
        name_lookups[level_name] = _build_region_name_lookup(
            region_mapping, level_cfg,
        )

    # Write markdown files (fast, do first)
    print("\nWriting markdown files ...")
    timeframe = f"{GRAPH_START_DATE} \u2013 {GRAPH_END_DATE}"
    stats_data = {
        LEVELS[ln].display_name: all_metrics[ln]
        for ln in LEVELS
    }

    for level_name, level_cfg in LEVELS.items():
        nlookup = name_lookups[level_name]
        overall_m = all_metrics[level_name]["overall"]
        phase_m = all_metrics[level_name]["phases"]
        for metric_col in METRIC_COLS:
            # Per-plot md — write once, copy to both plot type dirs
            for subdir in ["dot_plots", "heatmaps"]:
                out_dir = OUTPUT_BASE / subdir / metric_col
                stem = f"{level_name}_{metric_col}"
                write_plot_data_md(
                    overall_m, metric_col, level_cfg,
                    nlookup, timeframe, out_dir, stem,
                )
                write_phase_plot_data_md(
                    phase_m, metric_col, level_cfg,
                    nlookup, phases_df, out_dir,
                    f"{level_name}_{metric_col}_by_phase",
                )

    for metric_col in METRIC_COLS:
        for subdir in ["dot_plots", "heatmaps"]:
            write_metric_stats(
                metric_col, stats_data, phases_df,
                OUTPUT_BASE / subdir / metric_col,
            )

    # Build plot task list
    tasks: List[Tuple] = []
    for level_name, level_cfg in LEVELS.items():
        for metric_col in METRIC_COLS:
            stem = f"{level_name}_{metric_col}"
            phase_stem = f"{level_name}_{metric_col}_by_phase"
            dn = level_cfg.display_name

            dot_dir = str(OUTPUT_BASE / "dot_plots" / metric_col)
            heat_dir = str(OUTPUT_BASE / "heatmaps" / metric_col)

            tasks.append(("single_dot", level_name, dn, metric_col, dot_dir, stem))
            tasks.append(("phase_dot", level_name, dn, metric_col, dot_dir, phase_stem))
            tasks.append(("single_choro", level_name, dn, metric_col, heat_dir, stem))
            tasks.append(("phase_choro", level_name, dn, metric_col, heat_dir, phase_stem))

    print(f"\n{len(tasks)} plot tasks to render ...")

    # Set shared data for workers
    _S = {
        "geodata": geodata,
        "centroids": centroids,
        "county_bg": county_bg,
        "state_gdf": state_gdf,
        "metrics": all_metrics,
        "phases_df": phases_df,
        "show_legend": legend,
    }

    # Render plots (parallel or sequential)
    if workers == 0:
        workers = min(mp.cpu_count(), 8)

    if workers > 1:
        print(f"  Using {workers} parallel workers (fork) ...")
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=workers, initializer=_init_worker) as pool:
            results = pool.map(_run_plot_task, tasks)
        for r in results:
            if r.startswith("FAIL"):
                print(f"  {r}")
    else:
        print("  Running sequentially ...")
        for t in tasks:
            status = _run_plot_task(t)
            if status.startswith("FAIL"):
                print(f"  {status}")

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Regional COVID-19 metric map visualisations.",
    )
    parser.add_argument("--show", action="store_true",
                        help="Show plots interactively")
    parser.add_argument("--workers", type=int, default=0,
                        help="Number of parallel workers (0 = auto)")
    parser.add_argument("--legend", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Show dot-size legend on bubble maps (default: on)")
    args = parser.parse_args()
    main(show=args.show, workers=args.workers, legend=args.legend)
