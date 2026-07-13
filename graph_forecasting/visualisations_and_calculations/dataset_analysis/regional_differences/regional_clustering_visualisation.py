"""
Regional sequencing clustering visualisations.

For each aggregation level (county, LMR, SPR, state) and each metric
(ratio of sequences to positive tests, sensitivity), this script produces
Ward-clustered dendrogram + heatmap figures paired with a Germany cluster
map, at both weekly and monthly time resolution.

Output layout:
    IMAGES_BASE_PATH/dataset_analysis/regional_differences/clustering/
        {county|lmr|spr|state}/
            ratio_{weekly|monthly}_clustering.{pdf,png}
            sensitivity_{weekly|monthly}_clustering.{pdf,png}
"""

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Tuple

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, to_hex, to_rgb
from matplotlib.gridspec import GridSpec
from scipy.cluster.hierarchy import dendrogram, fcluster, leaves_list, linkage

# Allow sibling import of regional_metric_maps regardless of invocation style.
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from config import (
    AMR_CODE,
    COUNTY_CODE,
    GRAPH_END_DATE,
    GRAPH_START_DATE,
    REGION_MAPPING_CSV_PATH,
    ROR_CODE,
    STATE_CODE,
    IMAGES_BASE_PATH,
    VARIANT_AGGREGATED_DIR,
)
from regional_metric_maps import (
    LEVELS,
    load_county_weekly,
    load_geodata,
    load_main_phases,
    load_state_boundaries,
)
from visualisations_and_calculations.common.style import (
    COLORS,
    FONT,
    GRID_ALPHA,
    apply_style,
    categorical,
    save_figure,
)

apply_style()

OUTPUT_BASE = (
    IMAGES_BASE_PATH
    / "dataset_analysis"
    / "regional_differences"
    / "clustering"
)

N_CLUSTERS = 4
RATIO_CAP = 0.1
METRIC_DISPLAY = {
    "ratio": "Sequences / Positive Tests",
    "sensitivity": "Sensitivity",
}

# These figures are dense, so text is bumped one tier above the thesis defaults.
SUPTITLE_SIZE = 18
AXIS_LABEL_SIZE = 13
TICK_SIZE = 10
CBAR_LABEL_SIZE = 13
CBAR_TICK_SIZE = 11


# ISO week → month helper

def _iso_week_to_month(yw: str) -> str:
    """Map an ISO year-week string ('YYYY-WW') to 'YYYY-MM' via the Thursday rule."""
    y, w = yw.split("-")
    jan4 = date(int(y), 1, 4)
    start_of_w1 = jan4 - timedelta(days=jan4.isoweekday() - 1)
    thursday = start_of_w1 + timedelta(weeks=int(w) - 1, days=3)
    return thursday.strftime("%Y-%m")


# Data pipeline

def _cases_per_region_week(
    county_weekly: pd.DataFrame,
    level,
    region_mapping: pd.DataFrame,
) -> pd.DataFrame:
    """Return columns [region_code, year-week, cases] at the requested level."""
    if level.name == "county":
        df = (
            county_weekly[["COUNTY_CODE", "year-week", "newly_infected_7d_sum"]]
            .rename(columns={
                "COUNTY_CODE": "region_code",
                "newly_infected_7d_sum": "cases",
            })
            .copy()
        )
        df["region_code"] = df["region_code"].astype(int)
        return df

    merged = county_weekly.merge(
        region_mapping[["COUNTY_CODE", level.mapping_code_col]].drop_duplicates(),
        on="COUNTY_CODE",
        how="left",
    )
    agg = (
        merged.groupby([level.mapping_code_col, "year-week"])["newly_infected_7d_sum"]
        .sum()
        .reset_index()
        .rename(columns={
            level.mapping_code_col: "region_code",
            "newly_infected_7d_sum": "cases",
        })
    )
    agg["region_code"] = agg["region_code"].astype(int)
    return agg


def _sequences_per_region_week(level) -> pd.DataFrame:
    """Return columns [region_code, year-week, sequences] at the requested level."""
    path = VARIANT_AGGREGATED_DIR / level.seq_filename
    df = pd.read_csv(path, usecols=["region", "CALENDAR_YEAR_WEEK", "count"])
    df = df[
        (df["CALENDAR_YEAR_WEEK"] >= GRAPH_START_DATE)
        & (df["CALENDAR_YEAR_WEEK"] <= GRAPH_END_DATE)
    ]
    agg = (
        df.groupby(["region", "CALENDAR_YEAR_WEEK"])["count"].sum()
        .reset_index()
        .rename(columns={
            "region": "region_code",
            "CALENDAR_YEAR_WEEK": "year-week",
            "count": "sequences",
        })
    )
    agg["region_code"] = agg["region_code"].astype(int)
    return agg


def _add_metrics(panel: pd.DataFrame) -> pd.DataFrame:
    """Append ratio and sensitivity columns to a cases/sequences panel."""
    panel = panel.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = panel["sequences"] / panel["cases"]
    panel["ratio"] = (
        ratio.replace([np.inf, -np.inf], np.nan).clip(upper=1.0)
    )
    seqs = panel["sequences"].where(panel["sequences"] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        panel["sensitivity"] = 1 - 0.05 ** (1 / seqs)
    return panel


def build_weekly_panel(
    county_weekly: pd.DataFrame,
    level,
    region_mapping: pd.DataFrame,
) -> pd.DataFrame:
    cases = _cases_per_region_week(county_weekly, level, region_mapping)
    seqs = _sequences_per_region_week(level)
    panel = cases.merge(seqs, on=["region_code", "year-week"], how="left")
    panel["sequences"] = panel["sequences"].fillna(0.0)
    panel["time"] = panel["year-week"]
    return _add_metrics(panel)


def aggregate_to_monthly(weekly_panel: pd.DataFrame) -> pd.DataFrame:
    df = weekly_panel.copy()
    df["time"] = df["year-week"].map(_iso_week_to_month)
    agg = (
        df.groupby(["region_code", "time"], as_index=False)
        .agg(cases=("cases", "sum"), sequences=("sequences", "sum"))
    )
    return _add_metrics(agg)


# Clustering

def _prepare_for_clustering(pivot: pd.DataFrame, metric: str) -> np.ndarray:
    arr = pivot.fillna(0.0).values.astype(float)
    if metric == "sensitivity":
        # Log-transform non-zero values; zeros stay zero.
        with np.errstate(divide="ignore"):
            log_arr = np.log(arr, out=np.zeros_like(arr), where=arr > 0)
        return log_arr
    return arr


def compute_clusters(
    pivot: pd.DataFrame, metric: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = _prepare_for_clustering(pivot, metric)
    Z = linkage(data, method="ward")
    labels = fcluster(Z, N_CLUSTERS, criterion="maxclust")
    ordered_idx = leaves_list(Z)
    return Z, labels, ordered_idx


# Plot helpers

def _cluster_map(
    ax,
    gdf: gpd.GeoDataFrame,
    cluster_results: pd.DataFrame,
    state_gdf: gpd.GeoDataFrame,
    palette,
    title: str,
) -> None:
    matched_codes = set(cluster_results["region_code"].astype(int))
    unmatched = gdf[~gdf["region_code"].isin(matched_codes)]
    if not unmatched.empty:
        unmatched.plot(
            ax=ax, color=COLORS.MAP_BG,
            edgecolor=COLORS.MAP_INNER, linewidth=0.15, rasterized=True,
        )
    for cl in sorted(cluster_results["cluster"].unique()):
        codes = cluster_results.loc[cluster_results["cluster"] == cl, "region_code"]
        sub = gdf[gdf["region_code"].isin(set(codes.astype(int)))]
        if sub.empty:
            continue
        sub.plot(
            ax=ax, color=to_hex(palette[cl - 1]),
            edgecolor=COLORS.MAP_INNER, linewidth=0.15, rasterized=True,
        )
    state_gdf.boundary.plot(
        ax=ax, color=COLORS.MAP_BOUNDARY, linewidth=1.0, zorder=3,
    )
    ax.set_title(title, fontsize=FONT.TITLE_LARGE, fontweight="bold", pad=6)
    ax.set_axis_off()


def _draw_phase_markers(
    ax,
    time_cols,
    phases_df: pd.DataFrame,
    scale: str,
) -> None:
    """Dashed vertical lines at phase boundaries + P{n} labels above the heatmap."""
    if scale == "monthly":
        bounds = [
            (str(r["phase"]),
             _iso_week_to_month(r["start_date"]),
             _iso_week_to_month(r["end_date"]))
            for _, r in phases_df.iterrows()
        ]
    else:
        bounds = [
            (str(r["phase"]), r["start_date"], r["end_date"])
            for _, r in phases_df.iterrows()
        ]

    n = len(time_cols)
    xaxis_tx = ax.get_xaxis_transform()
    drawn_lines: set[float] = set()

    for p, start, end in bounds:
        start_idx = next((i for i, t in enumerate(time_cols) if t >= start), None)
        end_idx = next(
            (i for i in range(n - 1, -1, -1) if time_cols[i] <= end), None,
        )
        if start_idx is None or end_idx is None or start_idx > end_idx:
            continue

        left_x = start_idx - 0.5
        right_x = end_idx + 0.5
        for x in (left_x, right_x):
            if -0.5 < x < n - 0.5 and x not in drawn_lines:
                ax.axvline(
                    x, color=COLORS.DARK, linestyle="--",
                    linewidth=1.8, alpha=1.0, zorder=10,
                )
                drawn_lines.add(x)

        mid = (start_idx + end_idx) / 2.0
        ax.text(
            mid, 1.02, f"P{p}", ha="center", va="bottom",
            fontsize=FONT.TITLE_SMALL, color=COLORS.DARK,
            fontweight="bold", transform=xaxis_tx, clip_on=False,
        )


def _heatmap_cmap_and_norm(metric: str, values: np.ndarray, ratio_cap: float = RATIO_CAP):
    if metric == "sensitivity":
        cmap = plt.get_cmap("Blues").copy()
        cmap.set_bad(color="black")
        valid = values[~np.isnan(values) & (values > 0)]
        vmin = max(float(valid.min()), 1e-6) if valid.size else 1e-6
        vmax = float(valid.max()) if valid.size else 1.0
        norm = LogNorm(vmin=vmin, vmax=max(vmax, vmin * 10))
    else:
        ramp = [plt.get_cmap("YlOrRd")(x) for x in np.linspace(0.0, 1.0, N_CLUSTERS)]
        cmap = LinearSegmentedColormap.from_list("ratio_map", ["white"] + ramp, N=256)
        cmap.set_bad(color="white")
        norm = Normalize(vmin=0.0, vmax=ratio_cap)
    return cmap, norm


# Figure builder

def build_figure(
    pivot: pd.DataFrame,
    gdf: gpd.GeoDataFrame,
    state_gdf: gpd.GeoDataFrame,
    level,
    phases_df: pd.DataFrame,
    metric: str,
    scale: str,
    ratio_cap: float = RATIO_CAP,
) -> Tuple[plt.Figure, pd.DataFrame]:
    Z, labels, ordered_idx = compute_clusters(pivot, metric)
    region_codes = pivot.index.to_numpy()
    n = len(region_codes)

    palette = [to_rgb(c) for c in categorical(N_CLUSTERS)]

    # Dendrogram branch colours: colour by cluster when subtree is pure.
    cluster_map = {i: int(labels[i]) for i in range(n)}
    for i, (l, r, _, _) in enumerate(Z):
        l, r = int(l), int(r)
        if cluster_map.get(l) == cluster_map.get(r):
            cluster_map[i + n] = cluster_map[l]
        else:
            cluster_map[i + n] = None

    def link_color_func(link_id):
        c = cluster_map.get(link_id)
        return to_hex(palette[c - 1]) if c is not None else to_hex(COLORS.LIGHT_GRAY)

    cluster_results = pd.DataFrame({
        "region_code": region_codes.astype(int),
        "cluster": labels.astype(int),
        "color": [to_hex(palette[int(c) - 1]) for c in labels],
    })

    time_cols = list(pivot.columns)

    fig_height = float(np.clip(10 + n * 0.03, 10, 22))
    fig = plt.figure(figsize=(22, fig_height))

    gs = GridSpec(
        nrows=1, ncols=4,
        width_ratios=[1.8, 5.5, 0.18, 2.6],
        wspace=0.08, figure=fig,
    )
    ax_dendro = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[0, 1])
    ax_cbar = fig.add_subplot(gs[0, 2])
    ax_map = fig.add_subplot(gs[0, 3])

    # Dendrogram
    dendrogram(
        Z,
        orientation="left",
        no_labels=True,
        ax=ax_dendro,
        link_color_func=link_color_func,
        color_threshold=0,
    )
    ax_dendro.set_xlabel("Ward distance", fontsize=AXIS_LABEL_SIZE)
    ax_dendro.set_ylabel(f"{level.display_name} regions", fontsize=AXIS_LABEL_SIZE)
    ax_dendro.tick_params(axis="x", labelsize=TICK_SIZE)
    ax_dendro.tick_params(axis="y", left=False, labelleft=False)
    ax_dendro.grid(axis="x", linestyle="--", alpha=GRID_ALPHA)
    for side in ("top", "right"):
        ax_dendro.spines[side].set_visible(False)

    # Heatmap
    ordered_codes = region_codes[ordered_idx]
    sorted_mat = pivot.reindex(index=ordered_codes).values
    cmap, norm = _heatmap_cmap_and_norm(metric, sorted_mat, ratio_cap=ratio_cap)
    masked = np.ma.masked_invalid(sorted_mat)
    im = ax_heat.imshow(
        masked, aspect="auto", interpolation="nearest",
        cmap=cmap, norm=norm, origin="lower",
    )

    step = max(1, int(np.ceil(len(time_cols) / 25)))
    tick_idx = np.arange(0, len(time_cols), step)
    ax_heat.set_xticks(tick_idx)
    ax_heat.set_xticklabels(
        [time_cols[i] for i in tick_idx],
        rotation=90, fontsize=TICK_SIZE,
    )
    ax_heat.set_yticks([])
    ax_heat.set_xlabel(
        "Calendar year-week" if scale == "weekly" else "Calendar month",
        fontsize=AXIS_LABEL_SIZE,
    )

    _draw_phase_markers(ax_heat, time_cols, phases_df, scale)

    # Colour bar
    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_label(METRIC_DISPLAY[metric], fontsize=CBAR_LABEL_SIZE)
    cbar.ax.tick_params(labelsize=CBAR_TICK_SIZE)

    # Map
    _cluster_map(
        ax_map, gdf, cluster_results, state_gdf, palette,
        title=f"Cluster map \u2014 {level.display_name}",
    )

    cap_suffix = (
        f", capped at {ratio_cap}"
        if metric == "ratio" and ratio_cap != RATIO_CAP
        else ""
    )
    fig.suptitle(
        f"Ward Clustering \u2014 {METRIC_DISPLAY[metric]} "
        f"({scale}, {level.display_name}, {N_CLUSTERS} clusters{cap_suffix})",
        fontsize=SUPTITLE_SIZE, fontweight="bold", y=0.995,
    )
    fig.subplots_adjust(left=0.05, right=0.98, top=0.93, bottom=0.08)

    return fig, cluster_results


# Main orchestration

def _coerce_codes_to_int(region_mapping: pd.DataFrame) -> None:
    for col in [COUNTY_CODE, AMR_CODE, ROR_CODE, STATE_CODE]:
        if col in region_mapping.columns:
            region_mapping[col] = pd.to_numeric(
                region_mapping[col], errors="coerce",
            ).astype(int)


def main(show: bool = False) -> None:
    print("Loading shared data ...")
    region_mapping = pd.read_csv(REGION_MAPPING_CSV_PATH)
    _coerce_codes_to_int(region_mapping)
    phases = load_main_phases()
    county_weekly = load_county_weekly()
    print(f"  {len(county_weekly):,} county-week rows, {len(phases)} main phases.")

    for level_name, level_cfg in LEVELS.items():
        print(f"\n=== {level_cfg.display_name} ({level_name}) ===")
        gdf = load_geodata(level_cfg)
        state_gdf = load_state_boundaries(gdf.crs)

        weekly = build_weekly_panel(county_weekly, level_cfg, region_mapping)
        monthly = aggregate_to_monthly(weekly)

        for scale, panel in (("weekly", weekly), ("monthly", monthly)):
            for metric in ("ratio", "sensitivity"):
                pivot = (
                    panel.pivot_table(
                        index="region_code",
                        columns="time",
                        values=metric,
                        aggfunc="mean",
                    )
                    .sort_index()
                    .sort_index(axis=1)
                )
                pivot = pivot.dropna(how="all")
                if pivot.shape[0] < N_CLUSTERS:
                    print(
                        f"  SKIP {level_name}/{metric}/{scale}: "
                        f"only {pivot.shape[0]} regions with data.",
                    )
                    continue
                fig, _ = build_figure(
                    pivot, gdf, state_gdf, level_cfg, phases, metric, scale,
                )
                save_figure(
                    fig,
                    OUTPUT_BASE / level_name,
                    f"{metric}_{scale}_clustering.pdf",
                    show=show,
                )

                # Extra capped ratio version for SPR
                if level_name == "spr" and metric == "ratio":
                    fig_cap, _ = build_figure(
                        pivot, gdf, state_gdf, level_cfg, phases,
                        metric, scale, ratio_cap=0.02,
                    )
                    save_figure(
                        fig_cap,
                        OUTPUT_BASE / level_name,
                        f"{metric}_{scale}_clustering_capped_002.pdf",
                        show=show,
                    )

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Ward clustering visualisations for regional sequencing metrics "
            "at county/LMR/SPR/state × weekly/monthly resolution."
        ),
    )
    parser.add_argument("--show", action="store_true",
                        help="Show plots interactively")
    args = parser.parse_args()
    main(show=args.show)
