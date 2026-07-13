"""
Variant spreading visualisations on the SPR (Raumordnungsregion) level.

Two plot types:
  1. Monthly snapshots — 4x4 grid of Germany maps showing which SPRs the
     variant was observed in during each of the first 16 months after first
     appearance (binary highlight, no colorbar/legend). Top 5 lineages.
  2. First-arrival heatmap — single Germany map per variant, SPRs coloured
     by week of first arrival (darker = later, grey = never observed). Top
     10 lineages.

Output:
  IMAGES_BASE_PATH / dataset_analysis / variant_development /
      variant_spreading / monthly_snapshots / *.pdf+png
      variant_spreading / first_arrival     / *.pdf+png
      variant_spreading / metadata.md
"""

import argparse
import multiprocessing as mp
import sys
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from config import (
    CALENDAR_YEAR_WEEK_COL,
    GRAPH_END_DATE,
    GRAPH_START_DATE,
    ROR_AGGREGATED_VARIANT_DATA_FILENAME,
    ROR_SHAPEFILE_PATH,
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

OUTPUT_BASE = (
    IMAGES_BASE_PATH
    / "dataset_analysis"
    / "variant_development"
    / "variant_spreading"
)
OUTPUT_MONTHLY = OUTPUT_BASE / "monthly_snapshots"
OUTPUT_FIRST_ARRIVAL = OUTPUT_BASE / "first_arrival"

TOP_N_MONTHLY = 5
TOP_N_FIRST_ARRIVAL = 10
N_MONTHS = 16
MONTHLY_COLS = 4
MONTHLY_ROWS = N_MONTHS // MONTHLY_COLS


# Geodata loading

def _state_filter(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if 9 in gdf["GF"].values:
        return gdf[gdf["GF"] == 9]
    return gdf[gdf["GF"] == 4]


def load_spr_geodata() -> gpd.GeoDataFrame:
    gdf = gpd.read_file(ROR_SHAPEFILE_PATH)
    gdf["region_code"] = gdf["SN_ROR"].astype(int)
    return gdf


def load_state_boundaries(ref_crs) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(STATE_SHAPEFILE_PATH)
    gdf = _state_filter(gdf)
    return gdf.to_crs(ref_crs)


# Data loading

def _yearweek_to_date(yw: str) -> datetime:
    """Convert 'YYYY-WW' string to the Monday of that ISO week."""
    year_str, week_str = yw.split("-")
    return datetime.fromisocalendar(int(year_str), int(week_str), 1)


def load_spr_variant_data() -> pd.DataFrame:
    """Load SPR-aggregated variant data, filtered to the analysis window.

    Adds derived columns:
      - week_date: Monday of the ISO week
      - year_month: 'YYYY-MM' string
    """
    path = VARIANT_AGGREGATED_DIR / ROR_AGGREGATED_VARIANT_DATA_FILENAME
    df = pd.read_csv(
        path,
        usecols=["region", "lineage", CALENDAR_YEAR_WEEK_COL, "count"],
    )
    df = df[
        (df[CALENDAR_YEAR_WEEK_COL] >= GRAPH_START_DATE)
        & (df[CALENDAR_YEAR_WEEK_COL] <= GRAPH_END_DATE)
    ]
    df = df[df["count"] > 0].copy()
    df["region"] = df["region"].astype(int)
    df["week_date"] = df[CALENDAR_YEAR_WEEK_COL].map(_yearweek_to_date)
    df["year_month"] = df["week_date"].dt.strftime("%Y-%m")
    return df


def get_top_lineages(df: pd.DataFrame, n: int) -> list[str]:
    totals = df.groupby("lineage")["count"].sum().sort_values(ascending=False)
    return totals.head(n).index.tolist()


def _safe_lineage(lineage: str) -> str:
    return lineage.replace(".", "_")


# Plot type 1: monthly snapshots

def _build_month_list(start_month: str, n: int) -> list[str]:
    """Return n consecutive month strings ('YYYY-MM') starting at start_month."""
    start = pd.Timestamp(start_month + "-01")
    months = pd.date_range(start, periods=n, freq="MS")
    return [m.strftime("%Y-%m") for m in months]


def _format_month_label(year_month: str) -> str:
    return pd.Timestamp(year_month + "-01").strftime("%b %Y")


def plot_monthly_snapshots(
    lineage: str,
    df_variant: pd.DataFrame,
    spr_gdf: gpd.GeoDataFrame,
    state_gdf: gpd.GeoDataFrame,
    output_dir: Path,
) -> Path:
    first_month = df_variant["year_month"].min()
    months = _build_month_list(first_month, N_MONTHS)

    presence_by_month = {
        m: df_variant.loc[df_variant["year_month"] == m, "region"].unique()
        for m in months
    }

    region_codes = spr_gdf["region_code"].values

    fig, axes = plt.subplots(MONTHLY_ROWS, MONTHLY_COLS, figsize=(16, 18))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.02,
                        wspace=0.03, hspace=0.10)
    for ax, month in zip(axes.flatten(), months):
        present_mask = np.isin(region_codes, presence_by_month[month])
        face_colors = np.where(present_mask, COLORS.BLUE, COLORS.MAP_BG)
        spr_gdf.plot(
            ax=ax, color=face_colors,
            edgecolor=COLORS.MAP_INNER, linewidth=0.15,
            rasterized=True,
        )
        state_gdf.boundary.plot(
            ax=ax, color=COLORS.MAP_BOUNDARY, linewidth=0.8, zorder=3,
        )
        ax.set_title(_format_month_label(month),
                     fontsize=FONT.TITLE_SMALL, fontweight="bold", pad=4)
        ax.set_axis_off()

    fig.suptitle(
        f"{lineage} \u2014 Spread Across SPRs (First {N_MONTHS} Months)",
        fontsize=FONT.TITLE_LARGE, fontweight="bold",
    )
    return save_figure(fig, output_dir, f"{_safe_lineage(lineage)}_spreading.pdf")


# Plot type 2: first-arrival heatmap

def plot_first_arrival(
    lineage: str,
    df_variant: pd.DataFrame,
    spr_gdf: gpd.GeoDataFrame,
    state_gdf: gpd.GeoDataFrame,
    output_dir: Path,
) -> tuple[Path, dict]:
    first_arrival = (
        df_variant.groupby("region")["week_date"].min().reset_index()
        .rename(columns={"region": "region_code", "week_date": "first_week"})
    )
    earliest = first_arrival["first_week"].min()
    latest = df_variant["week_date"].max()
    total = int(df_variant["count"].sum())

    first_arrival["week_index"] = (
        (first_arrival["first_week"] - earliest).dt.days // 7
    ).astype(int)

    plot_gdf = spr_gdf.merge(
        first_arrival[["region_code", "week_index"]],
        on="region_code", how="left",
    )

    vmax = max(int(first_arrival["week_index"].max()), 1)
    cmap = "viridis_r"

    fig, ax = plt.subplots(1, 1, figsize=(8, 10))
    plot_gdf.plot(
        column="week_index",
        ax=ax,
        cmap=cmap,
        vmin=0,
        vmax=vmax,
        missing_kwds={
            "color": COLORS.MAP_BG,
            "edgecolor": COLORS.MAP_INNER,
            "linewidth": 0.15,
        },
        edgecolor=COLORS.MAP_INNER,
        linewidth=0.15,
        rasterized=True,
    )
    state_gdf.boundary.plot(
        ax=ax, color=COLORS.MAP_BOUNDARY, linewidth=0.8, zorder=3,
    )
    ax.set_axis_off()

    norm = Normalize(vmin=0, vmax=vmax)
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="horizontal",
                        shrink=0.6, pad=0.02)
    cbar.set_label("Weeks since first detection", fontsize=FONT.AXIS_LABEL)
    cbar.ax.tick_params(labelsize=FONT.TICK_NORMAL)
    cbar.locator = MaxNLocator(integer=True, nbins=6)
    cbar.update_ticks()

    fig.suptitle(lineage, fontsize=FONT.TITLE_LARGE, fontweight="bold", y=0.97)
    subtitle = (
        f"Total sequences: {total:,}    "
        f"First detected: {earliest.strftime('%Y-%m-%d')}    "
        f"Last detected: {latest.strftime('%Y-%m-%d')}"
    )
    fig.text(0.5, 0.93, subtitle, ha="center",
             fontsize=FONT.AXIS_LABEL, color=COLORS.MID_GRAY)

    path = save_figure(fig, output_dir, f"{_safe_lineage(lineage)}_first_arrival.pdf")
    info = {
        "total": total,
        "first": earliest.strftime("%Y-%m-%d"),
        "last": latest.strftime("%Y-%m-%d"),
        "max_weeks": int(vmax),
        "n_spr_seen": int(first_arrival["region_code"].nunique()),
    }
    return path, info


# Metadata

def write_metadata(
    monthly_lineages: list[str],
    first_arrival_lineages: list[str],
    monthly_info: dict[str, list[str]],
    first_arrival_info: dict[str, dict],
    output_dir: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "metadata.md"

    lines = [
        "# Variant Spreading Visualisations",
        "",
        f"**Analysis window:** {GRAPH_START_DATE} \u2013 {GRAPH_END_DATE}",
        f"**Aggregation level:** SPR (Raumordnungsregion)",
        "",
        "## Monthly Snapshots",
        "",
        f"Top {TOP_N_MONTHLY} lineages by total sequence count. "
        f"Each figure is a {MONTHLY_ROWS}x{MONTHLY_COLS} grid of "
        f"{N_MONTHS} consecutive months starting at the lineage's "
        f"first appearance month.",
        "",
        "| Lineage | First month | Months covered |",
        "|---------|-------------|----------------|",
    ]
    for lin in monthly_lineages:
        months = monthly_info[lin]
        lines.append(f"| {lin} | {months[0]} | {months[0]} \u2013 {months[-1]} |")

    lines += [
        "",
        "## First-Arrival Heatmaps",
        "",
        f"Top {TOP_N_FIRST_ARRIVAL} lineages by total sequence count. "
        f"Each figure shows a single Germany map with each SPR coloured by "
        f"the week of first arrival (viridis_r cmap, darker = later). "
        f"SPRs that never observed the variant are grey.",
        "",
        "| Lineage | Total sequences | First detected | Last detected | Span (weeks) | SPRs seen |",
        "|---------|----------------:|----------------|---------------|-------------:|----------:|",
    ]
    for lin in first_arrival_lineages:
        info = first_arrival_info[lin]
        lines.append(
            f"| {lin} | {info['total']:,} | {info['first']} | {info['last']} "
            f"| {info['max_weeks']} | {info['n_spr_seen']} |"
        )

    out.write_text("\n".join(lines) + "\n")
    print(f"Saved: {out}")
    return out


# Parallel worker plumbing
# Module-level shared state populated by main() before pool fork; inherited
# by each worker via copy-on-write.

_S: dict = {}


def _init_worker() -> None:
    matplotlib.use("Agg")
    apply_style()


def _run_task(payload: tuple) -> tuple:
    """Execute one rendering task.

    Returns (kind, lineage, info_or_none). For monthly snapshots info is
    None; for first-arrival it's the metadata dict.
    """
    kind, lineage = payload
    df_variant = _S["df"][_S["df"]["lineage"] == lineage]
    if kind == "monthly":
        plot_monthly_snapshots(
            lineage, df_variant,
            _S["spr_gdf"], _S["state_gdf"], OUTPUT_MONTHLY,
        )
        return ("monthly", lineage, None)
    _, info = plot_first_arrival(
        lineage, df_variant,
        _S["spr_gdf"], _S["state_gdf"], OUTPUT_FIRST_ARRIVAL,
    )
    return ("first_arrival", lineage, info)


# Main

def main(workers: int = 0) -> None:
    global _S

    print("Loading SPR variant data ...")
    df = load_spr_variant_data()
    print(f"  {len(df):,} non-zero rows, {df['lineage'].nunique()} lineages.")

    print("Loading SPR geodata ...")
    spr_gdf = load_spr_geodata()
    state_gdf = load_state_boundaries(spr_gdf.crs)
    print(f"  {len(spr_gdf)} SPRs.")

    top10 = get_top_lineages(df, TOP_N_FIRST_ARRIVAL)
    top5 = top10[:TOP_N_MONTHLY]
    print(f"\nTop {TOP_N_FIRST_ARRIVAL} lineages: {top10}")

    monthly_info: dict[str, list[str]] = {}
    for lin in top5:
        sub = df[df["lineage"] == lin]
        monthly_info[lin] = _build_month_list(sub["year_month"].min(), N_MONTHS)

    tasks = (
        [("monthly", lin) for lin in top5]
        + [("first_arrival", lin) for lin in top10]
    )

    _S = {"df": df, "spr_gdf": spr_gdf, "state_gdf": state_gdf}

    if workers == 0:
        workers = min(mp.cpu_count(), len(tasks))

    print(f"\nRendering {len(tasks)} figures using {workers} worker(s) ...")

    first_arrival_info: dict[str, dict] = {}
    if workers > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=workers, initializer=_init_worker) as pool:
            for kind, lineage, info in pool.imap_unordered(_run_task, tasks):
                if kind == "first_arrival":
                    info["n_spr_total"] = len(spr_gdf)
                    first_arrival_info[lineage] = info
    else:
        for task in tasks:
            kind, lineage, info = _run_task(task)
            if kind == "first_arrival":
                info["n_spr_total"] = len(spr_gdf)
                first_arrival_info[lineage] = info

    write_metadata(top5, top10, monthly_info, first_arrival_info, OUTPUT_BASE)
    print("\nAll variant spreading plots complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SPR-level variant spreading visualisations.",
    )
    parser.add_argument(
        "--workers", type=int, default=0,
        help="Number of parallel workers (0 = auto, 1 = sequential)",
    )
    args = parser.parse_args()
    main(workers=args.workers)
