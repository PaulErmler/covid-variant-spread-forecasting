"""
Lineage frequency Pareto chart: top-40 lineages by total sequence count.

Bar chart of the 40 most frequent SARS-CoV-2 lineages with per-bar
percentage annotations and a cumulative-percentage line on a secondary
y-axis (Pareto chart).

Output: lineage_frequency.pdf, lineage_frequency.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    VARIANT_AGGREGATED_DIR,
    COUNTRY_AGGREGATED_VARIANT_DATA_FILENAME,
    COUNTY_AGGREGATED_VARIANT_DATA_FILENAME,
    IMAGES_BASE_PATH,
    GRAPH_START_DATE,
    GRAPH_END_DATE,
    CALENDAR_YEAR_WEEK_COL,
)
from visualisations_and_calculations.common.style import (
    COLORS, FONT, GRID_ALPHA, apply_style, save_figure,
)

apply_style()

IMAGES_PATH = IMAGES_BASE_PATH / "dataset_analysis" / "lineage_frequency"
TOP_N = 40


def load_lineage_counts() -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Load country- and county-level variant data and return lineage counts.

    Returns
    -------
    top_lineages : pd.Series
        Sequence counts for the TOP_N most frequent lineages (country level).
    all_lineage_totals : pd.Series
        Sequence counts for *all* lineages (country level), sorted descending.
    county_lineage_totals : pd.Series
        Sequence counts per lineage from the county-level CSV (only sequences
        with county metadata), sorted descending.
    """
    def _filter_timeframe(df: pd.DataFrame) -> pd.DataFrame:
        return df[
            (df[CALENDAR_YEAR_WEEK_COL] >= GRAPH_START_DATE)
            & (df[CALENDAR_YEAR_WEEK_COL] <= GRAPH_END_DATE)
        ]

    # Country level: all sequences with valid lineage + week
    country_path = VARIANT_AGGREGATED_DIR / COUNTRY_AGGREGATED_VARIANT_DATA_FILENAME
    df_country = _filter_timeframe(pd.read_csv(country_path))
    all_lineage_totals = df_country.groupby("lineage")["count"].sum().sort_values(ascending=False)
    top_lineages = all_lineage_totals.head(TOP_N)

    # County level: only sequences with county metadata
    county_path = VARIANT_AGGREGATED_DIR / COUNTY_AGGREGATED_VARIANT_DATA_FILENAME
    df_county = _filter_timeframe(pd.read_csv(county_path))
    county_lineage_totals = df_county.groupby("lineage")["count"].sum().sort_values(ascending=False)

    return top_lineages, all_lineage_totals, county_lineage_totals


def plot_lineage_frequency(
    top_lineages: pd.Series,
    overall_total: int,
    county_lineage_totals: pd.Series,
    county_total: int,
    output_filename: str = "lineage_frequency.pdf",
    figsize: tuple = (12, 8),
    dpi: int = 300,
    show_plot: bool = False,
) -> Path:
    """Create a Pareto chart of lineage frequency and save it.

    Left y-axis: percentage share of sequences (blue = all sequences,
    green = county-matched only). Right y-axis: cumulative percentage.
    Each bar is annotated with its individual percentage share.
    """
    import numpy as np

    fig, ax1 = plt.subplots(figsize=figsize)

    n = len(top_lineages)
    x = np.arange(n)
    width = 0.4

    country_pcts = top_lineages.values / overall_total * 100
    ax1.bar(x - width / 2, country_pcts, width, color=COLORS.BLUE, label="All sequences")

    county_pcts = np.array([
        county_lineage_totals.get(lineage, 0) / county_total * 100
        for lineage in top_lineages.index
    ])
    ax1.bar(x + width / 2, county_pcts, width, color=COLORS.GREEN, label="With county metadata")

    ax1.set_ylabel("Share of Sequences (%)", fontsize=FONT.AXIS_LABEL)
    ax1.set_ylim(0, max(country_pcts.max(), county_pcts.max()) * 1.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(top_lineages.index, rotation=90, fontsize=FONT.TICK_NORMAL)
    ax1.tick_params(axis="y", labelsize=FONT.TICK_NORMAL)

    for i, (country_pct, county_pct) in enumerate(zip(country_pcts, county_pcts)):
        top_val = max(country_pct, county_pct)
        label = f"{country_pct:.1f} / {county_pct:.1f}%"
        ax1.text(
            i, top_val + 0.15, label,
            ha="center", va="bottom", fontsize=FONT.ANNOT_SMALL, color=COLORS.DARK,
            rotation=90, clip_on=True,
        )

    ax2 = ax1.twinx()
    cumulative_percent = top_lineages.cumsum() / overall_total * 100
    ax2.plot(
        x, cumulative_percent.values,
        color=COLORS.BLUE, marker="o", linewidth=0.8, markersize=2,
        label="Cumulative % (all sequences)",
    )
    county_cumulative_percent = (
        np.cumsum(np.array([
            county_lineage_totals.get(lineage, 0) for lineage in top_lineages.index
        ])) / county_total * 100
    )
    ax2.plot(
        x, county_cumulative_percent,
        color=COLORS.GREEN, marker="o", linewidth=0.8, markersize=2,
        label="Cumulative % (with county metadata)",
    )
    ax2.set_ylabel(
        "Cumulative dataset share of variants",
        fontsize=FONT.AXIS_LABEL, color=COLORS.DARK,
    )
    ax2.tick_params(axis="y", labelcolor=COLORS.DARK, labelsize=FONT.TICK_NORMAL)
    ax2.set_ylim(0, 105)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=FONT.LEGEND)

    ax1.set_xlabel("Assigned Lineage", fontsize=FONT.AXIS_LABEL)
    ax1.set_xlim(-0.6, n - 0.4)
    fig.tight_layout()
    fig.subplots_adjust(top=0.95, left=0.06, right=0.94)

    return save_figure(fig, IMAGES_PATH, output_filename, dpi, show_plot)


def write_stats(top_lineages: pd.Series,
                all_lineage_totals: pd.Series,
                county_lineage_totals: pd.Series,
                filename: str = "lineage_frequency_stats.md") -> Path:
    """Write a markdown summary of plotted lineage statistics."""
    IMAGES_PATH.mkdir(parents=True, exist_ok=True)
    out = IMAGES_PATH / filename

    overall_total = int(all_lineage_totals.sum())
    county_total = int(county_lineage_totals.sum())
    cumulative_percent = top_lineages.cumsum() / overall_total * 100

    lines = [
        f"# Lineage Frequency Statistics",
        f"",
        f"**Analysis timeframe:** {GRAPH_START_DATE} – {GRAPH_END_DATE}",
        f"",
        f"## Overall (all sequences)",
        f"",
        f"- **Unique lineages:** {len(all_lineage_totals):,}",
        f"- **Total sequences:** {overall_total:,}",
        f"- **Mean occurrences per lineage:** {all_lineage_totals.mean():,.2f}",
        f"- **Median occurrences per lineage:** {all_lineage_totals.median():,.1f}",
        f"- **Cumulative % covered by top {len(top_lineages)} lineages:** "
        f"{cumulative_percent.iloc[-1]:.2f}%",
        f"",
        f"## With county metadata",
        f"",
        f"- **Unique lineages:** {len(county_lineage_totals):,}",
        f"- **Total sequences:** {county_total:,}",
        f"- **Mean occurrences per lineage:** {county_lineage_totals.mean():,.2f}",
        f"- **Median occurrences per lineage:** {county_lineage_totals.median():,.1f}",
        f"",
        f"## Minimum occurrence thresholds",
        f"",
        f"| Min. occurrences | Lineages remaining (all) | Filtered out (all) | Lineages remaining (county) | Filtered out (county) |",
        f"|---:|---:|---:|---:|---:|",
    ]
    for threshold in [10, 100, 1000]:
        all_remaining = int((all_lineage_totals >= threshold).sum())
        all_filtered = len(all_lineage_totals) - all_remaining
        county_remaining = int((county_lineage_totals >= threshold).sum())
        county_filtered = len(county_lineage_totals) - county_remaining
        lines.append(
            f"| {threshold:,} | {all_remaining:,} | {all_filtered:,} "
            f"| {county_remaining:,} | {county_filtered:,} |"
        )
    lines += [
        f"",
        f"## Top {len(top_lineages)} Lineages",
        f"",
        f"| Rank | Lineage | Count (all) | % of Total | Cumulative % | Count (county) | % of County |",
        f"|------|---------|------------:|-----------:|--------------:|---------------:|------------:|",
    ]
    for rank, (lineage, count) in enumerate(top_lineages.items(), start=1):
        pct = count / overall_total * 100
        cum = cumulative_percent[lineage]
        c_count = county_lineage_totals.get(lineage, 0)
        c_pct = c_count / county_total * 100
        lines.append(
            f"| {rank} | {lineage} | {count:,} | {pct:.2f}% | {cum:.2f}% "
            f"| {c_count:,} | {c_pct:.2f}% |"
        )

    out.write_text("\n".join(lines) + "\n")
    print(f"Saved: {out}")
    return out


def main(output_name: str = "lineage_frequency", show_plot: bool = False) -> None:
    print("Loading lineage counts ...")
    top_lineages, all_lineage_totals, county_lineage_totals = load_lineage_counts()
    overall_total = int(all_lineage_totals.sum())
    county_total = int(county_lineage_totals.sum())
    print(f"  {len(top_lineages)} lineages shown out of "
          f"{overall_total:,} total sequences "
          f"({county_total:,} with county metadata).")

    stem = Path(output_name).stem
    plot_lineage_frequency(
        top_lineages, overall_total,
        county_lineage_totals, county_total,
        output_filename=f"{stem}.pdf",
        show_plot=show_plot,
    )
    write_stats(top_lineages, all_lineage_totals, county_lineage_totals,
                filename=f"{stem}_stats.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pareto chart of lineage frequency (top 40 lineages).",
    )
    parser.add_argument("--output", type=str, default="lineage_frequency",
                        help="Base output filename (extensions appended)")
    parser.add_argument("--show", action="store_true",
                        help="Show plot interactively")
    args = parser.parse_args()

    main(output_name=args.output, show_plot=args.show)
