"""
GISD correlation analysis: socioeconomic deprivation vs COVID-19 metrics.

For each of three metrics (cases/population, sequences/population,
sequences/case) this script produces:
  - A scatter plot with regression line and Pearson r / p-value.
  - A time-series of the weekly Pearson r with a total-cases overlay.

Output directory: IMAGES_BASE_PATH / dataset_analysis / gisd_correlation
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    GISD_KREIS_PATH,
    VARIANT_AGGREGATED_DIR,
    COUNTY_AGGREGATED_VARIANT_DATA_FILENAME,
    REGION_FEATURES_OUTPUT_PATH,
    COUNTY_REGION_FEATURES_OUTPUT_FILENAME,
    IMAGES_BASE_PATH,
    GRAPH_START_DATE,
    GRAPH_END_DATE,
)
from visualisations_and_calculations.common.style import (
    COLORS, FONT, GRID_ALPHA, apply_style, save_figure,
)

apply_style()

IMAGES_PATH = IMAGES_BASE_PATH / "dataset_analysis" / "gisd_correlation"

# GISD scores are annual; pick the latest year within our analysis window.
GISD_YEAR = 2021

# Metric definitions: (column_name, scatter_ylabel, weekly_ylabel, short_name)
METRICS = [
    ("cases_per_pop", "Mean Weekly Cases per Population per County",
     "Weekly Cases per Population per County", "cases_per_pop"),
    ("seq_per_pop", "Mean Weekly Sequences per Population per County",
     "Weekly Sequences per Population per County", "seq_per_pop"),
    ("seq_per_case", "Mean Weekly Sequences per Case per County",
     "Weekly Sequences per Case per County", "seq_per_case"),
]


def load_gisd_scores() -> pd.DataFrame:
    """Load GISD scores for GISD_YEAR, returning (kreis_id, gisd_score)."""
    df = pd.read_csv(GISD_KREIS_PATH)
    df = df[df["year"] == GISD_YEAR][["kreis_id", "gisd_score"]].copy()
    df["kreis_id"] = df["kreis_id"].astype(str)
    return df


def load_weekly_county_data() -> pd.DataFrame:
    """Merge county case data with sequence data, filtered to analysis window.

    Returns a DataFrame with columns:
        COUNTY_CODE, week, cases, sequences, population,
        cases_per_pop, seq_per_pop, seq_per_case
    """
    # -- Cases + population from county region features (weekly Sunday rows) --
    cases_path = REGION_FEATURES_OUTPUT_PATH / COUNTY_REGION_FEATURES_OUTPUT_FILENAME
    cases_df = pd.read_csv(
        cases_path,
        usecols=["COUNTY_CODE", "year-week", "isSunday",
                 "newly_infected_7d_sum", "total_pop"],
    )
    cases_df = cases_df[cases_df["isSunday"] == 1].copy()
    cases_df = cases_df.rename(columns={
        "year-week": "week",
        "newly_infected_7d_sum": "cases",
        "total_pop": "population",
    })
    cases_df = cases_df[
        (cases_df["week"] >= GRAPH_START_DATE)
        & (cases_df["week"] <= GRAPH_END_DATE)
    ]
    cases_df["COUNTY_CODE"] = cases_df["COUNTY_CODE"].astype(str)
    cases_df = cases_df[["COUNTY_CODE", "week", "cases", "population"]]

    # Sequences from county-aggregated variant data
    seq_path = VARIANT_AGGREGATED_DIR / COUNTY_AGGREGATED_VARIANT_DATA_FILENAME
    seq_df = pd.read_csv(seq_path)
    seq_df = seq_df[
        (seq_df["CALENDAR_YEAR_WEEK"] >= GRAPH_START_DATE)
        & (seq_df["CALENDAR_YEAR_WEEK"] <= GRAPH_END_DATE)
    ]
    seq_weekly = (
        seq_df.groupby(["region", "CALENDAR_YEAR_WEEK"])["count"]
        .sum()
        .reset_index()
        .rename(columns={
            "region": "COUNTY_CODE",
            "CALENDAR_YEAR_WEEK": "week",
            "count": "sequences",
        })
    )
    seq_weekly["COUNTY_CODE"] = seq_weekly["COUNTY_CODE"].astype(str)

    merged = cases_df.merge(seq_weekly, on=["COUNTY_CODE", "week"], how="left")
    merged["sequences"] = merged["sequences"].fillna(0)

    merged["cases_per_pop"] = merged["cases"] / merged["population"]
    merged["seq_per_pop"] = merged["sequences"] / merged["population"]
    merged["seq_per_case"] = merged["sequences"] / merged["cases"]
    merged = merged.replace([np.inf, -np.inf], np.nan)

    return merged


def _pearson(x: pd.Series, y: pd.Series):
    """Return (r, p, n) after dropping NaNs, or (None, None, 0)."""
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 5:
        return None, None, 0
    r, p = pearsonr(valid["x"], valid["y"])
    return r, p, len(valid)


def plot_scatter(
    gisd: pd.DataFrame,
    weekly: pd.DataFrame,
    metric_col: str,
    ylabel: str,
    output_stem: str,
    dpi: int = 300,
    show: bool = False,
) -> Path:
    """Scatter of GISD score vs *mean* metric per county + regression line."""
    agg = weekly.groupby("COUNTY_CODE")[metric_col].mean().reset_index(
        name="value"
    )
    agg["COUNTY_CODE"] = agg["COUNTY_CODE"].astype(str)
    merged = agg.merge(gisd, left_on="COUNTY_CODE", right_on="kreis_id", how="inner")

    x = merged["gisd_score"]
    y = merged["value"]
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    x, y = valid["x"], valid["y"]

    r, p, n = _pearson(x, y)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(x, y, alpha=0.5, s=20, color=COLORS.BLUE, label="Data points")

    if r is not None:
        slope, intercept = np.polyfit(x, y, 1)
        xline = np.linspace(x.min(), x.max(), 100)
        ax.plot(xline, slope * xline + intercept,
                color=COLORS.RED, linewidth=2, label="Regression line")
        stat_text = f"Pearson r = {r:.3f}\np = {p:.2e}"
        ax.text(
            0.05, 0.95, stat_text, transform=ax.transAxes,
            fontsize=FONT.ANNOT_NORMAL, va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8),
        )

    ax.set_xlabel("GISD Score", fontsize=FONT.AXIS_LABEL)
    ax.set_ylabel(ylabel, fontsize=FONT.AXIS_LABEL)
    ax.tick_params(labelsize=FONT.TICK_NORMAL)
    ax.grid(True, linestyle="--", alpha=GRID_ALPHA)
    ax.legend(fontsize=FONT.LEGEND)
    fig.tight_layout()

    pdf = save_figure(fig, IMAGES_PATH, f"{output_stem}.pdf", dpi, show)
    # save_figure closes the figure, so replot for the PNG.
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    ax2.scatter(x, y, alpha=0.5, s=20, color=COLORS.BLUE, label="Data points")
    if r is not None:
        ax2.plot(xline, slope * xline + intercept,
                 color=COLORS.RED, linewidth=2, label="Regression line")
        ax2.text(
            0.05, 0.95, stat_text, transform=ax2.transAxes,
            fontsize=FONT.ANNOT_NORMAL, va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8),
        )
    ax2.set_xlabel("GISD Score", fontsize=FONT.AXIS_LABEL)
    ax2.set_ylabel(ylabel, fontsize=FONT.AXIS_LABEL)
    ax2.tick_params(labelsize=FONT.TICK_NORMAL)
    ax2.grid(True, linestyle="--", alpha=GRID_ALPHA)
    ax2.legend(fontsize=FONT.LEGEND)
    fig2.tight_layout()
    save_figure(fig2, IMAGES_PATH, f"{output_stem}.png", dpi, False)

    return pdf


def plot_weekly_correlation(
    gisd: pd.DataFrame,
    weekly: pd.DataFrame,
    metric_col: str,
    ylabel: str,
    output_stem: str,
    dpi: int = 300,
    show: bool = False,
) -> Path:
    """Time series of weekly Pearson r (left) + total cases (right)."""
    merged = weekly.copy()
    merged["COUNTY_CODE"] = merged["COUNTY_CODE"].astype(str)
    merged = merged.merge(gisd, left_on="COUNTY_CODE", right_on="kreis_id", how="inner")

    weeks = sorted(merged["week"].unique())
    records = []
    for w in weeks:
        wd = merged[merged["week"] == w]
        r, p, n = _pearson(wd["gisd_score"], wd[metric_col])
        if r is not None:
            records.append({"week": w, "correlation": r, "p_value": p, "n": n})

    if not records:
        print(f"  No weekly correlations for {metric_col}")
        return IMAGES_PATH

    corr_df = pd.DataFrame(records)

    weekly_cases = (
        weekly.groupby("week")["cases"].sum()
        .reset_index()
        .sort_values("week")
    )

    fig, ax1 = plt.subplots(figsize=(14, 6))

    ax1.plot(
        corr_df["week"], corr_df["correlation"],
        marker="o", linewidth=2, markersize=4, color=COLORS.BLUE,
        label="Correlation",
    )
    ax1.axhline(0, color=COLORS.DARK, linestyle="--", alpha=0.5)
    ax1.set_xlabel("Calendar Year Week", fontsize=FONT.AXIS_LABEL)
    ax1.set_ylabel("Pearson Correlation Coefficient", fontsize=FONT.AXIS_LABEL,
                    color=COLORS.BLUE)
    ax1.tick_params(axis="y", labelcolor=COLORS.BLUE, labelsize=FONT.TICK_NORMAL)
    ax1.tick_params(axis="x", rotation=45, labelsize=FONT.TICK_TINY)

    # Show every Nth label to avoid clutter
    n_labels = len(corr_df)
    step = max(1, n_labels // 20)
    ax1.set_xticks(corr_df["week"].values[::step])

    ax1.grid(True, linestyle="--", alpha=GRID_ALPHA)

    mean_corr = corr_df["correlation"].mean()
    ax1.text(
        0.02, 0.98, f"Mean correlation: {mean_corr:.3f}",
        transform=ax1.transAxes, fontsize=FONT.ANNOT_NORMAL, va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8),
    )

    ax2 = ax1.twinx()
    ax2.plot(
        weekly_cases["week"], weekly_cases["cases"],
        marker="s", linewidth=2, markersize=4, color=COLORS.RED,
        label="Total Cases per Week",
    )
    ax2.set_ylabel("Total Cases per Week", fontsize=FONT.AXIS_LABEL,
                    color=COLORS.RED)
    ax2.tick_params(axis="y", labelcolor=COLORS.RED, labelsize=FONT.TICK_NORMAL)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=FONT.LEGEND)

    fig.tight_layout()

    pdf = save_figure(fig, IMAGES_PATH, f"{output_stem}.pdf", dpi, show)

    fig2, ax1b = plt.subplots(figsize=(14, 6))
    ax1b.plot(corr_df["week"], corr_df["correlation"],
              marker="o", linewidth=2, markersize=4, color=COLORS.BLUE, label="Correlation")
    ax1b.axhline(0, color=COLORS.DARK, linestyle="--", alpha=0.5)
    ax1b.set_xlabel("Calendar Year Week", fontsize=FONT.AXIS_LABEL)
    ax1b.set_ylabel("Pearson Correlation Coefficient", fontsize=FONT.AXIS_LABEL,
                     color=COLORS.BLUE)
    ax1b.tick_params(axis="y", labelcolor=COLORS.BLUE, labelsize=FONT.TICK_NORMAL)
    ax1b.tick_params(axis="x", rotation=45, labelsize=FONT.TICK_TINY)
    ax1b.set_xticks(corr_df["week"].values[::step])
    ax1b.grid(True, linestyle="--", alpha=GRID_ALPHA)
    ax1b.text(0.02, 0.98, f"Mean correlation: {mean_corr:.3f}",
              transform=ax1b.transAxes, fontsize=FONT.ANNOT_NORMAL, va="top",
              bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))
    ax2b = ax1b.twinx()
    ax2b.plot(weekly_cases["week"], weekly_cases["cases"],
              marker="s", linewidth=2, markersize=4, color=COLORS.RED,
              label="Total Cases per Week")
    ax2b.set_ylabel("Total Cases per Week", fontsize=FONT.AXIS_LABEL, color=COLORS.RED)
    ax2b.tick_params(axis="y", labelcolor=COLORS.RED, labelsize=FONT.TICK_NORMAL)
    h1b, l1b = ax1b.get_legend_handles_labels()
    h2b, l2b = ax2b.get_legend_handles_labels()
    ax1b.legend(h1b + h2b, l1b + l2b, loc="upper right", fontsize=FONT.LEGEND)
    fig2.tight_layout()
    save_figure(fig2, IMAGES_PATH, f"{output_stem}.png", dpi, False)

    return pdf


def write_stats(
    gisd: pd.DataFrame,
    weekly: pd.DataFrame,
    filename: str = "gisd_correlation_stats.md",
) -> Path:
    """Write a markdown summary of overall and weekly correlations."""
    IMAGES_PATH.mkdir(parents=True, exist_ok=True)
    out = IMAGES_PATH / filename

    lines = [
        "# GISD Correlation Statistics",
        "",
        f"**Analysis timeframe:** {GRAPH_START_DATE} – {GRAPH_END_DATE}",
        f"**GISD year:** {GISD_YEAR}",
        f"**Counties in GISD data:** {len(gisd)}",
        "",
        "## Overall correlations (mean metric per county vs GISD score)",
        "",
        "| Metric | Pearson r | p-value | n counties |",
        "|--------|----------:|--------:|-----------:|",
    ]

    for col, scatter_label, _, _ in METRICS:
        agg = weekly.groupby("COUNTY_CODE")[col].mean().reset_index(name="value")
        agg["COUNTY_CODE"] = agg["COUNTY_CODE"].astype(str)
        merged = agg.merge(gisd, left_on="COUNTY_CODE", right_on="kreis_id", how="inner")
        r, p, n = _pearson(merged["gisd_score"], merged["value"])
        r_str = f"{r:.3f}" if r is not None else "N/A"
        p_str = f"{p:.2e}" if p is not None else "N/A"
        lines.append(f"| {scatter_label} | {r_str} | {p_str} | {n} |")

    lines += ["", "## Weekly correlation summaries", "",
              "| Metric | Mean r | Median r | Min r | Max r | Weeks |",
              "|--------|-------:|--------:|------:|------:|------:|"]

    merged_all = weekly.copy()
    merged_all["COUNTY_CODE"] = merged_all["COUNTY_CODE"].astype(str)
    merged_all = merged_all.merge(gisd, left_on="COUNTY_CODE", right_on="kreis_id", how="inner")

    for col, _, weekly_label, _ in METRICS:
        weeks = sorted(merged_all["week"].unique())
        rs = []
        for w in weeks:
            wd = merged_all[merged_all["week"] == w]
            r, _, n = _pearson(wd["gisd_score"], wd[col])
            if r is not None:
                rs.append(r)
        if rs:
            arr = np.array(rs)
            lines.append(
                f"| {weekly_label} | {arr.mean():.3f} | {np.median(arr):.3f} "
                f"| {arr.min():.3f} | {arr.max():.3f} | {len(arr)} |"
            )
        else:
            lines.append(f"| {weekly_label} | N/A | N/A | N/A | N/A | 0 |")

    out.write_text("\n".join(lines) + "\n")
    print(f"Saved: {out}")
    return out


def main(show: bool = False) -> None:
    print("Loading GISD scores ...")
    gisd = load_gisd_scores()
    print(f"  {len(gisd)} counties for year {GISD_YEAR}.")

    print("Loading weekly county data (this may take a moment) ...")
    weekly = load_weekly_county_data()
    print(f"  {len(weekly):,} weekly rows, "
          f"{weekly['COUNTY_CODE'].nunique()} counties, "
          f"{weekly['week'].nunique()} weeks.")

    for col, scatter_label, weekly_label, short in METRICS:
        print(f"\n--- {short} ---")
        plot_scatter(gisd, weekly, col, scatter_label,
                     f"gisd_scatter_{short}", show=show)
        plot_weekly_correlation(gisd, weekly, col, weekly_label,
                                f"gisd_weekly_{short}", show=show)

    write_stats(gisd, weekly)
    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GISD correlation analysis with COVID-19 metrics.",
    )
    parser.add_argument("--show", action="store_true",
                        help="Show plots interactively")
    args = parser.parse_args()
    main(show=args.show)
