"""
Per-phase sequencing statistics: bar charts and text report.

Assigns each calendar week to a pandemic phase, then computes per-phase
summary statistics (mean/median/std of sequencing rate and sequence counts).

Three-panel horizontal figure:
  Panel 1 – Mean sequencing rate (%) per phase with ±1 std error bars.
  Panel 2 – Mean sequences per week per phase with ±1 std error bars.
  Panel 3 – Total sequences and total positive cases per phase.

Output: phase_stats.pdf, phase_stats.png, phase_stats.txt
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    REGION_FEATURES_OUTPUT_PATH,
    COUNTRY_REGION_FEATURES_OUTPUT_FILENAME,
    VARIANT_AGGREGATED_DIR,
    COUNTRY_AGGREGATED_VARIANT_DATA_FILENAME,
    PHASES_CSV_PATH,
    IMAGES_BASE_PATH,
    GRAPH_START_DATE,
    GRAPH_END_DATE,
)
from visualisations_and_calculations.common.phases import load_main_phases
from visualisations_and_calculations.common.style import (
    COLORS, FONT, GRID_ALPHA, apply_style, save_figure,
)

apply_style()

IMAGES_PATH = IMAGES_BASE_PATH / "dataset_analysis" / "sequencing_rate"

SUBSIDY_END = "2023-22"


# Data loading mirrors sequencing_rate_visualisation.py
def load_weekly_cases() -> pd.DataFrame:
    path = REGION_FEATURES_OUTPUT_PATH / COUNTRY_REGION_FEATURES_OUTPUT_FILENAME
    df = pd.read_csv(path, usecols=["isSunday", "year-week", "newly_infected_7d_sum"])
    df = df[df["isSunday"] == 1].copy()
    df = df.rename(columns={"year-week": "week", "newly_infected_7d_sum": "positive_cases"})
    return df[["week", "positive_cases"]].reset_index(drop=True)


def load_weekly_sequences() -> pd.DataFrame:
    path = VARIANT_AGGREGATED_DIR / COUNTRY_AGGREGATED_VARIANT_DATA_FILENAME
    df = pd.read_csv(path)
    weekly = df.groupby("CALENDAR_YEAR_WEEK")["count"].sum().reset_index()
    weekly = weekly.rename(columns={"CALENDAR_YEAR_WEEK": "week", "count": "sequenced"})
    return weekly


def load_phases(include_subphases: bool = False) -> pd.DataFrame:
    return load_main_phases(PHASES_CSV_PATH, include_subphases=include_subphases)


def build_merged_weekly(cases: pd.DataFrame, sequences: pd.DataFrame) -> pd.DataFrame:
    merged = cases.merge(sequences, on="week", how="outer").fillna(0)
    merged["sequencing_rate"] = np.where(
        merged["positive_cases"] > 0,
        merged["sequenced"] / merged["positive_cases"] * 100,
        0.0,
    )
    merged = merged.sort_values("week").reset_index(drop=True)
    merged = merged[
        (merged["week"] >= GRAPH_START_DATE) & (merged["week"] <= SUBSIDY_END)
    ].reset_index(drop=True)
    return merged


def assign_phases(data: pd.DataFrame, phases: pd.DataFrame) -> pd.DataFrame:
    """Add 'phase' and 'phase_label' columns to the weekly data."""
    data = data.copy()
    data["phase"] = pd.Series(dtype="object", index=data.index)
    data["phase_label"] = ""

    for _, row in phases.iterrows():
        mask = (data["week"] >= row["start_date"]) & (data["week"] <= row["end_date"])
        short = row["description"].replace("Covid-19 ", "").replace("(VOC ", "(")
        data.loc[mask, "phase"] = str(row["phase"])
        data.loc[mask, "phase_label"] = f"P{row['phase']}: {short}"

    return data


def compute_phase_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Aggregate statistics per phase."""
    grouped = data.groupby("phase_label", sort=False)
    rows = []
    for label, grp in grouped:
        rows.append({
            "phase_label": label,
            "weeks": len(grp),
            "week_range": f"{grp['week'].iloc[0]} – {grp['week'].iloc[-1]}",
            "rate_mean": grp["sequencing_rate"].mean(),
            "rate_median": grp["sequencing_rate"].median(),
            "rate_std": grp["sequencing_rate"].std(),
            "rate_min": grp["sequencing_rate"].min(),
            "rate_max": grp["sequencing_rate"].max(),
            "seq_mean": grp["sequenced"].mean(),
            "seq_median": grp["sequenced"].median(),
            "seq_std": grp["sequenced"].std(),
            "seq_min": grp["sequenced"].min(),
            "seq_max": grp["sequenced"].max(),
            "seq_total": grp["sequenced"].sum(),
            "pos_mean": grp["positive_cases"].mean(),
            "pos_median": grp["positive_cases"].median(),
            "pos_std": grp["positive_cases"].std(),
            "pos_total": grp["positive_cases"].sum(),
        })
    return pd.DataFrame(rows)


def _short_label(label: str) -> str:
    """Shorten for y-axis ticks."""
    return label.replace("Omnikron", "Omicron")


def plot_phase_stats(
    summary: pd.DataFrame,
    output_filename: str = "phase_stats.pdf",
    figsize: tuple = (14, 6),
    dpi: int = 300,
    show_plot: bool = False,
) -> Path:
    labels = [_short_label(l) for l in summary["phase_label"]]
    y = np.arange(len(labels))
    bar_h = 0.55

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=figsize, sharey=True)

    # Panel 1: Mean sequencing rate
    ax1.barh(y, summary["rate_mean"], height=bar_h, color=COLORS.BLUE, alpha=0.85,
             xerr=summary["rate_std"], capsize=3, ecolor=COLORS.ERROR_BAR, error_kw={"linewidth": 0.8})
    for i, (mean, med) in enumerate(zip(summary["rate_mean"], summary["rate_median"])):
        ax1.text(mean + summary["rate_std"].iloc[i] + 0.3, i,
                 f"{mean:.1f}% (med {med:.1f}%)",
                 va="center", fontsize=FONT.ANNOT_NORMAL, color=COLORS.DARK)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=FONT.TABLE_CELL)
    ax1.set_xlabel("Sequencing rate (%)", fontsize=FONT.AXIS_LABEL)
    ax1.set_title("Mean sequencing rate", fontsize=FONT.TITLE_SMALL, fontweight="bold")
    ax1.invert_yaxis()
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="x", linestyle="--", alpha=GRID_ALPHA)

    # Panel 2: Mean sequences per week
    ax2.barh(y, summary["seq_mean"], height=bar_h, color=COLORS.AMBER, alpha=0.85,
             xerr=summary["seq_std"], capsize=3, ecolor=COLORS.ERROR_BAR, error_kw={"linewidth": 0.8})
    for i, (mean, med) in enumerate(zip(summary["seq_mean"], summary["seq_median"])):
        ax2.text(mean + summary["seq_std"].iloc[i] + 50, i,
                 f"{mean:,.0f} (med {med:,.0f})",
                 va="center", fontsize=FONT.ANNOT_NORMAL, color=COLORS.DARK)
    ax2.set_xlabel("Sequences per week", fontsize=FONT.AXIS_LABEL)
    ax2.set_title("Mean sequences per week", fontsize=FONT.TITLE_SMALL, fontweight="bold")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=GRID_ALPHA)

    # Panel 3: Totals
    bars_pos = ax3.barh(y - bar_h / 4, summary["pos_total"], height=bar_h / 2,
                        color=COLORS.BLUE, alpha=0.7, label="Positive cases")
    bars_seq = ax3.barh(y + bar_h / 4, summary["seq_total"], height=bar_h / 2,
                        color=COLORS.AMBER, alpha=0.85, label="Sequenced")
    for i, (pt, st) in enumerate(zip(summary["pos_total"], summary["seq_total"])):
        ax3.text(pt + summary["pos_total"].max() * 0.01, i - bar_h / 4,
                 f"{int(pt):,}", va="center", fontsize=FONT.TICK_SMALL, color=COLORS.DARK)
        ax3.text(st + summary["pos_total"].max() * 0.01, i + bar_h / 4,
                 f"{int(st):,}", va="center", fontsize=FONT.TICK_SMALL, color=COLORS.DARK)
    ax3.set_xlabel("Total count", fontsize=FONT.AXIS_LABEL)
    ax3.set_title("Total cases & sequences", fontsize=FONT.TITLE_SMALL, fontweight="bold")
    ax3.legend(fontsize=FONT.LEGEND, loc="lower right", framealpha=0.9)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.grid(axis="x", linestyle="--", alpha=GRID_ALPHA)

    fig.tight_layout()

    return save_figure(fig, IMAGES_PATH, output_filename, dpi, show_plot)


def plot_phase_stats_table(
    summary: pd.DataFrame,
    output_filename: str = "phase_stats_table.pdf",
    dpi: int = 300,
    show_plot: bool = False,
) -> Path:
    """Render per-phase statistics as a publication-ready table figure."""
    phase_labels = [_short_label(l) for l in summary["phase_label"]]

    def _pct(v):
        return f"{v:.2f}%"

    def _flt(v):
        return f"{v:,.0f}"

    def _intfmt(v):
        return f"{int(v):,}"

    row_defs = [
        ("Weeks", "weeks", str),
        ("Week range", "week_range", str),
        ("", None, None),
        ("Seq. rate – Mean", "rate_mean", _pct),
        ("Seq. rate – Median", "rate_median", _pct),
        ("Seq. rate – Std", "rate_std", _pct),
        ("Seq. rate – Min", "rate_min", _pct),
        ("Seq. rate – Max", "rate_max", _pct),
        ("", None, None),
        ("Seq./week – Mean", "seq_mean", _flt),
        ("Seq./week – Median", "seq_median", _flt),
        ("Seq./week – Std", "seq_std", _flt),
        ("Seq./week – Min", "seq_min", _intfmt),
        ("Seq./week – Max", "seq_max", _intfmt),
        ("Sequences – Total", "seq_total", _intfmt),
        ("", None, None),
        ("Pos. cases/week – Mean", "pos_mean", _flt),
        ("Pos. cases/week – Median", "pos_median", _flt),
        ("Pos. cases/week – Std", "pos_std", _flt),
        ("Positive cases – Total", "pos_total", _intfmt),
    ]

    row_labels = [r[0] for r in row_defs]
    cell_text = []
    for _, col_key, fmt in row_defs:
        if col_key is None:
            cell_text.append([""] * len(phase_labels))
        else:
            cell_text.append([fmt(row[col_key]) for _, row in summary.iterrows()])

    fig_width = max(12, 2.2 * len(phase_labels) + 3)
    fig, ax = plt.subplots(figsize=(fig_width, 7.5))
    ax.axis("off")

    table = ax.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=phase_labels,
        cellLoc="center",
        rowLoc="right",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(FONT.TABLE_CELL)
    table.scale(1.0, 1.4)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(COLORS.TABLE_EDGE)
        cell.set_linewidth(0.5)
        if row == 0:
            cell.set_facecolor(COLORS.TABLE_HEADER)
            cell.set_text_props(color="white", fontweight="bold", fontsize=FONT.TABLE_HEADER)
        elif row > 0 and row_labels[row - 1] == "":
            cell.set_facecolor(COLORS.TABLE_SPACER)
            cell.set_edgecolor(COLORS.TABLE_SPACER)
        elif row % 2 == 0:
            cell.set_facecolor(COLORS.TABLE_ALT_ROW)
        else:
            cell.set_facecolor("white")
        if col == -1:
            cell.set_facecolor("white" if row % 2 != 0 else COLORS.TABLE_ALT_ROW)
            if row == 0:
                cell.set_facecolor("white")
            if row > 0 and row_labels[row - 1] == "":
                cell.set_facecolor(COLORS.TABLE_SPACER)
                cell.set_edgecolor(COLORS.TABLE_SPACER)
            cell.set_text_props(fontweight="bold", fontsize=FONT.TABLE_HEADER)

    for (row, col), cell in table.get_celld().items():
        if row > 0 and row_labels[row - 1] == "":
            cell.set_height(cell.get_height() * 0.35)

    fig.tight_layout(pad=0.5)

    return save_figure(fig, IMAGES_PATH, output_filename, dpi, show_plot)


def write_phase_stats_report(summary: pd.DataFrame, output_path: Path) -> Path:
    lines = [
        "=" * 72,
        "  Per-Phase Sequencing Statistics",
        "=" * 72,
    ]

    for _, row in summary.iterrows():
        lines += [
            "",
            f"  {row['phase_label']}",
            f"  {'─' * (len(row['phase_label']) + 2)}",
            f"  Weeks:          {row['weeks']:>5}        Range: {row['week_range']}",
            "",
            f"  Sequencing rate (%)",
            f"    Mean:   {row['rate_mean']:>8.2f}%     Median: {row['rate_median']:>8.2f}%     Std: {row['rate_std']:>8.2f}%",
            f"    Min:    {row['rate_min']:>8.2f}%     Max:    {row['rate_max']:>8.2f}%",
            "",
            f"  Sequences per week",
            f"    Mean:   {row['seq_mean']:>10,.0f}     Median: {row['seq_median']:>10,.0f}     Std: {row['seq_std']:>10,.0f}",
            f"    Min:    {int(row['seq_min']):>10,}     Max:    {int(row['seq_max']):>10,}",
            f"    Total:  {int(row['seq_total']):>10,}",
            "",
            f"  Positive cases per week",
            f"    Mean:   {row['pos_mean']:>10,.0f}     Median: {row['pos_median']:>10,.0f}     Std: {row['pos_std']:>10,.0f}",
            f"    Total:  {int(row['pos_total']):>10,}",
        ]

    lines += ["", "=" * 72]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))
    print(f"Stats written to: {output_path}")
    return output_path


def main(output_name: str = "phase_stats",
         show_plot: bool = False) -> None:
    print("Loading data …")
    cases = load_weekly_cases()
    sequences = load_weekly_sequences()
    data = build_merged_weekly(cases, sequences)
    phases = load_phases(include_subphases=False)
    print(f"  {len(data)} weeks, {len(phases)} main phases.\n")

    print("Assigning phases …")
    data = assign_phases(data, phases)

    unassigned = data["phase"].isna().sum()
    if unassigned:
        print(f"  Warning: {unassigned} weeks not covered by any phase")
    data = data[data["phase"].notna()].reset_index(drop=True)

    summary = compute_phase_summary(data)

    plot_phase_stats(summary, output_filename=f"{output_name}.pdf",
                     show_plot=show_plot)
    plot_phase_stats_table(summary, output_filename=f"{output_name}_table.pdf")
    write_phase_stats_report(summary, IMAGES_PATH / f"{output_name}.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Per-phase sequencing statistics plot and report.",
    )
    parser.add_argument("--output", type=str, default="phase_stats",
                        help="Base output filename (extensions appended)")
    parser.add_argument("--show", action="store_true", help="Show plot interactively")
    args = parser.parse_args()

    main(output_name=args.output, show_plot=args.show)
