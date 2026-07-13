"""
Weekly sequencing rate: positive cases vs sequenced genomes in Germany.

Two-panel figure (produced in both horizontal and vertical orientation):
  Panel 1 – pandemic-phase timeline (separator lines between major phases).
  Panel 2 – bar chart with one bar per calendar week.
            Blue bars = reported positive cases; orange bars = sequenced genomes.
            Percentage labels show the sequencing rate (sequenced / positive * 100).

Optional full-width lines mark three subsidy milestones.

Output: sequencing_rate_horizontal.pdf, sequencing_rate_vertical.pdf,
        sequencing_rate_stats.txt
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import sys
from pathlib import Path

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

SUBSIDY_START = "2021-03"       # 19 Jan 2021 – Surveillance Ordinance takes effect
SUBSIDY_REDUCTION = "2022-26"  #  1 Jul 2022 – reimbursement decreased
SUBSIDY_END = "2023-22"        # 31 May 2023 – regulation expires


def load_weekly_cases() -> pd.DataFrame:
    """Weekly positive-case counts from the pre-aggregated country features."""
    path = REGION_FEATURES_OUTPUT_PATH / COUNTRY_REGION_FEATURES_OUTPUT_FILENAME
    df = pd.read_csv(path, usecols=["isSunday", "year-week", "newly_infected_7d_sum"])
    df = df[df["isSunday"] == 1].copy()
    df = df.rename(columns={"year-week": "week", "newly_infected_7d_sum": "positive_cases"})
    return df[["week", "positive_cases"]].reset_index(drop=True)


def load_weekly_sequences() -> pd.DataFrame:
    """Weekly sequenced-genome counts from the country-level variant aggregate."""
    path = VARIANT_AGGREGATED_DIR / COUNTRY_AGGREGATED_VARIANT_DATA_FILENAME
    df = pd.read_csv(path)
    weekly = df.groupby("CALENDAR_YEAR_WEEK")["count"].sum().reset_index()
    weekly = weekly.rename(columns={"CALENDAR_YEAR_WEEK": "week", "count": "sequenced"})
    return weekly


def load_phases() -> pd.DataFrame:
    """Pandemic phase definitions (main phases only)."""
    return load_main_phases(PHASES_CSV_PATH)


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


def _format_week_label(w: str) -> str:
    """'2021-05' -> '5/2021'."""
    year, wk = w.split("-")
    return f"{int(wk)}/{year}"


def _week_index_map(week_labels: list[str]) -> dict[str, int]:
    return {w: i for i, w in enumerate(week_labels)}


# Vertical layout (weeks on y-axis, horizontal bars)

def _draw_phase_timeline_v(ax: plt.Axes, phases: pd.DataFrame,
                           week_labels: list[str]) -> None:
    """Phase separator lines on a vertical (weeks-on-y) axis."""
    wmap = _week_index_map(week_labels)
    n = len(week_labels)

    for _, row in phases.iterrows():
        start = row["start_date"]
        end = row["end_date"]
        y0 = wmap.get(start, 0)
        y1 = wmap.get(end, n - 1)

        ax.axhline(y0 - 0.5, color=COLORS.LIGHT_GRAY, linewidth=0.8, zorder=1)
        mid = (y0 + y1) / 2
        short = row["description"].replace("Covid-19 ", "").replace("(VOC ", " (")
        short = short.replace("Summer Plateau 2021", "Summer\nPlateau\n2021")
        ax.text(0.5, mid, short, ha="center", va="center",
                fontsize=FONT.ANNOT_TINY, rotation=90,
                transform=ax.get_yaxis_transform(), zorder=2,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))

    ax.axhline(wmap.get(phases.iloc[-1]["end_date"], n - 1) + 0.5,
               color=COLORS.LIGHT_GRAY, linewidth=0.8, zorder=1)

    ax.set_ylim(-0.5, n - 0.5)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Phase | Calendar Week", fontsize=FONT.ANNOT_LARGE, fontweight="bold")
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)


def _draw_bar_chart_v(ax: plt.Axes, data: pd.DataFrame,
                      week_labels: list[str]) -> None:
    """Horizontal bar chart (weeks on y-axis)."""
    y = np.arange(len(week_labels))
    h = 0.5
    ax.barh(y, data["positive_cases"].values, height=h, color=COLORS.BLUE,
            label="Positive tests", edgecolor="white", linewidth=0.3)
    ax.barh(y, data["sequenced"].values, height=h, color=COLORS.AMBER,
            label="Sequenced tests", edgecolor="white", linewidth=0.3)

    max_val = data["positive_cases"].max()
    for i, (_, row) in enumerate(data.iterrows()):
        rate = row["sequencing_rate"]
        seq = int(row["sequenced"])
        bar_end = max(row["positive_cases"], row["sequenced"])
        if rate > 0:
            ax.text(bar_end + max_val * 0.005, i,
                    f"{rate:.1f}% ({seq:,})",
                    va="center", fontsize=FONT.ANNOT_TINY, color=COLORS.DARK)

    tick_step = max(1, len(week_labels) // 40)
    ticks = list(range(0, len(week_labels), tick_step))
    ax.set_yticks(ticks)
    ax.set_yticklabels([_format_week_label(week_labels[i]) for i in ticks], fontsize=FONT.TICK_TINY)
    ax.set_ylim(-0.5, len(week_labels) - 0.5)
    ax.invert_yaxis()
    ax.set_xlabel("Positive tests", fontsize=FONT.AXIS_LABEL)
    ax.legend(loc="upper right", fontsize=FONT.LEGEND, framealpha=0.9,
              bbox_to_anchor=(1.0, 1.02))
    ax.grid(axis="x", linestyle="--", alpha=GRID_ALPHA)


def _draw_subsidy_lines_v(ax: plt.Axes, week_labels: list[str]) -> None:
    """Full-width horizontal lines for subsidy milestones (vertical layout)."""
    wmap = _week_index_map(week_labels)
    events = [
        (SUBSIDY_START, "Coronavirus Surveillance Ordinance takes effect (19 Jan 2021)"),
        (SUBSIDY_REDUCTION, "Reimbursement per sequence decreased (1 Jul 2022)"),
        (SUBSIDY_END, "Surveillance Ordinance expires (31 May 2023)"),
    ]
    for week_val, label in events:
        idx = wmap.get(week_val)
        if idx is None:
            continue
        ax.axhline(idx + 0.5, color=COLORS.SUBSIDY, linewidth=0.8, linestyle="--", zorder=3)
        ax.text(0.98, idx, label, ha="right", va="bottom",
                fontsize=FONT.ANNOT_TINY, color=COLORS.SUBSIDY, fontweight="bold", zorder=4,
                transform=ax.get_yaxis_transform(),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORS.SUBSIDY,
                          alpha=0.95, lw=0.5))


def _draw_dataset_end_line_v(ax: plt.Axes, week_labels: list[str]) -> None:
    """Line marking the end of the graph-building dataset (vertical layout)."""
    wmap = _week_index_map(week_labels)
    idx = wmap.get(GRAPH_END_DATE)
    if idx is None:
        return
    ax.axhline(idx + 0.5, color=COLORS.DATASET_END, linewidth=0.8, linestyle="--", zorder=3)
    ax.text(0.98, idx, f"End of modeled dataset ({GRAPH_END_DATE})",
            ha="right", va="bottom", fontsize=FONT.ANNOT_TINY, color=COLORS.DATASET_END,
            fontweight="bold", zorder=4, transform=ax.get_yaxis_transform(),
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORS.DATASET_END,
                      alpha=0.95, lw=0.5))


# Horizontal layout (weeks on x-axis, vertical bars)

def _draw_phase_timeline_h(ax: plt.Axes, phases: pd.DataFrame,
                           week_labels: list[str]) -> None:
    """Phase separator lines on a horizontal (weeks-on-x) axis."""
    wmap = _week_index_map(week_labels)
    n = len(week_labels)

    for _, row in phases.iterrows():
        start = row["start_date"]
        end = row["end_date"]
        x0 = wmap.get(start, 0)
        x1 = wmap.get(end, n - 1)

        ax.axvline(x0 - 0.5, color=COLORS.LIGHT_GRAY, linewidth=0.8, zorder=1)
        mid = (x0 + x1) / 2
        short = row["description"].replace("Covid-19 ", "").replace("(VOC ", "\n(")
        short = short.replace("Summer Plateau 2021", "Summer\nPlateau")
        ax.text(mid, 0.5, short, ha="center", va="center",
                fontsize=FONT.ANNOT_TINY, transform=ax.get_xaxis_transform(), zorder=2,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=1.0))

    ax.axvline(wmap.get(phases.iloc[-1]["end_date"], n - 1) + 0.5,
               color=COLORS.LIGHT_GRAY, linewidth=0.8, zorder=1)

    ax.set_xlim(-0.5, n - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Phase | Calendar Week", fontsize=FONT.ANNOT_LARGE, fontweight="bold")
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)


def _draw_bar_chart_h(ax: plt.Axes, data: pd.DataFrame,
                      week_labels: list[str]) -> None:
    """Vertical bar chart (weeks on x-axis)."""
    x = np.arange(len(week_labels))
    width = 0.5
    ax.bar(x, data["positive_cases"].values, width=width, color=COLORS.BLUE,
           label="Positive tests", edgecolor="white", linewidth=0.3)
    ax.bar(x, data["sequenced"].values, width=width, color=COLORS.AMBER,
           label="Sequenced tests", edgecolor="white", linewidth=0.3)

    max_val = data["positive_cases"].max()
    for i, (_, row) in enumerate(data.iterrows()):
        rate = row["sequencing_rate"]
        seq = int(row["sequenced"])
        bar_top = max(row["positive_cases"], row["sequenced"])
        if rate > 0:
            ax.text(i, bar_top + max_val * 0.005,
                    f"{rate:.1f}% ({seq:,})",
                    ha="center", va="bottom", fontsize=FONT.ANNOT_TINY - 1, color=COLORS.DARK,
                    rotation=90)

    # Headroom above the tallest bar so the rotated bar labels stay inside this
    # axis rather than spilling up into the phase-timeline panel above.
    ax.set_ylim(top=max_val * 1.32)

    tick_step = max(1, len(week_labels) // 30)
    ticks = list(range(0, len(week_labels), tick_step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([_format_week_label(week_labels[i]) for i in ticks],
                       fontsize=FONT.TICK_TINY, rotation=45, ha="right")
    ax.set_xlim(-0.5, len(week_labels) - 0.5)
    ax.set_ylabel("Positive tests", fontsize=FONT.AXIS_LABEL)
    ax.set_xlabel("Calendar Week", fontsize=FONT.AXIS_LABEL)
    ax.legend(loc="upper right", fontsize=FONT.LEGEND, framealpha=0.9)
    ax.grid(axis="y", linestyle="--", alpha=GRID_ALPHA)


def _draw_subsidy_lines_h(ax: plt.Axes, week_labels: list[str]) -> None:
    """Full-width vertical lines for subsidy milestones (horizontal layout)."""
    wmap = _week_index_map(week_labels)
    events = [
        (SUBSIDY_START, "Coronavirus Surveillance\nOrdinance takes effect\n(19 Jan 2021)"),
        (SUBSIDY_REDUCTION, "Reimbursement per\nsequence decreased\n(1 Jul 2022)"),
        (SUBSIDY_END, "Surveillance Ordinance\nexpires (31 May 2023)"),
    ]
    y_max = ax.get_ylim()[1]
    for week_val, label in events:
        idx = wmap.get(week_val)
        if idx is None:
            continue
        ax.axvline(idx + 0.5, color=COLORS.SUBSIDY, linewidth=0.8, linestyle="--", zorder=3)
        ax.text(idx + 1.5, y_max * 0.95, label, ha="left", va="top",
                fontsize=FONT.ANNOT_TINY, color=COLORS.SUBSIDY, fontweight="bold", rotation=90,
                zorder=4,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORS.SUBSIDY,
                          alpha=0.95, lw=0.5))


def _draw_dataset_end_line_h(ax: plt.Axes, week_labels: list[str]) -> None:
    """Line marking the end of the graph-building dataset (horizontal layout)."""
    wmap = _week_index_map(week_labels)
    idx = wmap.get(GRAPH_END_DATE)
    if idx is None:
        return
    y_max = ax.get_ylim()[1]
    ax.axvline(idx + 0.5, color=COLORS.DATASET_END, linewidth=0.8, linestyle="--", zorder=3)
    ax.text(idx + 1.5, y_max * 0.95,
            f"End of modeled\ndataset ({GRAPH_END_DATE})",
            ha="left", va="top", fontsize=FONT.ANNOT_TINY, color=COLORS.DATASET_END,
            fontweight="bold", rotation=90, zorder=4,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORS.DATASET_END,
                      alpha=0.95, lw=0.5))


def _period_stats(df: pd.DataFrame, label: str) -> list[str]:
    """Compute summary statistics for a slice of the merged weekly data."""
    n_weeks = len(df)
    if n_weeks == 0:
        return [f"  {label}: no data"]

    rate = df["sequencing_rate"]
    seq = df["sequenced"]
    pos = df["positive_cases"]

    lines = [
        f"  {label}",
        f"  {'─' * (len(label) + 2)}",
        f"  Weeks covered:                        {n_weeks}",
        f"  Week range:                            {df['week'].iloc[0]} – {df['week'].iloc[-1]}",
        "",
        f"  Sequencing rate (%)",
        f"    Mean:                                {rate.mean():.2f}%",
        f"    Median:                              {rate.median():.2f}%",
        f"    Std deviation:                       {rate.std():.2f}%",
        f"    Min:                                 {rate.min():.2f}%  (week {df.loc[rate.idxmin(), 'week']})",
        f"    Max:                                 {rate.max():.2f}%  (week {df.loc[rate.idxmax(), 'week']})",
        "",
        f"  Sequences per week",
        f"    Mean:                                {seq.mean():,.0f}",
        f"    Median:                              {seq.median():,.0f}",
        f"    Std deviation:                       {seq.std():,.0f}",
        f"    Min:                                 {int(seq.min()):,}  (week {df.loc[seq.idxmin(), 'week']})",
        f"    Max:                                 {int(seq.max()):,}  (week {df.loc[seq.idxmax(), 'week']})",
        f"    Total:                               {int(seq.sum()):,}",
        "",
        f"  Positive cases per week",
        f"    Mean:                                {pos.mean():,.0f}",
        f"    Median:                              {pos.median():,.0f}",
        f"    Std deviation:                       {pos.std():,.0f}",
        f"    Total:                               {int(pos.sum()):,}",
    ]
    return lines


def _compute_period_dict(df: pd.DataFrame) -> dict:
    """Return a flat dict of summary statistics for one period slice."""
    if len(df) == 0:
        return {}
    rate, seq, pos = df["sequencing_rate"], df["sequenced"], df["positive_cases"]
    return {
        "weeks": len(df),
        "week_range": f"{df['week'].iloc[0]} – {df['week'].iloc[-1]}",
        "rate_mean": rate.mean(),
        "rate_median": rate.median(),
        "rate_std": rate.std(),
        "rate_min": rate.min(),
        "rate_max": rate.max(),
        "seq_mean": seq.mean(),
        "seq_median": seq.median(),
        "seq_std": seq.std(),
        "seq_min": int(seq.min()),
        "seq_max": int(seq.max()),
        "seq_total": int(seq.sum()),
        "pos_mean": pos.mean(),
        "pos_median": pos.median(),
        "pos_std": pos.std(),
        "pos_total": int(pos.sum()),
    }


def _split_periods(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into overall / pre-decrease / post-decrease, starting from SUBSIDY_START."""
    subsidised = data[data["week"] >= SUBSIDY_START].copy()
    pre = subsidised[subsidised["week"] < SUBSIDY_REDUCTION].copy()
    post = subsidised[subsidised["week"] >= SUBSIDY_REDUCTION].copy()
    return subsidised, pre, post


def write_stats_report(data: pd.DataFrame, output_path: Path) -> Path:
    """Write a plain-text statistics report next to the plot images."""
    subsidised = data[data["week"] >= SUBSIDY_START].copy()
    pre_reduction = subsidised[subsidised["week"] < SUBSIDY_REDUCTION].copy()
    post_reduction = subsidised[subsidised["week"] >= SUBSIDY_REDUCTION].copy()

    sections: list[str] = [
        "=" * 64,
        "  Sequencing Rate – Summary Statistics",
        f"  (from Surveillance Ordinance start {SUBSIDY_START} to {subsidised['week'].iloc[-1]})",
        "=" * 64,
        "",
    ]

    sections += _period_stats(subsidised, f"Overall ({SUBSIDY_START} – {subsidised['week'].iloc[-1]})")
    sections += ["", ""]
    sections += _period_stats(
        pre_reduction,
        f"Period 1: Before reimbursement decrease ({SUBSIDY_START} – {SUBSIDY_REDUCTION})"
    )
    sections += ["", ""]
    sections += _period_stats(
        post_reduction,
        f"Period 2: After reimbursement decrease  ({SUBSIDY_REDUCTION} – {subsidised['week'].iloc[-1]})"
    )

    sections += ["", ""]
    sections += [
        "  Additional dataset characteristics",
        "  " + "─" * 38,
        f"  Weeks with zero sequences:             {(subsidised['sequenced'] == 0).sum()}",
        f"  Weeks with rate > 20%:                 {(subsidised['sequencing_rate'] > 20).sum()}",
        f"  Weeks with rate > 10%:                 {(subsidised['sequencing_rate'] > 10).sum()}",
        f"  Weeks with rate >  5%:                 {(subsidised['sequencing_rate'] > 5).sum()}",
        "",
        f"  Ratio total seq / total positive:      "
        f"{subsidised['sequenced'].sum() / subsidised['positive_cases'].sum() * 100:.2f}%",
    ]

    sections += ["", "=" * 64]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = "\n".join(sections)
    output_path.write_text(report)
    print(f"Stats written to: {output_path}")
    return output_path


def plot_stats_table(
    data: pd.DataFrame,
    output_filename: str = "sequencing_rate_stats_table.pdf",
    dpi: int = 300,
    show_plot: bool = False,
) -> Path:
    """Render the period comparison as a publication-ready table figure."""
    full, pre, post = _split_periods(data)
    d_full = _compute_period_dict(full)
    d_pre = _compute_period_dict(pre)
    d_post = _compute_period_dict(post)

    col_labels = [
        "Overall",
        f"Before decrease\n({d_pre['week_range']})",
        f"After decrease\n({d_post['week_range']})",
    ]

    def _fmt_int(v):
        return f"{int(v):,}"

    def _fmt_pct(v):
        return f"{v:.2f}%"

    def _fmt_float(v):
        return f"{v:,.0f}"

    rows = [
        ("Weeks covered",
         str(d_full["weeks"]), str(d_pre["weeks"]), str(d_post["weeks"])),
        ("Week range",
         d_full["week_range"], d_pre["week_range"], d_post["week_range"]),
        ("", "", "", ""),
        ("Seq. rate – Mean",
         _fmt_pct(d_full["rate_mean"]), _fmt_pct(d_pre["rate_mean"]), _fmt_pct(d_post["rate_mean"])),
        ("Seq. rate – Median",
         _fmt_pct(d_full["rate_median"]), _fmt_pct(d_pre["rate_median"]), _fmt_pct(d_post["rate_median"])),
        ("Seq. rate – Std",
         _fmt_pct(d_full["rate_std"]), _fmt_pct(d_pre["rate_std"]), _fmt_pct(d_post["rate_std"])),
        ("Seq. rate – Min",
         _fmt_pct(d_full["rate_min"]), _fmt_pct(d_pre["rate_min"]), _fmt_pct(d_post["rate_min"])),
        ("Seq. rate – Max",
         _fmt_pct(d_full["rate_max"]), _fmt_pct(d_pre["rate_max"]), _fmt_pct(d_post["rate_max"])),
        ("", "", "", ""),
        ("Seq./week – Mean",
         _fmt_float(d_full["seq_mean"]), _fmt_float(d_pre["seq_mean"]), _fmt_float(d_post["seq_mean"])),
        ("Seq./week – Median",
         _fmt_float(d_full["seq_median"]), _fmt_float(d_pre["seq_median"]), _fmt_float(d_post["seq_median"])),
        ("Seq./week – Std",
         _fmt_float(d_full["seq_std"]), _fmt_float(d_pre["seq_std"]), _fmt_float(d_post["seq_std"])),
        ("Seq./week – Min",
         _fmt_int(d_full["seq_min"]), _fmt_int(d_pre["seq_min"]), _fmt_int(d_post["seq_min"])),
        ("Seq./week – Max",
         _fmt_int(d_full["seq_max"]), _fmt_int(d_pre["seq_max"]), _fmt_int(d_post["seq_max"])),
        ("Sequences – Total",
         _fmt_int(d_full["seq_total"]), _fmt_int(d_pre["seq_total"]), _fmt_int(d_post["seq_total"])),
        ("", "", "", ""),
        ("Pos. cases/week – Mean",
         _fmt_float(d_full["pos_mean"]), _fmt_float(d_pre["pos_mean"]), _fmt_float(d_post["pos_mean"])),
        ("Pos. cases/week – Median",
         _fmt_float(d_full["pos_median"]), _fmt_float(d_pre["pos_median"]), _fmt_float(d_post["pos_median"])),
        ("Pos. cases/week – Std",
         _fmt_float(d_full["pos_std"]), _fmt_float(d_pre["pos_std"]), _fmt_float(d_post["pos_std"])),
        ("Positive cases – Total",
         _fmt_int(d_full["pos_total"]), _fmt_int(d_pre["pos_total"]), _fmt_int(d_post["pos_total"])),
    ]

    row_labels = [r[0] for r in rows]
    cell_text = [[r[1], r[2], r[3]] for r in rows]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.axis("off")

    table = ax.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=col_labels,
        cellLoc="center",
        rowLoc="right",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(FONT.TABLE_CELL)
    table.scale(1.0, 1.45)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(COLORS.TABLE_EDGE)
        cell.set_linewidth(0.5)
        if row == 0:
            cell.set_facecolor(COLORS.TABLE_HEADER)
            cell.set_text_props(color="white", fontweight="bold", fontsize=FONT.TABLE_HEADER)
        elif row_labels[row - 1] == "" if row > 0 else False:
            cell.set_facecolor(COLORS.TABLE_SPACER)
            cell.set_edgecolor(COLORS.TABLE_SPACER)
        elif row % 2 == 0:
            cell.set_facecolor(COLORS.TABLE_ALT_ROW)
        else:
            cell.set_facecolor("white")
        if col == -1:
            cell.set_text_props(fontweight="bold", fontsize=FONT.TABLE_HEADER)
            cell.set_facecolor("white" if row % 2 != 0 else COLORS.TABLE_ALT_ROW)
            if row == 0:
                cell.set_facecolor("white")

    for (row, col), cell in table.get_celld().items():
        if row > 0 and row_labels[row - 1] == "":
            cell.set_height(cell.get_height() * 0.35)
            cell.set_edgecolor(COLORS.TABLE_SPACER)
            cell.set_facecolor(COLORS.TABLE_SPACER)

    fig.tight_layout(pad=0.5)
    return save_figure(fig, IMAGES_PATH, output_filename, dpi, show_plot)


def plot_stats_comparison(
    data: pd.DataFrame,
    output_filename: str = "sequencing_rate_stats_comparison.pdf",
    figsize: tuple = (13, 7),
    dpi: int = 300,
    show_plot: bool = False,
) -> Path:
    """Side-by-side bar chart comparing overall / pre / post reduction periods."""
    full, pre, post = _split_periods(data)
    d_full = _compute_period_dict(full)
    d_pre = _compute_period_dict(pre)
    d_post = _compute_period_dict(post)

    periods = ["Overall", "Before\ndecrease", "After\ndecrease"]
    colors = [COLORS.SKY_BLUE, COLORS.BLUE, COLORS.AMBER]
    x = np.arange(len(periods))
    w = 0.55

    fig, axes = plt.subplots(2, 3, figsize=figsize)

    def _bar(ax, values, errs, ylabel, title, fmt=",.0f", pct=False):
        bars = ax.bar(x, values, width=w, color=colors, edgecolor="white", linewidth=0.5)
        if errs is not None:
            ax.errorbar(x, values, yerr=errs, fmt="none", ecolor=COLORS.MID_GRAY,
                        capsize=4, linewidth=0.8)
        for i, (bar, v) in enumerate(zip(bars, values)):
            label = f"{v:.2f}%" if pct else f"{v:{fmt}}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    label, ha="center", va="bottom", fontsize=FONT.TICK_NORMAL, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(periods, fontsize=FONT.ANNOT_LARGE)
        ax.set_ylabel(ylabel, fontsize=FONT.AXIS_LABEL)
        ax.set_title(title, fontsize=FONT.TITLE_SMALL, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=GRID_ALPHA)

    # Row 1: sequencing rate
    _bar(axes[0, 0],
         [d_full["rate_mean"], d_pre["rate_mean"], d_post["rate_mean"]],
         [d_full["rate_std"], d_pre["rate_std"], d_post["rate_std"]],
         "%", "Mean sequencing rate", pct=True)
    _bar(axes[0, 1],
         [d_full["rate_median"], d_pre["rate_median"], d_post["rate_median"]],
         None, "%", "Median sequencing rate", pct=True)
    _bar(axes[0, 2],
         [d_full["rate_std"], d_pre["rate_std"], d_post["rate_std"]],
         None, "%", "Std dev – sequencing rate", pct=True)

    # Row 2: sequence counts
    _bar(axes[1, 0],
         [d_full["seq_mean"], d_pre["seq_mean"], d_post["seq_mean"]],
         [d_full["seq_std"], d_pre["seq_std"], d_post["seq_std"]],
         "Sequences", "Mean sequences / week")
    _bar(axes[1, 1],
         [d_full["seq_median"], d_pre["seq_median"], d_post["seq_median"]],
         None, "Sequences", "Median sequences / week")
    _bar(axes[1, 2],
         [d_full["seq_total"], d_pre["seq_total"], d_post["seq_total"]],
         None, "Sequences", "Total sequences")

    fig.tight_layout(h_pad=3.0)
    return save_figure(fig, IMAGES_PATH, output_filename, dpi, show_plot)


def plot_sequencing_rate_vertical(
    data: pd.DataFrame,
    phases: pd.DataFrame,
    output_filename: str = "sequencing_rate_vertical.pdf",
    figsize: tuple = (8, 18),
    dpi: int = 300,
    show_plot: bool = False,
    annotate_subsidies: bool = True,
) -> Path:
    week_labels = data["week"].tolist()

    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(1, 2, width_ratios=[0.15, 0.85], wspace=0.08)
    ax_phase = fig.add_subplot(gs[0])
    ax_bars = fig.add_subplot(gs[1])

    _draw_phase_timeline_v(ax_phase, phases, week_labels)
    _draw_bar_chart_v(ax_bars, data, week_labels)
    if annotate_subsidies:
        _draw_subsidy_lines_v(ax_bars, week_labels)
    _draw_dataset_end_line_v(ax_bars, week_labels)

    return save_figure(fig, IMAGES_PATH, output_filename, dpi, show_plot)


def plot_sequencing_rate_horizontal(
    data: pd.DataFrame,
    phases: pd.DataFrame,
    output_filename: str = "sequencing_rate_horizontal.pdf",
    figsize: tuple = (16, 6),
    dpi: int = 300,
    show_plot: bool = False,
    annotate_subsidies: bool = True,
) -> Path:
    week_labels = data["week"].tolist()

    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(2, 1, height_ratios=[0.1, 0.9], hspace=0.05)
    ax_phase = fig.add_subplot(gs[0])
    ax_bars = fig.add_subplot(gs[1])

    _draw_phase_timeline_h(ax_phase, phases, week_labels)
    _draw_bar_chart_h(ax_bars, data, week_labels)
    if annotate_subsidies:
        _draw_subsidy_lines_h(ax_bars, week_labels)
    _draw_dataset_end_line_h(ax_bars, week_labels)

    return save_figure(fig, IMAGES_PATH, output_filename, dpi, show_plot)


def main(output_filename: str = "sequencing_rate",
         show_plot: bool = False,
         annotate_subsidies: bool = True) -> None:
    print("Loading weekly case counts …")
    cases = load_weekly_cases()
    print(f"  {len(cases)} weeks of case data.")

    print("Loading weekly sequence counts …")
    sequences = load_weekly_sequences()
    print(f"  {len(sequences)} weeks of sequence data.")

    print("Merging (clipping to {0} – {1}) …".format(GRAPH_START_DATE, GRAPH_END_DATE))
    data = build_merged_weekly(cases, sequences)
    print(f"  {len(data)} weeks after merge.\n")

    print("Loading pandemic phases …")
    phases = load_phases()
    print(f"  {len(phases)} major phases.\n")

    stem = Path(output_filename).stem

    plot_sequencing_rate_vertical(
        data, phases,
        output_filename=f"{stem}_vertical.pdf",
        show_plot=False,
        annotate_subsidies=annotate_subsidies,
    )
    plot_sequencing_rate_horizontal(
        data, phases,
        output_filename=f"{stem}_horizontal.pdf",
        show_plot=False,
        annotate_subsidies=annotate_subsidies,
    )
    plot_stats_table(data, output_filename=f"{stem}_stats_table.pdf")
    plot_stats_comparison(data, output_filename=f"{stem}_stats_comparison.pdf")

    write_stats_report(data, IMAGES_PATH / f"{stem}_stats.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualise weekly sequencing rate alongside pandemic phases.",
    )
    parser.add_argument("--output", type=str, default="sequencing_rate.pdf",
                        help="Base output filename (orientations are appended)")
    parser.add_argument("--show", action="store_true", help="Show plot interactively")
    parser.add_argument(
        "--annotate-subsidies",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Draw subsidy milestone lines (default: on)",
    )
    args = parser.parse_args()

    main(
        output_filename=args.output,
        show_plot=args.show,
        annotate_subsidies=args.annotate_subsidies,
    )
