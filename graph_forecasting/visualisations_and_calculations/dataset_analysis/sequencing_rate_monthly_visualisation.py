"""
Monthly sequencing rate: positive cases vs sequenced genomes in Germany.

Two-panel figure (produced in both horizontal and vertical orientation):
  Panel 1 – pandemic-phase timeline (separator lines between major phases).
  Panel 2 – bar chart with one bar per calendar month.
            Blue bars = reported positive cases; orange bars = sequenced genomes.
            Percentage labels show the sequencing rate.

Optional full-width lines mark three subsidy milestones.

Output: sequencing_rate_monthly_horizontal.pdf, sequencing_rate_monthly_vertical.pdf
"""

import argparse
from datetime import date, timedelta

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
SUBSIDY_REDUCTION = "2022-26"   #  1 Jul 2022 – reimbursement decreased
SUBSIDY_END = "2023-22"         # 31 May 2023 – regulation expires

SUBSIDY_START_DATE = date(2021, 1, 19)
SUBSIDY_REDUCTION_DATE = date(2022, 7, 1)
SUBSIDY_END_DATE = date(2023, 5, 31)

SUBSIDY_START_MONTH = "2021-01"
SUBSIDY_REDUCTION_MONTH = "2022-07"
SUBSIDY_END_MONTH = "2023-05"



def _iso_week_to_month(yw: str) -> str:
    """Map an ISO year-week string ('YYYY-WW') to 'YYYY-MM' via the Thursday rule."""
    y, w = yw.split("-")
    jan4 = date(int(y), 1, 4)
    start_of_w1 = jan4 - timedelta(days=jan4.isoweekday() - 1)
    thursday = start_of_w1 + timedelta(weeks=int(w) - 1, days=3)
    return thursday.strftime("%Y-%m")


def _iso_week_to_date(yw: str) -> date:
    """Return the Thursday of an ISO year-week."""
    y, w = yw.split("-")
    jan4 = date(int(y), 1, 4)
    start_of_w1 = jan4 - timedelta(days=jan4.isoweekday() - 1)
    return start_of_w1 + timedelta(weeks=int(w) - 1, days=3)


import calendar

def _date_to_bar_position(d: date, month_index_map: dict[str, int]) -> float | None:
    """Convert a calendar date to a fractional bar position.

    Each month bar spans [idx - 0.5, idx + 0.5].  A date on day D of a
    month with N days maps to idx - 0.5 + D/N.
    """
    month_key = d.strftime("%Y-%m")
    idx = month_index_map.get(month_key)
    if idx is None:
        return None
    days_in_month = calendar.monthrange(d.year, d.month)[1]
    frac = d.day / days_in_month
    return idx - 0.5 + frac


def _phase_boundary_pos(yw: str, month_index_map: dict[str, int], fallback: float) -> float:
    """
    Fractional bar position of a phase boundary given as an ISO 'YYYY-WW'.
    """
    pos = _date_to_bar_position(_iso_week_to_date(yw), month_index_map)
    return pos if pos is not None else fallback


def _graph_start_month() -> str:
    return _iso_week_to_month(GRAPH_START_DATE)


def _graph_end_month() -> str:
    return _iso_week_to_month(GRAPH_END_DATE)


def load_monthly_cases() -> pd.DataFrame:
    """Monthly positive-case counts from daily country features."""
    path = REGION_FEATURES_OUTPUT_PATH / COUNTRY_REGION_FEATURES_OUTPUT_FILENAME
    df = pd.read_csv(path, usecols=["day_idx", "newly_infected"])
    df["day_idx"] = pd.to_datetime(df["day_idx"])
    df["month"] = df["day_idx"].dt.strftime("%Y-%m")
    monthly = df.groupby("month")["newly_infected"].sum().reset_index()
    monthly = monthly.rename(columns={"newly_infected": "positive_cases"})
    return monthly


def load_monthly_sequences() -> pd.DataFrame:
    """Monthly sequenced-genome counts from the country-level variant aggregate."""
    path = VARIANT_AGGREGATED_DIR / COUNTRY_AGGREGATED_VARIANT_DATA_FILENAME
    df = pd.read_csv(path)
    df["month"] = df["CALENDAR_YEAR_WEEK"].apply(_iso_week_to_month)
    monthly = df.groupby("month")["count"].sum().reset_index()
    monthly = monthly.rename(columns={"count": "sequenced"})
    return monthly


def load_phases() -> pd.DataFrame:
    """Pandemic phase definitions (main phases only) with month bounds."""
    df = load_main_phases(PHASES_CSV_PATH)
    df["start_month"] = df["start_date"].apply(_iso_week_to_month)
    df["end_month"] = df["end_date"].apply(_iso_week_to_month)
    return df


def build_merged_monthly(
    cases: pd.DataFrame, sequences: pd.DataFrame
) -> pd.DataFrame:
    merged = cases.merge(sequences, on="month", how="outer").fillna(0)
    merged["sequencing_rate"] = np.where(
        merged["positive_cases"] > 0,
        merged["sequenced"] / merged["positive_cases"] * 100,
        0.0,
    )
    merged = merged.sort_values("month").reset_index(drop=True)
    start_m = _graph_start_month()
    merged = merged[
        (merged["month"] >= start_m) & (merged["month"] <= SUBSIDY_END_MONTH)
    ].reset_index(drop=True)
    return merged


def _format_month_label(m: str) -> str:
    """'2021-03' -> 'Mar 2021'."""
    MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    year, mon = m.split("-")
    return f"{MONTHS[int(mon) - 1]} {year}"


def _month_index_map(month_labels: list[str]) -> dict[str, int]:
    return {m: i for i, m in enumerate(month_labels)}


def _wrap_phase_label(description: str, span: int, vertical: bool = True) -> str:
    """Insert line breaks into a phase description so it fits the available span.

    *span* is the number of months the phase covers.  For the vertical
    layout (rotation=90) the text height is limited by the span; for the
    horizontal layout the text width is limited.
    """
    short = description.replace("Covid-19 ", "")
    if vertical:
        short = short.replace("(VOC ", " (")
    else:
        short = short.replace("(VOC ", "\n(")

    if span <= 2:
        short = short.replace("Summer Plateau 2021", "Summer\nPlateau 2021")
        short = short.replace("Second Wave", "Second\nWave")
        short = short.replace("Third Wave", "Third\nWave")
        short = short.replace("Fourth Wave", "Fourth\nWave")
        short = short.replace("Fifth Wave", "Fifth\nWave")
        short = short.replace("Sixth Wave", "Sixth\nWave")
        short = short.replace(" (Alpha)", "\n(Alpha)")
        short = short.replace(" (Delta)", "\n(Delta)")
        short = short.replace(" (Omicron", "\n(Omicron")
        short = short.replace(" (Omnikron", "\n(Omnikron")
    elif span <= 4:
        short = short.replace("Summer Plateau 2021", "Summer Plateau\n2021")
        short = short.replace(" (Omicron BA.1/BA.2)", "\n(Omicron BA.1/BA.2)")
        short = short.replace(" (Omnikron BA.5)", "\n(Omnikron BA.5)")
    return short


# Vertical layout (months on y-axis, horizontal bars)

def _short_phase_name(description: str) -> str:
    """Compact phase name for the monthly timeline panel."""
    s = description.replace("Covid-19 ", "")
    s = s.replace("(VOC ", "(")
    s = s.replace("Omnikron", "Omicron")
    return s


def _draw_phase_timeline_v(
    ax: plt.Axes, phases: pd.DataFrame, month_labels: list[str]
) -> None:
    mmap = _month_index_map(month_labels)
    n = len(month_labels)

    # The phase column holds, left→right: separator lines + phase text, then
    # the month labels right-aligned at the panel edge (the bar axis carries no
    # y labels). PHASE_X bounds the line/text region so neither overlaps the
    # month labels.
    PHASE_X = 0.45

    # Fractional boundary positions: each phase's start, plus the final end.
    starts = [
        _phase_boundary_pos(row["start_date"], mmap, mmap.get(row["start_month"], 0) - 0.5)
        for _, row in phases.iterrows()
    ]
    bounds = starts + [mmap.get(phases.iloc[-1]["end_month"], n - 1) + 0.5]

    for i, (_, row) in enumerate(phases.iterrows()):
        top, bottom = bounds[i], bounds[i + 1]
        ax.axhline(top, xmax=PHASE_X, color=COLORS.LIGHT_GRAY, linewidth=0.8, zorder=1)
        center = (top + bottom) / 2
        span = abs(bottom - top)
        # Wrap "... (Variant)" onto a second line so long names fit the column.
        short = _short_phase_name(row["description"]).replace(" (", "\n(", 1)
        fs = FONT.TICK_TINY if span >= 4 else FONT.ANNOT_TINY
        ax.text(
            PHASE_X / 2, center, short, ha="center", va="center",
            fontsize=fs, rotation=0,
            transform=ax.get_yaxis_transform(), zorder=2,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9),
        )

    ax.axhline(bounds[-1], xmax=PHASE_X, color=COLORS.LIGHT_GRAY, linewidth=0.8, zorder=1)

    # Month labels: right-aligned at the panel's right edge, clear of the lines.
    for i, m in enumerate(month_labels):
        ax.text(1.0, i, _format_month_label(m), ha="right", va="center",
                fontsize=FONT.TICK_NORMAL, transform=ax.get_yaxis_transform(), zorder=2)

    ax.set_ylim(-0.5, n - 0.5)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    # "Phase" title centered over the wave-name column (not the whole panel).
    ax.text(PHASE_X / 2, 1.01, "Phase", ha="center", va="bottom",
            fontsize=FONT.ANNOT_LARGE, fontweight="bold", transform=ax.transAxes)
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)


def _draw_bar_chart_v(
    ax: plt.Axes, data: pd.DataFrame, month_labels: list[str]
) -> None:
    y = np.arange(len(month_labels))
    h = 0.6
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
            ax.text(bar_end + max_val * 0.008, i,
                    f"{rate:.1f}% ({seq:,})",
                    va="center", fontsize=FONT.ANNOT_NORMAL, color=COLORS.DARK)

    # Month labels live in the phase panel (right-aligned), so the bar axis
    # carries no y labels — this keeps the phase lines/text clear of them.
    ax.set_yticks([])
    ax.set_ylim(-0.5, len(month_labels) - 0.5)
    ax.invert_yaxis()
    ax.set_xlabel("Positive tests", fontsize=FONT.AXIS_LABEL)
    ax.legend(loc="lower left", fontsize=FONT.LEGEND, framealpha=0.9, ncol=2,
              bbox_to_anchor=(0.0, 1.01))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=GRID_ALPHA)


def _draw_subsidy_lines_v(ax: plt.Axes, month_labels: list[str]) -> None:
    mmap = _month_index_map(month_labels)
    events = [
        (SUBSIDY_START_DATE, "Surveillance Ordinance takes effect (19 Jan 2021)"),
        (SUBSIDY_REDUCTION_DATE, "Reimbursement per sequence decreased (1 Jul 2022)"),
        (SUBSIDY_END_DATE, "Surveillance Ordinance expires (31 May 2023)"),
    ]
    for event_date, label in events:
        pos = _date_to_bar_position(event_date, mmap)
        if pos is None:
            continue
        # Two-line label: description on the first line, date in parens below.
        label_2l = label.replace(" (", "\n(", 1)
        ax.axhline(pos, color=COLORS.SUBSIDY, linewidth=0.8, linestyle="--", zorder=3)
        ax.text(0.98, pos - 0.15, label_2l, ha="right", va="bottom",
                fontsize=FONT.TICK_TINY, color=COLORS.SUBSIDY, fontweight="bold", zorder=4,
                transform=ax.get_yaxis_transform(),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORS.SUBSIDY,
                          alpha=0.95, lw=0.5))


def _draw_dataset_end_line_v(ax: plt.Axes, month_labels: list[str]) -> None:
    mmap = _month_index_map(month_labels)
    end_date = _iso_week_to_date(GRAPH_END_DATE)
    pos = _date_to_bar_position(end_date, mmap)
    if pos is None:
        return
    ax.axhline(pos, color=COLORS.DATASET_END, linewidth=0.8, linestyle="--", zorder=3)
    ax.text(0.98, pos - 0.15, f"End of modeled dataset ({end_date.strftime('%d %b %Y')})",
            ha="right", va="bottom", fontsize=FONT.TICK_TINY, color=COLORS.DATASET_END,
            fontweight="bold", zorder=4, transform=ax.get_yaxis_transform(),
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORS.DATASET_END,
                      alpha=0.95, lw=0.5))


# Horizontal layout (months on x-axis, vertical bars)

def _draw_phase_timeline_h(
    ax: plt.Axes, phases: pd.DataFrame, month_labels: list[str]
) -> None:
    mmap = _month_index_map(month_labels)
    n = len(month_labels)

    for _, row in phases.iterrows():
        x0 = mmap.get(row["start_month"], 0)
        x1 = mmap.get(row["end_month"], n - 1)
        sep = _phase_boundary_pos(row["start_date"], mmap, x0 - 0.5)
        ax.axvline(sep, color=COLORS.LIGHT_GRAY, linewidth=0.8, zorder=1)
        mid = (x0 + x1) / 2
        # Wave labels rotated vertical so narrow phases don't overlap.
        ax.text(
            mid, 0.5, _short_phase_name(row["description"]),
            ha="center", va="center", rotation=90,
            fontsize=FONT.TICK_TINY, transform=ax.get_xaxis_transform(), zorder=2,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
        )

    last_end = phases.iloc[-1]["end_month"]
    ax.axvline(mmap.get(last_end, n - 1) + 0.5, color=COLORS.LIGHT_GRAY, linewidth=0.8, zorder=1)

    ax.set_xlim(-0.5, n - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)


def _draw_bar_chart_h(
    ax: plt.Axes, data: pd.DataFrame, month_labels: list[str]
) -> None:
    x = np.arange(len(month_labels))
    width = 0.6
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
            ax.text(i, bar_top + max_val * 0.008,
                    f"{rate:.1f}%\n({seq:,})",
                    ha="center", va="bottom", rotation=90,
                    fontsize=FONT.ANNOT_TINY, color=COLORS.DARK)

    ax.set_xticks(x)
    ax.set_xticklabels([_format_month_label(m) for m in month_labels],
                       fontsize=FONT.TICK_SMALL, rotation=45, ha="right")
    ax.set_xlim(-0.5, len(month_labels) - 0.5)
    ax.set_ylabel("Positive tests", fontsize=FONT.AXIS_LABEL)
    ax.set_xlabel("Month", fontsize=FONT.AXIS_LABEL)
    # Legend below the chart, clear of the rotated month labels + x-axis title.
    ax.legend(loc="upper center", fontsize=FONT.LEGEND, framealpha=0.9, ncol=2,
              bbox_to_anchor=(0.5, -0.22))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=GRID_ALPHA)


def _draw_subsidy_lines_h(ax: plt.Axes, month_labels: list[str]) -> None:
    mmap = _month_index_map(month_labels)
    events = [
        (SUBSIDY_START_DATE, "Surveillance Ordinance\ntakes effect\n(19 Jan 2021)"),
        (SUBSIDY_REDUCTION_DATE, "Reimbursement per\nsequence decreased\n(1 Jul 2022)"),
        (SUBSIDY_END_DATE, "Surveillance Ordinance\nexpires (31 May 2023)"),
    ]
    y_max = ax.get_ylim()[1]
    for event_date, label in events:
        pos = _date_to_bar_position(event_date, mmap)
        if pos is None:
            continue
        ax.axvline(pos, color=COLORS.SUBSIDY, linewidth=0.8, linestyle="--", zorder=3)
        ax.text(pos + 0.2, y_max * 0.95, label, ha="left", va="top",
                fontsize=FONT.ANNOT_TINY, color=COLORS.SUBSIDY, fontweight="bold", rotation=90,
                zorder=4,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORS.SUBSIDY,
                          alpha=0.95, lw=0.5))


def _draw_dataset_end_line_h(ax: plt.Axes, month_labels: list[str]) -> None:
    mmap = _month_index_map(month_labels)
    end_date = _iso_week_to_date(GRAPH_END_DATE)
    pos = _date_to_bar_position(end_date, mmap)
    if pos is None:
        return
    y_max = ax.get_ylim()[1]
    ax.axvline(pos, color=COLORS.DATASET_END, linewidth=0.8, linestyle="--", zorder=3)
    ax.text(pos + 0.2, y_max * 0.95,
            f"End of modeled\ndataset ({end_date.strftime('%d %b %Y')})",
            ha="left", va="top", fontsize=FONT.ANNOT_TINY, color=COLORS.DATASET_END,
            fontweight="bold", rotation=90, zorder=4,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COLORS.DATASET_END,
                      alpha=0.95, lw=0.5))


def plot_monthly_vertical(
    data: pd.DataFrame,
    phases: pd.DataFrame,
    output_filename: str = "sequencing_rate_monthly_vertical.pdf",
    figsize: tuple = (10, 12),
    dpi: int = 300,
    show_plot: bool = False,
    annotate_subsidies: bool = True,
) -> Path:
    month_labels = data["month"].tolist()

    fig = plt.figure(figsize=figsize)
    # Wider phase panel since it also carries the month labels.
    gs = gridspec.GridSpec(1, 2, width_ratios=[0.28, 0.72], wspace=0.02)
    ax_phase = fig.add_subplot(gs[0])
    ax_bars = fig.add_subplot(gs[1])

    _draw_phase_timeline_v(ax_phase, phases, month_labels)
    _draw_bar_chart_v(ax_bars, data, month_labels)
    if annotate_subsidies:
        _draw_subsidy_lines_v(ax_bars, month_labels)
    _draw_dataset_end_line_v(ax_bars, month_labels)

    return save_figure(fig, IMAGES_PATH, output_filename, dpi, show_plot)


def plot_monthly_horizontal(
    data: pd.DataFrame,
    phases: pd.DataFrame,
    output_filename: str = "sequencing_rate_monthly_horizontal.pdf",
    figsize: tuple = (14, 6),
    dpi: int = 300,
    show_plot: bool = False,
    annotate_subsidies: bool = True,
) -> Path:
    month_labels = data["month"].tolist()

    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(2, 1, height_ratios=[0.18, 0.82], hspace=0.02)
    ax_phase = fig.add_subplot(gs[0])
    ax_bars = fig.add_subplot(gs[1])

    _draw_phase_timeline_h(ax_phase, phases, month_labels)
    _draw_bar_chart_h(ax_bars, data, month_labels)
    if annotate_subsidies:
        _draw_subsidy_lines_h(ax_bars, month_labels)
    _draw_dataset_end_line_h(ax_bars, month_labels)

    return save_figure(fig, IMAGES_PATH, output_filename, dpi, show_plot)


def main(output_filename: str = "sequencing_rate_monthly",
         show_plot: bool = False,
         annotate_subsidies: bool = True) -> None:
    print("Loading monthly case counts …")
    cases = load_monthly_cases()
    print(f"  {len(cases)} months of case data.")

    print("Loading monthly sequence counts …")
    sequences = load_monthly_sequences()
    print(f"  {len(sequences)} months of sequence data.")

    start_m, end_m = _graph_start_month(), _graph_end_month()
    print(f"Merging (clipping to {start_m} – {end_m}) …")
    data = build_merged_monthly(cases, sequences)
    print(f"  {len(data)} months after merge.\n")

    print("Loading pandemic phases …")
    phases = load_phases()
    print(f"  {len(phases)} major phases.\n")

    stem = Path(output_filename).stem

    plot_monthly_vertical(
        data, phases,
        output_filename=f"{stem}_vertical.pdf",
        show_plot=False,
        annotate_subsidies=annotate_subsidies,
    )
    plot_monthly_horizontal(
        data, phases,
        output_filename=f"{stem}_horizontal.pdf",
        show_plot=show_plot,
        annotate_subsidies=annotate_subsidies,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Monthly sequencing rate bar chart with phase timeline.",
    )
    parser.add_argument("--output", type=str, default="sequencing_rate_monthly.pdf",
                        help="Base output filename (orientations appended)")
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
