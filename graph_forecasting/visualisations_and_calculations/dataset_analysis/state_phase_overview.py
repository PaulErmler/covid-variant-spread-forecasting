"""
Per-state data overview: sequences collected vs. positive cases.

For each German state, counts the total number of sequences collected and the
total number of positive COVID-19 cases, then repeats that table for every main
pandemic phase.

Outputs (under dataset_analysis/state_overview/):
  state_overview.pdf/png        – overall table, one row per state.
  state_overview_by_phase.pdf/png – the same two columns, grouped per phase.
  state_overview.csv            – long-form (state × phase) counts.
  state_overview.md             – markdown rendering of both tables.
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    GRAPH_END_DATE,
    GRAPH_START_DATE,
    PHASES_CSV_PATH,
    REGION_FEATURES_OUTPUT_PATH,
    STATE_AGGREGATED_VARIANT_DATA_FILENAME,
    STATE_REGION_FEATURES_OUTPUT_FILENAME,
    IMAGES_BASE_PATH,
    VARIANT_AGGREGATED_DIR,
)
from visualisations_and_calculations.common.phases import load_main_phases
from visualisations_and_calculations.common.style import (
    COLORS, FONT, apply_style, save_figure,
)

apply_style()

IMAGES_PATH = IMAGES_BASE_PATH / "dataset_analysis" / "state_overview"

OVERALL_LABEL = "Overall"


def load_state_sequences() -> pd.DataFrame:
    """Per (state, week) sequence counts with the state name attached."""
    path = VARIANT_AGGREGATED_DIR / STATE_AGGREGATED_VARIANT_DATA_FILENAME
    df = pd.read_csv(path, usecols=["region", "region_name", "CALENDAR_YEAR_WEEK", "count"])
    df = df.rename(columns={"region": "state_id", "CALENDAR_YEAR_WEEK": "week"})
    weekly = (
        df.groupby(["state_id", "region_name", "week"], as_index=False)["count"]
        .sum()
        .rename(columns={"count": "sequenced"})
    )
    return weekly[(weekly["week"] >= GRAPH_START_DATE) & (weekly["week"] <= GRAPH_END_DATE)]


def load_state_cases() -> pd.DataFrame:
    """Per (state, week) positive-case counts (weekly Sunday snapshots)."""
    path = REGION_FEATURES_OUTPUT_PATH / STATE_REGION_FEATURES_OUTPUT_FILENAME
    df = pd.read_csv(path, usecols=["state_id", "isSunday", "year-week", "newly_infected_7d_sum"])
    df = df[df["isSunday"] == 1].copy()
    df = df.rename(columns={"year-week": "week", "newly_infected_7d_sum": "positive_cases"})
    df = df[(df["week"] >= GRAPH_START_DATE) & (df["week"] <= GRAPH_END_DATE)]
    return df[["state_id", "week", "positive_cases"]].reset_index(drop=True)


def load_phases() -> pd.DataFrame:
    """Main pandemic phases only, with phase ids as strings."""
    df = load_main_phases(PHASES_CSV_PATH)
    df["phase"] = df["phase"].astype(str)
    return df


def _assign_phase(week: pd.Series, phases: pd.DataFrame) -> pd.Series:
    """Map each "YYYY-WW" week string to its phase id (or NaN if uncovered)."""
    out = pd.Series(pd.NA, index=week.index, dtype="object")
    for _, row in phases.iterrows():
        mask = (week >= row["start_date"]) & (week <= row["end_date"])
        out.loc[mask] = row["phase"]
    return out


def build_state_phase_counts(
    sequences: pd.DataFrame, cases: pd.DataFrame, phases: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], dict[int, str], dict[str, str]]:
    """Return long-form (state × phase) counts plus ordering/label helpers.

    The long frame carries an ``Overall`` phase row per state (sum across all
    covered weeks) alongside one row per real phase.
    """
    state_names = (
        sequences.drop_duplicates("state_id").set_index("state_id")["region_name"].to_dict()
    )

    seq = sequences.copy()
    seq["phase"] = _assign_phase(seq["week"], phases)
    cas = cases.copy()
    cas["phase"] = _assign_phase(cas["week"], phases)

    seq_phase = seq.dropna(subset=["phase"]).groupby(["state_id", "phase"])["sequenced"].sum()
    cas_phase = cas.dropna(subset=["phase"]).groupby(["state_id", "phase"])["positive_cases"].sum()
    seq_all = seq.dropna(subset=["phase"]).groupby("state_id")["sequenced"].sum()
    cas_all = cas.dropna(subset=["phase"]).groupby("state_id")["positive_cases"].sum()

    rows = []
    for state_id in sorted(state_names):
        rows.append({
            "state_id": state_id, "state": state_names[state_id], "phase": OVERALL_LABEL,
            "sequenced": int(seq_all.get(state_id, 0)),
            "positive_cases": int(cas_all.get(state_id, 0)),
        })
        for phase in phases["phase"]:
            rows.append({
                "state_id": state_id, "state": state_names[state_id], "phase": phase,
                "sequenced": int(seq_phase.get((state_id, phase), 0)),
                "positive_cases": int(cas_phase.get((state_id, phase), 0)),
            })

    long_df = pd.DataFrame(rows)
    # Sequencing rate: sequences as a percentage of positive cases (NA when no
    # cases). Stored so the CSV carries it; tables format it on the fly.
    long_df["seq_per_case_pct"] = (
        100.0 * long_df["sequenced"] / long_df["positive_cases"].where(long_df["positive_cases"] > 0)
    )
    phase_order = [OVERALL_LABEL] + list(phases["phase"])
    phase_labels = {
        row["phase"]: row["description"].replace("Covid-19 ", "").replace("(VOC ", "(")
        for _, row in phases.iterrows()
    }
    phase_labels[OVERALL_LABEL] = "Overall"
    return long_df, phase_order, state_names, phase_labels


def _state_order(long_df: pd.DataFrame) -> list[str]:
    return (
        long_df.drop_duplicates("state_id").sort_values("state_id")["state"].tolist()
    )


def _fmt_ratio(sequenced: float, positive_cases: float) -> str:
    """Sequences as a percentage of positive cases; '—' when no cases."""
    if positive_cases <= 0:
        return "—"
    return f"{100.0 * sequenced / positive_cases:.2f}%"


def _style_table(table, n_data_cols: int, header_rows: int = 1) -> None:
    """Apply the shared thesis table styling (header band, zebra rows)."""
    table.auto_set_font_size(False)
    table.set_fontsize(FONT.TABLE_CELL)
    table.scale(1.0, 1.4)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(COLORS.TABLE_EDGE)
        cell.set_linewidth(0.5)
        if row < header_rows:
            cell.set_facecolor(COLORS.TABLE_HEADER)
            cell.set_text_props(color="white", fontweight="bold", fontsize=FONT.TABLE_HEADER)
        elif (row - header_rows) % 2 == 0:
            cell.set_facecolor(COLORS.TABLE_ALT_ROW)
        else:
            cell.set_facecolor("white")
        if col == -1:  # row labels (state names)
            cell.set_text_props(fontweight="bold", fontsize=FONT.TABLE_HEADER)
            if row >= header_rows:
                cell.set_facecolor(
                    COLORS.TABLE_ALT_ROW if (row - header_rows) % 2 == 0 else "white"
                )


def plot_overall_table(long_df: pd.DataFrame, output_filename: str,
                       show_plot: bool = False) -> Path:
    """Overall per-state table: rows = states, cols = sequences & cases."""
    overall = long_df[long_df["phase"] == OVERALL_LABEL].sort_values("state_id")
    states = overall["state"].tolist()
    cell_text = [
        [f"{int(r.sequenced):,}", f"{int(r.positive_cases):,}",
         _fmt_ratio(r.sequenced, r.positive_cases)]
        for r in overall.itertuples()
    ]
    # Country total footer row.
    seq_tot, cas_tot = int(overall["sequenced"].sum()), int(overall["positive_cases"].sum())
    cell_text.append([f"{seq_tot:,}", f"{cas_tot:,}", _fmt_ratio(seq_tot, cas_tot)])
    row_labels = states + ["Germany (total)"]

    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(row_labels) + 1.0))
    ax.axis("off")
    table = ax.table(
        cellText=cell_text, rowLabels=row_labels,
        colLabels=["Sequences\ncollected", "Positive\ncases", "Seq./cases\n(%)"],
        cellLoc="center", rowLoc="right", loc="center",
    )
    _style_table(table, n_data_cols=3)
    ax.set_title("Sequences and positive cases per state",
                 fontsize=FONT.TITLE_SMALL, fontweight="bold", pad=12)
    fig.tight_layout()
    return save_figure(fig, IMAGES_PATH, output_filename, show=show_plot)


def plot_by_phase_table(long_df: pd.DataFrame, phase_order: list[str],
                        phase_labels: dict[str, str], output_filename: str,
                        show_plot: bool = False) -> Path:
    """Wide table: rows = states, columns grouped by phase (sequences & cases)."""
    states = _state_order(long_df)
    pivot = long_df.pivot_table(
        index="state", columns="phase",
        values=["sequenced", "positive_cases"], aggfunc="sum", fill_value=0,
    )

    col_headers: list[str] = []
    phase_cols: list[str] = []  # one phase per group of three columns
    for phase in phase_order:
        tag = "All" if phase == OVERALL_LABEL else f"P{phase}"
        col_headers += [f"{tag}\nSeq.", f"{tag}\nCases", f"{tag}\nratio"]
        phase_cols.append(phase)

    cell_text = []
    for state in states:
        row = []
        for phase in phase_cols:
            seq = pivot.loc[state, ("sequenced", phase)]
            cas = pivot.loc[state, ("positive_cases", phase)]
            row += [f"{int(seq):,}", f"{int(cas):,}", _fmt_ratio(seq, cas)]
        cell_text.append(row)

    fig_w = max(11.0, 0.9 * len(col_headers) + 3.0)
    fig, ax = plt.subplots(figsize=(fig_w, 0.42 * len(states) + 1.4))
    ax.axis("off")
    table = ax.table(
        cellText=cell_text, rowLabels=states, colLabels=col_headers,
        cellLoc="center", rowLoc="right", loc="center",
    )
    _style_table(table, n_data_cols=len(col_headers))

    # Tint the leading "All" group so the overall block reads apart from phases.
    for (row, col), cell in table.get_celld().items():
        if 0 <= col < 3 and row > 0:
            cell.set_facecolor(COLORS.TABLE_SPACER)

    ax.set_title(
        "Sequences and positive cases per state, by pandemic phase",
        fontsize=FONT.TITLE_SMALL, fontweight="bold", pad=12,
    )
    # Phase descriptions as a caption so the Pn column tags stay short.
    caption = "   ".join(
        f"P{p}: {phase_labels[p]}" for p in phase_order if p != OVERALL_LABEL
    )
    fig.text(0.5, 0.01, caption, ha="center", va="bottom",
             fontsize=FONT.ANNOT_SMALL, color=COLORS.DARK)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return save_figure(fig, IMAGES_PATH, output_filename, show=show_plot)


def write_outputs(long_df: pd.DataFrame, phase_order: list[str],
                  phase_labels: dict[str, str], base: str) -> None:
    IMAGES_PATH.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(IMAGES_PATH / f"{base}.csv", index=False)

    states = _state_order(long_df)
    pivot = long_df.pivot_table(
        index="state", columns="phase",
        values=["sequenced", "positive_cases"], aggfunc="sum", fill_value=0,
    )
    lines = ["# Sequences and positive cases per state", ""]

    def _phase_block(phase: str, heading: str) -> list[str]:
        block = [heading, "",
                 "| State | Sequences collected | Positive cases | Seq./cases (%) |",
                 "|---|---|---|---|"]
        for state in states:
            seq = pivot.loc[state, ("sequenced", phase)]
            cas = pivot.loc[state, ("positive_cases", phase)]
            block.append(
                f"| {state} | {int(seq):,} | {int(cas):,} | {_fmt_ratio(seq, cas)} |"
            )
        block.append("")
        return block

    lines += _phase_block(OVERALL_LABEL, "## Overall")
    for phase in phase_order:
        if phase == OVERALL_LABEL:
            continue
        lines += _phase_block(phase, f"## Phase {phase} — {phase_labels[phase]}")

    (IMAGES_PATH / f"{base}.md").write_text("\n".join(lines))
    print(f"Wrote: {IMAGES_PATH / f'{base}.md'}")


def main(output_name: str = "state_overview", show_plot: bool = False) -> None:
    print("Loading data …")
    sequences = load_state_sequences()
    cases = load_state_cases()
    phases = load_phases()
    print(f"  {sequences['state_id'].nunique()} states, {len(phases)} main phases.\n")

    long_df, phase_order, _, phase_labels = build_state_phase_counts(
        sequences, cases, phases)

    plot_overall_table(long_df, f"{output_name}.pdf", show_plot=show_plot)
    plot_by_phase_table(long_df, phase_order, phase_labels,
                        f"{output_name}_by_phase.pdf", show_plot=show_plot)
    write_outputs(long_df, phase_order, phase_labels, output_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Per-state sequences/positive-cases tables, overall and by phase.",
    )
    parser.add_argument("--output", type=str, default="state_overview",
                        help="Base output filename (extensions appended).")
    parser.add_argument("--show", action="store_true", help="Show plots interactively.")
    args = parser.parse_args()
    main(output_name=args.output, show_plot=args.show)
