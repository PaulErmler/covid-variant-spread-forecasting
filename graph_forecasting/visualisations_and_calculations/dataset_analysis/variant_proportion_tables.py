"""
Country-wide variant proportion tables (week / month / phase).

For the 20 largest variants nationally (ranked by total sequence count over the
whole timeframe), tabulate their country-wide proportion within each ISO week,
calendar month, and pandemic phase. The same 20 variants are used as columns in
all three tables; an 'Other' column collects the remaining lineages and a
'total_sequences' column gives the per-period denominator.

Output (Markdown + CSV) in dataset_analysis/variant_proportions/:
  variant_proportions_weekly.{md,csv}
  variant_proportions_monthly.{md,csv}
  variant_proportions_phase.{md,csv}
"""

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    COUNTRY_AGGREGATED_VARIANT_DATA_FILENAME,
    GRAPH_END_DATE,
    GRAPH_START_DATE,
    PHASES_CSV_PATH,
    IMAGES_BASE_PATH,
    VARIANT_AGGREGATED_DIR,
)
from visualisations_and_calculations.common.phases import load_main_phases

IMAGES_PATH = IMAGES_BASE_PATH / "dataset_analysis" / "variant_proportions"
TOP_N = 20
OTHER_COL = "Other"
TOTAL_COL = "total_sequences"


def _iso_week_to_month(yw: str) -> str:
    """Map an ISO year-week string ('YYYY-WW') to 'YYYY-MM' via the Thursday rule."""
    y, w = yw.split("-")
    jan4 = date(int(y), 1, 4)
    start_of_w1 = jan4 - timedelta(days=jan4.isoweekday() - 1)
    thursday = start_of_w1 + timedelta(weeks=int(w) - 1, days=3)
    return thursday.strftime("%Y-%m")


def load_country_counts() -> pd.DataFrame:
    """Load country-wide per-week lineage counts, restricted to the graph window."""
    path = VARIANT_AGGREGATED_DIR / COUNTRY_AGGREGATED_VARIANT_DATA_FILENAME
    df = pd.read_csv(path, usecols=["lineage", "CALENDAR_YEAR_WEEK", "count"])
    df = df.rename(columns={"CALENDAR_YEAR_WEEK": "week"})
    df = df[(df["week"] >= GRAPH_START_DATE) & (df["week"] <= GRAPH_END_DATE)]
    return df.reset_index(drop=True)


def get_top20(df: pd.DataFrame) -> list[str]:
    """Return the 20 lineage names ranked by total country-wide count."""
    totals = df.groupby("lineage")["count"].sum().sort_values(ascending=False)
    return totals.head(TOP_N).index.tolist()


def load_phases() -> pd.DataFrame:
    """Major pandemic phases only (subphases like 6a/7b excluded)."""
    return load_main_phases(PHASES_CSV_PATH)


def assign_phase_labels(df: pd.DataFrame, phases: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Add a 'phase' column (ordered phase label) from week ranges; drop unmatched weeks."""
    df = df.copy()
    df["phase"] = pd.NA
    order = []
    for _, row in phases.iterrows():
        label = f"P{row['phase']}: {row['description']}"
        order.append(label)
        mask = (df["week"] >= row["start_date"]) & (df["week"] <= row["end_date"])
        df.loc[mask, "phase"] = label
    df = df[df["phase"].notna()]
    return df, order


def build_proportion_table(
    df: pd.DataFrame,
    period_col: str,
    top20: list[str],
    period_order: list[str] | None = None,
) -> pd.DataFrame:
    """Wide table: rows = periods, columns = top-20 variants (%) + Other + total.

    Each cell is the country-wide proportion (%) of that variant within the
    period. 'Other' aggregates all non-top-20 lineages; 'total_sequences' is the
    per-period sequence total used as the denominator.
    """
    pivot = (
        df.groupby([period_col, "lineage"])["count"].sum().unstack(fill_value=0)
    )
    total = pivot.sum(axis=1)

    out = pd.DataFrame(index=pivot.index)
    for variant in top20:
        out[variant] = pivot.get(variant, 0)
    out[OTHER_COL] = total - out[top20].sum(axis=1)

    pct = out.div(total, axis=0) * 100
    pct = pct.round(2)
    pct[TOTAL_COL] = total.astype(int)

    if period_order is not None:
        pct = pct.reindex(period_order)
    else:
        pct = pct.sort_index()

    pct.index.name = period_col
    return pct.reset_index()


def render_csv(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, index=False)


def render_markdown(table: pd.DataFrame, title: str, path: Path) -> None:
    cols = list(table.columns)
    lines = [f"# {title}", ""]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for _, row in table.iterrows():
        cells = [str(row[c]) for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n")


def write_table(table: pd.DataFrame, title: str, stem: str) -> None:
    render_csv(table, IMAGES_PATH / f"{stem}.csv")
    render_markdown(table, title, IMAGES_PATH / f"{stem}.md")
    print(f"  wrote {stem}.csv / {stem}.md ({len(table)} rows)")


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()

    IMAGES_PATH.mkdir(parents=True, exist_ok=True)

    df = load_country_counts()
    top20 = get_top20(df)
    print(f"Top {TOP_N} variants: {', '.join(top20)}")

    weekly = build_proportion_table(df, "week", top20)
    write_table(weekly, "Country-wide variant proportions per week (%)",
                "variant_proportions_weekly")

    df_month = df.copy()
    df_month["month"] = df_month["week"].apply(_iso_week_to_month)
    monthly = build_proportion_table(df_month, "month", top20)
    write_table(monthly, "Country-wide variant proportions per month (%)",
                "variant_proportions_monthly")

    phases = load_phases()
    df_phase, phase_order = assign_phase_labels(df, phases)
    phase_table = build_proportion_table(df_phase, "phase", top20, period_order=phase_order)
    write_table(phase_table, "Country-wide variant proportions per phase (%)",
                "variant_proportions_phase")


if __name__ == "__main__":
    main()
