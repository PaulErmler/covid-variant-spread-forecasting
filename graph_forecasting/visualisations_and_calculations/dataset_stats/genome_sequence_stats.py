"""
Genome sequence dataset statistics.

Computes key counts from the raw sequence parquet file and writes them to
a plain-text report:

  1. Total genome sequences in the dataset
  2. Sequences with county-level metadata (EPI.REPORTING_COUNTY_CODE present)
  3. Sequences with state-level metadata (EPI.REPORTING_STATE present)
  4. Sequences that fall within the analysis timeframe (GRAPH_START_DATE – GRAPH_END_DATE)

Output: genome_sequence_stats.txt (in thesis calculations output folder)
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    RAW_SEQUENCE_DATA_PATH,
    GRAPH_START_DATE,
    GRAPH_END_DATE,
    CALENDAR_YEAR_WEEK_COL,
    EPI_REPORTING_STATE_COL,
    EPI_REPORTING_COUNTY_CODE_COL,
    CALCULATIONS_BASE_PATH,
)

CALCULATIONS_PATH = CALCULATIONS_BASE_PATH / "dataset_stats"

COLUMNS_NEEDED = [
    CALENDAR_YEAR_WEEK_COL,
    EPI_REPORTING_STATE_COL,
    EPI_REPORTING_COUNTY_CODE_COL,
]


def load_sequences() -> pd.DataFrame:
    """Load only the columns required for the statistics."""
    return pd.read_parquet(RAW_SEQUENCE_DATA_PATH, columns=COLUMNS_NEEDED)


def compute_stats(df: pd.DataFrame) -> dict:
    """Return an ordered dict of statistic name → value."""
    total = len(df)
    has_county = df[EPI_REPORTING_COUNTY_CODE_COL].notna().sum()
    has_state = df[EPI_REPORTING_STATE_COL].notna().sum()

    in_timeframe_mask = (
        (df[CALENDAR_YEAR_WEEK_COL] >= GRAPH_START_DATE)
        & (df[CALENDAR_YEAR_WEEK_COL] <= GRAPH_END_DATE)
    )
    in_timeframe = in_timeframe_mask.sum()
    in_timeframe_county = (in_timeframe_mask & df[EPI_REPORTING_COUNTY_CODE_COL].notna()).sum()
    in_timeframe_state = (in_timeframe_mask & df[EPI_REPORTING_STATE_COL].notna()).sum()

    week_range = f"{df[CALENDAR_YEAR_WEEK_COL].min()} – {df[CALENDAR_YEAR_WEEK_COL].max()}"

    return {
        "Total genome sequences": int(total),
        "  Dataset week range": week_range,
        "Sequences with county metadata": int(has_county),
        "  % of total": f"{has_county / total * 100:.1f}%",
        "Sequences with state metadata": int(has_state),
        "  % of total ": f"{has_state / total * 100:.1f}%",
        "Analysis timeframe": f"{GRAPH_START_DATE} – {GRAPH_END_DATE}",
        "Sequences within analysis timeframe": int(in_timeframe),
        "  % of total  ": f"{in_timeframe / total * 100:.1f}%",
        "  with county metadata": int(in_timeframe_county),
        "  with state metadata": int(in_timeframe_state),
    }


def format_report(stats: dict) -> str:
    """Build a human-readable text report."""
    lines = [
        "=" * 60,
        "  Genome Sequence Dataset Statistics",
        "=" * 60,
        "",
    ]
    key_width = max(len(k) for k in stats)
    for key, value in stats.items():
        if isinstance(value, int):
            lines.append(f"{key:<{key_width}}  {value:>12,}")
        else:
            lines.append(f"{key:<{key_width}}  {str(value):>12}")
    lines.append("")
    lines.append("=" * 60)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=CALCULATIONS_PATH / "genome_sequence_stats.txt",
        help="Path for the output text file",
    )
    parser.add_argument("--show", action="store_true", help="Print to stdout as well")
    args = parser.parse_args()

    print("Loading raw sequence data …")
    df = load_sequences()

    print("Computing statistics …")
    stats = compute_stats(df)
    report = format_report(stats)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report)
    print(f"Report written to {args.output}")

    if args.show:
        print()
        print(report)


if __name__ == "__main__":
    main()
