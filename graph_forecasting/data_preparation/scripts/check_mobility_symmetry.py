"""
Check whether the mobility edge list is symmetric, i.e. for every edge
(start → end, weight) on a given day there is a matching reverse edge
(end → start, weight).

Three levels of symmetry are reported:
  1. Structural symmetry  – does every (day, start, end) have a reverse?
  2. Weight symmetry      – do forward and reverse edges share the same weight?
  3. Per-day summary      – fraction of days that are fully symmetric.
"""

import polars as pl
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from config import MOBILITY_EDGE_LIST_PATH


def check_symmetry(path: Path) -> None:
    print(f"Loading data from {path} …")
    df = pl.read_csv(path, columns=["day_idx", "start", "end", "weight"])
    print(f"  {len(df):,} edges across {df['day_idx'].n_unique():,} days\n")

    # Build the reverse-edge table and join
    reverse = df.rename({"start": "end", "end": "start", "weight": "weight_rev"})
    joined = df.join(reverse, on=["day_idx", "start", "end"], how="left")

    # --- Structural symmetry ---
    missing_reverse = joined.filter(pl.col("weight_rev").is_null())
    n_missing = len(missing_reverse)
    print("=== Structural symmetry ===")
    if n_missing == 0:
        print("  SYMMETRIC: every edge has a corresponding reverse edge.\n")
    else:
        frac = n_missing / len(df)
        print(f"  NOT symmetric: {n_missing:,} / {len(df):,} edges ({frac:.2%}) "
              f"have no reverse edge.\n")
        print("  Sample of asymmetric edges:")
        print(missing_reverse.head(10))
        print()

    # --- Weight symmetry (only for edges that do have a reverse) ---
    has_reverse = joined.filter(pl.col("weight_rev").is_not_null())
    if len(has_reverse) > 0:
        weight_mismatch = has_reverse.filter(
            (pl.col("weight") - pl.col("weight_rev")).abs() > 1e-9
        )
        print("=== Weight symmetry (among edges that have a reverse) ===")
        if len(weight_mismatch) == 0:
            print("  SYMMETRIC: all matched edge pairs share the same weight.\n")
        else:
            frac_w = len(weight_mismatch) / len(has_reverse)
            print(f"  NOT weight-symmetric: {len(weight_mismatch):,} / {len(has_reverse):,} "
                  f"matched pairs ({frac_w:.2%}) differ in weight.\n")
            print("  Sample of weight-mismatched pairs:")
            print(weight_mismatch.head(10))
            print()

    # --- Per-day summary ---
    print("=== Per-day symmetry summary ===")
    day_stats = (
        joined
        .group_by("day_idx")
        .agg(
            pl.len().alias("total_edges"),
            pl.col("weight_rev").is_null().sum().alias("missing_reverse"),
        )
        .with_columns(
            (pl.col("missing_reverse") == 0).alias("fully_symmetric")
        )
        .sort("day_idx")
    )

    n_days = len(day_stats)
    n_sym_days = day_stats["fully_symmetric"].sum()
    print(f"  {n_sym_days:,} / {n_days:,} days are fully structurally symmetric "
          f"({n_sym_days / n_days:.2%}).")

    if n_sym_days < n_days:
        print("\n  Days with most missing reverses:")
        print(
            day_stats
            .filter(~pl.col("fully_symmetric"))
            .sort("missing_reverse", descending=True)
            .head(10)
        )


if __name__ == "__main__":
    path = Path(MOBILITY_EDGE_LIST_PATH)
    if not path.exists():
        print(f"File not found: {path}")
        sys.exit(1)
    check_symmetry(path)
