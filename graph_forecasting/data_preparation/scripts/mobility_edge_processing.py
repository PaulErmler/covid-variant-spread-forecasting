import polars as pl
import numpy as np
import sys
from pathlib import Path
import os

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from config import (
    MOBILITY_EDGE_LIST_PATH,
    MOBILITY_FILTERED_OUTPUT_PATH,
    MOBILITY_WEIGHT_THRESHOLD,
    ARTIFACTS_PATH
)


def filter_mobility_edges_by_weight(
    df: pl.DataFrame, weight_threshold: float = 0.7, seed: int = 42
) -> pl.DataFrame:
    """
    Per-snapshot filter (one `day_idx` group = one weekly Sunday): keep the heaviest
    edges whose cumulative weight_7d_sum covers at least `weight_threshold` of that
    snapshot's total, removing the lightest edges that together make up the bottom
    (1 - weight_threshold) fraction.

    Edges at the boundary weight tier (ties) are resolved randomly (seeded),
    so the choice of which tied edge is dropped is reproducible but unbiased.

    Guarantees: sum(kept edges) / snapshot_total >= weight_threshold for every Sunday.
    """
    if "weight_7d_sum" not in df.columns:
        raise KeyError("Column 'weight_7d_sum' is required for filtering. Ensure rolling sums are computed first.")

    # Add a random tiebreaker so that edges with identical weight_7d_sum on the
    # same day are ordered randomly — this is the "random removal at the boundary"
    rng = np.random.default_rng(seed)
    df_with_rand = df.with_columns(
        pl.Series("_rand_tiebreak", rng.random(len(df)))
    )

    # Sort descending by weight; ties are broken by the random column
    df_sorted = df_with_rand.sort(
        ["day_idx", "weight_7d_sum", "_rand_tiebreak"],
        descending=[False, True, True]
    )

    df_with_stats = df_sorted.with_columns([
        pl.col("weight_7d_sum").sum().over("day_idx").alias("daily_total"),
        pl.col("weight_7d_sum").cum_sum().over("day_idx").alias("daily_cumsum")
    ])

    # Keep an edge if the cumulative weight BEFORE this edge is still below the
    # threshold — meaning this edge is still needed to reach the threshold.
    # This guarantees sum(kept) / total >= threshold, with boundary ties broken
    # randomly via the shuffled order above.
    df_filtered = df_with_stats.filter(
        (pl.col("daily_cumsum") - pl.col("weight_7d_sum")) / pl.col("daily_total") < weight_threshold
    )

    # --- Per-day retention logging ---
    per_day_before = (
        df_with_stats
        .group_by("day_idx")
        .agg(pl.len().alias("edges_before"))
    )
    per_day_after = (
        df_filtered
        .group_by("day_idx")
        .agg(pl.len().alias("edges_after"))
    )
    per_day = (
        per_day_before
        .join(per_day_after, on="day_idx", how="left")
        .with_columns(pl.col("edges_after").fill_null(0))
        .with_columns(
            (pl.col("edges_after") / pl.col("edges_before") * 100).alias("pct_kept")
        )
    )

    total_before = per_day["edges_before"].sum()
    total_after  = per_day["edges_after"].sum()
    total_removed = total_before - total_after
    pct_kept    = total_after  / total_before * 100
    pct_removed = total_removed / total_before * 100

    avg_edges_before = per_day["edges_before"].mean()
    avg_edges_after  = per_day["edges_after"].mean()
    avg_pct_kept     = per_day["pct_kept"].mean()
    min_pct_kept     = per_day["pct_kept"].min()
    max_pct_kept     = per_day["pct_kept"].max()

    print(f"\n  --- Weight-threshold filter (threshold = {weight_threshold:.0%}) ---")
    print(f"  Edges before : {total_before:>12,}")
    print(f"  Edges after  : {total_after:>12,}  ({pct_kept:.1f}% kept)")
    print(f"  Edges removed: {total_removed:>12,}  ({pct_removed:.1f}% removed)")
    print(f"  Avg edges/day before : {avg_edges_before:>8,.1f}")
    print(f"  Avg edges/day after  : {avg_edges_after:>8,.1f}  (avg {avg_pct_kept:.1f}% kept per day)")
    print(f"  Per-day retention range: [{min_pct_kept:.1f}%, {max_pct_kept:.1f}%]")

    return df_filtered.select(df.columns)


def aggregate_weekly_sums(df: pl.DataFrame) -> pl.DataFrame:
    """
    Aggregate a daily mobility edge frame into weekly (Sunday) snapshots.

    Each daily row is mapped to the Sunday ending its ISO week (Mon-Sun); an
    edge's weights over that week are summed into `weight_7d_sum`, keyed to the
    Sunday (returned as `day_idx`). This is a true trailing-7-calendar-day sum
    with gap-filling: an edge active on ANY day of the week yields exactly one
    Sunday row, even if it had no row on the Sunday itself.

    Input must contain: day_idx (Date), start, end, weight.
    Returns columns: day_idx (Sunday Date), start, end, weight_7d_sum, year, week, year-week.
    """
    weekly = (
        df.with_columns(
            (pl.col("day_idx") + pl.duration(days=(7 - pl.col("day_idx").dt.weekday()))).alias("week_sunday")
        )
        .group_by(["start", "end", "week_sunday"])
        .agg(pl.col("weight").sum().alias("weight_7d_sum"))
        .rename({"week_sunday": "day_idx"})
    )
    weekly = weekly.with_columns([
        pl.col("day_idx").dt.year().alias("year"),
        pl.col("day_idx").dt.week().alias("week"),
    ]).with_columns(
        (pl.col("year").cast(pl.Utf8) + "-" + pl.col("week").cast(pl.Utf8).str.zfill(2)).alias("year-week")
    )
    return weekly


def process_mobility_edges():
    """
    Process mobility edge data into weekly (Sunday) snapshots:
    1. Load mobility edge list CSV
    2. Map each daily row to the Sunday ending its ISO week (Mon-Sun)
    3. Sum each edge's weight over its ISO week -> weight_7d_sum (gap-filled: an edge
       active on any day that week gets a Sunday entry, even if absent on Sunday)
    4. Per Sunday, keep the heaviest edges covering >=70% of that Sunday's total weight
    5. Save the Sundays-only filtered dataset
    """
    print(f"Loading mobility data from {MOBILITY_EDGE_LIST_PATH}...")
    
    if not os.path.exists(MOBILITY_EDGE_LIST_PATH):
        raise FileNotFoundError(f"Mobility input file not found: {MOBILITY_EDGE_LIST_PATH}")
    
    try:
        df = pl.read_csv(MOBILITY_EDGE_LIST_PATH, try_parse_dates=True)
    except Exception as e:
        print(f"Error loading CSV: {e}")
        raise

    required_columns = ['day_idx', 'start', 'end', 'weight', 'total_devices_today']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise KeyError(f"Missing required columns: {missing_columns}")
    
    print(f"Loaded {len(df):,} mobility edge records")
    
    # Ensure day_idx is Date type (if not parsed automatically)
    if df["day_idx"].dtype == pl.Utf8:
        df = df.with_columns(pl.col("day_idx").str.to_date())

    print("Aggregating to weekly (trailing 7 calendar days, Mon-Sun) sums per edge...")
    # 7-day sum with gap-filling, keyed to each ISO week's Sunday, so edges active
    # mid-week but absent on the Sunday still enter the weekly graph.
    weekly = aggregate_weekly_sums(df)

    # Per-Sunday filter: keep heaviest edges covering >=70% of that Sunday's total
    # weekly weight; ties broken randomly (seeded).
    print(f"Filtering edges by weekly weight threshold ({MOBILITY_WEIGHT_THRESHOLD})...")
    df_filtered = filter_mobility_edges_by_weight(weekly, weight_threshold=MOBILITY_WEIGHT_THRESHOLD)

    print(f"After filtering: {len(df_filtered):,} weekly edge records "
          f"({len(df_filtered)/len(weekly)*100:.1f}% of weekly candidates)")
    
    os.makedirs(ARTIFACTS_PATH, exist_ok=True)

    print(f"Saving filtered mobility data to {MOBILITY_FILTERED_OUTPUT_PATH}...")
    df_filtered.write_csv(MOBILITY_FILTERED_OUTPUT_PATH)
    print(f"Saved {len(df_filtered):,} filtered mobility edge records")
    
    return df_filtered


if __name__ == "__main__":
    process_mobility_edges()
