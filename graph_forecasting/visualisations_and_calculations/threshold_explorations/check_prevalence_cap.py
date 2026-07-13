"""
Analyse the effect of the PREVALENCE_CONSTANT=10.0 cap on the prevalence feature.

For each capped row (prevalence == 10) we distinguish two causes:
  1. Single-variant: only one variant with moving_count > 0 in that (region, date)
     → prevalence was set to cap directly (no competitor exists)
  2. Ratio overflow: multiple variants present but moving_count / second_max >= cap
     → prevalence was clipped by np.minimum(..., cap)

For ratio-overflow rows the uncapped ratio is reconstructed from the full per-level
data (second_max computed on-the-fly from all rows of the same region-date).
"""
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    VARIANT_FEATURES_PATH,
    PREVALENCE_CONSTANT,
    LEVEL_FILES,
)

CAP = PREVALENCE_CONSTANT


def load_and_annotate(path: Path) -> pd.DataFrame:
    """Load feature file and add cap-cause columns.

    Mirrors the production logic in calculate_prevalence() exactly:
      - mask_single_variant = nunique(moving_count) per (region, date) == 1
        This fires both when only one variant exists AND when all variants
        share the same moving_count (ties). In both cases prevalence is set
        directly to PREVALENCE_CONSTANT without computing a ratio.
      - ratio_overflow = all other capped rows; the actual uncapped ratio
        (moving_count / second_max) was >= PREVALENCE_CONSTANT.
    """
    df = pd.read_csv(path, usecols=["region", "date", "moving_count", "prevalence"])

    # Replicate production mask_single_variant: nunique per (region, date) == 1
    nunique_map = (
        df.groupby(["region", "date"])["moving_count"]
        .nunique()
        .rename("nunique_count")
        .reset_index()
    )
    df = df.merge(nunique_map, on=["region", "date"], how="left")
    df["prod_single_variant"] = df["nunique_count"] == 1

    # Per (region, date): max and second-largest moving_count
    max_map = (
        df.groupby(["region", "date"])["moving_count"]
        .max()
        .rename("max_count")
        .reset_index()
    )
    df = df.merge(max_map, on=["region", "date"], how="left")

    def second_max(s):
        top2 = s.nlargest(2).values
        return top2[1] if len(top2) >= 2 else np.nan

    second_max_map = (
        df.groupby(["region", "date"])["moving_count"]
        .apply(second_max)
        .rename("second_max")
        .reset_index()
    )
    df = df.merge(second_max_map, on=["region", "date"], how="left")

    # Uncapped ratio (mirrors production):
    #   dominant variant  → moving_count / second_max
    #   minority variant  → moving_count / max_count  (always <= 1, never capped)
    df["is_dominant"] = df["moving_count"] == df["max_count"]
    df["uncapped_ratio"] = np.where(
        df["is_dominant"],
        df["moving_count"] / df["second_max"].replace(0, np.nan),
        df["moving_count"] / df["max_count"].replace(0, np.nan),
    )

    # Cap cause — uses production single-variant definition (nunique == 1)
    df["cap_cause"] = np.where(
        df["prevalence"] != CAP,
        "not_capped",
        np.where(df["prod_single_variant"], "single_variant", "ratio_overflow"),
    )

    return df


def print_distribution(prev: pd.Series, indent: int = 2) -> None:
    pad = " " * indent
    bins   = [0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 9.9999, 10.0001]
    labels = ["(0, 0.5]", "(0.5, 1]", "(1, 2]", "(2, 3]",
              "(3, 5]", "(5, 7]", "(7, <10)", "= 10 (capped)"]
    counts = pd.cut(prev, bins=bins, labels=labels,
                    include_lowest=True).value_counts().sort_index()
    for label, count in zip(labels, counts):
        pct = count / len(prev) * 100
        bar = "#" * int(pct / 0.5)
        print(f"{pad}{label:<20} {count:>10,}  ({pct:5.2f}%)  {bar}")


def main():
    print(f"PREVALENCE_CONSTANT (cap) = {CAP}\n")

    # Per-level summary
    col_w = 10
    print(
        f"{'Level':<{col_w}} {'Rows':>10} {'Capped':>10} {'%':>7}"
        f" {'Single-var':>12} {'(%)':>7} {'Ratio≥10':>10} {'(%)':>7}"
    )

    all_dfs = []
    for level, fname in LEVEL_FILES.items():
        path = VARIANT_FEATURES_PATH / fname
        if not path.exists():
            print(f"{level:<{col_w}}  (file not found)")
            continue

        df = load_and_annotate(path)
        all_dfs.append(df)

        n        = len(df)
        capped   = (df["cap_cause"] != "not_capped").sum()
        sv       = (df["cap_cause"] == "single_variant").sum()
        ro       = (df["cap_cause"] == "ratio_overflow").sum()
        print(
            f"{level:<{col_w}} {n:>10,} {capped:>10,} {capped/n*100:>6.2f}%"
            f" {sv:>12,} {sv/n*100:>6.2f}%"
            f" {ro:>10,} {ro/n*100:>6.2f}%"
        )

    df_all = pd.concat(all_dfs, ignore_index=True)
    n_all = len(df_all)
    c_all = (df_all["cap_cause"] != "not_capped").sum()
    sv_all = (df_all["cap_cause"] == "single_variant").sum()
    ro_all = (df_all["cap_cause"] == "ratio_overflow").sum()
    print(
        f"{'TOTAL':<{col_w}} {n_all:>10,} {c_all:>10,} {c_all/n_all*100:>6.2f}%"
        f" {sv_all:>12,} {sv_all/n_all*100:>6.2f}%"
        f" {ro_all:>10,} {ro_all/n_all*100:>6.2f}%"
    )

    # Full distribution
    print("\n=== Distribution of prevalence values (all levels) ===")
    print_distribution(df_all["prevalence"])

    print()
    p = df_all["prevalence"]
    print(f"  Min    : {p.min():.4f}  |  Median: {p.median():.4f}"
          f"  |  Mean: {p.mean():.4f}  |  Max: {p.max():.4f}")
    print()
    print(f"  < 1  (minority)          : {(p < 1).sum():>10,}  ({(p < 1).mean()*100:.2f}%)")
    print(f"  = 1  (tied dominant)     : {(p == 1).sum():>10,}  ({(p == 1).mean()*100:.2f}%)")
    print(f"  (1, 10)  (dominant, ok)  : {((p > 1) & (p < CAP)).sum():>10,}  ({((p > 1) & (p < CAP)).mean()*100:.2f}%)")
    print(f"  = 10 single-variant cap  : {sv_all:>10,}  ({sv_all/n_all*100:.2f}%)")
    print(f"  = 10 ratio-overflow cap  : {ro_all:>10,}  ({ro_all/n_all*100:.2f}%)")

    # Uncapped ratio distribution for ratio-overflow rows
    ro_rows = df_all[df_all["cap_cause"] == "ratio_overflow"]["uncapped_ratio"].dropna()
    print(f"\n=== Uncapped ratio for ratio-overflow rows (n={len(ro_rows):,}) ===")
    bins_r  = [10, 15, 20, 30, 50, 100, 500, float("inf")]
    labels_r = ["(10,15]", "(15,20]", "(20,30]", "(30,50]",
                "(50,100]", "(100,500]", ">500"]
    counts_r = pd.cut(ro_rows, bins=bins_r, labels=labels_r).value_counts().sort_index()
    for lbl, cnt in zip(labels_r, counts_r):
        pct = cnt / len(ro_rows) * 100
        bar = "#" * int(pct / 2)
        print(f"  {lbl:<12} {cnt:>8,}  ({pct:5.2f}%)  {bar}")
    print()
    print(f"  Min    : {ro_rows.min():.1f}")
    print(f"  Median : {ro_rows.median():.1f}")
    print(f"  Mean   : {ro_rows.mean():.1f}")
    print(f"  90th p : {ro_rows.quantile(0.9):.1f}")
    print(f"  Max    : {ro_rows.max():.1f}")


if __name__ == "__main__":
    main()
