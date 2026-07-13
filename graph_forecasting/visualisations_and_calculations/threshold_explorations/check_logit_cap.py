"""
Analyse the effect of the MAX_LOGIT_VALUE cap on the proportion_logit feature.

Production (`calculate_logit_proportion`) caps ONLY the upper bound at
+MAX_LOGIT_VALUE (= 6.0); the lower tail is left uncapped (bounded only by the
epsilon = 1e-6 floor on the proportion, i.e. logit ≳ −13.8). Capped rows
therefore have two causes:
  1. upper_cap_p1       – proportion == 1.0 → logit set directly to +6.0
                          (variant is fully dominant; no competitor has any count)
  2. upper_cap_overflow – proportion < 1.0 but logit(p) ≥ 6.0 (p ≳ 0.9975)
                          (variant is very dominant but not at 100%)

The uncapped logit is reconstructed from the stored `proportion` column.
"""
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    VARIANT_FEATURES_PATH,
    MAX_LOGIT_VALUE,
    LEVEL_FILES,
)

# Production caps the upper bound only; the lower tail is uncapped.
DEFAULT_CAP_LOWER = -np.inf
DEFAULT_CAP_UPPER = MAX_LOGIT_VALUE
EPSILON = 1e-6


def load_and_annotate(path: Path,
                      cap_lower: float = DEFAULT_CAP_LOWER,
                      cap_upper: float = DEFAULT_CAP_UPPER) -> pd.DataFrame:
    """Load feature file and classify each row by cap-cause under the given bounds.

    cap_lower / cap_upper are the hypothetical cap values to evaluate — they are
    applied to the *uncapped* logit (reconstructed from `proportion`), not to the
    already-clipped `proportion_logit` column stored in the file.
    """
    df = pd.read_csv(path, usecols=["proportion"])

    # Reconstruct uncapped logit from proportion
    p = df["proportion"].clip(lower=EPSILON)
    df["uncapped_logit"] = np.where(
        df["proportion"] >= 1.0,
        np.inf,
        np.log(p / (1.0 - p))
    )

    # Apply hypothetical cap to produce proportion_logit under these bounds
    df["proportion_logit"] = np.where(
        df["proportion"] >= 1.0,
        cap_upper,
        np.clip(df["uncapped_logit"], cap_lower, cap_upper)
    )

    # Classify cap cause
    df["cap_cause"] = np.where(
        (df["uncapped_logit"] > cap_lower) & (df["uncapped_logit"] < cap_upper),
        "not_capped",
        np.where(
            df["proportion"] >= 1.0,
            "upper_cap_p1",
            np.where(
                df["uncapped_logit"] >= cap_upper,
                "upper_cap_overflow",
                "lower_cap",
            )
        )
    )

    return df


def main():
    print(f"MAX_LOGIT_VALUE upper cap = +{MAX_LOGIT_VALUE}  (lower tail uncapped)\n")

    all_dfs = []
    print(
        f"{'Level':<10} {'Rows':>10} {'Capped':>10} {'%':>7}"
        f" {'Upper p=1':>11} {'(%)':>7}"
        f" {'Upper ovfl':>11} {'(%)':>7}"
        f" {'Lower cap':>11} {'(%)':>7}"
    )

    for level, fname in LEVEL_FILES.items():
        path = VARIANT_FEATURES_PATH / fname
        if not path.exists():
            print(f"{level:<10}  (file not found)")
            continue

        df = load_and_annotate(path)
        df["level"] = level
        all_dfs.append(df)

        n      = len(df)
        c      = (df["cap_cause"] != "not_capped").sum()
        up1    = (df["cap_cause"] == "upper_cap_p1").sum()
        upov   = (df["cap_cause"] == "upper_cap_overflow").sum()
        lo     = (df["cap_cause"] == "lower_cap").sum()

        print(
            f"{level:<10} {n:>10,} {c:>10,} {c/n*100:>6.2f}%"
            f" {up1:>11,} {up1/n*100:>6.2f}%"
            f" {upov:>11,} {upov/n*100:>6.2f}%"
            f" {lo:>11,} {lo/n*100:>6.2f}%"
        )

    df_all = pd.concat(all_dfs, ignore_index=True)
    n_all = len(df_all)
    c_all  = (df_all["cap_cause"] != "not_capped").sum()
    up1_all  = (df_all["cap_cause"] == "upper_cap_p1").sum()
    upov_all = (df_all["cap_cause"] == "upper_cap_overflow").sum()
    lo_all   = (df_all["cap_cause"] == "lower_cap").sum()

    print(
        f"{'TOTAL':<10} {n_all:>10,} {c_all:>10,} {c_all/n_all*100:>6.2f}%"
        f" {up1_all:>11,} {up1_all/n_all*100:>6.2f}%"
        f" {upov_all:>11,} {upov_all/n_all*100:>6.2f}%"
        f" {lo_all:>11,} {lo_all/n_all*100:>6.2f}%"
    )

    # Distribution
    lv = df_all["proportion_logit"]
    print("\n=== Distribution of proportion_logit values (all levels) ===")
    bins   = [-np.inf, -6, -4, -2, 0, 2, 4, 6.0-1e-9, 6.0001]
    labels = ["≤ −6", "(−6,−4]", "(−4,−2]", "(−2, 0]",
              "(0, 2]", "(2, 4]", "(4, 6)", "= +6 (cap)"]
    counts = pd.cut(lv, bins=bins, labels=labels, include_lowest=True).value_counts().sort_index()
    for label, count in zip(labels, counts):
        pct = count / n_all * 100
        bar = "#" * int(pct / 0.5)
        print(f"  {label:<16} {count:>10,}  ({pct:5.2f}%)  {bar}")

    print()
    print(f"  Min    : {lv.min():.4f}  |  Median: {lv.median():.4f}"
          f"  |  Mean: {lv.mean():.4f}  |  Max: {lv.max():.4f}")

    # Uncapped logit magnitude for capped rows
    upper_rows = df_all[df_all["cap_cause"].isin(["upper_cap_p1", "upper_cap_overflow"])]
    lower_rows = df_all[df_all["cap_cause"] == "lower_cap"]
    finite_upper = upper_rows[np.isfinite(upper_rows["uncapped_logit"])]["uncapped_logit"]
    finite_lower = lower_rows["uncapped_logit"]

    print(f"\n=== Uncapped logit for lower-capped rows (n={len(finite_lower):,}) ===")
    if len(finite_lower) > 0:
        print(f"  Min: {finite_lower.min():.2f}  |  Median: {finite_lower.median():.2f}"
              f"  |  Mean: {finite_lower.mean():.2f}  |  10th pct.: {finite_lower.quantile(0.1):.2f}")

    print(f"\n=== Uncapped logit for upper-capped overflow rows (p<1, n={len(finite_upper):,}) ===")
    if len(finite_upper) > 0:
        print(f"  Min: {finite_upper.min():.2f}  |  Median: {finite_upper.median():.2f}"
              f"  |  Mean: {finite_upper.mean():.2f}  |  90th pct.: {finite_upper.quantile(0.9):.2f}"
              f"  |  Max: {finite_upper.max():.2f}")


if __name__ == "__main__":
    main()
