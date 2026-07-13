"""
Check whether LMRs (AMRs) or SPRs (RORs) group counties from more than one
German state into the same region.

Prints a human-readable report and optionally saves per-level CSV summaries
to the artifacts/plots directory.
"""

import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import (
    REGION_MAPPING_CSV_PATH,
    PLOTS_OUTPUT_PATH,
    COUNTY_CODE,
    COUNTY_NAME,
    AMR_CODE,
    AMR_NAME,
    ROR_CODE,
    ROR_NAME,
    STATE_CODE,
    STATE_NAME,
)


def check_cross_state_regions(
    df: pd.DataFrame,
    region_code_col: str,
    region_name_col: str,
    level_name: str,
) -> pd.DataFrame:
    """
    Find regions that group counties from more than one state.

    Args:
        df: region_mapping DataFrame with at least region_code_col,
            region_name_col, STATE_CODE, STATE_NAME, COUNTY_CODE, COUNTY_NAME.
        region_code_col: Column identifying the region (AMR_CODE or ROR_CODE).
        region_name_col: Column with the region's human-readable name.
        level_name: Label used in console output (e.g. "LMR / AMR").

    Returns:
        DataFrame of cross-state regions with columns:
            region_code, region_name, num_states, state_codes, state_names,
            county_codes, county_names.
        Empty DataFrame if no conflicts exist.
    """
    rows = []

    for region_code, group in df.groupby(region_code_col):
        unique_states = group[STATE_CODE].dropna().unique()
        if len(unique_states) <= 1:
            continue

        region_name = group[region_name_col].iloc[0]
        state_names = sorted(group[STATE_NAME].dropna().unique().tolist())

        # Sort counties by code so that codes and names stay paired
        county_rows = (
            group[[COUNTY_CODE, COUNTY_NAME]]
            .dropna(subset=[COUNTY_CODE])
            .drop_duplicates(subset=[COUNTY_CODE])
            .sort_values(COUNTY_CODE)
        )
        county_codes = county_rows[COUNTY_CODE].astype(int).tolist()
        county_names = county_rows[COUNTY_NAME].tolist()

        rows.append({
            "region_code": region_code,
            "region_name": region_name,
            "num_states": len(unique_states),
            "state_codes": " | ".join(str(s) for s in sorted(unique_states.tolist())),
            "state_names": " | ".join(state_names),
            "county_codes": " | ".join(str(c) for c in county_codes),
            "county_names": " | ".join(county_names),
        })

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values("num_states", ascending=False).reset_index(drop=True)
    return result


def _print_level_report(
    df: pd.DataFrame,
    conflicts: pd.DataFrame,
    region_code_col: str,
    level_name: str,
) -> None:
    """Print a human-readable summary for one region level."""
    total = df[region_code_col].nunique()
    n_cross = len(conflicts)
    pct = 100 * n_cross / total if total > 0 else 0.0

    print(f"  {level_name}")
    print(f"  Total regions : {total}")
    print(f"  Cross-state   : {n_cross}  ({pct:.1f} %)")

    if conflicts.empty:
        print("  No cross-state groupings found.")
        return

    print()
    for _, row in conflicts.iterrows():
        print(f"  [{row['region_code']}] {row['region_name']}")
        state_names_fmt = ", ".join(s.strip() for s in str(row['state_names']).split(" | "))
        print(f"    States ({row['num_states']}): {state_names_fmt}")
        codes = [c.strip() for c in str(row['county_codes']).split(" | ")]
        names = [n.strip() for n in str(row['county_names']).split(" | ")]
        formatted = ", ".join(f"{n} ({c})" for n, c in zip(names, codes))
        print(f"    Counties      : {formatted}")
        print()


def run_check(save_csv: bool = True) -> dict:
    """
    Load region_mapping.csv and report cross-state LMR/AMR and SPR/ROR groupings.

    Args:
        save_csv: If True, save per-level conflict tables as CSV files under
                  PLOTS_OUTPUT_PATH.

    Returns:
        Dict with keys "amr" and "ror" mapping to their conflict DataFrames.
    """
    print(f"Loading region mapping from:\n  {REGION_MAPPING_CSV_PATH}")
    df = pd.read_csv(REGION_MAPPING_CSV_PATH)

    # Normalise dtypes — codes may be stored as floats in CSV
    for col in [COUNTY_CODE, AMR_CODE, ROR_CODE, STATE_CODE]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    amr_conflicts = check_cross_state_regions(df, AMR_CODE, AMR_NAME, "LMR / AMR (Arbeitsmarktregion)")
    ror_conflicts = check_cross_state_regions(df, ROR_CODE, ROR_NAME, "SPR / ROR (Raumordnungsregion)")

    _print_level_report(df, amr_conflicts, AMR_CODE, "LMR / AMR (Arbeitsmarktregion)")
    _print_level_report(df, ror_conflicts, ROR_CODE, "SPR / ROR (Raumordnungsregion)")

    print("  SUMMARY")
    print(f"  LMRs/AMRs with counties from multiple states : {len(amr_conflicts)}")
    print(f"  SPRs/RORs with counties from multiple states : {len(ror_conflicts)}")

    if save_csv:
        PLOTS_OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
        if not amr_conflicts.empty:
            amr_path = PLOTS_OUTPUT_PATH / "cross_state_lmr_amr_conflicts.csv"
            amr_conflicts.to_csv(amr_path, index=False)
            print(f"  Saved LMR/AMR conflicts to: {amr_path}")
        if not ror_conflicts.empty:
            ror_path = PLOTS_OUTPUT_PATH / "cross_state_spr_ror_conflicts.csv"
            ror_conflicts.to_csv(ror_path, index=False)
            print(f"  Saved SPR/ROR conflicts to: {ror_path}")

    return {"amr": amr_conflicts, "ror": ror_conflicts}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Check whether LMRs (AMRs) or SPRs (RORs) span multiple German states."
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Skip saving conflict tables as CSV files.",
    )
    args = parser.parse_args()

    run_check(save_csv=not args.no_csv)
