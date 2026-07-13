"""
Utility functions for COVID-19 phase attribution.

This module provides functions to load phase definitions from phases.csv
and determine the phase/subphase for any given date.
"""

import pandas as pd
from pathlib import Path
from typing import Tuple
import re


def load_phases(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # Convert phase to string to handle both numeric and string phases (e.g., "6a")
    df['phase'] = df['phase'].astype(str)
    
    return df


def _date_to_year_week(date_str: str) -> str:
    date_obj = pd.to_datetime(date_str)
    year = date_obj.isocalendar().year
    week = date_obj.isocalendar().week
    return f"{year}-{week:02d}"


def _is_in_week_range(target_week: str, start_week: str, end_week: str) -> bool:
    return start_week <= target_week <= end_week


def get_phase_for_date(date_str: str, phases_df: pd.DataFrame) -> Tuple[str, str]:
    """
    Determine the phase and subphase for a given date.
    
    The function checks subphases first (more specific) before checking main phases.
    For phases without subphases (3, 4, 5, 8), the subphase is returned as an empty string.
    
    Args:
        date_str: Date in YYYY-MM-DD format.
        phases_df: DataFrame from load_phases() containing phase definitions.
    
    Returns:
        Tuple of (phase, subphase) where:
        - phase: Main phase number or subphase identifier (e.g., "6", "7a")
        - subphase: Subphase identifier (e.g., "6a", "7b") or "" if none
        
        Returns ("", "") if date is outside all phase ranges.
    
    Examples:
        >>> get_phase_for_date("2021-08-15", phases_df)
        ("6", "6a")  # Phase 6, subphase 6a (Delta Summer)
        
        >>> get_phase_for_date("2022-06-05", phases_df)
        ("8", "")  # Phase 8, no subphase (Omicron BA.5)
        
        >>> get_phase_for_date("2020-01-01", phases_df)
        ("", "")  # Outside all phase ranges
    """
    target_week = _date_to_year_week(date_str)
    
    # Check subphases first (6a, 6b, 7a, 7b) as they are more specific
    subphases = phases_df[phases_df['phase'].str.contains('[a-z]', regex=True)]
    for _, row in subphases.iterrows():
        if _is_in_week_range(target_week, row['start_date'], row['end_date']):
            match = re.match(r'^(\d+)', row['phase'])
            phase_num = match.group(1) if match else ""
            subphase = row['phase']
            return (phase_num, subphase)
    
    # Check main phases (3, 4, 5, 6, 7, 8)
    main_phases = phases_df[~phases_df['phase'].str.contains('[a-z]', regex=True)]
    for _, row in main_phases.iterrows():
        if _is_in_week_range(target_week, row['start_date'], row['end_date']):
            phase = row['phase']
            return (phase, "")
    
    # Date is outside all defined phase ranges
    return ("", "")


if __name__ == "__main__":
    """
    Example usage demonstrating phase lookup functionality.
    """
    from pathlib import Path
    import sys

    project_root = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(project_root))
    from config import PHASES_CSV_PATH

    print("Loading phases from:", PHASES_CSV_PATH)
    phases_df = load_phases(PHASES_CSV_PATH)
    print(f"\nLoaded {len(phases_df)} phase definitions:")
    print(phases_df[['phase', 'description', 'start_date', 'end_date']])
    
    test_dates = [
        "2021-08-15",  # Should be phase 6, subphase 6a (Delta Summer)
        "2021-10-15",  # Should be phase 6, subphase 6b (Delta Autumn/Winter)
        "2022-01-16",  # Should be phase 7, subphase 7a (Omicron BA.1)
        "2022-03-15",  # Should be phase 7, subphase 7b (Omicron BA.2)
        "2022-06-05",  # Should be phase 8 (Omicron BA.5)
        "2020-01-01",  # Should be outside all phases
    ]
    
    print("Phase Attribution Examples:")
    for date in test_dates:
        phase, subphase = get_phase_for_date(date, phases_df)
        week = _date_to_year_week(date)
        subphase_str = f", subphase: {subphase}" if subphase else ""
        if phase:
            print(f"{date} ({week}) → phase: {phase}{subphase_str}")
        else:
            print(f"{date} ({week}) → outside all phases")


