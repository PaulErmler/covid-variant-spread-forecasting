"""
Shared utilities for feature builders.

This module contains common functionality used by RegionFeatureBuilder and
VariantFeatureBuilder, including column classification and date handling.
"""

import pandas as pd
import re
from typing import List, Tuple, Set


def get_target_sunday(date: str) -> pd.Timestamp:
    """
    Get the target Sunday for a given date.
    
    Variant features are weekly and always come in on Sundays. This function
    returns the appropriate Sunday to query:
    - If the given date is Sunday, return that date
    - If the given date is Monday-Saturday, return the previous Sunday
    
    Args:
        date: Date string in YYYY-MM-DD format.
    
    Returns:
        pd.Timestamp representing the target Sunday.
    """
    date_dt = pd.to_datetime(date)
    weekday = date_dt.weekday()  # 0=Monday, 6=Sunday
    
    if weekday == 6:
        return date_dt
    else:
        days_back = weekday + 1  # Monday (0) -> 1 day back, Saturday (5) -> 6 days back
        return date_dt - pd.Timedelta(days=days_back)


def classify_columns(
    columns: List[str],
    metadata_columns: Set[str],
    df: pd.DataFrame = None,
    unlagged_feature_columns: Set[str] = None
) -> Tuple[List[str], List[str], List[str]]:
    """
    Classify DataFrame columns into features, metadata, and targets.
    
    Classification rules:
    - Targets: columns ending in _plus_x where x is any number
    - Features: columns in unlagged_feature_columns (if provided) OR other numeric columns
    - Metadata: columns in metadata_columns set OR non-numeric columns
    
    Args:
        columns: List of column names to classify.
        metadata_columns: Set of column names that are considered metadata.
        df: Optional DataFrame to check column dtypes for numeric detection.
            If None, only uses metadata_columns for classification.
        unlagged_feature_columns: Optional set of column names that should be treated
            as features even though they are not lagged (e.g., max_*, time_since_max_*).
    
    Returns:
        Tuple of (feature_columns, metadata_columns, target_columns).
    """
    targets = []
    metadata = []
    features = []
    
    if unlagged_feature_columns is None:
        unlagged_feature_columns = set()
    
    # Regex pattern for target columns: ends with _plus_<number>
    target_pattern = re.compile(r'.*_plus_\d+$')
    
    for col in columns:
        if target_pattern.match(col):
            targets.append(col)
        # Unlagged feature columns are features, not metadata
        elif col in unlagged_feature_columns:
            features.append(col)
        elif col in metadata_columns:
            metadata.append(col)
        elif df is not None and not pd.api.types.is_numeric_dtype(df[col]):
            metadata.append(col)
        else:
            features.append(col)
    
    return features, metadata, targets


def is_numeric_column(df: pd.DataFrame, col: str) -> bool:
    """
    Check if a column in a DataFrame is numeric.
    
    Args:
        df: DataFrame containing the column.
        col: Column name to check.
    
    Returns:
        True if the column is numeric, False otherwise.
    """
    return pd.api.types.is_numeric_dtype(df[col])


def get_historical_dates(date: str, num_steps: int, step_days: int = 1) -> List[str]:
    """
    Get a list of historical dates going back from the given date.
    
    Returns dates in chronological order (oldest first, most recent last).
    The most recent date is one step before the given date.
    
    Args:
        date: Reference date string in YYYY-MM-DD format.
        num_steps: Number of historical time steps to return.
        step_days: Number of days per step (1 for daily, 7 for weekly).
    
    Returns:
        List of date strings in YYYY-MM-DD format, oldest first.
    
    Example:
        >>> get_historical_dates("2022-01-16", num_steps=3, step_days=7)
        ['2021-12-26', '2022-01-02', '2022-01-09']  # 3, 2, 1 weeks before
    """
    date_dt = pd.to_datetime(date)
    dates = []

    # Oldest to newest
    for i in range(num_steps, 0, -1):
        hist_date = date_dt - pd.Timedelta(days=i * step_days)
        dates.append(hist_date.strftime("%Y-%m-%d"))
    
    return dates


def get_future_dates(date: str, horizons: List[int], step_days: int = 1) -> List[str]:
    """
    Get a list of future dates based on prediction horizons.
    
    Args:
        date: Reference date string in YYYY-MM-DD format.
        horizons: List of time steps ahead (e.g., [7, 14, 21] for 1, 2, 3 weeks).
                  For daily graphs, these are days; for weekly graphs, multiply by 7.
        step_days: Number of days per horizon unit (1 for daily horizons, 7 for weekly).
    
    Returns:
        List of date strings in YYYY-MM-DD format, in order of horizons.
    
    Example:
        >>> get_future_dates("2022-01-16", horizons=[1, 2, 3], step_days=7)
        ['2022-01-23', '2022-01-30', '2022-02-06']  # 1, 2, 3 weeks ahead
    """
    date_dt = pd.to_datetime(date)
    dates = []
    
    for horizon in horizons:
        future_date = date_dt + pd.Timedelta(days=horizon * step_days)
        dates.append(future_date.strftime("%Y-%m-%d"))
    
    return dates


