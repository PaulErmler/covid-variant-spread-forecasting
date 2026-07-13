"""
Date utilities for graph building.

This module contains functions for handling date conversions and ranges
used in graph building, particularly for converting YYYY-WW format dates
to actual dates and generating date ranges.
"""

from datetime import datetime, timedelta
from typing import List
import pandas as pd


def year_week_to_sunday(year_week: str) -> datetime:
    """
    Convert a year-week string (YYYY-WW) to the Sunday of that week.
    
    Uses ISO week date system where week 1 is the first week with at least 4 days
    in the new year, and weeks start on Monday.
    
    Args:
        year_week: Date string in YYYY-WW format (e.g., "2021-01", "2022-30").
    
    Returns:
        datetime representing the Sunday of that ISO week.
    
    Raises:
        ValueError: If the year_week format is invalid.
    
    Example:
        >>> year_week_to_sunday("2022-01")
        datetime(2022, 1, 9, 0, 0)  # Sunday of week 1, 2022
    """
    parts = year_week.split("-")
    if len(parts) != 2:
        raise ValueError(f"Invalid year-week format: {year_week}. Expected YYYY-WW")
    
    year = int(parts[0])
    week = int(parts[1])
    
    # ISO week: Week 1 is the week containing January 4th
    # Get Monday of the given ISO week using strptime with %G-%V-%u format
    # %G = ISO year, %V = ISO week, %u = ISO weekday (1=Monday, 7=Sunday)
    monday_str = f"{year}-{week:02d}-1"
    monday = datetime.strptime(monday_str, "%G-%V-%u")
    
    # Sunday is 6 days after Monday
    sunday = monday + timedelta(days=6)
    
    return sunday


def generate_weekly_date_range(start_week: str, end_week: str) -> List[str]:
    """
    Generate a list of Sunday dates (YYYY-MM-DD format) for all weeks
    in the given range (inclusive).
    
    Args:
        start_week: Start date in YYYY-WW format (e.g., "2021-01").
        end_week: End date in YYYY-WW format (e.g., "2023-12").
    
    Returns:
        List of date strings in YYYY-MM-DD format, one for each Sunday
        in the range.
    
    Example:
        >>> generate_weekly_date_range("2022-01", "2022-03")
        ['2022-01-09', '2022-01-16', '2022-01-23']
    """
    start_sunday = year_week_to_sunday(start_week)
    end_sunday = year_week_to_sunday(end_week)
    
    dates = []
    current_sunday = start_sunday
    
    while current_sunday <= end_sunday:
        dates.append(current_sunday.strftime("%Y-%m-%d"))
        current_sunday += timedelta(days=7)
    
    return dates


def is_holdout(date: str, holdout_week: str) -> bool:
    """
    Check if a date is in the holdout period (on or after the holdout week).
    
    Args:
        date: Date string in YYYY-MM-DD format.
        holdout_week: Holdout threshold in YYYY-WW format.
    
    Returns:
        True if the date is on or after the Sunday of the holdout week,
        False otherwise.
    
    Example:
        >>> is_holdout("2022-07-24", "2022-30")  # Week 30 Sunday is 2022-07-31
        False
        >>> is_holdout("2022-07-31", "2022-30")
        True
        >>> is_holdout("2022-08-01", "2022-30")
        True
    """
    date_dt = pd.to_datetime(date)
    holdout_sunday = year_week_to_sunday(holdout_week)
    
    return date_dt >= holdout_sunday


