"""Small axis-styling helpers shared across figures."""

import matplotlib.dates as mdates

from visualisations_and_calculations.common.style import GRID_ALPHA


def style_grid(ax, axis: str = "y", *, alpha: float = GRID_ALPHA) -> None:
    """Apply the standard dashed thesis grid to *ax*."""
    ax.grid(axis=axis, linestyle="--", alpha=alpha)


def format_month_axis(ax, *, interval: int = 3, fmt: str = "%b %Y") -> None:
    """Format a date x-axis with a month locator and ``%b %Y`` labels."""
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=interval))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
