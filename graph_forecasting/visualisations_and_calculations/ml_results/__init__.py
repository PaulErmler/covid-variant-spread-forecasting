"""Thesis-style ML-experiment plots and tables.

Sub-modules:

- :mod:`tables`              — overall errors by model × horizon
- :mod:`errors_over_time`    — per-metric over-time lines with phase/cases overlay
- :mod:`per_region_curves`   — per-horizon per-region lines with std-across-runs band
- :mod:`run_all`             — single entry point

All outputs land under :data:`visualisations_and_calculations.ml_results.config.IMAGES_PATH`.
"""

from .config import IMAGES_PATH

__all__ = ["IMAGES_PATH"]
