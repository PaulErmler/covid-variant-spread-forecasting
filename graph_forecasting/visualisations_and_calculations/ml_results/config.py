"""Output paths and per-metric/per-model defaults for ml_results plots."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# config.py at the repo root holds IMAGES_BASE_PATH.
PROJECT_ROOT = Path(__file__).parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from config import IMAGES_BASE_PATH  # noqa: E402

# Output subdir under the thesis images base. Override with ML_RESULTS_DIR to
# keep an alternate run's plots separate (e.g. "ml_results_residual").
IMAGES_PATH = IMAGES_BASE_PATH / os.environ.get("ML_RESULTS_DIR", "ml_results")
CASE_IMAGES_PATH = IMAGES_PATH / "case_prediction"
# Ensemble runs (--ensembles) write the full comparison (models + ensembles) here,
# kept entirely separate from the plain per-model case_prediction/ outputs.
CASE_ENSEMBLE_IMAGES_PATH = IMAGES_PATH / "case_prediction_ensembles"
VARIANT_IMAGES_PATH = IMAGES_PATH / "variant_prediction"


def case_images_path(mode: str, ensembles: bool = False) -> Path:
    """Case-prediction output root for one run-aggregation mode (avg/best_val).

    Keeps the two modes' plots/tables side by side instead of overwriting. With
    `ensembles` the output is redirected to a separate `case_prediction_ensembles/`
    tree so the ensemble-augmented suite never clobbers the per-model one.
    """
    root = CASE_ENSEMBLE_IMAGES_PATH if ensembles else CASE_IMAGES_PATH
    return root / mode

# Per-metric log-y defaults. CLI / kwargs override.
METRIC_LOGY_DEFAULTS: dict[str, bool] = {
    "mae": False,
    "mse": True,
    "male": False,
}

METRIC_LABELS: dict[str, str] = {
    "mae": "MAE  (cases / 100k)",
    "mse": "MSE  (cases / 100k)²",
    "male": "MALE",
}

# Used by run_all to know which case-prediction analyses to walk.
CASE_HORIZONS: tuple[int, ...] = (0, 1, 2, 3)

# Variant (region<->variant link) prediction. One analysis dir bundles every
# horizon; horizon index H predicts H+1 weeks ahead. Override with
# ML_VARIANT_ANALYSIS to point the variant plots at an alternate study dir
# (e.g. "variant_prediction_all_features" / "..._no_filter").
VARIANT_ANALYSIS: str = os.environ.get("ML_VARIANT_ANALYSIS", "variant_prediction")
VARIANT_HORIZONS: tuple[int, ...] = (0, 1, 2, 3)

# Size of the "top variants" subset for the focused table/map variants.
TOP_VARIANTS_N: int = 30

# Top-X variant scopes shown side-by-side in the summary tables. "Top X" is
# defined *per prediction date* as the X variants with the most existing edges in
# the graph at that source date (not the overall largest variants). The phase
# maps use the largest of these as their focused view.
TOP_VARIANT_NS: tuple[int, ...] = (3, 15, 30)

# Within-phase top-X scopes for the summary tables: the X largest variants by
# total sequence count *within each pandemic phase* (the headline lineages of
# that phase). Distinct from TOP_VARIANT_NS, which ranks by edges per date.
PHASE_TOP_NS: tuple[int, ...] = (3, 15, 30)
