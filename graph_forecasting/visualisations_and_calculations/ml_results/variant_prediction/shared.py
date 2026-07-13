"""Shared helpers for the variant-prediction visualisations.

The variant task is region<->variant *link* prediction (binary edge
classification), so metrics come from pooled confusion counts rather than the
regression errors used for case prediction. Phase shading, fine grids and the
top-of-plot phase labels are reused from the case-prediction ``shared`` module.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

# Phase 8 onwards is the holdout period (ISO 2022-W22 Monday). Prediction
# visualisations exclude targets at/after this boundary; only a single forecast
# week (2022-06-05) ever spills past it from pre-holdout test graphs.
HOLDOUT_START = pd.Timestamp(datetime.fromisocalendar(2022, 22, 1))

# Phase / cases helpers, re-used verbatim from the case-prediction module.
from ..shared import (  # noqa: F401
    MODEL_COLOURS as _CASE_MODEL_COLOURS,
    add_fine_date_grid,
    draw_phase_labels_top,
    draw_phase_spans,
    load_main_phases,
    load_weekly_cases,
    plot_cases_subplot,
)

# Model registry
# Display order: baseline first, then GNNs simplest -> most complex.
MODEL_KEYS: tuple[str, ...] = ("persistence", "variantgnn", "variantgnn_lstm")

# Experiment-dir prefix (horizon suffix stripped) -> model_key. `model_for_experiment`
# matches the longest prefix first, so `variant_link_variantgnn_lstm` is not shadowed
# by `variant_link_variantgnn`.
EXPERIMENT_PREFIX_TO_MODEL: dict[str, str] = {
    "variant_link_persistence": "persistence",
    "variant_link_variantgnn_lstm": "variantgnn_lstm",
    "variant_link_variantgnn": "variantgnn",
}

MODEL_DISPLAY: dict[str, str] = {
    "persistence": "Last",
    "variantgnn": "VariantGNN",
    "variantgnn_lstm": "VariantGNN-LSTM",
}

# Reuse the case-prediction scheme so the same model always has the same colour
# across every visualisation (variant = edge-filtered = orange, LSTM darker).
MODEL_COLOURS: dict[str, object] = {
    k: _CASE_MODEL_COLOURS[k]
    for k in ("persistence", "variantgnn", "variantgnn_lstm")
}

BASELINE = "persistence"
GNN_MODELS: list[str] = [m for m in MODEL_KEYS if m != BASELINE]


def model_for_experiment(experiment: str) -> str | None:
    """Map a variant experiment dir name to a model_key (None if unrelated).

    Longest prefix wins so `variant_link_persistence` is not shadowed by
    `variant_link`. The unfiltered-graph ablations carry a `_no_filter` tag
    before the horizon (e.g. `variant_link_variantgnn_no_filter_h0`); it marks the
    graph dataset, not the model, so it is stripped before matching.
    """
    base = experiment.rsplit("_h", 1)[0] if "_h" in experiment else experiment
    if base.endswith("_no_filter"):
        base = base[: -len("_no_filter")]
    for prefix in sorted(EXPERIMENT_PREFIX_TO_MODEL, key=len, reverse=True):
        if base == prefix:
            return EXPERIMENT_PREFIX_TO_MODEL[prefix]
    return None


def order_models(present) -> list[str]:
    """MODEL_KEYS filtered to the present subset, order preserved."""
    have = set(present)
    return [m for m in MODEL_KEYS if m in have]


def run_indices(model: str, horizon: int) -> list[int]:
    """Run indices present for a model's experiments at one horizon."""
    # Imported here to avoid a circular import (loader imports this module).
    from machine_learning.evaluation.results_loader import ANALYSES_DIR
    from ..config import VARIANT_ANALYSIS
    from .loader import _horizon_of

    root = ANALYSES_DIR / VARIANT_ANALYSIS
    runs: set[int] = set()
    if root.is_dir():
        for exp in root.iterdir():
            if (exp.is_dir() and model_for_experiment(exp.name) == model
                    and _horizon_of(exp.name) == horizon):
                for r in exp.glob("run_*"):
                    try:
                        runs.add(int(r.name.split("_")[1]))
                    except (ValueError, IndexError):
                        pass
    return sorted(runs)


# Edge classification metrics from pooled confusion counts

@dataclass(frozen=True)
class MetricCfg:
    key: str            # count-column metric name (accuracy/precision/...)
    label: str
    scope: str          # "" for all edges, "ft_" for first-time edges
    cmap: str = "RdYlGn"
    vmin: float = 0.0
    vmax: float = 1.0
    diverging: bool = False     # centre the colour scale at 0 (MCC)

    @property
    def col(self) -> str:
        """Distinct column key, e.g. 'f1' or 'ft_f1'."""
        return f"{self.scope}{self.key}"


# Core classification metrics (all higher-is-better). MCC spans [-1, 1].
_CORE = [
    ("accuracy", "Accuracy", False, 0.0, 1.0),
    ("precision", "Precision", False, 0.0, 1.0),
    ("recall", "Recall", False, 0.0, 1.0),
    ("f1", "F1", False, 0.0, 1.0),
    ("mcc", "MCC", True, -1.0, 1.0),
]

# Built for both scopes: all edges and first-time (novel) edges.
METRICS: dict[str, MetricCfg] = {}
for _scope, _pfx in (("", ""), ("ft_", "First-time ")):
    for _key, _lbl, _div, _lo, _hi in _CORE:
        _cfg = MetricCfg(_key, f"{_pfx}{_lbl}", _scope, diverging=_div, vmin=_lo, vmax=_hi)
        METRICS[_cfg.col] = _cfg

METRIC_KEYS: tuple[str, ...] = tuple(METRICS)
CORE_METRIC_KEYS: tuple[str, ...] = tuple(k for k, _, _, _, _ in _CORE)


def _safe_div(num, den):
    den = np.asarray(den, dtype=float)
    return np.divide(np.asarray(num, dtype=float), den,
                     out=np.full(np.shape(den), np.nan), where=den != 0)


def metric_from_counts(metric: str, tp, fp, tn, fn):
    """One classification metric from (pooled) confusion counts.

    Works element-wise on scalars or arrays; zero denominators give NaN.
    """
    tp, fp = np.asarray(tp, float), np.asarray(fp, float)
    tn, fn = np.asarray(tn, float), np.asarray(fn, float)
    if metric == "accuracy":
        return _safe_div(tp + tn, tp + tn + fp + fn)
    if metric == "precision":
        return _safe_div(tp, tp + fp)
    if metric == "recall":
        return _safe_div(tp, tp + fn)
    if metric == "f1":
        return _safe_div(2.0 * tp, 2.0 * tp + fp + fn)
    if metric == "mcc":
        num = tp * tn - fp * fn
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return _safe_div(num, den)
    raise ValueError(f"Unknown metric {metric!r}")


def pooled_metric(df: pd.DataFrame, metric_col: str, var_prefix: str = "") -> float:
    """Sum the confusion counts over `df`, then compute one metric.

    `metric_col` is a METRICS key like 'f1' or 'ft_precision' (its scope picks
    all-edge vs first-time columns). `var_prefix` is "" for all variants or
    "top_" for the top-X subset. Columns combine as e.g. ``top_ft_tp``.
    """
    if df.empty:
        return float("nan")
    cfg = METRICS[metric_col]
    p = f"{var_prefix}{cfg.scope}"
    return float(metric_from_counts(
        cfg.key, df[f"{p}tp"].sum(), df[f"{p}fp"].sum(),
        df[f"{p}tn"].sum(), df[f"{p}fn"].sum()))
