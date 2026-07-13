"""Shared helpers reused by every ml_results sub-module."""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from machine_learning.evaluation.results_loader import (
    load_tidy_predictions,
    select_best_val_runs,
)
from visualisations_and_calculations.common.style import COLORS, tint

# Run-aggregation modes used across every ml_results module.
#   "avg"      -> average a metric across all runs (mean ± std).
#   "best_val" -> per (experiment, fold) keep only the lowest-val-loss run.
AGG_MODES: tuple[str, ...] = ("avg", "best_val")
DEFAULT_AGG_MODE: str = "best_val"


def _holdout_phase_start() -> pd.Timestamp | None:
    """
    Start date of the holdout phase (config.HOLDOUT_PHASE) from phases.csv, or
    None if it isn't a defined main phase. Predictions whose target_date is on or
    after this are forecasts into the reserved holdout and don't belong in the
    regular-CV results.
    """
    from config import HOLDOUT_PHASE  # graph_forecasting/config.py (on sys.path at runtime)

    for p in load_main_phases():
        if str(p["phase"]) == str(HOLDOUT_PHASE):
            return pd.Timestamp(p["start"])
    return None


def load_case_tidy(
    analysis: str,
    mode: str = DEFAULT_AGG_MODE,
    *,
    exclude_holdout: bool = True,
    include_ensembles: bool = False,
) -> pd.DataFrame:
    """
    Load one analysis' tidy prediction frame, applying the run-aggregation mode.

    The single choke point every ml_results module uses instead of calling
    `load_tidy_predictions` directly, so `avg` / `best_val` (and holdout
    exclusion) stay consistent across plots and tables.

    A boundary CV fold can predict a step or two into the holdout phase (its
    source is non-holdout but the target_date lands in the holdout window). Those
    rows are dropped by default so the regular-CV results never include holdout
    targets.

    With `include_ensembles` (avg mode only — see `add_ensembles`) the prediction-
    averaging ensemble rows are appended so they flow through every plot/table.
    """
    tidy = load_tidy_predictions(analysis)
    if exclude_holdout and not tidy.empty:
        start = _holdout_phase_start()
        if start is not None:
            keep = pd.to_datetime(tidy["target_date"]) < start
            tidy = tidy[keep].reset_index(drop=True)
    if mode == "best_val" and not tidy.empty:
        tidy = select_best_val_runs(tidy, analysis)
    # Ensembles are an avg-mode concept (no single lowest-val-loss run exists for
    # an averaged prediction), so they are never added in best_val mode.
    if include_ensembles and mode == "avg" and not tidy.empty:
        tidy = add_ensembles(tidy)
    return tidy


# Identity columns that label a single (run, fold, region, horizon) prediction.
# Members of an ensemble are averaged within each unique combination of these.
_ENSEMBLE_GROUP_COLS: tuple[str, ...] = (
    "run_idx", "fold_idx", "test_graph_idx", "source_date", "target_date",
    "horizon_idx", "horizon_weeks", "region_idx", "region_code", "region_type",
    "log_target", "analysis",
)


def add_ensembles(tidy: pd.DataFrame) -> pd.DataFrame:
    """
    Append prediction-averaging ensemble rows (see `ENSEMBLE_DEFS`) to a tidy
    frame. For each ensemble, member rows are grouped by the per-prediction
    identity columns and their `prediction` averaged; `error` is recomputed as
    `prediction - target`. A group is only emitted when *every* member is present
    (so the ensemble is always a clean mean of all its members).

    The ensemble is formed per run: in avg mode each member carries run_idx 0..N,
    so grouping on `run_idx` pairs run r of every member into ensemble run r.
    """
    if tidy.empty:
        return tidy

    group_cols = [c for c in _ENSEMBLE_GROUP_COLS if c in tidy.columns]
    new_frames: list[pd.DataFrame] = []
    for ens_key, members in ENSEMBLE_DEFS.items():
        present = [m for m in members if (tidy["model_key"] == m).any()]
        if len(present) < len(members):
            continue  # need all members to form the ensemble
        sub = tidy[tidy["model_key"].isin(members)]
        agg = (
            sub.groupby(group_cols, observed=True, dropna=False)
            .agg(prediction=("prediction", "mean"),
                 target=("target", "first"),
                 n_members=("model_key", "nunique"))
            .reset_index()
        )
        agg = agg[agg["n_members"] == len(members)].drop(columns="n_members")
        if agg.empty:
            continue
        agg["error"] = agg["prediction"] - agg["target"]
        agg["model_key"] = ens_key
        agg["experiment"] = ens_key
        new_frames.append(agg)

    if not new_frames:
        return tidy

    out = pd.concat([tidy, *new_frames], ignore_index=True)
    # Keep model_key a stable categorical ordered by MODEL_KEYS so order_models /
    # display lookups behave the same for ensemble rows as for model rows.
    cats = [k for k in MODEL_KEYS if k in set(out["model_key"])]
    out["model_key"] = pd.Categorical(out["model_key"], categories=cats, ordered=True)
    return out

# Re-export the phase / cases / panel helpers from the dataset_analysis
# module rather than forking them.
from visualisations_and_calculations.dataset_analysis.variant_development_visualisation import (  # noqa: F401
    load_main_phases,
    draw_phase_spans,
    plot_cases_subplot,
    load_weekly_cases,
)

# Display order from baseline to most-complex model. The two ensembles come last
# so they read as a summary row beneath their members (only present with the
# --ensembles flag, avg mode).
MODEL_KEYS: tuple[str, ...] = (
    "persistence", "basegcn", "basegcn_lstm", "variantgnn", "variantgnn_lstm",
    "variantgnn_no_filter", "variantgnn_lstm_no_filter",
    "base_ensemble", "variant_ensemble", "variant_all_ensemble",
)

# Model colours from the thesis primary anchors: base GCN -> blue, variant
# edge-filtered -> orange, variant no-filter -> green. Each hue is lightened
# toward white (`tint`); the LSTM member is lightened less so it stays darker.
# Ensembles are lighter still; persistence is neutral grey.
_LIGHT = 0.50           # non-LSTM (lighter) family member
_LIGHT_LSTM = 0.22      # LSTM member, darker
_LIGHT_ENS = 0.68       # ensembles, lightest

MODEL_COLOURS: dict[str, object] = {
    "persistence":               "0.6",                       # neutral grey baseline
    "basegcn":                   tint(COLORS.BLUE, _LIGHT),
    "basegcn_lstm":              tint(COLORS.BLUE, _LIGHT_LSTM),
    "variantgnn":                tint(COLORS.AMBER, _LIGHT),
    "variantgnn_lstm":           tint(COLORS.AMBER, _LIGHT_LSTM),
    "variantgnn_no_filter":      tint(COLORS.GREEN, _LIGHT),
    "variantgnn_lstm_no_filter": tint(COLORS.GREEN, _LIGHT_LSTM),
    "base_ensemble":             tint(COLORS.BLUE, _LIGHT_ENS),
    "variant_ensemble":          tint(COLORS.GREEN, _LIGHT_ENS),
    "variant_all_ensemble":      tint(COLORS.PURPLE, _LIGHT),
}

MODEL_DISPLAY: dict[str, str] = {
    "persistence":              "Last",
    "basegcn":                  "BaseGCN",
    "basegcn_lstm":             "BaseGCN-LSTM",
    "variantgnn":               "VariantGNN",
    "variantgnn_lstm":          "VariantGNN-LSTM",
    "variantgnn_no_filter":     "VariantGNN (no-edge-filter)",
    "variantgnn_lstm_no_filter": "VariantGNN-LSTM (no-edge-filter)",
    "base_ensemble":            "Base Ensemble",
    "variant_ensemble":         "Variant Ensemble (no-edge-filter)",
    "variant_all_ensemble":     "Variant Ensemble (all 4)",
}

# Prediction-averaging ensembles (avg-mode only; excluded from best_val since an
# ensemble has no single lowest-val-loss run). Each is the mean prediction of its
# member models, formed per run (run r of each member -> ensemble run r).
ENSEMBLE_DEFS: dict[str, list[str]] = {
    "base_ensemble":        ["basegcn", "basegcn_lstm"],
    "variant_ensemble":     ["variantgnn_no_filter", "variantgnn_lstm_no_filter"],
    "variant_all_ensemble": ["variantgnn", "variantgnn_lstm",
                             "variantgnn_no_filter", "variantgnn_lstm_no_filter"],
}

# Ensemble keys, drawn with emphasis (heavier dashed line) in the line plots.
ENSEMBLE_KEYS: frozenset[str] = frozenset(ENSEMBLE_DEFS)


def apply_metric_to_error(df: pd.DataFrame, metric: str) -> pd.Series:
    """
    Project a tidy frame's `prediction`/`target`/`error` into a per-row value
    for one metric. Used by the per-region / over-time aggregators.

    Metrics:
      - mae   = |error|
      - mse   = error**2
      - male  = |log1p(max(t,0)) − log1p(max(p,0))|
    """
    if metric == "mae":
        return df["error"].abs()
    if metric == "mse":
        return df["error"] ** 2
    import numpy as np
    pred = df["prediction"].to_numpy(dtype=float)
    targ = df["target"].to_numpy(dtype=float)
    log_p = np.log1p(np.clip(pred, 0.0, None))
    log_t = np.log1p(np.clip(targ, 0.0, None))
    if metric == "male":
        return pd.Series(np.abs(log_t - log_p), index=df.index)
    raise ValueError(f"Unknown metric {metric!r}")


def order_models(present: Iterable[str]) -> list[str]:
    """Return MODEL_KEYS filtered to the subset that's present, preserving order."""
    have = set(present)
    return [m for m in MODEL_KEYS if m in have]


# Short phase labels for the top-of-plot annotations.
_PHASE_DESC_SHORT = {
    "Second Covid-19 Wave": "2nd Wave",
    "Third Covid-19 Wave (VOC Alpha)": "Alpha",
    "Summer Plateau 2021": "Summer\nPlateau",
    "Fourth Covid-19 Wave (VOC Delta)": "Delta",
    "Fifth Covid-19 Wave (VOC Omicron BA.1/BA.2)": "Omicron\nBA.1/BA.2",
    "Sixth Covid-19 Wave (VOC Omnikron BA.5)": "Omicron\nBA.5+",
}


def draw_phase_labels_top(ax, phases: list[dict], x_min, x_max, *,
                          label_fs: float | None = None,
                          desc_fs: float | None = None,
                          y_label: float = 0.985, y_desc: float = 0.93,
                          va: str = "top", draw_desc: bool = True,
                          skip_phases: set | None = None) -> None:
    """
    Draw phase labels pinned to the TOP of `ax`, independent of the y-scale.

    Uses a blended transform (x in data coords, y in axes-fraction) so the
    labels land at the top whether the axis is linear or log. Pair with
    ``draw_phase_spans(..., draw_labels=False)`` which only paints the shading.

    ``label_fs`` / ``desc_fs`` override the phase-name / description font sizes
    (default to the ``TICK_SMALL`` / ``TICK_TINY`` tiers).
    """
    import matplotlib.transforms as mtransforms
    from visualisations_and_calculations.common.style import COLORS, FONT

    label_fs = FONT.TICK_SMALL if label_fs is None else label_fs
    desc_fs = FONT.TICK_TINY if desc_fs is None else desc_fs

    trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    for p in phases:
        if skip_phases and p["phase"] in skip_phases:
            continue
        start = max(p["start"], x_min) if x_min else p["start"]
        end = min(p["end"], x_max) if x_max else p["end"]
        if start >= end:
            continue
        mid = start + (end - start) / 2
        ax.text(mid, y_label, f"Phase {p['phase']}", transform=trans,
                ha="center", va=va, fontsize=label_fs,
                fontweight="bold", color=COLORS.DARK, zorder=6)
        if not draw_desc:
            continue
        desc = _PHASE_DESC_SHORT.get(p["description"], p["description"])
        ax.text(mid, y_desc, desc, transform=trans,
                ha="center", va=va, fontsize=desc_fs,
                fontstyle="italic", color=COLORS.MID_GRAY, zorder=6)


def add_fine_date_grid(ax, *, on: bool = True) -> None:
    """
    Add fine-grained (monthly) minor vertical gridlines to a date x-axis.

    Layered under the existing coarse (quarterly) major grid as faint dotted
    lines, so it's easy to read off individual months. No-op when `on` is False.
    """
    if not on:
        return
    import matplotlib.dates as mdates
    from visualisations_and_calculations.common.style import GRID_ALPHA

    ax.xaxis.set_minor_locator(mdates.MonthLocator())
    ax.grid(True, which="minor", axis="x", linestyle=":",
            linewidth=0.5, alpha=max(GRID_ALPHA * 0.5, 0.15), zorder=0)


def log_safe_band(mu: np.ndarray, sd: np.ndarray, *, logy: bool, floor: float):
    """
    Return (lower, upper) for a mean±std band. On a log axis, clip the lower
    edge to `floor` so a band whose `mu - sd <= 0` (high run variance) doesn't
    sweep visually to the axis bottom. The upper edge is never clipped.
    """
    import numpy as _np
    lower = _np.asarray(mu, dtype=float) - _np.asarray(sd, dtype=float)
    upper = _np.asarray(mu, dtype=float) + _np.asarray(sd, dtype=float)
    if logy:
        lower = _np.clip(lower, floor, None)
    return lower, upper
