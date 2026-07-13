"""
Tidy-data loader for completed coordinator runs.

Walks `artifacts/analyses/<analysis>/<experiment>/run_<R>/regular_cv/fold_<F>/`
and returns a long-form pandas DataFrame:

    analysis, experiment, model_key, run_idx, fold_idx,
    source_date, target_date, horizon_idx, horizon_weeks,
    region_idx, region_code, region_type,
    prediction, target, error

One row per (run, fold, test-graph, region, horizon) tuple. Designed so
downstream plots can group/aggregate efficiently

Caching: a parquet file under `.cache/ml_results/<analysis>.parquet`
keyed on the latest `metrics.json` mtime in the analysis tree. Subsequent
loads are near-instant if no fold has updated.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import torch

from .fold_io import extract_fold_idx, iter_experiment_folds

PROJECT_ROOT = Path(__file__).parent.parent.parent

# Which artifacts subdir to read folds from. Override with ML_ANALYSES_NAME to
# point the whole visualisation suite at an alternate run 
_ANALYSES_NAME = os.environ.get("ML_ANALYSES_NAME", "analyses")
ANALYSES_DIR = PROJECT_ROOT / "artifacts" / _ANALYSES_NAME
# Cache is keyed by the analyses subdir name so residual and main results never
# collide in the parquet cache.
DEFAULT_CACHE_DIR = PROJECT_ROOT / ".cache" / "ml_results" / _ANALYSES_NAME

# When true (default), drop runs that did not finish all their folds
# Set ML_INCLUDE_PARTIAL_RUNS=1 to keep them.
_INCLUDE_PARTIAL = os.environ.get("ML_INCLUDE_PARTIAL_RUNS", "0") in {"1", "true", "yes"}

logger = logging.getLogger(__name__)

# Models supported by the case-prediction analyses
CASE_MODEL_KEYS = (
    "persistence", "basegcn", "basegcn_lstm", "variantgnn", "variantgnn_lstm",
    "variantgnn_no_filter", "variantgnn_lstm_no_filter",
)

# Match e.g. "case_basegcn_sum_h2" -> ("basegcn_sum", 2)
#       or  "case_persistence_h0"  -> ("persistence", 0)
_EXP_RE = re.compile(r"^case_(?P<model>[a-z_]+?)_h(?P<horizon>\d+)(?P<suffix>_log)?$")


@dataclass(frozen=True)
class _ExpKey:
    model_key: str
    horizon_weeks: int
    log_target: bool

    @classmethod
    def parse(cls, experiment_name: str) -> Optional["_ExpKey"]:
        m = _EXP_RE.match(experiment_name)
        if not m:
            return None
        return cls(
            model_key=m.group("model"),
            horizon_weeks=int(m.group("horizon")),
            log_target=bool(m.group("suffix")),
        )


def _latest_mtime(analysis: str) -> float:
    """
    Most-recent metrics.json mtime under one analysis. We key the cache on
    this so the parquet is invalidated whenever any fold gets refreshed.
    """
    root = ANALYSES_DIR / analysis
    latest = 0.0
    for p in root.rglob("metrics.json"):
        try:
            latest = max(latest, p.stat().st_mtime)
        except OSError:
            continue
    return latest


def _parse_fold(fold_dir: Path, exp_key: _ExpKey, experiment: str, run_idx: int) -> pd.DataFrame:
    """Convert one fold dir's predictions/targets/errors into a tidy frame slice."""
    try:
        predictions = torch.load(fold_dir / "predictions.pt", weights_only=False)
        targets = torch.load(fold_dir / "targets.pt", weights_only=False)
    except FileNotFoundError:
        return pd.DataFrame()

    fold_info_path = fold_dir / "fold_info.json"
    elem_meta_path = fold_dir / "element_metadata.json"
    if not fold_info_path.is_file() or not elem_meta_path.is_file():
        return pd.DataFrame()

    fold_info = json.loads(fold_info_path.read_text())
    elem_meta = json.loads(elem_meta_path.read_text())
    test_dates = [datetime.fromisoformat(d) for d in fold_info.get("test_dates", [])]
    fold_idx = extract_fold_idx(fold_dir.name)

    # Only region_prediction matters for the case-prediction visualisations.
    task_name = "region_prediction"
    if task_name not in predictions or task_name not in targets:
        return pd.DataFrame()
    task_meta = elem_meta.get(task_name, {})
    region_codes = task_meta.get("region_codes", [])
    region_types = task_meta.get("region_types", [])

    rows = []
    for graph_idx, (pred_t, targ_t) in enumerate(zip(predictions[task_name], targets[task_name])):
        # Shape: [num_regions, num_horizons, num_features=1]
        # For our experiments num_horizons == 1 and the only horizon is exp_key.horizon_weeks.
        pred_arr = pred_t.detach().cpu().numpy()
        targ_arr = targ_t.detach().cpu().numpy()
        n_regions, n_horizons, n_features = pred_arr.shape
        source_date = test_dates[graph_idx] if graph_idx < len(test_dates) else None
        for region_idx in range(n_regions):
            region_code = region_codes[region_idx] if region_idx < len(region_codes) else None
            region_type = region_types[region_idx] if region_idx < len(region_types) else None
            for h_idx in range(n_horizons):
                # Horizon index k targets the snapshot k+1 weeks ahead:
                # y_future[:, k] indexes WEEKLY_PREDICTION_HORIZONS (which starts at 1), so a "_h0" experiment forecasts 1 week ahead
                weeks_ahead = exp_key.horizon_weeks + 1
                horizon_weeks = weeks_ahead
                target_date = source_date + timedelta(days=7 * weeks_ahead) if source_date else None
                # Take the first feature (single-feature region prediction).
                pred = float(pred_arr[region_idx, h_idx, 0])
                targ = float(targ_arr[region_idx, h_idx, 0])
                rows.append((
                    experiment, exp_key.model_key, exp_key.log_target,
                    run_idx, fold_idx, graph_idx,
                    source_date, target_date,
                    h_idx, horizon_weeks,
                    region_idx, region_code, region_type,
                    pred, targ, pred - targ,
                ))

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows, columns=[
        "experiment", "model_key", "log_target",
        "run_idx", "fold_idx", "test_graph_idx",
        "source_date", "target_date",
        "horizon_idx", "horizon_weeks",
        "region_idx", "region_code", "region_type",
        "prediction", "target", "error",
    ])


def _drop_incomplete_runs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop (experiment, run_idx) combinations that did not complete all folds.

    "Complete" = the run has as many distinct folds as the most-complete run of
    the same experiment. 
    ML_INCLUDE_PARTIAL_RUNS is set.
    """
    if df.empty or _INCLUDE_PARTIAL:
        return df
    fc = df.groupby(["experiment", "run_idx"], observed=True)["fold_idx"].nunique()
    expected = fc.groupby(level="experiment", observed=True).max()
    keep = {(exp, run) for (exp, run), n in fc.items() if n == expected[exp]}
    pairs = list(zip(df["experiment"], df["run_idx"]))
    mask = pd.Series([p in keep for p in pairs], index=df.index)
    dropped = fc.shape[0] - len(keep)
    if dropped:
        logger.info("Dropped %d incomplete run(s); kept %d complete.", dropped, len(keep))
    return df[mask].reset_index(drop=True)


def load_tidy_predictions(
    analysis: str,
    *,
    model_keys: Optional[Iterable[str]] = None,
    cache_dir: Optional[Path] = DEFAULT_CACHE_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Build (or load from cache) the tidy prediction frame for one analysis.

    Args:
        analysis: analysis name (must match a dir under `artifacts/analyses/`).
        model_keys: restrict to these models (e.g. only persistence + basegcn).
            None = all detected.
        cache_dir: parquet cache root. Disable caching by passing None.
        force_refresh: ignore an existing cache and re-walk.

    Returns:
        Tidy DataFrame (see module docstring for columns).
    """
    cache_path: Optional[Path] = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{analysis}.parquet"
        if cache_path.exists() and not force_refresh:
            cached_mtime = cache_path.stat().st_mtime
            data_mtime = _latest_mtime(analysis)
            if cached_mtime >= data_mtime:
                logger.info("Loading cached %s from %s", analysis, cache_path)
                return _drop_incomplete_runs(pd.read_parquet(cache_path))

    frames: list[pd.DataFrame] = []
    seen_models: set[str] = set()
    skipped: int = 0

    root = ANALYSES_DIR / analysis
    exp_dirs = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    for exp_dir in exp_dirs:
        experiment = exp_dir.name
        exp_key = _ExpKey.parse(experiment)
        if exp_key is None:
            skipped += 1
            continue
        if model_keys is not None and exp_key.model_key not in model_keys:
            continue
        for run_idx, _fold_idx, fold_dir in iter_experiment_folds(exp_dir):
            slice_df = _parse_fold(fold_dir, exp_key, experiment, run_idx)
            if not slice_df.empty:
                frames.append(slice_df)
                seen_models.add(exp_key.model_key)

    if not frames:
        logger.warning("No tidy data parsed for analysis %s", analysis)
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)

    # Stable categorical so groupbys are cheap and order is deterministic.
    out["model_key"] = pd.Categorical(out["model_key"],
                                      categories=[m for m in CASE_MODEL_KEYS if m in seen_models],
                                      ordered=True)
    out["region_type"] = out["region_type"].astype("category")
    out["analysis"] = analysis

    if cache_path is not None:
        out.to_parquet(cache_path, index=False)
        logger.info("Wrote cache %s (%d rows)", cache_path, len(out))

    if skipped:
        logger.info("Skipped %d non-case experiments in %s", skipped, analysis)
    return _drop_incomplete_runs(out)


@functools.lru_cache(maxsize=None)
def _best_val_run_per_fold_cached(analysis: str, _mtime: float) -> dict[tuple[str, int], int]:
    """
    For each (experiment, fold_idx), the run_idx with the lowest best_val_loss.

    Reads each fold's `training_summary.json`. Folds without a valid summary
    (e.g. the deterministic persistence baseline, which has a single run and no
    validation loss) contribute no entry, so the selector keeps those rows as-is.

    Cached on `_mtime` (the analysis tree's latest metrics.json mtime) so the
    five visualisation modules don't each re-walk the ~2k tiny JSONs per horizon.
    """
    best: dict[tuple[str, int], tuple[float, int]] = {}
    root = ANALYSES_DIR / analysis
    exp_dirs = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    for exp_dir in exp_dirs:
        experiment = exp_dir.name
        for run_idx, fold_idx, fold_dir in iter_experiment_folds(exp_dir):
            summary_path = fold_dir / "training_summary.json"
            if not summary_path.is_file():
                continue
            try:
                loss = float(json.loads(summary_path.read_text())["best_val_loss"])
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
            key = (experiment, fold_idx)
            if key not in best or loss < best[key][0]:
                best[key] = (loss, run_idx)
    return {key: run_idx for key, (loss, run_idx) in best.items()}


def select_best_val_runs(tidy: pd.DataFrame, analysis: str) -> pd.DataFrame:
    """
    Collapse the run dimension by keeping, per (experiment, fold), only the run
    whose best_val_loss is lowest.

    Rows whose (experiment, fold_idx) has no recorded val loss (single-run
    experiments like persistence) are kept unchanged.

    The selected rows form one coherent prediction set (the best-validated run
    for each fold), so `run_idx` is reset to 0 on the result. Downstream per-run
    aggregations then pool every fold into that single run — giving true pooled
    metrics and zero across-run spread, rather than splitting folds across the
    run labels they happened to come from.
    """
    if tidy.empty:
        return tidy
    best = _best_val_run_per_fold_cached(analysis, _latest_mtime(analysis))
    if not best:
        return tidy
    keys = list(zip(tidy["experiment"], tidy["fold_idx"]))
    mask = [
        (exp, fold) not in best or run == best[(exp, fold)]
        for (exp, fold), run in zip(keys, tidy["run_idx"])
    ]
    out = tidy[pd.Series(mask, index=tidy.index)].reset_index(drop=True)
    out["run_idx"] = 0
    return out


def aggregate_over_runs(
    tidy: pd.DataFrame,
    *,
    group_cols: Iterable[str],
    value_col: str = "error",
    abs_value: bool = True,
) -> pd.DataFrame:
    """
    Mean + std across `run_idx` for the given grouping.

    Example: per-region per-target_date error band -> group_cols=
    ["model_key","region_idx","region_code","region_type","target_date"].
    """
    df = tidy.copy()
    if abs_value:
        df["__v"] = df[value_col].abs()
    else:
        df["__v"] = df[value_col]
    g = df.groupby(list(group_cols), observed=True)["__v"]
    out = g.agg(["mean", "std", "count"]).reset_index()
    out["std"] = out["std"].fillna(0.0)  # single-run rows
    out = out.rename(columns={"mean": f"{value_col}_mean",
                              "std": f"{value_col}_std",
                              "count": "n_runs"})
    return out
