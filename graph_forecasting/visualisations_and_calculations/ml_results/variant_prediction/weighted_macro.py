"""New-edge-weighted variant-macro metrics.

The summary tables / over-time plots report **micro**-averaged metrics: confusion
counts pooled over every variant and region, then one metric. A handful of huge
lineages dominate those numbers. This module computes the **macro** alternative:
a metric per variant *and* per time point (week), aggregated as a weighted
average across variants, weighted by the number of *new edges* that variant gains
that week (``w = (target & ~current)`` cells = ``ft_tp + ft_fn``).

Aggregating across weeks is *also* new-edge-weighted, so the overall value
collapses to one global weighted mean over all (variant, week) pairs:

    overall   = Σ_{variant,week} w·m / Σ_{variant,week} w      (per run)
    per_week(t) = Σ_variant w·m / Σ_variant w

Everything is computed **per run first, then averaged across runs** (run_idx stays
in the grouping keys through the whole Σ w·m / Σ w; counts are never pooled across
runs before forming a metric). Per-variant metrics that are NaN (degenerate
denominators) drop out of both numerator and weight sum.

Two cached frames, both from one raw-tensor pass (only *active* variant-weeks —
a variant that gains >=1 new edge that week — are kept; everything else has weight
zero and never contributes):

  * variant-week frame  : one row per (model, horizon, run, target_date, variant)
    with region-summed counts (incl. TN) — feeds tables / over-time / by-horizon.
  * region frame        : one row per (model, horizon, run, target_date,
    region, variant) for cells that are not pure true-negatives (tp|fp|fn) —
    feeds the per-region phase maps (F1 needs no TN).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from machine_learning.evaluation.results_loader import DEFAULT_CACHE_DIR, _latest_mtime

from ..config import PHASE_TOP_NS, VARIANT_ANALYSIS, VARIANT_HORIZONS
from .loader import _phase_for_date, _phase_top_sets, iter_fold_predictions
from .shared import MODEL_KEYS, metric_from_counts, run_indices

logger = logging.getLogger(__name__)

_VW_CACHE = DEFAULT_CACHE_DIR / f"variant_weighted_macro_vw_v1_{VARIANT_ANALYSIS}.parquet"
_REGION_CACHE = DEFAULT_CACHE_DIR / f"variant_weighted_macro_region_v1_{VARIANT_ANALYSIS}.parquet"

# Variant-scope prefix (as used in the summary tables) -> the boolean column that
# flags membership in that within-phase top-N set ("" = all variants).
SCOPE_FLAG: dict[str, str | None] = {"": None}
SCOPE_FLAG.update({f"ptop{n}_": f"in_ptop{n}" for n in PHASE_TOP_NS})


# Collection (raw-tensor pass)

def _collect() -> tuple[pd.DataFrame, pd.DataFrame]:
    """One raw-tensor pass -> (variant-week frame, region frame)."""
    vw: list[dict] = []
    reg_cols: dict[str, list] = {k: [] for k in (
        "model_key", "horizon", "run_idx", "target_date", "region_code",
        "region_type", "variant", "tp", "fp", "fn", "ft_tp", "ft_fp", "ft_fn")}

    for model in MODEL_KEYS:
        for horizon in VARIANT_HORIZONS:
            for run in run_indices(model, horizon):
                for it in iter_fold_predictions(model_key=model, horizon=horizon,
                                                 run_idx=run, drop_holdout=True):
                    _collect_item(it, model, horizon, run, vw, reg_cols)

    vw_df = pd.DataFrame(vw)
    reg_df = pd.DataFrame(reg_cols)
    return vw_df, reg_df


def _collect_item(it: dict, model: str, horizon: int, run: int,
                  vw: list[dict], reg_cols: dict[str, list]) -> None:
    pl, tg, cur = it["pred_label"], it["target"], it["current_exists"]   # [R, V] bool
    vids = it["variant_ids"]
    codes = np.asarray(it["region_codes"])
    types = np.asarray(it["region_types"], dtype=object)
    target_date = it["target_date"]
    phase = _phase_for_date(target_date)
    sets = _phase_top_sets().get(phase, {}) if phase else {}

    for j, v in enumerate(vids):
        p, t = pl[:, j], tg[:, j]
        ft = ~cur[:, j]                                  # first-time cells (absent now)
        ft_tp = int((p & t & ft).sum())
        ft_fn = int((~p & t & ft).sum())
        if ft_tp + ft_fn < 1:                            # no new edges -> weight 0
            continue
        vw.append({
            "model_key": model, "horizon": horizon, "run_idx": run,
            "target_date": target_date, "variant": str(v),
            **{f"in_ptop{n}": (str(v) in sets.get(n, set())) for n in PHASE_TOP_NS},
            "tp": int((p & t).sum()), "fp": int((p & ~t).sum()),
            "fn": int((~p & t).sum()), "tn": int((~p & ~t).sum()),
            "ft_tp": ft_tp, "ft_fp": int((p & ~t & ft).sum()),
            "ft_fn": ft_fn, "ft_tn": int((~p & ~t & ft).sum()),
        })

        keep = p | t                                     # non-(pure TN) cells only
        idx = np.where(keep)[0]
        if idx.size == 0:
            continue
        pk, tk, ftk = p[idx], t[idx], ft[idx]
        reg_cols["model_key"].extend([model] * idx.size)
        reg_cols["horizon"].extend([horizon] * idx.size)
        reg_cols["run_idx"].extend([run] * idx.size)
        reg_cols["target_date"].extend([target_date] * idx.size)
        reg_cols["region_code"].extend(codes[idx].astype(int).tolist())
        reg_cols["region_type"].extend(types[idx].astype(str).tolist())
        reg_cols["variant"].extend([str(v)] * idx.size)
        reg_cols["tp"].extend((pk & tk).astype(int).tolist())
        reg_cols["fp"].extend((pk & ~tk).astype(int).tolist())
        reg_cols["fn"].extend((~pk & tk).astype(int).tolist())
        reg_cols["ft_tp"].extend((pk & tk & ftk).astype(int).tolist())
        reg_cols["ft_fp"].extend((pk & ~tk & ftk).astype(int).tolist())
        reg_cols["ft_fn"].extend((~pk & tk & ftk).astype(int).tolist())


def _load(cache, other_cache, picker) -> pd.DataFrame:
    """Return one cached frame, (re)building both if either is stale."""
    fresh = (cache.exists() and other_cache.exists()
             and min(cache.stat().st_mtime, other_cache.stat().st_mtime)
             >= _latest_mtime(VARIANT_ANALYSIS))
    if fresh:
        return pd.read_parquet(cache)
    vw_df, reg_df = _collect()
    cache.parent.mkdir(parents=True, exist_ok=True)
    vw_df.to_parquet(_VW_CACHE, index=False)
    reg_df.to_parquet(_REGION_CACHE, index=False)
    logger.info("Wrote weighted-macro caches (%d variant-weeks, %d region rows)",
                len(vw_df), len(reg_df))
    return picker(vw_df, reg_df)


def load_variant_week(force_refresh: bool = False) -> pd.DataFrame:
    """Per-(model, horizon, run, target_date, variant) region-summed counts."""
    if force_refresh:
        vw_df, reg_df = _collect()
        _VW_CACHE.parent.mkdir(parents=True, exist_ok=True)
        vw_df.to_parquet(_VW_CACHE, index=False)
        reg_df.to_parquet(_REGION_CACHE, index=False)
        return vw_df
    return _load(_VW_CACHE, _REGION_CACHE, lambda vw, reg: vw)


def load_regions(force_refresh: bool = False) -> pd.DataFrame:
    """Per-(model, horizon, run, target_date, region, variant) non-TN counts."""
    if force_refresh:
        load_variant_week(force_refresh=True)
    return _load(_REGION_CACHE, _VW_CACHE, lambda vw, reg: reg)


# Weighted-average derivation

def _add_mw(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Attach per-row weight `_w` and weighted value `_wm` for one metric.

    `metric` is a base name (accuracy/.../mcc) or its first-time `ft_` variant.
    Weight is always the new-edge count (ft_tp + ft_fn); rows with a NaN metric or
    zero weight contribute nothing (`_w = _wm = 0`).
    """
    df = df.copy()
    if metric.startswith("ft_"):
        base, cols = metric[3:], ("ft_tp", "ft_fp", "ft_tn", "ft_fn")
    else:
        base, cols = metric, ("tp", "fp", "tn", "fn")
    m = metric_from_counts(base, df[cols[0]], df[cols[1]], df[cols[2]], df[cols[3]])
    m = np.asarray(m, dtype=float)
    w = (df["ft_tp"] + df["ft_fn"]).to_numpy(dtype=float)
    valid = np.isfinite(m) & (w > 0)
    df["_w"] = np.where(valid, w, 0.0)
    df["_wm"] = np.where(valid, w * np.where(valid, m, 0.0), 0.0)
    return df


def _wavg(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Σ_wm / Σ_w per group -> column `value` (NaN where total weight is 0)."""
    g = df.groupby(keys, observed=True)[["_w", "_wm"]].sum().reset_index()
    g["value"] = np.where(g["_w"] > 0, g["_wm"] / g["_w"], np.nan)
    return g.drop(columns=["_w", "_wm"])


def _scope_slice(df: pd.DataFrame, scope: str) -> pd.DataFrame:
    flag = SCOPE_FLAG.get(scope)
    return df if flag is None else df[df[flag]]


def per_run_overall(vw: pd.DataFrame, model: str, horizon: int, metric: str,
                    scope: str = "") -> list[float]:
    """One overall weighted value per run (the value the tables average)."""
    sub = _scope_slice(vw[(vw["model_key"] == model) & (vw["horizon"] == horizon)], scope)
    if sub.empty:
        return []
    g = _wavg(_add_mw(sub, metric), ["run_idx"])
    return [float(v) for v in g["value"] if np.isfinite(v)]


def over_time(vw: pd.DataFrame, model: str, horizon: int, metric: str,
              scope: str = "") -> pd.DataFrame:
    """Per-week weighted value: [target_date, mean, std] (mean/std over runs)."""
    sub = _scope_slice(vw[(vw["model_key"] == model) & (vw["horizon"] == horizon)], scope)
    if sub.empty:
        return pd.DataFrame(columns=["target_date", "mean", "std"])
    per_run = _wavg(_add_mw(sub, metric), ["run_idx", "target_date"])
    wide = (per_run.groupby("target_date")["value"].agg(["mean", "std"])
            .reset_index().sort_values("target_date"))
    wide["std"] = wide["std"].fillna(0.0)
    return wide


def region_phase_values(reg: pd.DataFrame, metric: str, scope: str = "") -> pd.DataFrame:
    """[region_code, region_type, phase, model_key, value] for the weighted metric.

    Per (run, phase, region, variant) counts are pooled over the phase's weeks,
    turned into the per-variant metric, weighted-averaged across variants, then
    averaged across runs. `reg` must already carry a `phase` column and be
    restricted to a single horizon by the caller.
    """
    if scope:                                            # restrict to a within-phase top-N set
        n = int(scope[len("ptop"):-1])                   # "ptop3_" -> 3
        sets = _phase_top_sets()
        keep = [str(v) in sets.get(str(ph), {}).get(n, set())
                for v, ph in zip(reg["variant"], reg["phase"])]
        reg = reg[pd.Series(keep, index=reg.index)]
        if reg.empty:
            return pd.DataFrame(columns=["model_key", "phase", "region_code",
                                         "region_type", "value"])
    keys = ["model_key", "run_idx", "phase", "region_code", "region_type", "variant"]
    pooled = reg.groupby(keys, observed=True)[
        ["tp", "fp", "fn", "ft_tp", "ft_fp", "ft_fn"]].sum().reset_index()
    # F1 / ft_F1 never need TN; supply zeros so metric_from_counts is well-defined.
    pooled["tn"] = 0
    pooled["ft_tn"] = 0
    per_run = _wavg(_add_mw(pooled, metric),
                    ["model_key", "phase", "region_code", "region_type", "run_idx"])
    return (per_run.groupby(["model_key", "phase", "region_code", "region_type"],
                            observed=True)["value"].mean().reset_index(name="value"))
