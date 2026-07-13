"""Tidy loader for the variant (link-prediction) results.

Produces a compact per-(model, run, fold, horizon, source_date, region) frame of
confusion counts, so tables/maps can pool counts across folds/regions and derive
any classification metric. Counts are kept for {all variants, per-date top-3/15/
30 by edges, within-phase top-3/15/30 by sequence count} × {all edges,
first-time edges}.

Two notions of "top" are tracked:
  - per-date top-X (``top{N}_``): the X variants with the most existing edges in
    the graph at that source date — whichever lineages dominate at prediction
    time.
  - within-phase top-X (``ptop{N}_``): the X largest variants by total sequence
    count *within the pandemic phase* the prediction's target date falls in —
    the headline lineages of that phase. A row whose target date is outside
    every phase gets an empty mask (its ptop counts are all zero).

Only test-set predictions are ever loaded: ``predictions.pt`` / ``targets.pt``
are written by the fold evaluator from the held-out test graphs alone (indexed by
``fold_info.json``'s ``test_dates``), so train/val graphs never enter here.

`iter_fold_predictions` exposes the raw per-fold prediction grids (plus current
edge existence) for the snapshot maps.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch

from machine_learning.evaluation.results_loader import (
    ANALYSES_DIR,
    DEFAULT_CACHE_DIR,
    _drop_incomplete_runs,
    _latest_mtime,
    iter_experiment_folds,
)

from visualisations_and_calculations.dataset_analysis.variant_development_visualisation import (
    get_top_variants,
    load_country_data,
)

from ..config import PHASE_TOP_NS, TOP_VARIANT_NS, VARIANT_ANALYSIS
from . import graph_stats
from .shared import HOLDOUT_START, MODEL_KEYS, load_main_phases, model_for_experiment

logger = logging.getLogger(__name__)

TASK = "link_prediction"
# predictions.pt holds raw logits (BCE-with-logits loss, no sigmoid before save),
# so the predicted-edge cut is logit > 0  (⇔ sigmoid > 0.5). This matches the
# evaluator's saved metrics.json, which binarises link logits at threshold 0.0.
PRED_THRESHOLD = 0.0

# Count columns: {var scope}{edge scope}{tp/fp/tn/fn}.
#   var scope  ∈ {"", "top{N}_", "ptop{N}_"}  (all / per-date top-N / within-phase top-N)
#   edge scope ∈ {"", "ft_"}                   (all edges / first-time edges)
VAR_PREFIXES: list[str] = (
    [""]
    + [f"top{n}_" for n in TOP_VARIANT_NS]
    + [f"ptop{n}_" for n in PHASE_TOP_NS]
)
EDGE_SCOPES: tuple[str, ...] = ("", "ft_")
COUNT_COLS = [f"{vp}{ep}{c}"
              for vp in VAR_PREFIXES for ep in EDGE_SCOPES
              for c in ("tp", "fp", "tn", "fn")]


@lru_cache(maxsize=1)
def _phase_windows() -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """(label, start, end) per main phase; label matches tables._assign_phase."""
    return [(f"Phase {p['phase']}", pd.Timestamp(p["start"]), pd.Timestamp(p["end"]))
            for p in load_main_phases()]


@lru_cache(maxsize=1)
def phase_top_variant_lists() -> dict[str, list[str]]:
    """Per phase, the largest variants by sequence count *within that phase*.

    Ranks country-level lineages by total sequence count restricted to the
    phase's date window — the same sequence-count ranking `get_top_variants`
    uses globally, applied per phase. Ordered most-sequenced first, length
    ``max(PHASE_TOP_NS)`` (slice ``[:n]`` for the within-phase top-N set).
    """
    cd = load_country_data()
    dt = pd.to_datetime(cd["date"])
    return {label: get_top_variants(cd[(dt >= start) & (dt < end)], max(PHASE_TOP_NS))
            for label, start, end in _phase_windows()}


@lru_cache(maxsize=1)
def _phase_top_sets() -> dict[str, dict[int, set[str]]]:
    """Per phase, the N largest variants by sequence count *within that phase*."""
    return {label: {n: set(largest[:n]) for n in PHASE_TOP_NS}
            for label, largest in phase_top_variant_lists().items()}


def _phase_for_date(target_date) -> str | None:
    """Phase label for a target date, or None if outside every phase window."""
    td = pd.Timestamp(target_date)
    for label, start, end in _phase_windows():
        if start <= td < end:
            return label
    return None


def _horizon_of(experiment: str) -> int | None:
    if "_h" not in experiment:
        return None
    try:
        return int(experiment.rsplit("_h", 1)[1])
    except ValueError:
        return None


def _labels(fold_dir: Path):
    """Load one fold → (meta, list of (source_date, pred_label[R,V], targ[R,V]))."""
    try:
        preds = torch.load(fold_dir / "predictions.pt", weights_only=False)
        targs = torch.load(fold_dir / "targets.pt", weights_only=False)
    except FileNotFoundError:
        return None, []
    fi_path, em_path = fold_dir / "fold_info.json", fold_dir / "element_metadata.json"
    if not fi_path.is_file() or not em_path.is_file():
        return None, []
    if TASK not in preds or TASK not in targs:
        return None, []

    meta = json.loads(em_path.read_text()).get(TASK, {})
    # predictions.pt holds the *test* graphs only, indexed by test_dates.
    test_dates = json.loads(fi_path.read_text()).get("test_dates", [])

    out = []
    for gi, (p, t) in enumerate(zip(preds[TASK], targs[TASK])):
        # Binarise logits at 0.0 (logit > 0 ⇔ sigmoid > 0.5) to match the
        # evaluator's saved metrics.json. Targets are exactly 0/1, so any cut in
        # (0, 1) works for them.
        pl = (p.detach().cpu().numpy()[..., 0] > PRED_THRESHOLD)   # [R, V] predicted edge
        tg = (t.detach().cpu().numpy()[..., 0] > 0.5)             # [R, V] true edge
        src = test_dates[gi] if gi < len(test_dates) else None
        out.append((src, pl, tg))
    return meta, out


def _counts(pl, tg, col_mask) -> tuple[int, int, int, int]:
    """(tp, fp, tn, fn) over the cells selected by boolean `col_mask` [R, V]."""
    tp = int((pl & tg & col_mask).sum())
    fp = int((pl & ~tg & col_mask).sum())
    fn = int((~pl & tg & col_mask).sum())
    tn = int((~pl & ~tg & col_mask).sum())
    return tp, fp, tn, fn


def _current_matrix(meta: dict, src: str) -> np.ndarray:
    """[R, V] bool of edges already present at the source date."""
    codes = meta.get("region_codes", [])
    types = meta.get("region_types", [])
    vids = meta.get("variant_ids", [])
    edges = graph_stats.current_edge_set(str(src)) if src else frozenset()
    cur = np.zeros((len(codes), len(vids)), dtype=bool)
    for r, (code, rtype) in enumerate(zip(codes, types)):
        for v, vid in enumerate(vids):
            if (int(code), str(rtype), str(vid)) in edges:
                cur[r, v] = True
    return cur


def _top_variant_masks(cur: np.ndarray) -> dict[int, np.ndarray]:
    """For each top-N scope, a [V] bool mask of the N variants with the most
    existing edges at this source date (most regions currently carrying them)."""
    edges_per_variant = cur.sum(axis=0)                              # [V]
    order = np.argsort(-edges_per_variant, kind="stable")           # most edges first
    masks: dict[int, np.ndarray] = {}
    V = cur.shape[1]
    for n in TOP_VARIANT_NS:
        mask = np.zeros(V, dtype=bool)
        mask[order[:n]] = True
        masks[n] = mask
    return masks


def _phase_top_masks(variant_ids) -> dict[str, dict[int, np.ndarray]]:
    """Per phase, per N: a [V] bool mask of that phase's N largest variants.

    Fixed per fold (depends only on the fold's variant ordering); the per-row
    phase then selects which phase's masks apply.
    """
    sets = _phase_top_sets()
    return {label: {n: np.array([str(v) in s for v in variant_ids], dtype=bool)
                    for n, s in by_n.items()}
            for label, by_n in sets.items()}


def _fold_rows(fold_dir: Path, experiment: str, model_key: str, horizon: int,
               run_idx: int) -> list[dict]:
    meta, graphs = _labels(fold_dir)
    if not graphs:
        return []
    codes = meta["region_codes"]
    types = meta["region_types"]
    phase_masks = _phase_top_masks(meta["variant_ids"])              # fixed per fold
    zero_v = np.zeros(len(meta["variant_ids"]), dtype=bool)

    rows = []
    for src, pl, tg in graphs:
        if src is None:
            continue
        target_date = datetime.fromisoformat(src) + timedelta(days=7 * (horizon + 1))
        cur = _current_matrix(meta, src)                              # [R, V]
        ft = ~cur                                                     # first-time cells
        R, V = pl.shape
        all_cols = np.ones(V, dtype=bool)
        top_masks = _top_variant_masks(cur)
        # Within-phase top-N masks for this row's phase (all-False out of phase).
        phase = _phase_for_date(target_date)
        ptop = phase_masks.get(phase, {}) if phase else {}
        # (var prefix, [V] var mask) pairs for this date.
        var_masks = (
            [("", all_cols)]
            + [(f"top{n}_", top_masks[n]) for n in TOP_VARIANT_NS]
            + [(f"ptop{n}_", ptop.get(n, zero_v)) for n in PHASE_TOP_NS]
        )
        for r in range(R):
            row = {
                "experiment": experiment, "model_key": model_key,
                "run_idx": run_idx, "fold_idx": _safe_fold(fold_dir),
                "horizon": horizon, "source_date": pd.Timestamp(src),
                "target_date": pd.Timestamp(target_date),
                "region_code": int(codes[r]), "region_type": str(types[r]),
            }
            plr, tgr, ftr = pl[r], tg[r], ft[r]
            for vp, mask_v in var_masks:
                for ep, mask_e in (("", all_cols), ("ft_", ftr)):
                    m = mask_v & mask_e
                    tp, fp, tn, fn = _counts(plr, tgr, m)
                    row[f"{vp}{ep}tp"] = tp
                    row[f"{vp}{ep}fp"] = fp
                    row[f"{vp}{ep}tn"] = tn
                    row[f"{vp}{ep}fn"] = fn
            rows.append(row)
    return rows


def _safe_fold(fold_dir: Path) -> int:
    try:
        return int(fold_dir.name.replace("fold_", ""))
    except ValueError:
        return -1


def _drop_holdout(df: pd.DataFrame, drop_holdout: bool) -> pd.DataFrame:
    """Drop predictions whose target date falls in the holdout period."""
    if not drop_holdout or df.empty:
        return df
    keep = df["target_date"] < HOLDOUT_START
    dropped = int((~keep).sum())
    if dropped:
        logger.info("Dropped %d holdout-target rows (target_date >= %s)",
                    dropped, HOLDOUT_START.date())
    return df[keep].reset_index(drop=True)


def load_variant_confusion(
    *,
    drop_holdout: bool = True,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Per-(model, run, fold, horizon, source_date, region) confusion-count frame.

    Counts are kept for {all variants, per-date top-3/15/30 by edges, global
    top-15 by sequence count} × {all edges, first-time edges}. Cached as a single
    parquet (the holdout filter is applied after loading).
    """
    # Cache per analysis dir so alternate studies (all_features / no_filter) and
    # parallel viz jobs never share/clobber one another's confusion frame.
    cache = DEFAULT_CACHE_DIR / f"variant_confusion_scopes_v6_{VARIANT_ANALYSIS}.parquet"
    if cache.exists() and not force_refresh:
        if cache.stat().st_mtime >= _latest_mtime(VARIANT_ANALYSIS):
            logger.info("Loading cached variant confusion from %s", cache)
            return _drop_holdout(_drop_incomplete_runs(pd.read_parquet(cache)), drop_holdout)

    root = ANALYSES_DIR / VARIANT_ANALYSIS
    exp_dirs = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []

    rows: list[dict] = []
    for exp_dir in exp_dirs:
        experiment = exp_dir.name
        model_key = model_for_experiment(experiment)
        horizon = _horizon_of(experiment)
        if model_key is None or horizon is None:
            continue
        for run_idx, _fold_idx, fold_dir in iter_experiment_folds(exp_dir):
            rows.extend(_fold_rows(fold_dir, experiment, model_key, horizon, run_idx))

    if not rows:
        logger.warning("No variant confusion data parsed for %s", VARIANT_ANALYSIS)
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["model_key"] = pd.Categorical(
        df["model_key"], categories=[m for m in MODEL_KEYS if m in set(df["model_key"])],
        ordered=True)
    df["region_type"] = df["region_type"].astype("category")

    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    logger.info("Wrote cache %s (%d rows)", cache, len(df))
    return _drop_holdout(_drop_incomplete_runs(df), drop_holdout)


def _items_from(meta: dict, graphs, horizon: int, drop_holdout: bool) -> Iterator[dict]:
    """Build snapshot-map items from one fold's (meta, [(src, pred_label, target)])."""
    for src, pl, tg in graphs:
        if src is None:
            continue
        target_date = datetime.fromisoformat(src) + timedelta(days=7 * (horizon + 1))
        if drop_holdout and pd.Timestamp(target_date) >= HOLDOUT_START:
            continue
        yield {
            "source_date": pd.Timestamp(src),
            "target_date": pd.Timestamp(target_date),
            "horizon": horizon,
            "region_codes": meta["region_codes"],
            "region_types": meta["region_types"],
            "variant_ids": meta["variant_ids"],
            "pred_label": pl,
            "target": tg,
            "current_exists": _current_matrix(meta, src),
        }


def _median_labels(fold_dirs: list[Path]):
    """Majority-vote the *binary* predictions across a fold's runs.

    Loads each run's binarised pred_label grid and, per (source_date, cell), takes
    the median over runs (5 runs -> edge iff >=3 predict it). Targets / current
    edges are run-invariant, so the first run's are reused. Returns (meta, graphs)
    in the same shape as `_labels`, so the per-fold item builder is unchanged.
    """
    metas, runs = [], []
    for fd in fold_dirs:
        meta, graphs = _labels(fd)
        if graphs:
            metas.append(meta)
            runs.append(graphs)
    if not runs:
        return None, []
    base_meta, base = metas[0], runs[0]
    by_src = [{s: pl for s, pl, _ in g} for g in runs[1:]]   # align other runs by date
    out = []
    for src, pl0, tg0 in base:
        stack = [pl0.astype(np.int8)]
        for d in by_src:
            other = d.get(src)
            if other is not None and other.shape == pl0.shape:
                stack.append(other.astype(np.int8))
        # Median of the binary votes: edge iff a (strict) majority of runs predict it.
        pl = np.median(np.stack(stack, axis=0), axis=0) > 0.5
        out.append((src, pl, tg0))
    return base_meta, out


def iter_fold_predictions(
    *,
    model_key: str,
    horizon: int = 0,
    run_idx: int | None = 0,
    drop_holdout: bool = True,
) -> Iterator[dict]:
    """Yield per-fold *test* prediction grids for the snapshot maps.

    Each item: {source_date, target_date, horizon, region_codes, region_types,
    variant_ids, pred_label[R,V], target[R,V], current_exists[R,V]}.
    Holdout-period targets are skipped by default.

    ``run_idx=N`` uses that single run; ``run_idx=None`` medians the binary
    predictions across all of a fold's runs (per-cell majority vote).
    """
    root = ANALYSES_DIR / VARIANT_ANALYSIS
    if not root.is_dir():
        return
    for exp_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        experiment = exp_dir.name
        if model_for_experiment(experiment) != model_key:
            continue
        if _horizon_of(experiment) != horizon:
            continue
        if run_idx is None:
            folds: dict[int, list[Path]] = {}
            for _r, f_idx, fold_dir in iter_experiment_folds(exp_dir):
                folds.setdefault(f_idx, []).append(fold_dir)
            for f_idx in sorted(folds):
                meta, graphs = _median_labels(folds[f_idx])
                if graphs:
                    yield from _items_from(meta, graphs, horizon, drop_holdout)
        else:
            for r_idx, _fold_idx, fold_dir in iter_experiment_folds(exp_dir):
                if r_idx != run_idx:
                    continue
                meta, graphs = _labels(fold_dir)
                if graphs:
                    yield from _items_from(meta, graphs, horizon, drop_holdout)
