"""Graph-derived statistics for the variant overview plot (D1).

Scans the weekly region<->variant graphs once and reports, per timepoint:
positive/negative edge counts and #variants. Also exposes the current-edge set
per date, which the results loader uses to flag first-time edges (matching the
link task).
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
import torch

from config import (
    EDGE_TYPE_REGION_HAS_VARIANT,
    NODE_TYPE_REGION,
    NODE_TYPE_VARIANT,
    WEEKLY_GRAPHS_PATH,
)

from ..config import VARIANT_ANALYSIS

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _resolve_graph_dir() -> Path:
    """Graph dataset whose edges define 'current' (and thus first-time) edges.

    It MUST match the graph the analysis trained on: the ``*_no_filter`` studies
    used the unfiltered graph, so first-time edges must be judged against that —
    using the filtered default would mislabel persisted (filtered-out) edges as
    novel spread and inflate every first-time metric. ``ML_VARIANT_GRAPH_DIR``
    overrides the auto-choice.
    """
    override = os.environ.get("ML_VARIANT_GRAPH_DIR")
    if override:
        return Path(override)
    if "no_filter" in VARIANT_ANALYSIS:
        cand = WEEKLY_GRAPHS_PATH.parent / "weekly_no_filter"
        if cand.is_dir():
            return cand
    return WEEKLY_GRAPHS_PATH


GRAPH_DIR = _resolve_graph_dir()
# Cache per graph dir so filtered / no-filter stats never share or clobber one file.
_CACHE = PROJECT_ROOT / ".cache" / "ml_results" / f"variant_graph_stats_{GRAPH_DIR.name}.parquet"


def _graph_files() -> list[Path]:
    return sorted(GRAPH_DIR.glob("graph_*.pt"))


def _date_of(path: Path) -> str:
    return path.stem.replace("graph_", "")


def _scan_dir(graph_dir: Path) -> pd.DataFrame:
    """One pass over every weekly graph in `graph_dir` → per-date stats frame."""
    rows = []
    for path in sorted(graph_dir.glob("graph_*.pt")):
        g = torch.load(path, weights_only=False)
        n_regions = g[NODE_TYPE_REGION].num_nodes
        n_variants = g[NODE_TYPE_VARIANT].num_nodes
        total = n_regions * n_variants

        current = _current_matrix(g, n_regions, n_variants)
        n_pos = int(current.sum())

        rows.append({
            "date": pd.Timestamp(_date_of(path)),
            "n_regions": n_regions,
            "n_variants": n_variants,
            "n_pos": n_pos,
            "n_neg": total - n_pos,
            "total": total,
        })
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


@lru_cache(maxsize=1)
def _scan() -> pd.DataFrame:
    """One pass over the active graph dir → per-date stats frame."""
    return _scan_dir(GRAPH_DIR)


def _current_matrix(graph, n_regions: int, n_variants: int) -> torch.Tensor:
    """Dense [R, V] bool of currently-existing region->variant edges."""
    current = torch.zeros(n_regions, n_variants, dtype=torch.bool)
    if EDGE_TYPE_REGION_HAS_VARIANT in graph.edge_types:
        ei = graph[EDGE_TYPE_REGION_HAS_VARIANT].edge_index
        if ei.numel() > 0:
            current[ei[0], ei[1]] = True
    return current


def graph_timeseries() -> pd.DataFrame:
    """Per-date edge/variant counts (cached)."""
    files = _graph_files()
    if not files:
        logger.warning("No weekly graphs under %s", GRAPH_DIR)
        return pd.DataFrame()
    latest = max(p.stat().st_mtime for p in files)
    if _CACHE.exists() and _CACHE.stat().st_mtime >= latest:
        return pd.read_parquet(_CACHE)
    df = _scan()
    _CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_CACHE, index=False)
    return df


def filtered_graph_dir() -> Path:
    """The edge-filtered weekly graphs (the default ``weekly`` dataset)."""
    return WEEKLY_GRAPHS_PATH


def unfiltered_graph_dir() -> Path:
    """The unfiltered weekly graphs (``weekly_no_filter``), sibling of the filtered set."""
    return WEEKLY_GRAPHS_PATH.parent / "weekly_no_filter"


def graph_timeseries_for(graph_dir: Path) -> pd.DataFrame:
    """Per-date edge/variant counts for an explicit weekly-graph dir (disk-cached).

    Like `graph_timeseries`, but for any directory, so a caller can load the
    filtered and unfiltered stats together regardless of the active study. The
    cache is keyed by the dir name so the two never share or clobber one file.
    """
    graph_dir = Path(graph_dir)
    files = sorted(graph_dir.glob("graph_*.pt"))
    if not files:
        logger.warning("No weekly graphs under %s", graph_dir)
        return pd.DataFrame()
    cache = PROJECT_ROOT / ".cache" / "ml_results" / f"variant_graph_stats_{graph_dir.name}.parquet"
    latest = max(p.stat().st_mtime for p in files)
    if cache.exists() and cache.stat().st_mtime >= latest:
        return pd.read_parquet(cache)
    df = _scan_dir(graph_dir)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


@lru_cache(maxsize=256)
def current_edge_set(date: str) -> frozenset[tuple[int, str, str]]:
    """Currently-existing (region_code, region_type, variant_id) edges at `date`.

    Used by the loader to mark first-time edges, matching the link task's
    `get_current_edges` (built from the source graph's edge_index).
    """
    path = GRAPH_DIR / f"graph_{date}.pt"
    if not path.exists():
        return frozenset()
    g = torch.load(path, weights_only=False)
    codes = list(g[NODE_TYPE_REGION].region_codes)
    types = list(g[NODE_TYPE_REGION].region_types)
    vids = list(g[NODE_TYPE_VARIANT].variant_ids)
    edges: set[tuple[int, str, str]] = set()
    if EDGE_TYPE_REGION_HAS_VARIANT in g.edge_types:
        ei = g[EDGE_TYPE_REGION_HAS_VARIANT].edge_index
        for r, v in zip(ei[0].tolist(), ei[1].tolist()):
            edges.add((int(codes[r]), str(types[r]), str(vids[v])))
    return frozenset(edges)


@lru_cache(maxsize=1)
def variant_edge_totals() -> dict[str, int]:
    """Total region<->variant edges per variant summed over all weekly graphs.

    A simple "size" measure for ranking variants by how widely they spread.
    """
    totals: dict[str, int] = {}
    for path in _graph_files():
        g = torch.load(path, weights_only=False)
        vids = list(g[NODE_TYPE_VARIANT].variant_ids)
        if EDGE_TYPE_REGION_HAS_VARIANT not in g.edge_types:
            continue
        for vi in g[EDGE_TYPE_REGION_HAS_VARIANT].edge_index[1].tolist():
            v = str(vids[vi])
            totals[v] = totals.get(v, 0) + 1
    return totals
