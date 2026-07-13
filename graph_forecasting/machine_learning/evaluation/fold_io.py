"""
Shared helpers for reading coordinator / array fold outputs.

"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple


def extract_fold_idx(name: str) -> int:
    """'fold_7' -> 7."""
    return int(name.split("_", 1)[1])


def extract_run_idx(name: str) -> int:
    """'run_3' -> 3."""
    return int(name.split("_", 1)[1])


def flatten_overall_metrics(blob: dict, task_name: Optional[str] = None) -> Dict[str, float]:
    """
    Flatten the 'overall' metrics out of a metrics.json blob.

    Structure: ``{<task>: {'overall': {<metric>: <value>, ...}, ...}, ...}``.
    With `task_name`, read only that task; otherwise merge every task's overall
    block. Metric keys are stripped of any leading 'task_name/' prefix and
    non-numeric values are skipped.
    """
    if task_name is not None:
        task_blobs = [blob.get(task_name) or {}]
    else:
        task_blobs = list(blob.values())
    out: Dict[str, float] = {}
    for task_blob in task_blobs:
        if not isinstance(task_blob, dict):
            continue
        for k, v in (task_blob.get("overall") or {}).items():
            try:
                out[k.split("/")[-1]] = float(v)
            except (TypeError, ValueError):
                pass
    return out


def read_fold_metrics(metrics_path: Path, task_name: Optional[str] = None) -> Dict[str, float]:
    """Read + flatten one fold's metrics.json; empty dict if missing or mid-write."""
    if not metrics_path.is_file():
        return {}
    try:
        blob = json.loads(metrics_path.read_text())
    except json.JSONDecodeError:
        return {}
    return flatten_overall_metrics(blob, task_name)


def iter_experiment_folds(exp_dir: Path) -> Iterator[Tuple[int, int, Path]]:
    """
    Yield ``(run_idx, fold_idx, fold_dir)`` for every
    ``run_*/regular_cv/fold_*`` under one experiment dir, sorted numerically by
    (run_idx, fold_idx). Malformed run/fold names are skipped.
    """
    if not exp_dir.is_dir():
        return
    runs = []
    for run_dir in exp_dir.glob("run_*"):
        try:
            runs.append((extract_run_idx(run_dir.name), run_dir))
        except (IndexError, ValueError):
            continue
    for run_idx, run_dir in sorted(runs):
        cv_dir = run_dir / "regular_cv"
        if not cv_dir.is_dir():
            continue
        folds = []
        for fold_dir in cv_dir.glob("fold_*"):
            try:
                folds.append((extract_fold_idx(fold_dir.name), fold_dir))
            except (IndexError, ValueError):
                continue
        for fold_idx, fold_dir in sorted(folds):
            yield run_idx, fold_idx, fold_dir
