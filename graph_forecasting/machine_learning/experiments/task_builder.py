"""
Shared expansion of (experiment, num_runs) specs into per-fold work units.

Both the coordinator and the SLURM-array submitter need to expand a
set of experiments into a flat list of (experiment, run_idx, fold_idx) tuples,
generating one shared run_id per (experiment, run) so the runner can aggregate a
run's folds. This is the single source for that expansion; each caller wraps the
resulting FoldSpecs in its own container (FoldTask / manifest dict).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Callable, Iterable, List, Tuple

from .registry import get_experiment
from .submit_all import calculate_fold_count


@dataclass(frozen=True)
class FoldSpec:
    """One fold of one (experiment, run) pair, sharing run_id across the run."""
    experiment: str
    run_idx: int
    fold_idx: int
    run_id: str


def default_fold_count(experiment: str) -> int:
    """Fold count for an experiment from its loaded config."""
    return calculate_fold_count(get_experiment(experiment))


def build_fold_specs(
    experiment_specs: Iterable[Tuple[str, int]],
    *,
    run_offset: int = 0,
    fold_count_fn: Callable[[str], int] = default_fold_count,
) -> List[FoldSpec]:
    """
    Expand ``(experiment_name, num_runs)`` specs into a flat FoldSpec list.

    `run_offset` shifts run indices so additional seeds can be appended without
    overwriting existing runs (e.g. run_offset=1 with num_runs=4 -> run_1..run_4).
    `fold_count_fn` lets callers inject caching or custom error handling.
    """
    specs: List[FoldSpec] = []
    for exp_name, num_runs in experiment_specs:
        n_folds = fold_count_fn(exp_name)
        # A zero fold count would silently drop the whole experiment from the
        # workload, so make that assumption explicit instead of producing no jobs.
        assert n_folds > 0, f"experiment {exp_name!r} resolved to {n_folds} folds"
        assert int(num_runs) > 0, f"experiment {exp_name!r} has num_runs={num_runs}"
        for i in range(int(num_runs)):
            run_idx = run_offset + i
            # One run_id per (experiment, run) — shared across that run's folds.
            run_id = uuid.uuid4().hex[:8]
            for fold_idx in range(n_folds):
                specs.append(FoldSpec(exp_name, run_idx, fold_idx, run_id))
    return specs
