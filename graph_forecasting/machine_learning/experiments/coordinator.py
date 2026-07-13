#!/usr/bin/env python
"""
Long-lived submission coordinator.

Designed to run as one long SLURM job (e.g. 14 days on a CPU partition) that submits
individual fold jobs as children, maintaining a fixed concurrency cap. 

Usage:
    python -m machine_learning.experiments.coordinator

    # Specific analyses only:
    python -m machine_learning.experiments.coordinator \\
        --analyses case_prediction_h0 case_prediction_h1

"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from .registry import get_experiment, EXPERIMENTS
from .analysis_registry import ANALYSES, get_analysis
from .constants import HORIZONS, NO_FILTER_MARKER, NO_FILTER_GRAPH_DIR
from .submit_all import calculate_fold_count
from .task_builder import build_fold_specs
from .slurm_submit import slurm_env_preamble
from .constants import SLURM_ACCOUNT, SLURM_CPU_PARTITION, SLURM_CONSTRAINT

# Where coordinator-managed sbatch scripts + per-fold child logs live.
SCRIPTS_DIR = PROJECT_ROOT / "slurm_scripts" / "coordinator"
LOGS_DIR = PROJECT_ROOT / "artifacts" / "coordinator"

# Default analyses: the two comparison studies (case prediction per horizon + the
# all-horizon variant spread / link-prediction analysis).
DEFAULT_ANALYSES = [
    *(f"case_prediction_h{h}" for h in HORIZONS),
    "variant_prediction",
    "variant_prediction_no_filter",
]

# Job-name prefix used to identify our children in squeue.
JOB_NAME_PREFIX = "tc"


@dataclass(frozen=True)
class FoldTask:
    """One unit of work: one fold of one (experiment, run) pair."""
    analysis: str
    experiment: str
    run_idx: int
    fold_idx: int
    run_id: str  # shared across all folds of the same (experiment, run)

    @property
    def job_name(self) -> str:
        # Truncate the experiment name so the SLURM job name stays under 64 chars.
        short_exp = self.experiment[:24]
        return f"{JOB_NAME_PREFIX}_{short_exp}_r{self.run_idx}_f{self.fold_idx}"

    @property
    def metrics_path(self) -> Path:
        return (
            PROJECT_ROOT / "artifacts" / "analyses" / self.analysis / self.experiment
            / f"run_{self.run_idx}" / "regular_cv" / f"fold_{self.fold_idx}" / "metrics.json"
        )

    @property
    def script_dir(self) -> Path:
        return SCRIPTS_DIR / self.analysis / self.experiment / f"run_{self.run_idx}"

    @property
    def log_dir(self) -> Path:
        return LOGS_DIR / self.analysis / self.experiment / f"run_{self.run_idx}" / f"fold_{self.fold_idx}"


def _run(cmd: List[str]) -> str:
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


_FOLD_COUNT_CACHE: Dict[str, int] = {}


def _folds_for(experiment: str) -> int:
    """Cache per-experiment fold count so we only load the dataset N_unique_experiments times."""
    if experiment not in _FOLD_COUNT_CACHE:
        _FOLD_COUNT_CACHE[experiment] = calculate_fold_count(get_experiment(experiment))
    return _FOLD_COUNT_CACHE[experiment]


def build_workload(analyses: List[str]) -> List[FoldTask]:
    """
    Expand the requested analyses into a flat list of FoldTask. One run_id per
    (experiment, run_idx) pair — folds of the same run share their run_id so
    the runner can aggregate them.
    """
    tasks: List[FoldTask] = []
    for analysis_name in analyses:
        analysis = get_analysis(analysis_name)
        # Nest grouped analyses under their study folder (artifacts/analyses/<group>/); the label is used as a path component and threaded through as --analysis_name.
        analysis_label = (f"{analysis.group}/{analysis_name}"
                          if analysis.group else analysis_name)
        specs = []
        for exp_in_analysis in analysis.experiments:
            if exp_in_analysis.name not in EXPERIMENTS:
                print(f"  skip: unknown experiment {exp_in_analysis.name!r} in {analysis_name!r}")
                continue
            specs.append((exp_in_analysis.name, exp_in_analysis.num_runs))
        for fs in build_fold_specs(specs, fold_count_fn=_folds_for):
            tasks.append(FoldTask(
                analysis=analysis_label,
                experiment=fs.experiment,
                run_idx=fs.run_idx,
                fold_idx=fs.fold_idx,
                run_id=fs.run_id,
            ))
    return tasks


def is_done(task: FoldTask) -> bool:
    return task.metrics_path.is_file()


def _squeue_my_children() -> Set[str]:
    """Return job-names of OUR children currently in squeue (PD or R)."""
    user = os.environ.get("USER") or ""
    if not user:
        return set()
    out = _run(["/usr/bin/squeue", "--user", user, "--noheader", "--format=%j"])
    return {name.strip() for name in out.splitlines() if name.strip().startswith(JOB_NAME_PREFIX + "_")}


def _generate_child_script(task: FoldTask, slurm_time: str, mem: str, cpus: int) -> Path:
    """
    Write a small sbatch script for one FoldTask. Re-used on resume (same path).
    """
    task.script_dir.mkdir(parents=True, exist_ok=True)
    task.log_dir.mkdir(parents=True, exist_ok=True)
    script_path = task.script_dir / f"fold_{task.fold_idx}.sh"

    # *_no_filter experiments train on the unfiltered graph
    graph_dir_arg = (
        f" \\\n    --graph_dir {NO_FILTER_GRAPH_DIR}"
        if NO_FILTER_MARKER in task.experiment else ""
    )

    script = f"""#!/bin/bash
#SBATCH --job-name={task.job_name}
#SBATCH --time={slurm_time}
#SBATCH --output={task.log_dir}/slurm_%j.log
#SBATCH --error={task.log_dir}/slurm_%j.err
#SBATCH --partition={SLURM_CPU_PARTITION}
#SBATCH --account={SLURM_ACCOUNT}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --constraint={SLURM_CONSTRAINT}

# Run training. 

{slurm_env_preamble()}

echo "Coordinator child: experiment={task.experiment} fold={task.fold_idx} run={task.run_idx} run_id={task.run_id}"
echo "Started at $(date)"

python -u -m machine_learning.experiments.run_experiment \\
    {task.experiment} \\
    --fold_idx {task.fold_idx} \\
    --run_id {task.run_id} \\
    --analysis_name {task.analysis} \\
    --run_idx {task.run_idx}{graph_dir_arg}
EXIT=$?

echo "Finished at $(date) with exit code $EXIT"

# Self-cleanup: if this child succeeded (exit 0 AND metrics.json was written),
# its slurm .log / .err are pure noise — delete them so the coordinator dir
# stays small. Failed children keep their logs for debugging.
METRICS_PATH="{task.metrics_path}"
LOG_DIR="{task.log_dir}"
if [ $EXIT -eq 0 ] && [ -f "$METRICS_PATH" ]; then
    rm -f "$LOG_DIR/slurm_$SLURM_JOB_ID.log" "$LOG_DIR/slurm_$SLURM_JOB_ID.err"
fi
exit $EXIT
"""
    script_path.write_text(script)
    script_path.chmod(0o755)
    return script_path


def _submit_child(task: FoldTask, slurm_time: str, mem: str, cpus: int) -> Optional[str]:
    """sbatch one fold task. Returns SLURM job id, or None on failure."""
    script = _generate_child_script(task, slurm_time=slurm_time, mem=mem, cpus=cpus)
    try:
        out = subprocess.check_output(["sbatch", str(script)], stderr=subprocess.STDOUT, text=True)
    except subprocess.CalledProcessError as e:
        print(f"  sbatch failed for {task.job_name}: {e.output.strip()}")
        return None
    m = re.search(r"Submitted batch job (\d+)", out)
    return m.group(1) if m else None


def main_loop(
    tasks: List[FoldTask],
    max_concurrent: int,
    poll_interval_s: int,
    slurm_time: str,
    mem: str,
    cpus: int,
    dry_run: bool,
) -> int:
    """
    Submit `tasks` while keeping ≤ `max_concurrent` children alive.

    Resumable: on every poll we recompute pending = [t for t in tasks if not is_done(t) and t.job_name not in running].
    Restarting after a crash picks up where it left off.
    """
    iteration = 0
    while True:
        iteration += 1

        # Re-scan disk state and squeue every poll.
        completed = sum(1 for t in tasks if is_done(t))
        running_names = _squeue_my_children()
        running_tasks = [t for t in tasks if t.job_name in running_names]
        pending = [t for t in tasks if not is_done(t) and t.job_name not in running_names]

        print(f"[iter {iteration} @ {time.strftime('%H:%M:%S')}] "
              f"total={len(tasks)} done={completed} running={len(running_tasks)} pending={len(pending)}",
              flush=True)

        # All done.
        if not pending and not running_tasks:
            print("All tasks complete. Exiting coordinator.")
            return 0

        # Fill up to the cap.
        capacity = max_concurrent - len(running_tasks)
        to_submit = pending[:capacity]

        for task in to_submit:
            if dry_run:
                print(f"  (dry) would submit {task.job_name}")
                continue
            job_id = _submit_child(task, slurm_time=slurm_time, mem=mem, cpus=cpus)
            if job_id:
                print(f"  submitted {task.job_name} -> job {job_id}", flush=True)
            else:
                print(f"  retrying {task.job_name} next iteration", flush=True)
                break 

        if dry_run:
            print("Dry run: not looping.")
            return 0

        time.sleep(poll_interval_s)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analyses", nargs="+", default=DEFAULT_ANALYSES,
                        help="Analyses to run (space-separated). Default: all non-LSTM thesis analyses.")
    parser.add_argument("--max_concurrent", type=int, default=50,
                        help="Hard cap on simultaneously queued + running children. Default: 50.")
    parser.add_argument("--poll_interval", type=int, default=30,
                        help="Seconds between scans. Default: 30.")
    parser.add_argument("--time", type=str, default="06:00:00",
                        help="Walltime per child fold job. Default: 06:00:00.")
    parser.add_argument("--mem", type=str, default="16G", help="Memory per child. Default: 16G.")
    parser.add_argument("--cpus", type=int, default=16, help="CPUs per child. Default: 16.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Build the workload and report counts, do not sbatch and do not loop.")
    args = parser.parse_args()

    print(f"Coordinator starting at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Project root: {PROJECT_ROOT}")
    print(f"  Analyses ({len(args.analyses)}): {', '.join(args.analyses)}")
    print(f"  Max concurrent: {args.max_concurrent}")
    print(f"  Child walltime: {args.time}")

    print("\nBuilding workload (resolving fold counts) ...")
    tasks = build_workload(args.analyses)
    print(f"  Total fold-tasks: {len(tasks)}")
    completed = sum(1 for t in tasks if is_done(t))
    print(f"  Already completed (have metrics.json): {completed}")
    print(f"  Pending: {len(tasks) - completed}")

    if not tasks:
        print("Empty workload, nothing to do.")
        return 0

    if args.dry_run:
        # Show a small sample.
        print("\nSample fold-tasks:")
        for t in tasks[:3]:
            print(f"  {t.job_name}  ({t.metrics_path})")
        print("  ...")

    return main_loop(
        tasks=tasks,
        max_concurrent=args.max_concurrent,
        poll_interval_s=args.poll_interval,
        slurm_time=args.time,
        mem=args.mem,
        cpus=args.cpus,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    sys.exit(main())
