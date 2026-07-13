#!/usr/bin/env python
"""
Submit multiple experiments to SLURM for parallel execution.

This script provides a convenient way to submit multiple experiments
as separate SLURM jobs, optionally running each fold in parallel.

Usage:
    # Submit specific experiments
    python -m machine_learning.experiments.submit_all --experiments baseline_hetero_gat multitask_all_horizons
    
    # Submit all experiments
    python -m machine_learning.experiments.submit_all --all
    
    # Dry run (generate scripts but don't submit)
    python -m machine_learning.experiments.submit_all --all --dry_run
    
    # Submit each fold as a separate job
    python -m machine_learning.experiments.submit_all --experiments baseline_hetero_gat --parallel_folds
"""

import argparse
import sys
import uuid
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from .registry import list_experiments, get_experiment
from .slurm_submit import SlurmSubmitter, SlurmConfig
from .constants import DEFAULT_PARTITION
from .config import ExperimentConfig
from ..evaluation import ExpandingWindow
from ..data import GraphDataset


def detect_holdout_size(dataset, max_horizon: int) -> tuple:
    """
    Horizon-aware holdout detection, shared by the submitter and the runner.

    A graph is held out if it (or any future graph up to ``max_horizon`` steps ahead)
    is flagged holdout. Holdout graphs are ALWAYS excluded from regular CV — the flag only controls whether a separate holdout
    *evaluation* runs. 

    Args:
        dataset: GraphDataset (any object with ``len()`` and indexable graphs carrying
            optional ``is_holdout`` / ``holdout_by_horizon`` attributes).
        max_horizon: Largest horizon index across tasks (the gap).

    Returns:
        (holdout_start_idx, holdout_size). ``(None, 0)`` when no graph is flagged.
        Holdout is treated as contiguous from ``holdout_start_idx`` to the end.
    """
    holdout_indices = []
    for idx in range(len(dataset)):
        graph = dataset[idx]
        is_current_holdout = getattr(graph, "is_holdout", False)
        is_future_holdout = False
        if hasattr(graph, "holdout_by_horizon"):
            for h in range(max_horizon + 1):
                if graph.holdout_by_horizon.get(h, False):
                    is_future_holdout = True
                    break
        if is_current_holdout or is_future_holdout:
            holdout_indices.append(idx)
    if not holdout_indices:
        return None, 0
    holdout_start_idx = min(holdout_indices)
    return holdout_start_idx, len(dataset) - holdout_start_idx


def calculate_fold_count(config: ExperimentConfig) -> int:
    """
    Calculate the number of folds for an experiment configuration.
    
    This loads the dataset and determines the fold count based on:
    - Dataset size (number of graphs)
    - CV configuration (initial_train_size, val_size, test_size, step_size, max_folds)
    - Task configurations (max_horizon determines the gap)
    - Holdout configuration (affects available graphs)
    
    Args:
        config: ExperimentConfig to calculate fold count for.
        
    Returns:
        Number of folds that would be created for this experiment.
        
    Raises:
        FileNotFoundError: If dataset graphs are not found.
        ValueError: If configuration is invalid or insufficient data.
    """
    try:
        dataset = GraphDataset(is_weekly=True)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Dataset not found: {e}. Make sure graphs have been built first."
        )
    
    # Gap = max(horizons): aligns the test graph's input week with the last val
    # graph's target week (tight expanding window); the test target stays
    # out-of-sample. Do NOT use +1 (regresses badly). Must match runner gap.
    gap = max(max(task.horizons) for task in config.task_configs)

    # Holdout buffer uses the forecast LOOKAHEAD = max(horizons)+1 = gap+1, so any
    # graph whose TARGET falls in the holdout is reserved and no regular fold ever
    # predicts into the holdout. This is decoupled from the (smaller) val/test gap.
    holdout_start_idx, holdout_size = detect_holdout_size(dataset, gap + 1)
    if holdout_start_idx is not None:
        print(f"  Detected {holdout_size} holdout graphs (starting at index {holdout_start_idx})")
        print(f"  Regular graphs: {holdout_start_idx}")

    try:
        num_folds = ExpandingWindow.calculate_fold_count(
            n_graphs=len(dataset),
            initial_train_size=config.cv_config.initial_train_size,
            val_size=config.cv_config.val_size,
            gap=gap,
            test_size=config.cv_config.test_size,
            step_size=config.cv_config.step_size,
            holdout_size=holdout_size,
            include_holdout=False,  # For parallel fold submission, we do regular CV
            max_folds=config.cv_config.max_folds,
        )
    except ValueError as e:
        raise ValueError(
            f"Cannot calculate fold count for experiment '{config.name}': {e}"
        )
    
    return num_folds


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Submit experiments to SLURM for parallel execution",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        "--experiments",
        nargs="+",
        help="Names of experiments to submit"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Submit all available experiments"
    )
    parser.add_argument(
        "--parallel_folds",
        action="store_true",
        help="Submit each fold as a separate job (requires manual fold count)"
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Generate scripts but don't submit jobs"
    )
    parser.add_argument(
        "--partition",
        type=str,
        default=DEFAULT_PARTITION,
        help="SLURM partition (default: cluster CPU partition from constants.py)"
    )
    parser.add_argument(
        "--time",
        type=str,
        default="7-00:00:00",
        help="Job time limit (default: 24:00:00)"
    )
    parser.add_argument(
        "--mem",
        type=str,
        default="16G",
        help="Memory per job (default: 16G)"
    )
    parser.add_argument(
        "--gpus",
        type=int,
        default=0,
        help="GPUs per job (default: 1)"
    )
    
    args = parser.parse_args()

    if args.all:
        experiment_names = list_experiments()
        print(f"Submitting all {len(experiment_names)} experiments")
    elif args.experiments:
        experiment_names = args.experiments
        print(f"Submitting {len(experiment_names)} experiments")
    else:
        parser.error("Must specify --experiments or --all")

    available = list_experiments()
    invalid = [name for name in experiment_names if name not in available]
    if invalid:
        print(f"Error: Unknown experiments: {invalid}")
        print(f"Available: {available}")
        return 1

    slurm_config = SlurmConfig(
        partition=args.partition,
        time=args.time,
        mem=args.mem,
        gpus_per_task=args.gpus,
    )
    submitter = SlurmSubmitter(slurm_config)
    
    if args.dry_run:
        print("\n*** DRY RUN MODE - Scripts will be generated but not submitted ***\n")

    all_job_ids = []

    if args.parallel_folds:
        print("\nSubmitting each fold as a separate job...")
        print("Calculating fold counts for each experiment...")
        
        for exp_name in experiment_names:
            print(f"\nExperiment: {exp_name}")

            config = get_experiment(exp_name)

            run_id = str(uuid.uuid4())[:8]  # Short UUID like 'a3f2b1c9'
            print(f"  Run ID: {run_id}")

            try:
                num_folds = calculate_fold_count(config)
                print(f"  Dataset and configuration analysis:")
                print(f"    - Total folds: {num_folds}")
                print(f"    - Gap (max horizon): {max(max(task.horizons) for task in config.task_configs)}")
                print(f"    - CV config: train={config.cv_config.initial_train_size}, "
                      f"val={config.cv_config.val_size}, test={config.cv_config.test_size}, "
                      f"step={config.cv_config.step_size}")
                if config.cv_config.max_folds is not None:
                    print(f"    - Max folds limit: {config.cv_config.max_folds}")
                print(f"  Submitting {num_folds} fold jobs...")
            except (FileNotFoundError, ValueError) as e:
                print(f"  ERROR: {e}")
                print(f"  Skipping experiment '{exp_name}'")
                continue
            
            for fold_idx in range(num_folds):
                job_ids = submitter.submit_experiments(
                    [exp_name],
                    fold_idx=fold_idx,
                    run_id=run_id,
                    dry_run=args.dry_run,
                )
                all_job_ids.extend(job_ids)
    else:
        job_ids = submitter.submit_experiments(
            experiment_names,
            fold_idx=None,
            dry_run=args.dry_run,
        )
        all_job_ids.extend(job_ids)

    if args.dry_run:
        print("DRY RUN COMPLETE")
        print(f"Generated scripts for {len(experiment_names)} experiment(s)")
        print(f"Scripts location: slurm_scripts/<experiment_name>/")
        print(f"Logs will be written to: artifacts/runs/<experiment>_<run_id>/regular_cv/fold_<idx>/")
    else:
        print("SUBMISSION COMPLETE")
        print(f"Submitted {len(all_job_ids)} jobs")
        if all_job_ids:
            print(f"Job IDs: {', '.join(all_job_ids)}")
            print(f"\nLogs location: artifacts/runs/<experiment>_<run_id>/regular_cv/fold_<idx>/")
            print(f"Monitor jobs with: squeue -u $USER")
            print(f"Cancel all with: scancel {' '.join(all_job_ids)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

