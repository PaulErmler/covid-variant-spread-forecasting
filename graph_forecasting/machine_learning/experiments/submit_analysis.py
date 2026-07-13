#!/usr/bin/env python
"""
Submit an analysis to SLURM for parallel execution.

This script submits all experiments in an analysis, with experiment-specific
numbers of repeated runs for confidence interval estimation.

Usage:
    # Submit a specific analysis
    python -m machine_learning.experiments.submit_analysis --analysis link_prediction_comparison
    
    # List available analyses
    python -m machine_learning.experiments.submit_analysis --list
    
    # Show analysis details
    python -m machine_learning.experiments.submit_analysis --info link_prediction_comparison
    
    # Dry run (generate scripts but don't submit)
    python -m machine_learning.experiments.submit_analysis --analysis link_prediction_comparison --dry_run
    
    # Submit with parallel folds (each fold as a separate job)
    python -m machine_learning.experiments.submit_analysis --analysis link_prediction_comparison --parallel_folds
"""

import argparse
import json
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from .analysis_registry import get_analysis, list_analyses, print_analysis_info
from .registry import get_experiment
from .slurm_submit import SlurmSubmitter, SlurmConfig
from .submit_all import calculate_fold_count
from .constants import DEFAULT_PARTITION


def save_analysis_config(analysis_name: str, analysis_dir: Path) -> None:
    """
    Save analysis configuration to the analysis output directory.
    
    Args:
        analysis_name: Name of the analysis
        analysis_dir: Path to the analysis output directory
    """
    analysis_config = get_analysis(analysis_name)
    config_path = analysis_dir / "analysis_config.json"
    
    with open(config_path, "w") as f:
        json.dump(analysis_config.to_dict(), f, indent=2)
    
    print(f"Analysis config saved to: {config_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Submit an analysis to SLURM for parallel execution",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Submit a specific analysis
  python -m machine_learning.experiments.submit_analysis --analysis link_prediction_comparison
  
  # List available analyses
  python -m machine_learning.experiments.submit_analysis --list
  
  # Show analysis details
  python -m machine_learning.experiments.submit_analysis --info link_prediction_comparison
  
  # Dry run (generate scripts but don't submit)
  python -m machine_learning.experiments.submit_analysis --analysis link_prediction_comparison --dry_run
        """
    )
    
    parser.add_argument(
        "--analysis",
        type=str,
        default=None,
        help="Name of analysis to submit"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available analyses"
    )
    parser.add_argument(
        "--info",
        type=str,
        default=None,
        help="Show information about an analysis"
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
        help="Job time limit (default: 7-00:00:00)"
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
        help="GPUs per job (default: 0)"
    )
    parser.add_argument(
        "--parallel_folds",
        action="store_true",
        help="Submit each fold as a separate job (more parallelism, more jobs)"
    )
    
    args = parser.parse_args()

    if args.list:
        print_analysis_info()
        return 0

    if args.info:
        print_analysis_info(args.info)
        return 0

    if not args.analysis:
        parser.error("--analysis is required (or use --list/--info)")

    try:
        analysis_config = get_analysis(args.analysis)
    except ValueError as e:
        print(f"Error: {e}")
        print("\nAvailable analyses:")
        for name in list_analyses():
            print(f"  - {name}")
        return 1

    print(f"\nAnalysis: {analysis_config.name}")
    print(f"Description: {analysis_config.description}")
    print(f"Total runs: {analysis_config.total_runs()}")
    print("\nValidating experiments...")
    
    for exp_in_analysis in analysis_config.experiments:
        try:
            exp_config = get_experiment(exp_in_analysis.name)
            print(f"  {exp_in_analysis.name} ({exp_in_analysis.num_runs} run(s))")
        except ValueError as e:
            print(f"  {exp_in_analysis.name}: {e}")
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
    
    # Create analysis output directory and save config. When the analysis declares a
    # study group, nest it under artifacts/analyses/<group>/ so related horizons live
    # together; the grouped path is threaded through as the analysis_name everywhere.
    analysis_path = (f"{analysis_config.group}/{analysis_config.name}"
                     if analysis_config.group else analysis_config.name)
    analysis_dir = Path("artifacts/analyses") / analysis_path
    analysis_dir.mkdir(parents=True, exist_ok=True)
    save_analysis_config(args.analysis, analysis_dir)

    all_job_ids = []
    total_jobs = 0

    print("\nSubmitting experiments...")

    fold_counts = {}
    if args.parallel_folds:
        print("\nCalculating fold counts (loading dataset once)...")
        for exp_in_analysis in analysis_config.experiments:
            exp_config = get_experiment(exp_in_analysis.name)
            try:
                num_folds = calculate_fold_count(exp_config)
                fold_counts[exp_in_analysis.name] = num_folds
                print(f"  {exp_in_analysis.name}: {num_folds} folds")
            except (FileNotFoundError, ValueError) as e:
                print(f"  ERROR calculating folds for {exp_in_analysis.name}: {e}")
                return 1
    
    for exp_in_analysis in analysis_config.experiments:
        print(f"Experiment: {exp_in_analysis.name}")
        print(f"Runs: {exp_in_analysis.num_runs}")
        if args.parallel_folds:
            num_folds = fold_counts[exp_in_analysis.name]
            print(f"Folds per run: {num_folds}")
            print(f"Total jobs for this experiment: {exp_in_analysis.num_runs * num_folds}")
        
        for run_idx in range(exp_in_analysis.num_runs):
            if args.parallel_folds:
                num_folds = fold_counts[exp_in_analysis.name]
                for fold_idx in range(num_folds):
                    job_ids = submitter.submit_experiments(
                        experiment_names=[exp_in_analysis.name],
                        fold_idx=fold_idx,
                        analysis_name=analysis_path,
                        run_idx=run_idx,
                        dry_run=args.dry_run,
                    )
                    all_job_ids.extend(job_ids)
                    total_jobs += 1
            else:
                job_ids = submitter.submit_experiments(
                    experiment_names=[exp_in_analysis.name],
                    analysis_name=analysis_path,
                    run_idx=run_idx,
                    dry_run=args.dry_run,
                )
                all_job_ids.extend(job_ids)
                total_jobs += 1

    if args.dry_run:
        print("DRY RUN COMPLETE")
        print(f"Generated scripts for {total_jobs} job(s)")
        if args.parallel_folds:
            print(f"  (parallel folds enabled)")
        print(f"Scripts location: slurm_scripts/analyses/{analysis_path}/")
        print(f"Logs will be written to: artifacts/analyses/{analysis_path}/<experiment>/run_<idx>/regular_cv/fold_<idx>/")
    else:
        print("SUBMISSION COMPLETE")
        print(f"Submitted {len(all_job_ids)} jobs")
        if args.parallel_folds:
            print(f"  (parallel folds enabled)")
        if all_job_ids:
            print(f"Job IDs: {', '.join(all_job_ids[:10])}{'...' if len(all_job_ids) > 10 else ''}")
            print(f"\nLogs & results location: artifacts/analyses/{analysis_path}/")
            print(f"\nMonitor jobs with: squeue -u $USER")
            if len(all_job_ids) <= 20:
                print(f"Cancel all with: scancel {' '.join(all_job_ids)}")
            else:
                print(f"Cancel all with: scancel {all_job_ids[0]}-{all_job_ids[-1]}")

    print("\nNext steps:")
    print(f"  1. Wait for all jobs to complete: squeue -u $USER")
    print(f"  2. Check status: python -m machine_learning.experiments.check_analysis_status --analysis {analysis_config.name}")
    print(f"  3. Aggregate results: python -m machine_learning.experiments.aggregate_analysis --analysis {analysis_config.name}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

