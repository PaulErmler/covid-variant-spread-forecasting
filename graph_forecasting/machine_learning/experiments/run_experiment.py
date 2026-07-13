#!/usr/bin/env python
"""
Run a single experiment by name.

This is the main entry point for running experiments, either locally
or via SLURM job submission.

Usage:
    python -m machine_learning.experiments.run_experiment baseline_hetero_gat
    python -m machine_learning.experiments.run_experiment baseline_hetero_gat --fold_idx 0
    
    # As part of an analysis (outputs to artifacts/analyses/<analysis>/<experiment>/run_<idx>)
    python -m machine_learning.experiments.run_experiment baseline_hetero_gat \\
        --analysis_name my_analysis --run_idx 0
"""

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from .registry import get_experiment, list_experiments, print_experiment_info
from .runner import ExperimentRunner


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run a machine learning experiment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full experiment
  python -m machine_learning.experiments.run_experiment baseline_hetero_gat
  
  # Run single fold (useful for parallel execution)
  python -m machine_learning.experiments.run_experiment baseline_hetero_gat --fold_idx 0
  
  # Run as part of an analysis
  python -m machine_learning.experiments.run_experiment baseline_hetero_gat \\
      --analysis_name my_analysis --run_idx 0
  
  # List available experiments
  python -m machine_learning.experiments.run_experiment --list
  
  # Show experiment info
  python -m machine_learning.experiments.run_experiment --info baseline_hetero_gat
        """
    )
    
    parser.add_argument(
        "experiment_name",
        type=str,
        nargs="?",
        help="Name of experiment to run"
    )
    parser.add_argument(
        "--fold_idx",
        type=int,
        default=None,
        help="Run only a specific fold (optional, for parallel execution)"
    )
    parser.add_argument(
        "--run_id",
        type=str,
        default=None,
        help="Unique run ID for this experiment (optional, will be generated if not provided)"
    )
    parser.add_argument(
        "--analysis_name",
        type=str,
        default=None,
        help="Name of the analysis this run belongs to (outputs to artifacts/analyses/<name>/)"
    )
    parser.add_argument(
        "--run_idx",
        type=int,
        default=None,
        help="Run index within the analysis (used with --analysis_name)"
    )
    parser.add_argument(
        "--output_base",
        type=str,
        default="artifacts/analyses",
        help="Base output dir for analysis-mode runs (default: artifacts/analyses). "
             "Point at a fresh folder to avoid overwriting previous results."
    )
    parser.add_argument(
        "--graph_dir",
        type=str,
        default=None,
        help="Directory of graph .pt files to train on (default: data/output/graphs/weekly). "
             "Point at an alternate edge-filter dataset, e.g. data/output/graphs/weekly_no_filter."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available experiments"
    )
    parser.add_argument(
        "--info",
        type=str,
        default=None,
        help="Show information about an experiment"
    )
    parser.add_argument(
        "--no-checkpoints",
        action="store_true",
        help="Don't retain model checkpoints (written to scratch transiently for eval, then deleted).",
    )

    args = parser.parse_args()

    if args.list:
        print_experiment_info()
        return 0

    if args.info:
        print_experiment_info(args.info)
        return 0

    if not args.experiment_name:
        parser.error("experiment_name is required (or use --list/--info)")

    if args.analysis_name is not None and args.run_idx is None:
        parser.error("--run_idx is required when using --analysis_name")
    if args.run_idx is not None and args.analysis_name is None:
        parser.error("--analysis_name is required when using --run_idx")

    try:
        config = get_experiment(args.experiment_name)
    except ValueError as e:
        print(f"Error: {e}")
        print("\nAvailable experiments:")
        for name in list_experiments():
            print(f"  - {name}")
        return 1
    
    output_base_dir = None
    if args.analysis_name is not None:
        # Analysis mode: <output_base>/<analysis>/<experiment>/run_<idx>/
        output_base_dir = Path(args.output_base) / args.analysis_name / args.experiment_name / f"run_{args.run_idx}"
        print(f"Analysis mode: {args.analysis_name}, run {args.run_idx}")
        print(f"Output directory: {output_base_dir}")

    runner = ExperimentRunner(
        config,
        run_id=args.run_id,
        output_base_dir=output_base_dir,
        graph_dir=args.graph_dir,
        save_checkpoints=not args.no_checkpoints,
    )
    
    try:
        if args.fold_idx is not None:
            runner.run_single_fold(args.fold_idx)
        else:
            runner.run()
        return 0
    except Exception as e:
        print(f"\nError running experiment: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

