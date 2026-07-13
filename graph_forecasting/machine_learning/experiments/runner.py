"""
Experiment runner.

Provides ExperimentRunner class that orchestrates experiment execution,
including data loading, model training, and result storage.
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional

import torch

from ..data import GraphDataset
from ..evaluation import ExpandingWindow, FoldEvaluator, create_run_id
from ..training import train_fold, TrainingConfig
from ..tasks import create_task, Task
from ..models.factory import create_model
from .config import ExperimentConfig
from .constants import scratch_mirror
from .features import resolve_feature_indices
from .submit_all import detect_holdout_size


class ExperimentRunner:
    """
    Orchestrates experiment execution.
    
    Handles:
    - Loading dataset
    - Resolving feature indices
    - Creating tasks
    - Training models with cross-validation
    - Holdout evaluation (if configured)
    - Saving results and configurations
    """
    
    def __init__(
        self,
        experiment_config: ExperimentConfig,
        run_id: Optional[str] = None,
        output_base_dir: Optional[Path] = None,
        graph_dir: Optional[Path] = None,
        save_checkpoints: bool = True,
    ):
        """
        Initialize experiment runner.
        
        Args:
            experiment_config: Complete experiment configuration
            run_id: Optional unique run ID (if None, will be generated with timestamp)
            output_base_dir: Optional base directory for outputs. If None, uses
                           'artifacts/runs'. When running as part of an analysis,
                           this would be 'artifacts/analyses/<analysis>/<experiment>/run_<i>'
        """
        self.config = experiment_config
        self.run_id = run_id
        self.output_base_dir = Path(output_base_dir) if output_base_dir else None
        # Which graph dataset to train on. None -> GraphDataset default (baseline, data/output/graphs/weekly). Point at e.g. data/output/graphs/weekly_no_filter to run on an alternate edge-filter dataset.
        self.graph_dir = Path(graph_dir) if graph_dir else None
        self.save_checkpoints = save_checkpoints
        self.scratch_dir: Optional[Path] = None
        self.output_dir: Optional[Path] = None
        self.dataset: Optional[GraphDataset] = None
        self.tasks: Optional[List[Task]] = None
        self.region_indices: Optional[List[int]] = None
        self.variant_indices: Optional[List[int]] = None
        self.edge_indices: Optional[List[int]] = None
        self.gap: Optional[int] = None
        self.regular_results: List[Dict] = []
        self.holdout_results: List[Dict] = []
        self.holdout_start_idx: Optional[int] = None  # First graph index in holdout
        self.holdout_indices: Optional[List[int]] = None  # All holdout graph indices
    
    def run(self) -> None:
        """Execute full experiment with cross-validation."""
        print(f"Experiment: {self.config.name}")
        print(f"Description: {self.config.description}")
        print()

        self._setup()
        self._save_experiment_config()

        if self.config.cv_config.use_holdout:
            print("Phase 1: Regular Cross-Validation")
            self._run_regular_cv()

            print("Phase 2: Holdout Evaluation")
            self._run_holdout_evaluation()
        else:
            self._run_regular_cv()

        self._save_summary()

        print("EXPERIMENT COMPLETE")
        print(f"Results saved to: {self.output_dir}")
    
    def run_single_fold(self, fold_idx: int) -> None:
        """
        Run a single fold (useful for parallel execution).
        
        Args:
            fold_idx: Index of fold to run
        """
        print(f"Running single fold {fold_idx} for experiment {self.config.name}")

        self._setup()
        self._save_experiment_config()

        # Always exclude detected holdout graphs from regular CV;
        # _setup already populated self.holdout_start_idx.
        holdout_size = (
            len(self.dataset) - self.holdout_start_idx
            if self.holdout_start_idx is not None else 0
        )

        expanding_window = ExpandingWindow(
            n_graphs=len(self.dataset),
            initial_train_size=self.config.cv_config.initial_train_size,
            val_size=self.config.cv_config.val_size,
            gap=self.gap,
            test_size=self.config.cv_config.test_size,
            step_size=self.config.cv_config.step_size,
            holdout_size=holdout_size,
            include_holdout=False,
        )
        
        if fold_idx >= len(expanding_window):
            raise ValueError(f"Fold index {fold_idx} out of range (max: {len(expanding_window)-1})")
        
        fold = expanding_window.get_fold(fold_idx)
        self._train_and_evaluate_fold(fold, "regular_cv")
    
    def _setup(self) -> None:
        """Load data, create tasks, resolve features."""
        print("[Setup] Loading dataset...")
        self.dataset = GraphDataset(is_weekly=True, graph_dir=self.graph_dir)
        print(f"  Graph dir: {self.dataset.graph_dir}")
        print(f"  Loaded {len(self.dataset)} graphs")
        print(f"  Date range: {self.dataset.dates[0]} to {self.dataset.dates[-1]}")

        print("\n[Setup] Resolving feature indices...")
        sample_graph = self.dataset[0]
        self.region_indices, self.variant_indices, self.edge_indices = resolve_feature_indices(
            self.config.feature_config,
            sample_graph
        )
        print(f"  Region features: {len(self.region_indices)}")
        print(f"  Variant features: {len(self.variant_indices)}")
        print(f"  Edge features: {len(self.edge_indices)}")
        
        print("\n[Setup] Creating tasks...")
        self.tasks = []
        for task_def in self.config.task_configs:
            task = create_task(task_def)
            self.tasks.append(task)
            print(f"  - {task.name} ({task.task_type}), horizons: {task.horizons}")
        
        # Calculate gap = max(horizons). This aligns the test graph's input week
        # with the last val graph's TARGET week (tight, contiguous expanding
        # window); the test target itself stays strictly out-of-sample, so it is
        # leak-free. NB: do NOT use +1 — pushing the test one extra week past the
        # training frontier regresses badly in this non-stationary setting. The
        # 1-week holdout-boundary overlap is handled downstream by the
        # visualisation's holdout-phase exclusion, not by inflating the gap.
        self.gap = max(max(task.config.horizons) for task in self.tasks)
        print(f"\n[Setup] Gap: {self.gap} (max horizon)")

        self._determine_holdout_split()

        # Create output dir (home) + its scratch twin (heavy artifacts).
        self.output_dir = self._create_output_dir()
        self.scratch_dir = scratch_mirror(self.output_dir)
        print(f"[Setup] Output: {self.output_dir}  |  scratch: {self.scratch_dir}")
    
    def _determine_holdout_split(self) -> None:
        """
        Determine the holdout split via the shared, horizon-aware detector
        (`submit_all.detect_holdout_size`), so the runner and the submitter agree.

        A graph is reserved as holdout if its TARGET falls in the holdout phase —
        i.e. it (or any graph up to the forecast LOOKAHEAD = max(horizons)+1 steps
        ahead) is flagged holdout. This lookahead is deliberately ONE MORE than the
        val/test `gap` (= max(horizons)): the gap aligns the test input with the
        last val target, whereas the holdout buffer must also cover the test
        TARGET so no regular fold ever predicts into the holdout. Holdout is
        contiguous from the first flagged index to the end.
        """
        holdout_lookahead = self.gap + 1   # = max(horizons)+1, the forecast offset
        print("\n[Holdout] Determining holdout split from graph attributes...")
        print(f"  Forecast lookahead for holdout buffer: {holdout_lookahead}  (val/test gap={self.gap})")

        self.holdout_start_idx, holdout_size = detect_holdout_size(self.dataset, holdout_lookahead)

        if self.holdout_start_idx is None:
            self.holdout_indices = []
            print("  No holdout graphs detected; regular CV uses all graphs.")
            return

        # Contiguous holdout block from the first flagged index to the end 
        self.holdout_indices = list(range(self.holdout_start_idx, len(self.dataset)))
        print(f"  Regular graphs: {self.holdout_start_idx}")
        print(f"  Holdout graphs: {holdout_size} (starting at index {self.holdout_start_idx})")
        print(f"  Holdout date range: {self.dataset.dates[self.holdout_indices[0]]} "
              f"to {self.dataset.dates[self.holdout_indices[-1]]}")
    
    def _create_output_dir(self) -> Path:
        """Create and return output directory."""
        if self.output_base_dir:
            # Analysis mode: the base dir is itself the output dir
            # (e.g. analyses/<analysis>/<experiment>/run_0/).
            output_dir = self.output_base_dir
        elif self.run_id:
            output_dir = Path("artifacts/runs") / f"{self.config.name}_{self.run_id}"
        else:
            # Backwards-compatible fallback: timestamped run_id.
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = Path("artifacts/runs") / f"{self.config.name}_{timestamp}"
        
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir
    
    def _save_experiment_config(self) -> None:
        """Save experiment configuration to JSON."""
        config_path = self.output_dir / "experiment_config.json"
        with open(config_path, "w") as f:
            json.dump(self.config.to_dict(), f, indent=2)
        print(f"\n[Config] Saved to: {config_path}")
    
    def _run_regular_cv(self) -> None:
        """Run regular cross-validation (always excludes the detected holdout)."""
    
        holdout_size = (
            len(self.dataset) - self.holdout_start_idx
            if self.holdout_start_idx is not None else 0
        )

        expanding_window = ExpandingWindow(
            n_graphs=len(self.dataset),
            initial_train_size=self.config.cv_config.initial_train_size,
            val_size=self.config.cv_config.val_size,
            gap=self.gap,
            test_size=self.config.cv_config.test_size,
            step_size=self.config.cv_config.step_size,
            holdout_size=holdout_size,
            include_holdout=False,
        )
        
        num_folds = len(expanding_window)
        if self.config.cv_config.max_folds is not None:
            num_folds = min(num_folds, self.config.cv_config.max_folds)
        
        print(f"\nCross-validation: {num_folds} folds")
        print(f"  {expanding_window}")
        
        for fold_idx in range(num_folds):
            fold = expanding_window.get_fold(fold_idx)
            result = self._train_and_evaluate_fold(fold, "regular_cv")
            self.regular_results.append(result)
    
    def _run_holdout_evaluation(self) -> None:
        """Run evaluation on holdout set."""
        if self.holdout_start_idx is not None:
            holdout_size = len(self.dataset) - self.holdout_start_idx
        else:
            print("Warning: No holdout graphs found, skipping holdout evaluation")
            return
        
        expanding_window = ExpandingWindow(
            n_graphs=len(self.dataset),
            initial_train_size=self.config.cv_config.initial_train_size,
            val_size=self.config.cv_config.val_size,
            gap=self.gap,
            test_size=self.config.cv_config.test_size,
            step_size=self.config.cv_config.step_size,
            holdout_size=holdout_size,
            include_holdout=True,
        )
        
        num_folds = len(expanding_window)
        if self.config.cv_config.max_folds is not None:
            num_folds = min(num_folds, self.config.cv_config.max_folds)
        
        print(f"\nHoldout evaluation: {num_folds} folds")
        print(f"  {expanding_window}")
        
        for fold_idx in range(num_folds):
            fold = expanding_window.get_fold(fold_idx)
            result = self._train_and_evaluate_fold(fold, "holdout")
            self.holdout_results.append(result)
    
    def _train_and_evaluate_fold(self, fold, phase: str) -> Dict:
        """
        Train and evaluate a single fold.
        
        Args:
            fold: FoldIndices for this fold
            phase: "regular_cv" or "holdout"
            
        Returns:
            Dictionary with fold results
        """
        print(f"\nFold {fold.fold_idx} ({phase}): "
              f"train={len(range(*fold.train.indices(len(self.dataset))))} "
              f"val={len(range(*fold.val.indices(len(self.dataset))))} "
              f"test={len(range(*fold.test.indices(len(self.dataset))))} graphs")
        
        training_config = TrainingConfig(
            max_epochs=self.config.ml_config.max_epochs,
            patience=self.config.ml_config.patience,
            learning_rate=self.config.ml_config.learning_rate,
            accumulate_grad_batches=self.config.ml_config.accumulate_grad_batches,
            accelerator=self.config.ml_config.accelerator,
            devices=self.config.ml_config.devices,
            log_every_n_steps=self.config.ml_config.log_every_n_steps,
            use_lr_scheduler=self.config.ml_config.use_lr_scheduler,
            scheduler_T_0=self.config.ml_config.scheduler_T_0,
            scheduler_T_mult=self.config.ml_config.scheduler_T_mult,
            scheduler_eta_min=self.config.ml_config.scheduler_eta_min,
            save_checkpoints=self.save_checkpoints,
        )
        
        model = create_model(
            model_type=self.config.model_type,
            tasks=self.tasks,
            region_input_indices=self.region_indices,
            variant_input_indices=self.variant_indices,
            edge_input_indices=self.edge_indices,
            model_config=self.config.model_config,
            training_config=training_config,
        )

        is_trainable = getattr(model, 'is_trainable', True)
        
        # Output dir for this phase (home) + scratch twin (checkpoints / heavy artifacts).
        phase_output_dir = self.output_dir / phase
        phase_scratch_dir = self.scratch_dir / phase

        if is_trainable:
            print("\n  Training...")
            training_result = train_fold(
                model=model,
                dataset=self.dataset,
                fold=fold,
                output_dir=phase_output_dir,
                config=training_config,
                scratch_dir=phase_scratch_dir,
            )
            print(f"  Trained: best_val_loss={training_result.best_val_loss:.6f} "
                  f"@epoch {training_result.final_epoch}")
            
            if training_result.best_checkpoint_path:
                model = create_model(
                    model_type=self.config.model_type,
                    tasks=self.tasks,
                    region_input_indices=self.region_indices,
                    variant_input_indices=self.variant_indices,
                    edge_input_indices=self.edge_indices,
                    model_config=self.config.model_config,
                    training_config=training_config,
                )
                checkpoint = torch.load(training_result.best_checkpoint_path)
                model.load_state_dict(checkpoint['state_dict'])
        else:
            # Non-trainable model (e.g., baseline)
            print("\n  Model is non-trainable (baseline). Skipping training...")
            fold_dir = phase_output_dir / f"fold_{fold.fold_idx}"
            fold_dir.mkdir(parents=True, exist_ok=True)

            from ..training import TrainingResult
            training_result = TrainingResult(
                fold_idx=fold.fold_idx,
                best_checkpoint_path=None,
                best_val_loss=0.0,
                final_epoch=0,
                training_history={},
            )
        
        print("\n  Evaluating on test set...")
        evaluator = FoldEvaluator(
            model=model,
            tasks=self.tasks,
            output_dir=phase_output_dir,
            gap=self.gap,
            scratch_dir=phase_scratch_dir,
        )

        eval_result = evaluator.evaluate_fold(self.dataset, fold)
        evaluator.save_results(eval_result)

        # Checkpoints live in scratch; drop them when save_checkpoints is off.
        if not self.save_checkpoints and training_result.best_checkpoint_path:
            Path(training_result.best_checkpoint_path).unlink(missing_ok=True)
        
        print("\n  Test metrics:")
        for task_name, task_metrics in eval_result.metrics.items():
            print(f"    {task_name}:")
            for metric_name, value in task_metrics.get("overall", {}).items():
                print(f"      {metric_name}: {value:.6f}")
        
        return {
            "fold_idx": fold.fold_idx,
            "phase": phase,
            "best_val_loss": training_result.best_val_loss,
            "final_epoch": training_result.final_epoch,
            "test_metrics": eval_result.metrics,
        }
    
    def _save_summary(self) -> None:
        """Save overall experiment summary."""
        summary = {
            "experiment_name": self.config.name,
            "description": self.config.description,
            "model_type": self.config.model_type,
            "num_tasks": len(self.config.task_configs),
            "regular_cv": {
                "num_folds": len(self.regular_results),
                "folds": self.regular_results,
            },
        }
        
        if self.holdout_results:
            summary["holdout"] = {
                "num_folds": len(self.holdout_results),
                "folds": self.holdout_results,
            }
        
        summary_path = self.output_dir / "experiment_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n[Summary] Saved to: {summary_path}")

        if self.regular_results:
            print("\nRegular CV fold-wise val losses:")
            for result in self.regular_results:
                print(f"  Fold {result['fold_idx']}: val_loss={result['best_val_loss']:.6f}")
        
        if self.holdout_results:
            print("\nHoldout fold-wise val losses:")
            for result in self.holdout_results:
                print(f"  Fold {result['fold_idx']}: val_loss={result['best_val_loss']:.6f}")

