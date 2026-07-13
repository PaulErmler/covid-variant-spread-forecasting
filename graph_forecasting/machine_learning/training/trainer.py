"""
Training utilities for the GNN model family (BaseGCN / BaseGAT / VariantGAT and variants).

This module provides:
- TrainingConfig: Configuration dataclass for training
- train_fold: Function to train a model on a single fold
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers.logger import Logger
from pytorch_lightning.utilities import rank_zero_only
from torch_geometric.data import HeteroData

from ..data import GraphDataset, create_single_graph_loaders, compute_normalization_stats
from ..evaluation.expanding_window import FoldIndices
from ..tasks import Task


def configure_model_optimizers(model_parameters, training_config: 'TrainingConfig'):
    """
    Create optimizer and optionally scheduler for a model.
    
    Args:
        model_parameters: Model parameters to optimize.
        training_config: TrainingConfig with learning rate and scheduler parameters.
        
    Returns:
        Dictionary with 'optimizer' and optionally 'lr_scheduler' configuration for PyTorch Lightning.
    """
    optimizer = torch.optim.AdamW(model_parameters, lr=training_config.learning_rate)

    if training_config.use_lr_scheduler:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=training_config.scheduler_T_0,
            T_mult=training_config.scheduler_T_mult,
            eta_min=training_config.scheduler_eta_min,
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
                'frequency': 1,
            }
        }
    else:
        return {'optimizer': optimizer}


class OptimizerConfigMixin:
    """
    Mixin providing optimizer configuration for models.
    
    Models inheriting this mixin must have a `training_config` attribute.
    """
    
    def configure_optimizers(self):
        """Configure optimizer and scheduler using training_config."""
        return configure_model_optimizers(self.parameters(), self.training_config)


class PrintMetricsOnBestCallback(pl.Callback):
    """
    Callback that prints validation metrics when a new best validation loss is reached.
    """
    
    def __init__(self):
        super().__init__()
        self.best_val_loss = float('inf')
    
    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """Called at the end of validation epoch."""
        val_loss = trainer.callback_metrics.get('val_loss')
        if val_loss is None:
            return

        val_loss_value = val_loss.item() if hasattr(val_loss, 'item') else float(val_loss)

        if val_loss_value < self.best_val_loss:
            self.best_val_loss = val_loss_value

            print(f"\n  *** New best val_loss: {val_loss_value:.6f} (epoch {trainer.current_epoch}) ***")

            metrics = {}
            for key, value in trainer.callback_metrics.items():
                if key.startswith('val_'):
                    val = value.item() if hasattr(value, 'item') else float(value)
                    metrics[key] = val

            print(f"  Loss: {val_loss_value:.6f}")

            edge_metrics = {k: v for k, v in metrics.items() if 'edge_accuracy' in k or 'edge_precision' in k or 'edge_recall' in k}
            if edge_metrics:
                def print_edge_metric(key: str, metrics_dict: Dict[str, float], edge_metrics_dict: Dict[str, float]):
                    if key in edge_metrics_dict:
                        metric_name = key.replace('val_link_prediction_', '')
                        metric_value = edge_metrics_dict[key]

                        num_positive_key = f"{key}_num_positive_edges"
                        num_negative_key = f"{key}_num_negative_edges"
                        num_positive = metrics_dict.get(num_positive_key, 0)
                        num_negative = metrics_dict.get(num_negative_key, 0)
                        
                        print(f"    {metric_name}: {metric_value:.4f} (pos: {int(num_positive)}, neg: {int(num_negative)})")
                
                print("  Edge Metrics:")
                for key in ['val_link_prediction_edge_accuracy', 'val_link_prediction_edge_precision', 'val_link_prediction_edge_recall']:
                    print_edge_metric(key, metrics, edge_metrics)
                
                print("  First-Time Edge Metrics:")
                for key in ['val_link_prediction_first_time_edge_accuracy', 'val_link_prediction_first_time_edge_precision', 'val_link_prediction_first_time_edge_recall']:
                    print_edge_metric(key, metrics, edge_metrics)
            
            print()


@dataclass
class TrainingConfig:
    """
    Configuration for training.
    
    Attributes:
        max_epochs: Maximum number of training epochs.
        patience: Early stopping patience (epochs without improvement).
        batch_size: Number of graphs per batch (not used if single_graph=True).
        learning_rate: Learning rate for optimizer.
        accelerator: PyTorch Lightning accelerator ('auto', 'cpu', 'gpu').
        devices: Number of devices to use.
        log_every_n_steps: How often to log metrics.
        accumulate_grad_batches: Number of batches to accumulate gradients over
            before performing an optimizer step. Effective batch size = 
            batch_size * accumulate_grad_batches.
        use_lr_scheduler: Whether to use a learning rate scheduler (default: True).
        scheduler_T_0: Number of epochs until the first restart.
        scheduler_T_mult: Factor by which T_i increases after each restart.
        scheduler_eta_min: Minimum learning rate.
    """
    max_epochs: int = 100
    patience: int = 50
    batch_size: int = 8
    learning_rate: float = 1e-2
    accelerator: str = "auto"
    devices: int = 1
    log_every_n_steps: int = 1
    accumulate_grad_batches: int = 4
    # Learning rate scheduler configuration
    use_lr_scheduler: bool = False
    # CosineAnnealingWarmRestarts scheduler configuration
    scheduler_T_0: int = 25
    scheduler_T_mult: int = 1
    scheduler_eta_min: float = 1e-4
    # Keep the weights-only checkpoint (in scratch) after eval; off -> deleted post-eval.
    save_checkpoints: bool = True


class GraphDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for graph datasets.
    
    Wraps train/val/test graph lists for use with Lightning Trainer.
    Since graphs may have varying numbers of nodes, we process them
    one at a time rather than batching.
    """
    
    def __init__(
        self,
        dataset: GraphDataset,
        fold: FoldIndices,
    ):
        """
        Args:
            dataset: Full GraphDataset.
            fold: FoldIndices specifying train/val/test splits.
        """
        super().__init__()
        self.dataset = dataset
        self.fold = fold
        
        self.train_graphs: List[HeteroData] = []
        self.val_graphs: List[HeteroData] = []
        self.test_graphs: List[HeteroData] = []
    
    def setup(self, stage: Optional[str] = None):
        """Load graph slices."""
        self.train_graphs = self.dataset.get_slice(self.fold.train)
        self.val_graphs = self.dataset.get_slice(self.fold.val)
        self.test_graphs = self.dataset.get_slice(self.fold.test)
    
    def train_dataloader(self):
        """Return training graphs as a simple list-based loader."""
        return _GraphLoader(self.train_graphs, shuffle=True)
    
    def val_dataloader(self):
        """Return validation graphs."""
        return _GraphLoader(self.val_graphs, shuffle=False)
    
    def test_dataloader(self):
        """Return test graphs."""
        return _GraphLoader(self.test_graphs, shuffle=False)


class _GraphLoader:
    """
    Simple iterable that yields individual HeteroData graphs.
    
    Mimics DataLoader interface for compatibility with PyTorch Lightning.
    """
    
    def __init__(self, graphs: List[HeteroData], shuffle: bool = False):
        self.graphs = graphs
        self.shuffle = shuffle
    
    def __len__(self):
        return len(self.graphs)
    
    def __iter__(self):
        import random
        indices = list(range(len(self.graphs)))
        if self.shuffle:
            random.shuffle(indices)
        for idx in indices:
            yield self.graphs[idx]


@dataclass
class TrainingResult:
    """
    Result of training a model on a fold.
    
    Attributes:
        fold_idx: Index of the fold.
        best_checkpoint_path: Path to the best model checkpoint.
        best_val_loss: Best validation loss achieved.
        final_epoch: Final epoch number.
        training_history: Dict with training/validation losses per epoch.
    """
    fold_idx: int
    best_checkpoint_path: Optional[Path]
    best_val_loss: float
    final_epoch: int
    training_history: Dict[str, List[float]] = field(default_factory=dict)


class JSONLogger(Logger):
    """
    Lightning logger that accumulates metrics in memory and writes them to
    `<save_dir>/training_curves.json` on finalize, shaped as
    `{"curves": {series: [values]}, "n_points": {series: count}}`.
    """

    def __init__(self, save_dir: Path):
        super().__init__()
        self._save_dir = Path(save_dir)
        self.history: Dict[str, List[float]] = {}

    @property
    def save_dir(self) -> str:
        return str(self._save_dir)

    @property
    def name(self) -> str:
        return "training_logs"

    @property
    def version(self) -> str:
        return ""

    @rank_zero_only
    def log_hyperparams(self, params, *args, **kwargs) -> None:
        pass

    @rank_zero_only
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        for key, value in metrics.items():
            if key in {"epoch", "step"}:
                continue
            try:
                self.history.setdefault(key, []).append(float(value))
            except (TypeError, ValueError):
                continue

    @rank_zero_only
    def save(self) -> None:
        if not self.history:
            return
        payload = {
            "curves": self.history,
            "n_points": {k: len(v) for k, v in self.history.items()},
        }
        (self._save_dir / "training_curves.json").write_text(
            json.dumps(payload, separators=(",", ":"))
        )

    @rank_zero_only
    def finalize(self, status: str) -> None:
        self.save()


def train_fold(
    model: pl.LightningModule,
    dataset: GraphDataset,
    fold: FoldIndices,
    output_dir: Path,
    config: TrainingConfig = None,
    scratch_dir=None,
) -> TrainingResult:
    """
    Train a model on a single fold.
    
    Uses PyTorch Lightning with:
    - EarlyStopping on validation loss
    - ModelCheckpoint to save best model
    - JSONLogger for training history
    
    Args:
        model: The model to train (must be a LightningModule).
        dataset: GraphDataset containing all graphs.
        fold: FoldIndices specifying train/val/test splits.
        output_dir: Directory to save checkpoints and logs.
        config: TrainingConfig with hyperparameters.
        
    Returns:
        TrainingResult with paths to checkpoints and training history.
    """
    if config is None:
        config = TrainingConfig()
    
    output_dir = Path(output_dir)
    fold_dir = output_dir / f"fold_{fold.fold_idx}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    # Checkpoints go to scratch (off the home quota); fall back to home if unset.
    ckpt_dir = (Path(scratch_dir) / f"fold_{fold.fold_idx}") if scratch_dir else fold_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    data_module = GraphDataModule(dataset, fold)
    data_module.setup()  # Load graphs for stats computation

    # Normalization stats come from the training graphs only.
    stats = compute_normalization_stats(
        data_module.train_graphs,
        model.region_input_indices,
        model.variant_input_indices,
        edge_indices=getattr(model, "edge_input_indices", None),
    )
    model.set_normalization_stats(stats)

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=config.patience,
        mode="min",
        verbose=False,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="best_model",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_weights_only=True,
        verbose=False,
    )

    json_logger = JSONLogger(fold_dir)

    trainer = pl.Trainer(
        max_epochs=config.max_epochs,
        accelerator=config.accelerator,
        devices=config.devices,
        callbacks=[early_stopping, checkpoint_callback],
        logger=json_logger,
        log_every_n_steps=config.log_every_n_steps,
        accumulate_grad_batches=config.accumulate_grad_batches,
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    trainer.fit(model, data_module)

    best_checkpoint_path = checkpoint_callback.best_model_path
    if best_checkpoint_path:
        best_checkpoint_path = Path(best_checkpoint_path)

    # Training history (also written to training_curves.json by the logger)
    training_history = json_logger.history

    summary = {
        "fold_idx": fold.fold_idx,
        "best_val_loss": float(checkpoint_callback.best_model_score or 0),
        "final_epoch": trainer.current_epoch,
        "best_checkpoint": str(best_checkpoint_path) if best_checkpoint_path else None,
        "config": {
            "max_epochs": config.max_epochs,
            "patience": config.patience,
            "learning_rate": config.learning_rate,
        },
        "model_config": {
            "hidden_dim": getattr(model, 'hidden_dim', None),
            "dropout": getattr(model, 'dropout', None),
        },
    }

    with open(fold_dir / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    return TrainingResult(
        fold_idx=fold.fold_idx,
        best_checkpoint_path=best_checkpoint_path,
        best_val_loss=float(checkpoint_callback.best_model_score or float("inf")),
        final_epoch=trainer.current_epoch,
        training_history=training_history,
    )


def load_trained_model(
    model_class: type,
    checkpoint_path: Path,
    tasks: List[Task],
    **model_kwargs,
) -> pl.LightningModule:
    """
    Load a trained model from checkpoint.
    
    Args:
        model_class: The model class (e.g., VariantGAT, BaseGCN, BaseGAT, ...).
        checkpoint_path: Path to the checkpoint file.
        tasks: List of tasks (required for model initialization).
        **model_kwargs: Additional arguments for model initialization.
        
    Returns:
        Loaded model with trained weights.
    """
    model = model_class.load_from_checkpoint(
        checkpoint_path,
        tasks=tasks,
        **model_kwargs,
    )
    return model

