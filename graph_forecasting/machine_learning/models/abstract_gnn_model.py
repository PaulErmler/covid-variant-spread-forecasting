"""
Root abstract class for the GNN model hierarchy.

Holds the methods that are identical across both the homogeneous (region-only)
and the heterogeneous (region + variant + edge) families:
- multi-task loss aggregation
- per-task metric logging at the end of a validation epoch
- the Lightning predict_step hook

Concrete subclasses are layered as:

    AbstractGNNModel                       (this module)
    ├── AbstractRegionGNN                  (region-only homogeneous family)
    │   ├── AbstractRegionGNN_Snapshot     -- single-snapshot forward
    │   └── AbstractRegionGNN_LSTM         -- temporal forward
    └── AbstractVariantGAT                 (heterogeneous multi-task family)

Subclasses still own the parts that differ between the two families: task
validation, feature extraction, decoder construction, the per-step
training/validation hooks (the variant family adds link-task bookkeeping), and
of course `forward()`.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

import torch
import pytorch_lightning as pl
from torch_geometric.data import HeteroData

from ..tasks import Task
from ..training.trainer import OptimizerConfigMixin


class AbstractGNNModel(OptimizerConfigMixin, pl.LightningModule, ABC):
    """
    Common LightningModule ancestor for the region-only and hetero model families.

    Subclasses must populate `self.tasks` (and the matching `self.decoders`) before
    any training/validation/predict step runs, and must implement `forward()`.
    """

    # Populated by subclasses; declared for type checkers / IDE hints.
    tasks: List[Task]

    @abstractmethod
    def forward(self, graph: HeteroData) -> Dict[str, torch.Tensor]:
        ...

    def _compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        graph: HeteroData,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Aggregate per-task losses into a scalar total plus a per-task breakdown.

        Args:
            predictions: Dict mapping task name -> prediction tensor (whatever shape
                the matching task expects).
            graph: HeteroData object the predictions were produced from; passed back
                to each task so it can extract targets/masks itself.

        Returns:
            (total_loss, per_task_losses). The total is the sum of every task's
            individual loss; per-task losses are returned for logging.
        """
        total_loss = torch.tensor(0.0, device=self.device)
        per_task_losses: Dict[str, torch.Tensor] = {}

        for task in self.tasks:
            pred = predictions[task.name]
            target = task.get_targets(graph).to(self.device)
            mask = task.get_mask(graph)
            if mask is not None:
                mask = mask.to(self.device)

            loss = task.compute_loss(pred, target, mask, graph=graph)
            per_task_losses[task.name] = loss
            total_loss = total_loss + loss

        return total_loss, per_task_losses

    def on_validation_epoch_end(self) -> None:
        """
        Compute and log every task's accumulated metrics at the end of a validation
        epoch. Each metric is logged as `val_<task_name>_<metric_name>`.
        """
        for task in self.tasks:
            metrics = task.compute_metrics()
            for metric_name, value in metrics.items():
                # Metric keys come back as "task_name/metric_name"; flatten the
                # separator so Lightning's logger sees a single name.
                log_name = f'val_{metric_name.replace("/", "_")}'
                self.log(log_name, value, prog_bar=False, batch_size=1)

    def predict_step(
        self,
        batch: HeteroData,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """Lightning prediction hook: just delegates to `forward`."""
        return self(batch)
