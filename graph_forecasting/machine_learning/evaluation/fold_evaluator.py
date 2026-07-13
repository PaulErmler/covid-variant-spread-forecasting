"""
Fold evaluator for running models and saving results.

This module provides the FoldEvaluator class for evaluating models
on cross-validation folds and saving predictions, targets, and metrics.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

import torch
from torch_geometric.data import HeteroData

from ..tasks import Task
from ..data import GraphDataset
from .expanding_window import FoldIndices
from ..config import TASK_TYPE_LINK_PREDICTION, TASK_TYPE_NODE_PREDICTION, TASK_TYPE_EDGE_ATTRIBUTE
from ..metrics import create_metrics


@dataclass
class FoldResult:
    """
    Results from evaluating a model on a single fold.
    
    Attributes:
        fold_idx: Index of the fold.
        predictions: Dictionary mapping task name to list of prediction tensors
            (one per test graph, since graphs may have different node counts).
        targets: Dictionary mapping task name to list of target tensors.
        masks: Dictionary mapping task name to list of mask tensors (or None).
        metrics: Dictionary with structure:
            {task_name: {"overall": {...}, "per_horizon": {0: {...}, 1: {...}, ...},
                         "per_element": {"element_0": {...}, ...}}}
        test_dates: List of date strings for test graphs.
        train_dates: List of date strings for training graphs.
        val_dates: List of date strings for validation graphs.
        element_metadata: Dictionary mapping task name to element metadata
            (node IDs, names, types for node tasks; region/variant info for edge tasks).
        per_element_errors: Dictionary mapping task name to list of error tensors
            (raw prediction errors per element for each test graph).
    """
    fold_idx: int
    predictions: Dict[str, List[torch.Tensor]]
    targets: Dict[str, List[torch.Tensor]]
    masks: Dict[str, Optional[List[torch.Tensor]]]
    metrics: Dict[str, Dict[str, Any]]  # Nested structure with overall, per_horizon, per_element
    test_dates: List[str] = field(default_factory=list)
    train_dates: List[str] = field(default_factory=list)
    val_dates: List[str] = field(default_factory=list)
    element_metadata: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    per_element_errors: Dict[str, List[torch.Tensor]] = field(default_factory=dict)
    # Current target value per test graph (MDA baseline; node tasks). [N, F] per graph.
    currents: Dict[str, List[Optional[torch.Tensor]]] = field(default_factory=dict)


class FoldEvaluator:
    """
    Evaluator for running models on cross-validation folds.
    
    Handles:
    - Running model predictions on test set graphs
    - Computing metrics using the task's configured metrics
    - Saving predictions, targets, and metrics to disk
    
    Attributes:
        model: The model to evaluate (must have forward() method).
        tasks: List of Task objects defining what to evaluate.
        output_dir: Directory to save results.
    
    Example:
        >>> evaluator = FoldEvaluator(model, tasks, output_dir=Path("artifacts/runs/exp1"))
        >>> for fold in expanding_window:
        ...     result = evaluator.evaluate_fold(dataset, fold)
        ...     evaluator.save_results(result)
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        tasks: List[Task],
        output_dir: Path,
        gap: Optional[int] = None,
        scratch_dir=None,
    ):
        """
        Initialize the fold evaluator.
        
        Args:
            model: Model to evaluate (must implement forward(HeteroData)).
            tasks: List of Task objects for evaluation.
            output_dir: Directory to save results (will be created if needed).
            gap: Gap between validation and test sets in the cross-validation scheme.
                If provided, validates that gap >= max(horizons) for all tasks
                to prevent data leakage.
        
        Raises:
            ValueError: If gap is provided and is less than the maximum horizon
                across all tasks.
        """
        self.model = model
        self.tasks = tasks
        self.task_dict = {task.name: task for task in tasks}
        self.output_dir = Path(output_dir)
        self.scratch_dir = Path(scratch_dir) if scratch_dir else None
        self.gap = gap
        
        # Validate gap against task horizons to prevent data leakage
        assert gap is not None, "Gap must be provided to prevent data leakage"
        max_horizon = max(
            max(task.config.horizons) for task in tasks
        )
        if gap < max_horizon:
            raise ValueError(
                f"Gap ({gap}) must be >= maximum horizon ({max_horizon}) across all tasks "
                f"to prevent data leakage. Validation predictions would overlap with test targets."
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def evaluate_fold(
        self,
        dataset: GraphDataset,
        fold: FoldIndices,
    ) -> FoldResult:
        """
        Evaluate the model on a single fold.
        
        Computes metrics at multiple levels:
        - Overall metrics (across all horizons)
        - Per-horizon metrics
        - Per-column metrics
        - Per-element metrics (per node for node tasks, per region-variant for edge tasks)
        
        Also stores:
        - Element metadata (node IDs, names, types)
        - Per-element errors (raw prediction errors)
        
        Args:
            dataset: GraphDataset containing all graphs.
            fold: FoldIndices specifying train/val/test splits.
        
        Returns:
            FoldResult with predictions, targets, metrics, element_metadata, and per_element_errors.
        """
        test_graphs = dataset.get_slice(fold.test)
        test_dates = dataset.dates[fold.test]
        train_dates = dataset.dates[fold.train]
        val_dates = dataset.dates[fold.val]

        all_predictions: Dict[str, List[torch.Tensor]] = {
            task.name: [] for task in self.tasks
        }
        all_targets: Dict[str, List[torch.Tensor]] = {
            task.name: [] for task in self.tasks
        }
        all_masks: Dict[str, List[Optional[torch.Tensor]]] = {
            task.name: [] for task in self.tasks
        }
        all_first_time_masks: Dict[str, List[Optional[torch.Tensor]]] = {
            task.name: [] for task in self.tasks
        }
        all_element_errors: Dict[str, List[torch.Tensor]] = {
            task.name: [] for task in self.tasks
        }
        # Current target-column value at the source date (MDA baseline, node tasks).
        all_currents: Dict[str, List[Optional[torch.Tensor]]] = {
            task.name: [] for task in self.tasks
        }
        
        # Same structure across graphs for a fixed node set, so read once.
        element_metadata: Dict[str, Dict[str, Any]] = {}

        self.model.eval()

        # Link-prediction tasks default to training mode, in which get_mask()
        # returns a negative-sampling subset. GNN models flip this off in their
        # validation hook, but model-agnostic baselines (e.g. persistence) do
        # not — so without this the baseline would be scored over a sampled
        # negative subset while GNNs use the full grid, making comparisons
        # apples-to-oranges. Force eval mode here so every model is evaluated
        # over the full region×variant grid.
        for task in self.tasks:
            if task.task_type == TASK_TYPE_LINK_PREDICTION and hasattr(task, "set_training_mode"):
                task.set_training_mode(False)

        with torch.no_grad():
            for graph_idx, graph in enumerate(test_graphs):
                predictions = self.model(graph)

                for task in self.tasks:
                    pred = predictions[task.name]
                    target = task.get_targets(graph)
                    mask = task.get_mask(graph)
                    
                    # Move tensors to CPU for evaluation (model may have run on GPU)
                    pred = pred.cpu()
                    target = target.cpu()
                    if mask is not None:
                        mask = mask.cpu()
                    
                    if graph_idx == 0:
                        element_metadata[task.name] = self._extract_element_metadata(graph, task)

                    # Broadcast mask to target shape, e.g. node prediction
                    # [num_nodes] -> [num_nodes, num_horizons, num_features]
                    if mask is not None and mask.dim() < target.dim():
                        while mask.dim() < target.dim():
                            mask = mask.unsqueeze(-1)
                        mask = mask.expand_as(target)

                    errors = self._compute_element_errors(pred, target, mask, task)
                    all_element_errors[task.name].append(errors)

                    all_predictions[task.name].append(pred)
                    all_targets[task.name].append(target)
                    all_masks[task.name].append(mask)

                    # Current target value at the source date -> MDA baseline (node tasks).
                    current = None
                    if task.task_type == TASK_TYPE_NODE_PREDICTION:
                        col_idx = getattr(task, "_column_indices", None)
                        if col_idx is not None:
                            current = graph[task.config.target_node_type].x[:, col_idx].cpu()
                    all_currents[task.name].append(current)
                    
                    first_time_mask = None
                    if task.task_type == TASK_TYPE_LINK_PREDICTION:
                        first_time_mask = task.get_first_time_edge_mask(graph)
                        # Expand to target shape [num_regions, num_variants, num_horizons]
                        first_time_mask = first_time_mask.unsqueeze(-1).expand_as(target)
                        first_time_mask = first_time_mask.cpu()
                    all_first_time_masks[task.name].append(first_time_mask)
        
        # Compute metrics at every scope: overall, per-horizon, per-column,
        # per-horizon-column, per-element.
        all_metrics = {}
        
        for task in self.tasks:
            task_metrics = {
                "overall": {},
                "per_horizon": {},
                "per_column": {},
                "per_horizon_column": {},
                "per_element_column_horizon": {},
                "per_element_horizon": {},
            }
            horizons = task.config.horizons
            metric_names = task.config.metrics
            target_columns = task.config.target_columns
            
            horizon_dim = self._get_horizon_dim(task)
            column_dim = self._get_column_dim(task)
            has_columns = column_dim is not None and len(target_columns) > 0

            element_dim = self._get_element_dim(task)
            num_elements = self._get_num_elements(task, all_predictions[task.name][0])
            
            # For link prediction, predictions are raw logits (BCE-with-logits,
            # no sigmoid), so every classification metric must binarise at 0.0
            # (logit > 0 ⇔ prob > 0.5). Applied to ALL metric scopes below
            # (overall / per-horizon / per-column / per-element) so they stay
            # consistent. For other tasks no special threshold is needed.
            metric_kwargs = {}
            if task.task_type == TASK_TYPE_LINK_PREDICTION:
                metric_kwargs = {'threshold': 0.0}

            overall_metrics = create_metrics(metric_names, **metric_kwargs)

            horizon_metrics = {h: create_metrics(metric_names, **metric_kwargs) for h in range(len(horizons))}

            if has_columns:
                column_metrics = {col: create_metrics(metric_names, **metric_kwargs) for col in target_columns}
                horizon_column_metrics = {
                    h: {col: create_metrics(metric_names, **metric_kwargs) for col in target_columns}
                    for h in range(len(horizons))
                }
            
            # Per-element metrics: classification for link prediction (logits
            # thresholded at 0.0), regression otherwise.
            if task.task_type == TASK_TYPE_LINK_PREDICTION:
                element_metric_names = [m for m in metric_names if m in (
                    'accuracy', 'precision', 'recall',
                    'edge_accuracy', 'edge_precision', 'edge_recall', 'edge_f1', 'edge_mcc'
                )]
                if not element_metric_names:
                    element_metric_names = ['accuracy']
            else:
                element_metric_names = [m for m in metric_names if m in ('mse', 'mae')]
                if not element_metric_names:
                    element_metric_names = ['mae']
            
            # For tasks WITH columns: per_element_column_horizon
            if has_columns:
                element_column_horizon_metrics = {
                    elem_idx: {
                        col: {
                            h: create_metrics(element_metric_names, **metric_kwargs)
                            for h in range(len(horizons))
                        }
                        for col in target_columns
                    }
                    for elem_idx in range(num_elements)
                }
            else:
                element_column_horizon_metrics = {}
            
            # For tasks WITHOUT columns (like link prediction): per_element_horizon
            if not has_columns:
                element_horizon_metrics = {
                    elem_idx: {
                        h: create_metrics(element_metric_names, **metric_kwargs)
                        for h in range(len(horizons))
                    }
                    for elem_idx in range(num_elements)
                }
            else:
                element_horizon_metrics = {}
            
            for graph_idx in range(len(all_predictions[task.name])):
                pred = all_predictions[task.name][graph_idx]
                target = all_targets[task.name][graph_idx]
                mask = all_masks[task.name][graph_idx]
                first_time_mask = all_first_time_masks[task.name][graph_idx]
                
                self._update_metrics(overall_metrics, pred, target, mask, first_time_mask)

                for h_idx in range(len(horizons)):
                    pred_h = self._slice_horizon(pred, h_idx, horizon_dim)
                    target_h = self._slice_horizon(target, h_idx, horizon_dim)
                    mask_h = self._slice_horizon(mask, h_idx, horizon_dim) if mask is not None else None
                    ftm_h = self._slice_horizon(first_time_mask, h_idx, horizon_dim) if first_time_mask is not None else None
                    
                    self._update_metrics(horizon_metrics[h_idx], pred_h, target_h, mask_h, ftm_h)

                    if has_columns:
                        # Column dim drops by one after slicing the horizon.
                        col_dim_after_h = column_dim - 1 if column_dim > horizon_dim else column_dim
                        for c_idx, col_name in enumerate(target_columns):
                            pred_hc = self._slice_column(pred_h, c_idx, col_dim_after_h)
                            target_hc = self._slice_column(target_h, c_idx, col_dim_after_h)
                            mask_hc = self._slice_column(mask_h, c_idx, col_dim_after_h) if mask_h is not None and mask_h.dim() > 1 else mask_h
                            ftm_hc = self._slice_column(ftm_h, c_idx, col_dim_after_h) if ftm_h is not None and ftm_h.dim() > 1 else ftm_h
                            self._update_metrics(horizon_column_metrics[h_idx][col_name], 
                                                pred_hc, target_hc, mask_hc, ftm_hc)
                
                # Per-column metrics across all horizons.
                if has_columns:
                    for c_idx, col_name in enumerate(target_columns):
                        pred_c = self._slice_column(pred, c_idx, column_dim)
                        target_c = self._slice_column(target, c_idx, column_dim)
                        mask_c = self._slice_column(mask, c_idx, column_dim) if mask is not None and mask.dim() > column_dim else mask
                        ftm_c = self._slice_column(first_time_mask, c_idx, column_dim) if first_time_mask is not None and first_time_mask.dim() > column_dim else first_time_mask
                        self._update_metrics(column_metrics[col_name], pred_c, target_c, mask_c, ftm_c)
                
                # Per-element-column-horizon metrics (tasks WITH columns).
                if element_column_horizon_metrics:
                    for elem_idx in range(num_elements):
                        pred_elem = self._slice_element(pred, elem_idx, element_dim, task)
                        target_elem = self._slice_element(target, elem_idx, element_dim, task)
                        mask_elem = self._slice_element(mask, elem_idx, element_dim, task) if mask is not None else None

                        # After element slice, node-task shape is [num_horizons, num_columns].
                        for h_idx in range(len(horizons)):
                            pred_elem_h = pred_elem.select(0, h_idx) if pred_elem.dim() > 0 else pred_elem
                            target_elem_h = target_elem.select(0, h_idx) if target_elem.dim() > 0 else target_elem
                            mask_elem_h = mask_elem.select(0, h_idx) if mask_elem is not None and mask_elem.dim() > 0 else mask_elem

                            for c_idx, col_name in enumerate(target_columns):
                                pred_elem_hc = pred_elem_h.select(0, c_idx) if pred_elem_h.dim() > 0 else pred_elem_h
                                target_elem_hc = target_elem_h.select(0, c_idx) if target_elem_h.dim() > 0 else target_elem_h
                                mask_elem_hc = mask_elem_h.select(0, c_idx) if mask_elem_h is not None and mask_elem_h.dim() > 0 else mask_elem_h
                                
                                self._update_metrics(
                                    element_column_horizon_metrics[elem_idx][col_name][h_idx],
                                    pred_elem_hc, target_elem_hc, mask_elem_hc, None
                                )
                
                # Per-element-horizon metrics (tasks WITHOUT columns, e.g. link prediction).
                if element_horizon_metrics:
                    for elem_idx in range(num_elements):
                        pred_elem = self._slice_element(pred, elem_idx, element_dim, task)
                        target_elem = self._slice_element(target, elem_idx, element_dim, task)
                        mask_elem = self._slice_element(mask, elem_idx, element_dim, task) if mask is not None else None

                        # After element slice, link-prediction shape is [num_horizons].
                        for h_idx in range(len(horizons)):
                            pred_elem_h = pred_elem.select(0, h_idx) if pred_elem.dim() > 0 else pred_elem
                            target_elem_h = target_elem.select(0, h_idx) if target_elem.dim() > 0 else target_elem
                            mask_elem_h = mask_elem.select(0, h_idx) if mask_elem is not None and mask_elem.dim() > 0 else mask_elem
                            
                            self._update_metrics(
                                element_horizon_metrics[elem_idx][h_idx],
                                pred_elem_h, target_elem_h, mask_elem_h, None
                            )
            
            for metric in overall_metrics:
                result = metric.compute()
                for k, v in result.items():
                    task_metrics["overall"][k] = v

            for h_idx in range(len(horizons)):
                task_metrics["per_horizon"][horizons[h_idx]] = {}
                for metric in horizon_metrics[h_idx]:
                    result = metric.compute()
                    for k, v in result.items():
                        task_metrics["per_horizon"][horizons[h_idx]][k] = v

            if has_columns:
                for col_name in target_columns:
                    task_metrics["per_column"][col_name] = {}
                    for metric in column_metrics[col_name]:
                        result = metric.compute()
                        for k, v in result.items():
                            task_metrics["per_column"][col_name][k] = v

                for h_idx in range(len(horizons)):
                    task_metrics["per_horizon_column"][horizons[h_idx]] = {}
                    for col_name in target_columns:
                        task_metrics["per_horizon_column"][horizons[h_idx]][col_name] = {}
                        for metric in horizon_column_metrics[h_idx][col_name]:
                            result = metric.compute()
                            for k, v in result.items():
                                task_metrics["per_horizon_column"][horizons[h_idx]][col_name][k] = v
            
            if element_column_horizon_metrics:
                for elem_idx in range(num_elements):
                    elem_key = self._get_element_key(elem_idx, task, element_metadata.get(task.name, {}))
                    task_metrics["per_element_column_horizon"][elem_key] = {}
                    for col_name in target_columns:
                        task_metrics["per_element_column_horizon"][elem_key][col_name] = {}
                        for h_idx in range(len(horizons)):
                            task_metrics["per_element_column_horizon"][elem_key][col_name][horizons[h_idx]] = {}
                            for metric in element_column_horizon_metrics[elem_idx][col_name][h_idx]:
                                result = metric.compute()
                                for k, v in result.items():
                                    task_metrics["per_element_column_horizon"][elem_key][col_name][horizons[h_idx]][k] = v
            
            if element_horizon_metrics:
                for elem_idx in range(num_elements):
                    elem_key = self._get_element_key(elem_idx, task, element_metadata.get(task.name, {}))
                    task_metrics["per_element_horizon"][elem_key] = {}
                    for h_idx in range(len(horizons)):
                        task_metrics["per_element_horizon"][elem_key][horizons[h_idx]] = {}
                        for metric in element_horizon_metrics[elem_idx][h_idx]:
                            result = metric.compute()
                            for k, v in result.items():
                                task_metrics["per_element_horizon"][elem_key][horizons[h_idx]][k] = v
            
            # Mean Directional Accuracy (node tasks): did we predict the direction of
            # change vs the current value? Needs the baseline, so computed here over
            # overall + per-horizon.
            currents = all_currents[task.name]
            if currents and all(c is not None for c in currents):
                self._inject_mda(task_metrics, horizons, horizon_dim,
                                 all_predictions[task.name], all_targets[task.name],
                                 all_masks[task.name], currents)

            all_metrics[task.name] = task_metrics

        # Store predictions/targets as lists
        final_predictions = {task.name: all_predictions[task.name] for task in self.tasks}
        final_targets = {task.name: all_targets[task.name] for task in self.tasks}
        final_masks = {}
        
        for task in self.tasks:
            masks = all_masks[task.name]
            if all(m is None for m in masks):
                final_masks[task.name] = None
            else:
                processed_masks = []
                for m, t in zip(masks, all_targets[task.name]):
                    if m is None:
                        processed_masks.append(torch.ones_like(t, dtype=torch.bool))
                    else:
                        processed_masks.append(m)
                final_masks[task.name] = processed_masks
        
        return FoldResult(
            fold_idx=fold.fold_idx,
            predictions=final_predictions,
            targets=final_targets,
            masks=final_masks,
            metrics=all_metrics,
            test_dates=list(test_dates),
            train_dates=list(train_dates),
            val_dates=list(val_dates),
            element_metadata=element_metadata,
            per_element_errors=all_element_errors,
            currents={task.name: all_currents[task.name] for task in self.tasks},
        )
    
    def _extract_element_metadata(
        self,
        graph: HeteroData,
        task: Task,
    ) -> Dict[str, Any]:
        """
        Extract element metadata (node/edge identifiers) from graph based on task type.
        
        For node prediction tasks:
            - region nodes: region_codes, region_types, region_names
            - variant nodes: variant_ids, variant_exists
        
        For link/edge prediction tasks:
            - region-variant pairs: region_codes, region_types, variant_ids
        
        Args:
            graph: HeteroData graph object.
            task: Task to extract metadata for.
        
        Returns:
            Dictionary with element identifiers and metadata.
        """
        metadata = {}
        
        if task.task_type == TASK_TYPE_NODE_PREDICTION:
            target_node_type = task.config.target_node_type
            
            if target_node_type == "region":
                metadata["node_type"] = "region"
                metadata["element_ids"] = list(range(graph["region"].num_nodes))
                
                # These are always set by graph_builder
                metadata["region_codes"] = graph["region"].region_codes
                metadata["region_types"] = graph["region"].region_types
                    
            elif target_node_type == "variant":
                metadata["node_type"] = "variant"
                metadata["element_ids"] = list(range(graph["variant"].num_nodes))
                
                # These are always set by graph_builder for variant nodes
                metadata["variant_ids"] = graph["variant"].variant_ids
                metadata["variant_exists"] = graph["variant"].variant_exists.tolist()
        
        elif task.task_type in {TASK_TYPE_LINK_PREDICTION, TASK_TYPE_EDGE_ATTRIBUTE}:
            metadata["element_type"] = "edge"
            metadata["num_regions"] = graph["region"].num_nodes
            metadata["num_variants"] = graph["variant"].num_nodes
            metadata["num_elements"] = metadata["num_regions"] * metadata["num_variants"]
            
            # Always available from graph_builder
            metadata["region_codes"] = graph["region"].region_codes
            metadata["region_types"] = graph["region"].region_types
            metadata["variant_ids"] = graph["variant"].variant_ids
        
        return metadata
    
    def _compute_element_errors(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor],
        task: Task,
    ) -> torch.Tensor:
        """
        Compute per-element errors (difference between prediction and target).
        
        Args:
            pred: Predictions tensor.
            target: Targets tensor.
            mask: Optional validity mask.
            task: Task for context.
        
        Returns:
            Error tensor with same shape as predictions.
        """
        # Link prediction emits logits
        if task.task_type == TASK_TYPE_LINK_PREDICTION:
            errors = torch.sigmoid(pred) - target
        else:
            errors = pred - target

        # Apply mask: set masked elements to NaN for later filtering
        if mask is not None:
            mask = mask.bool()
            errors = errors.clone()
            errors[~mask] = float('nan')
        
        return errors

    def _get_horizon_dim(self, task: Task) -> int:
        """Get the dimension index for horizons based on task type."""
        if task.task_type == TASK_TYPE_NODE_PREDICTION:
            # Shape: [num_nodes, num_horizons, num_features]
            return 1
        elif task.task_type == TASK_TYPE_LINK_PREDICTION:
            # Shape: [num_regions, num_variants, num_horizons]
            return 2
        elif task.task_type == TASK_TYPE_EDGE_ATTRIBUTE:
            # Shape: [num_regions, num_variants, num_horizons, num_features]
            return 2
        else:
            return 1
    
    def _get_column_dim(self, task: Task) -> Optional[int]:
        """Get the dimension index for columns (features) based on task type."""
        if task.task_type == TASK_TYPE_NODE_PREDICTION:
            # Shape: [num_nodes, num_horizons, num_features]
            return 2
        elif task.task_type == TASK_TYPE_LINK_PREDICTION:
            # Shape: [num_regions, num_variants, num_horizons] - no column dim
            return None
        elif task.task_type == TASK_TYPE_EDGE_ATTRIBUTE:
            # Shape: [num_regions, num_variants, num_horizons, num_features]
            return 3
        else:
            return None
    
    def _get_element_dim(self, task: Task) -> int:
        """
        Get the dimension index for elements (nodes or edges) based on task type.
        
        For node prediction: element = node (dim 0)
        For link/edge prediction: element = (region, variant) pair (dims 0 and 1)
        """
        # Element dimension is always 0 for simple slicing
        # For edge tasks, we'll handle the 2D (region, variant) indexing specially
        return 0
    
    def _get_num_elements(self, task: Task, sample_tensor: torch.Tensor) -> int:
        """Get the total number of elements (nodes or edges) for this task."""
        if task.task_type == TASK_TYPE_NODE_PREDICTION:
            # Shape: [num_nodes, num_horizons, num_features]
            return sample_tensor.shape[0]
        elif task.task_type in {TASK_TYPE_LINK_PREDICTION, TASK_TYPE_EDGE_ATTRIBUTE}:
            # Shape: [num_regions, num_variants, ...] - total elements = num_regions * num_variants
            return sample_tensor.shape[0] * sample_tensor.shape[1]
        else:
            return sample_tensor.shape[0]
    
    def _slice_element(
        self,
        tensor: Optional[torch.Tensor],
        elem_idx: int,
        element_dim: int,
        task: Task,
    ) -> Optional[torch.Tensor]:
        """
        Slice tensor to get a specific element (node or edge).
        
        For node prediction: returns tensor[elem_idx, ...]
        For edge prediction: converts flat elem_idx to (region_idx, variant_idx) and returns tensor[r, v, ...]
        """
        if tensor is None:
            return None
        
        if task.task_type == TASK_TYPE_NODE_PREDICTION:
            return tensor[elem_idx]
        elif task.task_type in {TASK_TYPE_LINK_PREDICTION, TASK_TYPE_EDGE_ATTRIBUTE}:
            # Convert flat index to (region, variant) pair
            num_variants = tensor.shape[1]
            region_idx = elem_idx // num_variants
            variant_idx = elem_idx % num_variants
            return tensor[region_idx, variant_idx]
        else:
            return tensor[elem_idx]
    
    def _get_element_key(
        self,
        elem_idx: int,
        task: Task,
        metadata: Dict[str, Any],
    ) -> str:
        """
        Get a descriptive key for an element based on its index and metadata.
        
        For node prediction: uses node ID or index
        For edge prediction: uses (region_code, variant_id) or indices
        """
        if task.task_type == TASK_TYPE_NODE_PREDICTION:
            target_node_type = task.config.target_node_type
            
            if target_node_type == "region":
                if "region_codes" in metadata and elem_idx < len(metadata["region_codes"]):
                    region_code = metadata["region_codes"][elem_idx]
                    region_type = metadata.get("region_types", [None] * len(metadata["region_codes"]))[elem_idx]
                    if region_type:
                        return f"{region_type}_{region_code}"
                    return f"region_{region_code}"
                return f"node_{elem_idx}"
            
            elif target_node_type == "variant":
                if "variant_ids" in metadata and elem_idx < len(metadata["variant_ids"]):
                    return metadata["variant_ids"][elem_idx]
                return f"variant_{elem_idx}"
        
        elif task.task_type in {TASK_TYPE_LINK_PREDICTION, TASK_TYPE_EDGE_ATTRIBUTE}:
            num_variants = metadata.get("num_variants", 1)
            region_idx = elem_idx // num_variants
            variant_idx = elem_idx % num_variants
            
            region_key = f"r{region_idx}"
            variant_key = f"v{variant_idx}"
            
            if "region_codes" in metadata and region_idx < len(metadata["region_codes"]):
                region_key = str(metadata["region_codes"][region_idx])
            if "variant_ids" in metadata and variant_idx < len(metadata["variant_ids"]):
                variant_key = metadata["variant_ids"][variant_idx]
            
            return f"{region_key}_{variant_key}"
        
        return f"element_{elem_idx}"
    
    def _slice_horizon(
        self,
        tensor: Optional[torch.Tensor],
        h_idx: int,
        horizon_dim: int,
    ) -> Optional[torch.Tensor]:
        """Slice tensor to get a specific horizon."""
        if tensor is None:
            return None
        return tensor.select(horizon_dim, h_idx)
    
    def _slice_column(
        self,
        tensor: Optional[torch.Tensor],
        c_idx: int,
        column_dim: int,
    ) -> Optional[torch.Tensor]:
        """Slice tensor to get a specific column (feature)."""
        if tensor is None:
            return None
        return tensor.select(column_dim, c_idx)
    
    def _update_metrics(
        self,
        metrics: List,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor],
        first_time_mask: Optional[torch.Tensor],
    ) -> None:
        """
        Update a list of metrics with predictions and targets.
        
        Args:
            metrics: List of metrics to update.
            pred: Predictions tensor.
            target: Targets tensor.
            mask: Optional validity mask.
            first_time_mask: Optional mask for first-time edges (used by FirstTime* metrics).
        """
        for metric in metrics:
            # Pass first_time_mask as kwarg; only FirstTime* metrics use it
            metric.update(pred, target, mask=mask, first_time_mask=first_time_mask)

    def _inject_mda(self, task_metrics, horizons, horizon_dim, preds, targets, masks, currents):
        """Add Mean Directional Accuracy to task_metrics['overall'] + each per-horizon dict.

        MDA = mean(sign(pred - current) == sign(target - current)) over the test
        graphs, where `current` is the target column's value at the source date.
        """
        def _acc(pred, targ, cur, m):
            match = torch.sign(pred - cur) == torch.sign(targ - cur)
            match = match[m.bool()] if m is not None else match.reshape(-1)
            return float(match.sum().item()), int(match.numel())

        c_sum = c_n = 0.0
        for pred, targ, m, cur in zip(preds, targets, masks, currents):
            s, n = _acc(pred, targ, cur.unsqueeze(horizon_dim), m)  # broadcast over horizon
            c_sum += s; c_n += n
        if c_n:
            task_metrics["overall"]["mda"] = c_sum / c_n

        for h_idx, h in enumerate(horizons):
            h_sum = h_n = 0.0
            for pred, targ, m, cur in zip(preds, targets, masks, currents):
                pred_h = self._slice_horizon(pred, h_idx, horizon_dim)
                targ_h = self._slice_horizon(targ, h_idx, horizon_dim)
                m_h = self._slice_horizon(m, h_idx, horizon_dim) if m is not None else None
                s, n = _acc(pred_h, targ_h, cur, m_h)  # cur is [N, F], matches sliced pred
                h_sum += s; h_n += n
            if h_n:
                task_metrics["per_horizon"].setdefault(h, {})["mda"] = h_sum / h_n
    
    def save_results(self, result: FoldResult) -> Path:
        """
        Save fold results to disk.
        
        Creates a subdirectory for the fold containing:
        - predictions.pt: Dict of task_name -> list of tensors (one per test graph)
        - targets.pt: Dict of task_name -> list of tensors (one per test graph)
        - metrics.json: JSON dict of metrics per task (including per-element metrics)
        - fold_info.json: Metadata about the fold
        - element_metadata.json: Node/edge identifiers (IDs, names, types)
        - per_element_errors.pt: Raw errors per element for each test graph
        
        Note: We save lists of tensors rather than stacked tensors because
        different graphs may have different numbers of nodes (especially variants).
        
        Args:
            result: FoldResult to save.
        
        Returns:
            Path to the fold directory.
        """
        fold_dir = self.output_dir / f"fold_{result.fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        # HOME (vital, small): the tensors the viz consumes + slim metrics + metadata.
        torch.save(result.predictions, fold_dir / "predictions.pt")
        torch.save(result.targets, fold_dir / "targets.pt")
        # Current baseline per test graph -> lets the viz compute per-region / per-date MDA.
        if any(c is not None for cs in result.currents.values() for c in cs):
            torch.save(result.currents, fold_dir / "currents.pt")

        # Slim metrics: drop the per-element blocks (huge, write-only — the viz
        # recomputes per-element from predictions/targets). Full metrics -> scratch.
        _HEAVY = ("per_element_horizon", "per_element_column_horizon")
        slim_metrics = {
            task: {k: v for k, v in m.items() if k not in _HEAVY}
            for task, m in result.metrics.items()
        }
        with open(fold_dir / "metrics.json", "w") as f:
            json.dump(slim_metrics, f, indent=2)

        if result.element_metadata:
            with open(fold_dir / "element_metadata.json", "w") as f:
                json.dump(self._make_json_serializable(result.element_metadata), f, indent=2)

        fold_info = {
            "fold_idx": result.fold_idx,
            "test_dates": result.test_dates,
            "train_dates": result.train_dates,
            "val_dates": result.val_dates,
            "num_test_graphs": len(result.test_dates),
            "num_train_graphs": len(result.train_dates),
            "num_val_graphs": len(result.val_dates),
            "tasks": [task.name for task in self.tasks],
            "saved_at": datetime.now().isoformat(),
        }
        with open(fold_dir / "fold_info.json", "w") as f:
            json.dump(fold_info, f, indent=2)

        # SCRATCH (heavy, temporary): full metrics (incl. per-element), errors, masks.
        if self.scratch_dir is not None:
            scratch_fold_dir = self.scratch_dir / f"fold_{result.fold_idx}"
            scratch_fold_dir.mkdir(parents=True, exist_ok=True)
            with open(scratch_fold_dir / "metrics.json", "w") as f:
                json.dump(result.metrics, f, indent=2)
            if result.per_element_errors:
                torch.save(result.per_element_errors, scratch_fold_dir / "per_element_errors.pt")
            if any(m is not None for m in result.masks.values()):
                torch.save(result.masks, scratch_fold_dir / "masks.pt")

        return fold_dir
    
    def _make_json_serializable(self, obj: Any) -> Any:
        """
        Convert an object to a JSON-serializable format.
        
        Handles common non-serializable types like torch tensors, numpy arrays, etc.
        """
        if isinstance(obj, dict):
            return {k: self._make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_json_serializable(v) for v in obj]
        elif isinstance(obj, torch.Tensor):
            return obj.tolist()
        elif hasattr(obj, 'tolist'):  # numpy arrays
            return obj.tolist()
        elif hasattr(obj, 'item'):  # numpy scalars
            return obj.item()
        else:
            return obj
    
    def save_run_config(self, config: Dict[str, Any]) -> Path:
        """
        Save overall run configuration.
        
        Args:
            config: Dictionary with run configuration.
        
        Returns:
            Path to the config file.
        """
        config_path = self.output_dir / "run_config.json"
        
        # Add metadata
        config["saved_at"] = datetime.now().isoformat()
        config["tasks"] = [
            {
                "name": task.name,
                "type": task.task_type,
                "metrics": task.config.metrics,
                "horizons": task.config.horizons,
            }
            for task in self.tasks
        ]
        
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        return config_path


def create_run_id(prefix: str = "run") -> str:
    """
    Create a unique run ID based on timestamp.
    
    Args:
        prefix: Prefix for the run ID.
    
    Returns:
        Run ID string like "run_20231215_143022".
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}"

