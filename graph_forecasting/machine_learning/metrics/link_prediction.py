"""
Link prediction metrics for edge existence evaluation.

These metrics are designed for evaluating edge existence predictions,
particularly for region-variant edges in the COVID-19 prediction task.

All metrics support an optional `edge_mask` parameter to filter which
edges to evaluate. This can be used to:
- Evaluate only first-time edges (novel edges)
- Evaluate only existing edges
- Any other subset of edges

Metrics:
- EdgeAccuracy: Accuracy on edge predictions
- EdgePrecision: Precision on edge predictions
- EdgeRecall: Recall on edge predictions
- EdgeF1: F1-score on edge predictions
- EdgeMCC: Matthews Correlation Coefficient on edge predictions

All metrics use torchmetrics for reliable implementations.
"""

from typing import Dict, Optional, Tuple
import torch
import torchmetrics

from .base_metric import Metric
from ..config import (
    METRIC_EDGE_ACCURACY,
    METRIC_EDGE_PRECISION,
    METRIC_EDGE_RECALL,
    METRIC_EDGE_F1,
    METRIC_EDGE_MCC,
    METRIC_FIRST_TIME_EDGE_ACCURACY,
    METRIC_FIRST_TIME_EDGE_PRECISION,
    METRIC_FIRST_TIME_EDGE_RECALL,
    METRIC_FIRST_TIME_EDGE_F1,
    METRIC_FIRST_TIME_EDGE_MCC,
    DEFAULT_CLASSIFICATION_THRESHOLD,
)


def _count_positive_negative_edges(
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    edge_mask: Optional[torch.Tensor] = None,
) -> Tuple[int, int]:
    """
    Count positive and negative edges after applying masks.
    
    Args:
        targets: Binary ground truth (0 or 1) for edge existence.
        mask: Optional boolean mask for valid samples.
        edge_mask: Optional boolean mask to filter which edges to evaluate.
    
    Returns:
        Tuple of (num_positive_edges, num_negative_edges).
    """
    if edge_mask is not None:
        if mask is not None:
            combined_mask = mask & edge_mask
        else:
            combined_mask = edge_mask
    else:
        combined_mask = mask

    if combined_mask is not None:
        masked_targets = targets[combined_mask]
    else:
        masked_targets = targets.flatten()
    
    num_positive = (masked_targets > 0.5).sum().item()
    num_negative = (masked_targets == 0).sum().item()
    
    return num_positive, num_negative


class _EdgeMetricBase(Metric):
    """
    Base class for edge metrics using torchmetrics.
    
    This class wraps a torchmetrics metric and handles:
    - Mask combination (mask + edge_mask)
    - Edge count tracking (positive/negative edges)
    - Binary conversion of predictions
    - Standard metric interface (update, compute, reset)
    
    All edge metrics inherit from this class and just specify which
    torchmetrics metric to use.
    """
    
    def __init__(
        self,
        name: str,
        torchmetric_class,
        threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
        **torchmetric_kwargs,
    ):
        """
        Initialize edge metric.
        
        Args:
            name: Metric name.
            torchmetric_class: TorchMetrics class to use (e.g., torchmetrics.Accuracy).
            threshold: Threshold for converting predictions to binary.
            **torchmetric_kwargs: Additional arguments for the torchmetrics metric.
        """
        # Initialize attributes before calling super().__init__() 
        # because it calls reset() which needs these attributes
        self._threshold = threshold
        self._metric = torchmetric_class(**torchmetric_kwargs)
        self._num_positive_edges = 0
        self._num_negative_edges = 0
        super().__init__(name)
    
    def reset(self) -> None:
        """Reset accumulated state."""
        self._metric.reset()
        self._num_positive_edges = 0
        self._num_negative_edges = 0
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        edge_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:
        """
        Accumulate predictions for metric computation.
        
        Args:
            predictions: Model predictions for edge existence (probabilities).
            targets: Binary ground truth (0 or 1) for edge existence.
            mask: Optional boolean mask for valid samples (e.g., variant_exists).
            edge_mask: Optional boolean mask to filter which edges to evaluate.
            **kwargs: Additional parameters (ignored).
        """
        num_pos, num_neg = _count_positive_negative_edges(targets, mask, edge_mask)
        self._num_positive_edges += num_pos
        self._num_negative_edges += num_neg

        if edge_mask is not None:
            if mask is not None:
                combined_mask = mask & edge_mask
            else:
                combined_mask = edge_mask
        else:
            combined_mask = mask

        preds, targs, count = self._apply_mask(predictions, targets, combined_mask)

        if count > 0:
            binary_preds = (preds > self._threshold).long()
            binary_targs = targs.long()

            # torchmetrics metric must live on the same device as the inputs.
            device = binary_preds.device
            if hasattr(self._metric, 'to'):
                self._metric.to(device)

            self._metric.update(binary_preds, binary_targs)
    
    def compute(self) -> Dict[str, float]:
        """
        Compute metric value and return with edge counts.
        
        Returns:
            Dictionary with metric value and positive/negative edge counts.
        """
        metric_value = self._metric.compute()

        if isinstance(metric_value, torch.Tensor):
            metric_value = metric_value.item()

        result = {self.name: float(metric_value)}
        result[f"{self.name}_num_positive_edges"] = float(self._num_positive_edges)
        result[f"{self.name}_num_negative_edges"] = float(self._num_negative_edges)
        return result


class EdgeAccuracy(_EdgeMetricBase):   
    def __init__(self, threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD):
        super().__init__(
            name=METRIC_EDGE_ACCURACY,
            torchmetric_class=torchmetrics.Accuracy,
            threshold=threshold,
            task='binary',
        )


class EdgePrecision(_EdgeMetricBase):   
    def __init__(self, threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD):
        super().__init__(
            name=METRIC_EDGE_PRECISION,
            torchmetric_class=torchmetrics.Precision,
            threshold=threshold,
            task='binary',
        )


class EdgeRecall(_EdgeMetricBase): 
    def __init__(self, threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD):
        super().__init__(
            name=METRIC_EDGE_RECALL,
            torchmetric_class=torchmetrics.Recall,
            threshold=threshold,
            task='binary',
        )


class EdgeF1(_EdgeMetricBase):
    def __init__(self, threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD):
        super().__init__(
            name=METRIC_EDGE_F1,
            torchmetric_class=torchmetrics.F1Score,
            threshold=threshold,
            task='binary',
        )


class EdgeMCC(_EdgeMetricBase):
    """
    Matthews Correlation Coefficient metric for edge existence predictions.
    
    MCC = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))
    
    Measures: Correlation coefficient between predicted and actual classes.
    Better for imbalanced datasets than accuracy.
    Uses torchmetrics.MatthewsCorrCoef for reliable implementation.
    
    Range: [-1, 1] where:
    - 1 = perfect prediction
    - 0 = random prediction
    - -1 = perfect inverse prediction
    
    Use cases:
    - Overall edge MCC: call update() without edge_mask
    - First-time edge MCC: call update() with edge_mask=first_time_mask
    """
    
    def __init__(self, threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD):
        super().__init__(
            name=METRIC_EDGE_MCC,
            torchmetric_class=torchmetrics.MatthewsCorrCoef,
            threshold=threshold,
            task='binary',
        )


# First-time edge metrics - specifically for novel edge appearances
# These require a first_time_mask to be passed in the update call

class FirstTimeEdgeAccuracy(EdgeAccuracy):
    
    def __init__(self, threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD):
        super().__init__(threshold)
        self._name = METRIC_FIRST_TIME_EDGE_ACCURACY
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        first_time_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:

        assert first_time_mask is not None, "FirstTimeEdgeAccuracy requires first_time_mask"
        super().update(predictions, targets, mask, edge_mask=first_time_mask)


class FirstTimeEdgePrecision(EdgePrecision):
    
    def __init__(self, threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD):
        super().__init__(threshold)
        self._name = METRIC_FIRST_TIME_EDGE_PRECISION
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        first_time_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:

        assert first_time_mask is not None, "FirstTimeEdgePrecision requires first_time_mask"
        super().update(predictions, targets, mask, edge_mask=first_time_mask)


class FirstTimeEdgeRecall(EdgeRecall):
    
    def __init__(self, threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD):
        super().__init__(threshold)
        self._name = METRIC_FIRST_TIME_EDGE_RECALL
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        first_time_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:

        assert first_time_mask is not None, "FirstTimeEdgeRecall requires first_time_mask"
        super().update(predictions, targets, mask, edge_mask=first_time_mask)


class FirstTimeEdgeF1(EdgeF1):
    
    def __init__(self, threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD):
        super().__init__(threshold)
        self._name = METRIC_FIRST_TIME_EDGE_F1
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        first_time_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:

        assert first_time_mask is not None, "FirstTimeEdgeF1 requires first_time_mask"
        super().update(predictions, targets, mask, edge_mask=first_time_mask)


class FirstTimeEdgeMCC(EdgeMCC):
    
    def __init__(self, threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD):
        super().__init__(threshold)
        self._name = METRIC_FIRST_TIME_EDGE_MCC
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        first_time_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:


        assert first_time_mask is not None, "FirstTimeEdgeMCC requires first_time_mask"
        super().update(predictions, targets, mask, edge_mask=first_time_mask)
