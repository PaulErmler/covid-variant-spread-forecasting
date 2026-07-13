"""
Abstract base class for metrics.

All metrics should inherit from the Metric class and implement:
- update(): Accumulate batch results
- compute(): Return final metric value(s)
- reset(): Clear accumulated state
"""

from abc import ABC, abstractmethod
from typing import Dict, Optional
import torch


class Metric(ABC):
    """
    Abstract base class for evaluation metrics.
    
    Metrics are stateful: they accumulate results across multiple batches
    via update(), then compute final values via compute().
    
    Example usage:
        metric = MSE()
        for batch in dataloader:
            predictions = model(batch)
            targets = batch.y
            metric.update(predictions, targets)
        result = metric.compute()
        metric.reset()
    """
    
    def __init__(self, name: str):
        """
        Initialize the metric.
        
        Args:
            name: Unique identifier for this metric.
        """
        self._name = name
        self.reset()
    
    @property
    def name(self) -> str:
        """Return the metric name."""
        return self._name
    
    @abstractmethod
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:
        """
        Update metric state with a batch of predictions and targets.
        
        Args:
            predictions: Model predictions tensor.
            targets: Ground truth targets tensor.
            mask: Optional boolean mask. If provided, only positions where
                  mask is True are considered. Shape should broadcast with
                  predictions/targets.
            **kwargs: Additional metric-specific parameters (e.g., edge_mask for
                     edge metrics). Subclasses should ignore unknown parameters.
        """
        pass
    
    @abstractmethod
    def compute(self) -> Dict[str, float]:
        """
        Compute the metric value(s) from accumulated state.
        
        Returns:
            Dictionary mapping metric name(s) to value(s).
            Simple metrics return {self.name: value}.
            Compound metrics may return multiple values.
        """
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """Reset the metric state to initial values."""
        pass
    
    def _apply_mask(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> tuple:
        """
        Apply mask to predictions and targets.
        
        Args:
            predictions: Predictions tensor.
            targets: Targets tensor.
            mask: Optional boolean mask.
            
        Returns:
            Tuple of (masked_predictions, masked_targets, count).
            If mask is None, returns flattened tensors and total count.
        """
        if mask is not None:
            mask = mask.bool()
            masked_preds = predictions[mask]
            masked_targets = targets[mask]
            count = masked_preds.numel()
        else:
            masked_preds = predictions.flatten()
            masked_targets = targets.flatten()
            count = masked_preds.numel()
        
        return masked_preds, masked_targets, count
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"

