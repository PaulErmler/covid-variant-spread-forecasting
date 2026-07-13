"""
Regression metrics: MSE, MAE, MALE.
"""

from typing import Dict, Optional
import torch

from .base_metric import Metric
from ..config import (
    METRIC_MSE,
    METRIC_MAE,
    METRIC_MALE,
)


class MSE(Metric):
    """
    Mean Squared Error metric.
    
    Formula: MSE = mean((predictions - targets)^2)
    """
    
    def __init__(self):
        super().__init__(METRIC_MSE)
    
    def reset(self) -> None:
        """Reset accumulated state."""
        self._sum_squared_error = 0.0
        self._count = 0
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:
        """
        Accumulate squared errors.
        
        Args:
            predictions: Model predictions.
            targets: Ground truth values.
            mask: Optional boolean mask for valid samples.
            **kwargs: Additional parameters (ignored).
        """
        preds, targs, count = self._apply_mask(predictions, targets, mask)
        
        if count > 0:
            squared_error = ((preds - targs) ** 2).sum().item()
            self._sum_squared_error += squared_error
            self._count += count
    
    def compute(self) -> Dict[str, float]:
        """
        Compute mean squared error.
        
        Returns:
            Dictionary with MSE value.
        """
        if self._count == 0:
            return {self.name: 0.0}
        return {self.name: self._sum_squared_error / self._count}


class MAE(Metric):
    """
    Mean Absolute Error metric.
    
    Formula: MAE = mean(|predictions - targets|)
    """
    
    def __init__(self):
        super().__init__(METRIC_MAE)
    
    def reset(self) -> None:
        """Reset accumulated state."""
        self._sum_absolute_error = 0.0
        self._count = 0
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:
        """
        Accumulate absolute errors.
        
        Args:
            predictions: Model predictions.
            targets: Ground truth values.
            mask: Optional boolean mask for valid samples.
            **kwargs: Additional parameters (ignored).
        """
        preds, targs, count = self._apply_mask(predictions, targets, mask)
        
        if count > 0:
            absolute_error = torch.abs(preds - targs).sum().item()
            self._sum_absolute_error += absolute_error
            self._count += count
    
    def compute(self) -> Dict[str, float]:
        """
        Compute mean absolute error.
        
        Returns:
            Dictionary with MAE value.
        """
        if self._count == 0:
            return {self.name: 0.0}
        return {self.name: self._sum_absolute_error / self._count}


class MALE(Metric):
    """
    Mean Absolute Log Error.

    Formula: MALE = mean(|log1p(max(target, 0)) - log1p(max(pred, 0))|)

    log1p is used so zero-valued targets are handled gracefully (newly_infected
    counts can legitimately be zero).
    """

    def __init__(self):
        super().__init__(METRIC_MALE)

    def reset(self) -> None:
        self._sum_absolute_log_error = 0.0
        self._count = 0

    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:
        preds, targs, count = self._apply_mask(predictions, targets, mask)

        if count > 0:
            log_pred = torch.log1p(torch.clamp_min(preds, 0.0))
            log_targ = torch.log1p(torch.clamp_min(targs, 0.0))
            self._sum_absolute_log_error += torch.abs(log_pred - log_targ).sum().item()
            self._count += count

    def compute(self) -> Dict[str, float]:
        if self._count == 0:
            return {self.name: 0.0}
        return {self.name: self._sum_absolute_log_error / self._count}

