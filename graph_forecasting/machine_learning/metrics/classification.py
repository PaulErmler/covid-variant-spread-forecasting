"""
Classification metrics: Accuracy, AUC-ROC, Precision, Recall.
"""

from typing import Dict, List, Optional
import torch

from .base_metric import Metric
from ..config import (
    METRIC_ACCURACY,
    METRIC_AUC_ROC,
    METRIC_PRECISION,
    METRIC_RECALL,
    DEFAULT_CLASSIFICATION_THRESHOLD,
)


class Accuracy(Metric):
    """
    Binary classification accuracy metric.
    
    Predictions are thresholded at a configurable value (default 0.5)
    to obtain binary predictions.
    """
    
    def __init__(self, threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD):
        """
        Initialize Accuracy metric.
        
        Args:
            threshold: Threshold for converting predictions to binary.
        """
        super().__init__(METRIC_ACCURACY)
        self._threshold = threshold
    
    def reset(self) -> None:
        """Reset accumulated state."""
        self._correct = 0
        self._total = 0
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:
        """
        Accumulate correct predictions.
        
        Args:
            predictions: Model predictions (probabilities or logits).
            targets: Binary ground truth (0 or 1).
            mask: Optional boolean mask for valid samples.
            **kwargs: Additional parameters (ignored).
        """
        preds, targs, count = self._apply_mask(predictions, targets, mask)
        
        if count > 0:
            binary_preds = (preds > self._threshold).float()
            binary_targs = targs.float()
            correct = (binary_preds == binary_targs).sum().item()
            self._correct += correct
            self._total += count
    
    def compute(self) -> Dict[str, float]:
        """
        Compute accuracy.
        
        Returns:
            Dictionary with accuracy value (0-1 range).
        """
        if self._total == 0:
            return {self.name: 0.0}
        return {self.name: self._correct / self._total}


class AUCROC(Metric):
    """
    Area Under the ROC Curve metric.
    
    Accumulates all predictions and targets, then computes AUC-ROC
    using the trapezoidal rule.
    """
    
    def __init__(self):
        super().__init__(METRIC_AUC_ROC)
    
    def reset(self) -> None:
        """Reset accumulated state."""
        self._predictions: List[torch.Tensor] = []
        self._targets: List[torch.Tensor] = []
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:
        """
        Accumulate predictions and targets for AUC computation.
        
        Args:
            predictions: Model predictions (probabilities).
            targets: Binary ground truth (0 or 1).
            mask: Optional boolean mask for valid samples.
            **kwargs: Additional parameters (ignored).
        """
        preds, targs, count = self._apply_mask(predictions, targets, mask)
        
        if count > 0:
            self._predictions.append(preds.detach().cpu())
            self._targets.append(targs.detach().cpu())
    
    def compute(self) -> Dict[str, float]:
        """
        Compute AUC-ROC.
        
        Returns:
            Dictionary with AUC-ROC value (0-1 range).
        """
        if not self._predictions:
            return {self.name: 0.0}
        
        all_preds = torch.cat(self._predictions)
        all_targs = torch.cat(self._targets)

        if len(all_preds) == 0:
            return {self.name: 0.0}

        unique_targets = torch.unique(all_targs)
        if len(unique_targets) < 2:
            # AUC is undefined with a single class.
            return {self.name: 0.5}

        auc = self._compute_auc(all_preds, all_targs)
        return {self.name: auc}
    
    def _compute_auc(self, predictions: torch.Tensor, targets: torch.Tensor) -> float:
        """
        Compute AUC-ROC using the ranking formula with proper tie handling.
        
        AUC = (sum of ranks of positive samples - n_pos*(n_pos+1)/2) / (n_pos * n_neg)
        
        For ties, we use average ranks.
        """
        n_pos = (targets == 1).sum().item()
        n_neg = len(targets) - n_pos
        
        if n_pos == 0 or n_neg == 0:
            return 0.5
        
        sorted_indices = torch.argsort(predictions)
        sorted_preds = predictions[sorted_indices]
        sorted_targets = targets[sorted_indices]

        # Ranks with average-rank tie handling (ranks are 1-indexed).
        n = len(predictions)
        ranks = torch.zeros(n, dtype=torch.float32)

        i = 0
        while i < n:
            j = i + 1
            while j < n and sorted_preds[j] == sorted_preds[i]:
                j += 1
            avg_rank = (i + 1 + j) / 2.0
            ranks[i:j] = avg_rank
            i = j

        positive_mask = sorted_targets == 1
        positive_ranks = ranks[positive_mask]
        rank_sum = positive_ranks.sum().item()

        auc = (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        return auc


class Precision(Metric):
    """
    Precision metric for binary classification.
    
    Precision = TP / (TP + FP)
    
    Measures the proportion of positive predictions that are correct.
    """
    
    def __init__(self, threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD):
        """
        Initialize Precision metric.
        
        Args:
            threshold: Threshold for converting predictions to binary.
        """
        super().__init__(METRIC_PRECISION)
        self._threshold = threshold
    
    def reset(self) -> None:
        """Reset accumulated state."""
        self._true_positives = 0
        self._false_positives = 0
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:
        """
        Accumulate true positives and false positives.
        
        Args:
            predictions: Model predictions (probabilities or logits).
            targets: Binary ground truth (0 or 1).
            mask: Optional boolean mask for valid samples.
            **kwargs: Additional parameters (ignored).
        """
        preds, targs, count = self._apply_mask(predictions, targets, mask)
        
        if count > 0:
            binary_preds = (preds > self._threshold)
            binary_targs = (targs > 0.5)
            
            self._true_positives += (binary_preds & binary_targs).sum().item()
            self._false_positives += (binary_preds & ~binary_targs).sum().item()
    
    def compute(self) -> Dict[str, float]:
        """
        Compute precision.
        
        Returns:
            Dictionary with precision value (0-1 range).
        """
        total_predicted_positive = self._true_positives + self._false_positives
        if total_predicted_positive == 0:
            return {self.name: 0.0}
        return {self.name: self._true_positives / total_predicted_positive}


class Recall(Metric):
    """
    Recall metric for binary classification.
    
    Recall = TP / (TP + FN)
    
    Measures the proportion of actual positives that are correctly identified.
    Also known as sensitivity or true positive rate.
    """
    
    def __init__(self, threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD):
        """
        Initialize Recall metric.
        
        Args:
            threshold: Threshold for converting predictions to binary.
        """
        super().__init__(METRIC_RECALL)
        self._threshold = threshold
    
    def reset(self) -> None:
        """Reset accumulated state."""
        self._true_positives = 0
        self._false_negatives = 0
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> None:
        """
        Accumulate true positives and false negatives.
        
        Args:
            predictions: Model predictions (probabilities or logits).
            targets: Binary ground truth (0 or 1).
            mask: Optional boolean mask for valid samples.
            **kwargs: Additional parameters (ignored).
        """
        preds, targs, count = self._apply_mask(predictions, targets, mask)
        
        if count > 0:
            binary_preds = (preds > self._threshold)
            binary_targs = (targs > 0.5)
            
            self._true_positives += (binary_preds & binary_targs).sum().item()
            self._false_negatives += (~binary_preds & binary_targs).sum().item()
    
    def compute(self) -> Dict[str, float]:
        """
        Compute recall.
        
        Returns:
            Dictionary with recall value (0-1 range).
        """
        total_actual_positive = self._true_positives + self._false_negatives
        if total_actual_positive == 0:
            return {self.name: 0.0}
        return {self.name: self._true_positives / total_actual_positive}

