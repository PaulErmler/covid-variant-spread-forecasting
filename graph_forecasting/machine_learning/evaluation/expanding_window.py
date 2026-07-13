"""
Expanding window cross-validation scheme.

This module implements an expanding window (walk-forward) validation strategy
where the training set grows over time while maintaining fixed validation
and test set sizes.

Supports holdout sets: when `holdout_size > 0`, the last `holdout_size` graphs
are reserved. When `include_holdout=False`, folds only use non-holdout graphs.
When `include_holdout=True`, folds evaluate on the holdout set with a gap from
the last regular test to prevent data leakage.
"""

from dataclasses import dataclass
from typing import Iterator, Optional


@dataclass
class FoldIndices:
    """
    Indices for a single fold in expanding window cross-validation.
    
    Attributes:
        train: Slice for training set indices.
        val: Slice for validation set indices.
        test: Slice for test set indices.
        fold_idx: Index of this fold (0-based).
        is_holdout: Whether this fold is for holdout evaluation.
    """
    train: slice
    val: slice
    test: slice
    fold_idx: int
    is_holdout: bool = False
    
    def __repr__(self) -> str:
        holdout_str = ", holdout=True" if self.is_holdout else ""
        return (
            f"FoldIndices(fold={self.fold_idx}, "
            f"train=[{self.train.start}:{self.train.stop}], "
            f"val=[{self.val.start}:{self.val.stop}], "
            f"test=[{self.test.start}:{self.test.stop}]{holdout_str})"
        )


class ExpandingWindow:
    """
    Expanding window cross-validation for time series data.
    
    Creates folds where the training set expands over time:
    
    Fold 0: [train_0........] [val] [gap] [test]
    Fold 1: [train_0..........+step] [val] [gap] [test]
    Fold 2: [train_0............+2*step] [val] [gap] [test]
    ...
    
    The gap between validation and test sets accounts for the prediction
    horizon to avoid data leakage. The gap should be set to `max_horizon`
    (e.g., for horizons [0, 1, 2, 3], set gap=3).
    
    Holdout Support:
        When `holdout_size > 0`, the last `holdout_size` graphs are reserved:
        
        - `include_holdout=False` (default): Folds only use non-holdout graphs.
          The last test graph will be the last graph before holdout starts.
        
        - `include_holdout=True`: Returns folds for holdout evaluation.
          Training uses ALL available data up to the test point (expanding as usual).
          The first holdout fold has train ending at (holdout_start + gap) to 
          maintain distance from the last regular test graph and avoid data leakage.
          Test is always within the holdout region.
    
    Attributes:
        n_graphs: Total number of graphs/time points available.
        initial_train_size: Size of training set in first fold.
        val_size: Size of validation set (constant across folds).
        gap: Gap between validation and test sets (prediction horizon).
        test_size: Size of test set (constant across folds).
        step_size: How much to expand training set between folds.
        holdout_size: Number of graphs reserved for holdout (default 0).
        include_holdout: If True, return holdout folds; if False, regular folds.
    
    Example:
        >>> # Regular cross-validation (no holdout)
        >>> # For horizons=[0,1,2,3], use gap = max_horizon = 3
        >>> ew = ExpandingWindow(n_graphs=100, initial_train_size=50,
        ...                      val_size=5, gap=3, test_size=3, step_size=5)
        >>> for fold in ew:
        ...     print(fold)
        FoldIndices(fold=0, train=[0:50], val=[50:55], test=[58:61])
        FoldIndices(fold=1, train=[0:55], val=[55:60], test=[63:66])
        ...
        
        >>> # With holdout set (regular folds)
        >>> # For horizons=[0,1,2,3], gap = 3
        >>> ew = ExpandingWindow(n_graphs=100, initial_train_size=20,
        ...                      val_size=5, gap=3, test_size=3, step_size=5,
        ...                      holdout_size=50, include_holdout=False)
        >>> # Folds only use graphs 0-49, test ends before holdout (graph 50)
        
        >>> # Holdout evaluation
        >>> ew_holdout = ExpandingWindow(n_graphs=100, initial_train_size=20,
        ...                              val_size=5, gap=3, test_size=3, step_size=5,
        ...                              holdout_size=50, include_holdout=True)
        >>> # First fold: train=[0:53], val=[53:58], test=[61:64]
        >>> # Training includes data up to holdout_start + gap = 50 + 3 = 53
        >>> # Test is within holdout region (50-99)
    """
    
    def __init__(
        self,
        n_graphs: int,
        initial_train_size: int,
        val_size: int,
        gap: int,
        test_size: int,
        step_size: int = 1,
        holdout_size: int = 0,
        include_holdout: bool = False,
    ):
        """
        Initialize the expanding window cross-validation scheme.
        
        Args:
            n_graphs: Total number of graphs/time points available.
            initial_train_size: Size of training set in first fold.
            val_size: Size of validation set (constant across folds).
            gap: Gap between validation and test sets. Should be set to
                `max_horizon` to avoid data leakage. For example,
                if horizons=[0,1,2,3], set gap=3.
            test_size: Size of test set (constant across folds).
            step_size: How much to expand training set between folds.
            holdout_size: Number of graphs reserved for holdout at the end.
                When > 0 and include_holdout=False, folds exclude holdout graphs.
            include_holdout: If True, return folds for holdout evaluation.
                If False (default), return regular cross-validation folds.
                When True, training uses all data up to the test point, and
                the first fold's train ends at (holdout_start + gap) to avoid
                leakage from the last regular test graph.
        
        Raises:
            ValueError: If parameters are invalid or don't fit in n_graphs.
        """
        self.n_graphs = n_graphs
        self.initial_train_size = initial_train_size
        self.val_size = val_size
        self.gap = gap
        self.test_size = test_size
        self.step_size = step_size
        self.holdout_size = holdout_size
        self.include_holdout = include_holdout
        
        # Validate parameters
        if initial_train_size < 1:
            raise ValueError("initial_train_size must be at least 1")
        if val_size < 1:
            raise ValueError("val_size must be at least 1")
        if test_size < 1:
            raise ValueError("test_size must be at least 1")
        if gap < 0:
            raise ValueError("gap must be non-negative")
        if step_size < 1:
            raise ValueError("step_size must be at least 1")
        if holdout_size < 0:
            raise ValueError("holdout_size must be non-negative")
        if include_holdout and holdout_size == 0:
            raise ValueError("include_holdout=True requires holdout_size > 0")
        
        # Calculate effective graphs for fold calculation
        if include_holdout:
            # For holdout evaluation:
            # - Train uses ALL data up to (test_start - gap - val_size)
            # - Test is within the holdout region
            # - First holdout train ends at (holdout_start + gap) to maintain
            #   distance from the last regular test graph (which ends at holdout_start - 1)
            self._holdout_start = n_graphs - holdout_size
            
            # Initial train for holdout ends at holdout_start + gap
            # This ensures a buffer from the last regular test
            self._holdout_initial_train = self._holdout_start + gap
            
            # For holdout, test must fit in holdout region
            if test_size > holdout_size:
                raise ValueError(
                    f"test_size ({test_size}) cannot exceed holdout_size ({holdout_size})"
                )
            
            # First holdout test starts at: train_end + val_size + gap
            first_test_start = self._holdout_initial_train + val_size + gap
            first_test_end = first_test_start + test_size
            
            # Validate first test is in holdout region
            if first_test_start < self._holdout_start:
                raise ValueError(
                    f"First holdout test would start at {first_test_start}, "
                    f"but holdout starts at {self._holdout_start}. "
                    f"This should not happen - please report this bug."
                )
            
            if first_test_end > n_graphs:
                raise ValueError(
                    f"Cannot fit test in holdout. First test would end at {first_test_end}, "
                    f"but only have {n_graphs} graphs. Consider reducing val_size, gap, or test_size."
                )
            
            # Number of folds in holdout: how many times we can step
            remaining = n_graphs - first_test_end
            self._n_folds = 1 + remaining // step_size
        else:
            # Regular cross-validation: exclude holdout graphs
            effective_n_graphs = n_graphs - holdout_size
            
            min_required = initial_train_size + val_size + gap + test_size
            if min_required > effective_n_graphs:
                raise ValueError(
                    f"Not enough data for even one fold. Need {min_required}, "
                    f"have {effective_n_graphs} (after excluding {holdout_size} holdout graphs). "
                    f"Parameters: train={initial_train_size}, val={val_size}, "
                    f"gap={gap}, test={test_size}"
                )
            
            # Calculate number of folds
            remaining = effective_n_graphs - min_required
            self._n_folds = 1 + remaining // step_size
    
    @staticmethod
    def calculate_fold_count(
        n_graphs: int,
        initial_train_size: int,
        val_size: int,
        gap: int,
        test_size: int,
        step_size: int = 1,
        holdout_size: int = 0,
        include_holdout: bool = False,
        max_folds: Optional[int] = None,
    ) -> int:
        """
        Calculate the number of folds without instantiating ExpandingWindow.
        
        This is useful for determining fold counts before actually creating
        the ExpandingWindow object, e.g., for job submission systems.
        
        Args:
            n_graphs: Total number of graphs/time points available.
            initial_train_size: Size of training set in first fold.
            val_size: Size of validation set (constant across folds).
            gap: Gap between validation and test sets. Should be set to
                `max_horizon` to avoid data leakage.
            test_size: Size of test set (constant across folds).
            step_size: How much to expand training set between folds.
            holdout_size: Number of graphs reserved for holdout at the end.
            include_holdout: If True, calculate folds for holdout evaluation.
            max_folds: Optional maximum number of folds to return.
        
        Returns:
            Number of folds that would be created.
        
        Raises:
            ValueError: If parameters are invalid or don't fit in n_graphs.
        """
        # Validate parameters
        if initial_train_size < 1:
            raise ValueError("initial_train_size must be at least 1")
        if val_size < 1:
            raise ValueError("val_size must be at least 1")
        if test_size < 1:
            raise ValueError("test_size must be at least 1")
        if gap < 0:
            raise ValueError("gap must be non-negative")
        if step_size < 1:
            raise ValueError("step_size must be at least 1")
        if holdout_size < 0:
            raise ValueError("holdout_size must be non-negative")
        if include_holdout and holdout_size == 0:
            raise ValueError("include_holdout=True requires holdout_size > 0")
        
        # Calculate fold count using same logic as __init__
        if include_holdout:
            # For holdout evaluation
            holdout_start = n_graphs - holdout_size
            
            # Initial train for holdout ends at holdout_start + gap
            holdout_initial_train = holdout_start + gap
            
            # Validate test fits in holdout region
            if test_size > holdout_size:
                raise ValueError(
                    f"test_size ({test_size}) cannot exceed holdout_size ({holdout_size})"
                )
            
            # First holdout test starts at: train_end + val_size + gap
            first_test_start = holdout_initial_train + val_size + gap
            first_test_end = first_test_start + test_size
            
            # Validate first test is in holdout region
            if first_test_start < holdout_start:
                raise ValueError(
                    f"First holdout test would start at {first_test_start}, "
                    f"but holdout starts at {holdout_start}. "
                    f"This should not happen - please report this bug."
                )
            
            if first_test_end > n_graphs:
                raise ValueError(
                    f"Cannot fit test in holdout. First test would end at {first_test_end}, "
                    f"but only have {n_graphs} graphs. Consider reducing val_size, gap, or test_size."
                )
            
            # Number of folds in holdout: how many times we can step
            remaining = n_graphs - first_test_end
            n_folds = 1 + remaining // step_size
        else:
            # Regular cross-validation: exclude holdout graphs
            effective_n_graphs = n_graphs - holdout_size
            
            min_required = initial_train_size + val_size + gap + test_size
            if min_required > effective_n_graphs:
                raise ValueError(
                    f"Not enough data for even one fold. Need {min_required}, "
                    f"have {effective_n_graphs} (after excluding {holdout_size} holdout graphs). "
                    f"Parameters: train={initial_train_size}, val={val_size}, "
                    f"gap={gap}, test={test_size}"
                )
            
            # Calculate number of folds
            remaining = effective_n_graphs - min_required
            n_folds = 1 + remaining // step_size
        
        # Apply max_folds limit if specified
        if max_folds is not None:
            n_folds = min(n_folds, max_folds)
        
        return n_folds
    
    def __len__(self) -> int:
        """Return the number of folds."""
        return self._n_folds
    
    def __iter__(self) -> Iterator[FoldIndices]:
        """Iterate over all folds."""
        for fold_idx in range(self._n_folds):
            yield self._get_fold(fold_idx)
    
    def _get_fold(self, fold_idx: int) -> FoldIndices:
        """Get the indices for a specific fold."""
        if self.include_holdout:
            return self._get_holdout_fold(fold_idx)
        else:
            return self._get_regular_fold(fold_idx)
    
    def _get_regular_fold(self, fold_idx: int) -> FoldIndices:
        """Get indices for a regular (non-holdout) fold."""
        # Training set grows by step_size each fold
        train_end = self.initial_train_size + fold_idx * self.step_size
        
        # Validation starts right after training
        val_start = train_end
        val_end = val_start + self.val_size
        
        # Test starts after gap
        test_start = val_end + self.gap
        test_end = test_start + self.test_size
        
        # Assert that regular folds never extend into holdout region
        if self.holdout_size > 0:
            holdout_start = self.n_graphs - self.holdout_size
            assert train_end <= holdout_start, (
                f"Regular fold {fold_idx}: train_end ({train_end}) exceeds "
                f"holdout_start ({holdout_start})"
            )
            assert val_end <= holdout_start, (
                f"Regular fold {fold_idx}: val_end ({val_end}) exceeds "
                f"holdout_start ({holdout_start})"
            )
            assert test_end <= holdout_start, (
                f"Regular fold {fold_idx}: test_end ({test_end}) exceeds "
                f"holdout_start ({holdout_start})"
            )
        
        return FoldIndices(
            train=slice(0, train_end),
            val=slice(val_start, val_end),
            test=slice(test_start, test_end),
            fold_idx=fold_idx,
            is_holdout=False,
        )
    
    def _get_holdout_fold(self, fold_idx: int) -> FoldIndices:
        """Get indices for a holdout evaluation fold."""
        # Training set grows by step_size each fold, starting from holdout initial train
        train_end = self._holdout_initial_train + fold_idx * self.step_size
        
        # Validation starts right after training
        val_start = train_end
        val_end = val_start + self.val_size
        
        # Test starts after gap (will be in holdout region)
        test_start = val_end + self.gap
        test_end = test_start + self.test_size
        
        return FoldIndices(
            train=slice(0, train_end),
            val=slice(val_start, val_end),
            test=slice(test_start, test_end),
            fold_idx=fold_idx,
            is_holdout=True,
        )
    
    def get_fold(self, fold_idx: int) -> FoldIndices:
        """
        Get indices for a specific fold.
        
        Args:
            fold_idx: Index of the fold to retrieve.
            
        Returns:
            FoldIndices for the specified fold.
            
        Raises:
            IndexError: If fold_idx is out of range.
        """
        if fold_idx < 0 or fold_idx >= self._n_folds:
            raise IndexError(
                f"Fold index {fold_idx} out of range [0, {self._n_folds})"
            )
        return self._get_fold(fold_idx)
    
    @property
    def holdout_start(self) -> int | None:
        """Return the index where holdout starts, or None if no holdout."""
        if self.holdout_size > 0:
            return self.n_graphs - self.holdout_size
        return None
    
    def __repr__(self) -> str:
        base = (
            f"ExpandingWindow(n_graphs={self.n_graphs}, "
            f"initial_train={self.initial_train_size}, "
            f"val={self.val_size}, gap={self.gap}, test={self.test_size}, "
            f"step={self.step_size}, n_folds={self._n_folds}"
        )
        if self.holdout_size > 0:
            base += f", holdout_size={self.holdout_size}, include_holdout={self.include_holdout}"
        return base + ")"


