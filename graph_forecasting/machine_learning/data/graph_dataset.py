"""
Graph dataset for loading HeteroData snapshots from disk.

This module provides the GraphDataset class for loading pre-built
graph snapshots from the graph_forecasting/data/output/graphs/ directory.
"""

import os
from pathlib import Path
from typing import List, Optional, Union

import torch
from torch_geometric.data import HeteroData
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr, BaseData
from torch_geometric.data.storage import (
    BaseStorage, NodeStorage, EdgeStorage, GlobalStorage
)


def _allow_pyg_load_safely():
    """
    Allowlist PyG classes so torch.load can unpickle Data/HeteroData snapshots.
    """
    
    from torch.serialization import add_safe_globals
    from torch_geometric.data import Data, HeteroData
    add_safe_globals([Data, HeteroData, 
        DataEdgeAttr, DataTensorAttr, BaseData,
        BaseStorage, NodeStorage, EdgeStorage, GlobalStorage
    ])


class GraphDataset:
    """
    Dataset for loading graph snapshots from disk.
    
    Loads HeteroData graphs from .pt files in a directory, supporting both
    daily and weekly graph configurations.
    
    Attributes:
        graph_dir: Path to the directory containing graph .pt files.
        is_weekly: Whether these are weekly graphs (True) or daily (False).
        graphs: List of loaded HeteroData objects.
        _dates: List of date strings extracted from filenames.
    
    Example:
        >>> dataset = GraphDataset(is_weekly=True)
        >>> len(dataset)
        115
        >>> graph = dataset[0]
        >>> dataset.dates[0]
        '2021-01-10'
    """
    
    # Default graph directories relative to graph_forecasting
    _DEFAULT_WEEKLY_DIR = "data/output/graphs/weekly"
    _DEFAULT_DAILY_DIR = "data/output/graphs/daily"
    
    def __init__(
        self,
        graph_dir: Optional[Union[str, Path]] = None,
        is_weekly: bool = True,
        lazy_load: bool = False,
    ):
        """
        Initialize the graph dataset.
        
        Args:
            graph_dir: Path to directory containing graph .pt files.
                If None, uses default path based on is_weekly.
            is_weekly: Whether to load weekly (True) or daily (False) graphs.
                Only used to determine default path if graph_dir is None.
            lazy_load: If True, don't load graphs until accessed (not implemented).
        """
        self.is_weekly = is_weekly
        
        if graph_dir is None:
            # Determine default path relative to this file's location
            ml_dir = Path(__file__).parent.parent
            graph_forecasting_dir = ml_dir.parent
            subdir = self._DEFAULT_WEEKLY_DIR if is_weekly else self._DEFAULT_DAILY_DIR
            self.graph_dir = graph_forecasting_dir / subdir
        else:
            self.graph_dir = Path(graph_dir)
        
        if not self.graph_dir.exists():
            raise FileNotFoundError(f"Graph directory not found: {self.graph_dir}")
        
        # Find all .pt files and sort by filename (which includes date)
        self._files = sorted([
            f for f in os.listdir(self.graph_dir)
            if f.endswith('.pt') and f.startswith('graph_')
        ])

        # Assert no dublicate file names 
        if len(self._files) != len(set(self._files)):
            raise ValueError("Duplicate file names found in the graph directory")
        
        if not self._files:
            raise FileNotFoundError(f"No graph .pt files found in {self.graph_dir}")
        
        # Extract dates from filenames (format: graph_YYYY-MM-DD.pt)
        self._dates = [f.replace('graph_', '').replace('.pt', '') for f in self._files]
        
        # Load all graphs
        _allow_pyg_load_safely()
        self._graphs: List[HeteroData] = []
        for f in self._files:
            graph = torch.load(self.graph_dir / f, weights_only=False)
            if not isinstance(graph, HeteroData):
                raise TypeError(f"Expected HeteroData, got {type(graph)} in {f}")
            self._graphs.append(graph)
    
    def __len__(self) -> int:
        """Return the number of graphs in the dataset."""
        return len(self._graphs)
    
    def __getitem__(self, idx: int) -> HeteroData:
        """
        Get a graph by index.
        
        Args:
            idx: Index of the graph to retrieve.
            
        Returns:
            The HeteroData graph at the specified index.
        """
        return self._graphs[idx]
    
    def get_slice(self, s: slice) -> List[HeteroData]:
        """
        Get a slice of graphs.
        
        Args:
            s: Slice object specifying the range of graphs.
            
        Returns:
            List of HeteroData graphs in the specified range.
        """
        return self._graphs[s]
    
    @property
    def dates(self) -> List[str]:
        """Return the list of date strings for each graph."""
        return self._dates
    
    def get_date(self, idx: int) -> str:
        """Get the date string for a specific graph index."""
        return self._dates[idx]
    
    def find_by_date(self, date: str) -> Optional[int]:
        """
        Find the index of a graph by its date.
        
        Args:
            date: Date string in YYYY-MM-DD format.
            
        Returns:
            Index of the graph, or None if not found.
        """
        try:
            return self._dates.index(date)
        except ValueError:
            return None
    
    def __repr__(self) -> str:
        freq = "weekly" if self.is_weekly else "daily"
        return (
            f"GraphDataset({freq}, n_graphs={len(self)}, "
            f"dates={self._dates[0]}..{self._dates[-1]})"
        )


