"""
DataLoader utilities for graph datasets.

This module provides:
- GraphDataLoader: A DataLoader for HeteroData graphs
- create_dataloaders: Factory function to create train/val/test loaders from folds
"""

import torch
from typing import List, Dict, Optional
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import HeteroData

from .graph_dataset import GraphDataset
from ..evaluation.expanding_window import FoldIndices


def _floor_std(std: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Replace near-zero per-feature std with 1.0 (no scaling).

    """
    return torch.where(std < eps, torch.ones_like(std), std)


def compute_normalization_stats(
    graphs: List[HeteroData],
    region_indices: List[int],
    variant_indices: List[int],
    edge_indices: Optional[List[int]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute mean and standard deviation for region and variant features.

    Args:
        graphs: List of HeteroData graphs.
        region_indices: Indices of region features to normalize.
        variant_indices: Indices of variant features to normalize.
        edge_indices: Optional indices of region<->variant edge features to
            normalize. When given, the returned dict also contains
            variant_edge_mean / variant_edge_std (computed over the sliced edge
            attributes across all graphs)

    Returns:
        Dict containing region_mean, region_std, variant_mean, variant_std, and
        (when edge_indices is given) variant_edge_mean, variant_edge_std.
    """
    all_region_x = []
    all_variant_x = []

    for graph in graphs:
        all_region_x.append(graph["region"].x[:, region_indices])
        all_variant_x.append(graph["variant"].x[:, variant_indices])

    all_region_x = torch.cat(all_region_x, dim=0)
    all_variant_x = torch.cat(all_variant_x, dim=0)

    stats = {
        "region_mean": all_region_x.mean(dim=0),
        "region_std": _floor_std(all_region_x.std(dim=0)),
        "variant_mean": all_variant_x.mean(dim=0),
        "variant_std": _floor_std(all_variant_x.std(dim=0)),
    }

    if edge_indices:
        # The 'has' and 'in' directions share the same (cloned) edge_attr, so
        # stats from the 'has' direction apply to both.
        rv_edge_type = ("region", "has", "variant")
        all_edge_attr = []
        for graph in graphs:
            store = graph[rv_edge_type] if rv_edge_type in graph.edge_types else None
            edge_attr = getattr(store, "edge_attr", None) if store is not None else None
            if edge_attr is not None and edge_attr.dim() == 2 and edge_attr.shape[0] > 0:
                all_edge_attr.append(edge_attr[:, edge_indices])
        if all_edge_attr:
            cat_edge = torch.cat(all_edge_attr, dim=0)
            stats["variant_edge_mean"] = cat_edge.mean(dim=0)
            stats["variant_edge_std"] = _floor_std(cat_edge.std(dim=0))
        else:
            stats["variant_edge_mean"] = torch.zeros(len(edge_indices))
            stats["variant_edge_std"] = torch.ones(len(edge_indices))

    return stats


class GraphListDataset(Dataset):
    """
    Simple Dataset wrapper for a list of HeteroData graphs.
    
    Used internally to wrap slices of GraphDataset for DataLoader.
    """
    
    def __init__(self, graphs: List[HeteroData]):
        """
        Args:
            graphs: List of HeteroData graphs.
        """
        self.graphs = graphs
    
    def __len__(self) -> int:
        return len(self.graphs)
    
    def __getitem__(self, idx: int) -> HeteroData:
        return self.graphs[idx]


def graph_collate_fn(batch: List[HeteroData]) -> List[HeteroData]:
    """
    Simple collate function that returns graphs as a list.
    
    Since graphs can have varying numbers of nodes (especially variants),
    we don't batch them into a single Batch object. Instead, we return
    the list and process each graph individually in the training step.
    
    Note: For true batching with PyG, you would use Batch.from_data_list(),
    but this requires careful handling of varying node counts.
    """
    return batch


def create_dataloaders(
    dataset: GraphDataset,
    fold: FoldIndices,
    batch_size: int = 8,
    num_workers: int = 0,
) -> tuple:
    """
    Create train, validation, and test dataloaders for a fold.
    
    Args:
        dataset: The full GraphDataset.
        fold: FoldIndices specifying train/val/test splits.
        batch_size: Batch size for training (default: 8).
        num_workers: Number of worker processes (default: 0).
        
    Returns:
        (train_loader, val_loader, test_loader)
    """
    train_graphs = dataset.get_slice(fold.train)
    val_graphs = dataset.get_slice(fold.val)
    test_graphs = dataset.get_slice(fold.test)

    train_dataset = GraphListDataset(train_graphs)
    val_dataset = GraphListDataset(val_graphs)
    test_dataset = GraphListDataset(test_graphs)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=graph_collate_fn,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=graph_collate_fn,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=graph_collate_fn,
    )
    
    return train_loader, val_loader, test_loader


class SingleGraphDataLoader:
    """
    DataLoader-like wrapper that yields individual graphs.
    
    This is a simple iterator over graphs that matches the DataLoader interface
    but processes one graph at a time. Use this when you want to process
    graphs individually rather than in batches.
    """
    
    def __init__(
        self, 
        graphs: List[HeteroData],
        shuffle: bool = False,
    ):
        """
        Args:
            graphs: List of HeteroData graphs.
            shuffle: Whether to shuffle graphs each epoch.
        """
        self.graphs = graphs
        self.shuffle = shuffle
        self._indices = list(range(len(graphs)))
    
    def __len__(self) -> int:
        return len(self.graphs)
    
    def __iter__(self):
        if self.shuffle:
            import random
            random.shuffle(self._indices)
        
        for idx in self._indices:
            yield self.graphs[idx]


def create_single_graph_loaders(
    dataset: GraphDataset,
    fold: FoldIndices,
) -> tuple:
    """
    Create train, validation, and test loaders that yield single graphs.
    
    This is useful when you want to process each graph individually
    without batching.
    
    Args:
        dataset: The full GraphDataset.
        fold: FoldIndices specifying train/val/test splits.
        
    Returns:
        (train_loader, val_loader, test_loader)
    """
    train_graphs = dataset.get_slice(fold.train)
    val_graphs = dataset.get_slice(fold.val)
    test_graphs = dataset.get_slice(fold.test)
    
    return (
        SingleGraphDataLoader(train_graphs, shuffle=True),
        SingleGraphDataLoader(val_graphs, shuffle=False),
        SingleGraphDataLoader(test_graphs, shuffle=False),
    )

