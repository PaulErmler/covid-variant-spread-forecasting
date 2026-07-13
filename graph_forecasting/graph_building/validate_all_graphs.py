#!/usr/bin/env python3
"""
Batch validation script for checking all built graphs.

This script validates all graphs in the output directories and reports:
- Graphs with missing data
- Graphs with invalid values (NaN, Inf)
- Graphs with structural issues
- Summary statistics across all graphs

Usage:
    python validate_all_graphs.py                  # Validate all graphs
    python validate_all_graphs.py --weekly         # Validate weekly graphs only
    python validate_all_graphs.py --daily          # Validate daily graphs only
    python validate_all_graphs.py --sample 10      # Validate random sample of 10 graphs
    python validate_all_graphs.py --verbose        # Show detailed output per graph
"""

import argparse
import sys
import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import random
from collections import defaultdict

# Add parent directory to path to import config
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from torch_geometric.data import HeteroData
from config import (
    DAILY_GRAPHS_PATH, WEEKLY_GRAPHS_PATH,
    NODE_TYPE_REGION, NODE_TYPE_VARIANT,
    EDGE_TYPE_MOBILITY, EDGE_TYPE_DISTANCE, EDGE_TYPE_NEIGHBOURHOOD,
    EDGE_TYPE_REGION_HAS_VARIANT, EDGE_TYPE_VARIANT_IN_REGION,
)


@dataclass 
class GraphValidationResult:
    """Result of validating a single graph."""
    file_path: str
    date: str
    is_weekly: bool
    is_holdout: bool
    passed: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)


def validate_single_graph(file_path: Path, verbose: bool = False) -> GraphValidationResult:
    """
    Validate a single graph file.
    
    Args:
        file_path: Path to the graph .pt file.
        verbose: If True, print detailed validation info.
    
    Returns:
        GraphValidationResult with validation details.
    """
    result = GraphValidationResult(
        file_path=str(file_path),
        date="",
        is_weekly=False,
        is_holdout=False,
        passed=True,
        errors=[],
        warnings=[],
        stats={}
    )
    
    try:
        graph = torch.load(file_path, weights_only=False)
    except Exception as e:
        result.passed = False
        result.errors.append(f"Failed to load graph: {e}")
        return result
    
    result.date = getattr(graph, 'date', 'unknown')
    result.is_weekly = getattr(graph, 'is_weekly', False)
    result.is_holdout = getattr(graph, 'is_holdout', False)
    
    region = graph[NODE_TYPE_REGION]
    variant = graph[NODE_TYPE_VARIANT]
    
    result.stats['num_regions'] = region.num_nodes
    result.stats['num_variants'] = variant.num_nodes
    
    if hasattr(region, 'x'):
        if torch.isnan(region.x).any():
            result.passed = False
            # Find which region levels have NaN values
            nan_mask = torch.isnan(region.x).any(dim=1)  # Regions with any NaN
            if hasattr(region, 'region_types') and region.region_types:
                nan_levels = defaultdict(int)
                for i, has_nan in enumerate(nan_mask.tolist()):
                    if has_nan:
                        level = region.region_types[i] if i < len(region.region_types) else "unknown"
                        nan_levels[level] += 1
                level_info = ", ".join(f"{lvl}:{cnt}" for lvl, cnt in sorted(nan_levels.items()))
                result.errors.append(f"Region features contain NaN (by level: {level_info})")
            else:
                nan_count = nan_mask.sum().item()
                result.errors.append(f"Region features contain NaN ({nan_count} regions)")
        if torch.isinf(region.x).any():
            result.passed = False
            # Find which region levels have Inf values
            inf_mask = torch.isinf(region.x).any(dim=1)  # Regions with any Inf
            if hasattr(region, 'region_types') and region.region_types:
                inf_levels = defaultdict(int)
                for i, has_inf in enumerate(inf_mask.tolist()):
                    if has_inf:
                        level = region.region_types[i] if i < len(region.region_types) else "unknown"
                        inf_levels[level] += 1
                level_info = ", ".join(f"{lvl}:{cnt}" for lvl, cnt in sorted(inf_levels.items()))
                result.errors.append(f"Region features contain Inf (by level: {level_info})")
            else:
                inf_count = inf_mask.sum().item()
                result.errors.append(f"Region features contain Inf ({inf_count} regions)")
    
    if variant.num_nodes > 0 and hasattr(variant, 'x'):
        if torch.isnan(variant.x).any():
            result.passed = False
            result.errors.append("Variant features contain NaN")
        if torch.isinf(variant.x).any():
            result.passed = False
            result.errors.append("Variant features contain Inf")
    
    num_regions = region.num_nodes
    num_variants = variant.num_nodes
    
    for edge_type in [EDGE_TYPE_MOBILITY, EDGE_TYPE_DISTANCE, EDGE_TYPE_NEIGHBOURHOOD]:
        if edge_type in graph.edge_types:
            edge_index = graph[edge_type].edge_index
            if edge_index.numel() > 0:
                if (edge_index < 0).any() or (edge_index >= num_regions).any():
                    result.passed = False
                    result.errors.append(f"{edge_type[1]} edges have invalid indices")
    
    if EDGE_TYPE_REGION_HAS_VARIANT in graph.edge_types:
        edge_index = graph[EDGE_TYPE_REGION_HAS_VARIANT].edge_index
        if edge_index.numel() > 0:
            if (edge_index[0] < 0).any() or (edge_index[0] >= num_regions).any():
                result.passed = False
                result.errors.append("Region-variant edges have invalid region indices")
            if num_variants > 0:
                if (edge_index[1] < 0).any() or (edge_index[1] >= num_variants).any():
                    result.passed = False
                    result.errors.append("Region-variant edges have invalid variant indices")
    
    regions_with_edges = set()
    for edge_type in [EDGE_TYPE_MOBILITY, EDGE_TYPE_DISTANCE, EDGE_TYPE_NEIGHBOURHOOD]:
        if edge_type in graph.edge_types:
            edge_index = graph[edge_type].edge_index
            if edge_index.numel() > 0:
                regions_with_edges.update(edge_index[0].tolist())
                regions_with_edges.update(edge_index[1].tolist())
    
    if EDGE_TYPE_REGION_HAS_VARIANT in graph.edge_types:
        edge_index = graph[EDGE_TYPE_REGION_HAS_VARIANT].edge_index
        if edge_index.numel() > 0:
            regions_with_edges.update(edge_index[0].tolist())
    
    disconnected = num_regions - len(regions_with_edges)
    if disconnected > 0:
        result.passed = False
        result.errors.append(f"{disconnected} disconnected regions")
    
    if hasattr(graph, 'history_graphs'):
        none_count = sum(1 for g in graph.history_graphs if g is None)
        if none_count > 0:
            result.warnings.append(f"{none_count} history graphs are None")
        result.stats['num_history'] = len(graph.history_graphs)
    
    if hasattr(graph, 'future_graphs'):
        none_count = sum(1 for g in graph.future_graphs if g is None)
        if none_count > 0:
            result.warnings.append(f"{none_count} future graphs are None")
        result.stats['num_future'] = len(graph.future_graphs)
    
    if variant.num_nodes > 0 and hasattr(variant, 'variant_exists'):
        exists_count = variant.variant_exists.sum().item()
        result.stats['variants_with_data'] = exists_count
        if exists_count == 0:
            result.warnings.append("No variants have data at this date")
    
    result.stats['num_mobility_edges'] = graph[EDGE_TYPE_MOBILITY].num_edges if EDGE_TYPE_MOBILITY in graph.edge_types else 0
    result.stats['num_variant_edges'] = graph[EDGE_TYPE_REGION_HAS_VARIANT].num_edges if EDGE_TYPE_REGION_HAS_VARIANT in graph.edge_types else 0
    
    if verbose:
        status = "PASS" if result.passed else "FAIL"
        print(f"  [{status}] {file_path.name}: {result.date}")
        if result.errors:
            for e in result.errors:
                print(f"      ERROR: {e}")
        if result.warnings:
            for w in result.warnings:
                print(f"      WARNING: {w}")
    
    return result


def validate_graph_directory(
    directory: Path,
    sample_size: Optional[int] = None,
    verbose: bool = False
) -> List[GraphValidationResult]:
    """
    Validate all graphs in a directory.
    
    Args:
        directory: Path to directory containing .pt graph files.
        sample_size: If set, only validate a random sample of this many graphs.
        verbose: If True, print detailed output for each graph.
    
    Returns:
        List of GraphValidationResult objects.
    """
    if not directory.exists():
        print(f"Directory does not exist: {directory}")
        return []
    
    graph_files = sorted(directory.glob("graph_*.pt"))
    
    if len(graph_files) == 0:
        print(f"No graph files found in {directory}")
        return []
    
    if sample_size and sample_size < len(graph_files):
        print(f"Sampling {sample_size} graphs from {len(graph_files)} total")
        graph_files = random.sample(graph_files, sample_size)
        graph_files = sorted(graph_files)
    
    print(f"Validating {len(graph_files)} graphs in {directory}...")
    
    results = []
    for i, file_path in enumerate(graph_files):
        if not verbose and (i + 1) % 50 == 0:
            print(f"  Progress: {i+1}/{len(graph_files)}")
        
        result = validate_single_graph(file_path, verbose=verbose)
        results.append(result)
    
    return results


def print_summary(results: List[GraphValidationResult], title: str):
    """Print a summary of validation results."""
    if not results:
        print(f"\n{title}: No graphs validated")
        return
    
    print(f"{title}")

    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed
    
    print(f"Total graphs: {len(results)}")
    print(f"Passed: {passed} ({100*passed/len(results):.1f}%)")
    print(f"Failed: {failed} ({100*failed/len(results):.1f}%)")
    
    error_counts = defaultdict(int)
    for r in results:
        for e in r.errors:
            error_counts[e] += 1
    
    if error_counts:
        print(f"\nError breakdown:")
        for error, count in sorted(error_counts.items(), key=lambda x: -x[1]):
            print(f"  {count:4d}x {error}")
    
    warning_counts = defaultdict(int)
    for r in results:
        for w in r.warnings:
            warning_counts[w] += 1
    
    if warning_counts:
        print(f"\nWarning breakdown:")
        for warning, count in sorted(warning_counts.items(), key=lambda x: -x[1]):
            print(f"  {count:4d}x {warning}")
    
    if results[0].stats:
        print(f"\nStatistics across all graphs:")
        
        for key in ['num_regions', 'num_variants', 'num_mobility_edges', 'num_variant_edges']:
            if key in results[0].stats:
                values = [r.stats.get(key, 0) for r in results]
                print(f"  {key}: min={min(values)}, max={max(values)}, mean={np.mean(values):.1f}")
    
    holdout_count = sum(1 for r in results if r.is_holdout)
    train_count = len(results) - holdout_count
    print(f"\nTrain/Holdout split: {train_count} train, {holdout_count} holdout")
    
    if failed > 0:
        print(f"\nFailed graphs ({failed} total):")
        for r in results:
            if not r.passed:
                print(f"  {r.date}: {'; '.join(r.errors)}")


def main():
    parser = argparse.ArgumentParser(
        description="Validate all built graphs"
    )
    parser.add_argument("--weekly", action="store_true",
                       help="Validate weekly graphs only")
    parser.add_argument("--daily", action="store_true",
                       help="Validate daily graphs only")
    parser.add_argument("--sample", type=int, default=None,
                       help="Validate a random sample of N graphs")
    parser.add_argument("--verbose", action="store_true",
                       help="Show detailed output for each graph")
    parser.add_argument("--dir", type=str, default=None,
                       help="Custom directory to validate")
    
    args = parser.parse_args()
    
    if args.dir:
        results = validate_graph_directory(
            Path(args.dir),
            sample_size=args.sample,
            verbose=args.verbose
        )
        print_summary(results, f"VALIDATION: {args.dir}")
    else:
        validate_weekly = not args.daily
        validate_daily = not args.weekly
        
        if validate_weekly:
            weekly_results = validate_graph_directory(
                WEEKLY_GRAPHS_PATH,
                sample_size=args.sample,
                verbose=args.verbose
            )
            print_summary(weekly_results, "WEEKLY GRAPHS VALIDATION")
        
        if validate_daily:
            daily_results = validate_graph_directory(
                DAILY_GRAPHS_PATH,
                sample_size=args.sample,
                verbose=args.verbose
            )
            print_summary(daily_results, "DAILY GRAPHS VALIDATION")
    
    print("\nValidation completed.")


if __name__ == "__main__":
    main()

