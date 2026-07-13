#!/usr/bin/env python3
"""
Full COVID-19 Data Processing Pipeline

This script runs the complete data processing and graph building pipeline:
1. Data Preparation - Process raw data, engineer features, and prepare datasets
2. Graph Building - Construct temporal graphs from processed data

The pipeline executes both stages sequentially. If any stage fails, the pipeline
will stop and report the error.
"""

import sys
from pathlib import Path
from datetime import datetime

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def main():
    """Run the complete data processing pipeline."""
    start_time = datetime.now()
    print(f"\nStarting pipeline at {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    print("STAGE 1: DATA PREPARATION")
    try:
        from data_preparation.run_data_prepratation import main as data_prep_main
        data_prep_main()
    except Exception as e:
        print(f"\nData preparation failed: {type(e).__name__}: {e}")
        sys.exit(1)

    # Both edge-filter rulesets: filtered and unfiltered
    print("STAGE 2: GRAPH BUILDING")
    try:
        from graph_building.run_graph_building import run_build

        print("\n--- 2a: Filtered graphs (data/output/graphs/weekly) ---")
        run_build(no_filter=False, weekly_subdir="weekly")

        print("\n--- 2b: Unfiltered graphs (data/output/graphs/weekly_no_filter) ---")
        run_build(no_filter=True, weekly_subdir="weekly_no_filter")
    except Exception as e:
        print(f"\nGraph building failed: {type(e).__name__}: {e}")
        sys.exit(1)

    end_time = datetime.now()
    duration = end_time - start_time
    
    print(f"Pipeline completed successfully in {duration}")


if __name__ == "__main__":
    main()
