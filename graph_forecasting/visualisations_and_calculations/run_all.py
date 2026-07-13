"""
Run every thesis visualisation script in sequence.

Usage:
    python -m visualisations_and_calculations.run_all          # from graph_forecasting/
    python visualisations_and_calculations/run_all.py           # from graph_forecasting/

Each script is executed as a subprocess so that its own argparse defaults
are used and any failure is isolated from the rest.
"""

import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).parent

REGION_SCRIPTS = [
    SCRIPTS_DIR / "region_visualisations" / "german_regions_overview.py",
    SCRIPTS_DIR / "region_visualisations" / "cross_state_region_check.py",
    SCRIPTS_DIR / "region_visualisations" / "cross_state_region_map.py",
    SCRIPTS_DIR / "region_visualisations" / "ror_aggregation_visualiser.py",
]

THRESHOLD_SCRIPTS = [
    SCRIPTS_DIR / "threshold_explorations" / "check_logit_cap.py",
    SCRIPTS_DIR / "threshold_explorations" / "check_prevalence_cap.py",
    SCRIPTS_DIR / "threshold_explorations" / "logit_cap_visualisation.py",
    SCRIPTS_DIR / "threshold_explorations" / "prevalence_cap_visualisation.py",
    SCRIPTS_DIR / "threshold_explorations" / "variant_edge_retention_visualisation.py",
]

GRAPH_SCRIPTS = [
    SCRIPTS_DIR / "graph_visualisations" / "single_graph_snapshot.py",
    SCRIPTS_DIR / "graph_visualisations" / "graph_panel_overview.py",
]

DATASET_ANALYSIS_SCRIPTS = [
    SCRIPTS_DIR / "dataset_analysis" / "sequencing_rate_visualisation.py",
    SCRIPTS_DIR / "dataset_analysis" / "sequencing_rate_monthly_visualisation.py",
    SCRIPTS_DIR / "dataset_analysis" / "phase_stats_visualisation.py",
    SCRIPTS_DIR / "dataset_analysis" / "state_phase_overview.py",
    SCRIPTS_DIR / "dataset_analysis" / "lineage_frequency_visualisation.py",
    SCRIPTS_DIR / "dataset_analysis" / "variant_proportion_tables.py",
    SCRIPTS_DIR / "dataset_analysis" / "regional_differences" / "regional_metric_maps.py",
    SCRIPTS_DIR / "dataset_analysis" / "regional_differences" / "sequences_per_population_visualisation.py",
    SCRIPTS_DIR / "dataset_analysis" / "regional_differences" / "regional_clustering_visualisation.py",
    SCRIPTS_DIR / "dataset_analysis" / "regional_differences" / "regional_variant_development.py",
]

CALCULATION_SCRIPTS = [
    SCRIPTS_DIR / "dataset_stats" / "genome_sequence_stats.py",
]

ALL_SCRIPTS = (
    REGION_SCRIPTS + THRESHOLD_SCRIPTS + GRAPH_SCRIPTS
    + DATASET_ANALYSIS_SCRIPTS + CALCULATION_SCRIPTS
)


def run_script(script_path: Path) -> bool:
    """Run a single script. Returns True on success."""
    print(f"  Running: {script_path.relative_to(SCRIPTS_DIR)}")

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(SCRIPTS_DIR.parent),  # graph_forecasting/
    )

    if result.returncode != 0:
        print(f"\n  FAILED (exit code {result.returncode}): {script_path.name}")
        return False
    return True


def main():
    failed = []
    for script in ALL_SCRIPTS:
        if not script.exists():
            print(f"  SKIPPING (not found): {script}")
            failed.append(script)
            continue
        if not run_script(script):
            failed.append(script)

    print(f"  FINISHED — {len(ALL_SCRIPTS) - len(failed)}/{len(ALL_SCRIPTS)} succeeded")
    if failed:
        print("  Failed scripts:")
        for s in failed:
            print(f"    - {s.relative_to(SCRIPTS_DIR)}")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
