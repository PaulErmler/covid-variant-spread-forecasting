"""
Analysis registry.

An analysis is a named bundle of experiments with per-experiment run counts.
Two comparison studies:
- case_prediction_h{0..3}: region case prediction, 4 models + persistence baseline.
- variant_prediction: region<->variant link (spread) prediction, all horizons,
  variant models + persistence baseline.

num_runs = GNN_NUM_RUNS for the stochastic GNNs, PERSISTENCE_NUM_RUNS for the
deterministic persistence baseline.
"""

from typing import List, Dict

from .analysis_config import AnalysisConfig, ExperimentInAnalysis
from .constants import (
    HORIZONS,
    GNN_NUM_RUNS,
    PERSISTENCE_NUM_RUNS,
    CASE_MODEL_KEYS,
    CASE_NO_FILTER_MODEL_KEYS,
    LINK_MODEL_KEYS,
    LINK_NO_FILTER_MODEL_KEYS,
)

# Filtered case models + unfiltered variant ablations.
_CASE_KEYS = [*CASE_MODEL_KEYS, *CASE_NO_FILTER_MODEL_KEYS]


def _case_analysis(horizon: int) -> AnalysisConfig:
    """Case-prediction comparison at one horizon (case models + unfiltered variants + persistence)."""
    return AnalysisConfig(
        name=f"case_prediction_h{horizon}",
        group="case_predictions",
        experiments=[
            *[ExperimentInAnalysis(f"case_{k}_h{horizon}", num_runs=GNN_NUM_RUNS) for k in _CASE_KEYS],
            ExperimentInAnalysis(f"case_persistence_h{horizon}", num_runs=PERSISTENCE_NUM_RUNS),
        ],
        description=f"Case prediction at horizon {horizon}: {len(_CASE_KEYS)} models (incl. unfiltered variants) + persistence",
    )


ANALYSES: Dict[str, AnalysisConfig] = {
    # Study 1 — case prediction: one analysis per horizon.
    **{f"case_prediction_h{h}": _case_analysis(h) for h in HORIZONS},

    # Study 2 — region<->variant link (spread) prediction: all horizons in one analysis.
    "variant_prediction": AnalysisConfig(
        name="variant_prediction",
        experiments=[
            *[ExperimentInAnalysis(f"variant_link_{k}_h{h}", num_runs=GNN_NUM_RUNS)
              for k in LINK_MODEL_KEYS for h in HORIZONS],
            *[ExperimentInAnalysis(f"variant_link_persistence_h{h}", num_runs=PERSISTENCE_NUM_RUNS)
              for h in HORIZONS],
        ],
        description="Variant spread / link prediction at all horizons: variant models + persistence baseline",
    ),

    # Study 2b — same spread study on the UNFILTERED graph (filter ablation).
    "variant_prediction_no_filter": AnalysisConfig(
        name="variant_prediction_no_filter",
        experiments=[
            *[ExperimentInAnalysis(f"variant_link_{k}_h{h}", num_runs=GNN_NUM_RUNS)
              for k in LINK_NO_FILTER_MODEL_KEYS for h in HORIZONS],
            *[ExperimentInAnalysis(f"variant_link_persistence_no_filter_h{h}",
                                   num_runs=PERSISTENCE_NUM_RUNS)
              for h in HORIZONS],
        ],
        description="Variant spread / link prediction on the UNFILTERED graph: variant models + persistence baseline",
    ),
}


def get_analysis(name: str) -> AnalysisConfig:
    """Get analysis configuration by name."""
    if name not in ANALYSES:
        raise ValueError(
            f"Unknown analysis: '{name}'. Available: {list(ANALYSES.keys())}"
        )
    return ANALYSES[name]


def list_analyses() -> List[str]:
    """List all available analysis names."""
    return list(ANALYSES.keys())


def print_analysis_info(name: str = None) -> None:
    """Print information about a single analysis or every analysis."""
    if name is not None:
        c = get_analysis(name)
        print(f"\nAnalysis: {c.name}")
        print(f"  {c.description}")
        print(f"  Total runs: {c.total_runs()}")
        print(f"  Experiments:")
        for exp in c.experiments:
            print(f"    - {exp.name}: {exp.num_runs} run(s)")
    else:
        print("\nAvailable Analyses:")
        for analysis_name in list_analyses():
            c = get_analysis(analysis_name)
            print(f"\n{analysis_name}:")
            print(f"  {c.description}")
            print(f"  Experiments: {len(c.experiments)}, Total runs: {c.total_runs()}")
