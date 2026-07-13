"""Shared constants for the experiment suite (registry, analyses, submit_array)."""

from pathlib import Path

# Forecast horizons (H = H+1 weeks ahead).
HORIZONS = [0, 1, 2, 3]

# Runs per GNN (variance); persistence is deterministic.
GNN_NUM_RUNS = 5
PERSISTENCE_NUM_RUNS = 1

# Per-study model keys (persistence is added by the analysis builders).
CASE_MODEL_KEYS = ["basegcn", "basegcn_lstm", "variantgnn", "variantgnn_lstm"]
LINK_MODEL_KEYS = ["variantgnn", "variantgnn_lstm"]

# Unfiltered-graph variants of the variant models (case-study filter ablation).
CASE_NO_FILTER_MODEL_KEYS = ["variantgnn_no_filter", "variantgnn_lstm_no_filter"]

# Unfiltered-graph variants for the variant-spread / link study (filter ablation).
LINK_NO_FILTER_MODEL_KEYS = ["variantgnn_no_filter", "variantgnn_lstm_no_filter"]

DEFAULT_GRAPH_DIR = "data/output/graphs/weekly"
# *_no_filter experiments train on the unfiltered graph (routed at submit time).
NO_FILTER_GRAPH_DIR = "data/output/graphs/weekly_no_filter"
NO_FILTER_MARKER = "no_filter"

# SLURM caps array index span -> chunk manifests above this.
SLURM_MAX_ARRAY_SIZE = 10000

# Production array resources.
PROD_CPUS_PER_TASK = 4
PROD_MEM = "12G"
PROD_MAX_CONCURRENT = 300
# ---------------------------------------------------------------------------
# Cluster-specific SLURM settings — SINGLE SOURCE OF TRUTH.
#
# These are intentionally left as placeholders for submission. Fill in the
# values for your own SLURM cluster here (and only here); everything else
# imports them from this module. See the main README for details.
# ---------------------------------------------------------------------------
SLURM_ACCOUNT = "REPLACE_ME_SLURM_ACCOUNT"        # #SBATCH --account
SLURM_CPU_PARTITION = "REPLACE_ME_CPU_PARTITION"  # CPU #SBATCH --partition
SLURM_GPU_PARTITION = "REPLACE_ME_GPU_PARTITION"  # GPU #SBATCH --partition
SLURM_CONSTRAINT = "REPLACE_ME_SLURM_CONSTRAINT"  # #SBATCH --constraint
SLURM_GPU_TYPE = "REPLACE_ME_GPU_TYPE"            # #SBATCH --gpus=<type>:N

# Heavy, temporary artifacts (checkpoints, full metrics) go to scratch, off the
# home quota. Point this at your cluster scratch directory.
SCRATCH_BASE = Path("REPLACE_ME_SCRATCH_BASE")

# Backwards-compatible aliases (default partition/account/constraint).
DEFAULT_PARTITION = SLURM_CPU_PARTITION
DEFAULT_ACCOUNT = SLURM_ACCOUNT
DEFAULT_CONSTRAINT = SLURM_CONSTRAINT


def scratch_mirror(home_dir) -> Path:
    """Map a home artifacts dir to its scratch twin (same path tail after 'artifacts')."""
    parts = Path(home_dir).parts
    if "artifacts" in parts:
        return SCRATCH_BASE.joinpath(*parts[parts.index("artifacts") + 1:])
    return SCRATCH_BASE / Path(home_dir).name
