#!/bin/bash
#SBATCH --job-name=covid_pipeline
#SBATCH --time=4-00:00:00
#SBATCH --output=artifacts/pipeline_logs/pipeline_%j_%N.log
#SBATCH --error=artifacts/pipeline_logs/pipeline_%j_%N.err
# Cluster-specific SLURM details removed for submission — fill in for your
# own cluster. See the main README ("Running on a SLURM cluster").
#SBATCH --partition=REPLACE_ME_CPU_PARTITION
#SBATCH --account=REPLACE_ME_SLURM_ACCOUNT
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G

# Change to the script directory (set to your checkout's graph_forecasting dir)
cd REPLACE_ME_PROJECT_DIR/graph_forecasting

# Create logs directory if it doesn't exist
mkdir -p artifacts/pipeline_logs

# Activate conda environment (set to your conda base and env name)
source REPLACE_ME_CONDA_BASE/bin/activate covid

# Print environment info
echo "COVID-19 Pipeline Job Information"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Started at: $(date)"
echo "Working directory: $(pwd)"
echo "Python version: $(python --version)"
echo "Conda environment: $CONDA_DEFAULT_ENV"
echo ""

# Run the full pipeline script
python run_pipeline.py

# Capture exit status
EXIT_STATUS=$?

echo ""
echo "Pipeline finished at: $(date)"
echo "Exit status: $EXIT_STATUS"

exit $EXIT_STATUS
