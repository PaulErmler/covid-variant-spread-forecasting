# From Sequences to Forecasts: Assessing the Potential of Regional Genomic Surveillance Data for Graph-Based Forecasting

Forecasting the spread of SARS-CoV-2 variants across German regions with heterogeneous
graph neural networks. Weekly variant sequence, case, mobility and geographic data are turned
into series of heterogenous graphs with region + variant nodes and used to train GAT-based models that predict
case indcidence rates and links between region and variant nodes. 

## Setup

```bash
conda env create -f environment.yml   # creates env "covid" (Python 3.12)
conda activate covid
```
## Pipeline

The work runs in four stages, all under [graph_forecasting/](graph_forecasting/):

1. **Data preparation** — parse regions/variants, engineer features, build mobility edges.
2. **Graph building** — assemble daily/weekly PyG `HeteroData` temporal graphs.
3. **Machine learning** — train and cross-validate GNN models on the graphs.
4. **Visualisations & calculations** — figures and analysis of the data and model results.

### Run it

```bash
cd graph_forecasting

# Stages 1 + 2 (data prep, then filtered & unfiltered graph building)
python run_pipeline.py

# Stage 3: train a model (see available experiments with --list)
python -m machine_learning.experiments.run_experiment <experiment_name>

# Stage 4: regenerate figures
python -m visualisations_and_calculations.run_all
```

On a SLURM cluster, submit the full pipeline with `sbatch submit_pipeline.sh`.

### Running on a SLURM cluster

Cluster-specific SLURM details are
placeholders of the form `REPLACE_ME_*`. The Python job-submission code reads
these from 
[graph_forecasting/machine_learning/experiments/constants.py](graph_forecasting/machine_learning/experiments/constants.py) —
edit them there:

- `SLURM_ACCOUNT` — your SLURM account (`#SBATCH --account`)
- `SLURM_CPU_PARTITION` / `SLURM_GPU_PARTITION` — CPU/GPU partitions (`#SBATCH --partition`)
- `SLURM_CONSTRAINT` — node constraint (`#SBATCH --constraint`)
- `SLURM_GPU_TYPE` — GPU type for `#SBATCH --gpus=<type>:N`
- `SCRATCH_BASE` — cluster scratch directory for heavy temporary artifacts

The standalone batch script
[graph_forecasting/submit_pipeline.sh](graph_forecasting/submit_pipeline.sh)
cannot import Python constants, so edit its `REPLACE_ME_*` placeholders
directly: the `#SBATCH --partition` / `--account` lines, the project checkout
path (`REPLACE_ME_PROJECT_DIR`), and the conda base (`REPLACE_ME_CONDA_BASE`).

## Layout

```
graph_forecasting/
├── config.py                      # central paths, dates, and parameters
├── run_pipeline.py                # data prep + graph building entry point
├── submit_pipeline.sh             # SLURM batch job
├── data/                          # input data + generated outputs (data store, not code)
├── data_preparation/              # Stage 1: parsing + feature engineering
├── graph_building/                # Stage 2: HeteroData temporal graphs
├── machine_learning/              # Stage 3: GNN models, tasks, training, experiments
└── visualisations_and_calculations/  # Stage 4: plots and analyses
artifacts/                         # generated images and calculations
environment.yml                    # conda environment
```
