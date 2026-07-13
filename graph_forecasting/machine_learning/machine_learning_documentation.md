# machine_learning/ — Stage 3

GNN modelling framework: trains and cross-validates models on the `HeteroData` graphs from
[graph_building/](../graph_building/) to predict variant prevalence and region↔variant links.

## Run an experiment

```bash
python -m machine_learning.experiments.run_experiment --list          # list experiments
python -m machine_learning.experiments.run_experiment <experiment_name>
```

For clusters, `experiments/submit_array.py` / `submit_all.py` submit SLURM array jobs.

## Subpackages

| Package | Contents |
|---------|----------|
| `models/` | `VariantGNN` (HeteroGAT) + `VariantGNN_LSTM`, region-only `BaseGCN` / `BaseGCN_LSTM`, and the `LastModel` persistence baseline; `factory.py` dispatches by type string. See [models/model.mkd](models/model.mkd). |
| `tasks/` | Prediction tasks: `node_prediction`, `link_prediction`, `edge_attribute` (registered in `task_registry.py`) |
| `metrics/` | Classification, regression, and link-prediction metrics |
| `evaluation/` | Expanding-window cross-validation (`expanding_window.py`, `fold_evaluator.py`) |
| `training/` | PyTorch Lightning `trainer.py` |
| `data/` | `dataloader.py`, `graph_dataset.py` (loading + normalization stats) |
| `experiments/` | Experiment orchestration (`coordinator.py`, `runner.py`, `run_experiment.py`), configs under `defaults/`, and SLURM submission helpers |

ML-specific settings live in [machine_learning/config.py](config.py) and
`experiments/defaults/`.
