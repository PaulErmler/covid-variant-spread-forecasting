# data_preparation/ — Stage 1

Parses raw region and variant data, engineers features, and builds mobility edges, producing the
per-level CSVs that [graph_building/](../graph_building/) consumes.

## Run

```bash
python -m data_preparation.run_data_prepratation   # from graph_forecasting/
```

(also runs as Stage 1 of [run_pipeline.py](../run_pipeline.py)). Entry point:
[run_data_prepratation.py](run_data_prepratation.py).

## Steps (`scripts/`)

| Script | Role |
|--------|------|
| `region_parsing.py` | Normalise the region reference table → `region_mapping.csv` |
| `variant_parsing.py` | Parse/aggregate variant sequences by region level, week, and lineage |
| `general_feature_parsing.py` | Parse per-region general feature inputs |
| `variant_feature_engineering.py` | Engineer variant features (prevalence, proportion logits, max/time-since-max, …) |
| `variant_add_lagged_features.py` | Add lagged variant features |
| `state_features_aggregation.py` | Aggregate region features to state/country level |
| `augment_region_features.py` | Merge extra region features (e.g. deprivation) |
| `mobility_edge_processing.py` | Build the filtered mobility edge list |
| `check_mobility_symmetry.py` | Validate mobility-matrix symmetry |

Paths, date ranges, and feature parameters come from [config.py](../config.py).
