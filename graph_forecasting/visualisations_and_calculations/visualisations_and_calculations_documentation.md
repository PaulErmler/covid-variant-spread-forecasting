# visualisations_and_calculations/ — Stage 4

Figures and numeric analyses of the dataset and model results. Outputs are written to the
repo-level `artifacts/images/` and `artifacts/calculations/` folders.

## Run

```bash
python -m visualisations_and_calculations.run_all             # regenerate all figures
python -m visualisations_and_calculations.run_graph_visualiser
python -m visualisations_and_calculations.style_showcase      # plot-style reference
```

Each script runs its own module and accepts its own arguments;
[run_all.py](run_all.py) invokes them as subprocesses.

## Subfolders

| Folder | Focus |
|--------|-------|
| `common/` | Shared plotting helpers and styling |
| `dataset_analysis/`, `dataset_stats/` | Dataset overviews and summary statistics |
| `region_visualisations/` | Region-level plots |
| `graph_visualisations/`, `graph_visualiser/` | Graph structure visualisations |
| `map_visualiser/` | Choropleth maps |
| `threshold_explorations/` | Edge-filtering threshold studies |
| `ml_results/` | Model-result plots (see [ml_results/variant_prediction/README.md](ml_results/variant_prediction/README.md)) |
