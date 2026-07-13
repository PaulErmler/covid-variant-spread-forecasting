# graph_building/ — Stage 2

Assembles the prepared data into PyTorch Geometric `HeteroData` temporal graphs. Each graph has
**region** and **variant** nodes with `region↔region` (mobility, distance, neighbourhood) and
`region↔variant` (has / in) edges, plus history and future snapshots for temporal prediction.

## Run

```bash
python -m graph_building.run_graph_building   # from graph_forecasting/
```

(also runs as Stage 2 of [run_pipeline.py](../run_pipeline.py), which builds both filtered and
unfiltered edge sets). Entry point [run_graph_building.py](run_graph_building.py) exposes
`run_build(no_filter=..., weekly_subdir=...)`.

## Key files

- [graph_builder.py](graph_builder.py) — `GraphBuilder`, the core build logic
- [validate_all_graphs.py](validate_all_graphs.py) — post-build validation
- `utilities/` — builders and helpers:
  - `region_selector.py` — mixed-granularity region selection (`RegionSelector`)
  - `county_edge_builder.py`, `variant_edge_builder.py` — edge construction
  - `region_feature_builder.py`, `variant_feature_builder.py` — node features
  - `feature_utils.py`, `date_utils.py`, `phase_utils.py` — dates, phases, column classification

Output `.pt` graphs land in `data/output/graphs/{daily,weekly,weekly_no_filter}/`.
See [graph_building.mkd](graph_building.mkd) for the full graph schema and design.
