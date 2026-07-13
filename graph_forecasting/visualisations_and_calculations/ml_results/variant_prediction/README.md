# Variant prediction visualisations

Visualisations for the region↔variant **link-prediction** results
(`artifacts/analyses/variant_prediction/`), mirroring the case-prediction suite
one directory up and reusing its phase shading, table bolding and choropleth
helpers. Plots are produced for every discovered model (currently `persistence`
and `variantgat`; a future `variant_link_lstm` → `variantgatlstm` is picked up
automatically).

## Run

```bash
conda run -n covid python -m visualisations_and_calculations.ml_results.variant_prediction.run_all
# skip the (numerous) snapshots:  --skip snapshots
```

Individual deliverables can be run as modules too, e.g.
`python -m visualisations_and_calculations.ml_results.variant_prediction.summary_tables`.

Output root: `images/ml_results/variant_prediction/`
(honours `ML_RESULTS_DIR` / `ML_ANALYSES_NAME`).

## Deliverables

| Module | Output | What |
|--------|--------|------|
| `edges_over_time.py` | `graph_overview/edges_variants_over_time` | positive/negative edges + #variants (right axis) over time; cases + sequences below |
| `summary_tables.py` | `tables/summary/variant_summary_by_phase_h{H}` | one per-phase table; rows = model × scope (`all`, top 3/15/30 by edges, top 15 global), columns split all vs first-time edges, with `n` = folds in phase. **Bold** = best in column, blue fill = beats the Last baseline at the same scope |
| `metrics_over_time.py` | `over_time/{all_edges,all_edges_top30,first_time,first_time_top30}/{metric}/h{H}` | per-model metric over target dates (phase-shaded, y autoscaled), with cases + #variants panel below; all/first-time edges × all/top-30 variants |
| `phase_metric_maps.py` | `phase_maps/{metric}/all_models_h{H}[_top30]` | GNN models × phases choropleth grid per metric, **per horizon** (persistence baseline excluded); top-30 version. Colour scale runs from the lowest observed value to the metric max. Grey region = metric undefined (NaN) there |
| `snapshot_maps.py` | `snapshot_maps/{model}/h{H}/{phase}/{date}[_only_new].png` | true + wrongly-predicted spread on the map+circle layout, coloured by outcome (see below); GNN models only, split by horizon |
| `snapshot_maps_with_current.py` | `snapshot_maps_with_current{,_highlight_BA.1.1_BA.2_BA.2.9,_new_edges}/{model}/h{H}/{phase}/{date}.png` | two panels side by side: current spread at the source date vs the prediction H+1 weeks later. Three views (`--view`): `full` (right = full outcome colours), `highlight` (BA.1.1/BA.2/BA.2.9 in fixed per-lineage colours on the left, outcome colours on the right, rest faint grey; phases 4-7), `new_edges` (right shows only the genuinely new edges — dark green = predicted, orange = missed) |
| `snapshot_maps_per_variant.py` | `snapshot_maps_per_variant/rank{NNN}_{variant}/h{H}/{phase}_{date}.png` | the same two-panel view highlighting one variant at a time, for 30 variants (the 10 largest by total spread + 20 random, each folder tagged with its global rank). All horizons, only the dates where the variant appears, phase in the filename. Base map reused across dates for speed |

### Snapshot colours

Every edge that *truly* exists at the target date (plus false positives) is drawn:

- **dark green** — new spread, correctly predicted (TP, first-time)
- **light green** — existing spread, correctly kept (TP, already present)
- **yellow** — existing spread the model dropped (FN, already present)
- **orange** — new spread the model missed (FN, first-time)
- **red** — predicted spread that didn't happen (FP)

The `_only_new` variant keeps just the genuinely new edges (dark green = predicted,
orange = missed).

## Notes

- Predicted edges are binarised at logit > 0.5 to match the evaluator's saved
  `metrics.json`; the loader is validated against those values.
- Only test-set predictions are loaded — `predictions.pt` is written from the
  held-out test graphs alone, so train/val never enter the plots.
- "Top X" is the X variants with the most existing edges in the graph **at each
  prediction date**, not the overall largest variants.
- Tables/maps aggregate across runs (per-run metric, then averaged); snapshots
  use a single run (default `run_0`) as an illustrative example.
- Confusion counts are cached at `.cache/ml_results/analyses/variant_confusion_by_edges.parquet`;
  graph-derived stats at `.cache/ml_results/variant_graph_stats.parquet`.
