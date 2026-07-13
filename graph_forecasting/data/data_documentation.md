# data/

Data store for the pipeline — raw inputs and generated outputs. 
all paths are defined in [config.py](../config.py). Most subfolders carry a `.mkd` doc describing
their contents in detail.

## input/

Raw source data (mostly not tracked in git; place files here per `config.py`):

| Subfolder | Contents |
|-----------|----------|
| `variants/` | Raw DAKI SARS-CoV-2 sequence parquet + region-aggregated variant CSVs |
| `regions/` | Region reference table (`raumgliederungen-referenzen-2023.xlsx`) → `region_mapping.csv` |
| `region_features/` | Per-level general feature CSVs (county / AMR / ROR / state / country) |
| `connectedness/` | Mobility, county-neighbourship, and county-distance edge lists |
| `maps/` | Shapefiles for counties, AMRs, RORs, and states |
| `covid_phases/` | `phases.csv` — pandemic phase ranges (phase 8 is the holdout period) |
| `socioeconomic_deprivation/` | GISD deprivation index (`GISD_Bund_Kreis.csv`) |

## output/

Products written by the pipeline:

- `region_features/` — per-level region feature CSVs (input to graph building)
- `variant_features_lagged/` — lagged variant features (incl. `country_features.csv`)
- `graphs/` — `HeteroData` `.pt` files: `daily/`, `weekly/`, and `weekly_no_filter/`
- `mobility_filtered.csv` — thresholded mobility edges

Intermediate artefacts (aggregated variants, variant features) are written under `data/artifacts/`.
