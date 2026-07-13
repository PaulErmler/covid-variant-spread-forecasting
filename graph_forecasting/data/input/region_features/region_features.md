# `region_features/`

Daily feature tables, one CSV per region level. One row per (region, `day_idx`).
The full column list is in `sample_data/region_features/general_features_columns.csv`.

```
region_features/
├── county_general_features.csv
├── amr_general_features.csv
├── ror_general_features.csv
├── state_general_features.csv
└── country_general_features.csv
```

## Identifier columns

| File | Region key | Time key |
|------|------------|----------|
| `county_general_features.csv` | `county_id` | `day_idx` |
| `state_general_features.csv` | `state_id` | `day_idx` |
| `amr_general_features.csv` | `KAM2023` | `day_idx` |
| `ror_general_features.csv` | `KRO2023` | `day_idx` |
| `country_general_features.csv` | *(none)* | `day_idx` |

`day_idx` = `YYYY-MM-DD`.

## Column groups (base names, before lag suffixes)

- **Case dynamics**: `newly_infected`, `newly_infected_log2`, `newly_infected_log10`,
  `newly_infected_7d_sum`, `newly_infected_7d_sum_7d_mean`, and their `_norm` variants;
  `linear_trend_free_*` / `past_linear_trend_free_*` (+ intercepts).
- **Other epi**: `new_deaths`, `new_deaths_7d_sum`, `new_deaths_7d_sum_7d_mean`,
  `hospitalisations_7d_sum`(`_norm`), `at_risk_age`, `immunity_index`, `contact_index`.
- **Weather**: `temperature_min`, `temperature_max`, `temperature_mean`.
- **Mobility**: `mobility_influx`, `mobility_outflux`, `total_devices_today_x/_y`.
- **Calendar**: `sin_/cos_` of `week`, `month`, `weekday`.
- **Geography / size**: `latitude`, `longitude`, `total_area`, `covered_area_perc`,
  `covered_pop_perc`, `total_pop`, `density.km2`, `population density`.
- **Demographics**: population/age/sex bands `EW_*`, households `HH_*`, vehicles `FZ_*`,
  cars `PKW_GEW`/`PKW_PRI`, `BEV_TAG`/`BEV_NACHT`, `school_children`, with `_over_population`
  and `_over_num_households` share variants.

## Lag / lead suffixes

The eight incidence base names
(`newly_infected`, `newly_infected_log2`, `newly_infected_log10`, `newly_infected_7d_sum`,
`newly_infected_7d_sum_7d_mean`, and their three `_norm` variants) are expanded with:

- `<base>` — value at `day_idx` (lag 0)
- `<base>_minus_N` — value N days earlier (`N` = 1…60)
- `<base>_plus_N` — value N days ahead / prediction target (`N` = 1…60)
