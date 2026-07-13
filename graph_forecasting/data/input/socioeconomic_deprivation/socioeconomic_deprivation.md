# `socioeconomic_deprivation/`

```
socioeconomic_deprivation/
└── GISD_Bund_Kreis.csv
```

## `GISD_Bund_Kreis.csv`

German Index of Socioeconomic Deprivation, one row per (county, year).

Header: `kreis_id,kreis_name,year,gisd_score,gisd_5,gisd_10,gisd_k`

| Column | Type | Description |
|--------|------|-------------|
| `kreis_id` | string | County code, zero-padded to 5 digits (e.g. `01001`) |
| `kreis_name` | string | County name (quoted) |
| `year` | int | Reference year |
| `gisd_score` | float | Continuous GISD score (0–1, higher = more deprived) |
| `gisd_5` | int | Quintile bucket (1–5) |
| `gisd_10` | int | Decile bucket (1–10) |
| `gisd_k` | int | Coarse class (1–3) |
