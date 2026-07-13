# `covid_phases/`

```
covid_phases/
└── phases.csv
```

## `phases.csv`

Header: `phase,description,start_date,end_date`

| Column | Type | Description |
|--------|------|-------------|
| `phase` | string | Phase id — integer main phase or subphase (e.g. `6`, `6a`) |
| `description` | string | Human-readable label (quoted) |
| `start_date` | `YYYY-WW` | First ISO calendar week (inclusive) |
| `end_date` | `YYYY-WW` | Last ISO calendar week (inclusive) |
