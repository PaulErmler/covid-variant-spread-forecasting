# `connectedness/`

Edge lists of pairwise inter-county measures, keyed by county code.

```
connectedness/
├── county_distance/edge_list.csv
├── county_neighbourship/edge_list.csv
└── mobility/timed_edge_list_normalized_scaled.csv
```

## `county_distance/edge_list.csv`

Header: `start,end,weight`

| Column | Type | Description |
|--------|------|-------------|
| `start` | int | Source county code |
| `end` | int | Destination county code |
| `weight` | float | Distance in metres |

## `county_neighbourship/edge_list.csv`

Header: `start,end,weight`

| Column | Type | Description |
|--------|------|-------------|
| `start` | int | Source county code |
| `end` | int | Neighbouring county code |
| `weight` | int | `1` (edge present) |

## `mobility/timed_edge_list_normalized_scaled.csv`

Header: `day_idx,start,end,weight,total_devices_today`

| Column | Type | Description |
|--------|------|-------------|
| `day_idx` | date `YYYY-MM-DD` | Day of the flow |
| `start` | int | Origin county code |
| `end` | int | Destination county code |
| `weight` | float | Normalized/scaled mobility flow origin→destination |
| `total_devices_today` | int | Total tracked devices that day |
