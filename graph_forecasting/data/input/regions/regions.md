# `regions/`

County → AMR/ROR/state crosswalk with settlement-structure types.

```
regions/
├── raumgliederungen-referenzen-2023.xlsx   # BBSR source workbook
└── region_mapping.csv                       # generated crosswalk
```

## `raumgliederungen-referenzen-2023.xlsx`

Excel workbook. Sheets: `Nutzungshinweise`, `Administrativ`,
`Gemeindereferenz (inkl. Kreise)`, `Kreisreferenz`, `Bundeswahlkreise`,
`Metropolregionen`, `Grenzregionen`. The `Kreisreferenz` sheet is the source for the
crosswalk (county `KRS2023`, AMR `KAM2023`, ROR `KRO2023`, state `BLD2023`, and settlement
types `KTU2023`/`SAM2023`/`RTU2023`).

## `region_mapping.csv`

One row per county.

| Column | Description |
|--------|-------------|
| `COUNTY_CODE` | County code |
| `COUNTY_NAME` | County name (quoted) |
| `AMR_CODE` | Labor Market Region code |
| `AMR_NAME` | Labor Market Region name |
| `ROR_CODE` | Spatial Planning Region code |
| `ROR_NAME` | Spatial Planning Region name |
| `state_id` | Federal state code |
| `STATE_NAME` | Federal state name |
| `COUNTY_SETTLEMENT_TYPE_CODE` | County settlement type code |
| `COUNTY_SETTLEMENT_TYPE_NAME` | County settlement type name |
| `AMR_SETTLEMENT_TYPE_CODE` | AMR settlement type code |
| `AMR_SETTLEMENT_TYPE_NAME` | AMR settlement type name |
| `ROR_SETTLEMENT_TYPE_CODE` | ROR settlement type code |
| `ROR_SETTLEMENT_TYPE_NAME` | ROR settlement type name |
