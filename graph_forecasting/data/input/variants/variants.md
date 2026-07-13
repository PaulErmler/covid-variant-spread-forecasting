# `variants/`

SARS-CoV-2 sequence data and its region-level aggregation into weekly lineage counts.

```
variants/
├── k5_SARS-CoV-2-Sequenzdaten_Deutschland_DAKI.parquet
└── region_aggregated/
    ├── county_aggregated_variant_data.csv
    ├── amr_aggregated_variant_data.csv
    ├── ror_aggregated_variant_data.csv
    ├── state_aggregated_variant_data.csv
    ├── data_processing_summary.csv
    └── _data_processing_summary.csv
```

## `k5_SARS-CoV-2-Sequenzdaten_Deutschland_DAKI.parquet`

Parquet, one row per sequenced sample.

| Column | Type | Description |
|--------|------|-------------|
| `SEQ_ID` | string | Unique sequence identifier |
| `lineage` | string | Pangolin lineage (e.g. `BA.1`) |
| `ONSET_DATE_APPROX` | timestamp | Approximate symptom onset date |
| `YEAR` | int | Year |
| `CALENDAR_WEEK` | int | ISO calendar week |
| `CALENDAR_YEAR_WEEK` | string | `YYYY-WW` |
| `EPI.REPORTING_STATE` | string | Federal state |
| `EPI.REPORTING_COUNTY` | string | County name |
| `EPI.REPORTING_COUNTY_CODE` | string | County code |
| `EPI.AGE_CATEGORY` | string | Age band |
| `EPI.SEX` | string | Sex |
| `SEQ_TYPE`, `SEQ_REASON`, `SAMPLE_TYPE` | string | Sequencing metadata |
| `SEQUENCING_LAB_STATE`, `SEQUENCING_LAB_POSTAL_CODE` | string | Sequencing lab location |
| `SENDING_LAB_STATE`, `SENDING_LAB_POSTAL_CODE` | string | Sending lab location |
| `conflict` | float | Pangolin conflict score |
| `ambiguity_score` | int | Sequence ambiguity |
| `version`, `pangolin_version`, `scorpio_version`, `constellation_version` | string | Tool versions |
| `is_designated` | bool | Designated lineage representative |
| `qc_status` | string | QC status |
| `qc_notes`, `note` | string | QC / assignment notes |
| `ALL_QCS_PASSED` | bool | Summary QC flag |

## `region_aggregated/*_aggregated_variant_data.csv`

Long-format weekly lineage counts, one file per region level.

Header: `region,region_level,region_name,lineage,CALENDAR_YEAR_WEEK,count`

| Column | Type | Description |
|--------|------|-------------|
| `region` | int/string | Region code |
| `region_level` | string | `county` / `amr` / `ror` / `state` |
| `region_name` | string | Region name (quoted) |
| `lineage` | string | SARS-CoV-2 lineage |
| `CALENDAR_YEAR_WEEK` | `YYYY-WW` | ISO week |
| `count` | int | Sequences of that lineage in that region-week |

## `data_processing_summary.csv`

Header: `region_level,total_records_aggregated,total_sequences_covered,unique_regions_covered`

| Column | Type | Description |
|--------|------|-------------|
| `region_level` | string | `county` / `amr` / `ror` / `state` |
| `total_records_aggregated` | int | Rows in that level's aggregated file |
| `total_sequences_covered` | int | Sequences represented |
| `unique_regions_covered` | int | Distinct regions |

`_data_processing_summary.csv` is the same table with an added `region_name` column.
