from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_INPUT_PATH = PROJECT_ROOT / "data/input"
VARIANTS_INPUT_PATH = DATA_INPUT_PATH / "variants"
REGION_FEAUTRES_INPUT_PATH = DATA_INPUT_PATH / "region_features"
REGIONS_INPUT_PATH = DATA_INPUT_PATH / "regions"
SOCIOECONOMIC_DEPRIVATION_PATH = DATA_INPUT_PATH / "socioeconomic_deprivation"
GISD_KREIS_PATH = SOCIOECONOMIC_DEPRIVATION_PATH / "GISD_Bund_Kreis.csv"
OUTPUT_PATH = PROJECT_ROOT / "data/output"

# Data paths - all relative to PROJECT_ROOT
RAW_SEQUENCE_DATA_PATH = VARIANTS_INPUT_PATH / "k5_SARS-CoV-2-Sequenzdaten_Deutschland_DAKI.parquet"
COUNTY_GENERAL_FEATURES_PATH = REGION_FEAUTRES_INPUT_PATH / "county_general_features.csv"
AMR_GENERAL_FEATURES_PATH = REGION_FEAUTRES_INPUT_PATH / "amr_general_features.csv"
ROR_GENERAL_FEATURES_PATH = REGION_FEAUTRES_INPUT_PATH / "ror_general_features.csv"
STATE_GENERAL_FEATURES_PATH = REGION_FEAUTRES_INPUT_PATH / "state_general_features.csv"
COUNTRY_GENERAL_FEATURES_PATH = REGION_FEAUTRES_INPUT_PATH / "country_general_features.csv"

REGION_MAPPING_CSV_PATH = REGIONS_INPUT_PATH / "region_mapping.csv"
ARTIFACTS_PATH = PROJECT_ROOT / "data/artifacts"
VARIANT_AGGREGATED_DIR = ARTIFACTS_PATH / "variants_region_aggregated"
PIPELINE_LOGS_PATH = PROJECT_ROOT / "artifacts" / "pipeline_logs"
REGION_FEATURES_OUTPUT_PATH = OUTPUT_PATH / "region_features"

# Map data paths
MAPS_INPUT_PATH = DATA_INPUT_PATH / "maps" / "germany_regions.shape" / "ge250"
COUNTY_SHAPEFILE_PATH = MAPS_INPUT_PATH / "krg" / "KRG250.shp"
AMR_SHAPEFILE_PATH = MAPS_INPUT_PATH / "amr" / "AMR250.shp"
ROR_SHAPEFILE_PATH = MAPS_INPUT_PATH / "ror" / "ROR250.shp"
STATE_SHAPEFILE_PATH = DATA_INPUT_PATH / "maps" / "vg5000_12-31.utm32s.shape.ebenen" / "vg5000_ebenen_1231" / "VG5000_LAN.shp"

# Visualization output paths
PLOTS_OUTPUT_PATH = PROJECT_ROOT / "artifacts" / "plots"

# Connectedness data paths
CONNECTEDNESS_INPUT_PATH = DATA_INPUT_PATH / "connectedness"
MOBILITY_INPUT_PATH = CONNECTEDNESS_INPUT_PATH / "mobility"
MOBILITY_EDGE_LIST_PATH = MOBILITY_INPUT_PATH / "timed_edge_list_normalized_scaled.csv"
MOBILITY_FILTERED_OUTPUT_PATH = OUTPUT_PATH / "mobility_filtered.csv"
NEIGHBOURHOOD_EDGES_PATH = CONNECTEDNESS_INPUT_PATH / "county_neighbourship" / "edge_list.csv"
DISTANCE_EDGES_PATH = CONNECTEDNESS_INPUT_PATH / "county_distance" / "edge_list.csv"

# Mobility processing parameters
MOBILITY_WEIGHT_THRESHOLD = 0.7  # Threshold for filtering edges by cumulative weight

# Feature Engineering Parameters
VARIANT_FEATURES_PATH = ARTIFACTS_PATH / "variant_features"
VARIANT_FEATURES_LAGGED_PATH = OUTPUT_PATH / "variant_features_lagged"
VARIANT_FEATURE_WINDOW_SIZE = 4  # Moving window in weeks
PREVALENCE_CONSTANT = 10.0  # Constant for prevalence calculation when no other variants are present
MAX_LOGIT_VALUE = 6.0  # Capping value for logit calculations
VARIANT_DATA_START_DATE = "2021-01"  # Start date for variant data filtering (format: YYYY-WW)
VARIANT_DATA_END_DATE = "2023-12"  # End date for variant data filtering (format: YYYY-WW)

# Variant Edge Filtering Thresholds

VARIANT_EDGE_MIN_REGION_VARIANT_COUNT = 20  # Minimum total region variant count for condition 1
VARIANT_EDGE_MIN_MAX_MOVING_COUNT = 10  # Minimum moving max count for condition 2
VARIANT_EDGE_MIN_MAX_PROPORTION = 0.05  # Minimum moving max proportion for condition 1
VARIANT_EDGE_MIN_MOVING_COUNT = 3  # Deprecated - kept for backward compatibility

# Variant Edge Metadata Thresholds
DOMINANT_LOCAL_PROPORTION_THRESHOLD = 0.05  # Threshold for is_dominant_local edge attribute

# COVID-19 Phase Configuration
PHASES_CSV_PATH = DATA_INPUT_PATH / "covid_phases" / "phases.csv"
HOLDOUT_PHASE = "8"  # Phase 8 defines the holdout period

# Graph Building Parameters
GRAPH_START_DATE = "2021-02"  # Start date for graph building (format: YYYY-WW); first weekly graph 2021-01-17
GRAPH_END_DATE = "2023-12"  # End date for graph building (format: YYYY-WW)

# Graph Output Paths
GRAPHS_OUTPUT_PATH = OUTPUT_PATH / "graphs"
DAILY_GRAPHS_PATH = GRAPHS_OUTPUT_PATH / "daily"
WEEKLY_GRAPHS_PATH = GRAPHS_OUTPUT_PATH / "weekly"

# Temporal Prediction Parameters
# History depth for temporal features
DAILY_HISTORY_DAYS = 7  # Number of days of history for daily graphs
WEEKLY_HISTORY_WEEKS = 8  # Number of weeks of history for weekly graphs

# Prediction horizons (configurable lists of time steps ahead)
DAILY_PREDICTION_HORIZONS = [7, 14, 21, 28, 35, 42, 49, 56]  # days ahead for daily graphs
WEEKLY_PREDICTION_HORIZONS = [1, 2, 3, 4, 5, 6, 7, 8]  # weeks ahead for weekly graphs

# Default values for missing variant data (when variant doesn't exist at a time point)
DEFAULT_VARIANT_LOGIT_VALUE = 0.0  # For proportion_logit when variant absent (neutral fill)
DEFAULT_VARIANT_NUMERIC_VALUE = 0.0  # For counts, proportions when variant absent

# HeteroData Node Types
NODE_TYPE_REGION = "region"
NODE_TYPE_VARIANT = "variant"

# HeteroData Edge Types (tuples of (src_node_type, edge_type, dst_node_type))
EDGE_TYPE_MOBILITY = (NODE_TYPE_REGION, "mobility", NODE_TYPE_REGION)
EDGE_TYPE_DISTANCE = (NODE_TYPE_REGION, "distance", NODE_TYPE_REGION)
EDGE_TYPE_NEIGHBOURHOOD = (NODE_TYPE_REGION, "neighbourhood", NODE_TYPE_REGION)
EDGE_TYPE_REGION_HAS_VARIANT = (NODE_TYPE_REGION, "has", NODE_TYPE_VARIANT)
EDGE_TYPE_VARIANT_IN_REGION = (NODE_TYPE_VARIANT, "in", NODE_TYPE_REGION)

# Feature file names
COUNTY_FEATURES_FILENAME = "county_features.csv"
AMR_FEATURES_FILENAME = "amr_features.csv"
ROR_FEATURES_FILENAME = "ror_features.csv"
STATE_FEATURES_FILENAME = "state_features.csv"
COUNTRY_FEATURES_FILENAME = "country_features.csv"

# Variant aggregated file names
COUNTY_AGGREGATED_VARIANT_DATA_FILENAME = "county_aggregated_variant_data.csv"
AMR_AGGREGATED_VARIANT_DATA_FILENAME = "amr_aggregated_variant_data.csv"
ROR_AGGREGATED_VARIANT_DATA_FILENAME = "ror_aggregated_variant_data.csv"
STATE_AGGREGATED_VARIANT_DATA_FILENAME = "state_aggregated_variant_data.csv"
COUNTRY_AGGREGATED_VARIANT_DATA_FILENAME = "country_aggregated_variant_data.csv"
VARIANT_DATA_PROCESSING_SUMMARY_FILENAME = "_data_processing_summary.csv"

# Column names for variant data
LINEAGE_COL = "lineage"
ONSET_DATE_APPROX_COL = "ONSET_DATE_APPROX"
YEAR_COL = "YEAR"
CALENDAR_WEEK_COL = "CALENDAR_WEEK"
CALENDAR_YEAR_WEEK_COL = "CALENDAR_YEAR_WEEK"
EPI_REPORTING_STATE_COL = "EPI.REPORTING_STATE"
EPI_REPORTING_COUNTY_COL = "EPI.REPORTING_COUNTY"
EPI_REPORTING_COUNTY_CODE_COL = "EPI.REPORTING_COUNTY_CODE"

# Column names for general features
POPULATION_COL = "total_pop"

# Column names for variant features
NEWLY_INFECTED_7D_SUM_VARIANT_PROPORTION_SCALED_COL = "newly_infected_7d_sum_variant_proportion_scaled"
NEWLY_INFECTED_7D_SUM_NORM_VARIANT_PROPORTION_SCALED_COL = "newly_infected_7d_sum_norm_variant_proportion_scaled"

# Max feature column names (not to be lagged)
MAX_MOVING_COUNT_COL = "max_moving_count"
MAX_PROPORTION_COL = "max_proportion"
MAX_PROPORTION_LOGIT_COL = "max_proportion_logit"
MAX_PREVALENCE_COL = "max_prevalence"
MAX_NEWLY_INFECTED_7D_SUM_VARIANT_PROPORTION_SCALED_COL = "max_newly_infected_7d_sum_variant_proportion_scaled"
MAX_NEWLY_INFECTED_7D_SUM_NORM_VARIANT_PROPORTION_SCALED_COL = "max_newly_infected_7d_sum_norm_variant_proportion_scaled"

# Time since max feature column names (not to be lagged)
TIME_SINCE_MAX_MOVING_COUNT_COL = "time_since_max_moving_count"
TIME_SINCE_MAX_PROPORTION_COL = "time_since_max_proportion"
TIME_SINCE_MAX_PROPORTION_LOGIT_COL = "time_since_max_proportion_logit"
TIME_SINCE_MAX_PREVALENCE_COL = "time_since_max_prevalence"
TIME_SINCE_MAX_NEWLY_INFECTED_7D_SUM_VARIANT_PROPORTION_SCALED_COL = "time_since_max_newly_infected_7d_sum_variant_proportion_scaled"
TIME_SINCE_MAX_NEWLY_INFECTED_7D_SUM_NORM_VARIANT_PROPORTION_SCALED_COL = "time_since_max_newly_infected_7d_sum_norm_variant_proportion_scaled"

# Age of variant column (not to be lagged, but is a feature)
AGE_OF_VARIANT_COL = "age_of_variant"

# Number of previous occurrences column (cumulative count, not to be lagged)
NUM_PREVIOUS_OCCURRENCES_COL = "num_previous_occurrences"

# Set of all max and time_since_max columns (for easy exclusion from lagging)
MAX_AND_TIME_SINCE_MAX_COLUMNS = {
    MAX_MOVING_COUNT_COL,
    MAX_PROPORTION_COL,
    MAX_PROPORTION_LOGIT_COL,
    MAX_PREVALENCE_COL,
    MAX_NEWLY_INFECTED_7D_SUM_VARIANT_PROPORTION_SCALED_COL,
    MAX_NEWLY_INFECTED_7D_SUM_NORM_VARIANT_PROPORTION_SCALED_COL,
    TIME_SINCE_MAX_MOVING_COUNT_COL,
    TIME_SINCE_MAX_PROPORTION_COL,
    TIME_SINCE_MAX_PROPORTION_LOGIT_COL,
    TIME_SINCE_MAX_PREVALENCE_COL,
    TIME_SINCE_MAX_NEWLY_INFECTED_7D_SUM_VARIANT_PROPORTION_SCALED_COL,
    TIME_SINCE_MAX_NEWLY_INFECTED_7D_SUM_NORM_VARIANT_PROPORTION_SCALED_COL,
    NUM_PREVIOUS_OCCURRENCES_COL,
    'moving_max_moving_count',
    'moving_max_region_variant_count',
    'moving_max_proportion',
}

# Cumulative historical columns: used as-is (features, not lagged, not metadata)
VARIANT_UNLAGGED_FEATURE_COLUMNS = {
    MAX_MOVING_COUNT_COL,
    MAX_PROPORTION_COL,
    MAX_PROPORTION_LOGIT_COL,
    MAX_PREVALENCE_COL,
    MAX_NEWLY_INFECTED_7D_SUM_VARIANT_PROPORTION_SCALED_COL,
    MAX_NEWLY_INFECTED_7D_SUM_NORM_VARIANT_PROPORTION_SCALED_COL,
    TIME_SINCE_MAX_MOVING_COUNT_COL,
    TIME_SINCE_MAX_PROPORTION_COL,
    TIME_SINCE_MAX_PROPORTION_LOGIT_COL,
    TIME_SINCE_MAX_PREVALENCE_COL,
    TIME_SINCE_MAX_NEWLY_INFECTED_7D_SUM_VARIANT_PROPORTION_SCALED_COL,
    TIME_SINCE_MAX_NEWLY_INFECTED_7D_SUM_NORM_VARIANT_PROPORTION_SCALED_COL,
    AGE_OF_VARIANT_COL,
    NUM_PREVIOUS_OCCURRENCES_COL,
}

# Column names for region features used in variant feature engineering (intermediate columns to be dropped)
NEWLY_INFECTED_COL = "newly_infected"
NEWLY_INFECTED_7D_SUM_COL = "newly_infected_7d_sum"
NEWLY_INFECTED_7D_SUM_NORM_COL = "newly_infected_7d_sum_norm"


# Region Aggregated Feature Output Names
COUNTY_REGION_FEATURES_OUTPUT_FILENAME = "county_region_features.csv"
AMR_REGION_FEATURES_OUTPUT_FILENAME = "amr_region_features.csv"
ROR_REGION_FEATURES_OUTPUT_FILENAME = "ror_region_features.csv"
STATE_REGION_FEATURES_OUTPUT_FILENAME = "state_region_features.csv"
COUNTRY_REGION_FEATURES_OUTPUT_FILENAME = "country_region_features.csv"

# Region ID Column Names (from Input Feature Files)
COUNTY_ID_COL = "county_id"

## General Region Naming Conventions 
COUNTY_CODE = "COUNTY_CODE"
COUNTY_NAME = "COUNTY_NAME"
ROR_CODE = "ROR_CODE"
ROR_NAME = "ROR_NAME"
AMR_CODE = "AMR_CODE"
AMR_NAME = "AMR_NAME"
STATE_CODE = "state_id"
STATE_NAME = "STATE_NAME"
COUNTRY_CODE = "COUNTRY_CODE"
COUNTRY_NAME = "COUNTRY_NAME"

# Country value constants (actual values to use in data)
COUNTRY_CODE_VALUE = "DE"
COUNTRY_NAME_VALUE = "Germany"


## Region Data 
REGION_MAPPING_DATA_PATH = REGIONS_INPUT_PATH / "raumgliederungen-referenzen-2023.xlsx"
### Column Mapping 
ARBEITSMARKTREGION_CODE = "KAM2023" # 223 Arbeitskreisregionen
ARBEITSMARKTREGION_NAME = "KAM_NAME"
RAUMORDNUNGSREGION_CODE = "KRO2023" # 96 RORs
RAUMORDNUNGSREGION_NAME = "KRO_NAME"
KREIS_CODE = "KRS2023" # 400 Landkreise
KREIS_NAME = "KRS_NAME"
SOURCE_STATE_CODE = "BLD2023" # 16 Bundesländer
SOURCE_STATE_NAME = "BLD_NAME"
COMPASS_DIRECTION_CODE = "BLG2023" # Norden, Süden, Westen, Osten
COMPASS_DIRECTION_NAME = "BLG_NAME"
RAUMTYP_CODE = "RLK2023" # 1-sehr zenral to 4-very peripheral
RAUMTYP_NAME = "RLK_NAME"

### Settlement Types 
SIEDLUNGSSTRUKTURELLER_AMR_TYPE_CODE = "SAM2023"  # 1 städitische AMR to 3 dünn besiedelte AMR 
SIEDLUNGSSTRUKTURELLER_AMR_TYPE_NAME = "SAM_NAME"

SIEDLUNGSSTRUKTURELLER_COUNTY_TYPE_CODE = "KTU2023"  # 1 to 4 based on density 
SIEDLUNGSSTRUKTURELLER_COUNTY_TYPE_NAME = "KTU_NAME"  

SIEDLUNGSSTRUKTURELLER_ROR_TYPE_CODE = "RTU2023" # 1 to 3 based on density 
SIEDLUNGSSTRUKTURELLER_ROR_TYPE_NAME = "RTU_NAME"  

# Feature Builder Metadata Columns
# Variant metadata columns (columns that are not features or targets)
# Note: max/time_since_max columns and age_of_variant are in VARIANT_UNLAGGED_FEATURE_COLUMNS
VARIANT_METADATA_COLUMNS = {
    "region",
    "region_level", 
    "region_name",
    "lineage",
    "CALENDAR_YEAR_WEEK",
    "count",
    "is_filled",
    "date",
    "moving_count",
    "is_dominant_local",
    "num_previous_occurrences",
    "region_variant_count",
    "moving_max_moving_count",
    "moving_max_region_variant_count",
    "moving_max_proportion",
}

# Region metadata columns (columns that are not features or targets)
REGION_METADATA_COLUMNS = {
    "day_idx",
    "year-week",
    "year",
    "week",
    "isSunday",
    # Region identifier columns (added dynamically based on region level)
    "COUNTY_CODE",
    "COUNTY_NAME",
    "AMR_CODE",
    "AMR_NAME",
    "ROR_CODE",
    "ROR_NAME",
    "STATE_CODE",
    "STATE_NAME",
    "COUNTRY_CODE",
    "COUNTRY_NAME",
}

COUNTY_SETTLEMENT_TYPE_CODE = "COUNTY_SETTLEMENT_TYPE_CODE"
COUNTY_SETTLEMENT_TYPE_NAME = "COUNTY_SETTLEMENT_TYPE_NAME"
AMR_SETTLEMENT_TYPE_CODE = "AMR_SETTLEMENT_TYPE_CODE"
AMR_SETTLEMENT_TYPE_NAME = "AMR_SETTLEMENT_TYPE_NAME"
ROR_SETTLEMENT_TYPE_CODE = "ROR_SETTLEMENT_TYPE_CODE"
ROR_SETTLEMENT_TYPE_NAME = "ROR_SETTLEMENT_TYPE_NAME"

# Generated output (figures + text calculations)
IMAGES_BASE_PATH = PROJECT_ROOT.parent / "artifacts" / "images"
CALCULATIONS_BASE_PATH = PROJECT_ROOT.parent / "artifacts" / "calculations"

# Canonical level-name → features-filename mapping used by threshold visualisations
LEVEL_FILES = {
    "County":  COUNTY_FEATURES_FILENAME,
    "LMR":     AMR_FEATURES_FILENAME,
    "SPR":     ROR_FEATURES_FILENAME,
    "State":   STATE_FEATURES_FILENAME,
    "Country": COUNTRY_FEATURES_FILENAME,
}

LEVEL_FILES_NO_COUNTRY = {k: v for k, v in LEVEL_FILES.items() if k != "Country"}
