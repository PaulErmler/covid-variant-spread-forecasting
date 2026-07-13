# %%
import polars as pl
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from config import (
    COUNTY_GENERAL_FEATURES_PATH,
    STATE_GENERAL_FEATURES_PATH,
    COUNTRY_GENERAL_FEATURES_PATH,
    REGION_MAPPING_CSV_PATH,
    COUNTY_CODE,
    STATE_CODE,
    STATE_NAME,
    COUNTRY_CODE,
    COUNTRY_NAME,
    COUNTRY_CODE_VALUE,
    COUNTRY_NAME_VALUE,
    POPULATION_COL,
)


def find_columns_with_lagged(base_column: str, all_columns: List[str]) -> List[str]:
    """
    Find all columns that have the base column name with lagged columns like _minus_x or _plus_x.
    
    Args:
        base_column: The base column name (e.g., 'newly_infected')
        all_columns: List of all column names in the dataframe
    
    Returns:
        List of columns that match the base column with lagged columns
    """
    matching_columns = []

    import re
    pattern = re.compile(rf'^{re.escape(base_column)}_(minus|plus)_\d+$')
    
    for col in all_columns:
        if pattern.match(col):
            matching_columns.append(col)
    
    return matching_columns


def _population_weighted_avg_expr(value_column: str, population_column: str) -> pl.Expr:
    """
    Build a Polars expression that computes a population-weighted average for value_column.
    Rows where either the value or the population is null are ignored.
    """
    # Population nullability is enforced upstream; only guard against null values.
    valid_mask = pl.col(value_column).is_not_null()
    weighted_values = pl.when(valid_mask).then(
        pl.col(value_column) * pl.col(population_column)
    ).otherwise(None)
    valid_pop = pl.when(valid_mask).then(pl.col(population_column)).otherwise(None)

    weighted_sum = weighted_values.sum()
    population_sum = valid_pop.sum()

    return (
        pl.when(population_sum > 0)
        .then(weighted_sum / population_sum)
        .otherwise(None)
        .alias(value_column)
    )


ColumnCategoryConfig = List[Tuple[str, str, List[str]]]


def _column_category_config(
    population_weighted_columns: List[str],
    max_columns: List[str],
    min_columns: List[str],
    sum_columns: List[str],
    average_columns: List[str],
) -> ColumnCategoryConfig:
    """
    Create a unified configuration describing each aggregation category.
    """
    return [
        ("population_weighted", "population-weighted", population_weighted_columns),
        ("max", "max", max_columns),
        ("min", "min", min_columns),
        ("sum", "sum", sum_columns),
        ("average", "average", average_columns),
    ]


def _build_column_category_sets(
    all_feature_columns: List[str],
    category_config: ColumnCategoryConfig,
) -> Dict[str, Set[str]]:
    """
    Expand each base column list to include lagged columns and return the resulting sets.
    """
    expanded_sets: Dict[str, Set[str]] = {}
    for key, desc, base_columns in category_config:
        expanded_set: Set[str] = set(base_columns)
        for base_col in base_columns:
            lagged_cols = find_columns_with_lagged(base_col, all_feature_columns)
            expanded_set.update(lagged_cols)
            print(f"  Found {len(lagged_cols)} lagged columns for {base_col} ({desc})")
        expanded_sets[key] = expanded_set
    return expanded_sets


def _log_missing_columns(
    available_columns: List[str],
    category_config: ColumnCategoryConfig,
    expanded_sets: Dict[str, Set[str]],
) -> None:
    """
    Report columns that were requested but not found in the merged dataframe.
    """
    print("\nChecking for missing columns...")
    available = set(available_columns)
    has_missing = False

    for key, desc, _ in category_config:
        missing = [col for col in expanded_sets.get(key, set()) if col not in available]
        if missing:
            has_missing = True
            print(f"  Warning: {len(missing)} {desc} columns not found in dataframe")
            if len(missing) <= 10:
                print(f"    Missing: {missing}")
            else:
                print(f"    Missing (first 10): {missing[:10]}... (and {len(missing) - 10} more)")

    if not has_missing:
        print("  All specified columns found in dataframe.")


def _build_aggregation_expressions(
    merged_df: pl.DataFrame,
    expanded_sets: Dict[str, Set[str]],
    population_column: str,
    include_state_name: bool,
) -> List[pl.Expr]:
    """
    Build the Polars aggregation expressions shared across aggregation levels.
    """
    exprs: List[pl.Expr] = []
    if include_state_name:
        exprs.append(pl.col(STATE_NAME).first().alias(STATE_NAME))

    exprs.append(pl.col(population_column).sum().alias(population_column))

    for col in sorted(expanded_sets.get("max", set())):
        if col in merged_df.columns:
            exprs.append(pl.col(col).max().alias(col))

    for col in sorted(expanded_sets.get("min", set())):
        if col in merged_df.columns:
            exprs.append(pl.col(col).min().alias(col))

    for col in sorted(expanded_sets.get("sum", set())):
        if col == population_column:
            continue
        if col in merged_df.columns:
            exprs.append(pl.col(col).sum().alias(col))

    for col in sorted(expanded_sets.get("average", set())):
        if col in merged_df.columns:
            exprs.append(pl.col(col).mean().alias(col))

    for col in sorted(expanded_sets.get("population_weighted", set())):
        if col in merged_df.columns:
            exprs.append(_population_weighted_avg_expr(col, population_column))

    return exprs


def _remaining_untracked_columns(
    all_feature_columns: List[str],
    expanded_sets: Dict[str, Set[str]],
    population_column: str,
) -> List[str]:
    """
    Determine which columns are not covered by any aggregation rule.
    """
    tracked_columns: Set[str] = {population_column}
    for columns in expanded_sets.values():
        tracked_columns.update(columns)
    return [col for col in all_feature_columns if col not in tracked_columns]


def _assert_population_column_not_null(
    df: pl.DataFrame, population_column: str
) -> None:
    """
    Ensure that the population column never contains null values.
    """
    has_nulls = df.select(pl.col(population_column).is_null().any()).row(0)[0]
    if has_nulls:
        raise ValueError(
            f"Population column '{population_column}' contains null values. "
            "Fix upstream data before aggregating."
        )


def _validate_weighted_columns(
    aggregated_df: pl.DataFrame,
    weighted_columns: Set[str],
) -> None:
    """
    Ensure weighted-average columns do not produce nulls.
    """
    if not weighted_columns:
        return

    weighted_nulls = [
        col
        for col in weighted_columns
        if col in aggregated_df.columns
        and aggregated_df.select(pl.col(col).is_null().any()).row(0)[0]
    ]

    if weighted_nulls:
        raise ValueError(f"Weighted averages contain null values for columns: {weighted_nulls}")


def aggregate_to_state_level(
    county_df: pl.DataFrame,
    region_mapping_df: pl.DataFrame,
    population_weighted_columns: List[str],
    max_columns: List[str],
    min_columns: List[str],
    sum_columns: List[str],
    average_columns: List[str],
    population_column: str = POPULATION_COL,
    county_id_column: str = 'county_id',
    day_column: str = 'day_idx'
) -> pl.DataFrame:
    """
    Aggregate county-level feature data to state level using Polars for speed.
    """
    print("Starting state-level aggregation...")

    county_df = county_df.with_columns(
        pl.col(county_id_column).cast(pl.Utf8)
    )
    region_mapping_df = region_mapping_df.with_columns(
        pl.col(COUNTY_CODE).cast(pl.Utf8)
    )

    print("Merging with region mapping...")
    merged_df = county_df.join(
        region_mapping_df.select([COUNTY_CODE, STATE_CODE, STATE_NAME]),
        left_on=county_id_column,
        right_on=COUNTY_CODE,
        how='left'
    )

    unmatched_count = merged_df.filter(pl.col(STATE_CODE).is_null()).height
    if unmatched_count:
        raise ValueError(f"{unmatched_count} rows have no matching state in region mapping.")

    all_feature_columns = [
        col for col in county_df.columns
        if col not in {county_id_column, day_column}
    ]

    category_config = _column_category_config(
        population_weighted_columns=population_weighted_columns,
        max_columns=max_columns,
        min_columns=min_columns,
        sum_columns=sum_columns,
        average_columns=average_columns,
    )
    expanded_sets = _build_column_category_sets(all_feature_columns, category_config)

    if population_column not in merged_df.columns:
        raise ValueError(
            f"Population column '{population_column}' not found in dataframe. "
            f"Available columns: {merged_df.columns[:10]}"
        )

    _assert_population_column_not_null(merged_df, population_column)

    _log_missing_columns(merged_df.columns, category_config, expanded_sets)

    remaining_cols = _remaining_untracked_columns(
        all_feature_columns, expanded_sets, population_column
    )
    print(f"Note: {len(remaining_cols)} columns not in aggregation lists will be skipped")

    agg_exprs = _build_aggregation_expressions(
        merged_df=merged_df,
        expanded_sets=expanded_sets,
        population_column=population_column,
        include_state_name=True,
    )

    print("Grouping by state and day...")
    aggregated = (
        merged_df
        .group_by([STATE_CODE, day_column], maintain_order=True)
        .agg(agg_exprs)
        .sort([STATE_CODE, day_column])
    )

    if aggregated.height == 0:
        print("Aggregation produced an empty dataframe.")
        return aggregated

    _validate_weighted_columns(
        aggregated_df=aggregated,
        weighted_columns=expanded_sets.get("population_weighted", set()),
    )

    print(f"Aggregation complete. Output shape: {aggregated.shape}")
    return aggregated


def aggregate_to_country_level(
    county_df: pl.DataFrame,
    region_mapping_df: pl.DataFrame,
    population_weighted_columns: List[str],
    max_columns: List[str],
    min_columns: List[str],
    sum_columns: List[str],
    average_columns: List[str],
    population_column: str = POPULATION_COL,
    day_column: str = 'day_idx'
) -> pl.DataFrame:
    """
    Aggregate county-level data to a single country-level time series.
    """
    print("\nStarting country-level aggregation...")

    county_df = county_df.with_columns(pl.col('county_id').cast(pl.Utf8))
    region_mapping_df = region_mapping_df.with_columns(pl.col(COUNTY_CODE).cast(pl.Utf8))

    merged_df = county_df.join(
        region_mapping_df.select([COUNTY_CODE, STATE_CODE, STATE_NAME]),
        left_on='county_id',
        right_on=COUNTY_CODE,
        how='left'
    )

    missing_states = merged_df.filter(pl.col(STATE_CODE).is_null()).select('county_id').unique()
    if missing_states.height:
        sample_missing = missing_states.head(10)['county_id'].to_list()
        print(f"Warning: {missing_states.height} counties missing state mapping for country aggregation: {sample_missing}")

    all_feature_columns = [
        col for col in county_df.columns
        if col not in {'county_id', day_column}
    ]

    category_config = _column_category_config(
        population_weighted_columns=population_weighted_columns,
        max_columns=max_columns,
        min_columns=min_columns,
        sum_columns=sum_columns,
        average_columns=average_columns,
    )
    expanded_sets = _build_column_category_sets(all_feature_columns, category_config)

    if population_column not in merged_df.columns:
        raise ValueError(
            f"Population column '{population_column}' not found in dataframe. "
            f"Available columns: {merged_df.columns[:10]}"
        )

    _assert_population_column_not_null(merged_df, population_column)

    _log_missing_columns(merged_df.columns, category_config, expanded_sets)

    remaining_cols = _remaining_untracked_columns(
        all_feature_columns, expanded_sets, population_column
    )
    print(f"Note: {len(remaining_cols)} columns not in aggregation lists will be skipped")

    agg_exprs = _build_aggregation_expressions(
        merged_df=merged_df,
        expanded_sets=expanded_sets,
        population_column=population_column,
        include_state_name=False,
    )

    print("Grouping states by day for country aggregation...")
    aggregated = (
        merged_df
        .group_by(day_column, maintain_order=True)
        .agg(agg_exprs)
        .sort(day_column)
        .with_columns([
            pl.lit(COUNTRY_CODE_VALUE).alias(COUNTRY_CODE),
            pl.lit(COUNTRY_NAME_VALUE).alias(COUNTRY_NAME)
        ])
    )

    if aggregated.height == 0:
        print("Country aggregation produced an empty dataframe.")
        return aggregated

    _validate_weighted_columns(
        aggregated_df=aggregated,
        weighted_columns=expanded_sets.get("population_weighted", set()),
    )

    print(f"Country aggregation complete. Output shape: {aggregated.shape}")
    return aggregated

def aggregate_state_features() -> pl.DataFrame:
    """
    Main function to run state-level feature aggregation using Polars.
    Aggregates county-level general features to state and country level.
    """
    print("State-Level Feature Aggregation")

    print(f"\nLoading county-level features from: {COUNTY_GENERAL_FEATURES_PATH}")
    county_df = pl.read_csv(str(COUNTY_GENERAL_FEATURES_PATH))
    print(f"County data shape: {county_df.shape}")
    print(f"Columns: {len(county_df.columns)}")
    
    print(f"\nLoading region mapping from: {REGION_MAPPING_CSV_PATH}")
    region_mapping_df = pl.read_csv(str(REGION_MAPPING_CSV_PATH))
    print(f"Region mapping shape: {region_mapping_df.shape}")

    population_weighted_columns = [
        'newly_infected_norm',
        'newly_infected_7d_sum_norm', 
        'immunity_index', 
        'contact_index'
    ]
    
    max_columns = [
        'cos_weekday', 
        'sin_weekday',
        'cos_week',
        'sin_week',
        'cos_month',
        'sin_month', 
        'temperature_max',
    ]
    
    min_columns = [
        'temperature_min',
    ]
    
    sum_columns = [
        'newly_infected',
        POPULATION_COL, 
        'mobility_outflux',
        'mobility_influx', 
        'total_devices_today_x',
        'total_devices_today_y'
    ]
    
    average_columns = [
        'population density',
        'temperature_mean'
    ]

    
    print(f"\nPopulation-weighted columns (base): {population_weighted_columns}")
    print(f"Max columns (base): {max_columns}")
    print(f"Min columns (base): {min_columns}")
    print(f"Sum columns (base): {sum_columns}")
    print(f"Average columns (base): {average_columns}")
    state_df = aggregate_to_state_level(
        county_df=county_df,
        region_mapping_df=region_mapping_df,
        population_weighted_columns=population_weighted_columns,
        max_columns=max_columns,
        min_columns=min_columns,
        sum_columns=sum_columns,
        average_columns=average_columns,
        population_column=POPULATION_COL,
        county_id_column='county_id',
        day_column='day_idx'
    )
    
    print(f"\nSaving state-level features to: {STATE_GENERAL_FEATURES_PATH}")
    STATE_GENERAL_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    state_df.write_csv(str(STATE_GENERAL_FEATURES_PATH))
    
    print(f"\nState-level features saved successfully!")
    print(f"Output shape: {state_df.shape}")
    states_unique = state_df.select(pl.col(STATE_CODE).n_unique().alias("state_count")).row(0)[0]
    date_min, date_max = state_df.select([
        pl.col('day_idx').min().alias('day_idx_min'),
        pl.col('day_idx').max().alias('day_idx_max')
    ]).row(0)
    print(f"States: {states_unique}")
    print(f"Date range: {date_min} to {date_max}")
    
    country_df = aggregate_to_country_level(
        county_df=county_df,
        region_mapping_df=region_mapping_df,
        population_weighted_columns=population_weighted_columns,
        max_columns=max_columns,
        min_columns=min_columns,
        sum_columns=sum_columns,
        average_columns=average_columns,
        population_column=POPULATION_COL,
        day_column='day_idx'
    )
    
    print(f"\nSaving country-level features to: {COUNTRY_GENERAL_FEATURES_PATH}")
    COUNTRY_GENERAL_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    country_df.write_csv(str(COUNTRY_GENERAL_FEATURES_PATH))
    
    print(f"\nCountry-level features saved successfully!")
    print(f"Output shape: {country_df.shape}")
    date_min_country, date_max_country = country_df.select([
        pl.col('day_idx').min().alias('day_idx_min'),
        pl.col('day_idx').max().alias('day_idx_max')
    ]).row(0)
    print(f"Date range: {date_min_country} to {date_max_country}")
    
    print("\nSample of state-level aggregated data:")
    print(state_df.head())
    print("\nSample of country-level aggregated data:")
    print(country_df.head())
    
    return state_df


if __name__ == "__main__":
    aggregate_state_features()

# %%

