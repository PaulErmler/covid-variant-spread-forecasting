import polars as pl
import sys
from pathlib import Path
import os
from tqdm.auto import tqdm

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from config import (
    COUNTY_GENERAL_FEATURES_PATH,
    AMR_GENERAL_FEATURES_PATH,
    ROR_GENERAL_FEATURES_PATH,
    STATE_GENERAL_FEATURES_PATH,
    COUNTRY_GENERAL_FEATURES_PATH,
    REGION_FEATURES_OUTPUT_PATH,
    # Output filenames
    COUNTY_REGION_FEATURES_OUTPUT_FILENAME,
    AMR_REGION_FEATURES_OUTPUT_FILENAME,
    ROR_REGION_FEATURES_OUTPUT_FILENAME,
    STATE_REGION_FEATURES_OUTPUT_FILENAME,
    COUNTRY_REGION_FEATURES_OUTPUT_FILENAME,
    # ID Columns (input)
    COUNTY_ID_COL,
    ARBEITSMARKTREGION_CODE,
    RAUMORDNUNGSREGION_CODE,
    STATE_CODE,
    COUNTRY_CODE,
    # Output column names (standardized)
    COUNTY_CODE,
    ROR_CODE,
    AMR_CODE
)

def augment_region_features():
    """
    Augment region features using Polars for maximum performance.
    """
    
    sum_7d_columns = [
        'mobility_influx', 'mobility_outflux', 'total_devices_today_x',
        'total_devices_today_y', 'newly_infected'
    ]
    
    mean_7d_columns = [
        'temperature_min', 'temperature_max', 'temperature_mean',
        'contact_index', 'immunity_index'
    ]

    regions_config = [
        {
            'name': 'ror',
            'input_path': ROR_GENERAL_FEATURES_PATH,
            'region_id_col': RAUMORDNUNGSREGION_CODE,
            'output_region_code_col': ROR_CODE,
            'output_filename': ROR_REGION_FEATURES_OUTPUT_FILENAME
        },
        {
            'name': 'state',
            'input_path': STATE_GENERAL_FEATURES_PATH,
            'region_id_col': STATE_CODE,
            'output_region_code_col': STATE_CODE,
            'output_filename': STATE_REGION_FEATURES_OUTPUT_FILENAME
        }, 
        {
            'name': 'country',
            'input_path': COUNTRY_GENERAL_FEATURES_PATH,
            'region_id_col': COUNTRY_CODE,
            'output_region_code_col': COUNTRY_CODE,
            'output_filename': COUNTRY_REGION_FEATURES_OUTPUT_FILENAME
        },
        {
            'name': 'amr',
            'input_path': AMR_GENERAL_FEATURES_PATH,
            'region_id_col': ARBEITSMARKTREGION_CODE,
            'output_region_code_col': AMR_CODE,
            'output_filename': AMR_REGION_FEATURES_OUTPUT_FILENAME
        },
        {
            'name': 'county',
            'input_path': COUNTY_GENERAL_FEATURES_PATH,
            'region_id_col': COUNTY_ID_COL,
            'output_region_code_col': COUNTY_CODE,
            'output_filename': COUNTY_REGION_FEATURES_OUTPUT_FILENAME
        },
    ]

    os.makedirs(REGION_FEATURES_OUTPUT_PATH, exist_ok=True)

    for region_config in tqdm(regions_config, desc="Region levels (Polars)"):
        input_path = region_config['input_path']
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")


        df = pl.read_csv(input_path, try_parse_dates=True)

        region_id_col = region_config['region_id_col']
        output_code_col = region_config['output_region_code_col']


        if region_id_col in df.columns:
            df = df.rename({region_id_col: output_code_col})
        else:
            raise KeyError(f"Region ID '{region_id_col}' missing in {region_config['name']}")

        missing = [c for c in (sum_7d_columns + mean_7d_columns) if c not in df.columns]
        if missing:
            raise KeyError(f"Missing columns: {missing}")


        time_col = 'day_idx' if 'day_idx' in df.columns else 'date'
        

        df = df.with_columns(
            pl.col(time_col).cast(pl.Utf8).str.to_datetime(strict=False).cast(pl.Date)
        )


        df = df.sort([output_code_col, time_col])

        expressions = []

        # --- Date Metadata Expressions ---
        # Polars weekday: 1=Mon..7=Sun, so Sunday is weekday == 7.
        expressions.append((pl.col(time_col).dt.weekday() == 7).cast(pl.Int8).alias('isSunday'))
        expressions.append(pl.col(time_col).dt.iso_year().alias('year'))
        expressions.append(pl.col(time_col).dt.week().alias('week'))

        # --- Rolling Sum Expressions ---
        for col in sum_7d_columns:
            expressions.append(
                pl.col(col)
                .rolling_sum(window_size=7, min_samples=1)
                .over(output_code_col) # Groups by region without splitting the DF
                .alias(f"{col}_7d_sum")
            )

        # --- Rolling Mean Expressions ---
        for col in mean_7d_columns:
            expressions.append(
                pl.col(col)
                .rolling_mean(window_size=7, min_samples=1)
                .over(output_code_col)
                .alias(f"{col}_7d_mean")
            )


        df = df.with_columns(expressions)

        df = df.with_columns(
            (pl.col("year").cast(pl.Utf8) + "-" + pl.col("week").cast(pl.Utf8).str.zfill(2))
            .alias("year-week")
        )

        output_path = REGION_FEATURES_OUTPUT_PATH / region_config['output_filename']
        df.write_csv(output_path)

if __name__ == "__main__":
    augment_region_features()