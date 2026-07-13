# %% 
import pandas as pd
import sys
from pathlib import Path


if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(project_root))
    
from config import (
    REGION_MAPPING_DATA_PATH,
    ARBEITSMARKTREGION_CODE, ARBEITSMARKTREGION_NAME,
    RAUMORDNUNGSREGION_CODE, RAUMORDNUNGSREGION_NAME,
    KREIS_CODE, KREIS_NAME,
    SOURCE_STATE_CODE, SOURCE_STATE_NAME,
    SIEDLUNGSSTRUKTURELLER_AMR_TYPE_CODE, SIEDLUNGSSTRUKTURELLER_AMR_TYPE_NAME,
    SIEDLUNGSSTRUKTURELLER_COUNTY_TYPE_CODE, SIEDLUNGSSTRUKTURELLER_COUNTY_TYPE_NAME,
    SIEDLUNGSSTRUKTURELLER_ROR_TYPE_CODE, SIEDLUNGSSTRUKTURELLER_ROR_TYPE_NAME,
    COUNTY_CODE, COUNTY_NAME,
    ROR_CODE, ROR_NAME,
    AMR_CODE, AMR_NAME,
    STATE_CODE, STATE_NAME,
    COUNTY_SETTLEMENT_TYPE_CODE, COUNTY_SETTLEMENT_TYPE_NAME,
    AMR_SETTLEMENT_TYPE_CODE, AMR_SETTLEMENT_TYPE_NAME,
    ROR_SETTLEMENT_TYPE_CODE, ROR_SETTLEMENT_TYPE_NAME, 
    REGION_MAPPING_CSV_PATH
)

def check_region_consistency(df, region_col, type_col, level_name):
    """
    Checks if the type_col is consistent within each group of region_col.
    """
    print(f"Checking consistency for {level_name}...")

    df_subset = df[[region_col, type_col]].dropna()
    
    grouped = df_subset.groupby(region_col)
    
    inconsistent_regions = []
    
    for region, group in grouped:
        unique_types = group[type_col].unique()
        if len(unique_types) > 1:
            inconsistent_regions.append((region, unique_types))
            
    if inconsistent_regions:
        print(f"Found {len(inconsistent_regions)} inconsistent regions for {level_name}:")
        for region, types in inconsistent_regions:
            print(f"  Region {region}: Found types {types}")
    else:
        print(f"All regions in {level_name} are consistent.")


def parse_and_check_regions():
    print("Starting region parsing and checking...")
    
    print(f"Reading map data from {REGION_MAPPING_DATA_PATH}")
    kreis_mapping_data = pd.read_excel(REGION_MAPPING_DATA_PATH, sheet_name='Kreisreferenz')
    
    # Skip the first row (metadata/units)
    kreis_mapping_data = kreis_mapping_data.iloc[1:]

    # Standardize KREIS_CODE -> COUNTY_CODE by stripping 3 trailing zeros
    if KREIS_CODE not in kreis_mapping_data.columns:
        raise ValueError(f"Input column {KREIS_CODE} not found in data.")

    kreis_mapping_data['temp_county_code'] = kreis_mapping_data[KREIS_CODE].astype(str).str.replace('000$', '', regex=True)

    check_region_consistency(kreis_mapping_data, 'temp_county_code', SIEDLUNGSSTRUKTURELLER_COUNTY_TYPE_CODE, "County Level")
    check_region_consistency(kreis_mapping_data, ARBEITSMARKTREGION_CODE, SIEDLUNGSSTRUKTURELLER_AMR_TYPE_CODE, "AMR Level")
    check_region_consistency(kreis_mapping_data, RAUMORDNUNGSREGION_CODE, SIEDLUNGSSTRUKTURELLER_ROR_TYPE_CODE, "ROR Level")

    # Prepare output dataframe with new naming conventions
    output_df = pd.DataFrame()
    
    # County
    output_df[COUNTY_CODE] = kreis_mapping_data['temp_county_code']
    output_df[COUNTY_NAME] = kreis_mapping_data[KREIS_NAME]

    
    # AMR
    output_df[AMR_CODE] = kreis_mapping_data[ARBEITSMARKTREGION_CODE]
    output_df[AMR_NAME] = kreis_mapping_data[ARBEITSMARKTREGION_NAME]


    # ROR
    output_df[ROR_CODE] = kreis_mapping_data[RAUMORDNUNGSREGION_CODE]
    output_df[ROR_NAME] = kreis_mapping_data[RAUMORDNUNGSREGION_NAME]

    # State 
    output_df[STATE_CODE] = kreis_mapping_data[SOURCE_STATE_CODE]
    output_df[STATE_NAME] = kreis_mapping_data[SOURCE_STATE_NAME]

    # Settlement Types 
    output_df[COUNTY_SETTLEMENT_TYPE_CODE] = kreis_mapping_data[SIEDLUNGSSTRUKTURELLER_COUNTY_TYPE_CODE]
    output_df[COUNTY_SETTLEMENT_TYPE_NAME] = kreis_mapping_data[SIEDLUNGSSTRUKTURELLER_COUNTY_TYPE_NAME]
    output_df[AMR_SETTLEMENT_TYPE_CODE] = kreis_mapping_data[SIEDLUNGSSTRUKTURELLER_AMR_TYPE_CODE]
    output_df[AMR_SETTLEMENT_TYPE_NAME] = kreis_mapping_data[SIEDLUNGSSTRUKTURELLER_AMR_TYPE_NAME]
    output_df[ROR_SETTLEMENT_TYPE_CODE] = kreis_mapping_data[SIEDLUNGSSTRUKTURELLER_ROR_TYPE_CODE]
    output_df[ROR_SETTLEMENT_TYPE_NAME] = kreis_mapping_data[SIEDLUNGSSTRUKTURELLER_ROR_TYPE_NAME]
    
    
    output_path = REGION_MAPPING_CSV_PATH
    print(f"Saving mapped regions to {output_path}")
    output_df.to_csv(output_path, index=False)
    
    return output_df

if __name__ == "__main__":
    parse_and_check_regions()

# %%
