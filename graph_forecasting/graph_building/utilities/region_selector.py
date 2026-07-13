"""
RegionSelector class for managing region selection across multiple granularity levels.

The RegionSelector allows flexible selection of regions (counties, AMRs, RORs, states)
while ensuring no region appears multiple times in the hierarchy.
"""

import pandas as pd
from typing import Dict, List, Optional, Set, Literal, Union, Tuple
from pathlib import Path
import sys

# Add parent directory to path to import config
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import (
    REGION_MAPPING_CSV_PATH,
    COUNTY_CODE, COUNTY_NAME,
    AMR_CODE, AMR_NAME,
    ROR_CODE, ROR_NAME,
    STATE_CODE, STATE_NAME,
)


RegionType = Literal["county", "amr", "ror", "state"]


class RegionSelector:
    """
    Selector class for managing region selection across multiple granularity levels.
    
    Handles region selection while ensuring no hierarchical conflicts 
    (e.g., if an AMR is selected, its counties cannot be).
    """
    
    def __init__(self, region_mapping: Optional[pd.DataFrame] = None, 
                 region_selection: Optional[Dict[RegionType, List]] = None):
        """
        Initialize the RegionSelector.
        
        Args:
            region_mapping: DataFrame with region mapping data. If None, loads from config path.
            region_selection: Dictionary with region types as keys and lists of region codes as values.
                             Example: {"county": [1001, 1002], "amr": [1, 2]}
                             If None, starts with empty selection.
        """
        if region_mapping is None:
            self.region_mapping = pd.read_csv(REGION_MAPPING_CSV_PATH)
        else:
            self.region_mapping = region_mapping
        
        self.state_to_counties = self._build_state_to_counties()
        self.all_states = set(self.state_to_counties.keys())
        self.all_counties = set(self.region_mapping[COUNTY_CODE].unique())

        self.region_selection: Dict[RegionType, Set] = {
            "county": set(),
            "amr": set(),
            "ror": set(),
            "state": set()
        }
        
        if region_selection is not None:
            self.add_regions(region_selection)
    
    def add_regions(self, region_selection: Dict[RegionType, List]):
        """
        Add regions to the selection.
        
        Args:
            region_selection: Dictionary with region types as keys and lists of region codes as values.
        
        Raises:
            ValueError: If adding regions would create hierarchical conflicts.
        """
        self._validate_no_conflicts(region_selection)

        for region_type, codes in region_selection.items():
            if region_type not in self.region_selection:
                raise ValueError(f"Unknown region type: {region_type}. Must be one of: county, amr, ror, state")
            self.region_selection[region_type].update(codes)

    def _build_state_to_counties(self) -> Dict[int, Set[int]]:
        """Build mapping from state codes to their counties."""
        grouped = (
            self.region_mapping
            .groupby(STATE_CODE)[COUNTY_CODE]
            .apply(lambda values: set(values.astype(int).tolist()))
        )
        return {int(state): counties for state, counties in grouped.items()}
    
    
    def _validate_no_conflicts(self, new_selection: Dict[RegionType, List]):
        """
        Validate that adding new regions won't create hierarchical conflicts.
        
        Raises:
            ValueError: If conflicts are detected.
        """
        selected_counties = set(self.region_selection["county"])
        selected_amrs = set(self.region_selection["amr"])
        selected_rors = set(self.region_selection["ror"])
        selected_states = set(self.region_selection["state"])
        
        # Add new selections temporarily
        if "county" in new_selection:
            selected_counties = selected_counties | set(new_selection["county"])
        if "amr" in new_selection:
            selected_amrs = selected_amrs | set(new_selection["amr"])
        if "ror" in new_selection:
            selected_rors = selected_rors | set(new_selection["ror"])
        if "state" in new_selection:
            selected_states = selected_states | set(new_selection["state"])
        
        # Check conflicts: if an AMR is selected, its counties cannot be
        if selected_amrs:
            amr_counties = set(
                self.region_mapping[self.region_mapping[AMR_CODE].isin(selected_amrs)][COUNTY_CODE].unique()
            )
            conflicting_counties = selected_counties & amr_counties
            if conflicting_counties:
                raise ValueError(
                    f"Cannot select counties {conflicting_counties} because their AMRs are already selected: "
                    f"{selected_amrs}"
                )
    
        # Check conflicts: if a ROR is selected, its counties and AMRs cannot be
        if selected_rors:
            ror_counties = set(
                self.region_mapping[self.region_mapping[ROR_CODE].isin(selected_rors)][COUNTY_CODE].unique()
            )
            conflicting_counties = selected_counties & ror_counties
            if conflicting_counties:
                raise ValueError(
                    f"Cannot select counties {conflicting_counties} because their RORs are already selected: "
                    f"{selected_rors}"
                )

        
        # Check conflicts: if a state is selected, its counties, AMRs, and RORs cannot be
        if selected_states:
            state_counties = set(
                self.region_mapping[self.region_mapping[STATE_CODE].isin(selected_states)][COUNTY_CODE].unique()
            )
            state_amrs = set(
                self.region_mapping[self.region_mapping[STATE_CODE].isin(selected_states)][AMR_CODE].unique()
            )
            state_rors = set(
                self.region_mapping[self.region_mapping[STATE_CODE].isin(selected_states)][ROR_CODE].unique()
            )
            conflicting_counties = selected_counties & state_counties
            conflicting_amrs = selected_amrs & state_amrs
            conflicting_rors = selected_rors & state_rors
            if conflicting_counties:
                raise ValueError(
                    f"Cannot select counties {conflicting_counties} because their states are already selected: "
                    f"{selected_states}"
                )
            if conflicting_amrs:
                raise ValueError(
                    f"Cannot select AMRs {conflicting_amrs} because their states are already selected: "
                    f"{selected_states}"
                )
            if conflicting_rors:
                raise ValueError(
                    f"Cannot select RORs {conflicting_rors} because their states are already selected: "
                    f"{selected_states}"
                )
        
        # Additional constraint: AMR and ROR selections cannot coexist within the same state
        if selected_amrs and selected_rors:
            amr_states = set(
                self.region_mapping[self.region_mapping[AMR_CODE].isin(selected_amrs)][STATE_CODE].unique()
            )
            ror_states = set(
                self.region_mapping[self.region_mapping[ROR_CODE].isin(selected_rors)][STATE_CODE].unique()
            )
            overlapping_states = amr_states & ror_states
            if overlapping_states:
                raise ValueError(
                    (
                        "Cannot mix AMR and ROR selections within the same state(s): "
                        f"{sorted(overlapping_states)}. Choose a single granularity per state."
                    )
                )
    
    def add_subregions(
        self,
        parent_type: Literal["state", "amr", "ror"],
        parent_codes: Union[int, List[int]],
        child_level: Literal["county", "amr", "ror"],
    ):
        """
        Add all regions of type ``child_level`` that belong to the specified parent(s).
        
        Supports the following hierarchies:
            - Counties are subregions of states, AMRs, and RORs
            - AMRs are subregions of states
            - RORs are subregions of states
        
        Args:
            parent_type: The region level of the parent (state, amr, or ror)
            parent_codes: Code or list of codes identifying the parent regions
            child_level: The type of subregion to add (county, amr, or ror)
        
        Raises:
            ValueError: If the combination of parent/child levels is invalid.
        """
        if isinstance(parent_codes, int):
            parent_codes = [parent_codes]
        if not parent_codes:
            return
        
        child_allowed_parents = {
            "county": {"state", "amr", "ror"},
            "amr": {"state"},
            "ror": {"state"},
        }
        if parent_type not in child_allowed_parents.get(child_level, set()):
            raise ValueError(
                f"Cannot add {child_level.upper()} as subregions of {parent_type.upper()}."
            )
        
        type_to_column = {
            "state": STATE_CODE,
            "amr": AMR_CODE,
            "ror": ROR_CODE,
            "county": COUNTY_CODE,
        }
        parent_col = type_to_column[parent_type]
        child_col = type_to_column[child_level]
        
        parent_mask = self.region_mapping[parent_col].isin(parent_codes)
        if not parent_mask.any():
            return
        
        child_codes = set(
            self.region_mapping.loc[parent_mask, child_col]
            .dropna()
            .astype(int)
            .unique()
        )
        if child_codes:
            self.add_regions({child_level: list(child_codes)})
    
    def get_selected_regions(self) -> Dict[RegionType, List]:
        """
        Get the current region selection as a dictionary.
        
        Returns:
            Dictionary with region types as keys and sorted lists of region codes as values.
        """
        return {
            region_type: sorted(list(codes))
            for region_type, codes in self.region_selection.items()
            if codes  # Only include non-empty selections
        }
    
    def get_all_selected_region_codes(self) -> Dict[RegionType, List]:
        """
        Get all selected region codes, including those implied by hierarchy.
        
        For example, if a state is selected, this returns all counties in that state.
        This is useful for filtering data.
        
        Returns:
            Dictionary with region types as keys and lists of all relevant region codes.
        """
        result = {
            "county": set(),
            "amr": set(),
            "ror": set(),
            "state": set()
        }
        
        result["county"].update(self.region_selection["county"])
        result["amr"].update(self.region_selection["amr"])
        result["ror"].update(self.region_selection["ror"])
        result["state"].update(self.region_selection["state"])
        
        # Add counties from selected AMRs
        if result["amr"]:
            amr_counties = set(
                self.region_mapping[self.region_mapping[AMR_CODE].isin(result["amr"])][COUNTY_CODE].unique()
            )
            result["county"].update(amr_counties)
        
        # Add counties and AMRs from selected RORs
        if result["ror"]:
            ror_data = self.region_mapping[self.region_mapping[ROR_CODE].isin(result["ror"])]
            result["county"].update(ror_data[COUNTY_CODE].unique())
            result["amr"].update(ror_data[AMR_CODE].unique())
        
        # Add counties, AMRs, and RORs from selected states
        if result["state"]:
            state_data = self.region_mapping[self.region_mapping[STATE_CODE].isin(result["state"])]
            result["county"].update(state_data[COUNTY_CODE].unique())
            result["amr"].update(state_data[AMR_CODE].unique())
            result["ror"].update(state_data[ROR_CODE].unique())
        
        return {
            region_type: sorted(list(codes))
            for region_type, codes in result.items()
            if codes
        }
    
    def get_county_mapping(self) -> Dict[int, Tuple[int, RegionType]]:
        """
        Map each county to its region code and type based on the current region selection.
        
        Returns:
            Dictionary mapping county_code -> (region_code, region_type)
        """
        county_mapping = {}
        selected_regions = self.get_selected_regions()

        for region_type, region_codes in selected_regions.items():
            if not region_codes:
                continue

            region_col = {
                "county": COUNTY_CODE,
                "amr": AMR_CODE,
                "ror": ROR_CODE,
                "state": STATE_CODE,
            }[region_type]
            
            mask = self.region_mapping[region_col].isin(region_codes)
            counties = self.region_mapping.loc[mask, COUNTY_CODE].astype(int).unique()

            for county_code in counties:
                county_row = self.region_mapping[self.region_mapping[COUNTY_CODE].astype(int) == county_code]
                if len(county_row) > 0:
                    region_code = int(county_row.iloc[0][region_col])
                    county_mapping[county_code] = (region_code, region_type)
        
        return county_mapping
    
    def fill(self, level: Literal["state", "ror", "amr", "county"]):
        """
        Fill the selection by adding all regions at the specified level that are not
        currently represented in the graph.
        
        A region is considered "represented" if any of its parts (or the region itself)
        are already selected. For example, a state is represented if any of its
        counties, AMRs, or RORs are selected, or if the state itself is selected.
        
        Args:
            level: The level at which to fill (state, ror, amr, or county)
        
        Example:
            selector.add_subregions("state", 8, "ror")  # Add RORs for BW
            selector.fill("state")  # Add all states not yet represented
        """
        # Determine coverage based on counties
        all_selected_codes = self.get_all_selected_region_codes()
        covered_counties = set(all_selected_codes.get("county", []))
        fully_covered_states = {
            state
            for state, counties in self.state_to_counties.items()
            if counties.issubset(covered_counties)
        }
        
        unrepresented_states = self.all_states - fully_covered_states
        
        if level == "state":
            if unrepresented_states:
                self.add_regions({"state": list(unrepresented_states)})
        elif level == "ror":
            for state_code in unrepresented_states:
                self.add_subregions("state", state_code, "ror")
        elif level == "amr":
            for state_code in unrepresented_states:
                self.add_subregions("state", state_code, "amr")
        elif level == "county":
            for state_code in unrepresented_states:
                self.add_subregions("state", state_code, "county")
        else:
            raise ValueError(f"Invalid level: {level}. Must be one of: state, ror, amr, county")
        
        # Ensure completeness after filling
        self.is_complete()
    
    def is_complete(self) -> bool:
        """
        Check if the graph is complete, i.e., all counties are included either directly
        or through a parent region (AMR, ROR, or state).
        
        Returns:
            True if all counties are covered, False otherwise.
        
        Raises:
            ValueError: If the graph is incomplete, with details about missing counties.
        """
        # Get all counties covered by current selection (directly or through hierarchy)
        all_selected_codes = self.get_all_selected_region_codes()
        covered_counties = set(all_selected_codes.get("county", []))

        missing_counties = self.all_counties - covered_counties
        
        if missing_counties:
            raise ValueError(
                f"Graph is incomplete: {len(missing_counties)} counties are not covered. "
                f"Missing counties: {sorted(list(missing_counties))[:10]}{'...' if len(missing_counties) > 10 else ''}"
            )
        
        return True
    
    def clear_selection(self):
        """Clear all region selections."""
        self.region_selection = {
            "county": set(),
            "amr": set(),
            "ror": set(),
            "state": set()
        }
    
    def __repr__(self) -> str:
        """String representation of the RegionSelector."""
        selected = self.get_selected_regions()
        counts = {k: len(v) for k, v in selected.items()}
        return f"RegionSelector(selected_regions={counts})"

