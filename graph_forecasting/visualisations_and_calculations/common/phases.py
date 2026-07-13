"""Pandemic-phase loading shared across the dataset-analysis figures."""

import pandas as pd


def load_main_phases(csv_path, *, include_subphases: bool = False) -> pd.DataFrame:
    """Phase definitions from *csv_path*.

    By default only main phases are kept (numeric ids); lettered sub-phases
    (e.g. ``6a``) are dropped. Index is reset.
    """
    df = pd.read_csv(csv_path)
    if not include_subphases:
        df = df[~df["phase"].astype(str).str.contains(r"[a-z]", na=False)].copy()
    return df.reset_index(drop=True)
