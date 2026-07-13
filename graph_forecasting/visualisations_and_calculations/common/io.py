"""Per-level feature-CSV loading shared across the threshold scripts."""

from pathlib import Path
from typing import Callable, Dict, Optional

import pandas as pd


def load_level_data(
    base_path: Path,
    level_files: Dict[str, str],
    loader: Optional[Callable[[Path], pd.DataFrame]] = None,
    usecols: Optional[list] = None,
) -> Dict[str, pd.DataFrame]:
    """Load per-level feature CSVs, skipping missing files.

    *loader* takes a Path and returns a DataFrame; pass a custom one when
    annotation is needed (e.g. check_logit_cap.load_and_annotate). When None, a
    plain ``pd.read_csv(p, usecols=usecols)`` is used.
    """
    if loader is None:
        loader = lambda p: pd.read_csv(p, usecols=usecols)

    data: Dict[str, pd.DataFrame] = {}
    for level, fname in level_files.items():
        path = base_path / fname
        if not path.exists():
            print(f"  Warning: {path} not found, skipping.")
            continue
        print(f"  Loading {level} …")
        data[level] = loader(path)
    return data
