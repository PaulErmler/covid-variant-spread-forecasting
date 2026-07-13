"""Per-region phase maps for the new-edge-weighted variant-macro F1.

Same models (rows) × phases (cols) choropleth grid as the micro D4 maps
(`phase_metric_maps`), but a region's value is the new-edge-weighted variant-macro
F1 (see ``weighted_macro``): per (region, variant) the F1 is computed from that
region's confusion counts pooled over the phase's weeks, then averaged across
variants weighted by their new-edge count, then averaged across runs. Produced
for the all-edges F1 (`f1`) and the first-time F1 (`ft_f1`), one grid per horizon.
The all-edges F1 grids include the persistence ("Last") baseline; the first-time
F1 grids exclude it (it never predicts new edges).

Output: <variant_images>/phase_maps_weighted/{all_variants,top3,top15}/{f1|ft_f1}/all_models_h{H}.{pdf,png,csv}
"""

from __future__ import annotations

import logging
from pathlib import Path

from ..config import VARIANT_HORIZONS, VARIANT_IMAGES_PATH
from ..phase_metric_maps import build_geometry
from ..tables import _assign_phase, _phase_sort_key
from .phase_metric_maps import _plot_grid
from .shared import GNN_MODELS, METRICS, load_main_phases, order_models
from .weighted_macro import load_regions, region_phase_values

logger = logging.getLogger(__name__)

# (variant-scope prefix, output subfolder, metric keys to render). All-edges and
# first-time F1 for all variants; first-time F1 only for the within-phase top-N.
SCOPE_VIEWS: list[tuple[str, str, tuple[str, ...]]] = [
    ("", "all_variants", ("f1", "ft_f1")),
    ("ptop3_", "top3", ("ft_f1",)),
    ("ptop15_", "top15", ("f1", "ft_f1")),
]


def main(horizons=VARIANT_HORIZONS) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    reg = load_regions()
    if reg.empty:
        logger.warning("No weighted-macro region data; skipping weighted phase maps.")
        return []
    reg = reg.copy()
    reg["phase"] = _assign_phase(reg, load_main_phases())
    reg = reg[reg["phase"] != "—"]
    regions, state_gdf = build_geometry()

    paths: list[Path] = []
    for h in horizons:
        hreg = reg[reg["horizon"] == h]
        if hreg.empty:
            continue
        phases_present = [p for p in sorted(hreg["phase"].unique(), key=_phase_sort_key)
                          if p != "—"]
        for scope, scope_folder, metric_cols in SCOPE_VIEWS:
            for metric_col in metric_cols:
                # First-time metrics exclude the persistence baseline (it never
                # predicts new edges); all-edges F1 keeps it.
                mreg = (hreg[hreg["model_key"].isin(GNN_MODELS)]
                        if metric_col.startswith("ft_") else hreg)
                models = order_models(mreg["model_key"].unique())
                value_df = region_phase_values(mreg, metric_col, scope)
                if value_df.empty or value_df["value"].notna().sum() == 0:
                    continue
                out_dir = VARIANT_IMAGES_PATH / "phase_maps_weighted" / scope_folder / metric_col
                cfg = METRICS[metric_col]
                # Sibling CSV with the actual per-region/phase value.
                out_dir.mkdir(parents=True, exist_ok=True)
                value_df.sort_values(["model_key", "phase", "region_type", "region_code"]) \
                        .to_csv(out_dir / f"all_models_h{h}.csv", index=False)
                paths.append(_plot_grid(
                    value_df, metric_col, models, phases_present, regions, state_gdf,
                    out_dir, f"all_models_h{h}",
                    f"new-edge-weighted {cfg.label}, h{h} ({h + 1}wk ahead)"))
    logger.info("Wrote %d weighted-macro phase-map grids (+CSVs)", len(paths))
    return paths


if __name__ == "__main__":
    main()
