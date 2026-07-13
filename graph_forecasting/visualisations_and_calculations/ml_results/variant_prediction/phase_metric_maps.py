"""D4: per-phase regional metric maps for variant link prediction.

For each metric, a models (rows) × phases (cols) grid of choropleths. A region's
value is the metric computed from its edge confusion counts pooled over all
runs/folds in that phase. Reuses the case-prediction geometry and the shared
choropleth helper. A second pass restricts to the top-X variants. Grids are
produced per horizon (each pools only that horizon's folds).

Output: <variant_images>/phase_maps/{metric}/all_models_h{H}{_top30}.{pdf,png}
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm

from visualisations_and_calculations.dataset_analysis.regional_differences.regional_metric_maps import (
    plot_choropleth,
)
from visualisations_and_calculations.common.style import FONT, apply_style, save_figure

from ..config import VARIANT_HORIZONS, VARIANT_IMAGES_PATH
from ..phase_metric_maps import build_geometry
from ..tables import _assign_phase, _phase_sort_key
from .loader import load_variant_confusion
from .shared import (
    GNN_MODELS,
    METRICS,
    MODEL_DISPLAY,
    metric_from_counts,
    load_main_phases,
    order_models,
)

logger = logging.getLogger(__name__)

_KEYS = ["region_code", "region_type", "phase", "model_key"]


def _norm(cfg, vmin_data: float):
    """Colour scale running from the lowest observed value up to the metric max.

    Anchoring vmin to the data (rather than 0) spreads the colours across the
    range actually present, so near-ceiling metrics stay legible. MCC keeps its
    0-centred diverging scale when the data straddles 0.
    """
    vmax = cfg.vmax
    if not np.isfinite(vmin_data) or vmin_data >= vmax:
        vmin_data = cfg.vmin
    if cfg.diverging and vmin_data < 0.0 < vmax:
        return TwoSlopeNorm(vcenter=0.0, vmin=vmin_data, vmax=vmax)
    return Normalize(vmin=vmin_data, vmax=vmax)


def _value_frame(df: pd.DataFrame, metric_col: str, var_prefix: str) -> pd.DataFrame:
    """[region_code, region_type, phase, model_key, value] for one metric.

    Aggregated across runs: pool each run's folds (per region/phase) into a
    per-run metric, then average across runs (NaN runs skipped). The caller
    restricts `df` to a single horizon, so maps are horizon-specific.
    """
    cfg = METRICS[metric_col]
    p = f"{var_prefix}{cfg.scope}"
    cols = [f"{p}{c}" for c in ("tp", "fp", "tn", "fn")]
    per_run = df.groupby(_KEYS + ["run_idx"], observed=True)[cols].sum().reset_index()
    per_run["m"] = metric_from_counts(
        cfg.key, per_run[cols[0]], per_run[cols[1]], per_run[cols[2]], per_run[cols[3]])
    return per_run.groupby(_KEYS, observed=True)["m"].mean().reset_index(name="value")


def _plot_grid(value_df: pd.DataFrame, metric_col: str, models: list[str],
               phases_present: list[str], regions, state_gdf,
               out_dir: Path, name: str, scope_label: str) -> Path:
    apply_style()
    cfg = METRICS[metric_col]
    vmin_data = float(np.nanmin(value_df["value"].to_numpy(dtype=float))) \
        if value_df["value"].notna().any() else cfg.vmin
    norm = _norm(cfg, vmin_data)
    nr, nc = len(models), len(phases_present)
    fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 4.4 * nr), squeeze=False)
    for r, model in enumerate(models):
        for c, phase in enumerate(phases_present):
            ax = axes[r][c]
            ax.set_axis_off()
            sub = value_df[(value_df["model_key"] == model) & (value_df["phase"] == phase)]
            plot_choropleth(ax, regions, sub.rename(columns={"value": metric_col}),
                            metric_col, state_gdf, phase if r == 0 else "",
                            add_colorbar=False, cmap=cfg.cmap, norm=norm)
            if c == 0:
                ax.text(-0.04, 0.5, MODEL_DISPLAY.get(model, model), rotation=90,
                        ha="right", va="center", transform=ax.transAxes,
                        fontsize=FONT.TITLE_SMALL, fontweight="bold")
    sm = ScalarMappable(cmap=cfg.cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.6, pad=0.02)
    cbar.set_label(cfg.label, fontsize=FONT.TITLE_LARGE)
    cbar.ax.tick_params(labelsize=FONT.TITLE_SMALL)
    save_figure(fig, out_dir, f"{name}.pdf")
    return out_dir / f"{name}.pdf"


def _build(df: pd.DataFrame, regions, state_gdf, horizon: int, var_prefix: str,
           suffix: str, scope_label: str) -> list[Path]:
    # Maps compare the GNN models only; the persistence baseline ("Last") is the
    # reference, not a map row (it never predicts new edges -> all-zero / NaN).
    # df is already restricted to one horizon by the caller.
    df = df[df["model_key"].isin(GNN_MODELS)]
    phases_present = [p for p in sorted(df["phase"].unique(), key=_phase_sort_key) if p != "—"]
    models = order_models(df["model_key"].unique())
    paths: list[Path] = []
    for metric_col in METRICS:
        value_df = _value_frame(df[df["phase"] != "—"], metric_col, var_prefix)
        if value_df["value"].notna().sum() == 0:
            continue
        out_dir = VARIANT_IMAGES_PATH / "phase_maps" / metric_col
        paths.append(_plot_grid(value_df, metric_col, models, phases_present,
                                regions, state_gdf, out_dir,
                                f"all_models_h{horizon}{suffix}",
                                f"{scope_label}, h{horizon} ({horizon + 1}wk ahead)"))
    return paths


def main(horizons=VARIANT_HORIZONS) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = load_variant_confusion()
    if df.empty:
        logger.warning("No variant confusion data; skipping D4.")
        return []
    df = df.copy()
    df["phase"] = _assign_phase(df, load_main_phases())
    regions, state_gdf = build_geometry()

    paths: list[Path] = []
    for h in horizons:
        hdf = df[df["horizon"] == h]
        if hdf.empty:
            continue
        # "all variants" plus the focused top-30 (per-date most-edged) view.
        paths += _build(hdf, regions, state_gdf, h, "", "", "all variants")
        paths += _build(hdf, regions, state_gdf, h, "top30_", "_top30", "top 30 variants")
    logger.info("Wrote %d variant phase-map grids", len(paths))
    return paths


if __name__ == "__main__":
    main()
