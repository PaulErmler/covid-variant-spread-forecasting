"""
Per-phase regional metric maps.

For each model, a figure with one choropleth per pandemic phase, colouring each
region by a metric aggregated over that phase. Three metrics:
  - mae   : mean |error| (cases / 100k) — lower is better (OrRd)
  - beats : % of region-time points beating the Last baseline 
  - mda   : mean directional accuracy (%) 

Also an "all models" figure per metric: a models × phases grid of maps.

Geometry reuses the SPR (ROR) + state shapefiles via regional_metric_maps:
ROR polygons for the four focus states (e.g. NRW 5, RP 7, BW 8, BY 9) and state
polygons for the other twelve — matching the graph's region set. Metrics use the
horizon-0 (+1 week) forecast. Honours ML_ANALYSES_NAME / ML_RESULTS_DIR.

Output: <ml_results>/case_prediction/phase_maps/{metric}/{model|all_models}.{pdf,png}
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm

from visualisations_and_calculations.dataset_analysis.regional_differences.regional_metric_maps import (
    LEVELS, load_geodata, plot_choropleth,
)
from visualisations_and_calculations.common.states import TOP_SEQ_STATE_IDS
from visualisations_and_calculations.common.style import COLORS, FONT, apply_style, save_figure

from .config import case_images_path

# Phase maps summarise the horizon-0 (+1 week) forecast only, rather than pooling
# all four horizons, so the per-region metric reflects a single forecast lead.
PHASE_MAP_HORIZONS: tuple[int, ...] = (0,)
from .shared import (
    AGG_MODES,
    DEFAULT_AGG_MODE,
    MODEL_DISPLAY,
    MODEL_KEYS,
    load_case_tidy,
    load_main_phases,
)
from .tables import _assign_phase, _phase_sort_key

logger = logging.getLogger(__name__)

BASELINE = "persistence"
# Every non-baseline (GNN) model, in display order. Derived from the shared model list
GNN_MODELS = [m for m in MODEL_KEYS if m != "persistence"]
FOCUS_STATES = TOP_SEQ_STATE_IDS  # NRW, RP, BW, BY — represented at ROR level

# Models shown (as rows) in the all-models grid, in order: GCN base + variant
# (no-edge-filter), then their LSTM counterparts. Override with --models.
GRID_MODELS: tuple[str, ...] = (
    "basegcn", "variantgnn_no_filter", "basegcn_lstm", "variantgnn_lstm_no_filter",
)

# Enlarged type for the print figures: phase column headers, model row labels,
# and the colourbar label/ticks.
PHASE_TITLE_FS = FONT.TITLE_LARGE
MODEL_LABEL_FS = FONT.TITLE_LARGE
CBAR_LABEL_FS = FONT.TITLE_MEDIUM
CBAR_TICK_FS = FONT.AXIS_LABEL


@dataclass
class MetricCfg:
    key: str
    label: str
    cmap: str
    diverging: bool          # True → TwoSlopeNorm centred at 50 (0–100 %)
    vmax: float | None       # used when not diverging (vmin fixed at 0)


METRICS: dict[str, MetricCfg] = {
    "mae":   MetricCfg("mae", "MAE (cases / 100k)", "OrRd", False, None),
    "beats": MetricCfg("beats", "% regions beating Last", "RdYlGn", True, 100.0),
    "mda":   MetricCfg("mda", "Mean directional accuracy (%)", "RdYlGn", True, 100.0),
}


# Geometry

def build_geometry() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """
    Combined region geometry matching the graph: ROR polygons for the four
    focus states, state polygons for the rest. Returns (regions, state_gdf).
    """
    ror = load_geodata(LEVELS["spr"]).copy()
    ror = ror[(ror["region_code"] // 100).isin(FOCUS_STATES)]
    ror["region_type"] = "ror"

    state_gdf = load_geodata(LEVELS["state"])
    st = state_gdf[~state_gdf["region_code"].isin(FOCUS_STATES)].copy()
    st["region_type"] = "state"

    cols = ["region_code", "region_type", "geometry"]
    regions = gpd.GeoDataFrame(
        pd.concat([ror[cols], st[cols]], ignore_index=True), crs=ror.crs)
    return regions, state_gdf


# Metric aggregation

def _metric_per_region_phase(metric: str, phases: list[dict],
                             mode: str = DEFAULT_AGG_MODE,
                             ensembles: bool = False) -> pd.DataFrame:
    """
    Long frame [model_key, region_code, region_type, phase, value] for the
    horizon-0 (+1 week) forecast, pooled over runs. `value` is the metric
    aggregated over the phase. With `ensembles` the prediction-averaging
    ensemble rows are included (avg mode).
    """
    frames = []
    for h in PHASE_MAP_HORIZONS:
        t = load_case_tidy(f"case_prediction_h{h}", mode, include_ensembles=ensembles)
        if t.empty:
            continue
        t = t.copy()
        t["__ae"] = t["error"].abs()
        t["horizon"] = h
        t["phase"] = _assign_phase(t, phases)
        frames.append(t)
    if not frames:
        return pd.DataFrame()
    allt = pd.concat(frames, ignore_index=True)
    allt = allt[allt["phase"] != "—"]
    keys = ["model_key", "region_code", "region_type", "phase"]

    if metric == "mae":
        out = (allt[allt["model_key"].isin(GNN_MODELS)]
               .groupby(keys, observed=True)["__ae"].mean().reset_index(name="value"))
        return out

    # beats / mda need the persistence anchor per (horizon, fold, region).
    base = (allt[allt["model_key"] == BASELINE]
            [["fold_idx", "region_code", "region_type", "horizon", "__ae", "prediction", "target"]]
            .drop_duplicates(["fold_idx", "region_code", "region_type", "horizon"])
            .rename(columns={"__ae": "__base_ae", "prediction": "__anchor", "target": "__target"}))
    mod = allt[allt["model_key"].isin(GNN_MODELS)].merge(
        base, on=["fold_idx", "region_code", "region_type", "horizon"], how="inner")

    if metric == "beats":
        mod["__hit"] = (mod["__ae"] < mod["__base_ae"]).astype(float)
    else:  # mda
        actual_dir = np.sign(mod["__target"].to_numpy() - mod["__anchor"].to_numpy())
        pred_dir = np.sign(mod["prediction"].to_numpy() - mod["__anchor"].to_numpy())
        mod["__hit"] = (pred_dir == actual_dir).astype(float)

    out = (mod.groupby(keys, observed=True)["__hit"].mean()
           .mul(100.0).reset_index(name="value"))
    return out


# Plotting

def _norm_for(cfg: MetricCfg, vmax: float):
    if cfg.diverging:
        return TwoSlopeNorm(vcenter=50.0, vmin=0.0, vmax=100.0)
    return Normalize(vmin=0.0, vmax=vmax)


def _draw(ax, regions, sub: pd.DataFrame, state_gdf, title, cfg, norm) -> None:
    """Draw one phase/model map onto ax (sub has region_code + value)."""
    plot_choropleth(ax, regions, sub.rename(columns={"value": cfg.key}), cfg.key,
                    state_gdf, title, add_colorbar=False, cmap=cfg.cmap, norm=norm)
    if title:
        ax.set_title(title, fontsize=PHASE_TITLE_FS, fontweight="bold", pad=6)


def _add_colorbar(fig, axes, cfg: MetricCfg, norm) -> None:
    sm = ScalarMappable(cmap=cfg.cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, shrink=0.6, pad=0.04, aspect=40,
                        location="bottom", orientation="horizontal")
    cbar.set_label(cfg.label, fontsize=CBAR_LABEL_FS)
    cbar.ax.tick_params(labelsize=CBAR_TICK_FS)


def _wrap_model_label(model: str) -> str:
    """Break a model display name across lines so the enlarged rotated row
    label stays within its row: the ``-LSTM`` suffix and the
    ``(no-edge-filter)`` qualifier each get their own line."""
    return (MODEL_DISPLAY.get(model, model)
            .replace(" (", "\n(")
            .replace("-LSTM", "-\nLSTM"))


def _grid_shape(n: int) -> tuple[int, int]:
    cols = 2 if n <= 4 else 3
    rows = int(np.ceil(n / cols))
    return rows, cols


def plot_model(value_df: pd.DataFrame, model: str, phases_present: list[str],
               cfg: MetricCfg, regions, state_gdf, vmax: float, out_dir: Path) -> Path:
    """One figure for a model: a map per phase."""
    apply_style()
    norm = _norm_for(cfg, vmax)
    rows, cols = _grid_shape(len(phases_present))
    fig, axes = plt.subplots(rows, cols, figsize=(5.0 * cols, 6.0 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.set_axis_off()
    for ax, phase in zip(axes, phases_present):
        sub = value_df[(value_df["model_key"] == model) & (value_df["phase"] == phase)]
        _draw(ax, regions, sub, state_gdf, phase, cfg, norm)
    _add_colorbar(fig, list(axes[:len(phases_present)]), cfg, norm)
    save_figure(fig, out_dir, f"{model}.pdf")
    return out_dir / f"{model}.pdf"


def plot_all_models(value_df: pd.DataFrame, models: list[str], phases_present: list[str],
                    cfg: MetricCfg, regions, state_gdf, vmax: float, out_dir: Path) -> Path:
    """One figure: models (rows) × phases (cols) grid of maps."""
    apply_style()
    norm = _norm_for(cfg, vmax)
    nr, nc = len(models), len(phases_present)
    fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 4.4 * nr), squeeze=False)
    for r, model in enumerate(models):
        for c, phase in enumerate(phases_present):
            ax = axes[r][c]
            ax.set_axis_off()
            sub = value_df[(value_df["model_key"] == model) & (value_df["phase"] == phase)]
            title = phase if r == 0 else ""
            _draw(ax, regions, sub, state_gdf, title, cfg, norm)
            if c == 0:
                ax.text(-0.04, 0.5, _wrap_model_label(model), rotation=90,
                        ha="right", va="center", transform=ax.transAxes,
                        fontsize=MODEL_LABEL_FS, fontweight="bold")
    _add_colorbar(fig, axes.ravel().tolist(), cfg, norm)
    save_figure(fig, out_dir, "all_models.pdf")
    return out_dir / "all_models.pdf"


def main(metrics: list[str] | None = None,
         mode: str = DEFAULT_AGG_MODE,
         ensembles: bool = False,
         grid_models: list[str] | None = None) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    metrics = metrics or list(METRICS)
    grid_order = list(grid_models) if grid_models else list(GRID_MODELS)
    phases = load_main_phases()
    regions, state_gdf = build_geometry()
    paths: list[Path] = []

    for metric in metrics:
        cfg = METRICS[metric]
        value_df = _metric_per_region_phase(metric, phases, mode, ensembles=ensembles)
        if value_df.empty:
            logger.warning("No data for metric %s", metric)
            continue
        phases_present = [p for p in sorted(value_df["phase"].unique(), key=_phase_sort_key)]
        present = set(value_df["model_key"].unique())
        models = [m for m in GNN_MODELS if m in present]
        # All-models grid shows the requested subset, in the requested row order.
        grid = [m for m in grid_order if m in present]
        missing = [m for m in grid_order if m not in present]
        if missing:
            logger.warning("Grid models absent from %s data: %s", metric, missing)
        # Shared scale across all models & phases for comparability.
        vmax = cfg.vmax if cfg.vmax is not None else float(
            np.nanpercentile(value_df["value"], 98))
        out_dir = case_images_path(mode, ensembles) / "phase_maps" / metric

        for model in models:
            paths.append(plot_model(value_df, model, phases_present, cfg,
                                    regions, state_gdf, vmax, out_dir))
        paths.append(plot_all_models(value_df, grid, phases_present, cfg,
                                     regions, state_gdf, vmax, out_dir))
        logger.info("Metric %s: wrote %d model maps + 1 all-models grid (%d models)",
                    metric, len(models), len(grid))
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", action="append", choices=list(METRICS))
    parser.add_argument("--mode", choices=AGG_MODES, default=DEFAULT_AGG_MODE,
                        help="Run-aggregation mode (default: best_val).")
    parser.add_argument("--ensembles", action="store_true",
                        help="Add ensemble models (avg mode only) -> separate folder.")
    parser.add_argument("--models", type=lambda s: s.split(","), default=None,
                        help="Comma-separated model_keys (row order) for the all-models "
                             f"grid. Default: {','.join(GRID_MODELS)}")
    args = parser.parse_args()
    main(metrics=args.metric, mode=args.mode,
         ensembles=args.ensembles and args.mode == "avg",
         grid_models=args.models)
