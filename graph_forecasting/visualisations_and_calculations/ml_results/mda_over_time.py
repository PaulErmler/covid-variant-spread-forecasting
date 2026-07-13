"""
Mean directional accuracy (MDA) over time.

Top panel:  one line per model, x = target_date, y = per-target-date MDA (%) =
            the fraction of (fold, region) points where the model predicted the
            correct direction of change from the persistence anchor (last
            observed value) to the actual future value. Band = ±1 std across runs
            (avg mode only). A 50% "chance" reference line is drawn.
Bottom panel: national weekly cases with the same pandemic-phase backdrop, shared
            x-axis — identical framing to errors_over_time.

The persistence baseline IS the anchor, so it has no MDA line and is excluded.

One PDF+PNG per horizon.
Output: <ml_results>/case_prediction[_ensembles]/<mode>/over_time/mda/h{h}.{pdf,png}
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from visualisations_and_calculations.common.style import (
    COLORS, FONT, GRID_ALPHA, apply_style, save_figure,
)

from .config import CASE_HORIZONS, case_images_path
from .errors_over_time import _model_series
from .shared import (
    AGG_MODES,
    DEFAULT_AGG_MODE,
    ENSEMBLE_KEYS,
    MODEL_COLOURS,
    MODEL_DISPLAY,
    add_fine_date_grid,
    draw_phase_labels_top,
    draw_phase_spans,
    load_case_tidy,
    load_main_phases,
    load_weekly_cases,
    order_models,
    plot_cases_subplot,
)

logger = logging.getLogger(__name__)

BASELINE = "persistence"

# Enlarged text sizes; phase labels sit above the panel so they never overlap the lines.
FS_AXIS_LABEL = 16
FS_TICK = 14
FS_LEGEND = 13
FS_PHASE_LABEL = 13
FS_PHASE_DESC = 11


def _mda_per_run_per_date(tidy: pd.DataFrame) -> pd.DataFrame:
    """
    Frame [model_key, run_idx, target_date, mda] — directional accuracy (%) per
    date per run. The persistence prediction (the "no change" anchor) sets the
    reference; a point is correct when the model predicts the right sign of change
    from that anchor to the actual future value. Baseline rows define the anchor
    and are excluded from the output (same logic as tables._mda_per_run).
    """
    base = (tidy[tidy["model_key"] == BASELINE]
            [["fold_idx", "region_idx", "target_date", "prediction"]]
            .drop_duplicates(["fold_idx", "region_idx", "target_date"])
            .rename(columns={"prediction": "__anchor"}))
    cols = ["model_key", "run_idx", "target_date", "mda"]
    if base.empty:
        return pd.DataFrame(columns=cols)
    mod = tidy[tidy["model_key"] != BASELINE].merge(
        base, on=["fold_idx", "region_idx", "target_date"], how="inner")
    if mod.empty:
        return pd.DataFrame(columns=cols)
    actual_dir = np.sign(mod["target"].to_numpy() - mod["__anchor"].to_numpy())
    pred_dir = np.sign(mod["prediction"].to_numpy() - mod["__anchor"].to_numpy())
    mod["__hit"] = (pred_dir == actual_dir).astype(float)
    return (mod.groupby(["model_key", "run_idx", "target_date"], observed=True)["__hit"]
            .mean().mul(100.0).reset_index(name="mda"))


def plot_one(tidy: pd.DataFrame, horizon: int, out_dir: Path, *,
             cases_df: pd.DataFrame, phases: list[dict],
             show_band: bool = True, fine_grid: bool = True) -> Path | None:
    apply_style()
    per_run = _mda_per_run_per_date(tidy)
    if per_run.empty:
        logger.warning("No MDA data for horizon h%s (no persistence anchor?)", horizon)
        return None
    series = _model_series(per_run, "mda")
    models = order_models(series.keys())
    if not models:
        return None

    # x-extent from the model target dates (excludes the holdout window).
    all_dates = pd.concat([series[m]["target_date"] for m in models])
    x_min, x_max = all_dates.min(), all_dates.max()
    pad = pd.Timedelta(days=7)
    cases_clip = cases_df[(cases_df["date"] >= x_min - pad) & (cases_df["date"] <= x_max + pad)]

    fig, (ax_main, ax_cases) = plt.subplots(
        2, 1, figsize=(14, 7), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
    )

    draw_phase_spans(ax_main, phases, x_min=x_min, x_max=x_max, draw_labels=False)
    # 50% = chance for a sign call; lines above it beat a coin flip.
    ax_main.axhline(50.0, color=COLORS.MID_GRAY, linestyle=":", linewidth=1.0, zorder=2)

    for model_key in models:
        wide = series[model_key]
        colour = MODEL_COLOURS.get(model_key, COLORS.MID_GRAY)
        x = wide["target_date"]
        mu = wide["mean"].to_numpy(dtype=float)
        sd = wide["std"].to_numpy(dtype=float)
        if show_band:
            lower = np.clip(mu - sd, 0.0, 100.0)
            upper = np.clip(mu + sd, 0.0, 100.0)
            ax_main.fill_between(x, lower, upper, color=colour, alpha=0.18, linewidth=0)
        is_ens = model_key in ENSEMBLE_KEYS
        ax_main.plot(x, mu, color=colour,
                     linewidth=2.6 if is_ens else 1.4,
                     linestyle="--" if is_ens else "-",
                     zorder=5 if is_ens else 3,
                     label=MODEL_DISPLAY.get(model_key, model_key))

    ax_main.set_ylabel("MDA (%)", fontsize=FS_AXIS_LABEL)
    ax_main.set_ylim(0, 100)
    ax_main.tick_params(axis="x", labelbottom=False)
    ax_main.tick_params(axis="y", labelsize=FS_TICK)
    ax_main.grid(True, linestyle="--", alpha=GRID_ALPHA)
    ax_main.set_xlim(x_min, x_max)
    draw_phase_labels_top(ax_main, phases, x_min, x_max,
                          label_fs=FS_PHASE_LABEL, desc_fs=FS_PHASE_DESC,
                          y_label=1.05, y_desc=1.02, va="bottom", draw_desc=False)

    leg = ax_main.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0),
                         fontsize=FS_LEGEND, framealpha=0.9)
    leg.set_zorder(7)

    draw_phase_spans(ax_cases, phases, x_min=x_min, x_max=x_max, draw_labels=False)
    plot_cases_subplot(ax_cases, cases_clip)
    ax_cases.set_xlim(x_min, x_max)
    ax_cases.set_yscale("log")
    cases_pos = cases_clip["cases"][cases_clip["cases"] > 0]
    if len(cases_pos):
        ax_cases.set_ylim(float(cases_pos.min()) * 0.8, float(cases_clip["cases"].max()) * 1.3)
    ax_cases.set_ylabel("Cases (7-day, log)", fontsize=FS_AXIS_LABEL)
    ax_cases.tick_params(axis="both", labelsize=FS_TICK)

    add_fine_date_grid(ax_main, on=fine_grid)
    add_fine_date_grid(ax_cases, on=fine_grid)

    # Reserve headroom at the top for the phase labels sitting above the panel.
    fig.tight_layout(rect=[0, 0, 0.86, 0.93])
    fig.subplots_adjust(hspace=0.08)

    out_dir = out_dir / "mda"
    path = save_figure(fig, out_dir, f"h{horizon}.pdf")
    plt.close(fig)
    return path


def main(horizons: Iterable[int] = CASE_HORIZONS,
         mode: str = DEFAULT_AGG_MODE,
         ensembles: bool = False,
         fine_grid: bool = True) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cases_df = load_weekly_cases()
    phases = load_main_phases()
    out_dir = case_images_path(mode, ensembles) / "over_time"
    # best_val keeps one run per fold, so there is no across-run spread to band.
    show_band = mode == "avg"

    out_paths: list[Path] = []
    for h in horizons:
        tidy = load_case_tidy(f"case_prediction_h{h}", mode, include_ensembles=ensembles)
        if tidy.empty:
            logger.warning("No data for case_prediction_h%s, skipping", h)
            continue
        path = plot_one(tidy, h, out_dir, cases_df=cases_df, phases=phases,
                        show_band=show_band, fine_grid=fine_grid)
        if path:
            out_paths.append(path)
    return out_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--horizon", type=int, action="append",
                        help="Limit to specific horizons (repeatable).")
    parser.add_argument("--no_fine_grid", action="store_true",
                        help="Disable the fine monthly vertical gridlines.")
    parser.add_argument("--mode", choices=AGG_MODES, default=DEFAULT_AGG_MODE,
                        help="Run-aggregation mode (default: best_val).")
    parser.add_argument("--ensembles", action="store_true",
                        help="Add ensemble models (avg mode only) -> separate folder.")
    args = parser.parse_args()
    main(
        horizons=args.horizon if args.horizon else CASE_HORIZONS,
        mode=args.mode,
        ensembles=args.ensembles and args.mode == "avg",
        fine_grid=not args.no_fine_grid,
    )
