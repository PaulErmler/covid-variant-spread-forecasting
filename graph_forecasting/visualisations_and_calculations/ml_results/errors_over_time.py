"""
Per-metric error-over-time line plots.

Top panel:  one line per model, x = target_date, y = per-target-date mean of
            metric across all folds whose target_date == this date, shaded
            band = ±1 std across the 5 runs.
Bottom panel: national weekly cases (filled area), shared x-axis, pandemic
            phase backdrop drawn on both panels via the same helpers used by
            variant_development_visualisation.

One PDF+PNG per (horizon × metric).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualisations_and_calculations.common.style import (
    COLORS,
    FONT,
    GRID_ALPHA,
    apply_style,
    save_figure,
)

from .config import CASE_HORIZONS, METRIC_LABELS, METRIC_LOGY_DEFAULTS, case_images_path
from .shared import (
    AGG_MODES,
    DEFAULT_AGG_MODE,
    ENSEMBLE_KEYS,
    MODEL_COLOURS,
    MODEL_DISPLAY,
    add_fine_date_grid,
    apply_metric_to_error,
    draw_phase_labels_top,
    draw_phase_spans,
    load_case_tidy,
    load_main_phases,
    load_weekly_cases,
    log_safe_band,
    order_models,
    plot_cases_subplot,
)

logger = logging.getLogger(__name__)

METRICS: tuple[str, ...] = ("mae", "mse", "male")


def _per_run_per_date(tidy: pd.DataFrame, metric: str) -> pd.DataFrame:
    """
    Build a frame indexed by (model_key, run_idx, target_date) with the
    metric averaged across folds × regions for that date in that run.
    """
    work = tidy.copy()
    work["__v"] = apply_metric_to_error(work, metric)
    return (
        work.groupby(["model_key", "run_idx", "target_date"], observed=True)["__v"]
            .mean()
            .reset_index(name=metric)
    )


def _model_series(per_run: pd.DataFrame, metric: str) -> dict[str, pd.DataFrame]:
    """
    For each model, return a frame indexed by target_date with `mean` and
    `std` of the metric across the (1–5) runs.
    """
    out: dict[str, pd.DataFrame] = {}
    for model_key, grp in per_run.groupby("model_key", observed=True):
        wide = (
            grp.groupby("target_date")[metric]
               .agg(["mean", "std", "count"])
               .rename_axis("target_date")
               .reset_index()
               .sort_values("target_date")
        )
        wide["std"] = wide["std"].fillna(0.0)
        out[str(model_key)] = wide
    return out


def _metric_band_floor(series_by_model: dict[str, pd.DataFrame]) -> float:
    """Positive floor for log-scale bands = half the smallest positive mean."""
    pos = [
        wide["mean"].to_numpy(dtype=float)[wide["mean"].to_numpy(dtype=float) > 0]
        for wide in series_by_model.values() if not wide.empty
    ]
    pos = np.concatenate(pos) if pos else np.array([1.0])
    return float(pos.min()) * 0.5 if pos.size else 1e-3


def compute_metric_ylim(
    tidies: dict[int, pd.DataFrame],
    metric: str,
    *,
    logy: bool,
) -> tuple[tuple[float, float], float]:
    """
    Shared (ymin, ymax) and band_floor across every horizon of one metric, so
    all plots in `over_time/{metric}/` use the same y frame and are comparable.
    """
    uppers: list[float] = []
    lowers: list[float] = []
    floors: list[float] = []
    for tidy in tidies.values():
        if tidy.empty:
            continue
        series = _model_series(_per_run_per_date(tidy, metric), metric)
        floors.append(_metric_band_floor(series))
        for wide in series.values():
            mu = wide["mean"].to_numpy(dtype=float)
            sd = wide["std"].to_numpy(dtype=float)
            if mu.size:
                uppers.append(float((mu + sd).max()))
                lowers.append(float((mu - sd).min()))
    if not uppers:
        return (0.0, 1.0), 1e-3
    upper = max(uppers)
    band_floor = min(floors) if floors else 1e-3
    if logy:
        return (band_floor, upper * 1.15), band_floor
    return (0.0, upper * 1.05), band_floor


def plot_one(
    tidy: pd.DataFrame,
    horizon: int,
    metric: str,
    out_dir: Path,
    *,
    logy: bool,
    cases_df: pd.DataFrame,
    phases: list[dict],
    ylim: tuple[float, float] | None = None,
    band_floor: float | None = None,
    fine_grid: bool = True,
    show_band: bool = True,
) -> Path:
    apply_style()
    per_run = _per_run_per_date(tidy, metric)
    series = _model_series(per_run, metric)
    models = order_models(series.keys())

    # x-extent comes from the MODEL target dates, not the cases frame, so the
    # holdout region (which the experiments excluded from CV) never appears.
    all_dates = pd.concat([series[m]["target_date"] for m in models])
    x_min = all_dates.min()
    x_max = all_dates.max()

    # Positive floor for log-scale uncertainty bands (see log_safe_band).
    # When a shared floor is passed in (for cross-horizon comparability) use it.
    band_floor = band_floor if band_floor is not None else _metric_band_floor(series)

    # Clip the cases panel to the regular (non-holdout) window, padded by one
    # week each side. The national cases series is dated on Mondays while the
    # model target dates are Sundays, so a strict [x_min, x_max] clip drops the
    # last weekly bin and leaves a ~6-day gap at the right edge. The pad pulls
    # in the neighbouring Monday bins; xlim still pins the visible range so the
    # extra points are drawn off-screen and the area fills edge-to-edge.
    pad = pd.Timedelta(days=7)
    cases_clip = cases_df[(cases_df["date"] >= x_min - pad) & (cases_df["date"] <= x_max + pad)]

    fig, (ax_main, ax_cases) = plt.subplots(
        2, 1, figsize=(14, 7), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
    )

    # Phase shading only (labels added at the top after the y-scale is set).
    draw_phase_spans(ax_main, phases, x_min=x_min, x_max=x_max, draw_labels=False)

    for model_key in models:
        wide = series[model_key]
        colour = MODEL_COLOURS.get(model_key, COLORS.MID_GRAY)
        x = wide["target_date"]
        mu = wide["mean"].to_numpy(dtype=float)
        sd = wide["std"].to_numpy(dtype=float)
        if show_band:
            lower, upper = log_safe_band(mu, sd, logy=logy, floor=band_floor)
            ax_main.fill_between(x, lower, upper, color=colour, alpha=0.18, linewidth=0)
        is_ens = model_key in ENSEMBLE_KEYS
        ax_main.plot(x, mu, color=colour,
                     linewidth=2.6 if is_ens else 1.4,
                     linestyle="--" if is_ens else "-",
                     zorder=5 if is_ens else 3,
                     label=MODEL_DISPLAY.get(model_key, model_key))

    ax_main.set_ylabel(METRIC_LABELS.get(metric, metric.upper()),
                       fontsize=FONT.AXIS_LABEL)
    ax_main.tick_params(axis="x", labelbottom=False)
    ax_main.grid(True, linestyle="--", alpha=GRID_ALPHA)
    ax_main.set_xlim(x_min, x_max)
    if logy:
        ax_main.set_yscale("log")
    if ylim is not None:
        ax_main.set_ylim(*ylim)

    # Phase labels pinned to the very top (works on log + linear).
    draw_phase_labels_top(ax_main, phases, x_min, x_max)

    leg = ax_main.legend(loc="upper left", bbox_to_anchor=(1.005, 1.0),
                         fontsize=FONT.LEGEND, framealpha=0.9)
    leg.set_zorder(7)

    # Bottom panel: cases with phase backdrop (clipped to the same window).
    draw_phase_spans(ax_cases, phases, x_min=x_min, x_max=x_max, draw_labels=False)
    plot_cases_subplot(ax_cases, cases_clip)
    ax_cases.set_xlim(x_min, x_max)
    # Log-scale the cases panel. The area fill keeps its baseline at 0 (clipped
    # to the axis floor by matplotlib); pin a positive floor from the data.
    ax_cases.set_yscale("log")
    cases_pos = cases_clip["cases"][cases_clip["cases"] > 0]
    if len(cases_pos):
        ax_cases.set_ylim(float(cases_pos.min()) * 0.8, float(cases_clip["cases"].max()) * 1.3)
    ax_cases.set_ylabel("Cases (7-day, log)", fontsize=FONT.TITLE_MEDIUM)

    # Fine monthly vertical gridlines on both panels (shared x).
    add_fine_date_grid(ax_main, on=fine_grid)
    add_fine_date_grid(ax_cases, on=fine_grid)

    # Reserve right margin for the outside legend.
    fig.tight_layout(rect=[0, 0, 0.86, 1.0])
    fig.subplots_adjust(hspace=0.08)

    out_dir = out_dir / metric
    save_figure(fig, out_dir, f"h{horizon}.pdf")
    return out_dir / f"h{horizon}.pdf"


def main(
    horizons: Iterable[int] = CASE_HORIZONS,
    metrics: Iterable[str] = METRICS,
    logy_overrides: dict[str, bool] | None = None,
    fine_grid: bool = True,
    mode: str = DEFAULT_AGG_MODE,
    ensembles: bool = False,
) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cases_df = load_weekly_cases()
    phases = load_main_phases()

    out_dir = case_images_path(mode, ensembles) / "over_time"
    out_paths: list[Path] = []

    # Load each horizon's tidy frame once and reuse for both the range pre-pass
    # and rendering, so every plot in `over_time/{metric}/` shares its y frame.
    horizons = list(horizons)
    tidies = {h: load_case_tidy(f"case_prediction_h{h}", mode, include_ensembles=ensembles)
              for h in horizons}

    # Over-time plots span full waves, so error magnitudes cover orders of
    # magnitude — log-scale MAE (in addition to MSE) here. CLI --logy overrides.
    over_time_logy = {**METRIC_LOGY_DEFAULTS, "mae": True}

    # best_val keeps one run per fold, so there is no across-run spread to band.
    show_band = mode == "avg"

    for metric in metrics:
        logy = over_time_logy.get(metric, False)
        if logy_overrides and metric in logy_overrides:
            logy = logy_overrides[metric]
        ylim, band_floor = compute_metric_ylim(tidies, metric, logy=logy)
        for h in horizons:
            tidy = tidies[h]
            if tidy.empty:
                logger.warning("No data for case_prediction_h%s, skipping", h)
                continue
            out_paths.append(
                plot_one(tidy, h, metric, out_dir,
                         logy=logy, cases_df=cases_df, phases=phases,
                         ylim=ylim, band_floor=band_floor, fine_grid=fine_grid,
                         show_band=show_band)
            )
    return out_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--horizon", type=int, action="append",
                        help="Limit to specific horizons (repeatable).")
    parser.add_argument("--metric", type=str, action="append",
                        help="Limit to specific metrics (repeatable).")
    parser.add_argument("--logy", action="append", default=[],
                        help="Override log-y per metric, format: metric=true|false (repeatable).")
    parser.add_argument("--no_fine_grid", action="store_true",
                        help="Disable the fine monthly vertical gridlines.")
    parser.add_argument("--mode", choices=AGG_MODES, default=DEFAULT_AGG_MODE,
                        help="Run-aggregation mode (default: best_val).")
    parser.add_argument("--ensembles", action="store_true",
                        help="Add ensemble models (avg mode only) -> separate folder.")
    args = parser.parse_args()

    logy_overrides: dict[str, bool] = {}
    for spec in args.logy:
        if "=" not in spec:
            continue
        k, v = spec.split("=", 1)
        logy_overrides[k.strip()] = v.strip().lower() in {"1", "true", "yes", "on"}

    main(
        horizons=args.horizon if args.horizon else CASE_HORIZONS,
        metrics=args.metric if args.metric else METRICS,
        logy_overrides=logy_overrides,
        fine_grid=not args.no_fine_grid,
        mode=args.mode,
        ensembles=args.ensembles and args.mode == "avg",
    )
