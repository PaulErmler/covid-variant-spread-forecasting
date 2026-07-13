"""
Per-state error lines over time.

For each (horizon × metric × model), one PDF+PNG with:
  - x = target_date
  - ONE averaged line per Bundesland (16 states). For the four ROR-granular
    states the RORs are averaged together into a single state line; the other
    twelve are already state-level.
  - no error band — just the mean error per state over time, with alpha.
  - the four top-sequencing states (NRW, RP, BW, BY) use their thesis colours
    and a slightly heavier line; the rest use a qualitative palette.
  - pandemic phase shading behind, labels pinned to the top.
"""

from __future__ import annotations

import argparse
import logging
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import matplotlib.cm as mcm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualisations_and_calculations.common.states import (
    TOP_SEQ_STATE_BASE_COLOR,
    TOP_SEQ_STATE_IDS,
    TOP_SEQ_STATES,
)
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
    MODEL_DISPLAY,
    add_fine_date_grid,
    apply_metric_to_error,
    draw_phase_labels_top,
    draw_phase_spans,
    load_case_tidy,
    load_main_phases,
    order_models,
)

logger = logging.getLogger(__name__)

METRICS: tuple[str, ...] = ("mae", "mse", "male")

PROJECT_ROOT = Path(__file__).parent.parent.parent
VARIANT_DIR = PROJECT_ROOT / "data" / "output" / "variant_features_lagged"

# The four ROR-granular focus states get their thesis colours; everyone else
# is drawn from tab20 so all 16 lines stay distinguishable.
_FOCUS_STATE_IDS = TOP_SEQ_STATE_IDS  # {5, 7, 8, 9}


@lru_cache(maxsize=1)
def _state_names() -> dict[int, str]:
    df = pd.read_csv(VARIANT_DIR / "state_features.csv",
                     usecols=["region", "region_name"]).drop_duplicates()
    return {int(r): str(n) for r, n in zip(df["region"], df["region_name"])}


def _state_colours(state_ids: list[int]) -> dict[int, tuple]:
    """Focus states keep their thesis colour; the rest are neutral grey."""
    import matplotlib.colors as mcolors
    colours: dict[int, tuple] = {}
    others = [s for s in state_ids if s not in TOP_SEQ_STATE_BASE_COLOR]
    grey = mcm.get_cmap("Greys")
    n = max(len(others), 1)
    for sid in state_ids:
        if sid in TOP_SEQ_STATE_BASE_COLOR:
            colours[sid] = mcolors.to_rgba(TOP_SEQ_STATE_BASE_COLOR[sid])
        else:
            # spread the non-focus states across a mid grey ramp (0.35–0.6) so
            # they read as a muted background group without disappearing.
            i = others.index(sid)
            shade = 0.35 + 0.25 * (i / max(n - 1, 1))
            colours[sid] = grey(shade)
    return colours


def _state_id(region_type: str, region_code: int) -> int:
    """ROR code 805 -> parent state 8; state row keeps its own code."""
    return region_code // 100 if region_type == "ror" else int(region_code)


def _series_per_state(tidy: pd.DataFrame, metric: str) -> pd.DataFrame:
    """
    One mean value per (model_key, state_id, target_date), averaged over the
    state's regions, its folds, AND the 5 runs. No std (single line per state).
    """
    work = tidy.copy()
    work["__v"] = apply_metric_to_error(work, metric)
    work["state_id"] = [
        _state_id(rt, rc) for rt, rc in zip(work["region_type"].astype(str), work["region_code"])
    ]
    # Average across regions+folds within (model, state, run, date) first so a
    # state with many RORs isn't over-weighted by run-count, then mean across runs.
    per_run = (
        work.groupby(["model_key", "state_id", "run_idx", "target_date"], observed=True)["__v"]
            .mean()
            .reset_index(name="v")
    )
    return (
        per_run.groupby(["model_key", "state_id", "target_date"], observed=True)["v"]
               .mean()
               .reset_index(name="mean")
    )


def _target_per_state(tidy: pd.DataFrame) -> pd.DataFrame:
    """
    Ground-truth case incidence per (state_id, target_date), averaged over the
    state's regions. The `target` column is model-independent, so this is the
    actual newly_infected_7d_sum_norm the models are trying to predict.
    """
    work = tidy.copy()
    work["state_id"] = [
        _state_id(rt, rc) for rt, rc in zip(work["region_type"].astype(str), work["region_code"])
    ]
    return (
        work.groupby(["state_id", "target_date"], observed=True)["target"]
            .mean()
            .reset_index(name="cases")
    )


def compute_group_limits(
    tidy: pd.DataFrame, metric: str, *, logy: bool,
) -> tuple[tuple[float, float] | None, tuple[float, float]]:
    """
    Shared y-limits for one (horizon, metric) group so all five model plots in
    `per_region_curves/h{H}/{metric}/` use the same frame.

    Returns (error_ylim, cases_ylim). error_ylim is None when there is no data.
    """
    series = _series_per_state(tidy, metric)
    cases = _target_per_state(tidy)
    err_ylim: tuple[float, float] | None = None
    if not series.empty:
        mu = series["mean"].to_numpy(dtype=float)
        upper = float(mu.max())
        if logy:
            pos = mu[mu > 0]
            floor = float(pos.min()) * 0.5 if pos.size else 1e-3
            err_ylim = (floor, upper * 1.15)
        else:
            err_ylim = (0.0, upper * 1.05)
    # Cases panel is log-scaled, so the floor must be positive.
    c = cases["cases"].to_numpy(dtype=float) if not cases.empty else np.array([1.0])
    c_pos = c[c > 0]
    cases_floor = float(c_pos.min()) * 0.8 if c_pos.size else 1e-2
    cases_ylim = (cases_floor, float(c.max()) * 1.2 if c.size else 1.0)
    return err_ylim, cases_ylim


def plot_one(
    tidy: pd.DataFrame,
    horizon: int,
    metric: str,
    model_key: str,
    out_dir: Path,
    *,
    logy: bool,
    phases: list[dict],
    err_ylim: tuple[float, float] | None = None,
    cases_ylim: tuple[float, float] | None = None,
    fine_grid: bool = True,
) -> Path:
    apply_style()
    series = _series_per_state(tidy, metric)
    series = series[series["model_key"] == model_key]
    if series.empty:
        logger.warning("No rows for model %s metric %s", model_key, metric)
        return Path()

    cases = _target_per_state(tidy)  # ground truth, model-independent

    state_ids = sorted(series["state_id"].unique())
    colours = _state_colours(state_ids)
    names = _state_names()

    x_min = series["target_date"].min()
    x_max = series["target_date"].max()

    # Two panels sharing x: error (top) + per-state ground-truth cases (bottom).
    fig, (ax, ax_cases) = plt.subplots(
        2, 1, figsize=(14, 7), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0]},
    )

    draw_phase_spans(ax, phases, x_min=x_min, x_max=x_max, draw_labels=False)

    for sid in state_ids:
        grp = series[series["state_id"] == sid].sort_values("target_date")
        is_focus = sid in _FOCUS_STATE_IDS
        ax.plot(
            grp["target_date"], grp["mean"].to_numpy(dtype=float),
            color=colours[sid],
            linewidth=1.8 if is_focus else 1.1,
            alpha=0.9 if is_focus else 0.6,
            label=names.get(sid, f"State {sid}") + (" (ROR)" if is_focus else ""),
            zorder=4 if is_focus else 3,
        )

    if logy:
        ax.set_yscale("log")
    if err_ylim is not None:
        ax.set_ylim(*err_ylim)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric.upper()), fontsize=FONT.AXIS_LABEL)
    ax.tick_params(axis="x", labelbottom=False)
    ax.grid(True, linestyle="--", alpha=GRID_ALPHA)
    ax.set_title(
        f"Per-state {METRIC_LABELS.get(metric, metric.upper())} — "
        f"{MODEL_DISPLAY.get(model_key, model_key)} — h{horizon}"
        f"{' (log y)' if logy else ''}",
        fontsize=FONT.TITLE_MEDIUM, pad=10,
    )
    draw_phase_labels_top(ax, phases, x_min, x_max)

    # Bottom panel: per-state ground-truth case incidence, same colour scheme.
    draw_phase_spans(ax_cases, phases, x_min=x_min, x_max=x_max, draw_labels=False)
    for sid in state_ids:
        grp = cases[cases["state_id"] == sid].sort_values("target_date")
        is_focus = sid in _FOCUS_STATE_IDS
        ax_cases.plot(
            grp["target_date"], grp["cases"].to_numpy(dtype=float),
            color=colours[sid],
            linewidth=1.6 if is_focus else 1.0,
            alpha=0.9 if is_focus else 0.55,
            zorder=4 if is_focus else 3,
        )
    ax_cases.set_yscale("log")
    ax_cases.set_ylabel("Cases / 100k\n(7d sum, norm, log)", fontsize=FONT.AXIS_LABEL)
    ax_cases.set_xlabel("Target date", fontsize=FONT.AXIS_LABEL)
    ax_cases.grid(True, linestyle="--", alpha=GRID_ALPHA)
    ax_cases.set_xlim(x_min, x_max)
    if cases_ylim is not None:
        ax_cases.set_ylim(*cases_ylim)

    # Fine monthly vertical gridlines on both panels (shared x).
    add_fine_date_grid(ax, on=fine_grid)
    add_fine_date_grid(ax_cases, on=fine_grid)

    # Legend outside; focus states first.
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(range(len(labels)),
                   key=lambda i: (0 if "(ROR)" in labels[i] else 1, labels[i]))
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="upper left", bbox_to_anchor=(1.005, 1.0),
              fontsize=FONT.TICK_SMALL, framealpha=0.9, ncols=1)

    fig.tight_layout(rect=[0, 0, 0.82, 1.0])
    fig.subplots_adjust(hspace=0.08)
    out_dir = out_dir / f"h{horizon}" / metric
    save_figure(fig, out_dir, f"{model_key}.pdf")
    return out_dir / f"{model_key}.pdf"


def main(
    horizons: Iterable[int] = CASE_HORIZONS,
    metrics: Iterable[str] = METRICS,
    model_keys: Iterable[str] | None = None,
    logy_overrides: dict[str, bool] | None = None,
    fine_grid: bool = True,
    mode: str = DEFAULT_AGG_MODE,
    ensembles: bool = False,
) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    phases = load_main_phases()
    out_root = case_images_path(mode, ensembles) / "per_region_curves"
    out_paths: list[Path] = []

    for h in horizons:
        analysis = f"case_prediction_h{h}"
        tidy = load_case_tidy(analysis, mode, include_ensembles=ensembles)
        if tidy.empty:
            continue
        models = order_models(tidy["model_key"].unique())
        if model_keys is not None:
            models = [m for m in models if m in model_keys]
        # Per-state error curves span full waves, so log-scale MAE (and MSE)
        # by default; CLI --logy overrides.
        per_region_logy = {**METRIC_LOGY_DEFAULTS, "mae": True}
        for metric in metrics:
            logy = per_region_logy.get(metric, False)
            if logy_overrides and metric in logy_overrides:
                logy = logy_overrides[metric]
            # Shared limits across the 5 model plots in this (h, metric) folder.
            err_ylim, cases_ylim = compute_group_limits(tidy, metric, logy=logy)
            for model_key in models:
                out_paths.append(
                    plot_one(tidy, h, metric, model_key, out_root,
                             logy=logy, phases=phases,
                             err_ylim=err_ylim, cases_ylim=cases_ylim,
                             fine_grid=fine_grid)
                )
    return out_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--horizon", type=int, action="append")
    parser.add_argument("--metric", type=str, action="append")
    parser.add_argument("--model", type=str, action="append")
    parser.add_argument("--logy", action="append", default=[])
    parser.add_argument("--no_fine_grid", action="store_true",
                        help="Disable the fine monthly vertical gridlines.")
    parser.add_argument("--ensembles", action="store_true",
                        help="Add ensemble models (avg mode only) -> separate folder.")
    parser.add_argument("--mode", choices=AGG_MODES, default=DEFAULT_AGG_MODE,
                        help="Run-aggregation mode (default: best_val).")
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
        model_keys=args.model,
        logy_overrides=logy_overrides,
        fine_grid=not args.no_fine_grid,
        mode=args.mode,
        ensembles=args.ensembles and args.mode == "avg",
    )
