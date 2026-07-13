"""D5: variant link-prediction metrics over time.

Top panel    : one line per model of a classification metric at each target date
               (counts pooled over folds×regions per run, then mean ± std across
               runs), with pandemic-phase shading and top-aligned phase labels.
Bottom panel : weekly cases split into per-variant bands — a stacked area whose
               total height is the case curve while each band is that variant's
               share of cases that week. The 30 biggest variants (by sequences)
               get distinct colours; everything else is pooled into a grey
               "Other variants" layer, so a metric dip can be read against the
               wave height *and* the variant composition that drove it.

Produced for four scope combinations — {all variants, top-30 by edges} ×
{all edges, first-time edges} — laid out in subfolders:
    over_time/all_edges/{metric}/h{H}
    over_time/all_edges_top30/{metric}/h{H}
    over_time/first_time/{metric}/h{H}
    over_time/first_time_top30/{metric}/h{H}
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from visualisations_and_calculations.common.style import (
    COLORS, FONT, GRID_ALPHA, apply_style, categorical_map, save_figure,
)
import visualisations_and_calculations.dataset_analysis.variant_development_visualisation as vd

from ..config import VARIANT_HORIZONS, VARIANT_IMAGES_PATH
from .loader import load_variant_confusion
from .shared import (
    BASELINE,
    METRICS,
    MODEL_COLOURS,
    MODEL_DISPLAY,
    add_fine_date_grid,
    draw_phase_labels_top,
    draw_phase_spans,
    load_main_phases,
    load_weekly_cases,
    metric_from_counts,
    order_models,
)

logger = logging.getLogger(__name__)

CORE_METRICS: tuple[str, ...] = ("accuracy", "precision", "recall", "f1", "mcc")

# Enlarged fonts for the over-time plots (axis labels / ticks / legend).
OT_AXIS = FONT.AXIS_LABEL + 5
OT_TICK = FONT.TICK_NORMAL + 4
OT_LEG = FONT.LEGEND + 4

# (variant prefix, edge prefix, output subfolder, scope label for the title).
SCOPE_VIEWS: list[tuple[str, str, str, str]] = [
    ("", "", "all_edges", "all edges, all variants"),
    ("top30_", "", "all_edges_top30", "all edges, top 30 variants (by edges)"),
    ("", "ft_", "first_time", "first-time edges, all variants"),
    ("top30_", "ft_", "first_time_top30", "first-time edges, top 30 variants (by edges)"),
]


# Bottom-panel variant composition: colour the N biggest variants, pool the rest.
VAR_TOP_N = 30
OTHER_LABEL = "Other variants"


def _variant_colours(variants: list[str]) -> dict[str, tuple]:
    """One palette colour per variant; the "Other" aggregate stays neutral grey."""
    colours = categorical_map(variants)
    colours[OTHER_LABEL] = COLORS.OTHER_GRAY
    return colours


def build_variant_cases(cases_df: pd.DataFrame, top_n: int = VAR_TOP_N
                        ) -> tuple[pd.DataFrame, list[str], dict[str, tuple]]:
    """date-indexed estimated cases per variant for the stacked bottom panel.

    Per-week national sequencing proportions are multiplied by weekly cases, so
    the stack total equals the case curve while each band is that variant's share
    of cases that week. Columns are the *top_n* variants (descending) followed by
    a pooled grey "Other variants" layer.
    """
    vdf = vd.load_country_data()
    variants = vd.get_top_variants(vdf, top_n)
    pivot = vd.build_pivot(vdf, variants)
    weekly_total = (vdf.groupby("date")["count"].sum()
                       .reindex(pivot.index, fill_value=0))
    other = (weekly_total - pivot.sum(axis=1)).clip(lower=0)
    pivot = pivot.assign(**{OTHER_LABEL: other})
    prop = vd.normalize_pivot_per_week(pivot)            # row-normalised to 1
    cases = cases_df.set_index("date")["cases"]
    prop = prop.reindex(cases.index).fillna(0.0)         # align to case weeks
    est = prop.multiply(cases, axis=0)                   # share -> estimated cases
    return est, variants, _variant_colours(variants)


def _per_run_per_date(df: pd.DataFrame, metric: str, prefix: str) -> pd.DataFrame:
    """(model_key, run_idx, target_date) → metric from pooled prefixed counts."""
    cols = [f"{prefix}{c}" for c in ("tp", "fp", "tn", "fn")]
    grp = (df.groupby(["model_key", "run_idx", "target_date"], observed=True)[cols]
             .sum().reset_index())
    grp[metric] = metric_from_counts(metric, grp[cols[0]], grp[cols[1]],
                                     grp[cols[2]], grp[cols[3]])
    return grp


def _model_series(per_run: pd.DataFrame, metric: str) -> dict[str, pd.DataFrame]:
    """Per model: target_date → mean/std of the metric across runs."""
    out: dict[str, pd.DataFrame] = {}
    for model_key, grp in per_run.groupby("model_key", observed=True):
        wide = (grp.groupby("target_date")[metric]
                   .agg(["mean", "std"]).reset_index().sort_values("target_date"))
        wide["std"] = wide["std"].fillna(0.0)
        out[str(model_key)] = wide
    return out


def _autoscale(series: dict[str, pd.DataFrame], cfg) -> tuple[float, float]:
    """y-limits from the data (mean±std) padded, clamped to the metric range.

    First-time recalls live near 0 while overall accuracy sits near 1, so a fixed
    [0, 1] frame would flatten one or the other — autoscale per plot instead.
    """
    los, his = [], []
    for wide in series.values():
        mu = wide["mean"].to_numpy(dtype=float)
        sd = wide["std"].to_numpy(dtype=float)
        finite = np.isfinite(mu)
        if finite.any():
            los.append(float(np.nanmin((mu - sd)[finite])))
            his.append(float(np.nanmax((mu + sd)[finite])))
    if not los:
        return cfg.vmin, cfg.vmax
    lo, hi = min(los), max(his)
    pad = max((hi - lo) * 0.08, 1e-3)
    lo, hi = lo - pad, hi + pad
    return max(lo, cfg.vmin), min(hi, cfg.vmax)


def plot_one(df: pd.DataFrame, horizon: int, metric_key: str, prefix: str,
             out_dir: Path, *, cases_df: pd.DataFrame, var_cases: pd.DataFrame,
             var_colours: dict[str, tuple], phases: list[dict],
             scope_label: str) -> Path:
    apply_style()
    cfg = METRICS[metric_key]
    base_metric = cfg.key                       # accuracy/precision/... (no scope)
    series = _model_series(_per_run_per_date(df, base_metric, prefix), base_metric)
    models = order_models(series.keys())
    if cfg.scope == "ft_":          # "Last" can't predict first-time edges — drop it
        models = [m for m in models if m != BASELINE]
    series = {m: series[m] for m in models}
    if not models:
        return out_dir / f"h{horizon}.pdf"

    all_dates = pd.concat([series[m]["target_date"] for m in models])
    x_min, x_max = all_dates.min(), all_dates.max()

    fig, (ax_main, ax_bot) = plt.subplots(
        2, 1, figsize=(14, 9), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 2.0]})

    draw_phase_spans(ax_main, phases, x_min=x_min, x_max=x_max, draw_labels=False)
    if cfg.diverging:
        ax_main.axhline(0.0, color=COLORS.LIGHT_GRAY, linewidth=0.8, linestyle="--", zorder=1)

    for model_key in models:
        wide = series[model_key]
        colour = MODEL_COLOURS.get(model_key, COLORS.MID_GRAY)
        x = wide["target_date"]
        mu = wide["mean"].to_numpy(dtype=float)
        sd = wide["std"].to_numpy(dtype=float)
        ax_main.fill_between(x, mu - sd, mu + sd, color=colour, alpha=0.16, linewidth=0)
        ax_main.plot(x, mu, color=colour, linewidth=1.4,
                     label=MODEL_DISPLAY.get(model_key, model_key))

    ax_main.set_ylabel(cfg.label, fontsize=OT_AXIS)
    ax_main.tick_params(axis="x", labelbottom=False)
    ax_main.tick_params(axis="y", labelsize=OT_TICK)
    ax_main.grid(True, linestyle="--", alpha=GRID_ALPHA)
    ax_main.set_xlim(x_min, x_max)
    ax_main.set_ylim(*_autoscale(series, cfg))
    draw_phase_labels_top(ax_main, phases, x_min, x_max)
    # Legend placed below the figure (see fig.legend after layout).

    # Bottom: weekly cases split into per-variant bands (top-30 coloured, rest grey).
    draw_phase_spans(ax_bot, phases, x_min=x_min, x_max=x_max, draw_labels=False)
    pad = pd.Timedelta(days=7)
    est = var_cases[(var_cases.index >= x_min - pad) & (var_cases.index <= x_max + pad)]
    cols = list(est.columns)                 # top-30 (desc) then "Other variants"
    ax_bot.stackplot(est.index, [est[c].to_numpy() for c in cols],
                     colors=[var_colours[c] for c in cols], labels=cols,
                     alpha=0.85, linewidth=0)
    ax_bot.set_xlim(x_min, x_max)
    ax_bot.set_ylim(bottom=0)
    ax_bot.set_ylabel("Cases / week", fontsize=OT_AXIS)
    ax_bot.tick_params(axis="both", labelsize=OT_TICK)
    ax_bot.grid(True, linestyle="--", alpha=GRID_ALPHA)

    add_fine_date_grid(ax_main)
    add_fine_date_grid(ax_bot)

    # Both legends sit below the plots: the model row first, then the variant
    # composition band (many columns) beneath it.
    handles, labels = ax_main.get_legend_handles_labels()
    fig.tight_layout(rect=[0, 0.20, 1.0, 1.0])
    fig.subplots_adjust(hspace=0.08)
    leg = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.135),
                     ncol=max(1, len(labels)), fontsize=OT_LEG, framealpha=0.9)
    leg.set_zorder(7)

    var_handles = [Patch(facecolor=var_colours[c], alpha=0.85) for c in cols]
    # Bare lineage names (no WHO label suffix like "(Alpha)"/"(Omicron)").
    var_labels = list(cols)
    fig.legend(var_handles, var_labels, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=8, fontsize=OT_LEG - 4, framealpha=0.9,
               title="Variant composition (share of cases)")
    save_figure(fig, out_dir, f"h{horizon}.pdf")
    return out_dir / f"h{horizon}.pdf"


def main(horizons: Iterable[int] = VARIANT_HORIZONS,
         metrics: Iterable[str] = CORE_METRICS) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = load_variant_confusion()
    if df.empty:
        logger.warning("No variant confusion data; skipping D5.")
        return []
    cases_df = load_weekly_cases()
    var_cases, _variants, var_colours = build_variant_cases(cases_df)
    phases = load_main_phases()
    root = VARIANT_IMAGES_PATH / "over_time"

    paths: list[Path] = []
    for h in horizons:
        hdf = df[df["horizon"] == h]
        if hdf.empty:
            logger.warning("No variant data for horizon h%s, skipping", h)
            continue
        for var_prefix, edge_prefix, folder, scope_label in SCOPE_VIEWS:
            prefix = f"{var_prefix}{edge_prefix}"
            for metric in metrics:
                metric_key = f"{edge_prefix}{metric}"   # METRICS dict key
                out_dir = root / folder / metric
                paths.append(plot_one(hdf, h, metric_key, prefix, out_dir,
                                      cases_df=cases_df, var_cases=var_cases,
                                      var_colours=var_colours,
                                      phases=phases, scope_label=scope_label))
    logger.info("Done: %d metric-over-time plots", len(paths))
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--horizon", type=int, action="append",
                        help="Limit to specific horizons (repeatable).")
    parser.add_argument("--metric", type=str, action="append",
                        help="Limit to specific metrics (repeatable).")
    args = parser.parse_args()
    main(horizons=args.horizon if args.horizon else VARIANT_HORIZONS,
         metrics=args.metric if args.metric else CORE_METRICS)
