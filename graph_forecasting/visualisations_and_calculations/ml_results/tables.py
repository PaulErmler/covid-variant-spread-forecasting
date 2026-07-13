"""
Overall errors table by model × horizon.

Reads tidy predictions for `case_prediction_h{0..3}`, computes mean ± std of
each metric across runs (folds first averaged, then std across runs),
and writes a Markdown + CSV table to
``thesis/<doc-id>/images/ml_results/case_prediction/tables/``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import CASE_HORIZONS, case_images_path
from .shared import (
    AGG_MODES,
    DEFAULT_AGG_MODE,
    MODEL_DISPLAY,
    MODEL_KEYS,
    apply_metric_to_error,
    load_case_tidy,
    load_main_phases,
    order_models,
)

logger = logging.getLogger(__name__)

# Error metrics computed per-row via apply_metric_to_error.
METRICS: tuple[str, ...] = ("mae", "mse", "male")
# Full column set for the tables: error metrics + directional accuracy (MDA).
TABLE_METRICS: tuple[str, ...] = METRICS + ("mda",)

BASELINE = "persistence"


def _assign_phase(tidy: pd.DataFrame, phases: list[dict]) -> pd.Series:
    """
    Map each row's target_date to a phase label ("Phase N") or "—" if it
    falls outside every defined phase window.
    """
    td = pd.to_datetime(tidy["target_date"])
    out = pd.Series("—", index=tidy.index, dtype=object)
    for p in phases:
        mask = (td >= p["start"]) & (td < p["end"])
        out.loc[mask] = f"Phase {p['phase']}"
    return out


def _per_run_means(tidy: pd.DataFrame, metric: str,
                   extra_group: list[str] | None = None) -> pd.DataFrame:
    """
    Reduce a tidy frame to one row per (model_key[, *extra_group], run_idx)
    with the metric averaged across every (fold, region) prediction.
    """
    work = tidy.copy()
    work["__v"] = apply_metric_to_error(work, metric)
    group = ["model_key"] + (extra_group or []) + ["run_idx"]
    return (
        work.groupby(group, observed=True)["__v"]
            .mean()
            .reset_index(name=metric)
    )


def _mda_per_run(tidy: pd.DataFrame,
                 extra_group: list[str] | None = None) -> pd.DataFrame:
    """
    Mean Directional Accuracy (%) per (model_key[, *extra_group], run_idx).

    The persistence baseline's prediction is the last observed value, i.e. the
    "no change" anchor. A point is correct when the model predicts the right
    direction of change from that anchor to the actual future value:
        actual_dir = sign(target - anchor),  pred_dir = sign(pred - anchor).
    Baseline rows are the anchor source, so MDA is only defined for the other
    models (the baseline itself is excluded).
    """
    base = (tidy[tidy["model_key"] == BASELINE]
            [["fold_idx", "region_idx", "target_date", "prediction"]]
            .drop_duplicates(["fold_idx", "region_idx", "target_date"])
            .rename(columns={"prediction": "__anchor"}))
    cols = ["model_key", *(extra_group or []), "run_idx", "mda"]
    if base.empty:
        return pd.DataFrame(columns=cols)
    mod = tidy[tidy["model_key"] != BASELINE].merge(
        base, on=["fold_idx", "region_idx", "target_date"], how="inner")
    if mod.empty:
        return pd.DataFrame(columns=cols)
    actual_dir = np.sign(mod["target"].to_numpy() - mod["__anchor"].to_numpy())
    pred_dir = np.sign(mod["prediction"].to_numpy() - mod["__anchor"].to_numpy())
    mod["__hit"] = (pred_dir == actual_dir).astype(float)
    group = ["model_key"] + (extra_group or []) + ["run_idx"]
    return (mod.groupby(group, observed=True)["__hit"]
            .mean().mul(100.0).reset_index(name="mda"))


def build_table(horizons: Iterable[int] = CASE_HORIZONS,
                mode: str = DEFAULT_AGG_MODE,
                ensembles: bool = False) -> pd.DataFrame:
    """
    Long-form overall summary: one row per (model_key, horizon, metric) with
    mean, std and n_runs across runs (folds averaged inside each run).
    """
    rows: list[dict] = []
    for h in horizons:
        analysis = f"case_prediction_h{h}"
        tidy = load_case_tidy(analysis, mode, include_ensembles=ensembles)
        if tidy.empty:
            logger.warning("No data for %s", analysis)
            continue
        per_metric = {m: _per_run_means(tidy, m) for m in METRICS}
        per_metric["mda"] = _mda_per_run(tidy)
        for metric in TABLE_METRICS:
            per_run = per_metric[metric]
            if per_run.empty:
                continue
            grouped = per_run.groupby("model_key", observed=True)[metric]
            for model_key in order_models(per_run["model_key"].unique()):
                vals = grouped.get_group(model_key)
                rows.append({
                    "model_key": model_key,
                    "horizon": h,
                    "metric": metric,
                    "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    "n_runs": int(len(vals)),
                })
    return pd.DataFrame(rows)


def build_phase_table(horizons: Iterable[int] = CASE_HORIZONS,
                      mode: str = DEFAULT_AGG_MODE,
                      ensembles: bool = False) -> pd.DataFrame:
    """
    Long-form per-phase summary: one row per (model_key, horizon, phase,
    metric). Each row's value is averaged across (fold, region, date) inside a
    run, then mean ± std across runs. `target_date` is mapped to a pandemic
    phase via the same phases.csv the over-time plots use.
    """
    phases = load_main_phases()
    rows: list[dict] = []
    for h in horizons:
        analysis = f"case_prediction_h{h}"
        tidy = load_case_tidy(analysis, mode, include_ensembles=ensembles)
        if tidy.empty:
            continue
        tidy = tidy.copy()
        tidy["phase"] = _assign_phase(tidy, phases)
        per_metric = {m: _per_run_means(tidy, m, extra_group=["phase"]) for m in METRICS}
        per_metric["mda"] = _mda_per_run(tidy, extra_group=["phase"])
        for metric in TABLE_METRICS:
            per_run = per_metric[metric]
            if per_run.empty:
                continue
            grouped = per_run.groupby(["model_key", "phase"], observed=True)[metric]
            for (model_key, phase), vals in grouped:
                rows.append({
                    "model_key": model_key,
                    "horizon": h,
                    "phase": phase,
                    "metric": metric,
                    "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                    "n_runs": int(len(vals)),
                })
    return pd.DataFrame(rows)


def _fmt_metric(metric: str, mean: float, std: float, show_std: bool = True) -> str:
    """Format a cell. MDA is a percentage (higher better); the others are error
    magnitudes. `show_std` appends '± std' (dropped for single-value best_val)."""
    if not np.isfinite(mean):
        return "—"
    if metric == "mda":
        return f"{mean:.1f}%" + (f" ± {std:.1f}" if show_std else "")
    if abs(mean) >= 100:
        return f"{mean:.1f}" + (f" ± {std:.1f}" if show_std else "")
    if abs(mean) >= 1:
        return f"{mean:.3f}" + (f" ± {std:.3f}" if show_std else "")
    return f"{mean:.4f}" + (f" ± {std:.4f}" if show_std else "")


def _spread_note(show_std: bool) -> str:
    """One-line description of how each cell value was aggregated across runs."""
    if show_std:
        return ("Mean ± std across 5 runs (folds averaged inside each run); "
                "persistence has 1 run so its std is 0.")
    return ("Best-validation run per fold (lowest val loss); a single value per "
            "cell, so no across-run spread is shown.")


def render_markdown(long_df: pd.DataFrame, out_path: Path,
                    show_std: bool = True) -> None:
    """
    Pivot long → wide with vertical horizon sections separated by a header row.
    Columns: metric. Rows: model. Sections: horizon h0 → h3 stacked.
    """
    lines: list[str] = []
    lines.append("# Case prediction — overall errors")
    lines.append("")
    lines.append(_spread_note(show_std))
    lines.append("MDA = mean directional accuracy (%) vs the persistence anchor (higher is better).")
    lines.append("")

    for h in sorted(long_df["horizon"].unique()):
        section = long_df[long_df["horizon"] == h]
        if section.empty:
            continue
        lines.append(f"## Horizon h{h}  ({h+1} week{'s' if h > 0 else ''} ahead)")
        lines.append("")
        header = ["model"] + [m.upper() for m in TABLE_METRICS]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] * len(header)) + "|")
        for model in MODEL_KEYS:
            row = section[section["model_key"] == model]
            if row.empty:
                continue
            cells = [MODEL_DISPLAY.get(model, model)]
            for metric in TABLE_METRICS:
                r = row[row["metric"] == metric]
                if r.empty:
                    cells.append("—")
                else:
                    cells.append(_fmt_metric(metric, float(r["mean"].iloc[0]),
                                             float(r["std"].iloc[0]), show_std))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    logger.info("Wrote %s", out_path)


def render_csv(long_df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(out_path, index=False)
    logger.info("Wrote %s", out_path)


def _phase_sort_key(phase: str) -> tuple:
    """Order 'Phase 3','Phase 4',… numerically; '—' last."""
    if phase == "—":
        return (1, 0.0)
    try:
        return (0, float(phase.replace("Phase", "").strip()))
    except ValueError:
        return (0, 0.0)


def render_phase_markdown(long_df: pd.DataFrame, out_path: Path,
                          show_std: bool = True) -> None:
    """
    Per-phase table: for each horizon, a sub-table with rows = phase × model
    and columns = metric. Lets the reader see whether models beat the
    baseline in specific pandemic phases (e.g. Omicron) even when they lose
    overall.
    """
    lines: list[str] = []
    lines.append("# Case prediction — errors by pandemic phase")
    lines.append("")
    lines.append(_spread_note(show_std))
    lines.append("Aggregated over folds, regions and dates within each phase. "
                 "MDA = mean directional accuracy (%) vs the persistence anchor.")
    lines.append("Phases follow `data/input/covid_phases/phases.csv`. "
                 "`—` = dates outside any defined main phase.")
    lines.append("")

    for h in sorted(long_df["horizon"].unique()):
        section = long_df[long_df["horizon"] == h]
        if section.empty:
            continue
        lines.append(f"## Horizon h{h}  ({h+1} week{'s' if h > 0 else ''} ahead)")
        lines.append("")
        phases_present = sorted(section["phase"].unique(), key=_phase_sort_key)
        for phase in phases_present:
            pslice = section[section["phase"] == phase]
            lines.append(f"### {phase}")
            lines.append("")
            header = ["model"] + [m.upper() for m in TABLE_METRICS]
            lines.append("| " + " | ".join(header) + " |")
            lines.append("|" + "|".join(["---"] * len(header)) + "|")
            for model in MODEL_KEYS:
                row = pslice[pslice["model_key"] == model]
                if row.empty:
                    continue
                cells = [MODEL_DISPLAY.get(model, model)]
                for metric in TABLE_METRICS:
                    r = row[row["metric"] == metric]
                    cells.append(_fmt_metric(metric, float(r["mean"].iloc[0]),
                                             float(r["std"].iloc[0]), show_std)
                                 if not r.empty else "—")
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    logger.info("Wrote %s", out_path)


def main(mode: str = DEFAULT_AGG_MODE, ensembles: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out_dir = case_images_path(mode, ensembles) / "tables"
    # best_val keeps one run per fold, so there is no meaningful across-run std.
    show_std = mode == "avg"

    long_df = build_table(mode=mode, ensembles=ensembles)
    if long_df.empty:
        logger.error("No data — nothing to write.")
        return
    render_markdown(long_df, out_dir / "overall_by_model_horizon.md", show_std)
    render_csv(long_df, out_dir / "overall_by_model_horizon.csv")

    phase_df = build_phase_table(mode=mode, ensembles=ensembles)
    if not phase_df.empty:
        render_phase_markdown(phase_df, out_dir / "by_phase_model_horizon.md", show_std)
        render_csv(phase_df, out_dir / "by_phase_model_horizon.csv")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=AGG_MODES, default=DEFAULT_AGG_MODE,
                        help="Run-aggregation mode (default: best_val).")
    parser.add_argument("--ensembles", action="store_true",
                        help="Add ensemble models (avg mode only) -> separate folder.")
    _a = parser.parse_args()
    main(mode=_a.mode, ensembles=_a.ensembles and _a.mode == "avg")
