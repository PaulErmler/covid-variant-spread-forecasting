"""New-edge metric vs current spread scatter, per horizon.

Each dot is one (variant, timepoint): x = number of regions the variant is
already present in at prediction time, y = the new-edge MCC (or F1) for that
variant's first-time edges (cells where the variant is currently absent). Only
(variant, timepoint) pairs that actually gain >=1 new edge are plotted, since the
metric is otherwise undefined. Counts are pooled across runs. Dots are coloured
by pandemic phase. One figure per horizon per metric.

Output: <variant_images>/new_edge_scatter/{metric}/{model}_h{H}.{pdf,png}
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualisations_and_calculations.common.style import COLORS, FONT, GRID_ALPHA, PALETTE, apply_style, save_figure

from ..config import VARIANT_HORIZONS, VARIANT_IMAGES_PATH
from ..tables import _phase_sort_key
from .loader import iter_fold_predictions
from .shared import (
    GNN_MODELS,
    MODEL_DISPLAY,
    load_main_phases,
    metric_from_counts,
    run_indices,
)
from .snapshot_maps import _phase_of

logger = logging.getLogger(__name__)

METRICS = {"mcc": "New-edge MCC", "f1": "New-edge F1"}


def _collect(model: str, horizon: int) -> pd.DataFrame:
    """One row per (variant, timepoint): current spread + pooled new-edge counts."""
    counts: dict = defaultdict(lambda: [0, 0, 0, 0])    # key -> [tp, fp, tn, fn]
    xcur: dict = {}
    tdate: dict = {}
    for run in run_indices(model, horizon):
        for it in iter_fold_predictions(model_key=model, horizon=horizon, run_idx=run):
            pl, tg, cur = it["pred_label"], it["target"], it["current_exists"]
            vids = it["variant_ids"]
            for j, v in enumerate(vids):
                ft = ~cur[:, j]                          # first-time cells (absent now)
                t, p = tg[:, j], pl[:, j]
                if int((t & ft).sum()) < 1:              # needs >=1 genuinely new edge
                    continue
                key = (it["source_date"], v)
                a = counts[key]
                a[0] += int((p & t & ft).sum())
                a[1] += int((p & ~t & ft).sum())
                a[2] += int((~p & ~t & ft).sum())
                a[3] += int((~p & t & ft).sum())
                xcur[key] = int(cur[:, j].sum())
                tdate[key] = it["target_date"]
    rows = []
    for key, (tp, fp, tn, fn) in counts.items():
        rows.append({
            "x": xcur[key],
            "mcc": float(metric_from_counts("mcc", tp, fp, tn, fn)),
            "f1": float(metric_from_counts("f1", tp, fp, tn, fn)),
            "variant": key[1],
            "target_date": tdate[key],
        })
    return pd.DataFrame(rows)


def _plot(df: pd.DataFrame, metric: str, model: str, horizon: int,
          phases: list[dict], out_dir: Path) -> Path | None:
    apply_style()
    data = df[np.isfinite(df[metric])].copy()
    if data.empty:
        return None
    data["phase"] = [(_phase_of(d, phases) or "—") for d in data["target_date"]]
    present = sorted(data["phase"].unique(), key=_phase_sort_key)

    fig, ax = plt.subplots(figsize=(9, 6))
    for i, ph in enumerate(present):
        sub = data[data["phase"] == ph]
        ax.scatter(sub["x"], sub[metric], s=20, alpha=0.6, linewidths=0,
                   color=COLORS.LIGHT_GRAY if ph == "—" else PALETTE[i % len(PALETTE)], label=ph)
    if metric == "mcc":
        ax.axhline(0.0, color=COLORS.MID_GRAY, linewidth=0.8, linestyle="--")
    ax.set_xlabel("Edges present at prediction time (regions the variant is in)",
                  fontsize=FONT.AXIS_LABEL)
    ax.set_ylabel(METRICS[metric], fontsize=FONT.AXIS_LABEL)
    ax.set_xlim(left=-0.5)
    ax.grid(True, linestyle="--", alpha=GRID_ALPHA)
    ax.legend(fontsize=FONT.LEGEND, title="Phase", framealpha=0.9)
    ax.set_title(f"{MODEL_DISPLAY.get(model, model)} — {METRICS[metric]} vs current "
                 f"spread — h{horizon} ({horizon + 1}wk ahead)  "
                 f"[{len(data)} variant-timepoints]",
                 fontsize=FONT.TITLE_SMALL, pad=10)
    save_figure(fig, out_dir, f"{model}_h{horizon}.pdf")
    return out_dir / f"{model}_h{horizon}.pdf"


def main(horizons=VARIANT_HORIZONS, models: list[str] | None = None) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    phases = load_main_phases()
    paths: list[Path] = []
    for model in (models or list(GNN_MODELS)):
        for h in horizons:
            df = _collect(model, h)
            if df.empty:
                continue
            for metric in METRICS:
                p = _plot(df, metric, model, h, phases, VARIANT_IMAGES_PATH / "new_edge_scatter" / metric)
                if p:
                    paths.append(p)
            logger.info("%s h%d: %d variant-timepoints", model, h, len(df))
    logger.info("Done: %d scatter plots", len(paths))
    return paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--horizon", type=int, action="append")
    parser.add_argument("--model", action="append")
    args = parser.parse_args()
    main(horizons=args.horizon if args.horizon else VARIANT_HORIZONS, models=args.model)
