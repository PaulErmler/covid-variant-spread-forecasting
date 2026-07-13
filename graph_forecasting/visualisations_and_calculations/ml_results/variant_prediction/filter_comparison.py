"""D9: filter vs no-filter comparison tables for variant link prediction.

Cross-experiment comparison: for every metric, one table laid out like the
per-phase summary (rows grouped by horizon h0..h3, columns P4..P7 plus an
`Overall` column). Within each horizon the rows are split into two scenario
blocks — all filtered models first, then all unfiltered models — so the effect
of the all-features **filter** vs **no_filter** studies is readable side by
side. The best value per column is bolded separately within each scenario.

Inputs are the already-written per-experiment summary CSVs (D3,
``summary_tables``): ``variant_summary_by_phase_h{h}.csv`` (per-phase columns)
and ``variant_summary_overall_h{h}.csv`` (the pooled `Overall` column). Both
experiments must have had their summary tables generated first.

One table is produced per metric and per variant scope. Scopes land in their own
subfolders (``all``, ``top3``, ``top15``, ``top30``); "top X" = the X largest
variants by sequence count within each phase (the within-phase scopes of D3).
The persistence baseline (`Last`) has no first-time-edge predictions, so it is
omitted from the first-time (`ft-`) metric tables.

Outputs (into the *filter* study's tables dir, the canonical home for the
comparison) under:
    <filter_images>/variant_prediction/tables/filter_comparison/<scope>/
each table as .pdf + .png + .csv.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from visualisations_and_calculations.common.style import COLORS, FONT, apply_style, save_figure

from ..config import IMAGES_BASE_PATH, VARIANT_HORIZONS

logger = logging.getLogger(__name__)

# The two all-features studies compared here (analysis dir under the images base).
EXPERIMENTS: dict[str, str] = {
    "no filter": "ml_results_maps_variant_prediction_all_features_no_filter",
    "filter": "ml_results_maps_variant_prediction_all_features",
}
# The comparison is written into this study's tables dir (it spans both, but the
# filtered all-features study is the thesis's headline variant experiment).
CANONICAL = "filter"

# Row order within each horizon block: all filtered models first, then all
# unfiltered models. Bold is computed separately within each scenario.
CONDITION_ORDER = ["filter", "no filter"]

MODELS = ["Last", "VariantGNN", "VariantGNN-LSTM"]

# CSV scope label (suffix after "model · ") -> (subfolder, human title).
SCOPES: list[tuple[str, str, str]] = [
    ("all", "all", "all variants"),
    ("top 3 (within phase)", "top3", "top 3 within-phase variants"),
    ("top 15 (within phase)", "top15", "top 15 within-phase variants"),
    ("top 30 (within phase)", "top30", "top 30 within-phase variants"),
]

# Metric column key (as written by D3's markdown labels) -> display title.
METRICS: list[tuple[str, str]] = [
    ("Acc", "Accuracy"), ("Prec", "Precision"), ("Rec", "Recall"),
    ("F1", "F1"), ("MCC", "MCC"),
    ("w-Acc", "Weighted Accuracy"), ("w-Prec", "Weighted Precision"),
    ("w-Rec", "Weighted Recall"), ("w-F1", "Weighted F1"), ("w-MCC", "Weighted MCC"),
    # First-time-edge metrics (Last baseline has none -> excluded from these).
    ("ft-Acc", "First-time Accuracy"), ("ft-Prec", "First-time Precision"),
    ("ft-Rec", "First-time Recall"), ("ft-F1", "First-time F1"), ("ft-MCC", "First-time MCC"),
    ("w-ft-Acc", "Weighted First-time Accuracy"), ("w-ft-Prec", "Weighted First-time Precision"),
    ("w-ft-Rec", "Weighted First-time Recall"), ("w-ft-F1", "Weighted First-time F1"),
    ("w-ft-MCC", "Weighted First-time MCC"),
]


def _summary_dir(analysis: str) -> Path:
    return (IMAGES_BASE_PATH / analysis / "variant_prediction"
            / "tables" / "summary")


def _split_model_scope(model_scope: str) -> tuple[str, str]:
    model, _, scope = model_scope.partition(" · ")
    return model, scope


def _load_by_phase(analysis: str, horizons) -> dict:
    """{h: {(model, scope, phase): {col: raw_str}}} for one experiment."""
    out: dict = {}
    for h in horizons:
        rows: dict = {}
        path = _summary_dir(analysis) / f"variant_summary_by_phase_h{h}.csv"
        with open(path) as f:
            for r in csv.DictReader(f):
                model, scope = _split_model_scope(r["model · scope"])
                rows[(model, scope, r["phase"])] = r
        out[h] = rows
    return out


def _load_overall(analysis: str, horizons) -> dict:
    """{h: {(model, scope): {col: raw_str}}} for one experiment."""
    out: dict = {}
    for h in horizons:
        rows: dict = {}
        path = _summary_dir(analysis) / f"variant_summary_overall_h{h}.csv"
        with open(path) as f:
            for r in csv.DictReader(f):
                model, scope = _split_model_scope(r["model · scope"])
                rows[(model, scope)] = r
        out[h] = rows
    return out


def _phases(by_phase: dict[str, dict]) -> list[str]:
    """Ordered pandemic phases present across both experiments' by-phase data."""
    seen = set()
    for exp in by_phase.values():
        for rows in exp.values():
            for (_m, _s, phase) in rows:
                seen.add(phase)

    def _key(p: str) -> tuple[int, str]:
        tail = p.rsplit(" ", 1)[-1]
        return (int(tail), p) if tail.isdigit() else (10**6, p)

    return sorted(seen, key=_key)


def _mean_of(cell: str) -> float | None:
    """'0.391 (0.017)' -> 0.391 ; '' / None -> None."""
    if not cell:
        return None
    try:
        return float(cell.split()[0])
    except ValueError:
        return None


def _short_phase(phase: str) -> str:
    tail = phase.rsplit(" ", 1)[-1]
    return f"P{tail}" if tail.isdigit() else phase


def _build_rows(col, scope_label, models, horizons, phases,
                by_phase, overall) -> list[dict]:
    """Assemble the display rows for a metric.

    Rows are grouped per horizon into two scenario blocks — all filtered models
    first, then all unfiltered models. The best (highest) value per column is
    bolded separately within each scenario.
    """
    col_keys = list(phases) + ["__overall__"]

    def _raw(cond, h, model, key) -> str:
        if key == "__overall__":
            return overall[cond][h].get((model, scope_label), {}).get(col, "")
        return by_phase[cond][h].get((model, scope_label, key), {}).get(col, "")

    rows: list[dict] = []
    for h in horizons:
        # Best per column, computed independently within each filter scenario.
        best: dict[tuple[str, str], float | None] = {}
        for cond in CONDITION_ORDER:
            for key in col_keys:
                vals = [_mean_of(_raw(cond, h, m, key)) for m in models]
                vals = [v for v in vals if v is not None]
                best[(cond, key)] = max(vals) if vals else None

        horizon_start = True
        for cond in CONDITION_ORDER:
            group_start = True
            for model in models:
                cells, bolds = [], []
                for key in col_keys:
                    raw = _raw(cond, h, model, key)
                    m = _mean_of(raw)
                    cells.append(raw if raw else "—")
                    b = best[(cond, key)]
                    bolds.append(m is not None and b is not None and abs(m - b) < 1e-9)
                rows.append({
                    "h": f"h = {h}" if horizon_start else "",
                    "model": model,
                    "cond": cond,
                    "cells": cells,
                    "bolds": bolds,
                    "block_start": horizon_start,             # heavy rule + h label
                    "group_start": group_start and not horizon_start,  # scenario split
                })
                horizon_start = False
                group_start = False
    return rows


def _render(col, title, scope_title, rows, phases, out_dir, stem) -> Path:
    apply_style()
    phase_hdr = [_short_phase(p) for p in phases]
    headers = ["Horizon", "Model", "Filter"] + phase_hdr + ["Overall"]
    ncols, nrows = len(headers), len(rows) + 1

    fig, ax = plt.subplots(figsize=(12.5, 0.42 * nrows + 0.9))
    ax.axis("off")
    ax.set_title(f"{title}  ({scope_title}, metric {col})", fontsize=FONT.TITLE_SMALL,
                 fontweight="bold", loc="left", pad=14, color=COLORS.DARK)

    # left x of each column (axes frac); Overall sits apart after the phases.
    n_phase = len(phase_hdr)
    label_x = [0.0, 0.075, 0.25]
    span = (0.84 - 0.34)
    data_x = [0.34 + span * (i + 0.5) / (n_phase + 1) for i in range(n_phase)]
    overall_x = [0.925]
    col_x = label_x + data_x + overall_x
    aligns = ["left", "left", "left"] + ["center"] * (n_phase + 1)

    top, row_h = 1.0, 1.0 / nrows

    def y(i):
        return top - (i + 0.5) * row_h

    for c in range(ncols):
        ha = aligns[c]
        ax.text(col_x[c], y(0), headers[c], fontsize=FONT.TICK_NORMAL,
                fontweight="bold", ha=ha, va="center", color=COLORS.DARK)
    ax.axhline(top, color=COLORS.DARK, lw=1.4)
    ax.axhline(top - row_h, color=COLORS.DARK, lw=1.0)

    for ri, r in enumerate(rows, start=1):
        yy = y(ri)
        if r["block_start"] and ri > 1:
            ax.axhline(top - ri * row_h, color=COLORS.DARK, lw=0.9)
        elif r["group_start"]:
            ax.axhline(top - ri * row_h, color=COLORS.TABLE_EDGE, lw=0.4)
        ax.text(col_x[0], yy, r["h"], fontsize=FONT.TICK_SMALL, fontstyle="italic",
                ha="left", va="center", color=COLORS.DARK)
        ax.text(col_x[1], yy, r["model"], fontsize=FONT.TICK_SMALL, ha="left",
                va="center", color=COLORS.DARK)
        ax.text(col_x[2], yy, r["cond"], fontsize=FONT.TICK_SMALL, ha="left", va="center",
                color=(COLORS.BLUE if r["cond"] == "filter" else COLORS.MID_GRAY))
        for j, (cell, bold) in enumerate(zip(r["cells"], r["bolds"])):
            ax.text(col_x[3 + j], yy, cell, fontsize=FONT.TICK_SMALL,
                    fontweight="bold" if bold else "normal", ha="center", va="center",
                    color=COLORS.DARK)
    ax.axhline(top - nrows * row_h, color=COLORS.DARK, lw=1.4)
    ax.axvline(0.845, color=COLORS.TABLE_EDGE, lw=0.6)  # phases | Overall divider

    ax.set_xlim(0, 1)
    ax.set_ylim(top - nrows * row_h - 0.002, top + 0.002)
    return save_figure(fig, out_dir, f"{stem}.pdf")


def _write_csv(rows, phases, out_dir, stem) -> Path:
    phase_hdr = [_short_phase(p) for p in phases]
    records = []
    for r in rows:
        rec = {"horizon": r["h"] or None, "model": r["model"], "filter": r["cond"]}
        for name, cell in zip(phase_hdr + ["Overall"], r["cells"]):
            rec[name] = "" if cell == "—" else cell
        records.append(rec)
    # forward-fill the horizon label so every row is self-describing in the CSV.
    last = None
    for rec in records:
        last = rec["horizon"] or last
        rec["horizon"] = last
    path = out_dir / f"{stem}.csv"
    pd.DataFrame.from_records(records).to_csv(path, index=False)
    return path


def main(horizons=VARIANT_HORIZONS) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    horizons = list(horizons)

    by_phase = {cond: _load_by_phase(exp, horizons) for cond, exp in EXPERIMENTS.items()}
    overall = {cond: _load_overall(exp, horizons) for cond, exp in EXPERIMENTS.items()}
    phases = _phases(by_phase)

    root = (IMAGES_BASE_PATH / EXPERIMENTS[CANONICAL] / "variant_prediction"
            / "tables" / "filter_comparison")

    paths: list[Path] = []
    for scope_label, subdir, scope_title in SCOPES:
        out_dir = root / subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        for col, title in METRICS:
            is_ft = "ft" in col.split("-")
            models = [m for m in MODELS if m != "Last"] if is_ft else MODELS
            rows = _build_rows(col, scope_label, models, horizons, phases,
                               by_phase, overall)
            stem = f"filter_comparison_{col.replace('-', '_')}"
            paths.append(_render(col, title, scope_title, rows, phases, out_dir, stem))
            paths.append(_write_csv(rows, phases, out_dir, stem))
    logger.info("Done: %d filter-comparison files under %s", len(paths), root)
    return paths


if __name__ == "__main__":
    main()
