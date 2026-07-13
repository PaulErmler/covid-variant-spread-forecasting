"""
Model-comparison summary tables.

For each horizon (and a horizon-grouped overall, and a per-phase variant):
rows = models, columns = metrics. The best value per metric column is bold.
Two extra "beats baseline" columns count how often each model beats the
persistence (`Last`) baseline:
  - folds : fraction of folds where the model's mean |error| < Last's
  - pts   : fraction of (fold × region) time points where it does

Each table is written as Markdown (`**bold**` best) and as a plotted table
(PNG + PDF) with the best cell bold and beats-cells colour-graded.

Reads via the env-aware results_loader, so it honours ML_ANALYSES_NAME /
ML_RESULTS_DIR exactly like the plot modules.

Outputs under: <ml_results>/case_prediction/tables/summary/
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualisations_and_calculations.common.style import COLORS, FONT, apply_style, save_figure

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
from .tables import METRICS, _assign_phase, _phase_sort_key

logger = logging.getLogger(__name__)

BASELINE = "persistence"


@dataclass
class Cell:
    """One table cell: display text + numeric value + whether higher is better."""
    text: str
    value: float            # NaN if not comparable (e.g. baseline's beats cell)
    higher_better: bool = False


_MS_NOTE = "mean (±std)"


def _fmt_ms(mean: float, std: float, show_std: bool = True) -> str:
    """Compact 'mean (std)'; bare mean when std is 0 or `show_std` is False."""
    if not np.isfinite(mean):
        return "—"
    if abs(mean) >= 100:
        m, s = f"{mean:.1f}", f"{std:.1f}"
    elif abs(mean) >= 1:
        m, s = f"{mean:.3f}", f"{std:.3f}"
    else:
        m, s = f"{mean:.4f}", f"{std:.4f}"
    return f"{m} ({s})" if (show_std and std > 0) else m


def _fmt_pct(mean: float, std: float, show_std: bool = True) -> str:
    if not np.isfinite(mean):
        return "—"
    return f"{mean:.0f}% ({std:.0f})" if (show_std and std > 0) else f"{mean:.0f}%"


def _fmt_beats(won_mean: float, won_std: float, total: int, pct_mean: float,
               show_std: bool = True) -> str:
    """
    'mean (std) / total (win%)' for the per-run win COUNT. The std is the
    spread of the per-run beat count across runs; dropped when single-run or
    when `show_std` is False (best_val).
    """
    if total == 0 or not np.isfinite(pct_mean):
        return "—"
    cnt = f"{won_mean:.0f} ({won_std:.0f})" if (show_std and won_std > 0) else f"{won_mean:.0f}"
    return f"{cnt}/{total} ({pct_mean:.0f}%)"


def _fmt_count(v: float, total: int) -> str:
    """Count + its percentage of total, for the min/max-over-runs columns."""
    if total == 0 or not np.isfinite(v):
        return "—"
    return f"{v:.0f} ({100.0 * v / total:.0f}%)"


def _metric_stats(tidy: pd.DataFrame, metric: str) -> dict[str, tuple[float, float, int]]:
    """
    Per-model (mean, std, n_runs) of `metric`: folds×regions averaged inside
    each run, then mean ± std (ddof=1) across runs.
    """
    work = tidy.copy()
    work["__v"] = apply_metric_to_error(work, metric)
    per_run = work.groupby(["model_key", "run_idx"], observed=True)["__v"].mean()
    out: dict[str, tuple[float, float, int]] = {}
    for model_key, vals in per_run.groupby(level="model_key", observed=True):
        n = int(len(vals))
        mean = float(vals.mean())
        std = float(vals.std(ddof=1)) if n > 1 else 0.0
        out[model_key] = (mean, std, n)
    return out


def _beats_baseline(tidy: pd.DataFrame) -> dict[str, dict[str, tuple[float, float, int, float]]]:
    """
    For each non-baseline model, count wins over the persistence baseline on
    |error| (MAE sense). The win COUNT is computed per run, then aggregated to
    mean ± std across runs:
      - "folds":   per fold, run's mean |error| over regions < baseline's
      - "regions": per (region, timestep) point, run's |error| < baseline's,
                   counted over every region at every fold/timestep

    Each entry is (won_mean, won_std, total, pct_mean): mean and std of the
    per-run win count, the comparable total, and the mean win percentage.
    """
    work = tidy.copy()
    work["__ae"] = work["error"].abs()
    base = work[work["model_key"] == BASELINE]
    out: dict[str, dict[str, tuple[float, float, int, float]]] = {}
    if base.empty:
        return out

    base_fold = base.groupby("fold_idx", observed=True)["__ae"].mean()
    # Per region-time point baseline error (baseline has one run, one value
    # per (fold, region)).
    base_pt = base.groupby(["fold_idx", "region_idx"], observed=True)["__ae"].mean()

    def _agg(counts: list[int], totals: list[int], fracs: list[float]):
        # (won_mean, won_std, won_min, won_max, total, pct_mean)
        if not counts:
            return (0.0, 0.0, 0.0, 0.0, 0, float("nan"))
        won_mean = float(np.mean(counts))
        won_std = float(np.std(counts, ddof=1)) if len(counts) > 1 else 0.0
        tot = int(round(float(np.mean(totals))))
        pct_mean = 100.0 * float(np.mean(fracs))
        return (won_mean, won_std, float(np.min(counts)), float(np.max(counts)), tot, pct_mean)

    for model_key in work["model_key"].unique():
        if model_key == BASELINE:
            continue
        m = work[work["model_key"] == model_key]
        f_counts, f_tots, f_fracs = [], [], []
        r_counts, r_tots, r_fracs = [], [], []
        for _, mr in m.groupby("run_idx", observed=True):
            mf = mr.groupby("fold_idx", observed=True)["__ae"].mean()
            a = mf.align(base_fold, join="inner")
            if len(a[0]):
                w = int((a[0].to_numpy() < a[1].to_numpy()).sum())
                f_counts.append(w); f_tots.append(len(a[0])); f_fracs.append(w / len(a[0]))
            # Every (fold, region) point — one |error| per point within a run.
            mpt = mr.groupby(["fold_idx", "region_idx"], observed=True)["__ae"].mean()
            b = mpt.align(base_pt, join="inner")
            if len(b[0]):
                w = int((b[0].to_numpy() < b[1].to_numpy()).sum())
                r_counts.append(w); r_tots.append(len(b[0])); r_fracs.append(w / len(b[0]))
        out[model_key] = {
            "folds": _agg(f_counts, f_tots, f_fracs),
            "regions": _agg(r_counts, r_tots, r_fracs),
        }
    return out


def _mda(tidy: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """
    Mean Directional Accuracy per non-baseline model: fraction of points where
    the model predicts the correct direction of change from the last observed
    value to the actual future value.

    The persistence baseline's prediction IS the last observed value ("no
    change"), so it's the natural directional anchor:
        actual_dir = sign(target  - anchor)
        pred_dir   = sign(pred    - anchor)
    counted over every (run, fold, region) point. Higher is better.
    """
    base = tidy[tidy["model_key"] == BASELINE]
    if base.empty:
        return {}
    anchor = (base[["fold_idx", "region_idx", "target_date", "prediction", "target"]]
              .drop_duplicates(["fold_idx", "region_idx", "target_date"])
              .rename(columns={"prediction": "__anchor"}))
    anchor["__actual_dir"] = np.sign(anchor["target"] - anchor["__anchor"])
    anchor = anchor[["fold_idx", "region_idx", "target_date", "__anchor", "__actual_dir"]]

    out: dict[str, tuple[float, float]] = {}
    for model_key in tidy["model_key"].unique():
        if model_key == BASELINE:
            continue
        fracs: list[float] = []
        for _, mr in tidy[tidy["model_key"] == model_key].groupby("run_idx", observed=True):
            j = mr[["fold_idx", "region_idx", "target_date", "prediction"]].merge(
                anchor, on=["fold_idx", "region_idx", "target_date"], how="inner")
            if j.empty:
                continue
            pred_dir = np.sign(j["prediction"].to_numpy() - j["__anchor"].to_numpy())
            correct = (pred_dir == j["__actual_dir"].to_numpy())
            fracs.append(100.0 * float(correct.mean()))
        if fracs:
            mean = float(np.mean(fracs))
            std = float(np.std(fracs, ddof=1)) if len(fracs) > 1 else 0.0
            out[model_key] = (mean, std)
    return out


# Column spec: (key, header). Metric + MDA headers carry the "mean (±std)"
# note so cells stay compact. Beats cells show "won/total (win%)".
_COLS = [(m, f"{m.upper()}\n{_MS_NOTE}") for m in METRICS] + [
    ("mda", f"MDA\n{_MS_NOTE}"),
    ("beats_folds", "Beats Last\nper fold"),
    ("beats_folds_min", "per fold\nmin"),
    ("beats_folds_max", "per fold\nmax"),
    ("beats_regions", "Beats Last\nper region-step"),
    ("beats_regions_min", "region-step\nmin"),
    ("beats_regions_max", "region-step\nmax"),
]


def _model_cells(tidy: pd.DataFrame, show_std: bool = True) -> dict[str, dict[str, Cell]]:
    """Build the per-model cell dict for one (already-filtered) tidy slice.

    `show_std` appends the across-run spread to metric/MDA/beats cells; it is
    turned off for best_val (one run per fold, so no meaningful run spread)."""
    stats = {m: _metric_stats(tidy, m) for m in METRICS}
    beats = _beats_baseline(tidy)
    mda = _mda(tidy)
    models = order_models(tidy["model_key"].unique())

    cells: dict[str, dict[str, Cell]] = {}
    for model in models:
        row: dict[str, Cell] = {}
        for m in METRICS:
            mean, std, _ = stats[m].get(model, (float("nan"), 0.0, 0))
            row[m] = Cell(_fmt_ms(mean, std, show_std), mean, higher_better=False)
        if model == BASELINE:
            for k in ("mda", "beats_folds", "beats_folds_min", "beats_folds_max",
                      "beats_regions", "beats_regions_min", "beats_regions_max"):
                row[k] = Cell("—", float("nan"), higher_better=True)
        else:
            mv = mda.get(model)
            if mv is not None:
                row["mda"] = Cell(_fmt_pct(mv[0], mv[1], show_std), mv[0], higher_better=True)
            else:
                row["mda"] = Cell("—", float("nan"), higher_better=True)
            # beats tuples: (won_mean, won_std, won_min, won_max, total, pct_mean)
            _empty = (0.0, 0.0, 0.0, 0.0, 0, float("nan"))
            bf = beats.get(model, {}).get("folds", _empty)
            br = beats.get(model, {}).get("regions", _empty)
            # main cell bolded by win percentage; min/max cells are descriptive
            # range markers (value=nan → never bolded).
            row["beats_folds"] = Cell(_fmt_beats(bf[0], bf[1], bf[4], bf[5], show_std), bf[5], higher_better=True)
            row["beats_folds_min"] = Cell(_fmt_count(bf[2], bf[4]), float("nan"))
            row["beats_folds_max"] = Cell(_fmt_count(bf[3], bf[4]), float("nan"))
            row["beats_regions"] = Cell(_fmt_beats(br[0], br[1], br[4], br[5], show_std), br[5], higher_better=True)
            row["beats_regions_min"] = Cell(_fmt_count(br[2], br[4]), float("nan"))
            row["beats_regions_max"] = Cell(_fmt_count(br[3], br[4]), float("nan"))
        cells[model] = row
    return cells


def _best_per_column(cells: dict[str, dict[str, Cell]], col_keys: list[str]) -> dict[str, set[str]]:
    """Return {col_key: {models that hold the best value}} for bolding."""
    best: dict[str, set[str]] = {}
    for ck in col_keys:
        vals = [(mk, c[ck].value, c[ck].higher_better)
                for mk, c in cells.items() if np.isfinite(c[ck].value)]
        if not vals:
            best[ck] = set()
            continue
        higher = vals[0][2]
        target = max(v for _, v, _ in vals) if higher else min(v for _, v, _ in vals)
        best[ck] = {mk for mk, v, _ in vals if v == target}
    return best


# Markdown rendering

def _md_table(cells: dict[str, dict[str, Cell]], col_keys: list[str],
              col_headers: list[str]) -> list[str]:
    best = _best_per_column(cells, col_keys)
    header = ["model"] + [h.replace("\n", " ") for h in col_headers]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for model in MODEL_KEYS:
        if model not in cells:
            continue
        out = [MODEL_DISPLAY.get(model, model)]
        for ck in col_keys:
            c = cells[model][ck]
            txt = c.text
            if model in best.get(ck, set()) and txt != "—":
                txt = f"**{txt}**"
            out.append(txt)
        lines.append("| " + " | ".join(out) + " |")
    return lines


# Plotted-table rendering

def _draw_table(ax, cells: dict[str, dict[str, Cell]], col_keys: list[str],
                col_headers: list[str],
                group_spans: list[tuple[str, int]] | None = None) -> None:
    """Draw one model×column table onto an existing axis, bolding best cells."""
    best = _best_per_column(cells, col_keys)
    models = [m for m in MODEL_KEYS if m in cells]
    row_labels = [MODEL_DISPLAY.get(m, m) for m in models]
    cell_text = [[cells[m][ck].text for ck in col_keys] for m in models]
    ax.axis("off")

    table = ax.table(cellText=cell_text, rowLabels=row_labels,
                     colLabels=col_headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(FONT.TICK_SMALL)
    # Size each column to its widest content so cells never overflow into
    # neighbours, then stretch row height for legibility.
    table.auto_set_column_width(col=list(range(len(col_headers))))
    table.scale(1.0, 1.5)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(COLORS.TABLE_EDGE)
        if r == 0:  # column header
            cell.set_facecolor(COLORS.TABLE_HEADER)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
            cell.set_height(cell.get_height() * 1.6)
        elif c == -1:  # row labels
            cell.get_text().set_fontweight("bold")
            cell.set_facecolor(COLORS.TABLE_SPACER)
        else:
            model = models[r - 1]
            ck = col_keys[c]
            if model in best.get(ck, set()) and cells[model][ck].text != "—":
                cell.get_text().set_fontweight("bold")
                cell.set_facecolor(COLORS.TABLE_ALT_ROW)

    if group_spans:
        import matplotlib.transforms as mt
        trans = mt.blended_transform_factory(ax.transAxes, ax.transAxes)
        n = len(col_keys)
        start = 0
        for label, span in group_spans:
            ax.text((start + span / 2) / n, 1.02, label, transform=trans,
                    ha="center", va="bottom", fontsize=FONT.TICK_NORMAL,
                    fontweight="bold", color=COLORS.DARK)
            start += span


def _fig_width(blocks: list[dict[str, dict[str, Cell]]], col_keys: list[str],
               col_headers: list[str]) -> float:
    """
    Figure width (inches) sized to the widest cell/header content, so
    auto_set_column_width fits every column without clipping or overflow.
    """
    in_per_char = 0.115
    pad = 2.6
    max_total = 7.0
    for cells in blocks:
        models = [m for m in MODEL_KEYS if m in cells]
        if not models:
            continue
        total = max((len(MODEL_DISPLAY.get(m, m)) for m in models), default=6)
        for ci, ck in enumerate(col_keys):
            hdr_w = max(len(line) for line in col_headers[ci].split("\n"))
            cell_w = max((len(cells[m][ck].text) for m in models), default=3)
            total += max(hdr_w, cell_w) + pad
        max_total = max(max_total, total * in_per_char)
    return max_total


def _plot_table(cells: dict[str, dict[str, Cell]], col_keys: list[str],
                col_headers: list[str], title: str, out_dir: Path, name: str,
                group_spans: list[tuple[str, int]] | None = None) -> Path:
    apply_style()
    nrows = len([m for m in MODEL_KEYS if m in cells])
    fig_w = _fig_width([cells], col_keys, col_headers)
    fig_h = 1.4 + 0.5 * nrows + (0.5 if group_spans else 0.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    _draw_table(ax, cells, col_keys, col_headers, group_spans)
    ax.set_title(title, fontsize=FONT.TITLE_SMALL, pad=18 if group_spans else 8)
    save_figure(fig, out_dir, f"{name}.pdf")
    return out_dir / f"{name}.pdf"


def _plot_stacked_tables(blocks: list[tuple[str, dict[str, dict[str, Cell]]]],
                         col_keys: list[str], col_headers: list[str],
                         suptitle: str, out_dir: Path, name: str) -> Path:
    """Stack several titled sub-tables vertically in one figure (one per block)."""
    apply_style()
    n = len(blocks)
    max_rows = max((len([m for m in MODEL_KEYS if m in cells]) for _, cells in blocks),
                   default=1)
    fig_w = _fig_width([cells for _, cells in blocks], col_keys, col_headers)
    fig_h = 0.8 + (1.1 + 0.5 * max_rows) * n
    fig, axes = plt.subplots(n, 1, figsize=(fig_w, fig_h))
    if n == 1:
        axes = [axes]
    for ax, (block_title, cells) in zip(axes, blocks):
        _draw_table(ax, cells, col_keys, col_headers)
        ax.set_title(block_title, fontsize=FONT.TITLE_SMALL, loc="left",
                     fontweight="bold", pad=6)
    fig.suptitle(suptitle, fontsize=FONT.TITLE_MEDIUM, y=0.998)
    save_figure(fig, out_dir, f"{name}.pdf")
    return out_dir / f"{name}.pdf"


# Builders for each variant

def _load_horizon(h: int, mode: str = DEFAULT_AGG_MODE,
                  ensembles: bool = False) -> pd.DataFrame:
    return load_case_tidy(f"case_prediction_h{h}", mode, include_ensembles=ensembles)


def build_per_horizon(out_dir: Path, horizons: Iterable[int],
                      mode: str = DEFAULT_AGG_MODE,
                      ensembles: bool = False) -> list[Path]:
    """One table per horizon: rows=models, cols=metrics+beats."""
    col_keys = [k for k, _ in _COLS]
    col_headers = [h for _, h in _COLS]
    md = ["# Model comparison per horizon", "",
          "Rows = models, columns = metrics. **Bold** = best in that column "
          "(lowest error, or highest win-rate). `Beats Last` counts where each "
          "model's mean |error| beats the persistence baseline.", ""]
    paths: list[Path] = []
    show_std = mode == "avg"
    for h in horizons:
        tidy = _load_horizon(h, mode, ensembles)
        if tidy.empty:
            continue
        cells = _model_cells(tidy, show_std)
        title = f"Model comparison — horizon h{h} ({h+1} week{'s' if h else ''} ahead)"
        md.append(f"## Horizon h{h}")
        md.append("")
        md.extend(_md_table(cells, col_keys, col_headers))
        md.append("")
        paths.append(_plot_table(cells, col_keys, col_headers, title, out_dir,
                                 f"summary_h{h}"))
    (out_dir / "summary_per_horizon.md").write_text("\n".join(md))
    logger.info("Wrote %s", out_dir / "summary_per_horizon.md")
    return paths


def build_horizon_grouped(out_dir: Path, horizons: Iterable[int],
                          mode: str = DEFAULT_AGG_MODE,
                          ensembles: bool = False) -> Path:
    """All horizons in one figure: one sub-table per horizon, stacked vertically."""
    col_keys = [k for k, _ in _COLS]
    col_headers = [h for _, h in _COLS]
    blocks: list[tuple[str, dict[str, dict[str, Cell]]]] = []
    md = ["# Model comparison — all horizons (stacked)", "",
          "One table per horizon. Rows = models, columns = metrics + beats. "
          "**Bold** = best in that column.", ""]
    show_std = mode == "avg"
    for h in horizons:
        tidy = _load_horizon(h, mode, ensembles)
        if tidy.empty:
            continue
        cells = _model_cells(tidy, show_std)
        blocks.append((f"Horizon h{h} ({h+1} week{'s' if h else ''} ahead)", cells))
        md.append(f"## Horizon h{h}")
        md.append("")
        md.extend(_md_table(cells, col_keys, col_headers))
        md.append("")
    (out_dir / "summary_horizon_grouped.md").write_text("\n".join(md))
    logger.info("Wrote %s", out_dir / "summary_horizon_grouped.md")

    return _plot_stacked_tables(blocks, col_keys, col_headers,
                                "Model comparison — all horizons", out_dir,
                                "summary_horizon_grouped")


def build_per_phase(out_dir: Path, horizons: Iterable[int],
                    mode: str = DEFAULT_AGG_MODE,
                    ensembles: bool = False) -> list[Path]:
    """
    Per horizon: one sub-table per pandemic phase, stacked vertically (rows =
    models, columns = metrics + beats). One figure per horizon.
    """
    phases = load_main_phases()
    col_keys = [k for k, _ in _COLS]
    col_headers = [h for _, h in _COLS]
    paths: list[Path] = []
    md = ["# Model comparison by pandemic phase", "",
          "Per horizon, one table per phase (stacked). Rows = models, columns "
          "= metrics + beats-baseline. **Bold** = best in that column. "
          "`Beats Last` counts in-phase folds / points won.", ""]
    for h in horizons:
        tidy = _load_horizon(h, mode, ensembles)
        if tidy.empty:
            continue
        tidy = tidy.copy()
        tidy["phase"] = _assign_phase(tidy, phases)
        present = [p for p in sorted(tidy["phase"].unique(), key=_phase_sort_key)
                   if p != "—"]
        if not present:
            continue

        blocks: list[tuple[str, dict[str, dict[str, Cell]]]] = []
        for phase in present:
            blocks.append((phase, _model_cells(tidy[tidy["phase"] == phase], mode == "avg")))

        paths.append(_plot_stacked_tables(
            blocks, col_keys, col_headers,
            f"Model comparison by phase — horizon h{h}",
            out_dir, f"summary_by_phase_h{h}"))

        # Markdown: stacked per-phase sub-tables.
        md.append(f"## Horizon h{h}")
        md.append("")
        for phase, cells in blocks:
            md.append(f"### {phase}")
            md.append("")
            md.extend(_md_table(cells, col_keys, col_headers))
            md.append("")
    (out_dir / "summary_by_phase.md").write_text("\n".join(md))
    logger.info("Wrote %s", out_dir / "summary_by_phase.md")
    return paths


def build_phase_with_horizons(out_dir: Path, horizons: Iterable[int],
                              mode: str = DEFAULT_AGG_MODE,
                              ensembles: bool = False) -> list[Path]:
    """
    Per pandemic phase: one sub-table per horizon, stacked vertically. One
    figure per phase (the transpose of `build_per_phase`). Rows = models,
    columns = metrics + beats.
    """
    phases = load_main_phases()
    col_keys = [k for k, _ in _COLS]
    col_headers = [h for _, h in _COLS]

    # cells[phase][h] = model-cell dict; track which phases appear at all.
    cells_by_phase: dict[str, dict[int, dict[str, dict[str, Cell]]]] = {}
    for h in horizons:
        tidy = _load_horizon(h, mode, ensembles)
        if tidy.empty:
            continue
        tidy = tidy.copy()
        tidy["phase"] = _assign_phase(tidy, phases)
        for phase in tidy["phase"].unique():
            if phase == "—":
                continue
            cells_by_phase.setdefault(phase, {})[h] = _model_cells(
                tidy[tidy["phase"] == phase], mode == "avg")

    paths: list[Path] = []
    md = ["# Model comparison — per phase, horizons stacked", "",
          "One figure per phase; within it one table per horizon. Rows = "
          "models, columns = metrics + beats. **Bold** = best in that column.", ""]
    for phase in sorted(cells_by_phase, key=_phase_sort_key):
        blocks = [(f"Horizon h{h} ({h+1} week{'s' if h else ''} ahead)", cells_by_phase[phase][h])
                  for h in horizons if h in cells_by_phase[phase]]
        if not blocks:
            continue
        slug = phase.replace("Phase ", "phase_").replace(" ", "_").lower()
        paths.append(_plot_stacked_tables(
            blocks, col_keys, col_headers,
            f"Model comparison — {phase} (by horizon)", out_dir, f"summary_{slug}_by_horizon"))

        md.append(f"## {phase}")
        md.append("")
        for title, cells in blocks:
            md.append(f"### {title}")
            md.append("")
            md.extend(_md_table(cells, col_keys, col_headers))
            md.append("")
    (out_dir / "summary_phase_by_horizon.md").write_text("\n".join(md))
    logger.info("Wrote %s", out_dir / "summary_phase_by_horizon.md")
    return paths


def main(horizons: Iterable[int] = CASE_HORIZONS,
         mode: str = DEFAULT_AGG_MODE,
         ensembles: bool = False) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    horizons = list(horizons)
    out_dir = case_images_path(mode, ensembles) / "tables" / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    paths += build_per_horizon(out_dir, horizons, mode, ensembles)
    paths.append(build_horizon_grouped(out_dir, horizons, mode, ensembles))
    paths += build_per_phase(out_dir, horizons, mode, ensembles)
    paths += build_phase_with_horizons(out_dir, horizons, mode, ensembles)
    logger.info("Done: %d plotted tables under %s", len(paths), out_dir)
    return paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=AGG_MODES, default=DEFAULT_AGG_MODE,
                        help="Run-aggregation mode (default: best_val).")
    parser.add_argument("--ensembles", action="store_true",
                        help="Add ensemble models (avg mode only) -> separate folder.")
    _a = parser.parse_args()
    main(mode=_a.mode, ensembles=_a.ensembles and _a.mode == "avg")
