"""D3: per-phase model-comparison tables for variant link prediction.

Per horizon, one figure with a sub-table per pandemic phase stacked vertically.
Rows are model × variant-scope combinations treated as separate "models" so the
whole comparison lives in **one** table:

    Last · all      VariantGAT · all      VariantGAT-LSTM · all
    Last · top 3    VariantGAT · top 3    ...
    Last · top 15   VariantGAT · top 15
    Last · top 30   VariantGAT · top 30

"Top X" = the X largest variants by sequence count *within that phase* (see the
loader's ``ptop{N}_`` columns). Columns are the edge classification metrics
grouped into "All edges" and "First-time edges", preceded by ``n`` = number of
folds in the phase. Each cell is mean (±std) across runs (a run pools its
folds×regions).

Cell highlighting:
  - **bold**       = best value in the column (across every row).
  - blue fill      = a GNN beats the persistence baseline *at the same scope*.

Outputs under: <variant_images>/tables/summary/
"""

from __future__ import annotations

import logging
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import matplotlib.transforms as mt
import numpy as np
import pandas as pd

from visualisations_and_calculations.common.style import COLORS, FONT, apply_style, save_figure

from ..config import PHASE_TOP_NS, VARIANT_HORIZONS, VARIANT_IMAGES_PATH
from ..tables import _assign_phase, _phase_sort_key
from .loader import load_variant_confusion, phase_top_variant_lists
from .shared import (
    BASELINE,
    MODEL_DISPLAY,
    load_main_phases,
    order_models,
    pooled_metric,
)
from .weighted_macro import load_variant_week, per_run_overall

logger = logging.getLogger(__name__)

# Variant scopes shown as pseudo-models (var-count prefix -> display label).
# "(within phase)" scopes are the largest variants by sequence count within the
# pandemic phase of that sub-table (see loader's ``ptop{N}_`` columns).
SCOPES: list[tuple[str, str]] = [
    ("", "all"),
    ("ptop3_", "top 3 (within phase)"),
    ("ptop15_", "top 15 (within phase)"),
    ("ptop30_", "top 30 (within phase)"),
]

# Column order: 5 core metrics for all edges, then first-time, then the same two
# groups again under the new-edge-weighted variant-macro aggregation (prefix w_).
_CORE = ["accuracy", "precision", "recall", "f1", "mcc"]
_SHORT = {"accuracy": "Acc", "precision": "Prec", "recall": "Rec", "f1": "F1", "mcc": "MCC"}
COL_KEYS = (_CORE + [f"ft_{m}" for m in _CORE]
            + [f"w_{m}" for m in _CORE] + [f"w_ft_{m}" for m in _CORE])
COL_HEADERS = ["n"] + [f"{_SHORT[m]}\n(±std)" for m in _CORE] * 4
# Where the metric groups sit among the *data* columns (col 0 is n).
GROUP_SPANS = [("", 1), ("All edges", len(_CORE)), ("First-time edges", len(_CORE)),
               ("All edges (new-edge wt.)", len(_CORE)),
               ("First-time (new-edge wt.)", len(_CORE))]
# Vertical dividers before each metric block.
N_DIVIDER_COLS = tuple(1 + len(_CORE) * i for i in range(4))   # 1, 6, 11, 16


def _weighted_metric(ck: str) -> str:
    """Map a weighted column key ('w_f1', 'w_ft_mcc') to its metric name."""
    return ck[len("w_"):]


def _md_col_label(ck: str) -> str:
    """Disambiguated markdown column label (the PDF uses group-span headers)."""
    pfx, base = "", ck
    if base.startswith("w_"):
        pfx, base = "w-", base[len("w_"):]
    if base.startswith("ft_"):
        pfx, base = pfx + "ft-", base[len("ft_"):]
    return f"{pfx}{_SHORT[base]}"

BLUE_FILL = COLORS.TABLE_ALT_ROW       # "better than baseline" highlight


@dataclass
class Cell:
    text: str
    value: float        # NaN -> never bold / never compared


def _fmt(mean: float, std: float) -> str:
    if not np.isfinite(mean):
        return "—"
    return f"{mean:.3f} ({std:.3f})" if std > 0 else f"{mean:.3f}"


def _n_folds(df: pd.DataFrame) -> int:
    """Number of distinct folds contributing predictions in this slice."""
    folds = df.loc[df["fold_idx"] >= 0, "fold_idx"]
    return int(folds.nunique())


def _agg_runs(per_run: list[float]) -> Cell:
    """Mean (±std) across runs -> Cell (NaN -> dash, never bold/compared)."""
    per_run = [v for v in per_run if np.isfinite(v)]
    if not per_run:
        return Cell(_fmt(float("nan"), 0.0), float("nan"))
    mean = float(np.mean(per_run))
    std = float(np.std(per_run, ddof=1)) if len(per_run) > 1 else 0.0
    return Cell(_fmt(mean, std), mean)


def _rows_for_phase(df: pd.DataFrame, wdf: pd.DataFrame,
                    horizon: int) -> tuple[list[tuple[str, str]], dict, dict]:
    """Build the (model, scope) rows for one (phase, horizon) slice.

    `df` is the micro confusion frame; `wdf` the new-edge-weighted variant-week
    frame (both already restricted to this horizon and phase). Returns
    (row_keys, cells, n_by_model) where cells[(model, scope)][ck] is a Cell and
    n_by_model[model] is the phase fold count for that model.
    """
    models = order_models(df["model_key"].unique())
    row_keys: list[tuple[str, str]] = []
    cells: dict[tuple[str, str], dict[str, Cell]] = {}
    n_by_model: dict[str, int] = {}
    for model in models:
        mdf = df[df["model_key"] == model]
        n_by_model[model] = _n_folds(mdf)
        for prefix, _label in SCOPES:
            row: dict[str, Cell] = {}
            for ck in COL_KEYS:
                # "Last" (persistence) never predicts first-time edges, so its
                # first-time metrics are meaningless — leave them blank.
                if model == BASELINE and "ft_" in ck:
                    row[ck] = Cell("—", float("nan"))
                    continue
                if ck.startswith("w_"):     # new-edge-weighted variant-macro
                    per_run = per_run_overall(wdf, model, horizon,
                                              _weighted_metric(ck), prefix)
                else:                       # micro: pool counts per run, then metric
                    per_run = [pooled_metric(r, ck, prefix)
                               for _, r in mdf.groupby("run_idx", observed=True)]
                row[ck] = _agg_runs(per_run)
            cells[(model, prefix)] = row
            row_keys.append((model, prefix))
    return row_keys, cells, n_by_model


def _best_per_column(row_keys, cells) -> dict[str, set[tuple[str, str]]]:
    """Best (highest) value per metric column, across every row."""
    best: dict[str, set[tuple[str, str]]] = {}
    for ck in COL_KEYS:
        vals = [(k, cells[k][ck].value) for k in row_keys if np.isfinite(cells[k][ck].value)]
        if not vals:
            best[ck] = set()
            continue
        target = max(v for _, v in vals)          # all metrics higher-is-better
        best[ck] = {k for k, v in vals if v == target}
    return best


def _beats_baseline(model: str, prefix: str, ck: str, cells) -> bool:
    """True if a GNN cell strictly beats the same-scope persistence baseline."""
    if model == BASELINE:
        return False
    base = cells.get((BASELINE, prefix))
    val = cells[(model, prefix)][ck].value
    if base is None or not np.isfinite(val) or not np.isfinite(base[ck].value):
        return False
    return val > base[ck].value


def _row_label(model: str, prefix: str, label: str) -> str:
    return f"{MODEL_DISPLAY.get(model, model)} · {label}"


def _draw_table(ax, row_keys, cells, n_by_model) -> None:
    best = _best_per_column(row_keys, cells)
    scope_label = dict(SCOPES)
    row_labels = [_row_label(m, p, scope_label[p]) for m, p in row_keys]
    text = [[str(n_by_model[m])] + [cells[(m, p)][ck].text for ck in COL_KEYS]
            for m, p in row_keys]
    ax.axis("off")

    table = ax.table(cellText=text, rowLabels=row_labels, colLabels=COL_HEADERS,
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(FONT.TICK_SMALL)
    table.auto_set_column_width(col=list(range(len(COL_HEADERS))))
    table.scale(1.0, 1.5)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(COLORS.TABLE_EDGE)
        # Heavier divider before the "All edges" and "First-time" metric blocks.
        if c in N_DIVIDER_COLS:
            cell.set_linewidth(1.6)
        if r == 0:
            cell.set_facecolor(COLORS.TABLE_HEADER)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
            cell.set_height(cell.get_height() * 1.6)
        elif c == -1:
            cell.get_text().set_fontweight("bold")
            cell.set_facecolor(COLORS.TABLE_SPACER)
        elif c == 0:
            cell.set_facecolor(COLORS.TABLE_SPACER)        # n column
        else:
            key, ck = row_keys[r - 1], COL_KEYS[c - 1]
            model, prefix = key
            if cells[key][ck].text == "—":
                continue
            if _beats_baseline(model, prefix, ck, cells):
                cell.set_facecolor(BLUE_FILL)
            if key in best.get(ck, set()):
                cell.get_text().set_fontweight("bold")

    # Group-span headers above the metric columns.
    trans = mt.blended_transform_factory(ax.transAxes, ax.transAxes)
    n_cols, start = len(COL_HEADERS), 0
    for label, span in GROUP_SPANS:
        if label:
            ax.text((start + span / 2) / n_cols, 1.06, label, transform=trans,
                    ha="center", va="bottom", fontsize=FONT.TICK_NORMAL,
                    fontweight="bold", color=COLORS.DARK)
        start += span


def _phase_top_names() -> dict[str, dict[int, list[str]]]:
    """{phase -> {N -> ordered list of that phase's N most-sequenced lineages}}."""
    return {ph: {n: lst[:n] for n in PHASE_TOP_NS}
            for ph, lst in phase_top_variant_lists().items()}


def _names_md_lines(names_by_n: dict[int, list[str]]) -> list[str]:
    return [f"- **top {n}**: {', '.join(names_by_n.get(n, [])) or '—'}"
            for n in PHASE_TOP_NS]


def _names_caption(names_by_n: dict[int, list[str]]) -> str:
    """Wrapped multi-line 'Top N: a, b, c' caption for the PDF sub-tables."""
    lines = []
    for n in PHASE_TOP_NS:
        body = ", ".join(names_by_n.get(n, [])) or "—"
        lines.append(textwrap.fill(f"Top {n}: {body}", width=210,
                                   subsequent_indent="        "))
    return "\n".join(lines)


def _legend_text() -> str:
    return ("n = folds in phase   ·   cell = mean (±std) over runs   ·   "
            "bold = best in column   ·   blue = beats Last at same scope")


def _plot_stacked(blocks: list[tuple[str, tuple]], suptitle: str,
                  out_dir: Path, name: str,
                  captions: dict[str, str] | None = None) -> Path:
    apply_style()
    n = len(blocks)
    max_rows = max((len(b[0]) for _, b in blocks), default=len(SCOPES))
    header = 1.6 + (1.8 if captions else 0.0)   # extra room for the lineage caption
    fig_h = 1.4 + (header + 0.42 * max_rows) * n
    # 4 metric blocks (micro + new-edge-weighted, each all-edges/first-time) -> wide.
    fig, axes = plt.subplots(n, 1, figsize=(26.0, fig_h))
    if n == 1:
        axes = [axes]
    for ax, (title, (row_keys, cells, n_by_model)) in zip(axes, blocks):
        _draw_table(ax, row_keys, cells, n_by_model)
        ax.set_title(title, fontsize=FONT.TITLE_SMALL, loc="left", fontweight="bold", pad=20)
        cap = (captions or {}).get(title)
        if cap:
            # Sit the lineage caption above both the title and the group-span
            # headers (which _draw_table draws ~1.06 axes-frac above the table).
            ax.annotate(cap, xy=(0.0, 1.0), xycoords="axes fraction",
                        xytext=(0, 44), textcoords="offset points",
                        ha="left", va="bottom", fontsize=FONT.ANNOT_SMALL,
                        color=COLORS.MID_GRAY, linespacing=1.4)
    # No figure suptitle (caption in LaTeX); per-phase sub-table labels kept for readability.
    if captions and n > 1:
        fig.subplots_adjust(hspace=1.1)   # room for the lineage captions above each block
    fig.text(0.5, 0.004, _legend_text(), ha="center", va="bottom",
             fontsize=FONT.ANNOT_SMALL, color=COLORS.MID_GRAY)
    save_figure(fig, out_dir, f"{name}.pdf")
    return out_dir / f"{name}.pdf"


def _table_dataframe(row_keys, cells, n_by_model,
                     phase: str | None = None) -> pd.DataFrame:
    """Tidy frame mirroring the rendered table (one row per model × scope).

    Cell text matches the PDF/markdown ('mean (std)', '—' -> blank). Columns use
    the disambiguated markdown labels (F1 / ft-F1 / w-F1 / w-ft-F1).
    """
    scope_label = dict(SCOPES)
    records = []
    for key in row_keys:
        model, prefix = key
        rec: dict[str, object] = {}
        if phase is not None:
            rec["phase"] = phase
        rec["model · scope"] = _row_label(model, prefix, scope_label[prefix])
        rec["n"] = n_by_model[model]
        for ck in COL_KEYS:
            txt = cells[key][ck].text
            rec[_md_col_label(ck)] = "" if txt == "—" else txt
        records.append(rec)
    return pd.DataFrame.from_records(records)


def _write_phase_top_variants_csv(out_dir: Path) -> Path:
    """One tidy CSV of the top-3/15/30 lineages per phase (rank-ordered).

    Columns: phase, top_n, rank, variant. "Top X" = the X largest variants by
    sequence count within that phase (the within-phase scopes used by the tables).
    """
    top_names = _phase_top_names()
    records = []
    for phase in sorted(top_names, key=_phase_sort_key):
        for n in PHASE_TOP_NS:
            for rank, variant in enumerate(top_names[phase].get(n, []), start=1):
                records.append({"phase": phase, "top_n": n, "rank": rank,
                                "variant": variant})
    path = out_dir / "phase_top_variants.csv"
    pd.DataFrame.from_records(records).to_csv(path, index=False)
    return path


def _md_table(row_keys, cells, n_by_model) -> list[str]:
    best = _best_per_column(row_keys, cells)
    scope_label = dict(SCOPES)
    header = ["model · scope", "n"] + [_md_col_label(ck) for ck in COL_KEYS]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for key in row_keys:
        model, prefix = key
        out = [_row_label(model, prefix, scope_label[prefix]), str(n_by_model[model])]
        for ck in COL_KEYS:
            txt = cells[key][ck].text
            if txt != "—":
                if key in best.get(ck, set()):
                    txt = f"**{txt}**"
                if _beats_baseline(model, prefix, ck, cells):
                    txt = f"_{txt}_"      # italic = beats baseline at same scope
            out.append(txt)
        lines.append("| " + " | ".join(out) + " |")
    return lines


def _build(df: pd.DataFrame, wdf: pd.DataFrame, out_dir: Path,
           horizons: Iterable[int]) -> list[Path]:
    md = ["# Variant link prediction — metrics by phase", "",
          "One table per phase. Rows = model × variant-scope (top-X = the X "
          "largest variants by sequence count within that phase). Columns split "
          "into all edges and first-time edges, then the same two under the "
          "new-edge-weighted variant-macro aggregation (`w-` prefix: each "
          "variant's metric averaged per week weighted by its new-edge count, "
          "then across weeks/variants by new-edge count); `n` = folds in the "
          "phase. **Bold** = best in column, _italic_ = beats the Last baseline "
          "at the same scope. Each phase lists its largest lineages (the top-X "
          "variant sets used by the within-phase scopes).", ""]
    top_names = _phase_top_names()
    paths: list[Path] = []
    for h in horizons:
        hdf = df[df["horizon"] == h]
        whdf = wdf[wdf["horizon"] == h] if not wdf.empty else wdf
        if hdf.empty:
            continue
        present = [p for p in sorted(hdf["phase"].unique(), key=_phase_sort_key) if p != "—"]
        blocks = [(p, _rows_for_phase(hdf[hdf["phase"] == p],
                                      whdf[whdf["phase"] == p], h)) for p in present]
        blocks = [(p, b) for p, b in blocks if b[0]]
        # Overall table: pool every in-phase fold across all phases (the "(within
        # phase)" top-X scopes still rank per the row's own phase).
        overall = _rows_for_phase(hdf[hdf["phase"] != "—"],
                                  whdf[whdf["phase"] != "—"], h)
        if not blocks and not overall[0]:
            continue
        md.append(f"## Horizon h{h}")
        md.append("")
        if overall[0]:
            paths.append(_plot_stacked(
                [("All phases combined", overall)],
                f"Variant link prediction — overall across phases — h{h} ({h + 1}wk ahead)",
                out_dir, f"variant_summary_overall_h{h}"))
            overall_csv = out_dir / f"variant_summary_overall_h{h}.csv"
            _table_dataframe(*overall).to_csv(overall_csv, index=False)
            paths.append(overall_csv)
            md.append("### Overall (all phases combined)")
            md.append("")
            md.extend(_md_table(*overall))
            md.append("")
        if blocks:
            captions = {p: _names_caption(top_names.get(p, {})) for p, _ in blocks}
            paths.append(_plot_stacked(
                blocks, f"Variant link prediction by phase — h{h} ({h + 1}wk ahead)",
                out_dir, f"variant_summary_by_phase_h{h}", captions=captions))
            by_phase_csv = out_dir / f"variant_summary_by_phase_h{h}.csv"
            pd.concat([_table_dataframe(*b, phase=p) for p, b in blocks],
                      ignore_index=True).to_csv(by_phase_csv, index=False)
            paths.append(by_phase_csv)
            for p, b in blocks:
                md.append(f"### {p}")
                md.append("")
                md.append("Largest lineages within this phase (by sequence count):")
                md.extend(_names_md_lines(top_names.get(p, {})))
                md.append("")
                md.extend(_md_table(*b))
                md.append("")
    (out_dir / "variant_summary_by_phase.md").write_text("\n".join(md))
    return paths


def main(horizons: Iterable[int] = VARIANT_HORIZONS) -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = load_variant_confusion()
    if df.empty:
        logger.warning("No variant confusion data; skipping D3.")
        return []
    phases = load_main_phases()
    df = df.copy()
    df["phase"] = _assign_phase(df, phases)
    wdf = load_variant_week()
    if not wdf.empty:
        wdf = wdf.copy()
        wdf["phase"] = _assign_phase(wdf, phases)
    out_dir = VARIANT_IMAGES_PATH / "tables" / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = _build(df, wdf, out_dir, horizons)
    paths.append(_write_phase_top_variants_csv(out_dir))
    logger.info("Done: %d variant tables under %s", len(paths), out_dir)
    return paths


if __name__ == "__main__":
    main()
