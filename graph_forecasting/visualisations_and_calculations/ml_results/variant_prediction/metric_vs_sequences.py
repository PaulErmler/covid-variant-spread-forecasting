"""D8: per-region metric vs average weekly sequencing volume.

Each graph node is used at its own aggregation level (ror or state). For every
pandemic phase and an 'overall' scope, per-region metrics are plotted against the
region's average weekly sequencing volume, one scatter per (metric, model) with a
2x2 horizon grid.

Output tree:  <variant_images>/metric_vs_sequences/{all_variants,top15,top30}/
  * all_variants/ — micro ft_F1 & overall F1 + new-edge-weighted ft_F1 & overall F1
  * top15/ , top30/ — the new-edge-weighted ft_F1 & overall F1 restricted to each
    phase's top-15 / top-30 variants (by sequence count within the phase).

All-edges metrics (overall F1, weighted overall F1) also get the persistence
("Last") baseline plus a GNN-vs-Last paired plot; first-time metrics exclude Last.
Per scope folder: one CSV & one markdown per metric (regions ranked by the metric
with their sequencing volume) plus a combined CSV.

Metric values come from ``load_variant_confusion`` (micro per-region counts) and
``weighted_macro.load_regions`` (new-edge-weighted variant-macro region frame);
sequencing volume from the ROR/state aggregated variant data.

    python -m visualisations_and_calculations.ml_results.variant_prediction.metric_vs_sequences
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats

import visualisations_and_calculations.dataset_analysis.variant_development_visualisation as vd
from visualisations_and_calculations.common.style import COLORS, FONT, apply_style, save_figure

from ..config import VARIANT_IMAGES_PATH
from ..tables import _assign_phase
from .loader import _phase_top_sets, load_variant_confusion
from .shared import MODEL_DISPLAY, load_main_phases
from .weighted_macro import _add_mw, _wavg, load_regions

logger = logging.getLogger(__name__)

MODELS = ["variantgnn", "variantgnn_lstm"]     # GNN models
BASELINE = "persistence"
ALL_MODELS = [BASELINE] + MODELS
# Metrics for which the persistence ("Last") baseline is meaningful (all-edges).
PERSISTENCE_METRICS = {"overall_f1", "weighted_f1"}
FT_METRIC_COLS = ["ft_f1", "weighted_ft_f1", "ft_precision", "ft_recall"]
HORIZONS = [0, 1, 2, 3]
TOP_N = 5
BASE_OUT = VARIANT_IMAGES_PATH / "metric_vs_sequences"

# (metric key, filename stem, y-axis label).
MICRO_METRICS = [
    ("ft_f1", "ft_f1_vs_sequences", "First-time-edge F1"),
    ("overall_f1", "overall_f1_vs_sequences", "Overall F1 (all edges)"),
]
WEIGHTED_METRICS = [
    ("weighted_ft_f1", "weighted_ft_f1_vs_sequences",
     "New-edge-weighted first-time-edge F1"),
    ("weighted_f1", "weighted_f1_vs_sequences", "New-edge-weighted overall F1"),
]
# (within-phase variant-scope prefix, output subfolder). "" = all variants.
WVAR_SCOPES = [("", "all_variants"), ("ptop15_", "top15"), ("ptop30_", "top30")]

# Regions ringed in the "_highlighted" plot variants (region_type, code, name,
# ring colour). Generated for the overall scope of the weighted metrics.
HIGHLIGHT_REGIONS = [
    ("state", 11, "Berlin", COLORS.RED),
    ("ror", 812, "Lower Neckar", COLORS.PURPLE),
    ("state", 6, "Hesse", COLORS.GREEN),
    ("state", 14, "Saxony", COLORS.SKY_BLUE),
    ("ror", 910, "Munich", COLORS.DARK),
    ("ror", 508, "Düsseldorf", COLORS.BROWN),
]

# Larger fonts.
FS_PANEL = FONT.TITLE_LARGE + 6      # 24
FS_AXLABEL = FONT.TITLE_LARGE + 2    # 20
FS_TICK = FONT.TITLE_MEDIUM + 2      # 16
FS_LEGEND = FONT.TITLE_LARGE         # 18


def _micro_per_region(df: pd.DataFrame) -> pd.DataFrame:
    """Pool counts over runs/folds/dates per region -> ft_f1 + overall f1 (+pr)."""
    cols = ["ft_tp", "ft_fp", "ft_fn", "tp", "fp", "fn"]
    g = df.groupby(["region_type", "region_code"], observed=True)[cols].sum().reset_index()
    ftp, ffp, ffn = g["ft_tp"], g["ft_fp"], g["ft_fn"]
    g["ft_precision"] = np.where(ftp + ffp > 0, ftp / (ftp + ffp), np.nan)
    g["ft_recall"] = np.where(ftp + ffn > 0, ftp / (ftp + ffn), np.nan)
    g["ft_f1"] = np.where(2 * ftp + ffp + ffn > 0, 2 * ftp / (2 * ftp + ffp + ffn), np.nan)
    tp, fp, fn = g["tp"], g["fp"], g["fn"]
    g["overall_f1"] = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
    return g


def _weighted_window(reg: pd.DataFrame, metric_base: str, var_prefix: str) -> pd.DataFrame:
    """New-edge-weighted variant-macro metric per region over the whole window.

    `reg` carries real phase labels + target_date. For a within-phase top-N scope
    each (variant, week) row is kept only if the variant is in that week's phase's
    top-N set, so a multi-phase window uses each week's own top-N. Counts are then
    pooled per (model, run, region, variant), turned into the per-variant metric,
    new-edge-weighted across variants, and averaged across runs.
    """
    df = reg
    if var_prefix:
        n = int(var_prefix[len("ptop"):-1])
        sets = _phase_top_sets()
        keep = [str(v) in sets.get(str(ph), {}).get(n, set())
                for v, ph in zip(df["variant"], df["phase"])]
        df = df[pd.Series(keep, index=df.index)]
    if df.empty:
        return pd.DataFrame(columns=["model_key", "region_type", "region_code", "value"])
    keys = ["model_key", "run_idx", "region_type", "region_code", "variant"]
    pooled = df.groupby(keys, observed=True)[
        ["tp", "fp", "fn", "ft_tp", "ft_fp", "ft_fn"]].sum().reset_index()
    pooled["tn"] = 0
    pooled["ft_tn"] = 0
    per_run = _wavg(_add_mw(pooled, metric_base),
                    ["model_key", "region_type", "region_code", "run_idx"])
    return (per_run.groupby(["model_key", "region_type", "region_code"], observed=True)
            ["value"].mean().reset_index())


def _weighted_per_region(reg: pd.DataFrame, horizon: int, var_prefix: str) -> pd.DataFrame:
    """Weighted ft_F1 + overall F1 per (model, region) for one horizon/var-scope."""
    cols = ["model_key", "region_type", "region_code", "weighted_ft_f1", "weighted_f1"]
    sub = reg[reg["horizon"] == horizon]
    if sub.empty:
        return pd.DataFrame(columns=cols)
    keys = ["model_key", "region_type", "region_code"]
    a = _weighted_window(sub, "ft_f1", var_prefix).rename(columns={"value": "weighted_ft_f1"})
    b = _weighted_window(sub, "f1", var_prefix).rename(columns={"value": "weighted_f1"})
    return a.merge(b, on=keys, how="outer")[cols]


def _region_names(seq_raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """[region_type, region_code, region_name] lookup (constant across windows)."""
    frames = []
    for region_type, d in seq_raw.items():
        f = d[["region", "region_name"]].drop_duplicates().rename(
            columns={"region": "region_code"})
        f["region_type"] = region_type
        frames.append(f)
    n = pd.concat(frames, ignore_index=True)
    n["region_code"] = n["region_code"].astype(int)
    return n.drop_duplicates(["region_type", "region_code"])[
        ["region_type", "region_code", "region_name"]]


def _weekly_sequences(seq_raw: dict[str, pd.DataFrame],
                      start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Avg sequences/week within [start,end) per region, at its own level."""
    frames = []
    for region_type, d in seq_raw.items():
        d = d[(d["date"] >= start) & (d["date"] < end)]
        n_weeks = d["date"].nunique()
        tot = d.groupby("region")["count"].sum()
        frames.append(pd.DataFrame({
            "region_type": region_type,
            "region_code": tot.index.astype(int),
            "seqs_per_week": tot.values / max(n_weeks, 1),
        }))
    return pd.concat(frames, ignore_index=True)


def _scope_frame(conf: pd.DataFrame, reg: pd.DataFrame, seqs: pd.DataFrame,
                 var_prefix: str, include_micro: bool) -> pd.DataFrame:
    """Per (model, horizon, region) metrics + sequences for one time/var scope."""
    rows = []
    for h in HORIZONS:
        wh = _weighted_per_region(reg, h, var_prefix)
        for model in ALL_MODELS:
            if include_micro:
                sub = conf[(conf["model_key"] == model) & (conf["horizon"] == h)]
                if sub.empty:
                    continue
                r = _micro_per_region(sub)
            else:
                r = (wh[wh["model_key"] == model][["region_type", "region_code"]]
                     .drop_duplicates())
                if r.empty:
                    continue
            r = r.merge(wh[wh["model_key"] == model].drop(columns="model_key"),
                        on=["region_type", "region_code"], how="left")
            r = r.merge(seqs, on=["region_type", "region_code"], how="left")
            r["model_key"] = model
            r["horizon"] = h
            # First-time metrics exclude persistence (never predicts new edges).
            if model == BASELINE:
                for c in (FT_METRIC_COLS if include_micro else ["weighted_ft_f1"]):
                    if c in r:
                        r[c] = np.nan
            rows.append(r)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _models_for(metric: str) -> list[str]:
    return ALL_MODELS if metric in PERSISTENCE_METRICS else MODELS


def _scatter(full: pd.DataFrame, model: str, scope_slug: str, metric: str,
             stem: str, ylabel: str, out_dir: Path) -> None:
    type_color = {"ror": COLORS.BLUE, "state": COLORS.AMBER}
    fig, axes = plt.subplots(2, 2, figsize=(16, 13), sharey=True)
    flat = axes.flatten()
    for i, (ax, h) in enumerate(zip(flat, HORIZONS)):
        r = full[(full["model_key"] == model) & (full["horizon"] == h)].dropna(subset=[metric])
        for rt, grp in r.groupby("region_type"):
            ax.scatter(grp["seqs_per_week"], grp[metric], s=70, alpha=0.8,
                       color=type_color.get(rt, COLORS.DARK), edgecolor="white",
                       linewidth=0.7, label=rt)
        ax.set_xscale("log")
        ax.set_title(f"h{h} ({h + 1}wk ahead)", fontsize=FS_PANEL)
        ax.tick_params(axis="both", labelsize=FS_TICK)
        ax.grid(True, alpha=0.3, linestyle="--")
        if i // 2 == 1:
            ax.set_xlabel("Avg sequences / week", fontsize=FS_AXLABEL)
        if i % 2 == 0:
            ax.set_ylabel(ylabel, fontsize=FS_AXLABEL)
    flat[0].legend(title="region level", fontsize=FS_LEGEND, title_fontsize=FS_LEGEND)
    save_figure(fig, out_dir, f"{stem}_{scope_slug}_{model}.pdf")
    plt.close(fig)


def _compare_scatter(full: pd.DataFrame, scope_slug: str, metric: str,
                     stem: str, ylabel: str, out_dir: Path) -> None:
    """VariantGNN vs Last per region: each region's two values plotted at its
    (shared) sequencing volume (no connecting lines)."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 13), sharey=True)
    flat = axes.flatten()
    for i, (ax, h) in enumerate(zip(flat, HORIZONS)):
        g = full[(full["model_key"] == "variantgnn") & (full["horizon"] == h)]
        l = full[(full["model_key"] == BASELINE) & (full["horizon"] == h)]
        pair = g[["region_type", "region_code", "seqs_per_week", metric]].merge(
            l[["region_type", "region_code", metric]],
            on=["region_type", "region_code"], suffixes=("_gnn", "_last")).dropna(
            subset=[f"{metric}_gnn", f"{metric}_last"])
        ax.scatter(pair["seqs_per_week"], pair[f"{metric}_last"], s=55, alpha=0.85,
                   color=COLORS.AMBER, edgecolor="white", linewidth=0.6, zorder=3, label="Last")
        ax.scatter(pair["seqs_per_week"], pair[f"{metric}_gnn"], s=55, alpha=0.85,
                   color=COLORS.BLUE, edgecolor="white", linewidth=0.6, zorder=3, label="VariantGNN")
        ax.set_xscale("log")
        ax.set_title(f"h{h} ({h + 1}wk ahead)", fontsize=FS_PANEL)
        ax.tick_params(axis="both", labelsize=FS_TICK)
        ax.grid(True, alpha=0.3, linestyle="--")
        if i // 2 == 1:
            ax.set_xlabel("Avg sequences / week", fontsize=FS_AXLABEL)
        if i % 2 == 0:
            ax.set_ylabel(ylabel, fontsize=FS_AXLABEL)
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS.BLUE,
                      markersize=11, label="VariantGNN"),
               Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS.AMBER,
                      markersize=11, label="Last")]
    flat[0].legend(handles=handles, fontsize=FS_LEGEND)
    save_figure(fig, out_dir, f"{stem}_{scope_slug}_gnn_vs_last.pdf")
    plt.close(fig)


def _ring_pairs(r: pd.DataFrame, metric: str) -> list[tuple]:
    """(x, y, colour) for each highlighted region present in this panel."""
    out = []
    for rt, code, _name, c in HIGHLIGHT_REGIONS:
        row = r[(r["region_type"] == rt) & (r["region_code"] == code)]
        if not row.empty and pd.notna(row[metric].iloc[0]):
            out.append((row["seqs_per_week"].iloc[0], row[metric].iloc[0], c))
    return out


def _draw_rings(ax, pairs: list[tuple], alpha: float = 0.3) -> None:
    for x, y, c in pairs:
        ax.scatter([x], [y], s=340, facecolors="none", edgecolors=c,
                   linewidths=3.0, alpha=alpha, zorder=6)


def _highlight_handles() -> list:
    return [Line2D([0], [0], marker="o", markerfacecolor="none", markeredgecolor=c,
                   markeredgewidth=2.5, linestyle="None", markersize=14, label=name)
            for _, _, name, c in HIGHLIGHT_REGIONS]


def _scatter_highlighted(full: pd.DataFrame, model: str, scope_slug: str, metric: str,
                         stem: str, ylabel: str, out_dir: Path) -> None:
    """Single-model scatter with the highlighted regions ringed; legend below."""
    type_color = {"ror": COLORS.BLUE, "state": COLORS.AMBER}
    fig, axes = plt.subplots(2, 2, figsize=(16, 14), sharey=True)
    flat = axes.flatten()
    for i, (ax, h) in enumerate(zip(flat, HORIZONS)):
        r = full[(full["model_key"] == model) & (full["horizon"] == h)].dropna(subset=[metric])
        for rt, grp in r.groupby("region_type"):
            ax.scatter(grp["seqs_per_week"], grp[metric], s=70, alpha=0.8,
                       color=type_color.get(rt, COLORS.DARK), edgecolor="white", linewidth=0.7)
        _draw_rings(ax, _ring_pairs(r, metric))
        ax.set_xscale("log")
        ax.set_title(f"h{h} ({h + 1}wk ahead)", fontsize=FS_PANEL)
        ax.tick_params(axis="both", labelsize=FS_TICK)
        ax.grid(True, alpha=0.3, linestyle="--")
        if i // 2 == 1:
            ax.set_xlabel("Avg sequences / week", fontsize=FS_AXLABEL)
        if i % 2 == 0:
            ax.set_ylabel(ylabel, fontsize=FS_AXLABEL)
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS.BLUE,
                      markersize=12, label="ror"),
               Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS.AMBER,
                      markersize=12, label="state")] + _highlight_handles()
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=3, fontsize=FS_LEGEND)
    save_figure(fig, out_dir, f"{stem}_{scope_slug}_{model}_highlighted.pdf")
    plt.close(fig)


def _corr_fit(ax, x: pd.Series, y: pd.Series, color) -> tuple | None:
    """Fit y ~ log10(x), draw the regression line, return (r, p) or None."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
    x, y = x[ok], y[ok]
    if x.size < 3:
        return None
    lx = np.log10(x)
    r, p = stats.pearsonr(lx, y)
    slope, intercept = np.polyfit(lx, y, 1)
    xline = np.array([lx.min(), lx.max()])
    ax.plot(10 ** xline, slope * xline + intercept, color=color,
            linewidth=2.5, alpha=0.7, zorder=5)
    return r, p


def _corr_box(ax, lines: list[str]) -> None:
    """Top-left annotation box holding one or more 'r=.., p=..' lines."""
    if not lines:
        return
    ax.text(0.03, 0.97, "\n".join(lines), transform=ax.transAxes,
            ha="left", va="top", fontsize=FS_TICK,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                      edgecolor=COLORS.DARK, alpha=0.85))


def _rp_txt(rp: tuple, prefix: str = "") -> str:
    r, p = rp
    p_txt = "p < 0.001" if p < 1e-3 else f"p = {p:.3f}"
    return f"{prefix}r = {r:.2f}, {p_txt}"


def _annotate_corr(ax, x: pd.Series, y: pd.Series) -> None:
    """Single-series fit line + Pearson r/p box (y vs log x)."""
    rp = _corr_fit(ax, x, y, COLORS.RED)
    if rp is not None:
        _corr_box(ax, [_rp_txt(rp).replace(", ", "\n")])


def _scatter_highlighted_corr(full: pd.DataFrame, model: str, scope_slug: str,
                              metric: str, stem: str, ylabel: str, out_dir: Path) -> None:
    """Highlighted single-model scatter with a Pearson-r (y vs log x) fit line."""
    type_color = {"ror": COLORS.BLUE, "state": COLORS.AMBER}
    fig, axes = plt.subplots(2, 2, figsize=(16, 14), sharey=True)
    flat = axes.flatten()
    for i, (ax, h) in enumerate(zip(flat, HORIZONS)):
        r = full[(full["model_key"] == model) & (full["horizon"] == h)].dropna(subset=[metric])
        for rt, grp in r.groupby("region_type"):
            ax.scatter(grp["seqs_per_week"], grp[metric], s=70, alpha=0.8,
                       color=type_color.get(rt, COLORS.DARK), edgecolor="white", linewidth=0.7)
        _draw_rings(ax, _ring_pairs(r, metric))
        _annotate_corr(ax, r["seqs_per_week"], r[metric])
        ax.set_xscale("log")
        ax.set_title(f"h{h} ({h + 1}wk ahead)", fontsize=FS_PANEL)
        ax.tick_params(axis="both", labelsize=FS_TICK)
        ax.grid(True, alpha=0.3, linestyle="--")
        if i // 2 == 1:
            ax.set_xlabel("Avg sequences / week", fontsize=FS_AXLABEL)
        if i % 2 == 0:
            ax.set_ylabel(ylabel, fontsize=FS_AXLABEL)
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS.BLUE,
                      markersize=12, label="ror"),
               Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS.AMBER,
                      markersize=12, label="state"),
               Line2D([0], [0], color=COLORS.RED, linewidth=2.5,
                      label="Pearson fit (y vs log x)")] + _highlight_handles()
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=3, fontsize=FS_LEGEND)
    save_figure(fig, out_dir, f"{stem}_{scope_slug}_{model}_highlighted_corr.pdf")
    plt.close(fig)


def _compare_highlighted(full: pd.DataFrame, scope_slug: str, metric: str,
                         stem: str, ylabel: str, out_dir: Path) -> None:
    """GNN vs Last per region, NO connecting lines, highlighted regions ringed
    (both their GNN and Last dots); legend below the plot."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 14), sharey=True)
    flat = axes.flatten()
    for i, (ax, h) in enumerate(zip(flat, HORIZONS)):
        g = full[(full["model_key"] == "variantgnn") & (full["horizon"] == h)]
        l = full[(full["model_key"] == BASELINE) & (full["horizon"] == h)]
        pair = g[["region_type", "region_code", "seqs_per_week", metric]].merge(
            l[["region_type", "region_code", metric]],
            on=["region_type", "region_code"], suffixes=("_gnn", "_last")).dropna(
            subset=[f"{metric}_gnn", f"{metric}_last"])
        ax.scatter(pair["seqs_per_week"], pair[f"{metric}_last"], s=55, alpha=0.85,
                   color=COLORS.AMBER, edgecolor="white", linewidth=0.6, zorder=3, label="Last")
        ax.scatter(pair["seqs_per_week"], pair[f"{metric}_gnn"], s=55, alpha=0.85,
                   color=COLORS.BLUE, edgecolor="white", linewidth=0.6, zorder=3, label="VariantGNN")
        rings = []
        for rt, code, _name, c in HIGHLIGHT_REGIONS:
            row = pair[(pair["region_type"] == rt) & (pair["region_code"] == code)]
            if not row.empty:
                x = row["seqs_per_week"].iloc[0]
                rings += [(x, row[f"{metric}_last"].iloc[0], c),
                          (x, row[f"{metric}_gnn"].iloc[0], c)]
        _draw_rings(ax, rings)
        ax.set_xscale("log")
        ax.set_title(f"h{h} ({h + 1}wk ahead)", fontsize=FS_PANEL)
        ax.tick_params(axis="both", labelsize=FS_TICK)
        ax.grid(True, alpha=0.3, linestyle="--")
        if i // 2 == 1:
            ax.set_xlabel("Avg sequences / week", fontsize=FS_AXLABEL)
        if i % 2 == 0:
            ax.set_ylabel(ylabel, fontsize=FS_AXLABEL)
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS.BLUE,
                      markersize=12, label="VariantGNN"),
               Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS.AMBER,
                      markersize=12, label="Last")] + _highlight_handles()
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=3, fontsize=FS_LEGEND)
    save_figure(fig, out_dir, f"{stem}_{scope_slug}_gnn_vs_last_highlighted.pdf")
    plt.close(fig)


def _compare_highlighted_corr(full: pd.DataFrame, scope_slug: str, metric: str,
                              stem: str, ylabel: str, out_dir: Path) -> None:
    """GNN-vs-Last highlighted scatter with a Pearson-r (y vs log x) fit line and
    r/p per series (GNN and Last), highlighted regions ringed."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 14), sharey=True)
    flat = axes.flatten()
    for i, (ax, h) in enumerate(zip(flat, HORIZONS)):
        g = full[(full["model_key"] == "variantgnn") & (full["horizon"] == h)]
        l = full[(full["model_key"] == BASELINE) & (full["horizon"] == h)]
        pair = g[["region_type", "region_code", "seqs_per_week", metric]].merge(
            l[["region_type", "region_code", metric]],
            on=["region_type", "region_code"], suffixes=("_gnn", "_last")).dropna(
            subset=[f"{metric}_gnn", f"{metric}_last"])
        ax.scatter(pair["seqs_per_week"], pair[f"{metric}_last"], s=55, alpha=0.85,
                   color=COLORS.AMBER, edgecolor="white", linewidth=0.6, zorder=3, label="Last")
        ax.scatter(pair["seqs_per_week"], pair[f"{metric}_gnn"], s=55, alpha=0.85,
                   color=COLORS.BLUE, edgecolor="white", linewidth=0.6, zorder=3, label="VariantGNN")
        rings = []
        for rt, code, _name, c in HIGHLIGHT_REGIONS:
            row = pair[(pair["region_type"] == rt) & (pair["region_code"] == code)]
            if not row.empty:
                x = row["seqs_per_week"].iloc[0]
                rings += [(x, row[f"{metric}_last"].iloc[0], c),
                          (x, row[f"{metric}_gnn"].iloc[0], c)]
        _draw_rings(ax, rings)
        rp_gnn = _corr_fit(ax, pair["seqs_per_week"], pair[f"{metric}_gnn"], COLORS.BLUE)
        rp_last = _corr_fit(ax, pair["seqs_per_week"], pair[f"{metric}_last"], COLORS.AMBER)
        box = []
        if rp_gnn is not None:
            box.append(_rp_txt(rp_gnn, "VariantGNN: "))
        if rp_last is not None:
            box.append(_rp_txt(rp_last, "Last: "))
        _corr_box(ax, box)
        ax.set_xscale("log")
        ax.set_title(f"h{h} ({h + 1}wk ahead)", fontsize=FS_PANEL)
        ax.tick_params(axis="both", labelsize=FS_TICK)
        ax.grid(True, alpha=0.3, linestyle="--")
        if i // 2 == 1:
            ax.set_xlabel("Avg sequences / week", fontsize=FS_AXLABEL)
        if i % 2 == 0:
            ax.set_ylabel(ylabel, fontsize=FS_AXLABEL)
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS.BLUE,
                      markersize=12, label="VariantGNN"),
               Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS.AMBER,
                      markersize=12, label="Last"),
               Line2D([0], [0], color=COLORS.BLUE, linewidth=2.5, alpha=0.7,
                      label="Pearson fit (y vs log x)")] + _highlight_handles()
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.01),
               ncol=3, fontsize=FS_LEGEND)
    save_figure(fig, out_dir, f"{stem}_{scope_slug}_gnn_vs_last_highlighted_corr.pdf")
    plt.close(fig)


def _metric_csv(everything: pd.DataFrame, metric: str, stem: str, out_dir: Path) -> Path:
    """One CSV per metric: the values behind that metric's scatters + sequences."""
    cols = ["scope", "model_key", "horizon", "region_type", "region_code",
            "region_name", metric, "seqs_per_week"]
    path = out_dir / f"{stem}.csv"
    (everything[cols].dropna(subset=[metric])
        .sort_values(["scope", "model_key", "horizon", metric],
                     ascending=[True, True, True, False])
        .to_csv(path, index=False))
    return path


def _metric_md(everything: pd.DataFrame, scope_order: list[tuple[str, str]],
               metric: str, stem: str, label: str, out_dir: Path) -> Path:
    """One markdown per metric: best/worst regions by that metric, with sequences."""
    lines = [f"# {label} by region — no_filter", "",
             f"Regions ranked by **{label}** (top/bottom {TOP_N}) per scope, model and "
             "horizon, with each region's average weekly sequencing volume. Each region "
             "is used at its own graph aggregation level (ror / state).", ""]
    hdr = (f"| rank | region | name | {label} | seqs/wk |\n"
           "|---|---|---|---|---|")

    def _fmt(x):
        return f"{x:.3f}" if pd.notna(x) else "—"

    def _table(r: pd.DataFrame, ascending: bool) -> list[str]:
        rr = r.sort_values(metric, ascending=ascending).head(TOP_N)
        out = [hdr]
        for i, (_, row) in enumerate(rr.iterrows(), start=1):
            name = row.get("region_name")
            out.append(f"| {i} | {row['region_type']}:{int(row['region_code'])} | "
                       f"{name if pd.notna(name) else '—'} | {_fmt(row[metric])} | "
                       f"{row['seqs_per_week']:.1f} |")
        return out

    for slug, title in scope_order:
        sub = everything[(everything["scope"] == slug)].dropna(subset=[metric])
        if sub.empty:
            continue
        lines += [f"## {title}", ""]
        for model in _models_for(metric):
            lines += [f"### {MODEL_DISPLAY[model]}", ""]
            for h in HORIZONS:
                r = sub[(sub["model_key"] == model) & (sub["horizon"] == h)]
                if r.empty:
                    continue
                lines += [f"#### h{h} ({h + 1}wk ahead)", "", f"**Highest {TOP_N}:**"]
                lines += _table(r, ascending=False)
                lines += ["", f"**Lowest {TOP_N}:**"]
                lines += _table(r, ascending=True)
                lines += [""]
    path = out_dir / f"{stem}.md"
    path.write_text("\n".join(lines))
    return path


def main() -> list[Path]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_style()
    phases = load_main_phases()

    conf = load_variant_confusion()
    if conf.empty:
        logger.warning("No variant confusion data; skipping metric-vs-sequences.")
        return []
    conf = conf.copy()
    conf["phase"] = _assign_phase(conf, phases)
    reg_all = load_regions().copy()
    reg_all["target_date"] = pd.to_datetime(reg_all["target_date"])
    reg_all["phase"] = _assign_phase(reg_all, phases)      # real labels for top-N lookup

    seq_raw = {"ror": vd.load_ror_data(), "state": vd.load_state_data()}
    names = _region_names(seq_raw)

    overall_start = min(pd.Timestamp(p["start"]) for p in phases)
    overall_end = max(pd.Timestamp(p["end"]) for p in phases)
    scopes: list[tuple[str, str, str | None, tuple]] = []
    for p in phases:
        scopes.append((f"phase{p['phase']}", f"phase {p['phase']}", f"Phase {p['phase']}",
                       (pd.Timestamp(p["start"]), pd.Timestamp(p["end"]))))
    scopes.append(("overall", "overall (all phases)", None, (overall_start, overall_end)))

    # Rebuild the tree from scratch so renamed/relocated files never linger.
    if BASE_OUT.exists():
        shutil.rmtree(BASE_OUT)

    written: list[Path] = []
    for var_prefix, var_folder in WVAR_SCOPES:
        out_dir = BASE_OUT / var_folder
        out_dir.mkdir(parents=True, exist_ok=True)
        include_micro = var_prefix == ""
        metric_defs = (MICRO_METRICS + WEIGHTED_METRICS) if include_micro else WEIGHTED_METRICS

        all_frames, scope_order = [], []
        for slug, title, phase_label, window in scopes:
            start, end = window
            conf_sub = (conf[conf["phase"] != "—"] if phase_label is None
                        else conf[conf["phase"] == phase_label])
            reg_win = reg_all[(reg_all["target_date"] >= start)
                              & (reg_all["target_date"] < end) & (reg_all["phase"] != "—")]
            seqs = _weekly_sequences(seq_raw, start, end)
            full = _scope_frame(conf_sub, reg_win, seqs, var_prefix, include_micro)
            if full.empty:
                continue
            full = full.merge(names, on=["region_type", "region_code"], how="left")
            full.insert(0, "scope", slug)
            all_frames.append(full)
            scope_order.append((slug, title))
            for metric, stem, ylabel in metric_defs:
                for model in _models_for(metric):
                    _scatter(full, model, slug, metric, stem, ylabel, out_dir)
                    written.append(out_dir / f"{stem}_{slug}_{model}.pdf")
                if metric in PERSISTENCE_METRICS:
                    _compare_scatter(full, slug, metric, stem, ylabel, out_dir)
                    written.append(out_dir / f"{stem}_{slug}_gnn_vs_last.pdf")
                # Region-highlighted variants of the weighted metrics (overall scope).
                if slug == "overall" and metric == "weighted_f1":
                    _compare_highlighted(full, slug, metric, stem, ylabel, out_dir)
                    _compare_highlighted_corr(full, slug, metric, stem, ylabel, out_dir)
                elif slug == "overall" and metric == "weighted_ft_f1":
                    _scatter_highlighted(full, "variantgnn", slug, metric, stem, ylabel, out_dir)
                    _scatter_highlighted_corr(full, "variantgnn", slug, metric, stem, ylabel, out_dir)

        if not all_frames:
            continue
        everything = pd.concat(all_frames, ignore_index=True)
        base_cols = ["scope", "model_key", "horizon", "region_type", "region_code",
                     "region_name"]
        extra = (["ft_tp", "ft_fp", "ft_fn", "ft_precision", "ft_recall", "ft_f1",
                  "overall_f1"] if include_micro else [])
        combined = [c for c in base_cols + extra
                    + ["weighted_ft_f1", "weighted_f1", "seqs_per_week"]
                    if c in everything.columns]
        everything[combined].to_csv(out_dir / "metric_vs_sequences_all.csv", index=False)
        for metric, stem, label in metric_defs:
            _metric_csv(everything, metric, stem, out_dir)
            _metric_md(everything, scope_order, metric, stem, label, out_dir)
        logger.info("%s: %d metrics over scopes %s", var_folder, len(metric_defs),
                    [s for s, _ in scope_order])

    logger.info("Done: %d metric-vs-sequences scatters under %s", len(written), BASE_OUT)
    return written


if __name__ == "__main__":
    main()
