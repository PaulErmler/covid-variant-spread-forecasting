"""
Regional decomposition of national variant development.

For each of the three biggest variants (top-3 by national total sequence
count), produce a two-row figure:
  - top:    one line per region, weekly variant proportion
  - bottom: one line per region, weekly newly_infected_7d_sum_norm

Phase backdrop (alternating bi-grey shading + labels) matches the national
variant_development_national_phases plot.

Two granularities are produced:
  1. state-level   (16 Bundesländer)            -> state_variant_development/
  2. SPR/ROR-level (BW + RLP + SL + NRW only)   -> spr_variant_development/

Each figure is saved as both PDF and PNG by save_figure().
"""

import sys
from datetime import datetime
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from config import (
    GRAPH_END_DATE,
    GRAPH_START_DATE,
    REGION_FEATURES_OUTPUT_PATH,
    ROR_REGION_FEATURES_OUTPUT_FILENAME,
    STATE_REGION_FEATURES_OUTPUT_FILENAME,
    IMAGES_BASE_PATH,
)
from visualisations_and_calculations.dataset_analysis.variant_development_visualisation import (
    _apply_enhanced_style,
    _draw_phase_spans,
    _load_main_phases,
    _yearweek_to_date,
    get_top_variants,
    load_country_data,
    load_ror_data,
    load_state_data,
)
from visualisations_and_calculations.common.states import (
    SOUTH_STATES,
    SOUTH_STATE_BASE_COLOR,
    SOUTH_STATE_CMAP,
    TOP_SEQ_STATES,
    TOP_SEQ_STATE_BASE_COLOR,
    TOP_SEQ_STATE_CMAP,
    WEST_STATES,
    WEST_STATE_BASE_COLOR,
    WEST_STATE_CMAP,
)
from visualisations_and_calculations.common.state_names import to_english_state
from visualisations_and_calculations.common.style import (
    COLORS,
    FONT,
    GRID_ALPHA,
    apply_style,
    categorical,
    save_figure,
)

apply_style()

# Output directories
REGIONAL_BASE = IMAGES_BASE_PATH / "dataset_analysis" / "regional_differences"
STATE_OUTPUT_DIR = REGIONAL_BASE / "state_variant_development"
SPR_OUTPUT_DIR = REGIONAL_BASE / "spr_variant_development"

TOP_N = 4


# Data loading

def load_state_cases_norm() -> pd.DataFrame:
    """Per-state weekly cases per 100k inhabitants (newly_infected_7d_sum_norm).

    Returns columns: state_id, week, date, cases_norm.
    """
    path = REGION_FEATURES_OUTPUT_PATH / STATE_REGION_FEATURES_OUTPUT_FILENAME
    df = pd.read_csv(
        path,
        usecols=["state_id", "isSunday", "year-week", "newly_infected_7d_sum_norm"],
    )
    df = df[df["isSunday"] == 1].copy()
    df = df.rename(columns={
        "year-week": "week",
        "newly_infected_7d_sum_norm": "cases_norm",
    })
    df = df[(df["week"] >= GRAPH_START_DATE) & (df["week"] <= GRAPH_END_DATE)]
    df["date"] = df["week"].apply(_yearweek_to_date)
    return (
        df[["state_id", "week", "date", "cases_norm"]]
        .sort_values(["state_id", "date"])
        .reset_index(drop=True)
    )


def load_ror_populations() -> dict[int, float]:
    """Return a mapping ROR_CODE -> total_pop for each SPR."""
    path = REGION_FEATURES_OUTPUT_PATH / ROR_REGION_FEATURES_OUTPUT_FILENAME
    df = pd.read_csv(path, usecols=["ROR_CODE", "total_pop"])
    return df.drop_duplicates().set_index("ROR_CODE")["total_pop"].to_dict()


def load_ror_cases_norm() -> pd.DataFrame:
    """Per-SPR weekly cases per 100k inhabitants.

    Returns columns: ror_code, week, date, cases_norm.
    """
    path = REGION_FEATURES_OUTPUT_PATH / ROR_REGION_FEATURES_OUTPUT_FILENAME
    df = pd.read_csv(
        path,
        usecols=["ROR_CODE", "isSunday", "year-week", "newly_infected_7d_sum_norm"],
    )
    df = df[df["isSunday"] == 1].copy()
    df = df.rename(columns={
        "ROR_CODE": "ror_code",
        "year-week": "week",
        "newly_infected_7d_sum_norm": "cases_norm",
    })
    df = df[(df["week"] >= GRAPH_START_DATE) & (df["week"] <= GRAPH_END_DATE)]
    df["date"] = df["week"].apply(_yearweek_to_date)
    return (
        df[["ror_code", "week", "date", "cases_norm"]]
        .sort_values(["ror_code", "date"])
        .reset_index(drop=True)
    )


# Proportion computation

def compute_proportions(
    df: pd.DataFrame, region_col: str, variant: str,
) -> pd.DataFrame:
    """Return a (region × date) wide DataFrame of variant proportion.

    For each (region, week): proportion = count(variant) / total_count(week).
    Weeks with zero total sequences become NaN (gap in the line) rather than
    spuriously zero.
    """
    weekly_total = (
        df.groupby([region_col, "date"])["count"]
        .sum()
        .rename("total")
        .reset_index()
    )
    variant_only = df[df["lineage"] == variant][[region_col, "date", "count"]]
    merged = weekly_total.merge(variant_only, on=[region_col, "date"], how="left")
    merged["count"] = merged["count"].fillna(0)
    merged["proportion"] = np.where(
        merged["total"] > 0, merged["count"] / merged["total"], np.nan,
    )
    return merged.pivot(
        index="date", columns=region_col, values="proportion"
    ).sort_index()


# Colour assignment

def state_colors(state_ids: list[int]) -> dict[int, tuple]:
    """Distinct palette colour per state."""
    palette = categorical(len(state_ids))
    return {sid: palette[i] for i, sid in enumerate(sorted(state_ids))}


def spr_colors(
    state_to_rors: dict[int, list[int]],
    *,
    mode: Literal["grey", "state"] = "grey",
    state_cmap: dict[int, str] | None = None,
    grey: str = COLORS.NEUTRAL,
) -> dict[int, tuple]:
    """Map every SPR (ROR_CODE) to a line colour.

    *mode="grey"* (default): all SPRs share a single neutral grey, putting
    visual emphasis on the bold pop-weighted state-average overlay.
    *mode="state"*: every SPR of a given state takes a light shade of that
    state's sequential cmap (legacy behaviour). Requires *state_cmap*.
    """
    out: dict[int, tuple] = {}
    if mode == "grey":
        grey_rgba = plt.matplotlib.colors.to_rgba(grey)
        for rors in state_to_rors.values():
            for ror in rors:
                out[ror] = grey_rgba
        return out
    if state_cmap is None:
        raise ValueError("mode='state' requires state_cmap to be provided")
    for state_id, rors in state_to_rors.items():
        light = plt.get_cmap(state_cmap[state_id])(0.55)
        for ror in rors:
            out[ror] = light
    return out


def population_weighted_state_average(
    pivot: pd.DataFrame,
    state_to_rors: dict[int, list[int]],
    populations: dict[int, float],
) -> pd.DataFrame:
    """Per-state population-weighted mean across SPRs.

    *pivot*: index=date, columns=ror_code, values=proportion or cases_norm.
    Returns: index=date, columns=state_id, values=weighted mean.
    NaN cells are excluded from both numerator and denominator so a missing
    SPR week does not zero-out the state average.
    """
    out: dict[int, np.ndarray] = {}
    for state_id, rors in state_to_rors.items():
        cols = [r for r in rors if r in pivot.columns]
        if not cols:
            continue
        weights = np.array([populations.get(r, 0.0) for r in cols], dtype=float)
        if weights.sum() == 0:
            continue
        values = pivot[cols].to_numpy(dtype=float)
        w = np.broadcast_to(weights, values.shape)
        mask = ~np.isnan(values)
        num = np.where(mask, values * w, 0.0).sum(axis=1)
        den = np.where(mask, w, 0.0).sum(axis=1)
        avg = np.full_like(num, np.nan, dtype=float)
        np.divide(num, den, out=avg, where=den > 0)
        out[state_id] = avg
    return pd.DataFrame(out, index=pivot.index)


# Plotting

def _format_date_axis(ax: plt.Axes) -> None:
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator())


def _plot_lines(
    ax: plt.Axes,
    pivot: pd.DataFrame,
    label_map: dict[int, str],
    color_map: dict[int, tuple],
    *,
    linewidth: float = 1.2,
    alpha: float = 0.85,
) -> None:
    """Plot one line per column of *pivot*, in *label_map* order."""
    for region_id in pivot.columns:
        if region_id not in label_map:
            continue
        ax.plot(
            pivot.index, pivot[region_id].values,
            color=color_map[region_id],
            linewidth=linewidth, alpha=alpha,
            label=label_map[region_id],
        )


def _state_legend_handles(
    state_meta: dict[int, tuple[str, list[int]]],
    state_base_color: dict[int, str],
    *,
    linewidth: float = 2.0,
) -> list:
    """Build legend handles for SPR plot — one per state, parent-state colour."""
    handles = []
    for state_id, (name, _rors) in state_meta.items():
        handles.append(Line2D(
            [0], [0],
            color=state_base_color[state_id],
            linewidth=linewidth,
            label=to_english_state(name),
        ))
    return handles


def _plot_state_averages(
    ax: plt.Axes,
    pivot: pd.DataFrame,
    color_map: dict[int, tuple],
    *,
    linewidth: float = 1.5,
    alpha: float = 1.0,
) -> None:
    """Overlay one bold line per state (population-weighted average)."""
    for state_id in pivot.columns:
        ax.plot(
            pivot.index, pivot[state_id].values,
            color=color_map[state_id],
            linewidth=linewidth, alpha=alpha,
            zorder=5,
        )


def plot_regional_variant_development(
    prop_pivot: pd.DataFrame,
    cases_pivot: pd.DataFrame,
    *,
    variant: str,
    label_map: dict[int, str],
    color_map: dict[int, tuple],
    output_dir: Path,
    output_filename: str,
    title: str,
    legend_title: str,
    legend_handles: list | None = None,
    legend_ncols: int = 1,
    line_alpha: float = 0.85,
    state_avg_prop: pd.DataFrame | None = None,
    state_avg_cases: pd.DataFrame | None = None,
    state_avg_color_map: dict[int, tuple] | None = None,
    state_avg_linewidth: float = 1.5,
    figsize: tuple = (16, 10),
) -> Path:
    """Two-row figure: variant proportion (top) + cases_norm (bottom).

    If *state_avg_prop* / *state_avg_cases* are provided (with
    *state_avg_color_map*), they are overlaid as bold lines on top of the
    fainter per-region lines.
    """
    phases = _load_main_phases()
    x_min = _yearweek_to_date(GRAPH_START_DATE)
    x_max = _yearweek_to_date(GRAPH_END_DATE)

    fig, (ax_main, ax_cases) = plt.subplots(
        2, 1, figsize=figsize, sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.3]},
    )

    # Top: proportion lines
    _plot_lines(ax_main, prop_pivot, label_map, color_map, alpha=line_alpha)
    if state_avg_prop is not None and state_avg_color_map is not None:
        _plot_state_averages(ax_main, state_avg_prop, state_avg_color_map,
                             linewidth=state_avg_linewidth)
    ax_main.set_ylim(0, 1.0)
    ax_main.set_ylabel(f"Proportion of {variant}",
                       fontsize=FONT.AXIS_LABEL)
    ax_main.set_title(title, fontsize=FONT.TITLE_LARGE, pad=12)
    _apply_enhanced_style(ax_main)
    _draw_phase_spans(ax_main, phases, x_min=x_min, x_max=x_max, draw_labels=True)
    ax_main.tick_params(axis="x", labelbottom=False)

    # Bottom: cases_norm lines
    _plot_lines(ax_cases, cases_pivot, label_map, color_map, alpha=line_alpha)
    if state_avg_cases is not None and state_avg_color_map is not None:
        _plot_state_averages(ax_cases, state_avg_cases, state_avg_color_map,
                             linewidth=state_avg_linewidth)
    cases_max = float(np.nanmax(cases_pivot.values)) if cases_pivot.size else 1.0
    ax_cases.set_ylim(0, cases_max * 1.05)
    ax_cases.set_ylabel("Weekly new infections\n(per 100k, normalised)",
                        fontsize=FONT.AXIS_LABEL)
    ax_cases.set_xlabel("Date", fontsize=FONT.AXIS_LABEL)
    _apply_enhanced_style(ax_cases)
    _draw_phase_spans(ax_cases, phases, x_min=x_min, x_max=x_max, draw_labels=False)

    ax_cases.set_xlim(x_min, x_max)
    _format_date_axis(ax_cases)
    plt.setp(ax_cases.get_xticklabels(), rotation=0, ha="center",
             fontsize=FONT.TICK_NORMAL)

    # Legend (right margin, may be tall)
    handles_for_legend = legend_handles if legend_handles is not None else None
    if handles_for_legend is None:
        leg = ax_main.legend(
            title=legend_title,
            loc="center left", bbox_to_anchor=(1.01, 0.5),
            fontsize=FONT.LEGEND, title_fontsize=FONT.LEGEND,
            ncols=legend_ncols, frameon=True,
        )
    else:
        leg = ax_main.legend(
            handles=handles_for_legend,
            title=legend_title,
            loc="center left", bbox_to_anchor=(1.01, 0.5),
            fontsize=FONT.LEGEND, title_fontsize=FONT.LEGEND,
            ncols=legend_ncols, frameon=True,
        )
    leg.get_frame().set_alpha(0.9)

    fig.tight_layout(rect=(0, 0, 0.86, 1))
    return save_figure(fig, output_dir, output_filename)


def plot_combined_regional_variant_development(
    prop_pivots: dict[str, pd.DataFrame],
    cases_pivot: pd.DataFrame,
    *,
    variants: list[str],
    label_map: dict[int, str],
    color_map: dict[int, tuple],
    output_dir: Path,
    output_filename: str,
    legend_title: str,
    legend_handles: list | None = None,
    legend_ncols: int = 1,
    line_alpha: float = 1.0,
    line_width: float = 1.2,
    state_avg_props: dict[str, pd.DataFrame] | None = None,
    state_avg_cases: pd.DataFrame | None = None,
    state_avg_color_map: dict[int, tuple] | None = None,
    state_avg_linewidth: float = 1.5,
    figsize: tuple = (9, 13),
) -> Path:
    """Combined figure: one row per variant proportion + a row for cases_norm.

    Phase shading is drawn behind every subplot; phase labels are placed only
    on the first variant subplot to avoid repetition.
    """
    phases = _load_main_phases()
    x_min = _yearweek_to_date(GRAPH_START_DATE)
    x_max = _yearweek_to_date(GRAPH_END_DATE)

    n_variants = len(variants)
    height_ratios = [1.0] * n_variants + [1.3]
    fig, axes = plt.subplots(
        n_variants + 1, 1, figsize=figsize, sharex=True,
        gridspec_kw={"height_ratios": height_ratios},
    )
    variant_axes = list(axes[:n_variants])
    ax_cases = axes[-1]

    # Variant proportion subplots
    for i, (variant, ax) in enumerate(zip(variants, variant_axes)):
        prop_pivot = prop_pivots[variant]
        _plot_lines(ax, prop_pivot, label_map, color_map,
                    linewidth=line_width, alpha=line_alpha)
        if state_avg_props is not None and state_avg_color_map is not None:
            _plot_state_averages(ax, state_avg_props[variant], state_avg_color_map,
                                 linewidth=state_avg_linewidth)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel(f"Proportion of\n{variant}",
                      fontsize=FONT.AXIS_LABEL)
        _apply_enhanced_style(ax)
        _draw_phase_spans(ax, phases, x_min=x_min, x_max=x_max, draw_labels=(i == 0))
        ax.tick_params(axis="x", labelbottom=False)

    # Cases subplot
    _plot_lines(ax_cases, cases_pivot, label_map, color_map,
                linewidth=line_width, alpha=line_alpha)
    if state_avg_cases is not None and state_avg_color_map is not None:
        _plot_state_averages(ax_cases, state_avg_cases, state_avg_color_map,
                             linewidth=state_avg_linewidth)
    cases_max = float(np.nanmax(cases_pivot.values)) if cases_pivot.size else 1.0
    ax_cases.set_ylim(0, cases_max * 1.05)
    ax_cases.set_ylabel("Weekly new infections\n(per 100k, normalised)",
                        fontsize=FONT.AXIS_LABEL)
    ax_cases.set_xlabel("Date", fontsize=FONT.AXIS_LABEL)
    _apply_enhanced_style(ax_cases)
    _draw_phase_spans(ax_cases, phases, x_min=x_min, x_max=x_max, draw_labels=False)

    ax_cases.set_xlim(x_min, x_max)
    _format_date_axis(ax_cases)
    plt.setp(ax_cases.get_xticklabels(), rotation=0, ha="center",
             fontsize=FONT.TICK_NORMAL)

    # Panel labels (a, b, c, …) on the right of each panel, top → bottom
    for label, ax in zip("abcdefghijklmnopqrstuvwxyz", axes):
        ax.text(
            0.985, 0.94, label,
            transform=ax.transAxes, ha="right", va="top",
            fontsize=FONT.TITLE_MEDIUM, fontweight="bold",
        )

    # Legend below the plots, centred horizontally
    if legend_handles is None:
        handles, labels = variant_axes[0].get_legend_handles_labels()
    else:
        handles = legend_handles
        labels = [h.get_label() for h in handles]
    leg = fig.legend(
        handles, labels,
        title=legend_title,
        loc="lower center", bbox_to_anchor=(0.5, 0.0),
        fontsize=FONT.LEGEND, title_fontsize=FONT.LEGEND,
        ncols=legend_ncols, frameon=True,
    )
    leg.get_frame().set_alpha(0.9)

    # Reserve enough bottom margin for the legend (scales roughly with rows).
    legend_rows = max(1, int(np.ceil(len(handles) / max(legend_ncols, 1))))
    bottom_margin = min(0.06 + 0.022 * legend_rows, 0.30)
    fig.tight_layout(rect=(0, bottom_margin, 1, 1))
    return save_figure(fig, output_dir, output_filename)


# Orchestration

def _safe_filename(variant: str) -> str:
    return variant.replace(".", "_").replace("/", "_")


def run_state_plots(top_variants: list[str]) -> None:
    print("Loading state-level variant data …")
    state_df = load_state_data()
    print("Loading state-level cases (newly_infected_7d_sum_norm) …")
    cases_df = load_state_cases_norm()

    state_id_to_name = (
        state_df.drop_duplicates("region")
        .set_index("region")["region_name"].to_dict()
    )
    state_ids = sorted(state_id_to_name.keys())
    color_map = state_colors(state_ids)
    label_map = {sid: to_english_state(state_id_to_name[sid]) for sid in state_ids}

    cases_pivot_full = cases_df.pivot(
        index="date", columns="state_id", values="cases_norm"
    ).sort_index()

    prop_pivots: dict[str, pd.DataFrame] = {}
    for variant in top_variants:
        print(f"  Plotting state-level: {variant} …")
        prop_pivot = compute_proportions(state_df, region_col="region", variant=variant)
        prop_pivot = prop_pivot.reindex(columns=state_ids)
        prop_pivots[variant] = prop_pivot
        cases_pivot = cases_pivot_full.reindex(columns=state_ids)
        plot_regional_variant_development(
            prop_pivot, cases_pivot,
            variant=variant,
            label_map=label_map,
            color_map=color_map,
            output_dir=STATE_OUTPUT_DIR,
            output_filename=f"variant_development_state_{_safe_filename(variant)}.pdf",
            title=f"Regional development of {variant} — by state",
            legend_title="State",
            legend_ncols=1,
        )

    print(f"  Plotting state-level: combined ({len(top_variants)} variants + cases) …")
    cases_pivot = cases_pivot_full.reindex(columns=state_ids)
    plot_combined_regional_variant_development(
        prop_pivots, cases_pivot,
        variants=top_variants,
        label_map=label_map,
        color_map=color_map,
        output_dir=STATE_OUTPUT_DIR,
        output_filename="variant_development_state_combined.pdf",
        legend_title="State",
        legend_ncols=4,
        line_width=1.6,
        line_alpha=1.0,
    )


def run_spr_plots(
    top_variants: list[str],
    *,
    state_meta: dict[int, tuple[str, list[int]]],
    state_base_color: dict[int, str],
    state_cmap: dict[int, str],
    filename_suffix: str,
    title_scope: str,
    spr_line_color_mode: Literal["grey", "state"] = "grey",
    spr_line_alpha: float = 1.0,
    state_avg_linewidth: float = 1.5,
) -> None:
    """Generate SPR-level plots restricted to the SPRs of *state_meta*.

    *filename_suffix* selects the output stem (e.g. ``"spr_west"`` →
    ``variant_development_spr_west_<variant>.pdf``).  *title_scope* is the
    parenthetical state list shown in the title (e.g. ``"BW, RLP, SL, NRW"``).
    *spr_line_color_mode* selects whether the per-SPR lines share a single
    grey tone (``"grey"``) or take a light tint of their parent state's
    cmap (``"state"``).
    """
    print(f"Loading SPR-level variant data ({title_scope}) …")
    ror_df = load_ror_data()
    print("Loading SPR-level cases (newly_infected_7d_sum_norm) …")
    cases_df = load_ror_cases_norm()
    print("Loading SPR populations …")
    populations = load_ror_populations()

    state_to_rors = {sid: rors for sid, (_name, rors) in state_meta.items()}
    selected_rors = sorted(r for rs in state_to_rors.values() for r in rs)

    ror_df = ror_df[ror_df["region"].isin(selected_rors)].copy()
    cases_df = cases_df[cases_df["ror_code"].isin(selected_rors)].copy()

    ror_id_to_name = (
        ror_df.drop_duplicates("region")
        .set_index("region")["region_name"].to_dict()
    )
    color_map = spr_colors(
        state_to_rors,
        mode=spr_line_color_mode,
        state_cmap=state_cmap,
    )
    label_map = {ror: ror_id_to_name.get(ror, str(ror)) for ror in selected_rors}

    cases_pivot_full = cases_df.pivot(
        index="date", columns="ror_code", values="cases_norm"
    ).sort_index()

    state_avg_cases = population_weighted_state_average(
        cases_pivot_full, state_to_rors, populations,
    )

    legend_handles = _state_legend_handles(state_meta, state_base_color)
    legend_ncols = min(len(state_meta), 4)

    prop_pivots: dict[str, pd.DataFrame] = {}
    state_avg_props: dict[str, pd.DataFrame] = {}
    for variant in top_variants:
        print(f"  Plotting SPR-level ({title_scope}): {variant} …")
        prop_pivot = compute_proportions(ror_df, region_col="region", variant=variant)
        prop_pivot = prop_pivot.reindex(columns=selected_rors)
        prop_pivots[variant] = prop_pivot
        cases_pivot = cases_pivot_full.reindex(columns=selected_rors)
        state_avg_prop = population_weighted_state_average(
            prop_pivot, state_to_rors, populations,
        )
        state_avg_props[variant] = state_avg_prop
        plot_regional_variant_development(
            prop_pivot, cases_pivot,
            variant=variant,
            label_map=label_map,
            color_map=color_map,
            output_dir=SPR_OUTPUT_DIR,
            output_filename=f"variant_development_{filename_suffix}_{_safe_filename(variant)}.pdf",
            title=(
                f"Regional development of {variant} — "
                f"by SPR ({title_scope})"
            ),
            legend_title="State (pop.-weighted avg)",
            legend_handles=legend_handles,
            legend_ncols=1,
            line_alpha=spr_line_alpha,
            state_avg_prop=state_avg_prop,
            state_avg_cases=state_avg_cases,
            state_avg_color_map=state_base_color,
            state_avg_linewidth=state_avg_linewidth,
        )

    print(f"  Plotting SPR-level ({title_scope}): combined ({len(top_variants)} variants + cases) …")
    cases_pivot = cases_pivot_full.reindex(columns=selected_rors)
    plot_combined_regional_variant_development(
        prop_pivots, cases_pivot,
        variants=top_variants,
        label_map=label_map,
        color_map=color_map,
        output_dir=SPR_OUTPUT_DIR,
        output_filename=f"variant_development_{filename_suffix}_combined.pdf",
        legend_title="State (pop.-weighted avg)",
        legend_handles=legend_handles,
        legend_ncols=legend_ncols,
        line_alpha=spr_line_alpha,
        state_avg_props=state_avg_props,
        state_avg_cases=state_avg_cases,
        state_avg_color_map=state_base_color,
        state_avg_linewidth=state_avg_linewidth,
    )


def main() -> None:
    print("Selecting top-3 variants from national data …")
    country_df = load_country_data()
    top_variants = get_top_variants(country_df, top_n=TOP_N)
    print(f"  Top-3 variants (by total count): {top_variants}\n")

    run_state_plots(top_variants)
    print()
    run_spr_plots(
        top_variants,
        state_meta=WEST_STATES,
        state_base_color=WEST_STATE_BASE_COLOR,
        state_cmap=WEST_STATE_CMAP,
        filename_suffix="spr_west",
        title_scope="BW, RLP, SL, NRW",
    )
    print()
    run_spr_plots(
        top_variants,
        state_meta=SOUTH_STATES,
        state_base_color=SOUTH_STATE_BASE_COLOR,
        state_cmap=SOUTH_STATE_CMAP,
        filename_suffix="spr_south",
        title_scope="BW, BY",
    )
    print()
    run_spr_plots(
        top_variants,
        state_meta=TOP_SEQ_STATES,
        state_base_color=TOP_SEQ_STATE_BASE_COLOR,
        state_cmap=TOP_SEQ_STATE_CMAP,
        filename_suffix="spr_top_seq",
        title_scope="NRW, RLP, BW, BY",
    )


if __name__ == "__main__":
    main()
