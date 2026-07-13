"""
Single entry point that produces every ml_results artefact.

Loads the tidy frames once (cache hits after the first invocation make
subsequent runs near-instant) and dispatches to each plot/table
``main()``. Prints a final tree summary so the reader sees what landed
on disk.

Usage:
    python -m visualisations_and_calculations.ml_results.run_all
    python -m visualisations_and_calculations.ml_results.run_all --mode avg
    python -m visualisations_and_calculations.ml_results.run_all --horizon 0 --horizon 2
    python -m visualisations_and_calculations.ml_results.run_all --logy mae=true
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import CASE_HORIZONS, case_images_path
from .box_plots import main as box_plots_main
from .errors_over_time import main as errors_over_time_main
from .mda_over_time import main as mda_over_time_main
from .per_region_curves import main as per_region_curves_main
from .phase_metric_maps import main as phase_maps_main
from .shared import AGG_MODES, DEFAULT_AGG_MODE
from .summary_tables import main as summary_tables_main
from .tables import main as tables_main

METRICS = ("mae", "mse", "male")

logger = logging.getLogger(__name__)


def _parse_logy(values: list[str]) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for spec in values or []:
        if "=" not in spec:
            continue
        k, v = spec.split("=", 1)
        out[k.strip()] = v.strip().lower() in {"1", "true", "yes", "on"}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--horizon", type=int, action="append",
                        help="Restrict to specific horizons (repeatable).")
    parser.add_argument("--metric", type=str, action="append",
                        help="Restrict to specific metrics (repeatable).")
    parser.add_argument("--model", type=str, action="append",
                        help="Restrict to specific model_keys for per-region curves.")
    parser.add_argument("--logy", action="append", default=[],
                        help="Override log-y per metric, format: metric=true|false (repeatable).")
    parser.add_argument("--skip", action="append", default=[],
                        choices=["tables", "summary_tables", "over_time", "mda_over_time",
                                 "per_region", "box_plots", "phase_maps"],
                        help="Skip a plot")
    parser.add_argument("--mode", choices=AGG_MODES, default=DEFAULT_AGG_MODE,
                        help="Run-aggregation mode: 'best_val' (default) keeps the "
                             "lowest-val-loss run per fold; 'avg' averages all runs.")
    parser.add_argument("--ensembles", action="store_true", default=False,
                        help="Add prediction-averaging ensemble models (base + variant) "
                             "and write the full comparison to a separate "
                             "case_prediction_ensembles/ folder. avg mode only — "
                             "ignored for best_val (an ensemble has no best-val run).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    horizons = tuple(args.horizon) if args.horizon else CASE_HORIZONS
    metrics = tuple(args.metric) if args.metric else METRICS
    logy_overrides = _parse_logy(args.logy)
    skip = set(args.skip)
    mode = args.mode

    # Ensembles are avg-mode only; an averaged prediction has no single
    # lowest-val-loss run, so they are excluded from the best_val analyses.
    use_ensembles = args.ensembles and mode == "avg"
    if args.ensembles and mode == "best_val":
        logger.warning("--ensembles ignored for best_val mode (ensembles have no "
                       "best-val run); rendering the per-model suite only.")

    written: list[Path] = []

    if "tables" not in skip:
        logger.info("=== Tables (mode=%s%s) ===", mode, ", ensembles" if use_ensembles else "")
        tables_main(mode=mode, ensembles=use_ensembles)

    if "summary_tables" not in skip:
        logger.info("=== Summary tables (best-bold + beats-baseline) ===")
        written += summary_tables_main(horizons=horizons, mode=mode, ensembles=use_ensembles)

    if "over_time" not in skip:
        logger.info("=== Errors over time ===")
        written += errors_over_time_main(
            horizons=horizons, metrics=metrics, logy_overrides=logy_overrides, mode=mode,
            ensembles=use_ensembles,
        )

    if "mda_over_time" not in skip:
        logger.info("=== MDA over time ===")
        written += mda_over_time_main(horizons=horizons, mode=mode, ensembles=use_ensembles)

    if "per_region" not in skip:
        logger.info("=== Per-region curves ===")
        written += per_region_curves_main(
            horizons=horizons, metrics=metrics, model_keys=args.model,
            logy_overrides=logy_overrides, mode=mode, ensembles=use_ensembles,
        )

    if "box_plots" not in skip:
        logger.info("=== Box plots (by phase + overall, h0/h1) ===")
        written += box_plots_main(mode=mode, ensembles=use_ensembles)

    if "phase_maps" not in skip:
        logger.info("=== Phase metric maps (mae, beats, mda) ===")
        written += phase_maps_main(mode=mode, ensembles=use_ensembles)

    written = [p for p in written if p]

    # Summary
    out_root = case_images_path(mode, use_ensembles)
    pdfs = list(out_root.rglob("*.pdf"))
    pngs = list(out_root.rglob("*.png"))
    print()
    print(f"Output root: {out_root}")
    print(f"  PDFs: {len(pdfs)}    PNGs: {len(pngs)}")
    top_dirs = sorted({p.relative_to(out_root).parts[0] for p in pdfs})
    for top in top_dirs:
        n = len([p for p in pdfs if p.relative_to(out_root).parts[0] == top])
        print(f"    {top:25s}  {n} PDFs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
