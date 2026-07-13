"""Single entry point for every variant-prediction artefact.

Runs the graph-overview plot (D1), the per-phase metric tables (D3), the
metrics-over-time plots (D5), the per-phase metric maps (D4) and the prediction
snapshots (D6), then prints a summary of what landed on disk.

Usage:
    python -m visualisations_and_calculations.ml_results.variant_prediction.run_all
    python -m visualisations_and_calculations.ml_results.variant_prediction.run_all --skip snapshots
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ..config import VARIANT_IMAGES_PATH
from . import (
    edges_over_time,
    filter_comparison,
    metric_vs_sequences,
    metrics_over_time,
    phase_horizon_lines,
    phase_metric_maps,
    snapshot_maps,
    snapshot_maps_per_variant,
    summary_tables,
    weighted_macro_plots,
    weighted_phase_maps,
)

logger = logging.getLogger(__name__)

STEPS = ("overview", "tables", "filter_comparison", "over_time", "maps",
         "weighted", "metric_seq", "snapshots", "per_variant")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip", action="append", default=[], choices=STEPS,
                        help="Skip a step (repeatable).")
    parser.add_argument("--snapshot-run", type=int, default=0,
                        help="Run index for the prediction snapshots (default 0).")
    parser.add_argument("--median", action="store_true",
                        help="Snapshot/per-variant maps use the median of all runs' "
                             "binary predictions (per-cell majority vote) instead of "
                             "a single --snapshot-run.")
    parser.add_argument("--per-variant-top", type=int, default=snapshot_maps_per_variant.N_TOP,
                        help="Per-variant maps: number of largest-by-spread variants "
                             "(the per_variant step renders exactly these, no random extras).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    skip = set(args.skip)
    snap_run = None if args.median else args.snapshot_run

    if "overview" not in skip:
        logger.info("=== D1: edges & variants over time ===")
        edges_over_time.main()
    if "tables" not in skip:
        logger.info("=== D3: per-phase metric tables ===")
        summary_tables.main()
    if "filter_comparison" not in skip:
        logger.info("=== D9: filter vs no-filter comparison tables ===")
        filter_comparison.main()
    if "over_time" not in skip:
        logger.info("=== D5: metrics over time ===")
        metrics_over_time.main()
    if "maps" not in skip:
        logger.info("=== D4: per-phase metric maps ===")
        phase_metric_maps.main()
    if "weighted" not in skip:
        logger.info("=== D7: new-edge-weighted variant-macro (plots + maps) ===")
        weighted_macro_plots.over_time()
        weighted_macro_plots.by_horizon()
        phase_horizon_lines.main()
        weighted_phase_maps.main()
    if "metric_seq" not in skip:
        logger.info("=== D8: per-region metric vs sequencing volume ===")
        metric_vs_sequences.main()
    if "snapshots" not in skip:
        logger.info("=== D6: prediction snapshots (per horizon%s) ===",
                    ", median of runs" if args.median else "")
        snapshot_maps.main(run_idx=snap_run)
    if "per_variant" not in skip:
        top = args.per_variant_top
        logger.info("=== D6b: per-variant snapshots — %d largest variants%s ===",
                    top, ", median of runs" if args.median else "")
        snapshot_maps_per_variant.main(run_idx=snap_run, n_top=top, n_total=top)

    pdfs = list(VARIANT_IMAGES_PATH.rglob("*.pdf"))
    pngs = list(VARIANT_IMAGES_PATH.rglob("*.png"))
    print()
    print(f"Output root: {VARIANT_IMAGES_PATH}")
    print(f"  PDFs: {len(pdfs)}    PNGs: {len(pngs)}")
    for top in sorted({p.relative_to(VARIANT_IMAGES_PATH).parts[0]
                       for p in pdfs + pngs}):
        n = len([p for p in pdfs + pngs
                 if p.relative_to(VARIANT_IMAGES_PATH).parts[0] == top])
        print(f"    {top:20s}  {n} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
