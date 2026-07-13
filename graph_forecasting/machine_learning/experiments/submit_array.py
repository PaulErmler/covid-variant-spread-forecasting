#!/usr/bin/env python
"""
Submit one giant SLURM array covering every (experiment, fold, run) tuple.

This replaces the older one-sbatch-per-fold flow in submit_all.py / submit_analysis.py
for the thesis case- and variant-prediction analyses. The advantages are:
  - A single sbatch call submits the entire workload.
  - SLURM throttles the array to `max_concurrent` simultaneously running tasks,
    which respects cluster fairness without manual batching.
  - Each task is identified by `$SLURM_ARRAY_TASK_ID` and looks up its tuple
    from a manifest JSON written alongside the array script.

Usage:
    # All folds * runs for one analysis (uses analysis num_runs):
    python -m machine_learning.experiments.submit_array --analysis case_prediction_h0

    # Specific experiments with a custom run count:
    python -m machine_learning.experiments.submit_array \\
        --experiments case_basegcn_h0 case_variantgnn_h0 --num_runs 5

    # Dry run (generates manifest + script but doesn't sbatch):
    python -m machine_learning.experiments.submit_array \\
        --analysis variant_prediction --dry_run
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# Make `python -m machine_learning.experiments.submit_array` work without install.
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from .registry import EXPERIMENTS, get_experiment
from .analysis_registry import ANALYSES, get_analysis
from .slurm_submit import SlurmConfig, slurm_env_preamble
from .submit_all import calculate_fold_count
from .task_builder import build_fold_specs
from .constants import (
    SLURM_MAX_ARRAY_SIZE,
    PROD_CPUS_PER_TASK,
    PROD_MEM,
    PROD_MAX_CONCURRENT,
    DEFAULT_PARTITION,
    SLURM_CPU_PARTITION,
    SLURM_GPU_PARTITION,
    SLURM_GPU_TYPE,
    NO_FILTER_MARKER,
    NO_FILTER_GRAPH_DIR,
)


def _graph_dir_for(experiment: str, default_graph_dir: Optional[str]) -> Optional[str]:
    """*_no_filter experiments train on the unfiltered graph; others use the default."""
    return NO_FILTER_GRAPH_DIR if NO_FILTER_MARKER in experiment else default_graph_dir


def _build_manifest(
    experiment_specs: List[Dict[str, object]],
    analysis_name: Optional[str],
    run_offset: int = 0,
    default_graph_dir: Optional[str] = None,
) -> List[Dict[str, object]]:
    """
    Expand the list of (experiment, num_runs) specs into a flat manifest:
    one entry per (experiment, fold, run) tuple, in submission order.

    `run_offset` shifts the run_idx so additional seeds can be appended without
    overwriting existing runs: with run_offset=1 and num_runs=4, an experiment's
    runs go to run_1..run_4 (leaving an existing run_0 untouched).
    """
    def fold_count_fn(exp_name: str) -> int:
        try:
            return calculate_fold_count(get_experiment(exp_name))
        except (FileNotFoundError, ValueError) as e:
            raise RuntimeError(f"Cannot compute fold count for {exp_name!r}: {e}")

    specs = [(s["name"], int(s["num_runs"])) for s in experiment_specs]
    return [
        {
            "experiment": fs.experiment,
            "fold_idx": fs.fold_idx,
            "run_idx": fs.run_idx,
            "run_id": fs.run_id,
            "analysis_name": analysis_name,
            "graph_dir": _graph_dir_for(fs.experiment, default_graph_dir),
        }
        for fs in build_fold_specs(specs, run_offset=run_offset, fold_count_fn=fold_count_fn)
    ]


def _array_script(
    array_id: str,
    manifest_path: Path,
    num_tasks: int,
    slurm_config: SlurmConfig,
    log_dir: Path,
    output_base: str = "artifacts/analyses",
    dependency: Optional[str] = None,
    offset: int = 0,
    max_concurrent: Optional[int] = None,
    no_checkpoints: bool = False,
    variant_features: Optional[str] = None,
) -> str:
    """One SLURM array script. `offset` shifts the (shared) manifest index for
    chunked submissions; `max_concurrent` overrides the % throttle."""
    if slurm_config.gpus_per_task == 0:
        partition = SLURM_CPU_PARTITION
        gpu_directive = ""
    elif slurm_config.gpus_per_task == 1:
        partition = SLURM_GPU_PARTITION
        gpu_directive = f"#SBATCH --gpus={SLURM_GPU_TYPE}:1\n"
    else:
        partition = slurm_config.partition
        gpu_directive = f"#SBATCH --gres=gpu:{slurm_config.gpus_per_task}\n"

    conc = max_concurrent if max_concurrent is not None else slurm_config.max_concurrent
    array_spec = f"0-{num_tasks - 1}%{conc}"
    dep_directive = f"#SBATCH --dependency={dependency}\n#SBATCH --kill-on-invalid-dep=yes\n" if dependency else ""
    no_ckpt_directive = "CMD+=(--no-checkpoints)\n" if no_checkpoints else ""
    # Selects the variant/edge feature set in the registry (read at import time).
    feature_env = f'export COVID_VARIANT_FEATURES="{variant_features}"\n' if variant_features else ""

    return f"""#!/bin/bash
#SBATCH --job-name={slurm_config.job_name_prefix or 'thesis'}_array_{array_id}
#SBATCH --array={array_spec}
{dep_directive}#SBATCH --time={slurm_config.time}
#SBATCH --partition={partition}
#SBATCH --account={slurm_config.account}
#SBATCH --cpus-per-task={slurm_config.cpus_per_task}
#SBATCH --mem={slurm_config.mem}
#SBATCH --constraint={slurm_config.constraint}
{gpu_directive}#SBATCH --output={log_dir}/%a/slurm_%A_%a.log
#SBATCH --error={log_dir}/%a/slurm_%A_%a.err

set -euo pipefail

mkdir -p "{log_dir}/$SLURM_ARRAY_TASK_ID"

# shellcheck disable=SC1091
{slurm_env_preamble()}
{feature_env}
MANIFEST="{manifest_path}"
TASK_ID=$((SLURM_ARRAY_TASK_ID + {offset}))

echo "Array job $SLURM_ARRAY_JOB_ID task $TASK_ID starting at $(date)"
echo "Manifest: $MANIFEST"
echo "Node: $SLURM_NODELIST"

# Pull this task's tuple from the manifest as a JSON object, then read fields
# with python so we don't need jq on the cluster.
read -r EXP FOLD RUN RUN_ID ANALYSIS GRAPH_DIR < <(python - "$MANIFEST" "$TASK_ID" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    entries = json.load(f)
entry = entries[int(sys.argv[2])]
analysis = entry.get("analysis_name") or "-"
graph_dir = entry.get("graph_dir") or "-"
print(entry["experiment"], entry["fold_idx"], entry["run_idx"], entry["run_id"], analysis, graph_dir)
PY
)

echo "Resolved: experiment=$EXP fold=$FOLD run=$RUN run_id=$RUN_ID analysis=$ANALYSIS graph_dir=$GRAPH_DIR"

CMD=(python -u -m machine_learning.experiments.run_experiment "$EXP"
     --fold_idx "$FOLD"
     --run_id "$RUN_ID"
     --output_base "{output_base}")
if [ "$GRAPH_DIR" != "-" ]; then
    CMD+=(--graph_dir "$GRAPH_DIR")
fi
if [ "$ANALYSIS" != "-" ]; then
    CMD+=(--analysis_name "$ANALYSIS" --run_idx "$RUN")
fi
{no_ckpt_directive}
echo "Command: ${{CMD[*]}}"
"${{CMD[@]}}"
exit_code=$?

echo "Array task $TASK_ID finished at $(date) with exit code $exit_code"
exit $exit_code
"""


def _sbatch(script_path: Path) -> Optional[str]:
    """sbatch one script; return its job id, or None on failure."""
    try:
        result = subprocess.run(["sbatch", str(script_path)], capture_output=True, text=True, check=True)
    except FileNotFoundError:
        print("Error: sbatch not found. Are you on the SLURM cluster?")
        return None
    except subprocess.CalledProcessError as e:
        print(f"sbatch failed: {e}\nstdout: {e.stdout}\nstderr: {e.stderr}")
        return None
    return result.stdout.strip().split()[-1]  # "Submitted batch job <id>"


def submit_array(
    experiment_specs: List[Dict[str, object]],
    *,
    analysis_name: Optional[str] = None,
    slurm_config: Optional[SlurmConfig] = None,
    dry_run: bool = False,
    output_base: str = "artifacts/analyses",
    graph_dir: Optional[str] = None,
    run_offset: int = 0,
    dependency: Optional[str] = None,
    no_checkpoints: bool = False,
    variant_features: Optional[str] = None,
) -> List[str]:
    """Build the manifest and submit it as one or more array chunks (split at
    SLURM_MAX_ARRAY_SIZE). Returns the submitted job ids."""
    slurm_config = slurm_config or SlurmConfig()

    manifest = _build_manifest(
        experiment_specs, analysis_name, run_offset=run_offset, default_graph_dir=graph_dir
    )
    if not manifest:
        print("No tasks to submit (manifest is empty).")
        return []

    array_id = time.strftime("%Y%m%d_%H%M%S")
    if analysis_name:
        array_id = f"{analysis_name}_{array_id}"

    scripts_dir = Path("slurm_scripts/array") / array_id
    scripts_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path("artifacts/array") / array_id
    log_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = scripts_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    # SLURM caps an array's index span, so split big manifests into chunks that
    # share one manifest via a per-chunk OFFSET. Concurrency is split across chunks.
    n = len(manifest)
    n_chunks = (n + SLURM_MAX_ARRAY_SIZE - 1) // SLURM_MAX_ARRAY_SIZE
    per_chunk_conc = max(1, slurm_config.max_concurrent // n_chunks)

    print(f"Scripts:   {scripts_dir}/")
    print(f"Output:    {output_base}/")
    print(f"Graph dir: {graph_dir or '(default: data/output/graphs/weekly)'}")
    print(f"Logs:      {log_dir}/")
    print(f"Tasks:     {n} in {n_chunks} chunk(s), {per_chunk_conc} concurrent/chunk")

    job_ids: List[str] = []
    for c in range(n_chunks):
        offset = c * SLURM_MAX_ARRAY_SIZE
        count = min(SLURM_MAX_ARRAY_SIZE, n - offset)
        suffix = "" if n_chunks == 1 else f"_c{c}"
        script = _array_script(
            array_id=array_id + suffix,
            manifest_path=manifest_path.resolve(),
            num_tasks=count,
            slurm_config=slurm_config,
            log_dir=log_dir.resolve(),
            output_base=output_base,
            dependency=dependency,
            offset=offset,
            max_concurrent=per_chunk_conc,
            no_checkpoints=no_checkpoints,
            variant_features=variant_features,
        )
        script_path = scripts_dir / f"array{suffix}.sh"
        script_path.write_text(script)
        script_path.chmod(0o755)
        if dry_run:
            print(f"  chunk {c}: {count} tasks @ offset {offset} -> {script_path} (dry run)")
            continue
        jid = _sbatch(script_path)
        if jid:
            job_ids.append(jid)
            print(f"  chunk {c}: job {jid} ({count} tasks @ offset {offset})")
    return job_ids


def _viz_env_names(output_base: str) -> tuple[str, str]:
    """Map an --output_base dir to the viz env vars (ML_ANALYSES_NAME, ML_RESULTS_DIR).

    The visualisation suite reads artifacts/<ML_ANALYSES_NAME>/ and writes
    images/<ML_RESULTS_DIR>/. We mirror the output-base folder name so the viz
    reads exactly what we wrote: artifacts/analyses_residual_v2 ->
    ML_ANALYSES_NAME=analyses_residual_v2, ML_RESULTS_DIR=ml_results_residual_v2.
    """
    # ML_ANALYSES_NAME is the path under artifacts/
    p = Path(output_base)
    parts = p.parts
    if "artifacts" in parts:
        analyses_name = "/".join(parts[parts.index("artifacts") + 1:])
    else:
        analyses_name = p.name
    last = p.name
    tag = last[len("analyses"):].lstrip("_") if last.startswith("analyses") else last
    images_dir = "ml_results" + (f"_{tag}" if tag else "")
    return analyses_name, images_dir


def _submit_viz_job(
    output_base: str,
    array_job_ids: List[str],
    slurm_config: SlurmConfig,
    dry_run: bool = False,
) -> Optional[str]:
    """Queue the case-prediction visualisation suite to run after the arrays.

    Uses an `afterany` dependency so the viz still runs if some folds fail (the
    results loader drops incomplete runs). Returns the viz job id, or None.
    """
    analyses_name, images_dir = _viz_env_names(output_base)
    ts = time.strftime("%Y%m%d_%H%M%S")
    scripts_dir = Path("slurm_scripts/viz") / f"{analyses_name}_{ts}"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path("artifacts/viz") / f"{analyses_name}_{ts}"
    log_dir.mkdir(parents=True, exist_ok=True)

    dependency = f"afterany:{':'.join(array_job_ids)}" if array_job_ids else None
    dep_directive = f"#SBATCH --dependency={dependency}\n" if dependency else ""

    script = f"""#!/bin/bash
#SBATCH --job-name={slurm_config.job_name_prefix or 'thesis'}_viz_{analyses_name}
{dep_directive}#SBATCH --time=02:00:00
#SBATCH --partition={SLURM_CPU_PARTITION}
#SBATCH --account={slurm_config.account}
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --constraint={slurm_config.constraint}
#SBATCH --output={log_dir.resolve()}/viz_%j.log
#SBATCH --error={log_dir.resolve()}/viz_%j.err

set -euo pipefail

# shellcheck disable=SC1091
{slurm_env_preamble()}

export ML_ANALYSES_NAME="{analyses_name}"
export ML_RESULTS_DIR="{images_dir}"

echo "Viz starting at $(date); ML_ANALYSES_NAME=$ML_ANALYSES_NAME ML_RESULTS_DIR=$ML_RESULTS_DIR"
# Render both run-aggregation modes: best_val (lowest-val-loss run per fold) and
# avg (mean across all runs; the box plots' per-region-week run-averaging needs it).
python -u -m visualisations_and_calculations.ml_results.run_all --mode best_val
python -u -m visualisations_and_calculations.ml_results.run_all --mode avg
echo "Viz finished at $(date)"
"""
    script_path = scripts_dir / "viz.sh"
    script_path.write_text(script)
    script_path.chmod(0o755)

    print(f"\nViz script:   {script_path}")
    print(f"Viz reads:    artifacts/{analyses_name}/  ->  images/{images_dir}/")
    print(f"Viz depends:  {dependency or '(none — would run immediately)'}")

    if dry_run:
        print("(dry run; not submitting viz)")
        return None

    try:
        result = subprocess.run(["sbatch", str(script_path)], capture_output=True, text=True, check=True)
    except FileNotFoundError:
        print("Error: sbatch not found. Are you on the SLURM cluster?")
        return None
    except subprocess.CalledProcessError as e:
        print(f"sbatch (viz) failed: {e}\nstdout: {e.stdout}\nstderr: {e.stderr}")
        return None

    job_id = result.stdout.strip().split()[-1]
    print(f"Submitted viz job: {job_id} (runs after arrays: {', '.join(array_job_ids)})")
    return job_id


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Submit a thesis experiment suite as one SLURM job array.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--analysis",
        nargs="+",
        help="One or more analysis names (uses their experiments + num_runs). With "
             "--rounds>1, every listed analysis completes a round before the next.",
    )
    source.add_argument(
        "--experiments",
        nargs="+",
        help="One or more experiment names. Uses --num_runs for each.",
    )

    parser.add_argument(
        "--num_runs",
        type=int,
        default=5,
        help="Runs per experiment (only used with --experiments). Default: 5.",
    )
    parser.add_argument("--dry_run", action="store_true", help="Generate manifest + script, do not sbatch.")
    parser.add_argument("--partition", type=str, default=DEFAULT_PARTITION)
    parser.add_argument("--time", type=str, default="3-00:00:00")
    parser.add_argument("--mem", type=str, default=PROD_MEM)
    parser.add_argument("--cpus_per_task", type=int, default=PROD_CPUS_PER_TASK)
    parser.add_argument("--gpus_per_task", type=int, default=0)
    parser.add_argument(
        "--max_concurrent",
        type=int,
        default=PROD_MAX_CONCURRENT,
        help=f"SLURM array %% throttle (max concurrent tasks). Default: {PROD_MAX_CONCURRENT}.",
    )
    parser.add_argument(
        "--output_base",
        type=str,
        default="artifacts/analyses",
        help="Base output dir for results (default: artifacts/analyses). Point at a "
             "fresh folder to avoid overwriting previous results.",
    )
    parser.add_argument(
        "--graph_dir",
        type=str,
        default=None,
        help="Graph .pt dataset dir (default: data/output/graphs/weekly).",
    )
    parser.add_argument(
        "--run_offset",
        type=int,
        default=0,
        help="Shift run indices by this amount so additional seeds append without "
             "overwriting existing runs (e.g. --run_offset 1 with 4 runs -> run_1..run_4).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="Serialise this many SEEDS: each round runs every selected analysis ONCE "
             "(run_idx = run_offset + round) and round k+1 is held by a SLURM dependency "
             "until round k finishes. With --rounds>1 the seed count comes from --rounds "
             "(num_runs is forced to 1 per round); with --rounds=1 it's the analysis's "
             "own num_runs (GNN_NUM_RUNS). Use --run_offset to keep existing runs "
             "(e.g. --rounds 4 --run_offset 1 -> run_1..run_4).",
    )
    parser.add_argument(
        "--dependency",
        type=str,
        default=None,
        help="SLURM dependency spec (e.g. 'afterany:12345:12346'); this array only "
             "starts after those jobs finish. Used to serialise runs.",
    )
    parser.add_argument(
        "--no_checkpoints",
        action="store_true",
        help="Pass --no-checkpoints to each fold job: the model checkpoint is written "
             "transiently for evaluation, then deleted (nothing persists).",
    )
    parser.add_argument(
        "--variant_features",
        choices=["full", "minimal", "all"],
        default=None,
        help="Variant/edge feature set for this run (sets COVID_VARIANT_FEATURES in each "
             "fold job). 'minimal' = 3 current-value proportion signals, no lags. "
             "'all' = every variant-edge column (largest set). "
             "Default: the registry default (full).",
    )
    parser.add_argument(
        "--viz",
        action="store_true",
        help="After submitting, queue visualisations_and_calculations.ml_results.run_all as a "
             "SLURM job with an afterany dependency on every array submitted. The viz "
             "env (ML_ANALYSES_NAME / ML_RESULTS_DIR) is derived from --output_base.",
    )

    args = parser.parse_args()

    # Build submission units: one (analysis_name, experiment_specs) per analysis,
    # or a single (None, specs) unit for the --experiments path.
    units: List[tuple] = []
    output_base = args.output_base
    if args.analysis:
        groups = set()
        for aname in args.analysis:
            analysis = get_analysis(aname)
            specs = [{"name": exp.name, "num_runs": exp.num_runs} for exp in analysis.experiments]
            units.append((analysis.name, specs))
            groups.add(analysis.group)
        print(f"Analyses: {args.analysis}")
        # Group analyses into a parent study folder under artifacts/analyses/, unless
        # the user pinned --output_base explicitly. All selected analyses must share
        # one group (a single submission writes into one study folder).
        user_pinned = args.output_base != "artifacts/analyses"
        if not user_pinned and len(groups) > 1:
            print(f"ERROR: selected analyses span multiple study groups {groups}; "
                  f"submit them separately or pass --output_base explicitly.")
            return 1
        if not user_pinned:
            group = next(iter(groups))
            if group:
                output_base = f"artifacts/analyses/{group}"
    else:
        missing = [n for n in args.experiments if n not in EXPERIMENTS]
        if missing:
            print(f"Unknown experiments: {missing}")
            print(f"Available: {list(EXPERIMENTS.keys())}")
            return 1
        units.append((None, [{"name": n, "num_runs": args.num_runs} for n in args.experiments]))

    slurm_config = SlurmConfig(
        partition=args.partition,
        time=args.time,
        mem=args.mem,
        cpus_per_task=args.cpus_per_task,
        gpus_per_task=args.gpus_per_task,
        max_concurrent=args.max_concurrent,
    )

    rounds = max(1, args.rounds)
    prev_ids: List[str] = []
    all_job_ids: List[str] = []
    submitted_any = False
    for r in range(rounds):
        run_off = args.run_offset + r
        # Round k+1 waits for all of round k's arrays; round 1 uses any explicit --dependency.
        dep = ("afterany:" + ":".join(prev_ids)) if prev_ids else (args.dependency if r == 0 else None)
        if rounds > 1:
            print(f"\n===== ROUND {r + 1}/{rounds}  ->  run_{run_off}  "
                  f"(dependency: {dep or 'none — starts immediately'}) =====")
        round_ids: List[str] = []
        for analysis_name, specs in units:
            # In multi-round mode each round is exactly ONE seed per experiment
            # (--rounds is the seed count); otherwise use the configured num_runs.
            round_specs = [{"name": s["name"], "num_runs": 1} for s in specs] if rounds > 1 else specs
            job_ids = submit_array(
                experiment_specs=round_specs,
                analysis_name=analysis_name,
                slurm_config=slurm_config,
                dry_run=args.dry_run,
                output_base=output_base,
                graph_dir=args.graph_dir,
                run_offset=run_off,
                dependency=dep,
                no_checkpoints=args.no_checkpoints,
                variant_features=args.variant_features,
            )
            if job_ids:
                round_ids.extend(job_ids)
                all_job_ids.extend(job_ids)
                submitted_any = True
        if args.dry_run and rounds > 1:
            print("(dry run) later rounds would chain on this round's job ids; previewing round 1 only.")
            break
        if rounds > 1 and not round_ids:
            print("ERROR: no jobs submitted this round; aborting chain.")
            return 1
        prev_ids = round_ids

    if args.viz:
        if not args.dry_run and not all_job_ids:
            print("Skipping --viz: no array jobs were submitted.")
        else:
            _submit_viz_job(output_base, all_job_ids, slurm_config, dry_run=args.dry_run)

    return 0 if (args.dry_run or submitted_any) else 1


if __name__ == "__main__":
    sys.exit(main())
