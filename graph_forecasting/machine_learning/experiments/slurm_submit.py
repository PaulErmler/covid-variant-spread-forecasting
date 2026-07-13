"""
SLURM job submission utilities.

Provides SlurmSubmitter class for generating and submitting SLURM batch
scripts for parallel experiment execution on GPU clusters.
"""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from .constants import (
    SLURM_ACCOUNT,
    SLURM_CPU_PARTITION,
    SLURM_GPU_PARTITION,
    SLURM_CONSTRAINT,
    SLURM_GPU_TYPE,
)

# Project root (.../graph_forecasting): two levels up from this package dir.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def conda_activate_command() -> str:
    """
    `source <base>/bin/activate <env>` line for generated SLURM scripts.

    Set MASTERTHESIS_CONDA_ACTIVATE to override the whole line. Otherwise the
    base is derived from $CONDA_EXE and the env from $CONDA_DEFAULT_ENV, falling
    back to ~/miniconda3 and the `covid` env.
    """
    override = os.environ.get("MASTERTHESIS_CONDA_ACTIVATE")
    if override:
        return override
    env = os.environ.get("CONDA_DEFAULT_ENV") or "covid"
    conda_exe = os.environ.get("CONDA_EXE")
    base = Path(conda_exe).resolve().parent.parent if conda_exe else Path.home() / "miniconda3"
    return f"source {base}/bin/activate {env}"


def slurm_env_preamble(project_root: Optional[Path] = None) -> str:
    """`cd` into the project, activate conda, and unbuffer python — shared by all script generators."""
    root = project_root or PROJECT_ROOT
    return f"cd {root}\n{conda_activate_command()}\nexport PYTHONUNBUFFERED=1"


@dataclass
class SlurmConfig:
    """
    Configuration for SLURM job submission.

    Attributes:
        partition: SLURM partition to use
        time: Maximum job runtime (HH:MM:SS)
        mem: Memory per job
        gpus_per_task: Number of GPUs per task
        cpus_per_task: Number of CPUs per task
        account: SLURM account name
        job_name_prefix: Prefix for job names
        constraint: SLURM constraint (default: AMD processors only)
        max_concurrent: For SLURM job arrays, cap on simultaneously running
            tasks (the `%N` suffix on `#SBATCH --array=...%N`). Default 50.
    """
    partition: str = SLURM_GPU_PARTITION
    time: str = "3-00:00:00"
    mem: str = "16G"
    gpus_per_task: int = 0
    cpus_per_task: int = 16
    account: str = SLURM_ACCOUNT  # cluster-specific — see constants.py / main README
    job_name_prefix: str = ""
    constraint: str = SLURM_CONSTRAINT  # cluster-specific — see constants.py / main README
    max_concurrent: int = 50


class SlurmSubmitter:
    """
    Handles SLURM batch script generation and job submission.
    """
    
    def __init__(self, slurm_config: Optional[SlurmConfig] = None):
        """
        Initialize SLURM submitter.
        
        Args:
            slurm_config: SLURM configuration (uses defaults if None)
        """
        self.slurm_config = slurm_config or SlurmConfig()

        self.scripts_dir = Path("slurm_scripts")
        self.logs_dir = Path("slurm_logs")
        self.scripts_dir.mkdir(exist_ok=True, parents=True)
        self.logs_dir.mkdir(exist_ok=True, parents=True)
    
    def submit_experiments(
        self,
        experiment_names: List[str],
        fold_idx: Optional[int] = None,
        run_id: Optional[str] = None,
        dry_run: bool = False,
        analysis_name: Optional[str] = None,
        run_idx: Optional[int] = None,
    ) -> List[str]:
        """
        Submit multiple experiments as separate SLURM jobs.
        
        Args:
            experiment_names: List of experiment names to submit
            fold_idx: Optional fold index (for parallel fold execution)
            run_id: Optional unique run ID to share across all folds
            dry_run: If True, generate scripts but don't submit
            analysis_name: Optional analysis name (for analysis mode)
            run_idx: Optional run index within analysis (for analysis mode)
            
        Returns:
            List of job IDs (empty if dry_run=True)
        """
        job_ids = []
        
        for exp_name in experiment_names:
            print(f"\nSubmitting experiment: {exp_name}")
            job_id = self._submit_single_experiment(
                exp_name, fold_idx, run_id, dry_run, analysis_name, run_idx
            )
            if job_id:
                job_ids.append(job_id)
                print(f"  Job ID: {job_id}")
            else:
                print(f"  Script generated (dry run)")
        
        return job_ids
    
    def _submit_single_experiment(
        self,
        experiment_name: str,
        fold_idx: Optional[int] = None,
        run_id: Optional[str] = None,
        dry_run: bool = False,
        analysis_name: Optional[str] = None,
        run_idx: Optional[int] = None,
    ) -> Optional[str]:
        """
        Submit a single experiment.
        
        Args:
            experiment_name: Name of experiment
            fold_idx: Optional fold index
            run_id: Optional unique run ID
            dry_run: If True, generate script but don't submit
            analysis_name: Optional analysis name (for analysis mode)
            run_idx: Optional run index within analysis (for analysis mode)
            
        Returns:
            Job ID (None if dry_run=True or submission failed)
        """
        script_path = self._generate_slurm_script(
            experiment_name, fold_idx, run_id, analysis_name, run_idx
        )

        if dry_run:
            print(f"  Generated script: {script_path}")
            return None

        try:
            result = subprocess.run(
                ["sbatch", str(script_path)],
                capture_output=True,
                text=True,
                check=True,
            )

            job_id = self._parse_job_id(result.stdout)
            return job_id
        
        except subprocess.CalledProcessError as e:
            print(f"  Error submitting job: {e}")
            print(f"  stdout: {e.stdout}")
            print(f"  stderr: {e.stderr}")
            return None
        except FileNotFoundError:
            print("  Error: sbatch command not found. Are you on a SLURM cluster?")
            return None
    
    def _generate_slurm_script(
        self,
        experiment_name: str,
        fold_idx: Optional[int] = None,
        run_id: Optional[str] = None,
        analysis_name: Optional[str] = None,
        run_idx: Optional[int] = None,
    ) -> Path:
        """
        Generate SLURM batch script for an experiment.
        
        Args:
            experiment_name: Name of experiment
            fold_idx: Optional fold index
            run_id: Optional unique run ID
            analysis_name: Optional analysis name (for analysis mode)
            run_idx: Optional run index within analysis (for analysis mode)
            
        Returns:
            Path to generated script
        """
        # Scripts go in slurm_scripts/, logs go inside the artifacts/ fold folders.
        if analysis_name is not None:
            exp_scripts_dir = self.scripts_dir / "analyses" / analysis_name / experiment_name / f"run_{run_idx}"
            if fold_idx is not None:
                exp_logs_dir = Path("artifacts/analyses") / analysis_name / experiment_name / f"run_{run_idx}" / "regular_cv" / f"fold_{fold_idx}"
            else:
                exp_logs_dir = Path("artifacts/analyses") / analysis_name / experiment_name / f"run_{run_idx}"
        elif run_id:
            exp_scripts_dir = self.scripts_dir / experiment_name / run_id
            if fold_idx is not None:
                exp_logs_dir = Path("artifacts/runs") / f"{experiment_name}_{run_id}" / "regular_cv" / f"fold_{fold_idx}"
            else:
                exp_logs_dir = Path("artifacts/runs") / f"{experiment_name}_{run_id}"
        else:
            exp_scripts_dir = self.scripts_dir / experiment_name
            exp_logs_dir = self.logs_dir / experiment_name
        
        exp_scripts_dir.mkdir(exist_ok=True, parents=True)
        exp_logs_dir.mkdir(exist_ok=True, parents=True)
        
        # Create job name and script/log names. 
        job_analysis = analysis_name.replace("/", "_") if analysis_name is not None else analysis_name
        if analysis_name is not None and fold_idx is not None:
            # Analysis mode with parallel folds
            job_name = f"{self.slurm_config.job_name_prefix}_{job_analysis}_{experiment_name}_r{run_idx}_f{fold_idx}"
            script_name = f"fold_{fold_idx}.sh"
            log_name = "slurm"  # Logs go in fold folder, so just use "slurm" prefix
        elif analysis_name is not None:
            # Analysis mode without parallel folds (single job per run)
            job_name = f"{self.slurm_config.job_name_prefix}_{job_analysis}_{experiment_name}_r{run_idx}"
            script_name = f"run_{run_idx}.sh"
            log_name = "slurm"
        elif fold_idx is not None:
            # Regular experiment with parallel folds
            job_name = f"{self.slurm_config.job_name_prefix}_{experiment_name}_fold{fold_idx}"
            script_name = f"fold{fold_idx}.sh"
            log_name = "slurm"  # Logs go in fold folder, so just use "slurm" prefix
        else:
            # Regular experiment (single job)
            job_name = f"{self.slurm_config.job_name_prefix}_{experiment_name}"
            script_name = f"{experiment_name}.sh"
            log_name = experiment_name
        
        # Determine partition and GPU settings based on gpus_per_task
        if self.slurm_config.gpus_per_task == 0:
            partition = SLURM_CPU_PARTITION
            gpu_directive = ""
        elif self.slurm_config.gpus_per_task == 1:
            partition = SLURM_GPU_PARTITION
            gpu_directive = f"#SBATCH --gpus={SLURM_GPU_TYPE}:1"
        else:
            # For other GPU counts, use default behavior
            partition = self.slurm_config.partition
            gpu_directive = f"#SBATCH --gres=gpu:{self.slurm_config.gpus_per_task}"
        
        # Build command line arguments
        cmd_args = experiment_name
        if fold_idx is not None:
            cmd_args += f" --fold_idx {fold_idx}"
        if run_id:
            cmd_args += f" --run_id {run_id}"
        if analysis_name is not None:
            cmd_args += f" --analysis_name {analysis_name} --run_idx {run_idx}"

        script_content = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --time={self.slurm_config.time}
#SBATCH --output={exp_logs_dir}/{log_name}_%j_%N.log
#SBATCH --error={exp_logs_dir}/{log_name}_%j_%N.err
#SBATCH --partition={partition}
#SBATCH --account={self.slurm_config.account}
#SBATCH --cpus-per-task={self.slurm_config.cpus_per_task}
#SBATCH --mem={self.slurm_config.mem}
#SBATCH --constraint={self.slurm_config.constraint}
{gpu_directive}

# Change to project dir, activate conda, unbuffer python output.
{slurm_env_preamble()}

# Print environment info
echo "Starting experiment {experiment_name} at $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Working directory: $(pwd)"
echo "Python version: $(python --version)"
echo "Conda environment: $CONDA_DEFAULT_ENV"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
if command -v nvidia-smi &> /dev/null; then
    echo "GPU info:"
    nvidia-smi
else
    echo "GPU info: nvidia-smi not available (running on CPU node)"
fi

# Run experiment
python -u -m machine_learning.experiments.run_experiment {cmd_args}

# Print completion
echo "Experiment finished at $(date)"
exit_code=$?
echo "Exit code: $exit_code"
exit $exit_code
"""
        
        script_path = exp_scripts_dir / script_name
        script_path.write_text(script_content)
        script_path.chmod(0o755)

        return script_path
    
    def _parse_job_id(self, sbatch_output: str) -> Optional[str]:
        """
        Parse job ID from sbatch output.
        
        Args:
            sbatch_output: Output from sbatch command
            
        Returns:
            Job ID string (None if parsing failed)
        """
        # sbatch typically outputs: "Submitted batch job 12345"
        match = re.search(r"Submitted batch job (\d+)", sbatch_output)
        if match:
            return match.group(1)
        return None
    
    def cancel_jobs(self, job_ids: List[str]) -> None:
        """
        Cancel SLURM jobs.
        
        Args:
            job_ids: List of job IDs to cancel
        """
        for job_id in job_ids:
            try:
                subprocess.run(
                    ["scancel", job_id],
                    check=True,
                )
                print(f"Cancelled job {job_id}")
            except subprocess.CalledProcessError:
                print(f"Failed to cancel job {job_id}")
    
    def check_job_status(self, job_ids: List[str]) -> None:
        """
        Check status of SLURM jobs.
        
        Args:
            job_ids: List of job IDs to check
        """
        try:
            result = subprocess.run(
                ["squeue", "--job", ",".join(job_ids), "--format=%i %T %M %N"],
                capture_output=True,
                text=True,
                check=True,
            )
            print("\nJob Status:")
            print(result.stdout)
        except subprocess.CalledProcessError as e:
            print(f"Error checking job status: {e}")

