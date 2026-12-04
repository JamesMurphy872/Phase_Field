#!/bin/bash
# Submits a convergence sweep: a job array running every simulation at once, then an analysis
# job that starts once every array task has ended (afterany, so it still plots if some failed).
# Edit the settings below, then from the repository root on the login node:
#   bash slurm/submit_converge.sh
set -euo pipefail

# ---- Settings ----
prefix=DD          # DD or Cylinder: submits slurm/${prefix}_converge.sh
sweep_name="imp_512" # name of Data, Plots, and Logs subdirectories
array=1-5          # one task per (ε, δ) run; must cover every run in cross_runs
sim_args=(--partition=blackwell --gres=gpu:1)        # sbatch args for the simulations only, e.g. (--partition=<gpu-partition> --gres=gpu:1)
common_args=()     # sbatch args for both jobs, e.g. (--export=ALL,STOP_TIME=1)
                   # (the analysis job gets no GPU, so DD.jl/Cylinder.jl pick the CPU by themselves)
# ------------------

LOGS_DIR="${LOGS_DIR:-Logs}"
mkdir -p "$LOGS_DIR"
log_dir="$LOGS_DIR/$sweep_name"
script="slurm/${prefix}_converge.sh"

array_id=$(sbatch --parsable --array="$array" --output="$log_dir/slurm-%x-%A_%a.out" \
           ${sim_args[@]+"${sim_args[@]}"} ${common_args[@]+"${common_args[@]}"} "$script" "$sweep_name")
echo "Submitted simulations: array job $array_id ($script, tasks $array)"

analysis_id=$(sbatch --parsable --dependency="afterany:${array_id}" --time=00:30:00 --output="$log_dir/slurm-%x-analysis-%j.out" \
              ${common_args[@]+"${common_args[@]}"} "$script" "$sweep_name")
echo "Submitted analysis: job $analysis_id, starts after $array_id ends"
