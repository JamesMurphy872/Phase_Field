#!/bin/bash
#SBATCH --job-name=DD_converge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
# Host memory; also covers Julia/CUDA compilation on GPU runs
#SBATCH --time=12:00:00
# %x = job name, %A = array job ID, %a = task index; matches slurm-*.out in .gitignore
#SBATCH --output=slurm-%x-%A_%a.out

# DD (ε, δ) convergence sweep (DD_converge.jl). Submit from the repository root, normally via
# slurm/submit_converge.sh, which submits both of these:
#   With --array: task i runs only the i-th simulation of cross_runs in converge_common.jl, all at
#   once; the array must cover every run (the Julia side errors if it is too small).
#   Without --array: runs no simulations; analyses and plots whichever runs have finished.
# Finished simulations are skipped; rerun one with  sbatch --array=4 ... slurm/DD_converge.sh,
# everything with --export=ALL,OVERWRITE=true. Build the reference first, once, on the login node (compute nodes
# may have no internet; Data/ is gitignored):   julia --project=. DD_reference.jl
# Force CPU/GPU with --export=ALL,ARCH=CPU (or GPU); shorter runs with --export=ALL,STOP_TIME=1.
# After a package update, precompile once on the login node first so the tasks don't all race to:
#   julia --project=. -e 'using Pkg; Pkg.precompile()'
set -euo pipefail

# Julia installed with Juliaup on /cephfs/store (visible on every node)
export JULIAUP_DEPOT_PATH="/cephfs/store/damtp/jm2746/juliaup"
export JULIA_DEPOT_PATH="/cephfs/store/damtp/jm2746/julia_depot:"
export PATH="$JULIAUP_DEPOT_PATH/bin:$PATH"

# Since Slurm 22.05 srun does not inherit --cpus-per-task; without this every thread shares one core
export SRUN_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"

cd "$SLURM_SUBMIT_DIR"              # the scripts read and write Data/ and Plots/ relative to this folder
echo "Job ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID:-none (analysis)} ($SLURM_JOB_NAME) on $(hostname), started $(date)"
julia --version
nvidia-smi -L 2>/dev/null || echo "No GPU visible"

srun julia --project=. -t "$SLURM_CPUS_PER_TASK" DD_converge.jl

echo "Finished $(date)"
