#!/bin/bash
#SBATCH --job-name=DD_converge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
# Host memory; also covers Julia/CUDA compilation on GPU runs
#SBATCH --time=12:00:00
# %x = job name, %j = job ID; matches slurm-*.out in .gitignore
#SBATCH --output=slurm-%x-%j.out

# Runs the DD (ε, δ) convergence sweep (DD_converge.jl) and plots salt leakage to
# Plots/DD_leakage.png, and L¹/L∞ errors against the reference to Plots/DD_errors.png.
# Submit from the repository root. Build the reference first, once, on the login node (compute
# nodes may have no internet; Data/ is gitignored):   julia --project=. DD_reference.jl
#   GPU:              sbatch --partition=<gpu-partition> --gres=gpu:1 slurm/DD_converge.sh
#   CPU (8 threads):  sbatch slurm/DD_converge.sh
# Force a choice with  sbatch --export=ALL,ARCH=CPU ...  or  --export=ALL,ARCH=GPU ...
# Shorter runs:        sbatch --export=ALL,STOP_TIME=1 ...
# Finished runs (Data/converge/*_final.jld2 with the same stop time) are skipped, so if the job
# hits the time limit just resubmit it. Rerun everything with --export=ALL,OVERWRITE=true.
set -euo pipefail

# Julia installed with Juliaup on /cephfs/store (visible on every node)
export JULIAUP_DEPOT_PATH="/cephfs/store/damtp/jm2746/juliaup"
export JULIA_DEPOT_PATH="/cephfs/store/damtp/jm2746/julia_depot:"
export PATH="$JULIAUP_DEPOT_PATH/bin:$PATH"

# Since Slurm 22.05 srun does not inherit --cpus-per-task; without this every thread shares one core
export SRUN_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"

cd "$SLURM_SUBMIT_DIR"              # the scripts read and write Data/ and Plots/ relative to this folder
echo "Job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), started $(date)"
julia --version
nvidia-smi -L 2>/dev/null || echo "No GPU visible"

srun julia --project=. -t "$SLURM_CPUS_PER_TASK" DD_converge.jl

echo "Finished $(date)"
