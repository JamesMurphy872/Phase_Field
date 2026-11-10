#!/bin/bash
#SBATCH --job-name=Cylinder
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
# Host memory; also covers Julia/CUDA compilation on GPU runs
#SBATCH --time=02:00:00
# %x = job name, %j = job ID; matches slurm-*.out in .gitignore
#SBATCH --output=slurm-%x-%j.out

# Submit from the repository root.
#   CPU (8 threads):  sbatch slurm/Cylinder.sh
#   GPU:              sbatch --partition=<gpu-partition> --gres=gpu:1 slurm/Cylinder.sh
# Cylinder.jl uses a GPU automatically if CUDA finds one; force a choice with
#   sbatch --export=ALL,ARCH=CPU ...   or   sbatch --export=ALL,ARCH=GPU ...
set -euo pipefail

# Julia installed with Juliaup on /cephfs/store (visible on every node)
export JULIAUP_DEPOT_PATH="/cephfs/store/damtp/jm2746/juliaup"
export JULIA_DEPOT_PATH="/cephfs/store/damtp/jm2746/julia_depot:"
export PATH="$JULIAUP_DEPOT_PATH/bin:$PATH"

# Since Slurm 22.05 srun does not inherit --cpus-per-task; without this every thread shares one core
export SRUN_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"

cd "$SLURM_SUBMIT_DIR"              # the script writes to Data/ relative to this folder
echo "Job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), started $(date)"
julia --version
nvidia-smi -L 2>/dev/null || echo "No GPU visible"

srun julia --project=. -t "$SLURM_CPUS_PER_TASK" Cylinder.jl

echo "Finished $(date)"
