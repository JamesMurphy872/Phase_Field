#!/bin/bash
#SBATCH --job-name=Cylinder_converge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
# Host memory; also covers Julia/CUDA compilation on GPU runs
#SBATCH --time=12:00:00
# %x = job name, %j = job ID; matches slurm-*.out in .gitignore
#SBATCH --output=slurm-%x-%j.out

# Runs the cylinder (ε, δ) convergence sweep (Cylinder_converge.jl) and plots salt leakage to
# Plots/Cylinder_leakage.png. The grid scales with ε (Δx ≈ ε/3, up to 2700² at the smallest ε),
# so use a GPU. Submit from the repository root.
#   GPU:              sbatch --partition=<gpu-partition> --gres=gpu:1 slurm/Cylinder_converge.sh
#   CPU (8 threads):  sbatch slurm/Cylinder_converge.sh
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

srun julia --project=. -t "$SLURM_CPUS_PER_TASK" Cylinder_converge.jl

echo "Finished $(date)"
