#!/bin/bash
#SBATCH --job-name=Neumann_flux_cylinder
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
# genoa default is 4 GiB per core; extra headroom for compilation
#SBATCH --mem=8G
#SBATCH --time=02:00:00
# %x = job name, %j = job ID; matches slurm-*.out in .gitignore
#SBATCH --output=slurm-%x-%j.out

# Submit from the repository root:  sbatch slurm/Neumann_flux_cylinder.sh
set -euo pipefail

# Julia installed with Juliaup on /cephfs/store (visible on every node)
export JULIAUP_DEPOT_PATH="/cephfs/store/damtp/jm2746/juliaup"
export JULIA_DEPOT_PATH="/cephfs/store/damtp/jm2746/julia_depot:"
export PATH="$JULIAUP_DEPOT_PATH/bin:$PATH"

cd "$SLURM_SUBMIT_DIR"              # the script writes to Data/ relative to this folder
echo "Job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), started $(date)"
julia --version

srun julia --project=. -t "$SLURM_CPUS_PER_TASK" Neumann_flux_cylinder_budgets.jl

echo "Finished $(date)"