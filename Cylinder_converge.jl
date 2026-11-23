# Convergence of the cylinder phase-field simulation (Cylinder.jl) in the interface width ε and
# the salt-equation regularisation δ.
#
# Runs run_Cylinder over a cross of (ε, δ): every ε at δ₀, plus every δ at ε₀. The grid spacing
# scales with ε (Δx ≈ ε/3). Plots the relative salt leakage
# |∫(1 − φ)S dV(t_end) − ∫(1 − φ)S dV(0)| / ∫(1 − φ)S dV(0) against ε and δ on log axes, with
# fitted orders. Heat leakage (the same measure for ∫(T − Lφ) dV) is computed only for the run
# with the largest ε and δ, to check it is at round-off. L¹/L∞ errors of T, S, u, w are computed
# once reference data exists (see load_reference in converge_common.jl); until then that step is
# skipped with a warning.
#
# With SLURM_ARRAY_TASK_ID = i set (a Slurm array job) it runs only the i-th (ε, δ) simulation.
# Otherwise it runs no simulations and analyses/plots whichever runs have finished. On the HPC
# submit both with slurm/submit_converge.sh. Locally, run one simulation with e.g.
#   SLURM_ARRAY_TASK_ID=5 SLURM_ARRAY_TASK_MAX=9 julia --project=. Cylinder_converge.jl
# Environment overrides: ARCH, STOP_TIME, DATA_DIR, PLOTS_DIR, REFERENCE, OVERWRITE=true (rerun all).

const AS_LIBRARY = true   # include Cylinder.jl for run_Cylinder without running its default simulation
include("Cylinder.jl")
include("converge_common.jl")

# ε from Hester et al. 2020b (Proc. R. Soc. A 476: 20200508), Table 1; δ₀ = 1e-4 as used there
ε_values  = [sqrt(5) * 1e-3, 10^-2.5, sqrt(2) * 10^-2.5, sqrt(5) * 10^-2.5, 1e-2]
δ_values  = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
ε₀        = 1e-2   # ε of the δ sweep
δ₀        = 1e-4   # δ of the ε sweep
stop_time = parse(Float64, get(ENV, "STOP_TIME", string(2 * Lx / U)))   # two domain flow-throughs

data_dir  = get(ENV, "DATA_DIR", "Data")
plots_dir = get(ENV, "PLOTS_DIR", "Plots")
reference_path = get(ENV, "REFERENCE", joinpath(data_dir, "reference", "Cylinder_reference.jld2"))

run_convergence(run_Cylinder, "Cylinder"; ε_values, δ_values, ε₀, δ₀, stop_time,
                data_dir, plots_dir, reference_path, interface = false)
