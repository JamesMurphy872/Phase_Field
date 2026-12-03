# Convergence of the DD phase-field simulation (DD.jl) in the interface width ε and the
# salt-equation regularisation δ.
#
# Runs run_DD over a cross of (ε, δ): every ε at δ₀, plus every δ at ε₀. Plots the relative salt
# leakage |∫(1 − φ)S dV(t_end) − ∫(1 − φ)S dV(0)| / ∫(1 − φ)S dV(0) against ε and δ on log axes,
# with fitted orders. Heat leakage (the same measure for ∫(T − Lφ) dV) is computed only for the
# run with the largest ε and δ, to check it is at round-off. L¹/L∞ errors of T, S, u, w and the
# interface height h at t = 10 are computed against Data/reference/DD_reference.jld2. Build that
# file once with `julia --project=. DD_reference.jl` (it downloads Hester's Dedalus output, so on
# the HPC run it on the login node); without it the error step is skipped with a warning.
#
# With SLURM_ARRAY_TASK_ID = i set (a Slurm array job) it runs only the i-th (ε, δ) simulation.
# Otherwise it runs no simulations and analyses/plots whichever runs have finished. On the HPC
# submit both with slurm/submit_converge.sh. Locally, run one simulation with e.g.
#   SLURM_ARRAY_TASK_ID=5 SLURM_ARRAY_TASK_MAX=9 julia --project=. DD_converge.jl
# Environment overrides: ARCH, STOP_TIME, DATA_DIR, PLOTS_DIR, REFERENCE, OVERWRITE=true (rerun all).

const AS_LIBRARY = true   # include DD.jl for run_DD without running its default simulation
include("DD.jl")
include("converge_common.jl")

# ε from Hester et al. 2020b (Proc. R. Soc. A 476: 20200508), Table 1; δ₀ = 1e-4 as used there
ε_values  = [sqrt(5) * 1e-3, 10^-2.5, sqrt(2) * 10^-2.5, sqrt(5) * 10^-2.5, 1e-2]
δ_values  = [1e-4]
ε₀        = 1e-2   # ε of the δ sweep
δ₀        = 1e-4   # δ of the ε sweep
stop_time = parse(Float64, get(ENV, "STOP_TIME", "10"))   # the paper compares with its reference at t = 10

sweep_name = isempty(ARGS) ? "converge" : ARGS[1]
data_root  = get(ENV, "DATA_DIR", "Data")
plots_root = get(ENV, "PLOTS_DIR", "Plots")
reference_path = get(ENV, "REFERENCE", joinpath(data_root, "reference", "DD_reference.jld2"))
data_dir = joinpath(data_root, sweep_name)
plots_dir = joinpath(plots_root, sweep_name)

run_convergence(run_DD, "DD"; ε_values, δ_values, ε₀, δ₀, stop_time,
                data_dir, plots_dir, reference_path, interface = true)
