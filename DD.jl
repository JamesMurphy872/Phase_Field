# Phase Field method numerical validation. Attempts to roughly replicate Hester et
# al 2020: "Improved phase-field models of melting and dissolution in multi-component
# flows" Section 4b
#
# `julia --project=. DD.jl` runs one simulation with the defaults of run_DD; plot it afterwards
# with DD_plot.jl. DD_converge.jl instead includes this file (with AS_LIBRARY = true) and calls
# run_DD for many (ε, δ). Environment overrides: ARCH, STOP_TIME, DATA_DIR.

using Oceananigans
using Printf
using JLD2
using Oceananigans.Operators
using Oceananigans.Diagnostics: NaNChecker               # not exported at top level
using Oceananigans.Architectures: on_architecture        # not exported at top level
using CUDA   # loads Oceananigans' CUDA extension so GPU() is available

# Architecture: ARCH=GPU or ARCH=CPU forces a choice; otherwise use a GPU if a working one is visible
const arch = let a = uppercase(get(ENV, "ARCH", CUDA.functional() ? "GPU" : "CPU"))
    a == "GPU" ? GPU() : a == "CPU" ? CPU() : error("ARCH must be CPU or GPU, got $a")
end
@info "Running on $arch with $(Threads.nthreads()) Julia thread(s)"

# Values taken from Table 1; ε and δ are arguments of run_DD
const ν = 1e-2
const κ = 1e-2
const μ = 1e-2
const γ = 1e-2
const L = 1
const m = 0.2
const N = 0
const B = 1
const β = 1.51044385  # 4/δ, where δ is optimal zero shift scaling for tanh mask

# Note initial conditions are hardcoded, change that in the unlikely event of reuse
const Lx = 4
const Lz = 2
const Δmax           = 0.015  # bulk spacing
const band_halfwidth = 0.15   # half-width of the fine band around z = 1
const band_blend     = 0.05   # blend width; must be ≪ band_halfwidth or the band never reaches Δmin

# March upward from z = 0, then rescale so the top face is exactly Lz
function make_faces(Δ, Lz)
    f = [0.0]
    while f[end] < Lz
        push!(f, f[end] + Δ(f[end]))
    end
    return f .* (Lz / f[end])
end

# Target spacing: Δmin = ε/4 inside [1 - band_halfwidth, 1 + band_halfwidth], Δmax outside,
# tanh blend of width band_blend in between
function DD_z_faces(ε)
    Δmin = ε / 4
    Δ(z) = Δmax - (Δmax - Δmin) * 0.5 * (tanh((z - 1 + band_halfwidth) / band_blend) -
                                         tanh((z - 1 - band_halfwidth) / band_blend))
    return make_faces(Δ, Lz)
end

@inline u_forcing_func(x, z, t, u, φ, p) = -p.ν*φ*u/(p.β*p.ε)^2
@inline v_forcing_func(x, z, t, v, φ, p) = -p.ν*φ*v/(p.β*p.ε)^2
@inline w_forcing_func(x, z, t, w, φ, p) = -p.ν*φ*w/(p.β*p.ε)^2
@inline φ_forcing_func(x, z, t, φ, T, S, p) = -(6*p.κ/(5*p.L*p.ε^3))*φ*(1-φ)*(p.γ*(1-2φ) + p.ε*(T + p.m*S))

@inline function ∂ₜφ(i, j, k, grid, clock, mf, p)
    φ    = @inbounds mf.φ[i, j, k]
    T    = @inbounds mf.T[i, j, k]
    S    = @inbounds mf.S[i, j, k]
    return 6*p.γ*p.κ/(5*p.ε*p.L) * ∇²ᶜᶜᶜ(i, j, k, grid, mf.φ) + φ_forcing_func(0, 0, clock.time, φ, T, S, p) # autonomous system allows dummy zeros
end

@inline T_forcing_func(i, j, k, grid, clock, mf, p) = p.L * ∂ₜφ(i, j, k, grid, clock, mf, p)

@inline ∂xa∂xbᶠᶜᶜ(i, j, k, grid, a, b) = ∂xᶠᶜᶜ(i, j, k, grid, a) * ∂xᶠᶜᶜ(i, j, k, grid, b)
@inline ∂za∂zbᶜᶜᶠ(i, j, k, grid, a, b) = ∂zᶜᶜᶠ(i, j, k, grid, a) * ∂zᶜᶜᶠ(i, j, k, grid, b)

@inline function S_forcing_func(i, j, k, grid, clock, mf, p)
    ∇φ∇S = ℑxᶜᵃᵃ(i, j, k, grid, ∂xa∂xbᶠᶜᶜ, mf.φ, mf.S) +
           ℑzᵃᵃᶜ(i, j, k, grid, ∂za∂zbᶜᶜᶠ, mf.φ, mf.S)
    S    = @inbounds mf.S[i, j, k]
    φ    = @inbounds mf.φ[i, j, k]
    return (S*∂ₜφ(i, j, k, grid, clock, mf, p) - p.μ * ∇φ∇S)/(1-φ+p.δ)
end

"""
    run_DD(; ε = 1e-2, δ = 1e-4, stop_time = 15, kwargs...)

Run the double-diffusive melting simulation with interface width `ε` and salt-equation
regularisation `δ` until `stop_time` (all nondimensional). Keyword arguments:

- `Nx = 512`: horizontal grid points. The vertical grid is built from `ε` (spacing ε/4 near z = 1).
- `filename = "DD"`, `data_dir`: output goes to `data_dir/filename*.jld2`.
- `field_interval = 0.02`: snapshot interval of u, w, T, S, φ for DD_plot.jl (`nothing` = off).
- `integrals_interval = 0.01`: interval of the heat/salt time series for DD_plot.jl (`nothing` = off).
- `track_heat = true`: compute ∫(T − Lφ) dV at start and end, and log its drift during the run.

Always writes `filename * "_final.jld2"` with the final fields at cell centres (u and w
interpolated), the grid nodes, and ∫(1 − φ)S dV at the start (`salt0`) and end (`salt1`);
plus `heat0`, `heat1` when `track_heat`. Returns the path of that file.
"""
function run_DD(; ε = 1e-2, δ = 1e-4, stop_time = 15,
                  Nx = 512,
                  filename = "DD",
                  data_dir = get(ENV, "DATA_DIR", "Data"),
                  field_interval = 0.02,
                  integrals_interval = 0.01,
                  track_heat = true)

    z_faces = DD_z_faces(ε)
    Nz = length(z_faces) - 1

    grid = RectilinearGrid(arch; size = (Nx, Nz),
                           x = (0, Lx),
                           z = z_faces,
                           topology = (Periodic, Flat, Bounded))

    @info @sprintf("DD run: ε = %.3e, δ = %.1e, stop_time = %g, grid %d × %d", ε, δ, stop_time, Nx, Nz)

    # No-slip at z = 0 and z = 2 (paper: "insulating no-slip boundary conditions at z = 0 and z = 2");
    # T, S and φ keep the default no-flux conditions
    u_bcs = FieldBoundaryConditions(top = ValueBoundaryCondition(0), bottom = ValueBoundaryCondition(0))

    p = (; ε, ν, κ, μ, γ, L, m, N, B, β, δ)

    u_forcing = Forcing(u_forcing_func, parameters = p, field_dependencies=(:u, :φ))
    v_forcing = Forcing(v_forcing_func, parameters = p, field_dependencies=(:v, :φ))
    w_forcing = Forcing(w_forcing_func, parameters = p, field_dependencies=(:w, :φ))
    φ_forcing = Forcing(φ_forcing_func, parameters = p, field_dependencies=(:φ, :T, :S))
    T_forcing = Forcing(T_forcing_func, discrete_form=true, parameters=p)
    S_forcing = Forcing(S_forcing_func, discrete_form=true, parameters=p)

    κφ = 6*γ*κ/(5*ε*L)   # effective φ diffusivity

    model = NonhydrostaticModel(grid;
                  tracers = (:T, :S, :φ), # only valid naming convention when using SeawaterBuoyancy()
                  tracer_advection = (T = Centered(), S = Centered(), φ = nothing),
                  closure = ScalarDiffusivity(ν = ν, κ = (T = κ, S = μ, φ = κφ )),
                  forcing = (u=u_forcing, v=v_forcing, w=w_forcing, T=T_forcing, S=S_forcing, φ=φ_forcing),
                  coriolis = FPlane(latitude = 0),
                  boundary_conditions = (; u = u_bcs),
                  buoyancy = SeawaterBuoyancy(
                    gravitational_acceleration=1,
                    equation_of_state=LinearEquationOfState(
                        thermal_expansion=B, haline_contraction=B*N))
    )

    u₀(x, z) = 0
    v₀(x, z) = 0
    w₀(x, z) = 0
    φ₀(x, z) = 0.5*(1 + tanh((z-1)/(2*ε)))
    # The paper prints exp(+5²(...)), which reaches ~1e67 at the corners; a localised bump needs exp(-5²(...))
    T₀(x, z) = 1 - z + exp(-25*((x - 2)^2 + (z - 0.5)^2))
    S₀(x, z) = 0.05 + (1 - 0.05)*0.5*(1 - tanh(10*(z - 0.5)))

    set!(model, u = u₀, v = v₀, w = w₀, φ = φ₀, T = T₀, S = S₀)

    τ = (β*ε)^2/ν
    Δx  = Lx / Nx
    Δz  = minimum_zspacing(grid)
    # Explicit RK3 + 2D diffusion is stable only for κΔt/Δ² ≲ 0.31, so use 0.2 on the smallest spacing
    Δt₀ = min(τ/4, 0.2*min(Δx, Δz)^2/max(ν, κ, μ, κφ))
    simulation = Simulation(model, Δt = Δt₀, stop_time = stop_time)
    conjure_time_step_wizard!(simulation, IterationInterval(10);
                              cfl = 0.5, diffusive_cfl = 0.2, max_Δt = τ / 4)

    u, v, w = model.velocities
    T, S, φ = model.tracers

    # Budgets: ∫(1 − φ)S dV and ∫(T − Lφ) dV are conserved by the continuous equations (no-flux
    # walls, periodic x), so their drift measures leakage. The drift of the heat integral measures
    # the error from evaluating ∇²φ explicitly inside L∂ₜφ.
    # Each integral is a 1×1×1 field; sum returns its value without GPU scalar indexing.
    salt_integral = Field(Integral((1 - φ) * S))
    compute!(salt_integral)
    salt0 = sum(salt_integral)

    if track_heat
        H = Field(Integral(T - L * φ))
        compute!(H)
        H₀ = sum(H)
    end

    function progress_message(sim)
        u, v, w = sim.model.velocities
        T, S, φ = sim.model.tracers
        msg = @sprintf("Iteration: %04d, time: %1.3f, Δt: %.2e, max|u| = %.2e, max|w| = %.2e, max|T| = %.2e, max|S| = %.2e",
                       iteration(sim), time(sim), sim.Δt,
                       maximum(abs, u), maximum(abs, w), maximum(abs, T), maximum(abs, S))
        if track_heat
            compute!(H)
            msg *= @sprintf(", ΔH/H₀ = %.2e", (sum(H) - H₀) / H₀)
        end
        @info msg
        return nothing
    end

    add_callback!(simulation, progress_message, TimeInterval(0.05))

    # The default NaN checker only watches u; stop the run if φ, T or S go NaN too
    simulation.callbacks[:tracer_nan_checker] = Callback(NaNChecker(; fields = (; φ, T, S), erroring = true),
                                                         IterationInterval(100))

    mkpath(data_dir)

    if !isnothing(field_interval)
        simulation.output_writers[:fields] = JLD2Writer(model, (; u, w, T, S, φ); filename = filename * ".jld2",
                                                        dir = data_dir,
                                                        schedule = TimeInterval(field_interval),
                                                        overwrite_files = true)
    end

    # Heat and salt budget time series (plotted by DD_plot.jl)
    if !isnothing(integrals_interval)
        simulation.output_writers[:integrals] = JLD2Writer(model, (; heat = Integral(T - L * φ), salt = Integral((1 - φ) * S));
                                                           filename = filename * "_integrals.jld2",
                                                           dir = data_dir,
                                                           schedule = TimeInterval(integrals_interval),
                                                           overwrite_files = true)
    end

    run!(simulation)

    compute!(salt_integral)
    salt1 = sum(salt_integral)

    # Final state on cell centres, copied to the host
    u_c = Field(@at((Center, Center, Center), u))
    w_c = Field(@at((Center, Center, Center), w))
    compute!(u_c)
    compute!(w_c)
    host(f) = Array(interior(f))[:, 1, :]
    cpu_grid = on_architecture(CPU(), grid)

    # save variables now that they've taken their final values
    final_path = joinpath(data_dir, filename * "_final.jld2")  # apply anonymous function define by below lines to jldopen(final_path, "w"), referred to as file
    jldopen(final_path, "w") do file
        file["x"] = collect(xnodes(cpu_grid, Center()))
        file["z"] = collect(znodes(cpu_grid, Center()))
        file["t"] = time(simulation)
        file["ε"] = ε
        file["δ"] = δ
        file["stop_time"] = stop_time
        file["T"] = host(T)
        file["S"] = host(S)
        file["φ"] = host(φ)
        file["u"] = host(u_c)
        file["w"] = host(w_c)
        file["salt0"] = salt0
        file["salt1"] = salt1
        if track_heat
            compute!(H)
            file["heat0"] = H₀
            file["heat1"] = sum(H)
        end
    end

    return final_path
end

# Run one simulation with the defaults, unless this file was included as a library
if !(@isdefined(AS_LIBRARY) && AS_LIBRARY)
    run_DD(; stop_time = parse(Float64, get(ENV, "STOP_TIME", "15")))
end
