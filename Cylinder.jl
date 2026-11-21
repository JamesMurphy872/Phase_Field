# Implement part of Hester et al phase field cylinder flow
# φ const in time
# Buoyancy = 0 for now, i.e. T and S are passive
#
# `julia --project=. Cylinder.jl` runs one simulation with the defaults of run_Cylinder; plot it
# afterwards with Cylinder_plot.jl. Cylinder_converge.jl instead includes this file (with
# AS_LIBRARY = true) and calls run_Cylinder for many (ε, δ).
# Environment overrides: ARCH, STOP_TIME, DATA_DIR.

using Oceananigans
using Printf
using Oceananigans.Fields
using JLD2
using Oceananigans.Operators
using Oceananigans.Diagnostics: NaNChecker
using Oceananigans.Architectures: on_architecture        # not exported at top level
using CUDA   # loads Oceananigans' CUDA extension so GPU() is available

# Architecture: ARCH=GPU or ARCH=CPU forces a choice; otherwise use a GPU if a working one is visible
const arch = let a = uppercase(get(ENV, "ARCH", CUDA.functional() ? "GPU" : "CPU"))
    a == "GPU" ? GPU() : a == "CPU" ? CPU() : error("ARCH must be CPU or GPU, got $a")
end
@info "Running on $arch with $(Threads.nthreads()) Julia thread(s)"

# Set parameters; ε and δ are arguments of run_Cylinder
const β = 1.51044385 # 4/δ*, where δ* is optimal zero shift scaling for tanh mask from Hester et al 2020a
const R = 0.5
const U = 1
const Lx = 2
const Lz = 2
const ν = 3e-3
const κ = 1e-2
const μ = 1e-2
const L = 1   # only used in the ∫(T − Lφ) diagnostic; φ is fixed, so there is no latent heat here
# N = 0
# B = 1
# In order for volume penalisation to work, both
# nondim BL length scale ε/R and
# nondim damping timsecale Re*(ε/R)² must be small

@inline u_forcing_func(x, z, t, u, φ, p) = -p.ν*φ*u/(p.β*p.ε)^2
@inline v_forcing_func(x, z, t, v, φ, p) = -p.ν*φ*v/(p.β*p.ε)^2
@inline w_forcing_func(x, z, t, w, φ, p) = -p.ν*φ*w/(p.β*p.ε)^2

@inline ∂xa∂xbᶠᶜᶜ(i, j, k, grid, a, b) = ∂xᶠᶜᶜ(i, j, k, grid, a) * ∂xᶠᶜᶜ(i, j, k, grid, b)
@inline ∂za∂zbᶜᶜᶠ(i, j, k, grid, a, b) = ∂zᶜᶜᶠ(i, j, k, grid, a) * ∂zᶜᶜᶠ(i, j, k, grid, b)

@inline function S_forcing_func(i, j, k, grid, clock, mf, p)
    ∇φ∇S = ℑxᶜᵃᵃ(i, j, k, grid, ∂xa∂xbᶠᶜᶜ, mf.φ, mf.S) +
            ℑzᵃᵃᶜ(i, j, k, grid, ∂za∂zbᶜᶜᶠ, mf.φ, mf.S)
     φ    = @inbounds mf.φ[i, j, k]
     return - p.μ * ∇φ∇S/(1-φ+p.δ)
end

"""
    run_Cylinder(; ε = 5e-3, δ = 1e-4, stop_time = 2Lx/U, kwargs...)

Run the fixed-cylinder flow with interface width `ε` and salt-equation regularisation `δ`
until `stop_time` (all nondimensional). Keyword arguments:

- `points_per_ε = 3`: uniform grid spacing Δx = Δz ≈ ε / points_per_ε, with Nx rounded up to a
  product of 2, 3 and 5 for the FFTs (Nx = 1200 at ε = 5e-3).
- `filename = "Cylinder"`, `data_dir`: output goes to `data_dir/filename*.jld2`.
- `field_interval = 0.02`: snapshot interval of ω, speed, T, S for Cylinder_plot.jl (`nothing` = off).
  When on, φ is also saved once to `filename * "_phi.jld2"`.
- `integrals_interval = 0.01`: interval of the heat/salt time series for Cylinder_plot.jl (`nothing` = off).
- `track_heat = true`: compute ∫(T − Lφ) dV at start and end.

Always writes `filename * "_final.jld2"` with the final fields at cell centres (u and w
interpolated), the grid nodes, and ∫(1 − φ)S dV at the start (`salt0`) and end (`salt1`);
plus `heat0`, `heat1` when `track_heat`. Returns the path of that file.
"""
function run_Cylinder(; ε = 5e-3, δ = 1e-4, stop_time = 2*Lx/U,
                        points_per_ε = 3,
                        filename = "Cylinder",
                        data_dir = get(ENV, "DATA_DIR", "Data"),
                        field_interval = 0.02,
                        integrals_interval = 0.01,
                        track_heat = true)

    # Resolve the interface: Δx ≤ ε / points_per_ε in both directions. Round Nx up to a product of
    # 2, 3 and 5 so the FFT pressure solver avoids slow (e.g. prime) sizes; 1200 at ε = 5e-3
    Nx = nextprod((2, 3, 5), round(Int, points_per_ε * Lx / ε))   # number of grid points in x-direction
    Nz = round(Int, Nx*Lz/Lx)                # number of grid points in z-direction

    # Construct a rectilinear grid that is periodic in x-direction and bounded in z-direction
    grid = RectilinearGrid(arch; size = (Nx, Nz),
                           x = (-Lx/2, Lx/2), z = (-Lz/2, Lz/2),
                           topology = (Periodic, Flat, Bounded)
    )

    @info @sprintf("Cylinder run: ε = %.3e, δ = %.1e, stop_time = %g, grid %d × %d", ε, δ, stop_time, Nx, Nz)

    p = (; ε, ν, κ, μ, β, δ)

    u_forcing = Forcing(u_forcing_func, parameters = p, field_dependencies=(:u, :φ))
    v_forcing = Forcing(v_forcing_func, parameters = p, field_dependencies=(:v, :φ))
    w_forcing = Forcing(w_forcing_func, parameters = p, field_dependencies=(:w, :φ))
    S_forcing = Forcing(S_forcing_func, discrete_form=true, parameters=p)

    # Add in coriolis later, here as placeholder for this test
    # DD is a lie, paper sets haline_contraction=0
    model = NonhydrostaticModel(grid;
                  tracers = (:T, :S, :φ), # only valid naming convention when using SeawaterBuoyancy()
                  tracer_advection = (T = Centered(), S = Centered(), φ = nothing),
                  closure = ScalarDiffusivity(ν = ν, κ = (T = κ, S = μ, φ = 0)),
                  forcing=(u=u_forcing, v=v_forcing, w=w_forcing, S=S_forcing),
                  coriolis = FPlane(latitude = 0)
                #   buoyancy = SeawaterBuoyancy(
                #     gravitational_acceleration=1,
                #     equation_of_state=LinearEquationOfState(
                #         thermal_expansion=B, haline_contraction=B*N))
    )

    r(x, z) = sqrt(x^2+z^2)
    φ₀(x, z) = 0.5*(1 - tanh((r(x,z)-R)/(2*ε)))
    u₀(x, z) = U * (1-φ₀(x, z))
    v₀(x, z) = 0
    w₀(x, z) = 0
    # Gaussian centred on the periodic seam x = ±1: sum the two images so T₀ is periodic in x
    gaussian(x, z) = exp(-(x^2 + z^2)/(2*(0.5)^2))
    T₀(x, z) = gaussian(x + 1, z) + gaussian(x - 1, z)
    S₀(x, z) = T₀(x, z)

    set!(model, u = u₀, v = v₀, w = w₀, φ = φ₀, T = T₀, S = S₀)

    τ = (β*ε)^2/ν
    Δx  = Lx / Nx
    # Explicit RK3 + 2D diffusion is stable only for κΔt/Δx² ≲ 0.31, so use 0.2
    Δt₀ = min(τ/4, 0.5Δx/U, 0.2Δx^2/max(ν, κ, μ))
    simulation = Simulation(model, Δt = Δt₀, stop_time = stop_time)
    conjure_time_step_wizard!(simulation, IterationInterval(10);
                              cfl = 0.5, diffusive_cfl = 0.2, max_Δt = τ / 4)

    function progress_message(sim)
        u, v, w = sim.model.velocities
        T, S, φ = sim.model.tracers
        @info @sprintf("Iteration: %04d, time: %1.3f, Δt: %.2e, max|u| = %.2e, max|w| = %.2e, max|T| = %.2e, max|S| = %.2e",
                       iteration(sim), time(sim), sim.Δt,
                       maximum(abs, u), maximum(abs, w), maximum(abs, T), maximum(abs, S))
        return nothing
    end

    add_callback!(simulation, progress_message, TimeInterval(0.05))

    u, v, w = model.velocities
    T, S, φ = model.tracers

    # The default NaN checker only watches u; stop the run if T or S go NaN too
    simulation.callbacks[:tracer_nan_checker] = Callback(NaNChecker(; fields = (; T, S), erroring = true),
                                                         IterationInterval(100))

    # Budgets: φ is fixed and T is unforced, so ∫(T − Lφ) should stay constant to round-off;
    # the drift of ∫(1 − φ)S measures salt leaking through the Neumann (no-flux) treatment at the
    # cylinder edge. Each integral is a 1×1×1 field; sum returns its value without GPU scalar indexing.
    salt_integral = Field(Integral((1 - φ) * S))
    compute!(salt_integral)
    salt0 = sum(salt_integral)

    if track_heat
        H = Field(Integral(T - L * φ))
        compute!(H)
        H₀ = sum(H)
    end

    mkpath(data_dir)   # jldsave below doesn't create it

    if !isnothing(field_interval)
        ω = ∂z(u) - ∂x(w)
        s = sqrt(u^2 + w^2)

        # φ never changes, so save it once instead of with every snapshot
        # Copy the whole interior to the host before slicing so this also works on the GPU
        jldsave(joinpath(data_dir, filename * "_phi.jld2"); φ = Array(interior(φ))[:, 1, :])

        simulation.output_writers[:fields] = JLD2Writer(model, (; ω, s, T, S); filename = filename * ".jld2",
                                                        dir = data_dir,
                                                        schedule = TimeInterval(field_interval),
                                                        overwrite_files = true)
    end

    # Heat and salt budget time series (plotted by Cylinder_plot.jl)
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
    final_path = joinpath(data_dir, filename * "_final.jld2")
    jldopen(final_path, "w") do file # apply anonymous function define by below lines to jldopen(final_path, "w"), referred to as file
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
    run_Cylinder(; stop_time = parse(Float64, get(ENV, "STOP_TIME", string(2*Lx/U))))
end
