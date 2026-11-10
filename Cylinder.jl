# Implement part of Hester et al phase field cylinder flow
# φ const in time
# Buoyancy = 0 for now, i.e. T and S are passive

using Oceananigans
using Printf
using Oceananigans.Fields
using JLD2
using Oceananigans.Operators
using Oceananigans.Diagnostics: NaNChecker
using CUDA   # loads Oceananigans' CUDA extension so GPU() is available

# Architecture: ARCH=GPU or ARCH=CPU forces a choice; otherwise use a GPU if a working one is visible
const arch = let a = uppercase(get(ENV, "ARCH", CUDA.functional() ? "GPU" : "CPU"))
    a == "GPU" ? GPU() : a == "CPU" ? CPU() : error("ARCH must be CPU or GPU, got $a")
end
@info "Running on $arch with $(Threads.nthreads()) Julia thread(s)"

# Set parameters
const β = 1.51044385 # 4/δ*, where δ* is optimal zero shift scaling for tanh mask from Hester et al 2020a
R = 0.5
U = 1
Lx = 2
Lz = 2
ν = 3e-3
κ = 1e-2
μ = 1e-2
δ = 1e-4
L = 1   # only used in the ∫(T − Lφ) diagnostic; φ is fixed, so there is no latent heat here
# N = 0
# B = 1
ε = 5e-3 # dimensional
# In order for volume penalisation to work, both
# nondim BL length scale ε/R and

# nondim damping timsecale Re*(ε/R)² must be small

# Set the grid size
const Nx = 1200   # number of grid points in x-direction
const Nz = round(Int, Nx*Lz/Lx)  # number of grid points in y-direction

# Construct a rectilinear grid that is periodic in x-direction and bounded in y-direction
grid = RectilinearGrid(arch; size = (Nx, Nz),
                       x = (-Lx/2, Lx/2), z = (-Lz/2, Lz/2),
                       topology = (Periodic, Flat, Bounded)
)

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
simulation = Simulation(model, Δt = Δt₀, stop_time = 2*Lx/U)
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
ω = ∂z(u) - ∂x(w)
s = sqrt(u^2 + w^2)

filename = "Cylinder"
data_dir = "Data"
mkpath(data_dir)   # jldsave below doesn't create it

# φ never changes, so save it once instead of with every snapshot
# Copy the whole interior to the host before slicing so this also works on the GPU
jldsave(joinpath(data_dir, filename * "_phi.jld2"); φ = Array(interior(φ))[:, 1, :])

simulation.output_writers[:fields] = JLD2Writer(model, (; ω, s, T, S); filename = filename * ".jld2",
                                                dir = data_dir,
                                                schedule = TimeInterval(0.02),
                                                overwrite_files = true)

# Heat and salt budgets: φ is fixed and T is unforced, so ∫(T − Lφ) should stay constant to round-off;
# the drift of ∫(1 − φ)S measures salt leaking through the Neumann (no-flux) treatment at the cylinder edge
simulation.output_writers[:integrals] = JLD2Writer(model, (; heat = Integral(T - L * φ), salt = Integral((1 - φ) * S));
                                                   filename = filename * "_integrals.jld2",
                                                   dir = data_dir,
                                                   schedule = TimeInterval(0.01),
                                                   overwrite_files = true)

run!(simulation)

# After the simulation is done, plot the results and save a movie
include("Cylinder_plot.jl")
