# Phase Field method numerical validation. Attempts to roughly replicate Hester et 
# al 2020: "Improved phase-field models of melting and dissolution in multi-component 
# flows" Section 4b

using Oceananigans
using Printf
using Oceananigans.Fields
using JLD2
using Oceananigans.Operators
# using Oceananigans.Grids: node

# Values taken from Table 1
ε = 1e-2 # dimensional, highest test ε in paper
ν = 1e-2
κ = 1e-2
μ = 1e-2
L = 1
m = 0.2
N = 0
B = 1
δ = 1e-4 # actually taken from inline mention

# Note initial conditions are hardcoded, change that in the unlikely event of reuse
const Lx = 4
const Nx = 512
const Lz = 2
const Δmin   = ε / 4          # spacing in the interface band
const Δmax   = 0.015          # bulk spacing
const l      = 0.15           # blend width; larger l → gentler stretching
const β = 1.51044385 # 4/δ, where δ is optimal zero shift scaling for tanh mask


# Target spacing: Δmin inside [z1, z2], Δmax outside, tanh blend in between
Δ(z) = Δmax - (Δmax - Δmin) * 0.5 * (tanh((z - 1 + l) / l) - tanh((z - 1 - l) / l))

# March upward from z = 0, then rescale so the top face is exactly Lz
function make_faces(Δ, Lz)
    f = [0.0]
    while f[end] < Lz
        push!(f, f[end] + Δ(f[end]))
    end
    return f .* (Lz / f[end])
end

z_faces = make_faces(Δ, Lz)
Nz = length(z_faces) - 1

grid = RectilinearGrid(size = (Nx, Nz),
                       x = (0, Lx),
                       z = z_faces,
                       topology = (Periodic, Flat, Bounded))

# Other BCs are default or smoothed
@inline u_bcs = FieldBoundaryConditions(bottom = ValueBoundaryCondition(0))

@inline u_forcing_func(x, z, t, u, φ, p) = -p.ν*φ*u/(p.β*p.ε)^2
@inline v_forcing_func(x, z, t, v, φ, p) = -p.ν*φ*v/(p.β*p.ε)^2
@inline w_forcing_func(x, z, t, w, φ, p) = -p.ν*φ*w/(p.β*p.ε)^2
@inline φ_forcing_func(x, z, t, φ, T, S, p) = -(6*p.κ/(5*p.L*p.ε^3))*φ*(1-φ)*(p.γ*(1-2φ) + p.ε*(T + p.m*S))


@inline function ∂ₜφ(i, j, k, grid, clock, mf, p)
    φ    = @inbounds mf.φ[i, j, k]
    T    = @inbounds mf.T[i, j, k]
    S    = @inbounds mf.S[i, j, k]
    return 6*p.γ*p.κ/(5*p.ε*p.L) * ∇²ᶜᶜᶜ(i, j, k, grid, mf.φ) + φ_forcing_func(0, 0, clock.time, φ, T, S, p) # automonous system allows dummy zeros
end

@inline T_forcing_func(i, j, k, grid, clock, mf, p) = p.L * ∂ₜφ(i, j, k, grid, clock, mf, p)


@inline ∂xa∂xbᶠᶜᶜ(i, j, k, grid, a, b) = ∂xᶠᶜᶜ(i, j, k, grid, a) * ∂xᶠᶜᶜ(i, j, k, grid, b)
@inline ∂za∂zbᶜᶜᶠ(i, j, k, grid, a, b) = ∂zᶜᶜᶠ(i, j, k, grid, a) * ∂zᶜᶜᶠ(i, j, k, grid, b)

@inline function S_forcing_func(i, j, k, grid, clock, mf, p)
    ∇φ∇S = ℑxᶜᵃᵃ(i, j, k, grid, ∂xa∂xbᶠᶜᶜ, mf.φ, mf.S) +
            ℑzᵃᵃᶜ(i, j, k, grid, ∂za∂zbᶜᶜᶠ, mf.φ, mf.S)
     S    = @inbounds mf.S[i, j, k]
     φ    = @inbounds mf.φ[i, j, k]
     return (S*∂ₜφ(i, j, k, grid, clock, mf, p) - p.mu * ∇φ∇S)/(1-φ+p.δ)
end


p = (; ε, ν, κ, μ, L, m, N, B, β, δ)

u_forcing = Forcing(u_forcing_func, parameters = p, field_dependencies=(:u, :φ))
v_forcing = Forcing(v_forcing_func, parameters = p, field_dependencies=(:v, :φ))
w_forcing = Forcing(w_forcing_func, parameters = p, field_dependencies=(:w, :φ))
φ_forcing = Forcing(φ_forcing_func, parameters = p, field_dependencies=(:φ, :T, :S))
T_forcing = Forcing(T_forcing_func, discrete_form=true, parameters=p)  
S_forcing = Forcing(S_forcing_func, discrete_form=true, parameters=p)

# Add in coriolis later, here as placeholder for this test
# DD is a lie, paper sets haline_contraction=0
model = NonhydrostaticModel(grid;
              tracers = (:T, :S, :φ), # only valid naming convention when using SeawaterBuoyancy()
              tracer_advection = (T = Centred(), S = Centred(), φ = nothing),
              closure = ScalarDiffusivity(ν = ν, κ = (T = κ, S = μ, φ = 6*γ*κ/(5*ε*L))),
              forcing=(u=u_forcing, v=v_forcing, w=w_forcing, T=T_forcing, S=S_forcing, φ=φ_forcing),
              coriolis = FPlane(latitude = 0),
              boundary_conditions = (u = u_bcs),
              buoyancy = SeawaterBuoyancy(
                gravitational_acceleration=1,
                equation_of_state=LinearEquationOfState(
                    thermal_expansion=B, haline_contraction=B*N))
)

u₀(x, z) = 0
v₀(x, z) = 0
w₀(x, z) = 0
φ₀(x, z) = 0.5*(1 + tanh((z-1)/(2*ε)))
T₀(x, z) = 1 − z + exp(25*((x − 2)^2 + (z − 0.5)^2))
S₀(x, z) = 0.05 + (1 − 0.05)*0.5*(1 − tanh(10*(z − 0.5)))

set!(model, u = u₀, v =v₀, w = w₀, φ = φ₀, T = T₀, S = S₀)

# Δx  = Lx / Nx
# Δt₀ = min(τ/4, 0.5Δx/u₀, 0.5Δx^2/ν)
# simulation = Simulation(model, Δt = Δt₀, stop_time = 2*Lx/u₀)
# conjure_time_step_wizard!(simulation, IterationInterval(10);
#                           cfl = 0.5, diffusive_cfl = 0.5, max_Δt = τ / 4)

# function progress_message(sim)
#     u = sim.model.velocities.u
#     v = sim.model.velocities.v
#     @info @sprintf("Iteration: %04d, time: %1.3f, Δt: %.2e, u = %.1e, v = %.1e",
#                    iteration(sim), time(sim), sim.Δt, u, v)
#     return nothing
# end

# add_callback!(simulation, progress_message, IterationInterval(100))

# u, v, w = model.velocities
# ω = ∂x(v) - ∂y(u)
# s = sqrt(u^2 + v^2)

# filename = "cylinder_flow"

# simulation.output_writers[:fields] = JLD2Writer(model, (; ω, s); filename = filename * ".jld2",
#                                                 schedule = IterationInterval(10),
#                                                 overwrite_files = true)

# run!(simulation)

# # After the simulation is different, plot the results and save a movie
# include("plot_cylinder_flow.jl")