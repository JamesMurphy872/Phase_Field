# Volume penalisation method test case using mask from Hester et al 2020: Improving accuracy of volume penalised fluid-solid interactions

# Load some packages that we will need
using Oceananigans
using Printf
using Oceananigans.Fields
using JLD2

# Set the domain size, cylinder radius, and velocity scale
const R = 1e-2
const u₀ = 2e-2
const Lx = 5*R
const Ly = 3*R

# Set the grid size
const Nx = 800   # number of grid points in x-direction
const Ny = round(Int, Nx*Ly/Lx)  # number of grid points in y-direction
const ε = 4/Nx   # nondim BL length scale balancing model and discretisation error, lifted from Hester et al
# In order for volume penalisation to work, both ε and nondim damping timsecale η = Re*ε² must be small

# Construct a rectilinear grid that is periodic in x-direction and bounded in y-direction
grid = RectilinearGrid(size = (Nx, Ny),
                       x = (-Lx/2, Lx/2), y = (-Ly/2, Ly/2),
                       topology = (Periodic, Bounded, Flat)
)

r(x, y) = sqrt(x^2+y^2)

using SpecialFunctions: erf
Γ₁(r) = 0.5 * (1- erf(sqrt(π)*r)) # basic mask
Γ₂(r, c=R) = r <= -c ? 1.0 : r >= c ? 0.0 : Γ₁((r/c)/sqrt(1-r^2/c^2)) # compactified
δ = 3.8017928 # optimal zero shift scaling for compactified erf mask
Γ(x, y) = Γ₂((r(x,y)-R)/(δ*ε)) 

# # Γ := φ₀
# δ = 2.64822828 # optimal zero shift scaling for tanh mask
# Γ(x,y) = 0.5 * (1-tanh(2*(r(x,y)-R)/(δ*ε*R)))




const ν = 1.05e-6 # kinematic viscosity  of water
const τ = ε^2*R^2/ν # damping dimensional timescale

damping = Relaxation(rate = 1/τ, mask = Γ, target = 0)

# Default advection scheme is DNS
model = NonhydrostaticModel(grid;
              closure = ScalarDiffusivity(ν = ν),
              forcing=(u=damping, v=damping, w=damping)
)

uᵢ(x, y) = u₀ * (1-Γ(x, y))
vᵢ(x, y) = 0
wᵢ(x, y) = 0

set!(model, u = uᵢ, v = vᵢ, w = wᵢ)

Δx  = Lx / Nx
Δt₀ = min(τ/4, 0.5Δx/u₀, 0.5Δx^2/ν)
simulation = Simulation(model, Δt = Δt₀, stop_time = 2*Lx/u₀)
conjure_time_step_wizard!(simulation, IterationInterval(10);
                          cfl = 0.5, diffusive_cfl = 0.5, max_Δt = τ / 4)

function progress_message(sim)
    u = sim.model.velocities.u
    v = sim.model.velocities.v
    @info @sprintf("Iteration: %04d, time: %1.3f, Δt: %.2e, u = %.1e, v = %.1e",
                   iteration(sim), time(sim), sim.Δt, u, v)
    return nothing
end

add_callback!(simulation, progress_message, IterationInterval(100))

u, v, w = model.velocities
ω = ∂x(v) - ∂y(u)
s = sqrt(u^2 + v^2)

filename = "cylinder_flow"

simulation.output_writers[:fields] = JLD2Writer(model, (; ω, s); filename = filename * ".jld2",
                                                schedule = IterationInterval(10),
                                                overwrite_files = true)

run!(simulation)

# After the simulation is different, plot the results and save a movie
include("plot_cylinder_flow.jl")