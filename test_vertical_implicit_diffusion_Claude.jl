# Check that vertically implicit diffusion actually diffuses, on the same stretched grid as DD_phase_field.jl.
# A Gaussian c(z) at z = 1 with no flow should spread as σ² = σ₀² + 2κt (constant κ, walls far away).

using Oceananigans
using Printf

const ε    = 1e-2
const Lz   = 2
const Δmin = ε / 4
const Δmax = 0.015
const h    = 0.15
const l    = 0.05

Δ(z) = Δmax - (Δmax - Δmin) * 0.5 * (tanh((z - 1 + h) / l) - tanh((z - 1 - h) / l))

function make_faces(Δ, Lz)
    f = [0.0]
    while f[end] < Lz
        push!(f, f[end] + Δ(f[end]))
    end
    return f .* (Lz / f[end])
end

z_faces = make_faces(Δ, Lz)
grid = RectilinearGrid(size = (8, length(z_faces) - 1), x = (0, 4), z = z_faces,
                       topology = (Periodic, Flat, Bounded))

κ  = 1.2e-2   # largest diffusivity in the DD run (κφ)
σ₀ = 0.05
t₁ = 0.5

c₀(x, z) = exp(-(z - 1)^2 / (2σ₀^2))
σ₁ = sqrt(σ₀^2 + 2κ * t₁)
c_exact = [σ₀ / σ₁ * exp(-(z - 1)^2 / (2σ₁^2)) for z in znodes(grid, Center())]

function run_case(name, closure, timestepper, Δt)
    model = NonhydrostaticModel(grid; timestepper, closure, tracers = :c)
    set!(model, c = c₀)
    simulation = Simulation(model; Δt, stop_time = t₁, verbose = false)
    run!(simulation)
    c = interior(model.tracers.c, 1, 1, :)
    @info @sprintf("%-28s Δt = %.1e   max c = %.4f (exact %.4f)   max|error| = %.2e",
                   name, Δt, maximum(c), maximum(c_exact), maximum(abs, c .- c_exact))
    return nothing
end

explicit = ScalarDiffusivity(κ = κ)
split    = (HorizontalScalarDiffusivity(κ = κ),
            VerticalScalarDiffusivity(VerticallyImplicitTimeDiscretization(); κ = κ))

Δz = minimum_zspacing(grid)

run_case("explicit RK3 (reference)", explicit, :RungeKutta3,          0.2 * Δz^2 / κ)
run_case("implicit-z QAB2",          split,    :QuasiAdamsBashforth2, 1e-3)
run_case("implicit-z RK3",           split,    :RungeKutta3,          1e-3)

# A max c close to 1 in either implicit case would mean the vertical diffusion was never applied.
