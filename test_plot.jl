using CairoMakie, SpecialFunctions

R = 1e-2
u₀ = 2e-2
Lx = 5*R
Ly = 3*R

# Set the grid size
Nx = 1024   # number of grid points in x-direction
Ny = round(Int, Nx*Ly/Lx)  # number of grid points in y-direction
ε = 4/Nx   # nondim BL length scale balancing model and discretisation error, lifted from Hester et al
# In order for volume penalisation to work, both ε and nondim damping timsecale η = Re*ε² must be small


Γ₁(r) = 0.5 * (1- erf(sqrt(π)*r)) # basic mask
Γ₂(r, c=R) = r <= -c ? 1.0 : r >= c ? 0.0 : Γ₁((r/c)/sqrt(1-r^2/c^2)) # compactified
Γ(r) = Γ₂((r-R)/(3.8017928*ε)) # optimal zero shift scaling for mask

x = range(-0.05, 0.05; length = 2001)    # dimensionless wall-normal coordinate, + into fluid

fig = Figure(size = (720, 420))
ax  = Axis(fig[1, 1]; xlabel = "x", ylabel = "Γ̂(x)", title = "Normalised mask profiles")
lines!(ax, x, Γ₁.(x);   label = "Γ̂_erf",     linewidth = 2)
lines!(ax, x, Γ₂.(x); label = "Γ̂_[erf;1]", linewidth = 2)
# vlines!(ax, [-1, 1]; color = :gray, linestyle = :dash)
axislegend(ax)

# save("mask_profiles_makie.png", fig)
fig    # displays the figure in the REPL/IDE/notebook