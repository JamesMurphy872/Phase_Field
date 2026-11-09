using Oceananigans, JLD2, CairoMakie

# Set the filename (without the extension)
filename = "Neumann_flux_cylinder_flow"

# Simulation output is read from Data/; figures and animations go to Plots/ (both relative to the working directory)
data_dir  = "Data"
plots_dir = "Plots"
mkpath(plots_dir)

fields_path    = joinpath(data_dir, filename * ".jld2")
integrals_path = joinpath(data_dir, filename * "_integrals.jld2")
phi_path       = joinpath(data_dir, filename * "_phi.jld2")

Nt = jldopen(fields_path) do file
    length(keys(file["timeseries/t"]))
end

backend = Nt > 20 ? InMemory(20) : InMemory()
ω_timeseries = FieldTimeSeries(fields_path, "ω"; backend)
s_timeseries = FieldTimeSeries(fields_path, "s"; backend)
T_timeseries = FieldTimeSeries(fields_path, "T"; backend)
S_timeseries = FieldTimeSeries(fields_path, "S"; backend)

times = ω_timeseries.times

set_theme!(Theme(fontsize = 20))

#####
##### Heat and salt budgets
#####

# Each saved integral is a 1×1×1 array
t_int, heat, salt = jldopen(integrals_path) do file
    iterations = keys(file["timeseries/t"])
    t    = [file["timeseries/t/$i"] for i in iterations]
    heat = [file["timeseries/heat/$i"][1] for i in iterations]
    salt = [file["timeseries/salt/$i"][1] for i in iterations]
    return t, heat, salt
end

budget_fig = Figure(size = (900, 700))
ax_heat = Axis(budget_fig[1, 1]; xlabel = "t", ylabel = "relative change", title = "∫(T − Lφ) dV")
ax_salt = Axis(budget_fig[2, 1]; xlabel = "t", ylabel = "relative change", title = "∫(1 − φ)S dV")
lines!(ax_heat, t_int, (heat .- heat[1]) ./ abs(heat[1]))
lines!(ax_salt, t_int, (salt .- salt[1]) ./ abs(salt[1]))
save(joinpath(plots_dir, filename * "_budgets.png"), budget_fig)

#####
##### Peak vorticity
#####

ωpeak = [maximum(abs, interior(ω_timeseries[n])) for n in eachindex(times)]
ωfig = lines(times, ωpeak; axis = (yscale = log10, xlabel = "t", ylabel = "max |ω|"))
save(joinpath(plots_dir, "Neumann_flux_omega_peak.png"), ωfig)

#####
##### Animation
#####

fig = Figure(size = (1500, 1100))

axis_kwargs = (xlabel = "x",
               ylabel = "z",
               aspect = DataAspect())

ax_ω = Axis(fig[2, 1]; title = "Vorticity", axis_kwargs...)
ax_s = Axis(fig[2, 2]; title = "Speed", axis_kwargs...)
ax_T = Axis(fig[3, 1]; title = "Temperature", axis_kwargs...)
ax_S = Axis(fig[3, 2]; title = "Bulk salinity (1 − φ)S", axis_kwargs...)

grid = T_timeseries.grid
xc = xnodes(grid, Center())
zc = znodes(grid, Center())

# φ is fixed in time: load it once as a plain (Nx, Nz) array
φc = jldopen(phi_path) do file
    file["φ"]
end

n = Observable(1)

ω = @lift ω_timeseries[$n]
s = @lift s_timeseries[$n]
T = @lift T_timeseries[$n]
Sbulk = @lift Array(interior(S_timeseries[$n], :, 1, :)) .* (1 .- φc)   # salt per total volume

heatmap!(ax_ω, ω; colormap = :balance)
heatmap!(ax_s, s; colormap = :speed)
heatmap!(ax_T, T; colormap = :thermal)
heatmap!(ax_S, xc, zc, Sbulk; colormap = :haline)

# Cylinder outline (φ = 1/2), drawn once since φ is fixed
for ax in (ax_ω, ax_s, ax_T, ax_S)
    contour!(ax, xc, zc, φc; levels = [0.5], color = :black, linewidth = 1.5)
end

title = @lift "t = $(round(times[$n], digits=2))"
Label(fig[1, 1:2], title, fontsize=24, tellwidth=false)

frames = 1:length(times)

@info "Making a neat animation of ω, speed, T, and salt..."

record(fig, joinpath(plots_dir, "Neumann_flux_cylinder_flow.mp4"), frames, framerate=50) do i
    n[] = i
end
