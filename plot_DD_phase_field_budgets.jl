using Oceananigans, JLD2, CairoMakie

# Set the filename (without the extension)
filename = "DD_phase_field"

# Simulation output is read from Data/; figures and animations go to Plots/ (both relative to the working directory)
data_dir  = "Data"
plots_dir = "Plots"
mkpath(plots_dir)

fields_path    = joinpath(data_dir, filename * ".jld2")
integrals_path = joinpath(data_dir, filename * "_integrals.jld2")

Nt = jldopen(fields_path) do file
    length(keys(file["timeseries/t"]))
end

backend = Nt > 20 ? InMemory(20) : InMemory()
u_timeseries = FieldTimeSeries(fields_path, "u"; backend)
w_timeseries = FieldTimeSeries(fields_path, "w"; backend)
T_timeseries = FieldTimeSeries(fields_path, "T"; backend)
S_timeseries = FieldTimeSeries(fields_path, "S"; backend)
φ_timeseries = FieldTimeSeries(fields_path, "φ"; backend)

times = u_timeseries.times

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
##### Peak velocity
#####

# u = 0 at t = 0, which a log axis can't show, so start from the second snapshot
upeak = [maximum(abs, interior(u_timeseries[n])) for n in eachindex(times)]
ufig = lines(times[2:end], upeak[2:end]; axis = (yscale = log10, xlabel = "t", ylabel = "max |u|"))
save(joinpath(plots_dir, "DD_phase_field_u_peak.png"), ufig)

#####
##### Animation
#####

fig = Figure(size = (1500, 1100))

axis_kwargs = (xlabel = "x",
               ylabel = "z",
               aspect = DataAspect())

ax_u = Axis(fig[2, 1]; title = "u", axis_kwargs...)
ax_w = Axis(fig[2, 2]; title = "w", axis_kwargs...)
ax_T = Axis(fig[3, 1]; title = "Temperature", axis_kwargs...)
ax_S = Axis(fig[3, 2]; title = "Bulk salinity (1 − φ)S", axis_kwargs...)

n = Observable(1)

grid = S_timeseries.grid
xc = xnodes(grid, Center())
zc = znodes(grid, Center())

Sbulk = @lift Array(interior(Field((1 - φ_timeseries[$n]) * S_timeseries[$n]), :, 1, :))
u = @lift u_timeseries[$n]
w = @lift w_timeseries[$n]
T = @lift T_timeseries[$n]
φ = @lift φ_timeseries[$n]

heatmap!(ax_S, xc, zc, Sbulk; colormap = :haline)
heatmap!(ax_u, u; colormap = :balance)
heatmap!(ax_w, w; colormap = :balance)
heatmap!(ax_T, T; colormap = :thermal)

# Interface: the φ = 1/2 contour on every panel (φ evolves, so it is redrawn every frame)
for ax in (ax_u, ax_w, ax_T, ax_S)
    contour!(ax, φ; levels = [0.5], color = :black, linewidth = 1.5)
end

title = @lift "t = $(round(times[$n], digits=2))"
Label(fig[1, 1:2], title, fontsize=24, tellwidth=false)

frames = 1:length(times)

@info "Making a neat animation of u, w, T, and S..."

record(fig, joinpath(plots_dir, "DD_phase_field.mp4"), frames, framerate=50) do i
    n[] = i
end
