using Oceananigans, JLD2, CairoMakie

# Set the filename (without the extension)
filename = "Neumann_flux_cylinder_flow"

Nt = jldopen(filename * ".jld2") do file
    length(keys(file["timeseries/t"]))
end

backend = Nt > 20 ? InMemory(20) : InMemory()
ω_timeseries = FieldTimeSeries(filename * ".jld2", "ω"; backend)
s_timeseries = FieldTimeSeries(filename * ".jld2", "s"; backend)
T_timeseries = FieldTimeSeries(filename * ".jld2", "T"; backend)
S_timeseries = FieldTimeSeries(filename * ".jld2", "S"; backend)
φ_timeseries = FieldTimeSeries(filename * ".jld2", "φ"; backend)

times = ω_timeseries.times

set_theme!(Theme(fontsize = 20))

ωpeak = [maximum(abs, interior(ω_timeseries[n])) for n in eachindex(times)]
ωfig = lines(times, ωpeak; axis = (yscale = log10, xlabel = "t", ylabel = "max |ω|"))
save("Neumann_flux_omega_peak.png", ωfig)

fig = Figure(size = (1500, 1100))

axis_kwargs = (xlabel = "x",
               ylabel = "z",
               aspect = DataAspect())

ax_ω = Axis(fig[2, 1]; title = "Vorticity", axis_kwargs...)
ax_s = Axis(fig[2, 2]; title = "Speed", axis_kwargs...)
ax_T = Axis(fig[3, 1]; title = "Temperature", axis_kwargs...)
ax_S = Axis(fig[3, 2]; title = "Bulk Salinity", axis_kwargs...)

n = Observable(1)

grid = S_timeseries.grid
xc = xnodes(grid, Center())
zc = znodes(grid, Center())

Sbulk = @lift Array(interior(Field((1 - φ_timeseries[$n]) * S_timeseries[$n]), :, 1, :))
ω = @lift ω_timeseries[$n]
s = @lift s_timeseries[$n]
T = @lift T_timeseries[$n]
φ = @lift φ_timeseries[$n]

CairoMakie.heatmap!(ax_S, xc, zc, Sbulk; colormap = :haline)
CairoMakie.heatmap!(ax_s, s; colormap = :speed)
CairoMakie.heatmap!(ax_T, T; colormap = :thermal)
CairoMakie.heatmap!(ax_S, S; colormap = :haline)

# Interface: the φ = 1/2 contour on every panel
for ax in (ax_u, ax_w, ax_T, ax_S)
    contour!(ax, φ; levels = [0.5], color = :black, linewidth = 1.5)
end

title = @lift "t = $(round(times[$n], digits=2))"
Label(fig[1, 1:2], title, fontsize=24, tellwidth=false)

# resize_to_layout!(fig)

frames = 1:length(times)

@info "Making a neat animation of ω, speed, T, and S..."

record(fig, "Neumann_flux_cylinder_flow.mp4", frames, framerate=50) do i
    n[] = i
end