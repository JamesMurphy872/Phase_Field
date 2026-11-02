using Oceananigans, JLD2, CairoMakie

# Set the filename (without the extension)
filename = "cylinder_flow"

ω_timeseries = FieldTimeSeries(filename * ".jld2", "ω")
s_timeseries = FieldTimeSeries(filename * ".jld2", "s")

times = ω_timeseries.times

set_theme!(Theme(fontsize = 20))

ωpeak = [maximum(abs, interior(ω_timeseries[n])) for n in eachindex(times)]
ωfig = lines(times, ωpeak; axis = (yscale = log10, xlabel = "t", ylabel = "max |ω|"))
save("omega_peak.png", ωfig)

fig = Figure(size = (1500, 500))

axis_kwargs = (xlabel = "x",
               ylabel = "y",
               aspect = DataAspect())

ax_ω = Axis(fig[2, 1]; title = "Vorticity", axis_kwargs...)
ax_s = Axis(fig[2, 2]; title = "Speed", axis_kwargs...)

n = Observable(1)

ω = @lift ω_timeseries[$n]
s = @lift s_timeseries[$n]

CairoMakie.heatmap!(ax_ω, ω; colormap = :balance)
CairoMakie.heatmap!(ax_s, s; colormap = :speed)

title = @lift "t = $(round(times[$n], digits=2))"
Label(fig[1, 1:2], title, fontsize=24, tellwidth=false)

# resize_to_layout!(fig)

frames = 1:length(times)

@info "Making a neat animation of vorticity and speed..."

record(fig, "cylinder_flow.mp4", frames, framerate=24) do i
    n[] = i
end