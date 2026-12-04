# Shared machinery for DD_converge.jl and Cylinder_converge.jl: run a cross sweep of (ε, δ),
# measure salt leakage, estimate convergence orders, plot, and (once reference data exists)
# compute L¹/L∞ errors. The including script first includes DD.jl or Cylinder.jl to define the
# simulation function, which must accept the keywords passed in run_one and write
# `data_dir/filename * "_final.jld2"`; results are read back from that file.

using JLD2, Printf, CairoMakie

relative_leakage(x0, x1) = abs(x1 - x0) / abs(x0)

run_name(prefix, ε, δ) = @sprintf("%s_eps=%.3e_delta=%.1e", prefix, ε, δ)
final_path(dir, prefix, ε, δ) = joinpath(dir, run_name(prefix, ε, δ) * "_final.jld2")

"""True if `path` holds a final snapshot of a run that reached `stop_time`."""
function is_complete(path, stop_time)
    isfile(path) || return false
    try
        return jldopen(path) do file
            isapprox(file["stop_time"], stop_time) && isapprox(file["t"], stop_time; rtol = 1e-6)
        end
    catch
        return false
    end
end

"""
Run `runs[n]` with `runfunc`, writing to `dir`, unless it already finished with the same
`stop_time` (and not `overwrite`). Heat is tracked only for `heat_run`. Errors propagate.
"""
function run_one(runfunc, prefix, runs, n; stop_time, data_dir, heat_run, overwrite = false)
    ε, δ = runs[n]
    path = final_path(data_dir, prefix, ε, δ)
    tag = @sprintf("[%d/%d] ε = %.3e, δ = %.1e", n, length(runs), ε, δ)
    if !overwrite && is_complete(path, stop_time)
        @info "$tag: already complete, skipping ($path)"
        return nothing
    end
    # Otherwise a forced rerun would resume from a stale checkpoint
    overwrite && rm(joinpath(data_dir, run_name(prefix, ε, δ) * "_checkpoint.jld2"); force = true)
    @info "$tag: starting"
    result = nothing
    elapsed = @elapsed result = runfunc(; ε, δ, stop_time,
                                          filename = run_name(prefix, ε, δ),
                                          data_dir = data_dir,
                                          field_interval = nothing,
                                          integrals_interval = nothing,
                                          track_heat = (ε, δ) == heat_run)
    if isnothing(result)   # run_DD returns nothing when it stops at its wall-time limit
        @info @sprintf("%s: paused at the wall-time limit after %.1f s (checkpoint saved)", tag, elapsed)
    else
        @info @sprintf("%s: finished in %.1f s", tag, elapsed)
    end
    return nothing
end

"""
Slurm array task: run only `runs[task]` (1-based `SLURM_ARRAY_TASK_ID`). Errors are not caught,
so a failed run marks its array element FAILED. Spare tasks (task > length(runs)) do nothing;
an array too small to cover every run (`task_max < length(runs)`) is an error.
"""
function run_task(runfunc, prefix, runs, task, task_max; kwargs...)
    if task_max < length(runs)
        error("The Slurm array ends at task $task_max but there are $(length(runs)) runs; " *
              "submit with --array=1-$(length(runs))")
    end
    if !(1 ≤ task ≤ length(runs))
        @info "Array task $task: no run with this index (there are $(length(runs))); nothing to do"
        return nothing
    end
    @info "Array task $task of $(length(runs)): ε = $(runs[task][1]), δ = $(runs[task][2])"
    return run_one(runfunc, prefix, runs, task; kwargs...)
end

"""Salt leakage of every completed run, and heat leakage of `heat_run`."""
function load_results(prefix, runs; stop_time, dir, heat_run)
    ε = Float64[]
    δ = Float64[]
    salt = Float64[]
    paths = String[]
    heat = NaN
    for (e, d) in runs
        path = final_path(dir, prefix, e, d)
        if !is_complete(path, stop_time)
            @warn @sprintf("No complete output for ε = %.3e, δ = %.1e; leaving it out", e, d)
            continue
        end
        jldopen(path) do file
            push!(ε, e)
            push!(δ, d)
            push!(paths, path)
            push!(salt, relative_leakage(file["salt0"], file["salt1"]))
            if (e, d) == heat_run
                if haskey(file, "heat0")
                    heat = relative_leakage(file["heat0"], file["heat1"])
                else
                    @warn "Run $path has no heat integral (was it run with track_heat = false?)"
                end
            end
        end
    end
    return (; ε, δ, salt, paths, heat, heat_run)
end

#####
##### Convergence orders, tables and plots
#####

"""Least-squares slope of log y against log x over the points with x, y > 0 (NaN if < 2 points)."""
function fit_order(x, y)
    keep = (x .> 0) .& (y .> 0) .& isfinite.(y)
    count(keep) < 2 && return NaN
    lx = log.(x[keep])
    ly = log.(y[keep])
    mx = sum(lx) / length(lx)
    my = sum(ly) / length(ly)
    return sum((lx .- mx) .* (ly .- my)) / sum((lx .- mx) .^ 2)
end

"""(x, salt leakage) along one leg of the cross (`which = :ε` at δ₀, or `:δ` at ε₀), sorted by x."""
function sweep(res, which, ε₀, δ₀)
    sel = which == :ε ? res.δ .== δ₀ : res.ε .== ε₀
    x = which == :ε ? res.ε[sel] : res.δ[sel]
    y = res.salt[sel]
    p = sortperm(x)
    return x[p], y[p]
end

function print_summary(res, ε₀, δ₀)
    for (which, fixed) in ((:ε, @sprintf("δ = %.1e", δ₀)), (:δ, @sprintf("ε = %.3e", ε₀)))
        x, y = sweep(res, which, ε₀, δ₀)
        println("\nSalt leakage vs $which at $fixed")
        @printf("  %-10s  %-12s %s\n", which, "leakage", "local order")
        for i in eachindex(x)
            local_order = i == 1 ? "" : @sprintf("%.2f", log(y[i] / y[i-1]) / log(x[i] / x[i-1]))
            @printf("  %.3e   %.3e    %s\n", x[i], y[i], local_order)
        end
        @printf("  fitted order: %.2f\n", fit_order(x, y))
    end
    @printf("\nHeat leakage at ε = %.3e, δ = %.1e: %.3e   (eps(Float64) = %.3e)\n\n",
            res.heat_run..., res.heat, eps(Float64))
    return nothing
end

"""Salt leakage vs ε (at δ₀) and vs δ (at ε₀) on log axes, with ∝x and ∝x² guides."""
function plot_leakage(res, ε₀, δ₀, path; title)
    fig = Figure(size = (1300, 720), fontsize = 18)
    Label(fig[1, 1:2], title; fontsize = 20, tellwidth = false)

    for (col, (which, fixed)) in enumerate(((:ε, @sprintf("δ = %.0e", δ₀)), (:δ, @sprintf("ε = %.0e", ε₀))))
        name = string(which)
        x, y = sweep(res, which, ε₀, δ₀)
        ax = Axis(fig[2, col]; xscale = log10, yscale = log10, xlabel = name,
                  ylabel = "relative salt leakage", title = "vs $name at $fixed")

        keep = (y .> 0) .& isfinite.(y)
        any(.!keep) && @warn "Leaving non-positive or non-finite salt leakage at $name = $(x[.!keep]) off the log plot"
        x, y = x[keep], y[keep]
        isempty(x) && continue

        scatterlines!(ax, x, y; label = @sprintf("salt (fitted order %.2f)", fit_order(x, y)))
        if length(x) ≥ 2
            xs = [x[1], x[end]]
            lines!(ax, xs, y[end] .* (xs ./ x[end]);      color = :gray,  linestyle = :dash, label = "∝ $name")
            lines!(ax, xs, y[end] .* (xs ./ x[end]) .^ 2; color = :black, linestyle = :dash, label = "∝ $(name)²")
        end
        # Below the axis, so it never hides data
        Legend(fig[3, col], ax; orientation = :horizontal, framevisible = false, tellwidth = false)
    end

    heat_text = isnan(res.heat) ? "Heat leakage: not available" :
        @sprintf("Heat leakage |Δ∫(T − Lφ) dV| / |∫(T − Lφ) dV(0)| at ε = %.0e, δ = %.0e:  %.2e   (eps(Float64) = %.2e)",
                 res.heat_run..., res.heat, eps(Float64))
    Label(fig[4, 1:2], heat_text; tellwidth = false)

    save(path, fig)
    @info "Saved $path"
    return fig
end

#####
##### Comparison with reference data
#####

# For DD, the reference .jld2 is produced by DD_reference.jl (Hester's Dedalus sharp-interface run,
# resampled). Cylinder has no reference. Format (nondimensional, same domain and coordinates as the sims):
#   "t"                 :: Float64          time of the snapshot; must equal the sims' final time
#   "x", "z"            :: Vector{Float64}  coordinates of the reference points (rectilinear, may be stretched)
#   "T", "S", "u", "w"  :: Matrix{Float64}  fields at those points, size (length(x), length(z))
#   "fluid"             :: BitMatrix        (optional) true where errors are measured, i.e. the fluid domain
#   "φ"                 :: Matrix{Float64}  (optional) gives the fluid mask φ < 1/2 when "fluid" is absent
#   "h"                 :: Vector{Float64}  (DD only) interface height at each x
function load_reference(path)
    if !isfile(path)
        @warn "Reference data not found at $path; skipping L¹/L∞ error norms"
        return nothing
    end
    return jldopen(path) do file
        Dict{String, Any}(k => file[k] for k in keys(file))
    end
end

"""
Height of the φ = 1/2 level set in each column of `φ` (size Nx × Nz, `z` the cell-centre
heights): linear interpolation between the lowest pair of cells that brackets 1/2. NaN if none.
"""
function interface_height(φ, z)
    h = fill(NaN, size(φ, 1))
    for i in axes(φ, 1)
        for k in 1:size(φ, 2) - 1
            a = φ[i, k] - 0.5
            b = φ[i, k+1] - 0.5
            if a == 0
                h[i] = z[k]
                break
            elseif a * b < 0
                h[i] = z[k] + a / (a - b) * (z[k+1] - z[k])
                break
            end
        end
    end
    return h
end

# Index i and weight w with xq ≈ (1 − w) x[i] + w x[i+1], clamped to the end values outside x
function bracket(x, xq)
    i = clamp(searchsortedlast(x, xq), 1, length(x) - 1)
    w = clamp((xq - x[i]) / (x[i+1] - x[i]), 0, 1)
    return i, w
end

interp1d(x, f, xq) = map(xq) do q
    i, w = bracket(x, q)
    (1 - w) * f[i] + w * f[i+1]
end

# Bilinear interpolation of f (on the rectilinear grid x × z) to the points xq × zq. Points
# outside the grid take the nearest edge value; across the periodic x seam this is a
# half-cell approximation.
function interp2d(x, z, f, xq, zq)
    out = Matrix{Float64}(undef, length(xq), length(zq))
    for (b, q) in enumerate(zq)
        k, wz = bracket(z, q)
        for (a, p) in enumerate(xq)
            i, wx = bracket(x, p)
            out[a, b] = (1 - wx) * (1 - wz) * f[i, k]   + wx * (1 - wz) * f[i+1, k] +
                        (1 - wx) * wz       * f[i, k+1] + wx * wz       * f[i+1, k+1]
        end
    end
    return out
end

# Widths of the cells centred on x (faces at midpoints, end cells mirrored)
function cell_widths(x)
    length(x) == 1 && return [1.0]
    faces = vcat(x[1] - (x[2] - x[1]) / 2, (x[1:end-1] .+ x[2:end]) ./ 2, x[end] + (x[end] - x[end-1]) / 2)
    return diff(faces)
end

"""(L¹, L∞) norms of `err` over `mask`: L¹ is the `weights`-weighted mean |err| (Hester et al. 2020b §4)."""
function error_norms(err, weights, mask)
    keep = mask .& isfinite.(err)
    any(keep) || return (NaN, NaN)
    a = abs.(err[keep])
    w = weights[keep]
    return sum(a .* w) / sum(w), maximum(a)
end

"""Where errors are measured: the reference's "fluid" mask, else φ < 1/2, else everywhere (with a warning)."""
function fluid_mask(ref)
    haskey(ref, "fluid") && return BitMatrix(ref["fluid"])
    haskey(ref, "φ") && return ref["φ"] .< 0.5
    @warn "Reference has neither \"fluid\" nor \"φ\"; measuring errors over the whole domain"
    return trues(length(ref["x"]), length(ref["z"]))
end

"""
L¹ and L∞ errors against `ref` of each field in `fields` (and of the interface height h if
`interface`) along one leg of the cross: `which = :ε` (the ε sweep at δ₀) or `which = :δ`
(the δ sweep at ε₀). Sim fields are interpolated onto the reference points. Returns
`(; which, x, L1, Linf, names)` with `x` the swept parameter, sorted ascending.
"""
function reference_errors(res, ref, which, ε₀, δ₀; fields = ("T", "S", "u", "w"), interface = false)
    which in (:ε, :δ) || throw(ArgumentError("which must be :ε or :δ, got $which"))
    xr, zr = ref["x"], ref["z"]
    weights = cell_widths(xr) .* cell_widths(zr)'
    fluid = fluid_mask(ref)

    names = interface ? (fields..., "h") : fields
    x = Float64[]
    L1 = Dict(n => Float64[] for n in names)
    Linf = Dict(n => Float64[] for n in names)

    swept = which == :ε ? res.ε : res.δ
    sel = findall(which == :ε ? res.δ .== δ₀ : res.ε .== ε₀)
    for j in sel[sortperm(swept[sel])]
        snap = jldopen(res.paths[j]) do file
            Dict{String, Any}(k => file[k] for k in keys(file))
        end
        if !isapprox(snap["t"], ref["t"]; rtol = 1e-6)
            @warn @sprintf("Run at %s = %.3e ends at t = %g but the reference is at t = %g; leaving it out",
                           which, swept[j], snap["t"], ref["t"])
            continue
        end
        push!(x, swept[j])
        for n in fields
            f = interp2d(snap["x"], snap["z"], snap[n], xr, zr)
            l1, linf = error_norms(f .- ref[n], weights, fluid)
            push!(L1[n], l1)
            push!(Linf[n], linf)
        end
        if interface
            h = interp1d(snap["x"], interface_height(snap["φ"], snap["z"]), xr)
            l1, linf = error_norms(h .- ref["h"], cell_widths(xr), trues(length(xr)))
            push!(L1["h"], l1)
            push!(Linf["h"], linf)
        end
    end
    return (; which, x, L1, Linf, names)
end

"""
L¹ and L∞ errors vs the swept parameter (ε or δ) on log axes, one line per field, with ∝x and
∝x² guides if `guides`.
"""
function plot_errors(errs, path; title, guides = true)
    p = string(errs.which)
    fig = Figure(size = (1300, 750), fontsize = 18)
    Label(fig[1, 1:2], title; fontsize = 20, tellwidth = false)

    for (col, (norm, data)) in enumerate((("L¹", errs.L1), ("L∞", errs.Linf)))
        ax = Axis(fig[2, col]; xscale = log10, yscale = log10, xlabel = p, ylabel = "$norm error",
                  title = "$norm error vs $p")
        anchors = Float64[]
        for n in errs.names
            y = data[n]
            keep = (y .> 0) .& isfinite.(y)
            any(keep) || continue
            scatterlines!(ax, errs.x[keep], y[keep];
                          label = @sprintf("%s (fitted order %.2f)", n, fit_order(errs.x[keep], y[keep])))
            push!(anchors, y[keep][argmax(errs.x[keep])])
        end
        isempty(anchors) && continue
        if guides
            xs = [minimum(errs.x), maximum(errs.x)]
            y_ref = maximum(anchors)
            lines!(ax, xs, y_ref .* (xs ./ xs[end]);      color = :gray,  linestyle = :dash, label = "∝ $p")
            lines!(ax, xs, y_ref .* (xs ./ xs[end]) .^ 2; color = :black, linestyle = :dash, label = "∝ $(p)²")
        end
        # Below the axis, so it never hides data
        Legend(fig[3, col], ax; orientation = :horizontal, nbanks = 3, framevisible = false, tellwidth = false)
    end

    save(path, fig)
    @info "Saved $path"
    return fig
end

"""
Heatmaps of the spatial error (sim − reference) / (its L¹ error) for each field, at the largest
and smallest ε of the ε sweep at δ₀, as in columns 1–2 of Hester et al. (2020a, fig. 6). Errors
are shown only over the fluid mask; the colour range is ±`clim`, values beyond it saturate.
The reference interface h(x) is drawn if the reference has one.
"""
function plot_spatial_errors(res, ref, δ₀, path; title, fields = ("T", "S", "u", "w"), clim = 3)
    xr, zr = ref["x"], ref["z"]
    weights = cell_widths(xr) .* cell_widths(zr)'
    fluid = fluid_mask(ref)

    # ε-sweep runs that end at the reference time, smoothest (largest ε) first
    sel = findall(res.δ .== δ₀)
    sel = filter(sel) do j
        jldopen(file -> isapprox(file["t"], ref["t"]; rtol = 1e-6), res.paths[j])
    end
    if isempty(sel)
        @warn "No ε-sweep run matched the reference time; no spatial error plot"
        return nothing
    end
    js = unique([argmax(j -> res.ε[j], sel), argmin(j -> res.ε[j], sel)])

    aspect = (xr[end] - xr[1]) / (zr[end] - zr[1])
    fig = Figure(size = (450 * length(js) + 150, 220 * length(fields) + 120), fontsize = 16)
    Label(fig[1, 1:length(js)], title; fontsize = 18, tellwidth = false)

    hm = nothing
    for (col, j) in enumerate(js)
        snap = jldopen(file -> Dict{String, Any}(k => file[k] for k in keys(file)), res.paths[j])
        for (row, n) in enumerate(fields)
            err = interp2d(snap["x"], snap["z"], snap[n], xr, zr) .- ref[n]
            l1, _ = error_norms(err, weights, fluid)
            shown = ifelse.(fluid, err ./ l1, NaN)

            ax = Axis(fig[row + 1, col]; aspect = AxisAspect(aspect),
                      title = row == 1 ? @sprintf("ε = %.2e", res.ε[j]) : "",
                      ylabel = col == 1 ? "$n\nz" : "", xlabel = row == length(fields) ? "x" : "")
            hm = heatmap!(ax, xr, zr, shown; colormap = :balance, colorrange = (-clim, clim))
            haskey(ref, "h") && lines!(ax, xr, ref["h"]; color = :black, linewidth = 1)
            row < length(fields) && hidexdecorations!(ax; label = false)
            col > 1 && hideydecorations!(ax; label = false)
        end
    end
    Colorbar(fig[2:length(fields) + 1, length(js) + 1], hm; label = "error / L¹ error")

    save(path, fig)
    @info "Saved $path"
    return fig
end

#####
##### Driver
#####

"""
    run_convergence(runfunc, prefix; ε_values, δ_values, ε₀, δ₀, stop_time, data_dir, plots_dir,
                    reference_path, interface = false, overwrite = false)

Cross sweep (each ε at δ₀, each δ at ε₀) with `runfunc` (run_DD or run_Cylinder) into
`data_dir/converge/`. Heat is tracked only in the run with the largest ε and δ.
  - `SLURM_ARRAY_TASK_ID` set: run only that one (1-based) simulation, then stop (see `run_task`).
  - otherwise: run no simulations; analyse whichever runs have finished (`analyse_convergence`).
"""
function run_convergence(runfunc, prefix; ε_values, δ_values, ε₀, δ₀, stop_time,
                         data_dir, plots_dir, reference_path, interface = false,
                         overwrite = parse(Bool, get(ENV, "OVERWRITE", "false")),
                         segment = length(ARGS) ≥ 2 ? parse(Int, ARGS[2]) : 1)

    # Segments ≥ 2 of a chained submission (submit_converge.sh) continue the runs of segment 1,
    # so OVERWRITE only takes effect in segment 1
    overwrite = overwrite && segment == 1

    runs = unique(vcat([(Float64(ε), Float64(δ₀)) for ε in ε_values], [(Float64(ε₀), Float64(δ)) for δ in δ_values]))
    heat_run = (Float64(maximum(ε_values)), Float64(δ₀))
    mkpath(data_dir)

    if haskey(ENV, "SLURM_ARRAY_TASK_ID")
        task = parse(Int, ENV["SLURM_ARRAY_TASK_ID"])
        task_max = parse(Int, get(ENV, "SLURM_ARRAY_TASK_MAX", string(task)))
        return run_task(runfunc, prefix, runs, task, task_max; stop_time, data_dir, heat_run, overwrite)
    end

    @info "$prefix convergence: no SLURM_ARRAY_TASK_ID, so analysing the finished runs only"
    return analyse_convergence(prefix, runs; ε₀, δ₀, stop_time, heat_run,
                               data_dir, plots_dir, reference_path, interface)
end

"""
Load every finished run, print and save the salt leakage (and the single heat leakage) to
`data_dir/prefix_converge_summary.jld2`, plot it to `plots_dir/prefix_leakage.png`, and, if
`reference_path` exists, plot L¹/L∞ errors vs ε (at δ₀) to `plots_dir/prefix_errors_eps.png`
and vs δ (at ε₀) to `plots_dir/prefix_errors_delta.png`, and normalised spatial error maps at
the largest and smallest ε to `plots_dir/prefix_spatial_errors.png`.
"""
function analyse_convergence(prefix, runs; ε₀, δ₀, stop_time, heat_run,
                             data_dir, plots_dir, reference_path, interface = false)
    mkpath(plots_dir)
    res = load_results(prefix, runs; stop_time, dir=data_dir, heat_run)
    print_summary(res, ε₀, δ₀)

    # Only saves intrinsic values, no errors wrt reference
    jldsave(joinpath(data_dir, prefix * "_converge_summary.jld2");
            ε = res.ε, δ = res.δ, salt_leakage = res.salt,
            heat_leakage = res.heat, heat_ε = heat_run[1], heat_δ = heat_run[2],
            ε₀, δ₀, stop_time)

    plot_leakage(res, ε₀, δ₀, joinpath(plots_dir, prefix * "_leakage.png");
                 title = "$prefix: relative salt leakage |Δ∫(1 − φ)S dV| / ∫(1 − φ)S dV(0) at t = $stop_time")

    ref = load_reference(reference_path)
    if !isnothing(ref)
        for (which, tag, fixed) in ((:ε, "eps",   @sprintf("δ = %.0e", δ₀)),)
            errs = reference_errors(res, ref, which, ε₀, δ₀; interface)
            if isempty(errs.x)
                @warn "No $which-sweep run matched the reference time; no $which error plot"
            else
                # δ errors are tiny, so the ∝δ, ∝δ² guides would swamp the data
                plot_errors(errs, joinpath(plots_dir, "$(prefix)_errors_$(tag).png");
                            title = @sprintf("%s: errors against reference at t = %g (%s)", prefix, ref["t"], fixed),
                            guides = which == :ε)
            end
        end
        plot_spatial_errors(res, ref, δ₀, joinpath(plots_dir, "$(prefix)_spatial_errors.png");
                            title = @sprintf("%s: normalised spatial error at t = %g (δ = %.0e)", prefix, ref["t"], δ₀))
    end
    return res
end
