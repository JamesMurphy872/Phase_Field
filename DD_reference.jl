# Build the sharp-interface reference for the DD benchmark (Hester et al. 2020b, §4b) from the
# Dedalus output in Hester's repository, resampled onto the rectilinear format read by
# load_reference / reference_errors in converge_common.jl. Run once (on a node with internet):
#
#   julia --project=. DD_reference.jl
#
# Writes Data/reference/DD_reference.jld2 and Plots/DD_reference.png.
# Environment overrides: STOP_TIME (default 10), DZ (default 1e-3), DATA_DIR, PLOTS_DIR.
#
# Source: salty-boussinesq-tangent.py in https://github.com/ericwhester/phase-field-code
# (ν = κ = μ = γ = 1e-2, M = 0.2, N = 0, L = 1, writes every t = 1 to t = 10). Domain x ∈ [0, 4)
# (Fourier, 128 points) × ζ ∈ [0, 1] (Chebyshev, 64 points) in each layer. Fluid (layer 2):
# z = h(x) ζ. Solid (layer 1): z = h + (2 − h) ζ. Cartesian fluid velocity ux2, uz2.

# Claude's tests have been commented out as they're essentailly unnecessary and they obscure the rest of the code. They do all pass though.

using HDF5, JLD2, Printf, CairoMakie, Downloads

const SOURCE_URL = "https://raw.githubusercontent.com/ericwhester/phase-field-code/master/" *
    "salty-boussinesq-melting/analysis-salty-boussinesq-melting-tangent-conserved-passive/" *
    "analysis-salty-boussinesq-melting-tangent-conserved-passive_s1.h5"

const Lz = 2   # domain height (solid occupies h < z < 2)

data_dir  = get(ENV, "DATA_DIR", "Data")
plots_dir = get(ENV, "PLOTS_DIR", "Plots")
stop_time = parse(Float64, get(ENV, "STOP_TIME", "10"))
dz        = parse(Float64, get(ENV, "DZ", "1e-3"))

#####
##### Barycentric Lagrange interpolation on arbitrary nodes (exact for the degree n−1 polynomial)
#####

bary_weights(x) = [1 / prod(x[j] - x[k] for k in eachindex(x) if k != j) for j in eachindex(x)]

"""Matrix P with P * f(nodes) = interpolating polynomial of f evaluated at the points xq."""
function bary_matrix(nodes, w, xq)
    P = zeros(length(xq), length(nodes))
    for (a, q) in enumerate(xq)
        hit = findfirst(==(q), nodes)
        if !isnothing(hit)
            P[a, hit] = 1
        else
            c = w ./ (q .- nodes)
            P[a, :] .= c ./ sum(c)
        end
    end
    return P
end

# """Spectral derivative of a real periodic sample f on a uniform grid of period Lp (Nyquist mode dropped)."""
# function periodic_derivative(f, Lp)
#     n = length(f)
#     k = [m <= n ÷ 2 ? m : m - n for m in 0:n-1]
#     iseven(n) && (k[n ÷ 2 + 1] = 0)
#     E = [cis(-2π * j * m / n) for m in 0:n-1, j in 0:n-1]     # DFT matrix (n is small)
#     return real.(E' * ((im * 2π / Lp) .* k .* (E * f)) ./ n)
# end

#####
##### Read
#####

raw_dir  = joinpath(data_dir, "reference", "raw")
raw_path = joinpath(raw_dir, basename(SOURCE_URL))
if !isfile(raw_path)
    mkpath(raw_dir)
    @info "Downloading $SOURCE_URL"
    Downloads.download(SOURCE_URL, raw_path)
end

# HDF5.jl reverses Dedalus's (write, x, ζ) dimension order to (ζ, x, write)
ref = h5open(raw_path, "r") do f
    times = read(f["scales/sim_time"])
    n = argmin(abs.(times .- stop_time))
    abs(times[n] - stop_time) <= 1e-6 * stop_time ||
        error(@sprintf("No write at t = %g in %s (nearest t = %g)", stop_time, raw_path, times[n]))
    x = read(f["scales/x/1.0"])
    ζ = read(f["scales/z/1.0"])
    tasks = Dict(Symbol(name) => read(f["tasks/$name"])[:, :, n] for name in
                 ("T1", "T2", "C2", "ux2", "uz2", "u21", "u22", "h", "zc2"))
    for (name, a) in tasks
        name == :h && continue
        size(a) == (length(ζ), length(x)) || error("tasks/$name has size $(size(a)), expected $((length(ζ), length(x)))")
    end
    (; t = times[n], x, ζ, tasks...)
end

x, ζ = ref.x, ref.ζ
nx, nζ = length(x), length(ζ)
h = vec(ref.h[1, :])                       # h is constant in ζ; stored with ζ extent 1 or nζ
length(h) == nx || error("h has length $(length(h)), expected $nx")
@info @sprintf("Reference at t = %g: %d (x) × %d (ζ) per layer; h ∈ [%.4f, %.4f]", ref.t, nx, nζ, extrema(h)...)

# #####
# ##### Consistency checks (each can fail)
# #####

# Lp = nx * (x[2] - x[1])
# isapprox(Lp, 4; rtol = 1e-12) || error("x period is $Lp, expected 4")

# # Fluid mapping z = h ζ: confirms the ζ node order and the meaning of h
# zc_err = maximum(abs.(ref.zc2 .- ζ .* h'))
# zc_err < 1e-10 || error(@sprintf("zc2 ≠ h ζ (max |error| = %.2e)", zc_err))

# # Cartesian velocity from K (remapped_maths.py): ux2 = u21, uz2 = u21 ζ ∂ₓh + h u22
# ux_err = maximum(abs.(ref.ux2 .- ref.u21))
# ux_err < 1e-12 * max(1, maximum(abs, ref.ux2)) || error(@sprintf("ux2 ≠ u21 (max |error| = %.2e)", ux_err))
# hx = periodic_derivative(h, Lp)
# uz_rebuilt = ref.u21 .* ζ .* hx' .+ h' .* ref.u22
# uz_err = maximum(abs.(ref.uz2 .- uz_rebuilt)) / maximum(abs, ref.uz2)
# @printf("uz2 vs u21 ζ ∂ₓh + h u22: max relative mismatch %.2e\n", uz_err)
# uz_err > 1e-2 && @warn "uz2 does not follow u21 ζ ∂ₓh + h u22; check the velocity convention"

# # Interface conditions imposed in salty-boussinesq-tangent.py: T continuous, and Gibbs–Thomson
# # T + M C = −γ h_xx / (1 + h_x²)^(3/2) with M = 0.2, γ = 1e-2. Evaluating at ζ = 1 (fluid) and
# # ζ = 0 (solid) also tests the barycentric extrapolation from the Gauss–Chebyshev nodes.
# w_ζ = bary_weights(ζ)
# top    = bary_matrix(ζ, w_ζ, [1.0])
# bottom = bary_matrix(ζ, w_ζ, [0.0])
# T_fluid_i = vec(top * ref.T2)
# T_solid_i = vec(bottom * ref.T1)
# C_fluid_i = vec(top * ref.C2)
# curvature = periodic_derivative(hx, Lp) ./ (1 .+ hx .^ 2) .^ 1.5
# jump_err = maximum(abs.(T_fluid_i .- T_solid_i))
# gt_err   = maximum(abs.(T_fluid_i .+ 0.2 .* C_fluid_i .+ 1e-2 .* curvature))
# @printf("Interface: max |T2 − T1| = %.2e, max |T + M C + γ κ| = %.2e (max |T| = %.2e)\n",
#         jump_err, gt_err, maximum(abs, T_fluid_i))
# max(jump_err, gt_err) > 1e-6 && @warn "Interface conditions not satisfied to 1e-6; check the ζ interpolation"

# #####
# ##### Resample onto uniform z cell centres
# #####

z = collect(dz/2 : dz : Lz - dz/2)
length(z) == round(Int, Lz / dz) || error("DZ = $dz does not divide Lz = $Lz")
Nz = length(z)

T = fill(NaN, nx, Nz)
S = fill(NaN, nx, Nz)
u = fill(NaN, nx, Nz)
w = fill(NaN, nx, Nz)
fluid = falses(nx, Nz)

for i in 1:nx
    kf = findall(<(h[i]), z)       # fluid
    ks = findall(>=(h[i]), z)      # solid
    fluid[i, kf] .= true
    Pf = bary_matrix(ζ, w_ζ, z[kf] ./ h[i])
    Ps = bary_matrix(ζ, w_ζ, (z[ks] .- h[i]) ./ (Lz - h[i]))
    T[i, kf] = Pf * ref.T2[:, i]
    S[i, kf] = Pf * ref.C2[:, i]
    u[i, kf] = Pf * ref.ux2[:, i]
    w[i, kf] = Pf * ref.uz2[:, i]
    T[i, ks] = Ps * ref.T1[:, i]
end

@info @sprintf("Resampled %d × %d → %d × %d (Δz = %.1e); fluid fraction %.3f",
               nx, nζ, nx, Nz, dz, count(fluid) / length(fluid))

#####
##### Write and plot
#####

out_path = joinpath(data_dir, "reference", "DD_reference.jld2")
mkpath(dirname(out_path))
jldsave(out_path; t = ref.t, x = collect(Float64, x), z, T, S, u, w, fluid, h = collect(Float64, h),
        source = SOURCE_URL, dz)
@info "Saved $out_path"

mkpath(plots_dir)
fig = Figure(size = (1300, 500), fontsize = 16)
for (col, (name, f, cmap)) in enumerate((("T", T, :thermal), ("S (fluid only)", S, :haline)))
    ax = Axis(fig[1, 2col - 1]; xlabel = "x", ylabel = "z", aspect = DataAspect(),
              title = @sprintf("Reference %s at t = %g", name, ref.t))
    hm = heatmap!(ax, x, z, f; colormap = cmap, nan_color = :transparent)
    lines!(ax, vcat(x, Lp), vcat(h, h[1]); color = :white, linewidth = 1.5)
    Colorbar(fig[1, 2col], hm)
end
plot_path = joinpath(plots_dir, "DD_reference.png")
save(plot_path, fig)
@info "Saved $plot_path"
