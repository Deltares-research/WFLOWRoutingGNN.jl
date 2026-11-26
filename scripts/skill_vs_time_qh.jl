# Average skill vs time over a single free rollout, for discharge AND water level.
#
# Reads <split>_pred.nc / <split>_true.nc (gridded, single continuous autoregressive rollout),
# cuts the time axis into sequential windows, computes per-river-cell KGE within each window,
# and plots the spatial median (line) and IQR (band) per window for river_q and river_h.
#
# Writes:
#   plots/<split>_skill_vs_time_qh.png
#   metrics/<split>_skill_vs_time_qh.csv
#
# Usage:
#   julia --project=. scripts/skill_vs_time_qh.jl <run_dir> [split] [--nwin N] [--fontsize F]

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using NCDatasets
using Statistics
using Dates
using Printf

function _find_nc(run_dir, split, kind)
    dirs = W._run_dirs(run_dir)
    for p in (joinpath(dirs.output, "$(split)_$(kind).nc"), joinpath(run_dir, "$(split)_$(kind).nc"))
        isfile(p) && return p
    end
    error("missing $(split)_$(kind).nc under $run_dir")
end

# Load a gridded variable as (ncell × T) Float64 plus the time vector.
function _load(path, var)
    NCDataset(path) do ds
        v = ds[var]
        dn = dimnames(v)
        ti = findfirst(d -> occursin("time", lowercase(d)), dn)
        ti === nothing && error("no time dimension on $var in $path")
        A = Float64.(coalesce.(Array(v), NaN))
        A = permutedims(A, (setdiff(1:ndims(A), ti)..., ti))
        T = size(A, ndims(A))
        M = reshape(A, :, T)
        times = collect(ds[dn[ti]][:])
        (M, times)
    end
end

function _kge(p, t)
    (length(t) > 2 && std(t) > 0 && mean(t) != 0 && std(p) > 0) || return NaN
    r = cor(p, t); α = std(p) / std(t); β = mean(p) / mean(t)
    1 - sqrt((r - 1)^2 + (α - 1)^2 + (β - 1)^2)
end

function _windowed(P, Q, edges)
    # river cells: finite, non-constant truth over the whole rollout
    cells = [i for i in axes(Q, 1) if (v = filter(isfinite, @view Q[i, :]); length(v) > 10 && std(v) > 0)]
    nw = length(edges) - 1
    med = fill(NaN, nw); q25 = fill(NaN, nw); q75 = fill(NaN, nw)
    for w in 1:nw
        a = edges[w] + 1; b = edges[w+1]
        ks = Float64[]
        for o in cells
            p = @view P[o, a:b]; t = @view Q[o, a:b]
            m = isfinite.(p) .& isfinite.(t)
            count(m) > 2 || continue
            k = _kge(p[m], t[m]); isfinite(k) && push!(ks, k)
        end
        isempty(ks) && continue
        med[w] = median(ks); q25[w] = quantile(ks, 0.25); q75[w] = quantile(ks, 0.75)
    end
    (; med, q25, q75, ncell = length(cells))
end

function main(argv)
    pos = String[]; nwin = 8; fs = 34
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--nwin";         nwin = parse(Int, argv[i+1]); i += 2
        elseif a == "--fontsize"; fs = parse(Int, argv[i+1]); i += 2
        else push!(pos, a); i += 1 end
    end
    length(pos) >= 1 || error("usage: julia --project=. scripts/skill_vs_time_qh.jl <run_dir> [split] [--nwin N] [--fontsize F]")
    run_dir = abspath(pos[1]); split = length(pos) >= 2 ? pos[2] : "test"

    pp = _find_nc(run_dir, split, "pred"); tp = _find_nc(run_dir, split, "true")
    Pq, times = _load(pp, "river_q"); Qq, _ = _load(tp, "river_q")
    Ph, _     = _load(pp, "river_h"); Qh, _ = _load(tp, "river_h")
    T = min(size(Pq, 2), size(Qq, 2), length(times))

    edges = round.(Int, range(0, T; length = nwin + 1))
    mid = [times[clamp(round(Int, (edges[w] + 1 + edges[w+1]) / 2), 1, T)] for w in 1:nwin]
    sq = _windowed(Pq[:, 1:T], Qq[:, 1:T], edges)
    sh = _windowed(Ph[:, 1:T], Qh[:, 1:T], edges)

    x = 1:nwin
    xl = [Dates.format(Date(d), "yyyy-mm") for d in mid]
    thin = max(1, nwin ÷ 6)
    xticks = (collect(x)[1:thin:end], xl[1:thin:end])

    fig = Figure(size = (1600, 900), fontsize = fs)
    ax = Axis(fig[1, 1]; xlabel = "rollout window (mid date)",
              ylabel = "KGE",
              title = "Skill vs time — $(split) free rollout",
              xticks = xticks, xticklabelrotation = π / 6,
              yticks = 0:0.1:1.0)
    band!(ax, x, sq.q25, sq.q75; color = (:steelblue, 0.25))
    lines!(ax, x, sq.med; color = :steelblue, linewidth = 3, label = "discharge q")
    scatter!(ax, x, sq.med; color = :steelblue, markersize = 12)
    band!(ax, x, sh.q25, sh.q75; color = (:firebrick, 0.25))
    lines!(ax, x, sh.med; color = :firebrick, linewidth = 3, label = "water level h")
    scatter!(ax, x, sh.med; color = :firebrick, markersize = 12)
    hlines!(ax, [1.0]; color = :gray, linestyle = :dash)
    ylims!(ax, 0, 1.02)
    axislegend(ax; position = :rb, labelsize = fs)

    dirs = W._run_dirs(run_dir); foreach(mkpath, (dirs.metrics, dirs.plots))
    png = joinpath(dirs.plots, "$(split)_skill_vs_time_qh.png"); save(png, fig)
    csv = joinpath(dirs.metrics, "$(split)_skill_vs_time_qh.csv")
    open(csv, "w") do io
        println(io, "window,mid_date,kge_q_median,kge_q_p25,kge_q_p75,kge_h_median,kge_h_p25,kge_h_p75")
        for w in 1:nwin
            @printf(io, "%d,%s,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n", w, Dates.format(Date(mid[w]), "yyyy-mm-dd"),
                    sq.med[w], sq.q25[w], sq.q75[w], sh.med[w], sh.q25[w], sh.q75[w])
        end
    end
    @printf("cells: q=%d h=%d | mean median KGE: q=%.3f h=%.3f\n", sq.ncell, sh.ncell,
            mean(filter(isfinite, sq.med)), mean(filter(isfinite, sh.med)))
    println("wrote:\n  ", png, "\n  ", csv)
    return (; png, csv)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
