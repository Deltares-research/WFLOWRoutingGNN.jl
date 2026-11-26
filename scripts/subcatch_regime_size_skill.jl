# Size-resolved, flow-regime skill box plots for a trained WflowRoutingGNN run.
#
# Combines two earlier views:
#   * `scripts/subcatch_size_rmse_nse.jl` — per-subcatchment relRMSE / KGE boxplotted vs
#     cumulative-upstream-area bin (how skill propagates with catchment scale);
#   * `scripts/subcatch_regime_skill.jl`  — the same scores conditioned on FLOW REGIME
#     (lowflow / highflow / peak / monthly), one box per regime.
#
# Here we cross the two: for every retained subcatchment outlet we compute relRMSE and KGE
# SEPARATELY within each regime, then boxplot the population against the cumulative-area bin,
# one PANEL PER REGIME. This answers "does skill propagate differently with catchment scale in
# different flow regimes?" — the size-resolved analogue of the earlier regime finding that
# discharge error propagation differs between regimes, now available for water level too.
#
#   lowflow   : time steps where the outlet's own true series <= its 30th percentile
#   highflow  : time steps where it is >= its 80th percentile (training high-flow convention)
#   peak      : flood-event CRESTS only — de-clustered local maxima above the 90th percentile
#   monthly   : pred & true aggregated to calendar-month means first, then scored over months
#
# The regime mask is defined on the SAME variable being scored (discharge regimes for river_q,
# stage regimes for river_h). Two figures per variable (KGE and relRMSE), each a grid of regime
# panels with size bins on x; filenames get a "_h" tag for --qvar river_h.
#
# Writes to the run directory:
#   plots/<split>_subcatch_regime_size_kge<tag>.png      4 regime panels, KGE vs area bin
#   plots/<split>_subcatch_regime_size_relrmse<tag>.png  4 regime panels, relRMSE vs area bin
#   metrics/<split>_subcatch_regime_size<tag>.csv        per-subcatchment × regime: area, rmse, relrmse, kge
#
# Usage:
#   julia --project=. scripts/subcatch_regime_size_skill.jl <run_dir>
#         [--split test] [--min-area KM2] [--nbins N] [--staticmaps PATH] [--qvar river_q]

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using Statistics
using Printf

# _regime_mask, _monthly_means, REGIMES, REGIME_TITLE, _attribution_with_grids
include(joinpath(@__DIR__, "subcatch_mainstem_regimes.jl"))

_med(v) = (f = filter(isfinite, v); isempty(f) ? NaN : median(f))

# log-spaced cumulative-area bin edges + labels over [lo, hi].
function _logedges(lo, hi, nbins)
    lo = max(lo, eps()); hi = max(hi, lo * (1 + 1e-6))
    e = 10 .^ range(log10(lo), log10(hi); length = nbins + 1)
    e[1] *= (1 - 1e-9); e[end] *= (1 + 1e-9)
    labels = [@sprintf("%.0f–%.0f", e[i], e[i+1]) for i in 1:nbins]
    return e, labels
end

# bin index 1..nbins for each x (NaN / out-of-range -> 0).
function _binindex(x, edges)
    nb = length(edges) - 1
    out = zeros(Int, length(x))
    for (i, v) in enumerate(x)
        isfinite(v) || continue
        out[i] = clamp(searchsortedlast(edges, v), 1, nb)
    end
    return out
end

# Short variable descriptor for titles / axes / filenames.
function _vardesc(qvar)
    qvar == "river_q" && return (; name = "discharge",  unit = "m³/s", tag = "", sym = "Q")
    qvar == "river_h" && return (; name = "water level", unit = "m",   tag = "_h", sym = "h")
    return (; name = qvar, unit = "", tag = "_$(qvar)", sym = qvar)
end

function _regime_labels(sym)
    Dict("lowflow"  => "low ($(sym)_true ≤ p30)",
         "highflow" => "high ($(sym)_true ≥ p80)",
         "peak"     => "peak (crests > p90)",
         "monthly"  => "monthly mean")
end

# RMSE, relative RMSE [%] and KGE of a predicted/true pair over an already-selected support.
function _scores(p, q)
    length(p) >= 2 || return (NaN, NaN, NaN)
    err = p .- q
    rmse = sqrt(mean(abs2, err))
    qbar = mean(q)
    rrmse = qbar != 0 ? 100 * rmse / abs(qbar) : NaN
    (std(q) > 0 && std(p) > 0) || return (rmse, rrmse, NaN)
    kge = W.kge_metrics(collect(p), collect(q)).kge
    return (rmse, rrmse, kge)
end

# Per-regime per-outlet (rmse, rrmse, kge), vectors aligned with `cells`.
function _regime_scores(P, Q, cells, times)
    Pm = _monthly_means(P, times); Qm = _monthly_means(Q, times)
    out = Dict{String,NamedTuple}()
    for reg in REGIMES
        rmse = Float64[]; rrmse = Float64[]; kge = Float64[]
        for o in cells
            if reg == "monthly"
                p = Float64.(@view Pm[o, :]); q = Float64.(@view Qm[o, :])
                m = isfinite.(p) .& isfinite.(q)
            else
                qt = Float64.(@view Q[o, :])
                mask = _regime_mask(qt, reg)
                p = Float64.(@view P[o, :]); q = Float64.(@view Q[o, :])
                m = isfinite.(p) .& isfinite.(q) .& mask
            end
            (rm, rr, kg) = _scores(p[m], q[m])
            push!(rmse, rm); push!(rrmse, rr); push!(kge, kg)
        end
        out[reg] = (; rmse, rrmse, kge)
    end
    return out
end

# One regime-panel grid of per-area-bin boxplots for a chosen metric vector per regime.
# `getval(scores[reg])` returns the per-outlet metric vector aligned with `bins`.
function _metric_figure(path, scores, getval, bins, nb, binlabels, reglabels, split;
                        ylabel, suptitle, color, kge_axis = false)
    fig = Figure(size = (1500, 900))
    # shared y-range for KGE panels (adaptive lower bound from the pooled 2nd percentile)
    ylo = yhi = 0.0; yt = Float64[]
    if kge_axis
        allv = reduce(vcat, [filter(isfinite, getval(scores[r])) for r in REGIMES])
        lo = isempty(allv) ? -1.0 : clamp(quantile(allv, 0.02), -3.0, 0.0)
        ylo, yhi = lo - 0.05, 1.02
        tstep = (yhi - ylo) <= 1.5 ? 0.1 : 0.25
        yt = collect(ceil(ylo / tstep) * tstep : tstep : floor(yhi / tstep) * tstep)
    end
    for (p, reg) in enumerate(REGIMES)
        r = (p - 1) ÷ 2 + 1; c = (p - 1) % 2 + 1
        vals = getval(scores[reg])
        kk = (bins .> 0) .& isfinite.(vals)
        kge_axis || (kk = kk .& (vals .> 0))
        ax = Axis(fig[r, c];
                  xlabel = "cumulative upstream area bin  [km²]",
                  ylabel = ylabel,
                  title = reglabels[reg],
                  xticks = (1:nb, binlabels),
                  xticklabelrotation = π / 5)
        boxplot!(ax, bins[kk], vals[kk]; width = 0.6, color = (color, 0.45),
                 mediancolor = :black, whiskerwidth = 0.5, show_outliers = false)
        med = [_med(vals[(bins .== b) .& isfinite.(vals)]) for b in 1:nb]
        pv = findall(isfinite, med)
        lines!(ax, pv, med[pv]; color = :black, linewidth = 2)
        scatter!(ax, pv, med[pv]; color = :black, markersize = 7)
        if kge_axis
            hlines!(ax, [1.0]; color = :gray, linestyle = :dash)
            ax.yticks = yt; ylims!(ax, ylo, yhi)
        end
    end
    Label(fig[0, :], suptitle; fontsize = 18, font = :bold)
    save(path, fig)
    return path
end

function main(argv)
    pos = String[]; split = "val"; min_area = 100.0; nbins = 6
    staticmaps = nothing; qvar = "river_q"
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--split";         split = argv[i+1]; i += 2
        elseif a == "--min-area";  min_area = parse(Float64, argv[i+1]); i += 2
        elseif a == "--nbins";     nbins = parse(Int, argv[i+1]); i += 2
        elseif a == "--staticmaps"; staticmaps = argv[i+1]; i += 2
        elseif a == "--qvar";      qvar = argv[i+1]; i += 2
        else push!(pos, a); i += 1 end
    end
    length(pos) >= 1 || error("usage: julia --project=. scripts/subcatch_regime_size_skill.jl <run_dir> [--split test] [--min-area KM2] [--nbins N] [--staticmaps PATH] [--qvar VAR]")
    run_dir = abspath(pos[1])
    dirs = W._run_dirs(run_dir); foreach(mkpath, (dirs.metrics, dirs.plots))
    vd = _vardesc(qvar)
    rlab = _regime_labels(vd.sym)

    g = _attribution_with_grids(run_dir; split, min_area_km2 = min_area,
                                staticmaps_file = staticmaps, qvar)
    rows = g.res.rows
    R = [r for r in rows if r.retained]
    cells = [r.outlet_cell for r in R]
    cum   = [r.cum_area_km2 for r in R]

    out = isfile(joinpath(dirs.output, "$(split)_pred.nc")) ? dirs.output : run_dir
    times = W.load_regrid_times(joinpath(out, "$(split)_pred.nc"))

    scores = _regime_scores(g.P, g.Q, cells, times)
    edges, blabels = _logedges(minimum(cum), maximum(cum), nbins)
    bins = _binindex(cum, edges)

    pk = _metric_figure(
        joinpath(dirs.plots, "$(split)_subcatch_regime_size_kge$(vd.tag).png"),
        scores, s -> s.kge, bins, nbins, blabels, rlab, split;
        ylabel = "outlet $(vd.name) KGE  [—]",
        suptitle = "$(vd.name) KGE vs size, by flow regime  ($(split))",
        color = :seagreen, kge_axis = true)
    pr = _metric_figure(
        joinpath(dirs.plots, "$(split)_subcatch_regime_size_relrmse$(vd.tag).png"),
        scores, s -> s.rrmse, bins, nbins, blabels, rlab, split;
        ylabel = "outlet $(vd.name) relative RMSE  [% of mean obs]",
        suptitle = "$(vd.name) relative RMSE vs size, by flow regime  ($(split))",
        color = :slateblue, kge_axis = false)

    csv = joinpath(dirs.metrics, "$(split)_subcatch_regime_size$(vd.tag).csv")
    open(csv, "w") do io
        println(io, "outlet_cell,cum_area_km2,regime,rmse,rel_rmse_pct,kge")
        for ci in eachindex(cells), reg in REGIMES
            s = scores[reg]
            @printf(io, "%d,%.6g,%s,%.6g,%.6g,%.6g\n",
                    cells[ci], cum[ci], reg, s.rmse[ci], s.rrmse[ci], s.kge[ci])
        end
    end

    println("\n=== regime × size skill ($(split), var = $(qvar), route = $(g.res.route)) : $run_dir ===")
    @printf("retained subcatchments=%d  (cum area %.0f → %.0f km², %d bins)\n",
            length(cells), minimum(cum), maximum(cum), nbins)
    for reg in REGIMES
        s = scores[reg]
        println("  regime $(reg):  KGE median per area bin")
        for b in 1:nbins
            sel = (bins .== b)
            any(sel) || continue
            @printf("    %-14s km²  KGE=%.3f  relRMSE=%.1f%%\n",
                    blabels[b], _med(s.kge[sel]), _med(s.rrmse[sel]))
        end
    end
    println("wrote:\n  ", pk, "\n  ", pr, "\n  ", csv)
    return (; pk, pr, csv, scores, bins, edges, blabels)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
