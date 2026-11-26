# Size-binned population analysis of advected vs locally-injected error, over ALL retained
# subcatchments (not just the single main stem).
#
# Companion to `scripts/subcatch_mainstem_normalized.jl` and `subcatch_error_vs_topology.jl`.
# The main-stem plots trace ONE path — the maximum-accumulation chain picked by
# `W.mainstem` — so their advection-dominance is partly STRUCTURAL: any long accumulation
# chain mechanically piles up advected error (a node's advected term is the sum over all
# upstream inlets, 0 for a headwater). To separate structure from physics, this script runs
# the SAME advected / local / total error decomposition over the whole population of
# retained subcatchments and asks size-resolved, distributional questions the single stem
# cannot answer:
#
#   Q1  At what catchment SCALE does locally-injected error stop dominating and advected
#       (inherited) error take over?  -> local_over_total = rms_local / rms_total binned by
#       cumulative upstream area, split by node type. Headwaters (no inlets) are pinned at
#       1 by construction; the crossover lives in the junction population.
#   Q2  Is local-error GENERATION scale-dependent — do small catchments inject more error
#       per unit area?  -> rms_local_per_km2 = rms_local / inc_area_km2 binned by local
#       (incremental) area.
#
# Node type avoids the mechanical confound flagged in the topology analysis (small area
# <=> headwater <=> advected==0 by definition): headwater (0 inlets), pass-through (1),
# junction (>=2). The clean, non-mechanical signals are the LOCAL quantities, which are
# well-defined for every node regardless of inlet count.
#
# Writes to the run directory:
#   plots/<split>_subcatch_size_error_composition.png  local share of error vs upstream-area scale
#   plots/<split>_subcatch_size_specific_local.png     local error (per km² and absolute) vs local area
#   metrics/<split>_subcatch_size_distribution.csv     per-subcatchment: areas, node type, error decomp
#
# Usage:
#   julia --project=. scripts/subcatch_error_size_distribution.jl <run_dir> [split]
#         [--min-area KM2] [--nbins N] [--staticmaps PATH] [--qvar river_q]
#     <run_dir>      run folder with output/<split>_pred.nc, output/<split>_true.nc, model/*.toml
#     [split]        "val" (default) or "train"
#     --min-area KM2 minimum incremental area of a retained subcatchment (default 100). Lower
#                    for a finer tessellation / more small subcatchments to bin.
#     --nbins N      number of log-spaced upstream-area bins (default 6)
#     --staticmaps   explicit staticmaps.nc (default: resolved from the run's data settings)
#     --qvar VAR     discharge variable (default river_q)

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using Statistics
using Printf

include(joinpath(@__DIR__, "subcatch_mainstem_normalized.jl"))  # reuse _attribution_with_grids

# Node class from inlet count: 0 = headwater, 1 = pass-through, >=2 = junction.
_nodeclass(n_inlets) = n_inlets == 0 ? :headwater : (n_inlets == 1 ? :passthrough : :junction)

# log-spaced bin edges over [lo, hi]; returns (edges, centers-as-strings).
function _logbins(lo, hi, nbins)
    lo = max(lo, eps()); hi = max(hi, lo * (1 + 1e-6))
    edges = 10 .^ range(log10(lo), log10(hi); length = nbins + 1)
    edges[1] *= (1 - 1e-9); edges[end] *= (1 + 1e-9)   # include endpoints
    labels = [@sprintf("%.0f–%.0f", edges[i], edges[i+1]) for i in 1:nbins]
    return edges, labels
end

# bin index 1..nbins for each x (NaN -> 0)
function _binindex(x, edges)
    nb = length(edges) - 1
    out = zeros(Int, length(x))
    for (i, v) in enumerate(x)
        isfinite(v) || continue
        b = searchsortedlast(edges, v)
        out[i] = clamp(b, 1, nb)
    end
    return out
end

_med(v) = (f = filter(isfinite, v); isempty(f) ? NaN : median(f))

function _gather(run_dir; split, min_area_km2, staticmaps_file, qvar)
    g = _attribution_with_grids(run_dir; split, min_area_km2, staticmaps_file, qvar)
    rows = g.res.rows
    sel  = findall(r -> r.retained, rows)
    R    = [rows[k] for k in sel]
    return (; res = g.res, rows = R,
              inc  = [r.inc_area_km2     for r in R],
              cum  = [r.cum_area_km2     for r in R],
              klass= [_nodeclass(r.n_inlets) for r in R],
              adv  = [r.rms_adv          for r in R],
              loc  = [r.rms_local        for r in R],
              tot  = [r.rms_total        for r in R],
              lpk  = [r.rms_local_per_km2 for r in R],
              lot  = [r.local_over_total for r in R])
end

# FIG A: local share of total error (rms_local / rms_total) vs cumulative-area scale.
function _fig_composition(path, d, edges, labels)
    bins = _binindex(d.cum, edges)
    nb = length(labels)
    keep = bins .> 0 .& isfinite.(d.lot)
    bi = bins[keep]; lot = d.lot[keep]; kl = d.klass[keep]; cum = d.cum[keep]

    fig = Figure(size = (1200, 520))

    # Panel 1: boxplot of local share per upstream-area bin (all retained nodes).
    ax1 = Axis(fig[1, 1]; xlabel = "cumulative upstream area bin  [km²]",
               ylabel = "local share of total error  rms_local / rms_total",
               title = "where error is GENERATED vs INHERITED (all subcatchments)",
               xticks = (1:nb, labels), xticklabelrotation = π / 5)
    boxplot!(ax1, bi, lot; width = 0.6, color = (:seagreen, 0.45),
             mediancolor = :black, whiskerwidth = 0.5)
    hlines!(ax1, [0.5]; color = :gray, linestyle = :dash)
    medall = [_med(lot[bi .== b]) for b in 1:nb]
    present = findall(isfinite, medall)
    lines!(ax1, present, medall[present]; color = :black, linewidth = 2, label = "median")
    scatter!(ax1, present, medall[present]; color = :black, markersize = 8)
    ylims!(ax1, -0.02, 1.05)
    axislegend(ax1; position = :lb)

    # Panel 2: local share vs cum area (log x), coloured by node type, with junction median.
    ax2 = Axis(fig[1, 2]; xscale = log10,
               xlabel = "cumulative upstream area  [km²]",
               ylabel = "local share of total error",
               title = "by node type — headwaters pinned at 1, junctions decline")
    cmap = Dict(:headwater => :royalblue, :passthrough => :goldenrod, :junction => :crimson)
    for cls in (:headwater, :passthrough, :junction)
        m = kl .== cls
        any(m) || continue
        scatter!(ax2, cum[m], lot[m]; color = cmap[cls], markersize = 8, label = String(cls))
    end
    # junction-only per-bin median trend
    jm = kl .== :junction
    medj = [_med(lot[(bi .== b) .& jm]) for b in 1:nb]
    xc = sqrt.(edges[1:end-1] .* edges[2:end])
    pj = findall(isfinite, medj)
    isempty(pj) || lines!(ax2, xc[pj], medj[pj]; color = :crimson, linewidth = 2.5,
                          label = "junction median")
    hlines!(ax2, [0.5]; color = :gray, linestyle = :dash)
    ylims!(ax2, -0.02, 1.05)
    axislegend(ax2; position = :lb)

    save(path, fig)
    return path, medall, medj
end

# FIG B: specific local error (per km²) and absolute local error vs local (incremental) area.
function _fig_specific(path, d, edges, labels)
    bins = _binindex(d.inc, edges)
    nb = length(labels)

    fig = Figure(size = (1200, 520))

    k1 = (bins .> 0) .& isfinite.(d.lpk) .& (d.lpk .> 0)
    ax1 = Axis(fig[1, 1]; yscale = log10,
               xlabel = "local (incremental) area bin  [km²]",
               ylabel = "specific local error  rms_local / inc_area  [m³/s/km²]",
               title = "is local error INJECTION scale-dependent? (per unit area)",
               xticks = (1:nb, labels), xticklabelrotation = π / 5)
    boxplot!(ax1, bins[k1], d.lpk[k1]; width = 0.6, color = (:tomato, 0.45),
             mediancolor = :black, whiskerwidth = 0.5)
    med1 = [_med(d.lpk[k1][bins[k1] .== b]) for b in 1:nb]
    p1 = findall(isfinite, med1)
    lines!(ax1, p1, med1[p1]; color = :black, linewidth = 2)
    scatter!(ax1, p1, med1[p1]; color = :black, markersize = 8)

    k2 = (bins .> 0) .& isfinite.(d.loc) .& (d.loc .> 0)
    ax2 = Axis(fig[1, 2]; yscale = log10,
               xlabel = "local (incremental) area bin  [km²]",
               ylabel = "absolute local error  rms_local  [m³/s]",
               title = "absolute local error vs local area",
               xticks = (1:nb, labels), xticklabelrotation = π / 5)
    boxplot!(ax2, bins[k2], d.loc[k2]; width = 0.6, color = (:slateblue, 0.45),
             mediancolor = :black, whiskerwidth = 0.5)
    med2 = [_med(d.loc[k2][bins[k2] .== b]) for b in 1:nb]
    p2 = findall(isfinite, med2)
    lines!(ax2, p2, med2[p2]; color = :black, linewidth = 2)
    scatter!(ax2, p2, med2[p2]; color = :black, markersize = 8)

    save(path, fig)
    return path, med1, med2
end

function main(argv)
    pos = String[]; min_area = 100.0; nbins = 6; staticmaps = nothing; qvar = "river_q"
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--min-area";       min_area = parse(Float64, argv[i+1]); i += 2
        elseif a == "--nbins";      nbins = parse(Int, argv[i+1]); i += 2
        elseif a == "--staticmaps"; staticmaps = argv[i+1]; i += 2
        elseif a == "--qvar";       qvar = argv[i+1]; i += 2
        else push!(pos, a); i += 1 end
    end
    length(pos) >= 1 || error("usage: julia --project=. scripts/subcatch_error_size_distribution.jl <run_dir> [split] [--min-area KM2] [--nbins N] [--staticmaps PATH] [--qvar VAR]")
    run_dir = abspath(pos[1])
    split   = length(pos) >= 2 ? pos[2] : "val"

    d = _gather(run_dir; split, min_area_km2 = min_area, staticmaps_file = staticmaps, qvar)
    n = length(d.rows)
    n >= 2 || error("too few retained subcatchments ($n) to bin; lower --min-area")

    cedges, clabels = _logbins(minimum(d.cum), maximum(d.cum), nbins)   # cumulative-area bins
    iedges, ilabels = _logbins(minimum(d.inc), maximum(d.inc), nbins)   # incremental-area bins

    dirs = W._run_dirs(run_dir); foreach(mkpath, (dirs.metrics, dirs.plots))
    pA, medall, medj = _fig_composition(
        joinpath(dirs.plots, "$(split)_subcatch_size_error_composition.png"), d, cedges, clabels)
    pB, medlpk, medloc = _fig_specific(
        joinpath(dirs.plots, "$(split)_subcatch_size_specific_local.png"), d, iedges, ilabels)

    csv = joinpath(dirs.metrics, "$(split)_subcatch_size_distribution.csv")
    open(csv, "w") do io
        println(io, "outlet_cell,node_class,n_inlets,inc_area_km2,cum_area_km2,",
                    "rms_adv,rms_local,rms_total,rms_local_per_km2,local_over_total")
        for r in d.rows
            @printf(io, "%d,%s,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n",
                    r.outlet_cell, String(_nodeclass(r.n_inlets)), r.n_inlets,
                    r.inc_area_km2, r.cum_area_km2, r.rms_adv, r.rms_local, r.rms_total,
                    r.rms_local_per_km2, r.local_over_total)
        end
    end

    nh = count(==(:headwater), d.klass); npt = count(==(:passthrough), d.klass)
    nj = count(==(:junction), d.klass)
    println("\n=== size-binned error composition ($(split), route = $(d.res.route)) : $run_dir ===")
    @printf("retained subcatchments=%d  (headwater=%d, pass-through=%d, junction=%d)\n", n, nh, npt, nj)
    @printf("upstream area range %.0f → %.0f km²;  local area range %.0f → %.0f km²\n",
            minimum(d.cum), maximum(d.cum), minimum(d.inc), maximum(d.inc))
    println("local share of total error (rms_local/rms_total) — median per cumulative-area bin:")
    for b in 1:nbins
        isfinite(medall[b]) || continue
        @printf("  %-14s  all=%.2f  junction=%s\n", clabels[b], medall[b],
                isfinite(medj[b]) ? @sprintf("%.2f", medj[b]) : "—")
    end
    # crossover: first cum-area bin whose junction median drops below 0.5
    cross = findfirst(b -> isfinite(medj[b]) && medj[b] < 0.5, 1:nbins)
    if cross === nothing
        println("crossover: junction median local share stays ≥ 0.5 across all bins (local-dominated everywhere)")
    else
        @printf("crossover: junction error becomes advection-dominated (<0.5) at cum-area bin %s km²\n", clabels[cross])
    end
    println("specific local error rms_local/inc_area — median per local-area bin:")
    for b in 1:nbins
        isfinite(medlpk[b]) || continue
        @printf("  %-14s  %.4g m³/s/km²\n", ilabels[b], medlpk[b])
    end
    println("wrote:")
    for p in (pA, pB, csv); println("  ", p); end
    return (; pA, pB, csv, medall, medj, medlpk, medloc, d, cedges, iedges)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
