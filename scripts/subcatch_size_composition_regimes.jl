# Does the generate→transport crossover (size-binned local share of error) hold within each
# FLOW REGIME?  Combines the size-binned population analysis
# (`subcatch_error_size_distribution.jl`) with the flow-regime masking
# (`subcatch_mainstem_regimes.jl`): for every retained subcatchment it recomputes the
# advected/local/total decomposition SEPARATELY within lowflow / highflow / peak / monthly,
# then bins the local share (rms_local / rms_total) by cumulative upstream area and tracks
# the junction-node median per bin — i.e. the same crossover question, per regime.
#
# Each regime mask is defined by the OUTLET's own true discharge and applied to the outlet
# and its inlets (self-consistent adv/local split), exactly as in the main-stem regime
# script. `monthly` aggregates pred & true to calendar-month means first, then decomposes.
#
# Writes to the run directory (<split> defaults to "val"):
#   plots/<split>_subcatch_size_composition_regimes.png  4-panel: junction median local share
#        vs cumulative-area bin, one panel per regime, with the 0.5 generate/transport line
#   metrics/<split>_subcatch_size_composition_regimes.csv per cum-area bin × regime: median
#        local share (all nodes and junction-only), node counts
#
# Usage:
#   julia --project=. scripts/subcatch_size_composition_regimes.jl <run_dir> [split]
#         [--min-area KM2] [--nbins N] [--staticmaps PATH] [--qvar river_q]

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using NCDatasets
using Statistics
using Dates
using Printf

# _regime_mask, _decomp_masked, _monthly_means, REGIMES, REGIME_TITLE, _attribution_with_grids
include(joinpath(@__DIR__, "subcatch_mainstem_regimes.jl"))
# _nodeclass, _logbins, _binindex, _med  (size-distribution helpers)
include(joinpath(@__DIR__, "subcatch_error_size_distribution.jl"))

# Load the time axis from the gridded prediction NetCDF for a split.
function _load_times(run_dir, split)
    dirs = W._run_dirs(run_dir)
    p = isfile(joinpath(dirs.output, "$(split)_pred.nc")) ?
        joinpath(dirs.output, "$(split)_pred.nc") : joinpath(run_dir, "$(split)_pred.nc")
    NCDataset(p) do ds
        tn = haskey(ds, "time") ? "time" : first(k for k in keys(ds.dim) if occursin("time", lowercase(k)))
        collect(ds[tn][:])
    end
end

# Per-node local share rms_local/rms_total within one regime, over ALL retained nodes.
# Returns a Vector{Float64} aligned with `sel` (NaN where regime empty / rms_total == 0).
function _regime_local_share(P, Q, tree, sel, regime, times)
    if regime == "monthly"
        Pm = _monthly_means(P, times); Qm = _monthly_means(Q, times)
        T = size(Pm, 2); fullmask = trues(T)
        return map(sel) do k
            o = tree.outlets[k]; ins = tree.outlets[tree.children[k]]
            d = _decomp_masked(Pm, Qm, o, ins, fullmask)
            (isfinite(d.rms_total) && d.rms_total > 0) ? d.rms_local / d.rms_total : NaN
        end
    else
        return map(sel) do k
            o = tree.outlets[k]; ins = tree.outlets[tree.children[k]]
            m = _regime_mask(Float64.(@view Q[o, :]), regime)
            d = _decomp_masked(P, Q, o, ins, m)
            (isfinite(d.rms_total) && d.rms_total > 0) ? d.rms_local / d.rms_total : NaN
        end
    end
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
    length(pos) >= 1 || error("usage: julia --project=. scripts/subcatch_size_composition_regimes.jl <run_dir> [split] [--min-area KM2] [--nbins N] [--staticmaps PATH] [--qvar VAR]")
    run_dir = abspath(pos[1])
    split   = length(pos) >= 2 ? pos[2] : "val"

    g = _attribution_with_grids(run_dir; split, min_area_km2 = min_area,
                                staticmaps_file = staticmaps, qvar)
    res, P, Q = g.res, g.P, g.Q
    rows, tree = res.rows, res.tree
    sel  = findall(r -> r.retained, rows)
    cum  = [rows[k].cum_area_km2 for k in sel]
    klass = [_nodeclass(rows[k].n_inlets) for k in sel]
    isjunc = klass .== :junction
    times = _load_times(run_dir, split)

    cedges, clabels = _logbins(minimum(cum), maximum(cum), nbins)
    bins = _binindex(cum, cedges)

    # per regime: local share per node, then per-bin medians (all + junction)
    share   = Dict{String,Vector{Float64}}()
    medall  = Dict{String,Vector{Float64}}()
    medjunc = Dict{String,Vector{Float64}}()
    for reg in REGIMES
        s = _regime_local_share(P, Q, tree, sel, reg, times)
        share[reg] = s
        medall[reg]  = [ _med(s[(bins .== b)])            for b in 1:nbins ]
        medjunc[reg] = [ _med(s[(bins .== b) .& isjunc])  for b in 1:nbins ]
    end

    # ---- figure: 4 panels, junction (+all) median local share vs cum-area bin ----
    fig = Figure(size = (1250, 820))
    xc = sqrt.(cedges[1:end-1] .* cedges[2:end])
    for (p, reg) in enumerate(REGIMES)
        r = (p - 1) ÷ 2 + 1; c = (p - 1) % 2 + 1
        ax = Axis(fig[r, c]; xscale = log10,
                  xlabel = "cumulative upstream area  [km²]",
                  ylabel = "local share of error  rms_local/rms_total",
                  title = REGIME_TITLE[reg])
        ma, mj = medall[reg], medjunc[reg]
        pa = findall(isfinite, ma); pj = findall(isfinite, mj)
        isempty(pa) || lines!(ax, xc[pa], ma[pa]; color = :seagreen, linewidth = 2, label = "all nodes")
        isempty(pa) || scatter!(ax, xc[pa], ma[pa]; color = :seagreen, markersize = 8)
        isempty(pj) || lines!(ax, xc[pj], mj[pj]; color = :crimson, linewidth = 2.5, label = "junctions")
        isempty(pj) || scatter!(ax, xc[pj], mj[pj]; color = :crimson, markersize = 9)
        hlines!(ax, [0.5]; color = :gray, linestyle = :dash)
        ylims!(ax, -0.02, 1.05)
        axislegend(ax; position = :lb)
    end
    Label(fig[0, :], "generate→transport crossover of discharge error by flow regime  ($(split))";
          fontsize = 16, font = :bold)

    dirs = W._run_dirs(run_dir); foreach(mkpath, (dirs.metrics, dirs.plots))
    png = joinpath(dirs.plots, "$(split)_subcatch_size_composition_regimes.png"); save(png, fig)

    csv = joinpath(dirs.metrics, "$(split)_subcatch_size_composition_regimes.csv")
    open(csv, "w") do io
        println(io, "regime,bin,area_lo_km2,area_hi_km2,median_share_all,median_share_junction,",
                    "n_nodes,n_junction")
        for reg in REGIMES, b in 1:nbins
            inb = bins .== b
            @printf(io, "%s,%d,%.6g,%.6g,%s,%s,%d,%d\n", reg, b, cedges[b], cedges[b+1],
                    isfinite(medall[reg][b])  ? @sprintf("%.4f", medall[reg][b])  : "",
                    isfinite(medjunc[reg][b]) ? @sprintf("%.4f", medjunc[reg][b]) : "",
                    count(inb), count(inb .& isjunc))
        end
    end

    println("\n=== size-binned local share by regime ($(split), route = $(res.route)) : $run_dir ===")
    @printf("retained=%d  junction=%d;  cum-area bins (km²):\n", length(sel), count(isjunc))
    for b in 1:nbins
        @printf("  bin%d %5.0f–%-6.0f  ", b, cedges[b], cedges[b+1])
        for reg in REGIMES
            mj = medjunc[reg][b]
            @printf("%s=%s  ", reg, isfinite(mj) ? @sprintf("%.2f", mj) : "—")
        end
        println()
    end
    println("crossover bin (junction median < 0.5) per regime:")
    for reg in REGIMES
        cr = findfirst(b -> isfinite(medjunc[reg][b]) && medjunc[reg][b] < 0.5, 1:nbins)
        @printf("  %-9s %s\n", reg, cr === nothing ? "never (local-dominated across all bins)" :
                @sprintf("%.0f–%.0f km²", cedges[cr], cedges[cr+1]))
    end
    println("wrote:\n  ", png, "\n  ", csv)
    return (; png, csv, share, medall, medjunc, cedges, sel, klass)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
