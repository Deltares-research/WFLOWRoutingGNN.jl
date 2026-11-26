# Peak-TIMING error of the free rollout: how many days early/late are the flood crests, and
# does that timing error drift over the rollout or vary with subcatchment size?
#
# Complements scripts/skill_vs_flow_magnitude.jl (which measured peak MAGNITUDE skill,
# pred/true at the crest) and scripts/skill_vs_rollout_time.jl (overall skill vs time). Here
# we isolate TIMING: for each river node we detect de-clustered true crests (reusing the
# regime "peak" detector: local maxima > p90, 5-step min separation) and predicted crests the
# same way, then match each true crest to the nearest predicted crest within a search window
# and record the signed lag = t_pred − t_true in days (positive = model crests LATE).
#
#   across TIME : pool matched crests over all nodes, bin by crest calendar date → median
#                 signed lag, median |lag|, and MATCH RATE (fraction of true crests with a
#                 predicted crest inside the window) per window. Tests whether timing drifts
#                 or the match rate decays as the rollout ages.
#   across AREA : for the retained subcatchment outlets (which carry cum_area_km2), bin by
#                 cumulative upstream area → the same lag stats per area bin. Tests whether
#                 headwater/flashy vs large/attenuated reaches are timed better or worse.
#
# Matching is nearest-in-time within ±`search` days; true crests with no predicted crest in
# the window are counted as MISSES (excluded from lag stats, reported as match rate). Lag is
# in time steps (daily data ⇒ days).
#
# Writes to the run directory (<split> defaults to "val"):
#   plots/<split>_peak_timing_vs_time.png   signed/abs lag + match rate vs rollout date
#   plots/<split>_peak_timing_vs_area.png   signed/abs lag + match rate vs cumulative area
#   metrics/<split>_peak_timing.csv         per matched crest: node, date, area, lag, magnitude
#
# Usage:
#   julia --project=. scripts/peak_timing_analysis.jl <run_dir> [split]
#         [--search DAYS] [--nwin N] [--nbins N] [--min-area KM2] [--staticmaps PATH] [--qvar river_q]

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using NCDatasets
using Statistics
using Dates
using Printf

include(joinpath(@__DIR__, "subcatch_mainstem_regimes.jl"))      # _attribution_with_grids, _regime_mask
include(joinpath(@__DIR__, "subcatch_error_size_distribution.jl")) # _logbins, _binindex, _med

function _timeaxis(run_dir, split)
    dirs = W._run_dirs(run_dir)
    p = isfile(joinpath(dirs.output, "$(split)_pred.nc")) ?
        joinpath(dirs.output, "$(split)_pred.nc") : joinpath(run_dir, "$(split)_pred.nc")
    NCDataset(p) do ds
        tn = haskey(ds, "time") ? "time" :
             first(k for k in keys(ds.dim) if occursin("time", lowercase(k)))
        collect(ds[tn][:])
    end
end

# matched crest lags for one node. Returns Vector of (t_idx_true, lag, q_true_crest, matched::Bool)
function _node_peak_lags(qt::AbstractVector, qp::AbstractVector, search::Int)
    tmask = _regime_mask(Float64.(qt), "peak")   # true crest indices (de-clustered > p90)
    pmask = _regime_mask(Float64.(qp), "peak")   # pred crest indices
    tcr = findall(tmask); pcr = findall(pmask)
    out = NTuple{4,Any}[]
    isempty(tcr) && return out
    for tt in tcr
        if isempty(pcr)
            push!(out, (tt, 0, qt[tt], false)); continue
        end
        d, j = findmin(abs.(pcr .- tt))
        if d <= search
            push!(out, (tt, pcr[j] - tt, qt[tt], true))   # signed lag, + = pred later
        else
            push!(out, (tt, 0, qt[tt], false))
        end
    end
    return out
end

function main(argv)
    pos = String[]; search = 10; nwin = 16; nbins = 6
    min_area = 100.0; staticmaps = nothing; qvar = "river_q"
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--search";        search = parse(Int, argv[i+1]); i += 2
        elseif a == "--nwin";      nwin = parse(Int, argv[i+1]); i += 2
        elseif a == "--nbins";     nbins = parse(Int, argv[i+1]); i += 2
        elseif a == "--min-area";  min_area = parse(Float64, argv[i+1]); i += 2
        elseif a == "--staticmaps"; staticmaps = argv[i+1]; i += 2
        elseif a == "--qvar";      qvar = argv[i+1]; i += 2
        else push!(pos, a); i += 1 end
    end
    length(pos) >= 1 || error("usage: julia --project=. scripts/peak_timing_analysis.jl <run_dir> [split] [--search DAYS] [--nwin N] [--nbins N] [--min-area KM2] [--staticmaps PATH] [--qvar VAR]")
    run_dir = abspath(pos[1]); split = length(pos) >= 2 ? pos[2] : "val"

    g = _attribution_with_grids(run_dir; split, min_area_km2 = min_area,
                                staticmaps_file = staticmaps, qvar)
    res, P, Q = g.res, g.P, g.Q
    rows, tree = res.rows, res.tree
    sel  = findall(r -> r.retained, rows)
    times = _timeaxis(run_dir, split)
    T = size(Q, 2); length(times) == T || (times = times[1:T])

    # collect matched crests over retained subcatchment outlets (carry cum_area)
    rec_tidx = Int[]; rec_lag = Int[]; rec_mag = Float64[]
    rec_area = Float64[]; rec_match = Bool[]; rec_node = Int[]
    for k in sel
        o = tree.outlets[k]; area = rows[k].cum_area_km2
        qt = @view Q[o, :]; qp = @view P[o, :]
        for (tt, lag, mag, matched) in _node_peak_lags(qt, qp, search)
            push!(rec_tidx, tt); push!(rec_lag, lag); push!(rec_mag, mag)
            push!(rec_area, area); push!(rec_match, matched); push!(rec_node, o)
        end
    end
    ncr = length(rec_tidx)
    ncr > 0 || error("no true crests detected across retained outlets")
    overall_match = mean(rec_match)
    lags_m = rec_lag[rec_match]
    @info @sprintf("crests=%d  match rate=%.2f  median signed lag=%.1f d  median |lag|=%.1f d",
                   ncr, overall_match, median(lags_m), median(abs.(lags_m)))

    dirs = W._run_dirs(run_dir); foreach(mkpath, (dirs.metrics, dirs.plots))

    # ===== ACROSS TIME =====
    tdates = [times[clamp(t, 1, T)] for t in rec_tidx]
    edges = round.(Int, range(0, T; length = nwin + 1))
    tbin = _binindex(Float64.(rec_tidx), Float64.(edges))
    wdate = [times[clamp(round(Int, (edges[w]+edges[w+1])/2), 1, T)] for w in 1:nwin]
    msign = fill(NaN, nwin); mabs = fill(NaN, nwin); mrate = fill(NaN, nwin); wn = zeros(Int, nwin)
    for w in 1:nwin
        idx = findall(==(w), tbin); isempty(idx) && continue
        wn[w] = length(idx)
        mrate[w] = mean(rec_match[idx])
        lm = rec_lag[idx][rec_match[idx]]
        isempty(lm) || (msign[w] = median(lm); mabs[w] = median(abs.(lm)))
    end

    figT = Figure(size = (1250, 520))
    xr = 1:nwin; thin = max(1, nwin ÷ 8)
    xtk = (xr[1:thin:end], [Dates.format(d, "yyyy-mm") for d in wdate[1:thin:end]])
    axT1 = Axis(figT[1, 1]; ylabel = "peak-timing lag  [days]  (+ = model late)",
                title = "peak timing vs rollout time", xticks = xtk, xticklabelrotation = π/5)
    lines!(axT1, xr, msign; color = :purple, linewidth = 2, label = "median signed lag")
    scatter!(axT1, xr, msign; color = :purple, markersize = 7)
    lines!(axT1, xr, mabs; color = :orange, linewidth = 2, label = "median |lag|")
    scatter!(axT1, xr, mabs; color = :orange, markersize = 7)
    hlines!(axT1, [0.0]; color = :black, linestyle = :dash)
    axislegend(axT1; position = :rt)
    axT2 = Axis(figT[1, 2]; ylabel = "peak match rate  (within ±$(search) d)",
                title = "flood-detection rate vs rollout time", xticks = xtk, xticklabelrotation = π/5)
    lines!(axT2, xr, mrate; color = :seagreen, linewidth = 2); scatter!(axT2, xr, mrate; color = :seagreen, markersize = 7)
    ylims!(axT2, 0, 1.02)
    Label(figT[0, :], "peak-timing error over the free rollout  ($(split))"; fontsize = 16, font = :bold)
    pngT = joinpath(dirs.plots, "$(split)_peak_timing_vs_time.png"); save(pngT, figT)

    # ===== ACROSS AREA =====
    aedges, albl = _logbins(minimum(rec_area), maximum(rec_area), nbins)
    abin = _binindex(rec_area, aedges)
    asign = fill(NaN, nbins); aabs = fill(NaN, nbins); arate = fill(NaN, nbins); an = zeros(Int, nbins)
    lags_by_bin = [Int[] for _ in 1:nbins]
    for b in 1:nbins
        idx = findall(==(b), abin); isempty(idx) && continue
        an[b] = length(idx); arate[b] = mean(rec_match[idx])
        lm = rec_lag[idx][rec_match[idx]]
        lags_by_bin[b] = lm
        isempty(lm) || (asign[b] = median(lm); aabs[b] = median(abs.(lm)))
    end

    figA = Figure(size = (1250, 520))
    xb = 1:nbins
    axA1 = Axis(figA[1, 1]; xlabel = "cumulative upstream area bin  [km²]",
                ylabel = "peak-timing lag  [days]  (+ = model late)",
                title = "peak timing vs subcatchment area",
                xticks = (xb, albl), xticklabelrotation = π/5)
    for b in 1:nbins
        isempty(lags_by_bin[b]) && continue
        boxplot!(axA1, fill(b, length(lags_by_bin[b])), Float64.(lags_by_bin[b]);
                 width = 0.55, color = (:purple, 0.35), mediancolor = :black,
                 whiskerwidth = 0.5, show_outliers = false)
    end
    ps = findall(isfinite, asign)
    isempty(ps) || lines!(axA1, ps, asign[ps]; color = :purple, linewidth = 2, label = "median signed lag")
    pa = findall(isfinite, aabs)
    isempty(pa) || lines!(axA1, pa, aabs[pa]; color = :orange, linewidth = 2.5, label = "median |lag|")
    isempty(pa) || scatter!(axA1, pa, aabs[pa]; color = :orange, markersize = 8)
    hlines!(axA1, [0.0]; color = :black, linestyle = :dash)
    axislegend(axA1; position = :rt)
    axA2 = Axis(figA[1, 2]; xlabel = "cumulative upstream area bin  [km²]",
                ylabel = "peak match rate  (within ±$(search) d)",
                title = "flood-detection rate vs subcatchment area",
                xticks = (xb, albl), xticklabelrotation = π/5)
    lines!(axA2, xb, arate; color = :seagreen, linewidth = 2); scatter!(axA2, xb, arate; color = :seagreen, markersize = 8)
    ylims!(axA2, 0, 1.02)
    Label(figA[0, :], "peak-timing error vs subcatchment area  ($(split))"; fontsize = 16, font = :bold)
    pngA = joinpath(dirs.plots, "$(split)_peak_timing_vs_area.png"); save(pngA, figA)

    csv = joinpath(dirs.metrics, "$(split)_peak_timing.csv")
    open(csv, "w") do io
        println(io, "outlet_cell,crest_date,cum_area_km2,q_true_crest,matched,lag_days")
        for i in 1:ncr
            @printf(io, "%d,%s,%.6g,%.6g,%d,%d\n", rec_node[i],
                    Dates.format(tdates[i], "yyyy-mm-dd"), rec_area[i], rec_mag[i],
                    rec_match[i] ? 1 : 0, rec_lag[i])
        end
    end

    # trend test
    rk(v) = (p = sortperm(v); r = similar(float(v)); r[p] = 1:length(v); r)
    sp(y) = (m = isfinite.(y); count(m) < 3 ? NaN : cor(rk((1:length(y))[m]), rk(y[m])))
    println("\n=== peak timing ($(split)) : $run_dir ===")
    @printf("retained outlets=%d  crests=%d  overall match rate=%.2f\n", length(sel), ncr, overall_match)
    @printf("overall: median signed lag=%+.1f d  median |lag|=%.1f d  (IQR signed [%+.0f,%+.0f])\n",
            median(lags_m), median(abs.(lags_m)), quantile(lags_m, 0.25), quantile(lags_m, 0.75))
    @printf("ACROSS TIME: signed-lag trend ρ=%+.2f  |lag| trend ρ=%+.2f  match-rate trend ρ=%+.2f\n",
            sp(msign), sp(mabs), sp(mrate))
    println("ACROSS AREA (cum-area bin → median signed / |lag| / match):")
    for b in 1:nbins
        an[b] == 0 && continue
        @printf("  %-14s  signed=%+5.1f  |lag|=%4.1f  match=%.2f  (n=%d)\n",
                albl[b], asign[b], aabs[b], arate[b], an[b])
    end
    println("wrote:\n  ", pngT, "\n  ", pngA, "\n  ", csv)
    return (; pngT, pngA, csv, msign, mabs, mrate, wdate, asign, aabs, arate, albl, an,
              overall_match, lags_m,
              trends = (; signed = sp(msign), abslag = sp(mabs), matchrate = sp(mrate)))
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
