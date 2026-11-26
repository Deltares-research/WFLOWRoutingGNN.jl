# Is the model worst at high flows and extreme peaks?  Flow-magnitude-stratified skill.
#
# The regime analysis (subcatch_mainstem_regimes.jl) showed high-flow/peak % error is the
# largest ERROR mode, but % error also looks big at low flow (tiny denominators), so it
# cannot by itself justify "worst at high flow". This script makes the claim concrete and
# falsifiable by conditioning skill on the TRUE-FLOW MAGNITUDE itself, pooled over every
# river cell:
#
#   For each river node, every time step is assigned to a band of that node's OWN true-flow
#   exceedance percentile (deciles, with the tail split 90–95 / 95–99 / 99–100). Within each
#   band we pool (pred, true) across all nodes and report instantaneous, no-timing metrics:
#     rel_bias  = (Σpred − Σtrue) / Σtrue          signed systematic over/under-prediction
#     rRMSE     = rms(pred − true) / mean(true)    relative scatter
#     rMAE      = mean|pred − true| / mean(true)   relative absolute error
#   A monotone rise toward the top band, and a turn to NEGATIVE bias at the extreme tail,
#   is the concrete signature of "worst, and under-predicting, at high flow".
#
#   Separately, EXTREME PEAKS: for de-clustered flood crests (reusing the regime peak
#   detector) we record the ratio pred/true at each crest and stratify it by the crest's
#   RARITY (its true-flow exceedance percentile: p90–95 / p95–99 / p99–99.9 / >p99.9). If the
#   median ratio falls below 1 and keeps dropping for rarer events, the model systematically
#   clips the largest peaks — concrete evidence for "worst at extreme peaks".
#
# Instantaneous (same-time) conditioning isolates MAGNITUDE/BIAS skill from timing; the
# regime-peak script already covers timing. Post-hoc on the gridded NetCDFs; no model needed.
#
# Writes to the run directory (<split> defaults to "val"):
#   plots/<split>_skill_vs_flow_magnitude.png   rel-bias + rRMSE/rMAE vs true-flow percentile band
#   plots/<split>_peak_ratio_vs_rarity.png      pred/true crest ratio stratified by event rarity
#   metrics/<split>_skill_vs_flow_magnitude.csv per band: metrics + pooled sample size
#   metrics/<split>_peak_ratio_vs_rarity.csv    per rarity band: crest-ratio distribution
#
# Usage:
#   julia --project=. scripts/skill_vs_flow_magnitude.jl <run_dir> [split]
#         [--min-area KM2] [--staticmaps PATH] [--qvar river_q] [--min-steps N]

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using Statistics
using Printf

# _attribution_with_grids (grids + res.river), _regime_mask (peak crest detector)
include(joinpath(@__DIR__, "subcatch_mainstem_regimes.jl"))

# true-flow exceedance-percentile band edges (%). Deciles then tail refinement.
const PBANDS = Float64[0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99, 100]
const PBAND_LBL = [ "$(Int(PBANDS[i]))–$(Int(PBANDS[i+1]))" for i in 1:length(PBANDS)-1 ]
# peak-rarity band edges (%): how rare is the crest within its own record.
const RBANDS = Float64[90, 95, 99, 99.9, 100]
const RBAND_LBL = ["p90–95", "p95–99", "p99–99.9", ">p99.9"]

function _river_cells(res, Q)
    rv = res.river
    if rv isa AbstractVector{Bool} && length(rv) == size(Q, 1)
        return findall(rv)
    end
    # fallback: any cell with ≥2 finite, positive-variance true series
    return findall(i -> (v = filter(isfinite, @view Q[i, :]); length(v) > 2 && maximum(v) > 0),
                   axes(Q, 1))
end

function main(argv)
    pos = String[]; min_area = 100.0; staticmaps = nothing; qvar = "river_q"; min_steps = 50
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--min-area";       min_area = parse(Float64, argv[i+1]); i += 2
        elseif a == "--staticmaps"; staticmaps = argv[i+1]; i += 2
        elseif a == "--qvar";       qvar = argv[i+1]; i += 2
        elseif a == "--min-steps";  min_steps = parse(Int, argv[i+1]); i += 2
        else push!(pos, a); i += 1 end
    end
    length(pos) >= 1 || error("usage: julia --project=. scripts/skill_vs_flow_magnitude.jl <run_dir> [split] [--min-area KM2] [--staticmaps PATH] [--qvar VAR] [--min-steps N]")
    run_dir = abspath(pos[1])
    split   = length(pos) >= 2 ? pos[2] : "val"

    g = _attribution_with_grids(run_dir; split, min_area_km2 = min_area,
                                staticmaps_file = staticmaps, qvar)
    res, P, Q = g.res, g.P, g.Q
    cells = _river_cells(res, Q)
    nb = length(PBAND_LBL)

    # pooled accumulators per true-flow percentile band
    n_b   = zeros(Int, nb)
    st_b  = zeros(Float64, nb)   # Σ true
    sp_b  = zeros(Float64, nb)   # Σ pred
    sse_b = zeros(Float64, nb)   # Σ (pred-true)^2
    sae_b = zeros(Float64, nb)   # Σ |pred-true|

    # peak crest ratios stratified by rarity band
    ratios = [Float64[] for _ in 1:length(RBAND_LBL)]

    for o in cells
        qt = Float64.(@view Q[o, :]); qp = Float64.(@view P[o, :])
        fin = isfinite.(qt) .& isfinite.(qp)
        count(fin) >= min_steps || continue
        vt = sort(qt[fin])
        N = length(vt)
        thr = quantile(vt, PBANDS ./ 100)          # band thresholds in flow units
        @inbounds for t in eachindex(qt)
            fin[t] || continue
            b = clamp(searchsortedlast(thr, qt[t]), 1, nb)
            e = qp[t] - qt[t]
            n_b[b]  += 1
            st_b[b] += qt[t]; sp_b[b] += qp[t]
            sse_b[b] += e * e; sae_b[b] += abs(e)
        end
        # peaks: crest ratio vs rarity (percentile of the crest value within this record)
        pm = _regime_mask(qt, "peak")
        @inbounds for t in findall(pm)
            qt[t] > 0 || continue
            pct = 100 * searchsortedlast(vt, qt[t]) / N
            rb = clamp(searchsortedlast(RBANDS, pct), 1, length(RBAND_LBL))
            push!(ratios[rb], qp[t] / qt[t])
        end
    end

    rel_bias = [ st_b[b] > 0 ? (sp_b[b] - st_b[b]) / st_b[b] : NaN for b in 1:nb ]
    mean_t   = [ n_b[b] > 0 ? st_b[b] / n_b[b] : NaN for b in 1:nb ]
    rrmse    = [ (n_b[b] > 0 && mean_t[b] > 0) ? sqrt(sse_b[b] / n_b[b]) / mean_t[b] : NaN for b in 1:nb ]
    rmae     = [ (n_b[b] > 0 && mean_t[b] > 0) ? (sae_b[b] / n_b[b]) / mean_t[b] : NaN for b in 1:nb ]

    dirs = W._run_dirs(run_dir); foreach(mkpath, (dirs.metrics, dirs.plots))

    # ---- FIG A: skill vs flow-magnitude band ----
    figA = Figure(size = (1200, 520))
    x = 1:nb
    ax1 = Axis(figA[1, 1]; xlabel = "true-flow exceedance band  [percentile]",
               ylabel = "relative bias  (Σpred − Σtrue)/Σtrue",
               title = "systematic bias vs flow magnitude",
               xticks = (x, PBAND_LBL), xticklabelrotation = π / 4)
    cols = [ b >= 11 ? :firebrick : :steelblue for b in 1:nb ]   # highlight tail bands
    barplot!(ax1, x, rel_bias; color = cols)
    hlines!(ax1, [0.0]; color = :black)
    ax2 = Axis(figA[1, 2]; xlabel = "true-flow exceedance band  [percentile]",
               ylabel = "relative error / mean(true)",
               title = "relative scatter vs flow magnitude",
               xticks = (x, PBAND_LBL), xticklabelrotation = π / 4)
    lines!(ax2, x, rrmse; color = :crimson, linewidth = 2, label = "rRMSE")
    scatter!(ax2, x, rrmse; color = :crimson, markersize = 7)
    lines!(ax2, x, rmae; color = :slateblue, linewidth = 2, label = "rMAE")
    scatter!(ax2, x, rmae; color = :slateblue, markersize = 7)
    axislegend(ax2; position = :lt)
    pngA = joinpath(dirs.plots, "$(split)_skill_vs_flow_magnitude.png"); save(pngA, figA)

    # ---- FIG B: peak ratio vs rarity ----
    figB = Figure(size = (760, 520))
    axb = Axis(figB[1, 1]; xlabel = "flood-crest rarity  (true-flow exceedance percentile)",
               ylabel = "pred / true at crest",
               title = "peak magnitude skill by event rarity (1.0 = perfect)",
               xticks = (1:length(RBAND_LBL), RBAND_LBL))
    med_ratio = fill(NaN, length(RBAND_LBL))
    for b in 1:length(RBAND_LBL)
        r = ratios[b]
        isempty(r) && continue
        med_ratio[b] = median(r)
        boxplot!(axb, fill(b, length(r)), r; width = 0.55, color = (:darkorange, 0.45),
                 mediancolor = :black, whiskerwidth = 0.5, show_outliers = false)
    end
    pres = findall(isfinite, med_ratio)
    isempty(pres) || lines!(axb, pres, med_ratio[pres]; color = :black, linewidth = 2)
    hlines!(axb, [1.0]; color = :gray, linestyle = :dash)
    pngB = joinpath(dirs.plots, "$(split)_peak_ratio_vs_rarity.png"); save(pngB, figB)

    csvA = joinpath(dirs.metrics, "$(split)_skill_vs_flow_magnitude.csv")
    open(csvA, "w") do io
        println(io, "band_percentile,n_samples,mean_true,rel_bias,rRMSE,rMAE")
        for b in 1:nb
            @printf(io, "%s,%d,%.6g,%.6g,%.6g,%.6g\n",
                    PBAND_LBL[b], n_b[b], mean_t[b], rel_bias[b], rrmse[b], rmae[b])
        end
    end
    csvB = joinpath(dirs.metrics, "$(split)_peak_ratio_vs_rarity.csv")
    open(csvB, "w") do io
        println(io, "rarity_band,n_crests,median_ratio,q25_ratio,q75_ratio,frac_under_0p8")
        for b in 1:length(RBAND_LBL)
            r = ratios[b]
            if isempty(r)
                @printf(io, "%s,0,,,,\n", RBAND_LBL[b])
            else
                @printf(io, "%s,%d,%.4f,%.4f,%.4f,%.4f\n", RBAND_LBL[b], length(r),
                        median(r), quantile(r, 0.25), quantile(r, 0.75), mean(r .< 0.8))
            end
        end
    end

    println("\n=== skill vs flow magnitude ($(split)) : $run_dir ===")
    @printf("river cells used=%d\n", length(cells))
    println("band        n        rel_bias   rRMSE    rMAE")
    for b in 1:nb
        @printf("  %-7s %9d  %+8.3f  %6.3f  %6.3f\n", PBAND_LBL[b], n_b[b], rel_bias[b], rrmse[b], rmae[b])
    end
    println("peak ratio by rarity (median [IQR], frac<0.8):")
    for b in 1:length(RBAND_LBL)
        r = ratios[b]
        isempty(r) && (@printf("  %-10s  no crests\n", RBAND_LBL[b]); continue)
        @printf("  %-10s  %.3f [%.3f, %.3f]  frac<0.8=%.2f  (n=%d)\n", RBAND_LBL[b],
                median(r), quantile(r, 0.25), quantile(r, 0.75), mean(r .< 0.8), length(r))
    end
    println("wrote:\n  ", pngA, "\n  ", pngB, "\n  ", csvA, "\n  ", csvB)
    return (; pngA, pngB, csvA, csvB, rel_bias, rrmse, rmae, med_ratio, n_b, PBAND_LBL, RBAND_LBL, ratios)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
