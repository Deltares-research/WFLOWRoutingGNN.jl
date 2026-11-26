# Flow-regime main-stem error propagation for a trained WflowRoutingGNN run.
#
# Companion to `scripts/subcatch_mainstem_normalized.jl`. That script shows the
# advected/local/total RMS discharge error along the main stem, normalized by mean flow
# (percentage) or by upstream area (specific discharge), over ALL time steps. This script
# answers "are specific times / events dominating the error?" by recomputing the SAME
# decomposition and the SAME two normalizations SEPARATELY for four temporal views:
#
#   lowflow   : time steps where Q_true(outlet) <= its 30th percentile  (recession / base flow)
#   highflow  : time steps where Q_true(outlet) >= its 80th percentile  (the project's high-flow
#               convention, src/training.jl const_highflow_percentile_threshold = 0.8)
#   peak      : flood-event CRESTS only — local maxima of Q_true(outlet) above its 90th
#               percentile, de-clustered with a 5-step minimum separation (greedy, keep highest)
#   monthly   : pred & true aggregated to calendar-month means first, then decomposed over all
#               months (removes sub-monthly timing → error in the monthly water balance)
#
# Each regime mask is defined by the OUTLET's own true discharge and applied consistently to
# the outlet and its inlets, so the advected-vs-local split is self-consistent within the
# regime ("when THIS point is in high flow, how much of its error is carried in vs injected").
#
# Writes to the run directory (<split> defaults to "val"):
#   plots/<split>_subcatch_mainstem_pcterror_regimes.png   4-panel % error (one panel per regime)
#   plots/<split>_subcatch_mainstem_specific_regimes.png   4-panel specific-discharge error
#   metrics/<split>_subcatch_mainstem_regimes.csv          per outlet × regime, all components
#
# Usage:
#   julia --project=. scripts/subcatch_mainstem_regimes.jl <run_dir> [split]
#         [--min-area KM2] [--staticmaps PATH] [--qvar river_q]

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using NCDatasets
using Statistics
using Dates
using Printf

include(joinpath(@__DIR__, "subcatch_mainstem_normalized.jl"))  # _attribution_with_grids, _mean_true_signal

const REGIMES = ("lowflow", "highflow", "peak", "monthly")
const REGIME_TITLE = Dict("lowflow"  => "low flow (Q_true ≤ p30)",
                          "highflow" => "high flow (Q_true ≥ p80)",
                          "peak"     => "peak events (de-clustered crests > p90)",
                          "monthly"  => "monthly-mean flow")

_rms(x) = isempty(x) ? NaN : sqrt(mean(abs2, x))

# Boolean mask over the finite true series of one outlet cell for a daily regime.
function _regime_mask(qt::AbstractVector, regime::AbstractString)
    fin = isfinite.(qt)
    v = qt[fin]
    isempty(v) && return falses(length(qt))
    mask = falses(length(qt))
    if regime == "lowflow"
        thr = quantile(v, 0.30)
        @inbounds for t in eachindex(qt); mask[t] = fin[t] && qt[t] <= thr; end
    elseif regime == "highflow"
        thr = quantile(v, 0.80)
        @inbounds for t in eachindex(qt); mask[t] = fin[t] && qt[t] >= thr; end
    elseif regime == "peak"
        thr = quantile(v, 0.90)
        cand = Int[]
        @inbounds for t in 2:(length(qt) - 1)
            (fin[t] && fin[t-1] && fin[t+1]) || continue
            (qt[t] >= thr && qt[t] > qt[t-1] && qt[t] >= qt[t+1]) && push!(cand, t)
        end
        # greedy de-cluster: keep highest crests, enforce >= 5-step separation
        order = sort(cand; by = t -> qt[t], rev = true)
        taken = Int[]
        for t in order
            all(abs(t - u) >= 5 for u in taken) && push!(taken, t)
        end
        for t in taken; mask[t] = true; end
    else
        error("unknown regime $regime")
    end
    return mask
end

# Masked advected/local/total decomposition at one outlet, on daily matrices P,Q (n_cells,T).
# `tmask` is a boolean vector over time defined by the OUTLET regime; applied to outlet+inlets.
function _decomp_masked(P, Q, o::Int, ins::AbstractVector{<:Integer}, tmask::AbstractVector{Bool})
    T = size(P, 2)
    qp = @view P[o, :]; qt = @view Q[o, :]
    adv = zeros(T); ok = isfinite.(qp) .& isfinite.(qt)
    for u in ins
        up = @view P[u, :]; ut = @view Q[u, :]
        ok .&= isfinite.(up) .& isfinite.(ut)
        adv .+= up .- ut
    end
    sel = ok .& tmask
    any(sel) || return (; rms_total = NaN, rms_adv = NaN, rms_local = NaN, mean_q_true = NaN, n = 0)
    dq   = (qp .- qt)[sel]
    advk = adv[sel]
    eloc = dq .- advk
    return (; rms_total = _rms(dq), rms_adv = _rms(advk), rms_local = _rms(eloc),
              mean_q_true = mean(qt[sel]), n = count(sel))
end

# Aggregate a (n_cells,T) daily matrix to calendar-month means (NaN-aware). Returns (M, idx)
# where M is (n_cells, n_months) and columns follow the sorted unique year-months.
function _monthly_means(X, times)
    ym = [(year(t), month(t)) for t in times]
    keys_sorted = sort(unique(ym))
    pos = Dict(k => i for (i, k) in enumerate(keys_sorted))
    nmon = length(keys_sorted)
    n = size(X, 1)
    S = zeros(Float64, n, nmon); C = zeros(Int, n, nmon)
    @inbounds for t in axes(X, 2)
        j = pos[ym[t]]
        for i in axes(X, 1)
            x = X[i, t]
            if isfinite(x); S[i, j] += x; C[i, j] += 1; end
        end
    end
    M = fill(NaN, n, nmon)
    @inbounds for j in 1:nmon, i in 1:n
        C[i, j] > 0 && (M[i, j] = S[i, j] / C[i, j])
    end
    return M
end

function _panel!(ax, ms, rows, adv, loc, tot)
    x = 1:length(ms)
    barplot!(ax, x .- 0.2, adv; width = 0.4, color = :steelblue, label = "advected")
    barplot!(ax, x .+ 0.2, loc; width = 0.4, color = :tomato, label = "local")
    lines!(ax, x, tot; color = :black, label = "outlet total")
    scatter!(ax, x, tot; color = :black, markersize = 5)
end

function main(argv)
    pos = String[]; min_area = 100.0; staticmaps = nothing; qvar = "river_q"
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--min-area";       min_area = parse(Float64, argv[i+1]); i += 2
        elseif a == "--staticmaps"; staticmaps = argv[i+1]; i += 2
        elseif a == "--qvar";       qvar = argv[i+1]; i += 2
        else push!(pos, a); i += 1 end
    end
    length(pos) >= 1 || error("usage: julia --project=. scripts/subcatch_mainstem_regimes.jl <run_dir> [split] [--min-area KM2] [--staticmaps PATH] [--qvar VAR]")
    run_dir = abspath(pos[1])
    split   = length(pos) >= 2 ? pos[2] : "val"

    g = _attribution_with_grids(run_dir; split, min_area_km2 = min_area, staticmaps_file = staticmaps, qvar)
    res, P, Q = g.res, g.P, g.Q
    rows, tree = res.rows, res.tree
    ms = W.mainstem(tree)
    isempty(ms) && error("empty main stem")

    # time axis from the same source NetCDF
    dirs = W._run_dirs(run_dir)
    output_dir = isfile(joinpath(dirs.output, "$(split)_pred.nc")) ? dirs.output : run_dir
    times = NCDataset(joinpath(output_dir, "$(split)_pred.nc"), "r") do ds; ds["time"][:]; end

    # monthly-aggregated grids (computed once)
    Pm = _monthly_means(P, times); Qm = _monthly_means(Q, times)

    area = [rows[k].cum_area_km2 for k in ms]
    o    = [tree.outlets[k] for k in ms]

    # decomposition per regime per main-stem outlet
    comp = Dict{String,NamedTuple}()
    for reg in REGIMES
        adv = similar(area); loc = similar(area); tot = similar(area); qbar = similar(area)
        for (j, k) in enumerate(ms)
            ins = tree.outlets[tree.children[k]]
            if reg == "monthly"
                T = size(Qm, 2)
                d = _decomp_masked(Pm, Qm, o[j], ins, trues(T))
            else
                tmask = _regime_mask(Q[o[j], :], reg)
                d = _decomp_masked(P, Q, o[j], ins, tmask)
            end
            adv[j] = d.rms_adv; loc[j] = d.rms_local; tot[j] = d.rms_total; qbar[j] = d.mean_q_true
        end
        comp[reg] = (; adv, loc, tot, qbar)
    end

    foreach(mkpath, (dirs.metrics, dirs.plots))
    xticks = (1:length(ms), [string(round(Int, rows[k].cum_area_km2)) * " km²" for k in ms])

    # ---- percentage-error figure (2×2 panels) ----
    figp = Figure(size = (1400, 900))
    for (pi, reg) in enumerate(REGIMES)
        c = comp[reg]
        ax = Axis(figp[cld(pi, 2), mod1(pi, 2)]; title = "% error — " * REGIME_TITLE[reg], titlesize = 13,
                  xlabel = "main stem (upstream → downstream)", ylabel = "RMS error / mean Q_true  [%]",
                  xticks, xticklabelrotation = π / 4, xticklabelsize = 8)
        _panel!(ax, ms, rows, 100 .* c.adv ./ c.qbar, 100 .* c.loc ./ c.qbar, 100 .* c.tot ./ c.qbar)
        pi == 1 && axislegend(ax; position = :rt, labelsize = 9)
    end
    Label(figp[0, :], "percentage discharge error by flow regime along the main stem";
          fontsize = 15, font = :bold)
    pA = joinpath(dirs.plots, "$(split)_subcatch_mainstem_pcterror_regimes.png"); save(pA, figp)

    # ---- specific-discharge-error figure (2×2 panels) ----
    figs = Figure(size = (1400, 900))
    for (pi, reg) in enumerate(REGIMES)
        c = comp[reg]
        ax = Axis(figs[cld(pi, 2), mod1(pi, 2)]; title = "specific error — " * REGIME_TITLE[reg], titlesize = 13,
                  xlabel = "main stem (upstream → downstream)", ylabel = "RMS error / area  [m³/s/km²]",
                  xticks, xticklabelrotation = π / 4, xticklabelsize = 8)
        _panel!(ax, ms, rows, c.adv ./ area, c.loc ./ area, c.tot ./ area)
        pi == 1 && axislegend(ax; position = :rt, labelsize = 9)
    end
    Label(figs[0, :], "specific-discharge error by flow regime along the main stem";
          fontsize = 15, font = :bold)
    pB = joinpath(dirs.plots, "$(split)_subcatch_mainstem_specific_regimes.png"); save(pB, figs)

    # ---- CSV ----
    csv = joinpath(dirs.metrics, "$(split)_subcatch_mainstem_regimes.csv")
    open(csv, "w") do io
        println(io, "regime,stem_order,outlet_cell,cum_area_km2,mean_q_true,rms_adv,rms_local,rms_total,",
                    "pct_adv,pct_local,pct_total,spec_adv,spec_local,spec_total")
        for reg in REGIMES
            c = comp[reg]
            for (j, k) in enumerate(ms)
                @printf(io, "%s,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n",
                        reg, j, o[j], area[j], c.qbar[j], c.adv[j], c.loc[j], c.tot[j],
                        100c.adv[j]/c.qbar[j], 100c.loc[j]/c.qbar[j], 100c.tot[j]/c.qbar[j],
                        c.adv[j]/area[j], c.loc[j]/area[j], c.tot[j]/area[j])
            end
        end
    end

    println("\n=== main-stem error by flow regime ($(split), route = $(res.route)) : $run_dir ===")
    @printf("main-stem outlets=%d  (area %.0f → %.0f km²)  daily steps=%d  months=%d\n",
            length(ms), first(area), last(area), length(times), size(Qm, 2))
    for reg in REGIMES
        c = comp[reg]
        @printf("  %-9s outlet %%err (upstream→down): %.1f%% → %.1f%%   (local share at outlet %.0f%%)\n",
                reg, 100c.tot[1]/c.qbar[1], 100c.tot[end]/c.qbar[end],
                100 * c.loc[end] / max(c.tot[end], eps()))
    end
    println("wrote:\n  $pA\n  $pB\n  $csv")
    return (; pA, pB, csv, comp)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
