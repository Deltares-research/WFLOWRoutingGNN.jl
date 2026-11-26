# Temporal stability of skill and of our conclusions over the free-rollout duration.
#
# IMPORTANT: `output/<split>_pred.nc` is a SINGLE continuous autoregressive free rollout
# from one initial condition (src/rollout.jl `rollout` feeds its own predicted state back
# every step; src/pipeline.jl `infer_run` → `evaluate_trajectory` does no teacher forcing
# and no resets). So the full val series (here 2271 days ≈ 6.2 yr) is ONE rollout, and
# every earlier diagnostic (regimes, size crossover, skill-vs-magnitude, error mass) was
# already measured on a free rollout. "Does performance drift with lead time?" is therefore
# answerable by slicing this same series along time.
#
# This script cuts the rollout into sequential time windows and, per window, recomputes the
# headline diagnostics so we can see whether they DRIFT (error accumulation / instability) or
# stay FLAT (the stable-looking rollout is genuinely stable), and whether the conclusions we
# drew hold throughout:
#   rel_bias_all   (Σpred−Σtrue)/Σtrue over all river cells×steps     — overall systematic bias
#   rRMSE_all      rms(pred−true)/mean(true)                          — overall relative scatter
#   rel_bias_high  same but only steps ≥ each cell's GLOBAL p80 true  — the high-flow under-prediction
#   frac_mse_top20 share of window MSE from steps ≥ cell p80          — the error-concentration claim
#   median_nse     per-cell NSE within the window, spatial median     — distributional skill
# Per-cell thresholds (p80) are fixed over the WHOLE rollout so a window's regime membership
# does not drift with the window — isolating temporal drift from threshold drift.
#
# Writes to the run directory (<split> defaults to "val"):
#   plots/<split>_skill_vs_rollout_time.png   4-panel: each diagnostic vs rollout day/date
#   metrics/<split>_skill_vs_rollout_time.csv per window: dates, all diagnostics, sample size
#
# Usage:
#   julia --project=. scripts/skill_vs_rollout_time.jl <run_dir> [split]
#         [--nwin N] [--min-area KM2] [--staticmaps PATH] [--qvar river_q]

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using NCDatasets
using Statistics
using Dates
using Printf

include(joinpath(@__DIR__, "subcatch_mainstem_regimes.jl"))  # _attribution_with_grids, _load-like helpers

function _rollout_times(run_dir, split)
    dirs = W._run_dirs(run_dir)
    p = isfile(joinpath(dirs.output, "$(split)_pred.nc")) ?
        joinpath(dirs.output, "$(split)_pred.nc") : joinpath(run_dir, "$(split)_pred.nc")
    NCDataset(p) do ds
        tn = haskey(ds, "time") ? "time" :
             first(k for k in keys(ds.dim) if occursin("time", lowercase(k)))
        collect(ds[tn][:])
    end
end

_nse(p, t) = (den = sum(abs2, t .- mean(t)); den > 0 ? 1 - sum(abs2, p .- t) / den : NaN)

function main(argv)
    pos = String[]; nwin = 24; min_area = 100.0; staticmaps = nothing; qvar = "river_q"
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--nwin";          nwin = parse(Int, argv[i+1]); i += 2
        elseif a == "--min-area";  min_area = parse(Float64, argv[i+1]); i += 2
        elseif a == "--staticmaps"; staticmaps = argv[i+1]; i += 2
        elseif a == "--qvar";      qvar = argv[i+1]; i += 2
        else push!(pos, a); i += 1 end
    end
    length(pos) >= 1 || error("usage: julia --project=. scripts/skill_vs_rollout_time.jl <run_dir> [split] [--nwin N] [--min-area KM2] [--staticmaps PATH] [--qvar VAR]")
    run_dir = abspath(pos[1]); split = length(pos) >= 2 ? pos[2] : "val"

    g = _attribution_with_grids(run_dir; split, min_area_km2 = min_area,
                                staticmaps_file = staticmaps, qvar)
    res, P, Q = g.res, g.P, g.Q
    rv = res.river
    cells = (rv isa AbstractVector{Bool} && length(rv) == size(Q, 1)) ? findall(rv) :
            findall(i -> (v = filter(isfinite, @view Q[i, :]); length(v) > 2 && maximum(v) > 0), axes(Q, 1))
    times = _rollout_times(run_dir, split)
    T = size(Q, 2)
    length(times) == T || (times = times[1:T])

    # per-cell global p80 true threshold (fixed over whole rollout)
    thr80 = Dict{Int,Float64}()
    for o in cells
        v = filter(isfinite, @view Q[o, :])
        thr80[o] = isempty(v) ? Inf : quantile(v, 0.80)
    end

    # sequential equal-length windows over the time axis
    edges = round.(Int, range(0, T; length = nwin + 1))
    wmid_day = Float64[]; wdate = DateTime[]
    relb_all = Float64[]; rrmse_all = Float64[]; relb_high = Float64[]
    frac_top = Float64[]; med_nse = Float64[]; nsmp = Int[]

    for w in 1:nwin
        a = edges[w] + 1; b = edges[w+1]
        a <= b || continue
        st = 0.0; sp = 0.0; sse = 0.0; nall = 0
        st_h = 0.0; sp_h = 0.0; sse_h = 0.0
        nselist = Float64[]
        for o in cells
            qp = @view P[o, a:b]; qt = @view Q[o, a:b]
            th = thr80[o]
            pv = Float64[]; tv = Float64[]
            @inbounds for k in eachindex(qt)
                (isfinite(qt[k]) && isfinite(qp[k])) || continue
                e = qp[k] - qt[k]
                st += qt[k]; sp += qp[k]; sse += e*e; nall += 1
                push!(pv, qp[k]); push!(tv, qt[k])
                if qt[k] >= th
                    st_h += qt[k]; sp_h += qp[k]; sse_h += e*e
                end
            end
            length(tv) > 2 && push!(nselist, _nse(pv, tv))
        end
        nall == 0 && continue
        mt = st / nall
        push!(wmid_day, (a + b) / 2)
        push!(wdate, times[clamp(round(Int, (a + b) / 2), 1, T)])
        push!(relb_all, st > 0 ? (sp - st) / st : NaN)
        push!(rrmse_all, mt > 0 ? sqrt(sse / nall) / mt : NaN)
        push!(relb_high, st_h > 0 ? (sp_h - st_h) / st_h : NaN)
        push!(frac_top, sse > 0 ? sse_h / sse : NaN)
        push!(med_nse, isempty(nselist) ? NaN : median(filter(isfinite, nselist)))
        push!(nsmp, nall)
    end

    x = Dates.value.(Date.(wdate))  # days for a continuous axis; label with dates below
    xr = 1:length(wdate)
    xt = (xr, [Dates.format(d, "yyyy-mm") for d in wdate])
    thin = max(1, length(wdate) ÷ 8)
    xticks = (xr[1:thin:end], [Dates.format(d, "yyyy-mm") for d in wdate[1:thin:end]])

    fig = Figure(size = (1250, 820))
    ax1 = Axis(fig[1, 1]; ylabel = "relative bias", title = "overall systematic bias vs rollout time",
               xticks = xticks, xticklabelrotation = π/5)
    lines!(ax1, xr, relb_all; color = :steelblue, linewidth = 2); scatter!(ax1, xr, relb_all; color = :steelblue, markersize = 6)
    hlines!(ax1, [0.0]; color = :black, linestyle = :dash)

    ax2 = Axis(fig[1, 2]; ylabel = "rRMSE", title = "overall relative scatter vs rollout time",
               xticks = xticks, xticklabelrotation = π/5)
    lines!(ax2, xr, rrmse_all; color = :crimson, linewidth = 2); scatter!(ax2, xr, rrmse_all; color = :crimson, markersize = 6)

    ax3 = Axis(fig[2, 1]; ylabel = "high-flow relative bias (≥p80)",
               title = "conclusion check: high-flow under-prediction vs rollout time",
               xticks = xticks, xticklabelrotation = π/5)
    lines!(ax3, xr, relb_high; color = :firebrick, linewidth = 2); scatter!(ax3, xr, relb_high; color = :firebrick, markersize = 6)
    hlines!(ax3, [0.0]; color = :black, linestyle = :dash)

    ax4 = Axis(fig[2, 2]; ylabel = "share of window MSE from ≥p80 steps",
               title = "conclusion check: error concentration vs rollout time",
               xticks = xticks, xticklabelrotation = π/5)
    lines!(ax4, xr, frac_top; color = :seagreen, linewidth = 2); scatter!(ax4, xr, frac_top; color = :seagreen, markersize = 6)
    hlines!(ax4, [0.2]; color = :gray, linestyle = :dash)  # uniform-share reference (top 20% flows)

    Label(fig[0, :], "skill & conclusions over the $(round((Date(last(wdate))-Date(first(wdate))).value/365.25, digits=1))-yr free rollout  ($(split))";
          fontsize = 16, font = :bold)
    dirs = W._run_dirs(run_dir); foreach(mkpath, (dirs.metrics, dirs.plots))
    png = joinpath(dirs.plots, "$(split)_skill_vs_rollout_time.png"); save(png, fig)

    csv = joinpath(dirs.metrics, "$(split)_skill_vs_rollout_time.csv")
    open(csv, "w") do io
        println(io, "window,mid_date,n_samples,rel_bias_all,rRMSE_all,rel_bias_high,frac_mse_top20,median_nse")
        for w in eachindex(wdate)
            @printf(io, "%d,%s,%d,%.6g,%.6g,%.6g,%.6g,%.6g\n", w, Dates.format(wdate[w], "yyyy-mm-dd"),
                    nsmp[w], relb_all[w], rrmse_all[w], relb_high[w], frac_top[w], med_nse[w])
        end
    end

    # trend test: Spearman of each series vs window index (monotone drift?)
    rk(v) = (p = sortperm(v); r = similar(float(v)); r[p] = 1:length(v); r)
    sp(v) = (m = isfinite.(v); count(m) < 3 ? NaN : cor(rk(xr[m]), rk(v[m])))
    println("\n=== skill vs rollout time ($(split)) : $run_dir ===")
    @printf("river cells=%d, windows=%d (~%d days each), span %s – %s\n",
            length(cells), length(wdate), round(Int, T / nwin),
            Dates.format(first(wdate), "yyyy-mm"), Dates.format(last(wdate), "yyyy-mm"))
    @printf("rel_bias_all : mean %+.3f  range [%+.3f, %+.3f]  trend ρ=%+.2f\n",
            mean(skipmissing(relb_all)), minimum(relb_all), maximum(relb_all), sp(relb_all))
    @printf("rRMSE_all    : mean %.3f  range [%.3f, %.3f]  trend ρ=%+.2f\n",
            mean(rrmse_all), minimum(rrmse_all), maximum(rrmse_all), sp(rrmse_all))
    @printf("rel_bias_high: mean %+.3f  range [%+.3f, %+.3f]  trend ρ=%+.2f\n",
            mean(relb_high), minimum(relb_high), maximum(relb_high), sp(relb_high))
    @printf("frac_mse_top20: mean %.3f  range [%.3f, %.3f]  trend ρ=%+.2f\n",
            mean(frac_top), minimum(frac_top), maximum(frac_top), sp(frac_top))
    @printf("median_nse   : mean %.3f  range [%.3f, %.3f]  trend ρ=%+.2f\n",
            mean(filter(isfinite, med_nse)), minimum(filter(isfinite, med_nse)),
            maximum(filter(isfinite, med_nse)), sp(med_nse))
    println("wrote:\n  ", png, "\n  ", csv)
    return (; png, csv, wdate, relb_all, rrmse_all, relb_high, frac_top, med_nse, nsmp,
              trends = (; relb_all = sp(relb_all), rrmse_all = sp(rrmse_all),
                          relb_high = sp(relb_high), frac_top = sp(frac_top), med_nse = sp(med_nse)))
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
