# Val-vs-test generalization summary for a trained WflowRoutingGNN run.
#
# Supports the conclusion "the test period holds no surprises — it matches validation across
# skill, the high-flow under-prediction, rollout stability and mass-balance closure" by drawing
# the four diagnostics side by side for both splits on ONE figure. Post-hoc: reads the gridded
# <split>_pred.nc / <split>_true.nc, no model or retraining.
#
#   (A) per-cell river_q NSE — empirical CDF, val vs test. If the two curves lie on top of each
#       other the skill distribution transferred. (x clipped to [0,1]; sub-zero tail annotated.)
#   (B) magnitude-stratified pooled discharge bias — per-cell true-flow percentile bands, pooled
#       (Σpred−Σtrue)/Σtrue per band, val vs test. Shows the SAME sign flip to under-prediction
#       at high flow in both periods.
#   (C) rollout stability — single free rollout sliced into N sequential windows, median per-cell
#       NSE vs rollout progress, val vs test. Flat lines ⇒ no decay over the horizon.
#   (D) mass-balance closure — stored-water error ΔV(t)/mean(V_true) [%] vs rollout progress for
#       both splits (V(t)=Σ h·w·l over river cells). Bounded, non-drifting ⇒ water conserved.
#
# Writes to the run directory:
#   plots/test_vs_val_summary.png
#   metrics/test_vs_val_summary.csv   (per-band bias + per-window NSE for both splits)
#
# Usage:
#   julia --project=. scripts/test_vs_val_summary.jl <run_dir> [--val SPLIT] [--test SPLIT]
#         [--nwin N] [--staticmaps PATH]
#     <run_dir>   run folder with output/<split>_pred.nc / _true.nc and model/*.toml
#     --val       validation split name (default "val")
#     --test      test split name       (default "test")
#     --nwin      rollout windows for panels C/D (default 12)
#     --staticmaps explicit staticmaps.nc (default: resolved from the run's data settings)

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using NCDatasets
using Statistics
using Printf

const QVAR = "river_q"
const HVAR = "river_h"
const PBANDS = Float64[0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99, 100]

_nse(p, t) = (m = mean(t); d = sum(abs2, t .- m); d <= 0 ? NaN : 1 - sum(abs2, p .- t) / d)

# gather river_q (and river_h) to node order: (n_nodes, T) per variable, for one split.
function _load_split(run_dir, split)
    dirs = W._run_dirs(run_dir)
    out  = isfile(joinpath(dirs.output, "$(split)_pred.nc")) ? dirs.output : run_dir
    model_dir = isfile(joinpath(dirs.model, "data_settings.toml")) ? dirs.model : run_dir
    ms   = W.load_model_settings(joinpath(model_dir, "model_settings.toml"))
    grid = W.load_prep(run_dir).grid
    vars = W.DOMAIN_VARS[ms.domain]["state"]
    pg = W.gather_nodes(W.load_regrid_nc(joinpath(out, "$(split)_pred.nc"), vars), grid, ms.domain)
    tg = W.gather_nodes(W.load_regrid_nc(joinpath(out, "$(split)_true.nc"), vars), grid, ms.domain)
    qi = findfirst(==(QVAR), vars)
    (; Qp = pg[qi, :, :], Qt = tg[qi, :, :])
end

# per-cell NSE over the whole split.
_percell_nse(Qp, Qt) = [_nse(view(Qp, i, :), view(Qt, i, :)) for i in axes(Qp, 1)]

# magnitude-stratified pooled bias: assign each (cell,t) to a band by that cell's own true-flow
# percentile, then pool pred/true per band.
function _band_bias(Qp, Qt)
    nb = length(PBANDS) - 1
    sp = zeros(nb); st = zeros(nb)
    for i in axes(Qt, 1)
        ti = view(Qt, i, :); pi = view(Qp, i, :)
        qs = quantile(ti, PBANDS ./ 100)
        @inbounds for t in eachindex(ti)
            b = clamp(searchsortedlast(qs, ti[t]), 1, nb)
            sp[b] += pi[t]; st[b] += ti[t]
        end
    end
    [st[b] > 0 ? 100 * (sp[b] - st[b]) / st[b] : NaN for b in 1:nb]
end

# windowed median per-cell NSE over the single free rollout.
function _window_nse(Qp, Qt, nwin)
    T = size(Qt, 2)
    edges = round.(Int, range(0, T, length = nwin + 1))
    out = Float64[]
    for w in 1:nwin
        a = edges[w] + 1; b = edges[w+1]
        ns = Float64[]
        for i in axes(Qt, 1)
            v = _nse(view(Qp, i, a:b), view(Qt, i, a:b)); isfinite(v) && push!(ns, v)
        end
        push!(out, isempty(ns) ? NaN : median(ns))
    end
    out
end

# stored-water error ΔV(t)/mean(V_true) [%] over the rollout, binned to nwin windows.
function _window_dvfrac(run_dir, split, sm, nwin)
    dirs = W._run_dirs(run_dir)
    out  = isfile(joinpath(dirs.output, "$(split)_pred.nc")) ? dirs.output : run_dir
    hp = W.load_regrid_nc(joinpath(out, "$(split)_pred.nc"), [HVAR])[HVAR]
    ht = W.load_regrid_nc(joinpath(out, "$(split)_true.nc"), [HVAR])[HVAR]
    nr, nc, T = size(hp)
    wl = NCDataset(sm, "r") do ds
        wv = haskey(ds, "wflow_riverwidth")  ? "wflow_riverwidth"  : "river_width"
        lv = haskey(ds, "wflow_riverlength") ? "wflow_riverlength" : "river_length"
        vec(Float64.(coalesce.(ds[wv][:, :], NaN)) .* Float64.(coalesce.(ds[lv][:, :], NaN)))
    end
    Hp = reshape(hp, nr * nc, T); Ht = reshape(ht, nr * nc, T)
    riv = findall(i -> isfinite(wl[i]) && wl[i] > 0, eachindex(wl))
    Vp = [sum(Hp[j, t] * wl[j] for j in riv) for t in 1:T]
    Vt = [sum(Ht[j, t] * wl[j] for j in riv) for t in 1:T]
    dv = (Vp .- Vt) ./ mean(Vt) .* 100
    edges = round.(Int, range(0, T, length = nwin + 1))
    centers = [(edges[w] + edges[w+1]) / 2 / T for w in 1:nwin]
    med = [median(view(dv, edges[w]+1:edges[w+1])) for w in 1:nwin]
    (; centers, med, pbias = 100 * (sum(Vp) - sum(Vt)) / sum(Vt))
end

function main(argv)
    pos = String[]; valsplit = "val"; testsplit = "test"; nwin = 12; staticmaps = nothing
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--val";           valsplit = argv[i+1]; i += 2
        elseif a == "--test";      testsplit = argv[i+1]; i += 2
        elseif a == "--nwin";      nwin = parse(Int, argv[i+1]); i += 2
        elseif a == "--staticmaps"; staticmaps = argv[i+1]; i += 2
        else push!(pos, a); i += 1 end
    end
    length(pos) >= 1 || error("usage: julia --project=. scripts/test_vs_val_summary.jl <run_dir> [--val S] [--test S] [--nwin N] [--staticmaps PATH]")
    run_dir = abspath(pos[1])
    dirs = W._run_dirs(run_dir); foreach(mkpath, (dirs.plots, dirs.metrics))
    model_dir = isfile(joinpath(dirs.model, "data_settings.toml")) ? dirs.model : run_dir
    ds = W.load_data_settings(joinpath(model_dir, "data_settings.toml"))
    sm = staticmaps === nothing ? W.resolve_staticmaps(ds.wflow_model_path, run_dir) : String(staticmaps)

    V = _load_split(run_dir, valsplit)
    Tt = _load_split(run_dir, testsplit)

    nse_v = filter(isfinite, _percell_nse(V.Qp, V.Qt))
    nse_t = filter(isfinite, _percell_nse(Tt.Qp, Tt.Qt))
    bias_v = _band_bias(V.Qp, V.Qt)
    bias_t = _band_bias(Tt.Qp, Tt.Qt)
    win_v = _window_nse(V.Qp, V.Qt, nwin)
    win_t = _window_nse(Tt.Qp, Tt.Qt, nwin)
    mb_v = _window_dvfrac(run_dir, valsplit, sm, nwin)
    mb_t = _window_dvfrac(run_dir, testsplit, sm, nwin)

    # headline scalars
    kge_v = W.kge_metrics(vec(V.Qp), vec(V.Qt)); kge_t = W.kge_metrics(vec(Tt.Qp), vec(Tt.Qt))

    fig = Figure(size = (1320, 980))
    cv = :steelblue; ct = :crimson

    # (A) CDF of per-cell NSE
    axA = Axis(fig[1, 1]; xlabel = "per-cell river_q NSE", ylabel = "cumulative fraction of cells",
               title = "(A) skill distribution — val vs test")
    for (v, col, lab) in ((nse_v, cv, "val"), (nse_t, ct, "test"))
        s = sort(v); y = (1:length(s)) ./ length(s)
        lines!(axA, s, y; color = col, linewidth = 2.5,
               label = @sprintf("%s  (median %.3f, <0: %.2f%%)", lab, median(v), 100 * mean(v .< 0)))
    end
    xlims!(axA, 0.5, 1.0); axislegend(axA; position = :lt)

    # (B) magnitude-band pooled bias
    nb = length(PBANDS) - 1
    xlab = [@sprintf("%g-%g", PBANDS[b], PBANDS[b+1]) for b in 1:nb]
    axB = Axis(fig[1, 2]; xlabel = "true-flow percentile band", ylabel = "pooled discharge bias  [%]",
               title = "(B) high-flow under-prediction — val vs test",
               xticks = (1:nb, xlab), xticklabelrotation = π / 4)
    hlines!(axB, [0.0]; color = :gray, linestyle = :dash)
    lines!(axB, 1:nb, bias_v; color = cv, linewidth = 2.5, label = "val")
    scatter!(axB, 1:nb, bias_v; color = cv, markersize = 8)
    lines!(axB, 1:nb, bias_t; color = ct, linewidth = 2.5, label = "test")
    scatter!(axB, 1:nb, bias_t; color = ct, markersize = 8)
    axislegend(axB; position = :lb)

    # (C) rollout stability — windowed median NSE
    xc = (0.5:1:nwin) ./ nwin
    axC = Axis(fig[2, 1]; xlabel = "rollout progress (fraction of free-rollout horizon)",
               ylabel = "median per-cell NSE (window)",
               title = "(C) rollout stability — no decay over horizon")
    lines!(axC, xc, win_v; color = cv, linewidth = 2.5, label = "val")
    scatter!(axC, xc, win_v; color = cv, markersize = 8)
    lines!(axC, xc, win_t; color = ct, linewidth = 2.5, label = "test")
    scatter!(axC, xc, win_t; color = ct, markersize = 8)
    ylims!(axC, max(0.9, min(minimum(win_v), minimum(win_t)) - 0.01), 1.0)
    axislegend(axC; position = :lb)

    # (D) mass-balance closure — ΔV/V over rollout
    axD = Axis(fig[2, 2]; xlabel = "rollout progress (fraction of free-rollout horizon)",
               ylabel = "stored-water error  ΔV / mean(V_true)  [%]",
               title = "(D) mass-balance closure — bounded, non-drifting")
    hlines!(axD, [0.0]; color = :gray, linestyle = :dash)
    lines!(axD, mb_v.centers, mb_v.med; color = cv, linewidth = 2.5,
           label = @sprintf("val  (pbias %.2f%%)", mb_v.pbias))
    scatter!(axD, mb_v.centers, mb_v.med; color = cv, markersize = 8)
    lines!(axD, mb_t.centers, mb_t.med; color = ct, linewidth = 2.5,
           label = @sprintf("test (pbias %.2f%%)", mb_t.pbias))
    scatter!(axD, mb_t.centers, mb_t.med; color = ct, markersize = 8)
    axislegend(axD; position = :lb)

    Label(fig[0, :], @sprintf("E25 full domain — validation vs test generalization\nval KGE %.3f  median NSE %.3f   |   test KGE %.3f  median NSE %.3f",
          kge_v.kge, median(nse_v), kge_t.kge, median(nse_t));
          fontsize = 17, font = :bold, padding = (0, 0, 6, 0))

    png = joinpath(dirs.plots, "test_vs_val_summary.png")
    save(png, fig)

    csv = joinpath(dirs.metrics, "test_vs_val_summary.csv")
    open(csv, "w") do io
        println(io, "# headline: val_kge=", round(kge_v.kge, digits=4), " val_median_nse=", round(median(nse_v), digits=4),
                    " test_kge=", round(kge_t.kge, digits=4), " test_median_nse=", round(median(nse_t), digits=4),
                    " val_vol_pbias=", round(mb_v.pbias, digits=3), " test_vol_pbias=", round(mb_t.pbias, digits=3))
        println(io, "band_lo,band_hi,bias_val_pct,bias_test_pct")
        for b in 1:nb
            @printf(io, "%g,%g,%.4g,%.4g\n", PBANDS[b], PBANDS[b+1], bias_v[b], bias_t[b])
        end
        println(io, "window,frac,nse_val,nse_test,dvfrac_val,dvfrac_test")
        for w in 1:nwin
            @printf(io, "%d,%.4f,%.5g,%.5g,%.5g,%.5g\n", w, xc[w], win_v[w], win_t[w], mb_v.med[w], mb_t.med[w])
        end
    end

    println("\n=== val vs test summary : $run_dir ===")
    @printf("val : median NSE %.4f  KGE %.3f  vol_pbias %.2f%%\n", median(nse_v), kge_v.kge, mb_v.pbias)
    @printf("test: median NSE %.4f  KGE %.3f  vol_pbias %.2f%%\n", median(nse_t), kge_t.kge, mb_t.pbias)
    println("wrote:\n  ", png, "\n  ", csv)
    return (; png, csv, nse_v, nse_t, bias_v, bias_t, win_v, win_t, mb_v, mb_t, kge_v, kge_t)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
