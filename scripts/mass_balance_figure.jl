# Mass-balance figure for a trained WflowRoutingGNN run: total present water vs ground truth
# and the stored-water budget closure over the free rollout.
#
# Two quantities, both from the gridded river_h fields + channel geometry (w·l), so they work
# post-hoc on any run's output NetCDFs (no model/retraining):
#
#   (A) TOTAL PRESENT WATER:  V(t) = Σ_i h_i(t)·w_i·l_i  over river cells  [m³]
#       predicted vs wflow truth, as two overlaid time series. This is the domain water
#       STORAGE — the conservation companion to the discharge skill. Annotated with NSE(V),
#       correlation, and the volume percent-bias.
#
#   (B) MASS-BALANCE CLOSURE:  the stored-water error ΔV(t) = V_pred − V_true  [m³], with its
#       least-squares DRIFT (m³/step) and the volume percent-bias band. A conservative model
#       keeps ΔV BOUNDED and NON-DRIFTING over the rollout (water is neither created nor
#       destroyed relative to truth); a leak/blow-up shows as a trend. Uses the project's
#       formulation-independent `field_volume_bias` (src/postprocess.jl) for pbias/drift.
#
# Geometry (w·l) is read from the run's staticmaps (wflow_riverwidth·wflow_riverlength) on the
# SAME grid as the regridded output; river cells come from the attribution river mask.
#
# Writes to the run directory (<split> defaults to "val"):
#   plots/<split>_mass_balance.png          2-panel: total water vs truth + closure (ΔV, drift)
#   metrics/<split>_mass_balance.csv        per step: V_pred, V_true, dV; header carries scalars
#
# Usage:
#   julia --project=. scripts/mass_balance_figure.jl <run_dir> [split]
#         [--min-area KM2] [--staticmaps PATH] [--hvar river_h]

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using NCDatasets
using Statistics
using Dates
using Printf

include(joinpath(@__DIR__, "subcatch_mainstem_normalized.jl"))  # _attribution_with_grids

function _channel_area(staticmaps_file, nrows, ncols)
    NCDataset(staticmaps_file, "r") do ds
        wv = haskey(ds, "wflow_riverwidth")  ? "wflow_riverwidth"  :
             (haskey(ds, "river_width")  ? "river_width"  : error("no river width in staticmaps"))
        lv = haskey(ds, "wflow_riverlength") ? "wflow_riverlength" :
             (haskey(ds, "river_length") ? "river_length" : error("no river length in staticmaps"))
        w = Float64.(coalesce.(ds[wv][:, :], NaN))
        l = Float64.(coalesce.(ds[lv][:, :], NaN))
        size(w) == (nrows, ncols) ||
            error("staticmaps geometry $(size(w)) != discharge grid ($nrows, $ncols)")
        vec(w .* l)
    end
end

function _times(run_dir, split)
    dirs = W._run_dirs(run_dir)
    p = isfile(joinpath(dirs.output, "$(split)_pred.nc")) ?
        joinpath(dirs.output, "$(split)_pred.nc") : joinpath(run_dir, "$(split)_pred.nc")
    NCDataset(p) do ds
        tn = haskey(ds, "time") ? "time" :
             first(k for k in keys(ds.dim) if occursin("time", lowercase(k)))
        collect(ds[tn][:])
    end
end

function main(argv)
    pos = String[]; min_area = 100.0; staticmaps = nothing; hvar = "river_h"; slide_fs = 40
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--min-area";       min_area = parse(Float64, argv[i+1]); i += 2
        elseif a == "--fontsize";   slide_fs = parse(Int, argv[i+1]); i += 2
        elseif a == "--staticmaps"; staticmaps = argv[i+1]; i += 2
        elseif a == "--hvar";       hvar = argv[i+1]; i += 2
        else push!(pos, a); i += 1 end
    end
    length(pos) >= 1 || error("usage: julia --project=. scripts/mass_balance_figure.jl <run_dir> [split] [--min-area KM2] [--staticmaps PATH] [--hvar VAR]")
    run_dir = abspath(pos[1]); split = length(pos) >= 2 ? pos[2] : "val"

    # attribution gives the river mask + grid shape + resolved staticmaps path
    g = _attribution_with_grids(run_dir; split, min_area_km2 = min_area,
                                staticmaps_file = staticmaps, qvar = "river_q")
    res = g.res
    nr, nc = res.nrows, res.ncols
    dirs = W._run_dirs(run_dir)
    out  = isfile(joinpath(dirs.output, "$(split)_pred.nc")) ? dirs.output : run_dir
    ds   = W.load_data_settings(joinpath(isfile(joinpath(dirs.model, "data_settings.toml")) ? dirs.model : run_dir, "data_settings.toml"))
    sm   = staticmaps === nothing ? W.resolve_staticmaps(ds.wflow_model_path, run_dir) : String(staticmaps)

    hp = W.load_regrid_nc(joinpath(out, "$(split)_pred.nc"), [hvar])[hvar]
    ht = W.load_regrid_nc(joinpath(out, "$(split)_true.nc"), [hvar])[hvar]
    T  = size(hp, 3)
    Hp = reshape(hp, nr * nc, T); Ht = reshape(ht, nr * nc, T)
    wl = _channel_area(sm, nr, nc)
    rivcells = findall(res.river)

    # total present water V(t) over river cells (cells finite in both fields and with valid wl)
    Vp = fill(NaN, T); Vt = fill(NaN, T)
    for t in 1:T
        sp = 0.0; st = 0.0; any_ = false
        @inbounds for i in rivcells
            w = wl[i]; a = Hp[i, t]; b = Ht[i, t]
            if isfinite(w) && w > 0 && isfinite(a) && isfinite(b)
                sp += a * w; st += b * w; any_ = true
            end
        end
        any_ && (Vp[t] = sp; Vt[t] = st)
    end
    fvb = W.field_volume_bias(Hp[rivcells, :], Ht[rivcells, :], wl[rivcells])
    dv  = Vp .- Vt
    m   = findall(isfinite, dv)
    vmean   = mean(Vt[m])
    nse_v   = 1 - sum((Vp[m] .- Vt[m]).^2) / sum((Vt[m] .- mean(Vt[m])).^2)
    corr_v  = cor(Vp[m], Vt[m])
    drift_total_pct = 100 * fvb.volume_drift * (length(m) - 1) / vmean   # drift over whole rollout, % of mean V

    times = _times(run_dir, split); length(times) == T || (times = times[1:T])
    x = 1:T
    SCALE = 1e9  # express volume in 10⁹ m³ (= km³)

    fig = Figure(size = (1250, 560))
    thin = max(1, T ÷ 8)
    xtk = (x[1:thin:end], [Dates.format(times[t], "yyyy-mm") for t in x[1:thin:end]])

    # Panel A: total present water, pred vs truth
    axA = Axis(fig[1, 1]; xlabel = "date", ylabel = "total river water storage  [10⁹ m³]",
               title = @sprintf("total present water vs ground truth  (NSE=%.3f, r=%.3f, bias=%.2f%%)",
                                nse_v, corr_v, fvb.volume_pbias),
               xticks = xtk, xticklabelrotation = π/5)
    lines!(axA, x, Vt ./ SCALE; color = :black, linewidth = 1.8, label = "wflow truth")
    lines!(axA, x, Vp ./ SCALE; color = :crimson, linewidth = 1.2, label = "GNN prediction")
    axislegend(axA; position = :rt)

    # Panel B: mass-balance closure — stored-water error ΔV with drift
    axB = Axis(fig[1, 2]; xlabel = "date", ylabel = "water-storage error  V_pred − V_true  [10⁹ m³]",
               title = @sprintf("mass-balance closure  (drift=%.3g m³/step → %.2f%% of V over rollout)",
                                fvb.volume_drift, drift_total_pct),
               xticks = xtk, xticklabelrotation = π/5)
    lines!(axB, x, dv ./ SCALE; color = :steelblue, linewidth = 1.0, label = "ΔV(t)")
    hlines!(axB, [0.0]; color = :black, linestyle = :dash)
    # least-squares drift line through ΔV
    xm = mean(m); b1 = fvb.volume_drift; b0 = mean(dv[m]) - b1 * xm
    lines!(axB, m, (b0 .+ b1 .* m) ./ SCALE; color = :red, linewidth = 2.5,
           label = @sprintf("drift %.3g m³/step", b1))
    # mean-bias band
    mb = mean(dv[m]) / SCALE
    hlines!(axB, [mb]; color = :orange, linestyle = :dot, label = @sprintf("mean %.2f%%", fvb.volume_pbias))
    axislegend(axB; position = :rb)

    Label(fig[0, :], "water mass balance over the free rollout — $(basename(run_dir)) ($(split))";
          fontsize = 15, font = :bold)

    foreach(mkpath, (dirs.metrics, dirs.plots))
    png = joinpath(dirs.plots, "$(split)_mass_balance.png"); save(png, fig)

    # Slide version of panel A on its own: large fonts, short labels, year-only ticks.
    figS = Figure(size = (1000, 800), fontsize = slide_fs)
    yrs  = [Date(y, 1, 1) for y in year(Date(times[1])):year(Date(times[end])) + 1
            if Date(times[1]) <= Date(y, 1, 1) <= Date(times[end])]
    xyr  = [findfirst(t -> Date(t) >= d, times) for d in yrs]
    _r = cor(Vp[m], Vt[m]); _a = std(Vp[m]) / std(Vt[m]); _b = mean(Vp[m]) / mean(Vt[m])
    kge_v = 1 - sqrt((_r - 1)^2 + (_a - 1)^2 + (_b - 1)^2)
    axS  = Axis(figS[1, 1]; ylabel = "river water storage [10⁹ m³]",
                title = @sprintf("KGE %.2f,  bias %.1f%%", kge_v, fvb.volume_pbias),
                xticks = (xyr, string.(year.(yrs))))
    lines!(axS, x, Vt ./ SCALE; color = :black, linewidth = 3, label = "wflow")
    lines!(axS, x, Vp ./ SCALE; color = :crimson, linewidth = 3, label = "GNN")
    xlims!(axS, 1, T)
    axislegend(axS; position = :lt, labelsize = slide_fs)
    pngS = joinpath(dirs.plots, "$(split)_mass_balance_storage.png"); save(pngS, figS)

    csv = joinpath(dirs.metrics, "$(split)_mass_balance.csv")
    open(csv, "w") do io
        @printf(io, "# V_true_mean=%.6g m3  V_pred_mean=%.6g m3  volume_pbias=%.4f %%  volume_drift=%.6g m3/step  NSE_V=%.5f  corr_V=%.5f\n",
                vmean, mean(Vp[m]), fvb.volume_pbias, fvb.volume_drift, nse_v, corr_v)
        println(io, "step,date,V_pred_m3,V_true_m3,dV_m3")
        for t in 1:T
            @printf(io, "%d,%s,%.6g,%.6g,%.6g\n", t, Dates.format(times[t], "yyyy-mm-dd"), Vp[t], Vt[t], dv[t])
        end
    end

    println("\n=== mass balance ($(split)) : $run_dir ===")
    @printf("river cells=%d  steps=%d\n", length(rivcells), T)
    @printf("total water: V_true mean=%.4g m³  V_pred mean=%.4g m³\n", vmean, mean(Vp[m]))
    @printf("tracking: NSE(V)=%.4f  corr=%.4f  volume_pbias=%.3f%%\n", nse_v, corr_v, fvb.volume_pbias)
    @printf("closure: drift=%.4g m³/step  → %.3f%% of mean V over the %d-step rollout (bounded, %s)\n",
            fvb.volume_drift, drift_total_pct, T, abs(drift_total_pct) < 2 ? "non-drifting" : "DRIFTING")
    println("wrote:\n  ", png, "\n  ", csv)
    return (; png, csv, Vp, Vt, dv, fvb, nse_v, corr_v, vmean, drift_total_pct, times)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
