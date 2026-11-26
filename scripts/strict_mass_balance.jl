# Strict mass-balance check: storage change vs fluxes, for the GNN prediction and for wflow truth.
#
# The river network (no reservoirs / lakes / floodplain in this wflow run) has three budget terms:
# channel storage S = h·w·l, lateral inflow I (wflow `river_inwater`, m³/s) and discharge Q (m³/s).
# Over one step dt:
#
#   cell i :  r_i(t) = [S_i(t) − S_i(t−1)]/dt − ( I_i(t) + Σ_{j→i} Q_j(t) − Q_i(t) )
#   basin  :  R(t)   = [ΣS(t) − ΣS(t−1)]/dt − ( ΣI(t) − Q_outlet(t) )      (= Σ_i r_i)
#
# with fluxes taken at the END of the step (implicit), which is the convention the GNN
# (muskingum_continuity) enforces. The same check on wflow truth shows how well daily-sampled output
# closes at all (wflow integrates on 15-min sub-steps); a trapezoid variant (fluxes averaged over
# t−1 and t) is reported for truth as well.
#
# Inputs: <split>_pred.nc / <split>_true.nc (river_q, river_h), staticmaps (river width/length),
# the run's prep bundle (node ↔ cell map, downstream edges) and the wflow output.nc (river_inwater).
#
# Writes:
#   plots/<split>_strict_mass_balance.png
#   metrics/<split>_strict_mass_balance.csv   per step: basin terms + residuals
#
# Usage:
#   julia --project=. scripts/strict_mass_balance.jl <run_dir> [split]
#         [--staticmaps PATH] [--wflow-output PATH] [--fontsize F]

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using NCDatasets
using Statistics
using Dates
using Printf

function _wl(staticmaps_file)
    NCDataset(staticmaps_file, "r") do ds
        wv = haskey(ds, "wflow_riverwidth")  ? "wflow_riverwidth"  : "river_width"
        lv = haskey(ds, "wflow_riverlength") ? "wflow_riverlength" : "river_length"
        Float64.(coalesce.(ds[wv][:, :], NaN)) .* Float64.(coalesce.(ds[lv][:, :], NaN))
    end
end

# Node-major (n × T) series from a regridded (nr, nc, T) array.
_nodes(A, lin) = Float64.(A[lin, :])

function main(argv)
    pos = String[]; staticmaps = nothing; wflow_out = nothing; fs = 20
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--staticmaps";       staticmaps = argv[i+1]; i += 2
        elseif a == "--wflow-output"; wflow_out = argv[i+1]; i += 2
        elseif a == "--fontsize";     fs = parse(Int, argv[i+1]); i += 2
        else push!(pos, a); i += 1 end
    end
    length(pos) >= 1 || error("usage: julia --project=. scripts/strict_mass_balance.jl <run_dir> [split] [--staticmaps PATH] [--wflow-output PATH]")
    run_dir = abspath(pos[1]); split = length(pos) >= 2 ? pos[2] : "test"

    dirs = W._run_dirs(run_dir)
    mdir = isfile(joinpath(dirs.model, "data_settings.toml")) ? dirs.model : run_dir
    ds   = W.load_data_settings(joinpath(mdir, "data_settings.toml"))
    sm   = staticmaps === nothing ? W.resolve_staticmaps(ds.wflow_model_path, run_dir) : String(staticmaps)
    wo   = wflow_out === nothing ? joinpath(dirname(sm), ds.output_run_dir, "output.nc") : String(wflow_out)
    prep = W.load_prep(run_dir)
    dt   = Float64(prep.dt)

    out = isfile(joinpath(dirs.output, "$(split)_pred.nc")) ? dirs.output : run_dir
    pn, tn = joinpath(out, "$(split)_pred.nc"), joinpath(out, "$(split)_true.nc")
    qp3 = W.load_regrid_nc(pn, ["river_q"])["river_q"]; hp3 = W.load_regrid_nc(pn, ["river_h"])["river_h"]
    qt3 = W.load_regrid_nc(tn, ["river_q"])["river_q"]; ht3 = W.load_regrid_nc(tn, ["river_h"])["river_h"]
    times = Date.(W.load_regrid_times(pn))
    nr, nc, T = size(qp3)
    length(times) >= T || error("time axis shorter than data")
    times = times[1:T]

    # node ↔ cell
    n   = prep.n_nodes
    lin = [LinearIndices((nr, nc))[prep.grid.rows[k], prep.grid.cols[k]] for k in 1:n]
    wl  = vec(_wl(sm))[lin]
    all(isfinite.(wl) .& (wl .> 0)) || @warn "some nodes lack river width/length" count(.!(isfinite.(wl) .& (wl .> 0)))

    Qp = _nodes(reshape(qp3, nr * nc, T), lin); Hp = _nodes(reshape(hp3, nr * nc, T), lin)
    Qt = _nodes(reshape(qt3, nr * nc, T), lin); Ht = _nodes(reshape(ht3, nr * nc, T), lin)
    qp3 = hp3 = qt3 = ht3 = nothing; GC.gc()

    # lateral inflow from the wflow output, matched to the split dates
    I = Matrix{Float64}(undef, n, T)
    hcheck = 0.0
    NCDataset(wo, "r") do d
        wt = Date.(d["time"][:])
        idx = Dict(t => k for (k, t) in enumerate(wt))
        all(haskey(idx, t) for t in times) || error("split dates not all present in $wo")
        k1, k2 = idx[times[1]], idx[times[end]]
        k2 - k1 + 1 == T || error("split dates are not contiguous in $wo")
        size(d["river_inwater"])[1:2] == (nr, nc) || error("wflow output grid differs from prediction grid")
        # orient the wflow output like the staticmaps / prediction grid (latitude order may differ)
        flip = NCDataset(sm, "r") do s
            la = haskey(s, "lat") ? s["lat"][:] : s["latitude"][:]
            (la[1] < la[end]) != (d["lat"][1] < d["lat"][end])
        end
        _or(A) = flip ? reverse(A; dims = 2) : A
        iw = _or(d["river_inwater"].var[:, :, k1:k2])
        I .= Float64.(reshape(iw, nr * nc, T)[lin, :])
        # grid/time alignment check: wflow river_h vs the split's truth h on 3 dates
        for kk in (1, T ÷ 2, T)
            hw = Float64.(vec(_or(d["river_h"].var[:, :, k1 + kk - 1]))[lin])
            hcheck = max(hcheck, maximum(abs.(hw .- Ht[:, kk])))
        end
    end
    any(!isfinite, I) && @warn "non-finite lateral inflow values" count(!isfinite, I)

    # downstream network
    src, tgt = prep.edge_src, prep.edge_tgt
    outlet = only(setdiff(1:n, src))
    up_sum(Q) = (U = zeros(size(Q)); for e in eachindex(src); @views U[tgt[e], :] .+= Q[src[e], :]; end; U)

    S_p = Hp .* wl; S_t = Ht .* wl
    Up_p = up_sum(Qp); Up_t = up_sum(Qt)

    # residuals for steps 2..T  [m³/s]
    loc(S, Q, U, I) = (S[:, 2:end] .- S[:, 1:end-1]) ./ dt .- (I[:, 2:end] .+ U[:, 2:end] .- Q[:, 2:end])
    loc_trap(S, Q, U, I) = (S[:, 2:end] .- S[:, 1:end-1]) ./ dt .-
                           0.5 .* ((I[:, 2:end] .+ U[:, 2:end] .- Q[:, 2:end]) .+ (I[:, 1:end-1] .+ U[:, 1:end-1] .- Q[:, 1:end-1]))
    r_p  = loc(S_p, Qp, Up_p, I)
    r_t  = loc(S_t, Qt, Up_t, I)
    r_tt = loc_trap(S_t, Qt, Up_t, I)

    # The rollout has no forcing beyond the split, so its final step reuses the current inflow
    # (src/rollout.jl: forcing[min(t+1, T_max)]). That step is reported but excluded.
    last_R = (pred = sum(r_p[:, end]), dI = sum(I[:, end]) - sum(I[:, end-1]))
    keep = 1:size(r_p, 2) - 1
    r_p, r_t, r_tt = r_p[:, keep], r_t[:, keep], r_tt[:, keep]
    T = T - 1; times = times[1:T]

    Rb_p, Rb_t, Rb_tt = vec(sum(r_p; dims = 1)), vec(sum(r_t; dims = 1)), vec(sum(r_tt; dims = 1))
    Itot = vec(sum(I[:, 1:T]; dims = 1))[2:end]
    Imean = mean(Itot)

    # per-cell size: residual relative to the cell's mean throughflow (I + upstream inflow)
    thru = vec(mean(I[:, 1:T] .+ Up_t[:, 1:T]; dims = 2))
    relcell(r) = (v = vec(mean(abs.(r); dims = 2)) ./ max.(thru, 1e-6); v)
    rc_p, rc_t, rc_tt = relcell(r_p), relcell(r_t), relcell(r_tt)

    vol_in  = sum(Itot) * dt
    cum(R)  = cumsum(R) .* dt
    pct(x)  = 100 * x

    stats(name, Rb, rc) = @printf("%-28s basin |R| mean %.3g m³/s (%.3f%% of mean inflow), cumulative %+.3f%% of inflow volume | per-cell mean|r|/throughflow median %.3g%%, p95 %.3g%%\n",
                                  name, mean(abs.(Rb)), pct(mean(abs.(Rb)) / Imean), pct(sum(Rb) * dt / vol_in),
                                  pct(median(rc)), pct(quantile(rc, 0.95)))

    println("\n=== strict mass balance ($(split)) : $run_dir ===")
    @printf("nodes=%d  steps=%d (%s – %s)  dt=%g s  outlet node=%d  mean total inflow=%.1f m³/s\n",
            n, T, times[1], times[end], dt, outlet, Imean)
    @printf("alignment check: max |h_wflow − h_truth| on 3 dates = %.3g m\n", hcheck)
    @printf("excluded final step %s: GNN basin residual %.1f m³/s vs change in total inflow %.1f m³/s (rollout reuses the previous inflow)\n",
            times[end] + Day(1), last_R.pred, -last_R.dI)
    stats("GNN (end-of-step fluxes)", Rb_p, rc_p)
    stats("wflow (end-of-step fluxes)", Rb_t, rc_t)
    stats("wflow (averaged fluxes)", Rb_tt, rc_tt)

    # ---------- figure ----------
    x = Dates.value.(times[2:end])
    ys = [Date(y, 1, 1) for y in year(times[1]):year(times[end]) + 1 if times[2] <= Date(y, 1, 1) <= times[end]]
    xt = (Dates.value.(ys), string.(year.(ys)))
    fig = Figure(size = (1600, 900), fontsize = fs)
    ax1 = Axis(fig[1, 1]; ylabel = "basin residual [% of mean inflow]", xticks = xt,
               title = "daily budget residual  ΔS/dt − (ΣI − Q_outlet)")
    lines!(ax1, x, pct.(Rb_t ./ Imean);  color = (:gray40, 0.8), linewidth = 1.5, label = "wflow, end-of-step fluxes")
    lines!(ax1, x, pct.(Rb_tt ./ Imean); color = (:black, 0.8),  linewidth = 1.5, label = "wflow, averaged fluxes")
    lines!(ax1, x, pct.(Rb_p ./ Imean);  color = :crimson,       linewidth = 2.0, label = "GNN, end-of-step fluxes")
    hlines!(ax1, [0.0]; color = :black, linestyle = :dash)
    axislegend(ax1; position = :rt)
    ax2 = Axis(fig[2, 1]; ylabel = "cumulative residual [% of total inflow]", xticks = xt,
               title = "accumulated imbalance (water created > 0, lost < 0)")
    lines!(ax2, x, pct.(cum(Rb_t) ./ vol_in);  color = (:gray40, 0.8), linewidth = 2)
    lines!(ax2, x, pct.(cum(Rb_tt) ./ vol_in); color = (:black, 0.8),  linewidth = 2)
    lines!(ax2, x, pct.(cum(Rb_p) ./ vol_in);  color = :crimson,       linewidth = 2.5)
    hlines!(ax2, [0.0]; color = :black, linestyle = :dash)
    linkxaxes!(ax1, ax2)

    foreach(mkpath, (dirs.plots, dirs.metrics))
    png = joinpath(dirs.plots, "$(split)_strict_mass_balance.png"); save(png, fig)
    csv = joinpath(dirs.metrics, "$(split)_strict_mass_balance.csv")
    open(csv, "w") do io
        println(io, "date,inflow_total_m3s,q_outlet_true_m3s,q_outlet_pred_m3s,R_pred_m3s,R_true_endstep_m3s,R_true_avg_m3s")
        for k in 1:T-1
            @printf(io, "%s,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n", times[k+1], Itot[k], Qt[outlet, k+1], Qp[outlet, k+1],
                    Rb_p[k], Rb_t[k], Rb_tt[k])
        end
    end
    println("wrote:\n  ", png, "\n  ", csv)
    return (; png, csv, Rb_p, Rb_t, Rb_tt, rc_p, rc_t, rc_tt, Imean)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
