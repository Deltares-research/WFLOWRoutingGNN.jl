# Normalized main-stem error-propagation plots for a trained WflowRoutingGNN run.
#
# Companion to `scripts/subcatch_error_attribution.jl`. The standard `*_mainstem.png`
# shows ABSOLUTE advected vs locally-injected RMS discharge error [m³/s] along the main
# stem, so the bars grow downstream simply because the river (and its error) gets bigger.
# To separate "where error actually enters / compounds" from "where the river is just
# large", this script re-draws the same main-stem decomposition under two normalizations:
#
#   (A) <split>_subcatch_mainstem_pcterror.png  — PERCENTAGE error.
#       Each RMS error component divided by the mean TRUE discharge at that outlet,
#       rms(·) / mean(Q_true(o)) × 100 %. Removes the raw-magnitude growth so you see the
#       error as a fraction of the local flow — i.e. does the model get RELATIVELY better
#       or worse as flow accumulates downstream?
#
#   (B) <split>_subcatch_mainstem_specific.png  — SPECIFIC-DISCHARGE error.
#       Each RMS error component divided by the cumulative upstream drainage area at that
#       outlet, rms(·) / cum_area_km2 [m³/s/km²]. Puts every point on a per-unit-area
#       basis so you see whether specific error concentrates in headwaters or dilutes as
#       catchment area accumulates downstream.
#
# Both reuse the exact Route-B (network-derived) subcatchment tessellation and the
# advected/local/total error decomposition of `subcatch_error_attribution` — only the
# y-axis normalization differs, so they line up one-to-one with the standard plot.
# Post-hoc: works on the gridded prediction/truth NetCDFs of an existing run, no model or
# retraining needed.
#
# Writes to the run directory:
#   plots/<split>_subcatch_mainstem_pcterror.png
#   plots/<split>_subcatch_mainstem_specific.png
#   metrics/<split>_subcatch_mainstem_normalized.csv   (per main-stem outlet, both norms)
#
# Usage:
#   julia --project=. scripts/subcatch_mainstem_normalized.jl <run_dir> [split]
#         [--min-area KM2] [--staticmaps PATH] [--qvar river_q]
#     <run_dir>      run folder with output/<split>_pred.nc, output/<split>_true.nc, model/*.toml
#     [split]        "val" (default) or "train"
#     --min-area KM2 minimum area of a retained subcatchment / Route B branch threshold (default 100)
#     --staticmaps   explicit staticmaps.nc (default: resolved from the run's data settings)
#     --qvar VAR     discharge variable (default river_q)

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using Statistics
using Printf

# Load the (nrows, ncols, T) pred/true discharge grids and run the subcatchment error
# decomposition, the same way `subcatch_error_attribution_run` does, but keep the grids
# so we can recover the mean true signal at each outlet. Returns (; res, P, Q).
function _attribution_with_grids(run_dir::AbstractString; split, min_area_km2, staticmaps_file, qvar)
    run_dir = abspath(run_dir)
    dirs = W._run_dirs(run_dir)
    model_dir  = isfile(joinpath(dirs.model, "data_settings.toml")) ? dirs.model : run_dir
    output_dir = isfile(joinpath(dirs.output, "$(split)_pred.nc")) ? dirs.output : run_dir
    ds = W.load_data_settings(joinpath(model_dir, "data_settings.toml"))
    schema = W.load_schema(ds.wflow_schema)
    sm = staticmaps_file === nothing ? W.resolve_staticmaps(ds.wflow_model_path, run_dir) : String(staticmaps_file)
    pred_path = joinpath(output_dir, "$(split)_pred.nc")
    true_path = joinpath(output_dir, "$(split)_true.nc")
    isfile(pred_path) || error("missing $pred_path")
    isfile(true_path) || error("missing $true_path")
    @info "Loading $qvar ($split) from $run_dir"
    pg = W.load_regrid_nc(pred_path, [qvar])[qvar]
    tg = W.load_regrid_nc(true_path, [qvar])[qvar]
    # rank = false: we only need the tree + error decomposition, not the attribute ranking.
    res = W.subcatch_error_attribution(sm, schema, pg, tg; min_area_km2, rank = false)
    nrows, ncols, T = size(pg)
    P = reshape(pg, nrows * ncols, T)
    Q = reshape(tg, nrows * ncols, T)
    return (; res, P, Q)
end

# Mean of the finite TRUE discharge at outlet cell `o` (the signal magnitude at that point).
function _mean_true_signal(Q, o)
    q = @view Q[o, :]
    m = mean(filter(isfinite, q))
    return isfinite(m) ? m : NaN
end

function _grouped_mainstem_plot(path, ms, rows, adv, loc, tot, ylabel, title)
    isempty(ms) && return nothing
    fig = Figure(size = (1000, 480))
    ax = Axis(fig[1, 1]; xlabel = "outlets along main stem (upstream → downstream)",
              ylabel, title,
              xticks = (1:length(ms), [string(round(Int, rows[k].cum_area_km2)) * " km²" for k in ms]),
              xticklabelrotation = π / 4)
    x = 1:length(ms)
    barplot!(ax, x .- 0.2, adv; width = 0.4, color = :steelblue, label = "advected  rms(Σ ΔQ inlets)")
    barplot!(ax, x .+ 0.2, loc; width = 0.4, color = :tomato,     label = "local  rms(e_local)")
    lines!(ax, x, tot; color = :black, label = "outlet  rms(ΔQ)")
    scatter!(ax, x, tot; color = :black, markersize = 6)
    axislegend(ax; position = :rt)
    save(path, fig)
    return path
end

function main(argv)
    pos = String[]
    min_area = 100.0
    staticmaps = nothing
    qvar = "river_q"
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--min-area"
            min_area = parse(Float64, argv[i+1]); i += 2
        elseif a == "--staticmaps"
            staticmaps = argv[i+1]; i += 2
        elseif a == "--qvar"
            qvar = argv[i+1]; i += 2
        else
            push!(pos, a); i += 1
        end
    end
    length(pos) >= 1 || error("usage: julia --project=. scripts/subcatch_mainstem_normalized.jl <run_dir> [split] [--min-area KM2] [--staticmaps PATH] [--qvar VAR]")
    run_dir = abspath(pos[1])
    split   = length(pos) >= 2 ? pos[2] : "val"

    g = _attribution_with_grids(run_dir; split, min_area_km2 = min_area,
                                staticmaps_file = staticmaps, qvar)
    res, Q = g.res, g.Q
    rows, tree = res.rows, res.tree
    ms = W.mainstem(tree)
    isempty(ms) && error("empty main stem (no retained outlets?)")

    # Per-main-stem-outlet signal and normalized error components.
    o      = [tree.outlets[k] for k in ms]
    qbar   = [_mean_true_signal(Q, oc) for oc in o]          # mean Q_true(o)   [m³/s]
    area   = [rows[k].cum_area_km2 for k in ms]              # upstream area    [km²]
    adv    = [rows[k].rms_adv   for k in ms]
    loc    = [rows[k].rms_local for k in ms]
    tot    = [rows[k].rms_total for k in ms]

    # (A) percentage error: rms(·) / mean(Q_true(o)) × 100 %
    pct_adv = 100 .* adv ./ qbar
    pct_loc = 100 .* loc ./ qbar
    pct_tot = 100 .* tot ./ qbar
    # (B) specific-discharge error: rms(·) / cum_area_km2  [m³/s/km²]
    sp_adv = adv ./ area
    sp_loc = loc ./ area
    sp_tot = tot ./ area

    dirs = W._run_dirs(run_dir)
    foreach(mkpath, (dirs.metrics, dirs.plots))

    pA = _grouped_mainstem_plot(joinpath(dirs.plots, "$(split)_subcatch_mainstem_pcterror.png"),
        ms, rows, pct_adv, pct_loc, pct_tot,
        "RMS error / mean Q_true(o)   [%]",
        "percentage error along the main stem (error relative to local flow)")
    pB = _grouped_mainstem_plot(joinpath(dirs.plots, "$(split)_subcatch_mainstem_specific.png"),
        ms, rows, sp_adv, sp_loc, sp_tot,
        "RMS error / upstream area   [m³/s/km²]",
        "specific-discharge error along the main stem (error per unit drainage area)")

    csv = joinpath(dirs.metrics, "$(split)_subcatch_mainstem_normalized.csv")
    open(csv, "w") do io
        println(io, "stem_order,outlet_cell,cum_area_km2,mean_q_true,",
                    "rms_adv,rms_local,rms_total,",
                    "pct_adv,pct_local,pct_total,spec_adv,spec_local,spec_total")
        for (j, k) in enumerate(ms)
            @printf(io, "%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n",
                    j, o[j], area[j], qbar[j], adv[j], loc[j], tot[j],
                    pct_adv[j], pct_loc[j], pct_tot[j], sp_adv[j], sp_loc[j], sp_tot[j])
        end
    end

    println("\n=== normalized main-stem error propagation ($(split), route = $(res.route)) : $run_dir ===")
    @printf("main-stem outlets=%d  (upstream area %.0f → %.0f km²)\n",
            length(ms), first(area), last(area))
    println("wrote:")
    for p in (pA, pB, csv)
        p === nothing || println("  ", p)
    end
    return (; pA, pB, csv)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
