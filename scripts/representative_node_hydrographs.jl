# Representative-node q/h hydrographs, one actual node per upstream-area bin.
#
# Companion to `scripts/subcatch_error_size_distribution.jl`, which bins every retained
# subcatchment into `nbins` log-spaced CUMULATIVE-UPSTREAM-AREA bins. That script shows the
# POPULATION behaviour per bin (local-share boxplots). This one makes the behaviour concrete:
# for each area bin it picks ONE real graph node that sits typically within the bin — NOT a
# bin average — and draws its predicted-vs-true discharge (q) and water-level (h) time series
# for BOTH the validation and test periods.
#
# "Typical" node selection (reproducible, split-independent for the size axis):
#   * candidate set = retained subcatchment outlets whose cumulative area falls in the bin;
#   * among them, pick the node that minimises the combined, bin-normalised distance to
#       (geometric bin centre in log-area)  AND  (the bin's MEDIAN validation per-cell KGE),
#     i.e. a node that is central in SIZE and a typical PERFORMER for that size — not an
#     outlier. The same node (a static drainage position) is then shown for val and test.
#
# Writes, per area bin b (1 = smallest headwaters ... nbins = largest rivers):
#   plots/representative_node_bin<b>_<cum>km2.png   2x2: q(val) q(test) / h(val) h(test)
#   plots/representative_node_outlet_<cum>km2.png   same, for the most downstream point
#                                                   (the domain outlet = max cumulative-area node)
#   metrics/representative_nodes.csv                one row per bin + one "outlet" row
#
# Usage:
#   julia --project=. scripts/representative_node_hydrographs.jl <run_dir>
#         [--val SPLIT] [--test SPLIT] [--min-area KM2] [--nbins N] [--staticmaps PATH]
#     <run_dir>   run folder with output/<split>_pred.nc / _true.nc and model/*.toml
#     --val       validation split name (default "val")
#     --test      test split name       (default "test")
#     --min-area  min incremental area of a retained subcatchment (default 100; matches the
#                 size-distribution plots so the bins line up one-to-one)
#     --nbins     number of log-spaced cumulative-area bins (default 6, matches that script)
#     --staticmaps explicit staticmaps.nc (default: resolved from the run's data settings)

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

const QVAR = "river_q"
const HVAR = "river_h"

# KGE over the common finite support of a predicted/true series (returns NaN if degenerate).
function _kge(p, t)
    m = isfinite.(p) .& isfinite.(t)
    count(m) >= 2 || return NaN
    W.kge_metrics(collect(p[m]), collect(t[m])).kge
end

# RMSE over the common finite support of a predicted/true series (physical units).
function _rmse(p, t)
    m = isfinite.(p) .& isfinite.(t)
    count(m) >= 1 || return NaN
    sqrt(mean(abs2, @view(p[m]) .- @view(t[m])))
end

# log-spaced cumulative-area bin edges over [lo, hi] (same convention as subcatch_size).
function _logedges(lo, hi, nbins)
    lo = max(lo, eps()); hi = max(hi, lo * (1 + 1e-6))
    e = 10 .^ range(log10(lo), log10(hi); length = nbins + 1)
    e[1] *= (1 - 1e-9); e[end] *= (1 + 1e-9)
    e
end

# load the (n_cells, T) pred/true grids for one variable of one split, plus the time axis.
function _series(run_dir, split, var)
    dirs = W._run_dirs(run_dir)
    out  = isfile(joinpath(dirs.output, "$(split)_pred.nc")) ? dirs.output : run_dir
    pp = joinpath(out, "$(split)_pred.nc"); tp = joinpath(out, "$(split)_true.nc")
    pg = W.load_regrid_nc(pp, [var])[var]; tg = W.load_regrid_nc(tp, [var])[var]
    nr, nc, T = size(pg)
    times = W.load_regrid_times(pp)
    (; P = reshape(pg, nr * nc, T), Q = reshape(tg, nr * nc, T), times)
end

function main(argv)
    pos = String[]; valsplit = "val"; testsplit = "test"
    min_area = 100.0; nbins = 6; staticmaps = nothing
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--val";            valsplit = argv[i+1]; i += 2
        elseif a == "--test";       testsplit = argv[i+1]; i += 2
        elseif a == "--min-area";   min_area = parse(Float64, argv[i+1]); i += 2
        elseif a == "--nbins";      nbins = parse(Int, argv[i+1]); i += 2
        elseif a == "--staticmaps"; staticmaps = argv[i+1]; i += 2
        else push!(pos, a); i += 1 end
    end
    length(pos) >= 1 || error("usage: julia --project=. scripts/representative_node_hydrographs.jl <run_dir> [--val S] [--test S] [--min-area KM2] [--nbins N] [--staticmaps PATH]")
    run_dir = abspath(pos[1])
    dirs = W._run_dirs(run_dir); foreach(mkpath, (dirs.plots, dirs.metrics))

    # --- attribution on val gives the subcatchment tessellation + per-node cum area + outlet cell.
    g = _attribution_with_grids(run_dir; split = valsplit, min_area_km2 = min_area,
                                staticmaps_file = staticmaps, qvar = QVAR)
    res = g.res
    sel = findall(r -> r.retained, res.rows)
    rows = [res.rows[k] for k in sel]
    cum  = [r.cum_area_km2 for r in rows]
    cell = [r.outlet_cell  for r in rows]

    # q/h series for both splits (cells indexed by outlet_cell, the reshaped linear index).
    qv = _series(run_dir, valsplit, QVAR); hv = _series(run_dir, valsplit, HVAR)
    qt = _series(run_dir, testsplit, QVAR); ht = _series(run_dir, testsplit, HVAR)

    # per-node validation KGE at its outlet cell (typicality of performance).
    node_kge = [_kge(view(qv.P, cell[k], :), view(qv.Q, cell[k], :)) for k in eachindex(cell)]

    edges = _logedges(minimum(cum), maximum(cum), nbins)

    csv = joinpath(dirs.metrics, "representative_nodes.csv")
    io_csv = open(csv, "w")
    println(io_csv, "bin,area_lo_km2,area_hi_km2,outlet_cell,cum_area_km2,n_inlets,node_class,",
                    "val_kge,test_kge,val_mean_true_q,test_mean_true_q")

    _klass(ni) = ni == 0 ? "headwater" : (ni == 1 ? "passthrough" : "junction")

    # Build one hydrograph figure per split for node cell `oc`: 2 rows (q, h), 1 column.
    # Returns (fig_val, fig_test, val q-KGE, test q-KGE).
    function _node_fig(oc, prefix)
        function _split_fig(q, h, splitname)
            fig = Figure(size = (850, 960), fontsize = 34)
            kq = _kge(view(q.P, oc, :), view(q.Q, oc, :)); kh = _kge(view(h.P, oc, :), view(h.Q, oc, :))
            rq = _rmse(view(q.P, oc, :), view(q.Q, oc, :)); rh = _rmse(view(h.P, oc, :), view(h.Q, oc, :))
            mq = mean(filter(isfinite, view(q.Q, oc, :)))
            function _panel(row, ser, ylabel, title; xlabel = "")
                ax = Axis(fig[row, 1]; xlabel, ylabel, title)
                lines!(ax, Date.(ser.times), Float64.(view(ser.Q, oc, :)); color = :black, linewidth = 3, label = "wflow truth")
                lines!(ax, Date.(ser.times), Float64.(view(ser.P, oc, :)); color = :crimson, linewidth = 3, label = "GNN pred")
                axislegend(ax; position = :lt, labelsize = 34)
                ax
            end
            a1 = _panel(1, q, "river_q  [m³/s]", @sprintf("q   (KGE %.3f, RMSE %.2f m³/s)", kq, rq))
            _panel(2, h, "river_h  [m]", @sprintf("h   (KGE %.3f, RMSE %.3f m)", kh, rh); xlabel = "date")
            hidexdecorations!(a1; grid = false, ticks = false, ticklabels = false)
            Label(fig[0, :], @sprintf("%s\n%s,  mean q %.1f m³/s", prefix, splitname, mq);
                  fontsize = 34, font = :bold, padding = (0, 0, 6, 0), tellwidth = false)
            return fig, kq
        end
        fv, vq = _split_fig(qv, hv, "validation")
        ft, tq = _split_fig(qt, ht, "test")
        return fv, ft, vq, tq
    end

    written = String[]
    for b in 1:nbins
        lo, hi = edges[b], edges[b+1]
        cand = findall(k -> lo <= cum[k] < hi, eachindex(cum))
        isempty(cand) && continue
        geoc = sqrt(lo * hi)
        binmed = (f = filter(isfinite, node_kge[cand]); isempty(f) ? NaN : median(f))
        # bin-normalised combined distance to (log geo-centre, bin-median KGE).
        la = log10.(cum[cand]); sla = std(la); sla = sla > 0 ? sla : 1.0
        nn = node_kge[cand]; snn = std(filter(isfinite, nn)); snn = (isfinite(snn) && snn > 0) ? snn : 1.0
        score = [abs(la[j] - log10(geoc)) / sla +
                 (isfinite(nn[j]) && isfinite(binmed) ? abs(nn[j] - binmed) / snn : 10.0)
                 for j in eachindex(cand)]
        pick = cand[argmin(score)]
        oc = cell[pick]

        vmq = mean(filter(isfinite, view(qv.Q, oc, :)))
        tmq = mean(filter(isfinite, view(qt.Q, oc, :)))
        klass = _klass(rows[pick].n_inlets)

        fv, ft, vnse, tnse = _node_fig(oc,
            @sprintf("area bin %d/%d  —  %.0f km²,  %s", b, nbins, cum[pick], klass))
        @printf(io_csv, "%d,%.6g,%.6g,%d,%.6g,%d,%s,%.4f,%.4f,%.6g,%.6g\n",
                b, lo, hi, oc, cum[pick], rows[pick].n_inlets, klass, vnse, tnse, vmq, tmq)

        stem = @sprintf("representative_node_bin%d_%.0fkm2", b, cum[pick])
        for (f, sfx) in ((fv, "val"), (ft, "test"))
            png = joinpath(dirs.plots, "$(stem)_$(sfx).png"); save(png, f); push!(written, png)
        end
    end

    # --- most downstream point: the domain outlet (maximum cumulative-area retained node) ---
    kout = argmax(k -> cum[k], eachindex(cum))
    oco  = cell[kout]
    vmqo = mean(filter(isfinite, view(qv.Q, oco, :)))
    tmqo = mean(filter(isfinite, view(qt.Q, oco, :)))
    klasso = _klass(rows[kout].n_inlets)
    fvo, fto, vnseo, tnseo = _node_fig(oco, @sprintf("basin outlet  —  %.0f km²", cum[kout]))
    @printf(io_csv, "outlet,%.6g,%.6g,%d,%.6g,%d,%s,%.4f,%.4f,%.6g,%.6g\n",
            cum[kout], cum[kout], oco, cum[kout], rows[kout].n_inlets, klasso, vnseo, tnseo, vmqo, tmqo)
    stemo = @sprintf("representative_node_outlet_%.0fkm2", cum[kout])
    for (f, sfx) in ((fvo, "val"), (fto, "test"))
        png = joinpath(dirs.plots, "$(stemo)_$(sfx).png"); save(png, f); push!(written, png)
    end
    close(io_csv)

    println("\n=== representative-node hydrographs ($(valsplit) vs $(testsplit), route = $(res.route)) : $run_dir ===")
    @printf("retained subcatchments=%d  cum-area range %.0f → %.0f km²  in %d log bins\n",
            length(rows), minimum(cum), maximum(cum), nbins)
    println("wrote:")
    for p in written; println("  ", p); end
    println("  ", csv)
    return (; written, csv, edges)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
