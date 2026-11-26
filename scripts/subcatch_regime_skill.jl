# Per-regime discharge / water-level skill box plots for a trained WflowRoutingGNN run.
#
# Companion to `scripts/subcatch_size_rmse_nse.jl` (which boxplots per-subcatchment RMSE and
# KGE against upstream-area bins) and `scripts/subcatch_mainstem_regimes.jl` (which defines
# the flow-regime masks). Here we keep the SAME retained-subcatchment population but, instead
# of binning by size, we condition each outlet's skill on FLOW REGIME and draw one box per
# regime over the whole population:
#
#   lowflow   : time steps where the outlet's own true series <= its 30th percentile
#   highflow  : time steps where it is >= its 80th percentile (training high-flow convention)
#   peak      : flood-event CRESTS only — de-clustered local maxima above the 90th percentile
#   monthly   : pred & true aggregated to calendar-month means first, then scored over months
#
# For every retained subcatchment outlet we compute, within each regime subset:
#   * relative RMSE = RMSE / mean(obs in regime) × 100 %   (default; absolute via --rmse abs)
#   * KGE = 1 − sqrt((r−1)² + (α−1)² + (β−1)²)
# and boxplot the population per regime. Relative RMSE (not absolute) is the sensible default
# because the population pools every catchment scale into one box — absolute RMSE would just
# reflect the mix of river sizes. The regime mask is defined on the SAME variable being
# scored (discharge regimes for river_q, stage regimes for river_h), so each figure is
# self-contained with a single variable load.
#
# Writes to the run directory (filenames get a "_h" tag for --qvar river_h):
#   plots/<split>_subcatch_regime_skill.png     RMSE | KGE boxplots, one box per regime
#   metrics/<split>_subcatch_regime_skill.csv   per-subcatchment × regime: rmse, rel_rmse, kge, n
#
# Usage:
#   julia --project=. scripts/subcatch_regime_skill.jl <run_dir>
#         [--split test] [--rmse rel|abs] [--min-area KM2] [--staticmaps PATH] [--qvar river_q]
#     <run_dir>    run folder with output/<split>_pred.nc / _true.nc and model/*.toml
#     --split      split to score (default "val"); pass "test" for the test period
#     --rmse       rel = relative RMSE [% of mean obs] (default), abs = absolute RMSE [unit]
#     --min-area   min incremental area of a retained subcatchment (default 100)
#     --staticmaps explicit staticmaps.nc (pass the LOCAL path; data settings hold a cluster path)
#     --qvar VAR   series variable (default river_q = discharge; river_h = water level)

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using Statistics
using Printf

# _regime_mask, _monthly_means, REGIMES, REGIME_TITLE, _attribution_with_grids
include(joinpath(@__DIR__, "subcatch_mainstem_regimes.jl"))

_med(v) = (f = filter(isfinite, v); isempty(f) ? NaN : median(f))

# Short variable descriptor for titles / axes / filenames.
function _vardesc(qvar)
    qvar == "river_q" && return (; name = "discharge",  unit = "m³/s", tag = "",          sym = "Q")
    qvar == "river_h" && return (; name = "water level", unit = "m",   tag = "_h",        sym = "h")
    return (; name = qvar, unit = "", tag = "_$(qvar)", sym = qvar)
end

# Regime x-axis labels referencing the analyzed variable's own true series.
function _regime_labels(sym)
    Dict("lowflow"  => "low ($(sym)_true ≤ p30)",
         "highflow" => "high ($(sym)_true ≥ p80)",
         "peak"     => "peak events (crests > p90)",
         "monthly"  => "monthly mean")
end

# RMSE, relative RMSE [%] and KGE of a predicted/true pair over an already-selected support.
function _scores(p, q)
    length(p) >= 2 || return (NaN, NaN, NaN)
    err = p .- q
    rmse = sqrt(mean(abs2, err))
    qbar = mean(q)
    rrmse = qbar != 0 ? 100 * rmse / abs(qbar) : NaN
    (std(q) > 0 && std(p) > 0) || return (rmse, rrmse, NaN)
    kge = W.kge_metrics(collect(p), collect(q)).kge
    return (rmse, rrmse, kge)
end

# Per-regime per-outlet scores. Returns Dict regime => (; rmse, rrmse, kge) vectors aligned
# with `cells`. Daily regimes mask by the outlet's own true series; `monthly` scores the
# calendar-month-mean series over all months.
function _regime_scores(P, Q, cells, times)
    Pm = _monthly_means(P, times); Qm = _monthly_means(Q, times)
    out = Dict{String,NamedTuple}()
    for reg in REGIMES
        rmse = Float64[]; rrmse = Float64[]; kge = Float64[]
        for o in cells
            if reg == "monthly"
                p = Float64.(@view Pm[o, :]); q = Float64.(@view Qm[o, :])
                m = isfinite.(p) .& isfinite.(q)
            else
                qt = Float64.(@view Q[o, :])
                mask = _regime_mask(qt, reg)
                p = Float64.(@view P[o, :]); q = Float64.(@view Q[o, :])
                m = isfinite.(p) .& isfinite.(q) .& mask
            end
            (rm, rr, kg) = _scores(p[m], q[m])
            push!(rmse, rm); push!(rrmse, rr); push!(kge, kg)
        end
        out[reg] = (; rmse, rrmse, kge)
    end
    return out
end

# Two-panel figure: RMSE (rel or abs) | KGE, one box per regime over the subcatchment population.
function _figure(path, scores, split; rmse_mode = :rel, varname = "discharge", unit = "m³/s", sym = "Q")
    nr = length(REGIMES)
    rlab = _regime_labels(sym)
    labels = [rlab[r] for r in REGIMES]
    rel = rmse_mode === :rel

    # flatten to (group index, value) for boxplot!
    function _xy(getter)
        gx = Int[]; gy = Float64[]
        for (j, r) in enumerate(REGIMES)
            v = getter(scores[r])
            for x in v
                isfinite(x) || continue
                push!(gx, j); push!(gy, x)
            end
        end
        gx, gy
    end

    fig = Figure(size = (1300, 560))

    # Panel 1: RMSE per regime.
    rget = rel ? (s -> s.rrmse) : (s -> s.rmse)
    x1, y1 = _xy(rget)
    rylabel = rel ? "outlet $(varname) relative RMSE  [% of mean obs]" : "outlet $(varname) RMSE  [$unit]"
    ax1 = Axis(fig[1, 1];
               xlabel = "flow regime",
               ylabel = rylabel,
               title = "error by flow regime",
               xticks = (1:nr, labels), xticklabelrotation = π / 6)
    boxplot!(ax1, x1, y1; width = 0.6, color = (:slateblue, 0.45),
             mediancolor = :black, whiskerwidth = 0.5, show_outliers = false)
    med1 = [_med(rget(scores[r])) for r in REGIMES]
    lines!(ax1, 1:nr, med1; color = :black, linewidth = 2, label = "median")
    scatter!(ax1, 1:nr, med1; color = :black, markersize = 8)
    axislegend(ax1; position = :lt)

    # Panel 2: KGE per regime.
    x2, y2 = _xy(s -> s.kge)
    allkge = filter(isfinite, y2)
    lo = isempty(allkge) ? -1.0 : clamp(quantile(allkge, 0.02), -3.0, 0.0)
    ylo, yhi = lo - 0.05, 1.02
    tstep = (yhi - ylo) <= 1.5 ? 0.1 : 0.25
    yt = collect(ceil(ylo / tstep) * tstep : tstep : floor(yhi / tstep) * tstep)
    ax2 = Axis(fig[1, 2];
               xlabel = "flow regime",
               ylabel = "outlet $(varname) KGE  [—]",
               title = "skill by flow regime",
               xticks = (1:nr, labels), xticklabelrotation = π / 6,
               yticks = yt)
    boxplot!(ax2, x2, y2; width = 0.6, color = (:seagreen, 0.45),
             mediancolor = :black, whiskerwidth = 0.5, show_outliers = false)
    hlines!(ax2, [1.0]; color = :gray, linestyle = :dash)
    med2 = [_med(scores[r].kge) for r in REGIMES]
    lines!(ax2, 1:nr, med2; color = :black, linewidth = 2, label = "median")
    scatter!(ax2, 1:nr, med2; color = :black, markersize = 8)
    ylims!(ax2, ylo, yhi)
    axislegend(ax2; position = :lb)

    Label(fig[0, :], "per-subcatchment $(varname) skill by flow regime  ($(split))",
          fontsize = 18, font = :bold)
    save(path, fig)
    return path, med1, med2
end

function main(argv)
    pos = String[]; split = "val"; min_area = 100.0
    staticmaps = nothing; qvar = "river_q"; rmse_mode = :rel
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--split";         split = argv[i+1]; i += 2
        elseif a == "--rmse";      rmse_mode = Symbol(lowercase(argv[i+1])); i += 2
        elseif a == "--min-area";  min_area = parse(Float64, argv[i+1]); i += 2
        elseif a == "--staticmaps"; staticmaps = argv[i+1]; i += 2
        elseif a == "--qvar";      qvar = argv[i+1]; i += 2
        else push!(pos, a); i += 1 end
    end
    rmse_mode in (:rel, :abs) || error("--rmse must be rel or abs")
    length(pos) >= 1 || error("usage: julia --project=. scripts/subcatch_regime_skill.jl <run_dir> [--split test] [--rmse rel|abs] [--min-area KM2] [--staticmaps PATH] [--qvar VAR]")
    run_dir = abspath(pos[1])
    dirs = W._run_dirs(run_dir); foreach(mkpath, (dirs.metrics, dirs.plots))
    vd = _vardesc(qvar)

    g = _attribution_with_grids(run_dir; split, min_area_km2 = min_area,
                                staticmaps_file = staticmaps, qvar)
    rows = g.res.rows
    R = [r for r in rows if r.retained]
    cells = [r.outlet_cell for r in R]

    out = isfile(joinpath(dirs.output, "$(split)_pred.nc")) ? dirs.output : run_dir
    times = W.load_regrid_times(joinpath(out, "$(split)_pred.nc"))

    scores = _regime_scores(g.P, g.Q, cells, times)

    png = joinpath(dirs.plots, "$(split)_subcatch_regime_skill$(vd.tag).png")
    _figure(png, scores, split; rmse_mode, varname = vd.name, unit = vd.unit, sym = vd.sym)

    csv = joinpath(dirs.metrics, "$(split)_subcatch_regime_skill$(vd.tag).csv")
    open(csv, "w") do io
        println(io, "outlet_cell,regime,rmse,rel_rmse_pct,kge")
        for (ci, o) in enumerate(cells), r in REGIMES
            s = scores[r]
            @printf(io, "%d,%s,%.6g,%.6g,%.6g\n", o, r, s.rmse[ci], s.rrmse[ci], s.kge[ci])
        end
    end

    println("\n=== regime skill ($(split), var = $(qvar), route = $(g.res.route)) : $run_dir ===")
    @printf("retained subcatchments=%d\n", length(cells))
    for r in REGIMES
        s = scores[r]
        @printf("  %-9s  relRMSE med=%.1f%%   KGE med=%.3f\n",
                r, _med(s.rrmse), _med(s.kge))
    end
    println("wrote:\n  ", png, "\n  ", csv)
    return (; png, csv, scores)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
