# Size-binned SKILL distribution over all retained subcatchments: per-outlet RMSE and NSE
# of the predicted river discharge, boxplotted against cumulative upstream-area scale.
#
# Companion to `scripts/subcatch_error_size_distribution.jl`. That script's left panel
# ("subcatch_size_error_composition") boxplots the local *share* of error (rms_local /
# rms_total) per upstream-area bin. Here we keep the SAME retained-subcatchment population
# and the SAME log-spaced cumulative-area bins, but swap the y-quantity for the two plain
# per-outlet skill scores a reader usually wants:
#
#   Panel 1  RMSE  = sqrt(mean((Q_pred − Q_true)²)) at the subcatchment outlet, either
#            ABSOLUTE [m³/s] or RELATIVE to mean observed flow (nRMSE = RMSE / mean(Q_true)
#            × 100 %). Relative is the default: absolute RMSE grows downstream simply because
#            the river (and its flow) gets bigger, so it mostly tracks magnitude; normalizing
#            by the mean observed discharge removes that confound and makes bins comparable
#            across scales. (We deliberately do NOT use the per-timestep percentage error
#            sqrt(mean(((p−q)/q)²)) — dividing by the instantaneous q blows up at low flows.)
#   Panel 2  KGE   = 1 − sqrt((r−1)² + (α−1)² + (β−1)²)                        [—]
#            the Kling–Gupta efficiency, preferred over NSE here because it decomposes skill
#            into correlation r (timing/shape), variability ratio α = σ_sim/σ_obs (peak
#            amplitude / variance) and bias ratio β = μ_sim/μ_obs (water balance) — exactly
#            the error modes this surrogate exhibits (high-flow under-prediction → α<1,
#            slight negative bias → β<1). NSE, which is high-flow-dominated and benchmarks
#            only against the observed mean, hides that structure in a single number.
#
# both computed directly from the outlet cell's free-rollout discharge series. Binning by
# cumulative upstream area shows how error and relative skill (KGE) scale from headwaters to
# the basin outlet. A companion figure breaks KGE into its r / α / β components so the loss of
# skill can be attributed rather than merely observed.
#
# One figure per split so val and test can be compared side by side. Because the
# subcatchment tessellation and areas come from the shared network, the bin edges are
# identical across splits (computed once, reused), so the two figures line up one-to-one.
#
# Writes to the run directory, for each split (filenames get a "_h" tag for --qvar river_h,
# "_<var>" for any other non-default variable):
#   plots/<split>_subcatch_size_rmse_nse.png          RMSE | KGE boxplots vs area
#   plots/<split>_subcatch_size_kge_components.png    r | α | β boxplots vs area
#   metrics/<split>_subcatch_size_rmse_nse.csv        per-subcatchment: areas, rmse, nse, kge, r, α, β
#
# Usage:
#   julia --project=. scripts/subcatch_size_rmse_nse.jl <run_dir>
#         [--splits val,test] [--rmse rel|abs] [--min-area KM2] [--nbins N] [--staticmaps PATH] [--qvar river_q]
#     <run_dir>      run folder with output/<split>_pred.nc, output/<split>_true.nc, model/*.toml
#     --splits       comma-separated splits to process (default val,test)
#     --rmse         rel = relative RMSE [% of mean obs] (default), abs = absolute RMSE [m³/s | m]
#     --min-area KM2 minimum incremental area of a retained subcatchment (default 100)
#     --nbins N      number of log-spaced cumulative-area bins (default 6)
#     --staticmaps   explicit staticmaps.nc (default: resolved from the run's data settings;
#                    pass the LOCAL staticmaps because run data settings hold a cluster path)
#     --qvar VAR     series variable (default river_q = discharge; river_h = water level).
#                    The subcatchment tessellation/areas come from staticmaps topology, so the
#                    bins are identical regardless of variable; only the outlet series differ.

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
const _FS = Ref(14)   # base font size of the RMSE/KGE figure (Makie default ≈14); set via --fontsize
using CairoMakie
using Statistics
using Printf

include(joinpath(@__DIR__, "subcatch_mainstem_normalized.jl"))  # reuse _attribution_with_grids

# log-spaced bin edges over [lo, hi]; returns (edges, labels).
function _logedges(lo, hi, nbins)
    lo = max(lo, eps()); hi = max(hi, lo * (1 + 1e-6))
    edges = 10 .^ range(log10(lo), log10(hi); length = nbins + 1)
    edges[1] *= (1 - 1e-9); edges[end] *= (1 + 1e-9)   # include endpoints
    labels = [@sprintf("%.0f–%.0f", edges[i], edges[i+1]) for i in 1:nbins]
    return edges, labels
end

# bin index 1..nbins for each x (NaN / out-of-range -> 0)
function _binindex(x, edges)
    nb = length(edges) - 1
    out = zeros(Int, length(x))
    for (i, v) in enumerate(x)
        isfinite(v) || continue
        b = searchsortedlast(edges, v)
        out[i] = clamp(b, 1, nb)
    end
    return out
end

_med(v) = (f = filter(isfinite, v); isempty(f) ? NaN : median(f))

# RMSE (absolute [m³/s]), relative RMSE (nRMSE = RMSE / mean(Q_true) × 100 %) and NSE of a
# predicted vs true series over their common finite support.
function _rmse_nse(p, q)
    m = isfinite.(p) .& isfinite.(q)
    count(m) >= 2 || return (NaN, NaN, NaN)
    pp = @view p[m]; qq = @view q[m]
    err = pp .- qq
    sse = sum(abs2, err)
    rmse = sqrt(sse / length(err))
    qbar = mean(qq)
    rrmse = qbar > 0 ? 100 * rmse / qbar : NaN
    denom = sum(x -> abs2(x - qbar), qq)
    nse = denom > 0 ? 1 - sse / denom : NaN
    return (rmse, rrmse, nse)
end

# KGE and its components (r, α, β) over the common finite support.
function _kge(p, q)
    m = isfinite.(p) .& isfinite.(q)
    count(m) >= 2 || return (NaN, NaN, NaN, NaN)
    k = W.kge_metrics(collect(p[m]), collect(q[m]))
    return (k.kge, k.r, k.alpha, k.beta)
end

# Per-retained-subcatchment outlet skill scores and cumulative area for one split.
function _gather(run_dir; split, min_area_km2, staticmaps_file, qvar)
    g = _attribution_with_grids(run_dir; split, min_area_km2, staticmaps_file, qvar)
    rows = g.res.rows
    R = [r for r in rows if r.retained]
    cum = Float64[]; rmse = Float64[]; rrmse = Float64[]; nse = Float64[]
    kge = Float64[]; kr = Float64[]; ka = Float64[]; kb = Float64[]; outlet = Int[]
    for r in R
        o = r.outlet_cell
        (rm, rr, ns) = _rmse_nse(view(g.P, o, :), view(g.Q, o, :))
        (kg, kkr, kka, kkb) = _kge(view(g.P, o, :), view(g.Q, o, :))
        push!(cum, r.cum_area_km2); push!(rmse, rm); push!(rrmse, rr); push!(nse, ns)
        push!(kge, kg); push!(kr, kkr); push!(ka, kka); push!(kb, kkb); push!(outlet, o)
    end
    return (; route = g.res.route, outlet, cum, rmse, rrmse, nse, kge, r = kr, alpha = ka, beta = kb)
end

# Two-panel boxplot: RMSE (absolute or relative) and KGE, both vs cumulative-area bin.
function _figure(path, d, edges, labels, split; rmse_mode = :rel, varname = "discharge", unit = "m³/s")
    nb = length(labels)
    bins = _binindex(d.cum, edges)
    rel = rmse_mode === :rel
    rvals = rel ? d.rrmse : d.rmse
    rylabel = rel ? "outlet $(varname) relative RMSE  [% of mean obs]" : "outlet $(varname) RMSE  [$unit]"
    rtitle  = rel ? "relative error by catchment scale" : "absolute error by catchment scale"
    xlab    = "cumulative upstream area bin  [km²]"
    kylabel = "outlet $(varname) KGE  [—]"
    ktitle  = "relative skill by catchment scale"
    rot     = π / 5
    # Slide layout for large fonts on the fixed canvas: short labels, no panel titles or legends,
    # compact unrotated bin labels in 10³ km², shared x-label.
    slide = _FS[] >= 30
    if slide
        rylabel = rel ? "relative RMSE [%]" : "RMSE [$unit]"
        kylabel = "KGE [–]"
        rtitle = ""; ktitle = ""; xlab = "upstream area [10³ km²]"; rot = 0.0
        # tick label = geometric bin centre in 10³ km²
        _k = x -> x < 10000 ? string(round(x / 1000; digits = 1)) : string(round(Int, x / 1000))
        labels = [_k(sqrt(edges[b] * edges[b+1])) for b in 1:nb]
    end

    fig = Figure(size = (1200, 520), fontsize = _FS[])

    # Panel 1: RMSE per upstream-area bin (linear y).
    k1 = (bins .> 0) .& isfinite.(rvals) .& (rvals .> 0)
    ax1 = Axis(fig[1, 1];
               xlabel = xlab,
               ylabel = rylabel,
               title = rtitle,
               xticks = (1:nb, labels), xticklabelrotation = rot)
    boxplot!(ax1, bins[k1], rvals[k1]; width = 0.6, color = (:slateblue, 0.45),
             mediancolor = :black, whiskerwidth = 0.5, show_outliers = false)
    med1 = [_med(rvals[k1][bins[k1] .== b]) for b in 1:nb]
    p1 = findall(isfinite, med1)
    lines!(ax1, p1, med1[p1]; color = :black, linewidth = slide ? 4 : 2, label = "median")
    scatter!(ax1, p1, med1[p1]; color = :black, markersize = slide ? 14 : 8)
    slide || axislegend(ax1; position = :lt)

    # Panel 2: KGE per upstream-area bin.
    k2 = (bins .> 0) .& isfinite.(d.kge)
    allkge = filter(isfinite, d.kge)
    lo = isempty(allkge) ? -1.0 : clamp(quantile(allkge, 0.02), -3.0, 0.0)
    ylo, yhi = lo - 0.05, 1.02
    tstep = slide ? 0.2 : ((yhi - ylo) <= 1.5 ? 0.1 : 0.25)
    yt = collect(ceil(ylo / tstep) * tstep : tstep : floor(yhi / tstep) * tstep)
    ax2 = Axis(fig[1, 2];
               xlabel = xlab,
               ylabel = kylabel,
               title = ktitle,
               xticks = (1:nb, labels), xticklabelrotation = rot,
               yticks = yt)
    boxplot!(ax2, bins[k2], d.kge[k2]; width = 0.6, color = (:seagreen, 0.45),
             mediancolor = :black, whiskerwidth = 0.5, show_outliers = false)
    hlines!(ax2, [1.0]; color = :gray, linestyle = :dash)
    med2 = [_med(d.kge[k2][bins[k2] .== b]) for b in 1:nb]
    p2 = findall(isfinite, med2)
    lines!(ax2, p2, med2[p2]; color = :black, linewidth = slide ? 4 : 2, label = "median")
    scatter!(ax2, p2, med2[p2]; color = :black, markersize = slide ? 14 : 8)
    ylims!(ax2, ylo, yhi)
    slide || axislegend(ax2; position = :lb)

    if slide
        Label(fig[0, :], "$(varname) skill vs catchment size  ($(split))"; font = :bold, tellwidth = false)
    else
        Label(fig[0, :], "per-subcatchment $(varname) skill vs size  ($(split))",
              fontsize = 18, font = :bold)
    end
    save(path, fig)
    return path, med1, med2
end

# Three-panel boxplot: KGE components r (correlation), α (variability), β (bias) vs area.
# The α and β panels carry a reference line at 1 (perfect); dipping below exposes the
# high-flow / variance under-prediction (α<1) and water-balance bias (β<1) directly.
function _components_figure(path, d, edges, labels, split; varname = "discharge")
    nb = length(labels)
    bins = _binindex(d.cum, edges)
    fig = Figure(size = (1500, 500))
    specs = ((:r,     "correlation  r",            :royalblue, false),
             (:alpha, "variability ratio  α = σ_sim/σ_obs", :darkorange, true),
             (:beta,  "bias ratio  β = μ_sim/μ_obs",        :crimson,    true))
    for (col, (fld, title, color, ref1)) in enumerate(specs)
        vals = getproperty(d, fld)
        kk = (bins .> 0) .& isfinite.(vals)
        ax = Axis(fig[1, col];
                  xlabel = "cumulative upstream area bin  [km²]",
                  ylabel = title,
                  title = title,
                  xticks = (1:nb, labels), xticklabelrotation = π / 5)
        boxplot!(ax, bins[kk], vals[kk]; width = 0.6, color = (color, 0.4),
                 mediancolor = :black, whiskerwidth = 0.5, show_outliers = false)
        ref1 && hlines!(ax, [1.0]; color = :gray, linestyle = :dash)
        medc = [_med(vals[kk][bins[kk] .== b]) for b in 1:nb]
        pc = findall(isfinite, medc)
        lines!(ax, pc, medc[pc]; color = :black, linewidth = 2)
        scatter!(ax, pc, medc[pc]; color = :black, markersize = 8)
    end
    Label(fig[0, :], "KGE components vs size  ($(split))", fontsize = 18, font = :bold)
    save(path, fig)
    return path
end

# Short variable descriptor for titles/axes/filenames. river_q -> discharge, river_h -> water level.
function _vardesc(qvar)
    qvar == "river_q" && return (; name = "discharge",  unit = "m³/s", tag = "")
    qvar == "river_h" && return (; name = "water level", unit = "m",   tag = "_h")
    return (; name = qvar, unit = "", tag = "_$(qvar)")
end

function main(argv)
    pos = String[]; splits = ["val", "test"]; min_area = 100.0; nbins = 6
    staticmaps = nothing; qvar = "river_q"; rmse_mode = :rel
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--splits";        splits = String.(split(argv[i+1], ",")); i += 2
        elseif a == "--rmse";      rmse_mode = Symbol(lowercase(argv[i+1])); i += 2
        elseif a == "--min-area";  min_area = parse(Float64, argv[i+1]); i += 2
        elseif a == "--nbins";     nbins = parse(Int, argv[i+1]); i += 2
        elseif a == "--staticmaps"; staticmaps = argv[i+1]; i += 2
        elseif a == "--qvar";      qvar = argv[i+1]; i += 2
        elseif a == "--fontsize";  _FS[] = parse(Int, argv[i+1]); i += 2
        else push!(pos, a); i += 1 end
    end
    rmse_mode in (:rel, :abs) || error("--rmse must be rel or abs")
    length(pos) >= 1 || error("usage: julia --project=. scripts/subcatch_size_rmse_nse.jl <run_dir> [--splits val,test] [--rmse rel|abs] [--min-area KM2] [--nbins N] [--staticmaps PATH] [--qvar VAR]")
    run_dir = abspath(pos[1])

    dirs = W._run_dirs(run_dir); foreach(mkpath, (dirs.metrics, dirs.plots))
    vd = _vardesc(qvar)

    gathered = Dict{String,Any}()
    for s in splits
        gathered[s] = _gather(run_dir; split = s, min_area_km2 = min_area,
                               staticmaps_file = staticmaps, qvar)
    end
    # Shared bin edges from the pooled cumulative areas (identical across splits).
    allcum = reduce(vcat, (gathered[s].cum for s in splits))
    edges, labels = _logedges(minimum(allcum), maximum(allcum), nbins)

    outputs = String[]
    for s in splits
        d = gathered[s]
        png = joinpath(dirs.plots, "$(s)_subcatch_size_rmse_nse$(vd.tag).png")
        _figure(png, d, edges, labels, s; rmse_mode, varname = vd.name, unit = vd.unit)
        cpng = joinpath(dirs.plots, "$(s)_subcatch_size_kge_components$(vd.tag).png")
        _components_figure(cpng, d, edges, labels, s; varname = vd.name)
        csv = joinpath(dirs.metrics, "$(s)_subcatch_size_rmse_nse$(vd.tag).csv")
        open(csv, "w") do io
            println(io, "outlet_cell,cum_area_km2,rmse,rel_rmse_pct,nse,kge,kge_r,kge_alpha,kge_beta")
            for k in eachindex(d.outlet)
                @printf(io, "%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n",
                        d.outlet[k], d.cum[k], d.rmse[k], d.rrmse[k], d.nse[k],
                        d.kge[k], d.r[k], d.alpha[k], d.beta[k])
            end
        end
        push!(outputs, png); push!(outputs, cpng); push!(outputs, csv)

        bins = _binindex(d.cum, edges)
        println("\n=== size-binned RMSE / KGE ($(s), route = $(d.route), rmse = $(rmse_mode)) : $run_dir ===")
        @printf("retained subcatchments=%d  (cum area %.0f → %.0f km²)\n",
                length(d.cum), minimum(d.cum), maximum(d.cum))
        for b in 1:nbins
            sel = bins .== b
            n = count(sel)
            n == 0 && continue
            @printf("  %-14s km²  n=%-4d  relRMSE med=%.1f%%  KGE med=%.3f  (r=%.3f α=%.3f β=%.3f)\n",
                    labels[b], n, _med(d.rrmse[sel]), _med(d.kge[sel]),
                    _med(d.r[sel]), _med(d.alpha[sel]), _med(d.beta[sel]))
        end
    end

    println("\nwrote:")
    for p in outputs; println("  ", p); end
    return (; outputs, gathered, edges, labels)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
