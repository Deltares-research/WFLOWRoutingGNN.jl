# Size-resolved KGE-COMPONENT decomposition by flow regime, discharge vs water level overlaid.
#
# Companion to `scripts/subcatch_regime_size_skill.jl`. That script shows the KGE *score* per
# regime × cumulative-area bin; here we open the score into its three Gupta components so the two
# distinct error mechanisms separate cleanly:
#
#   r      timing / shape correlation
#   alpha  variability ratio  σ_sim / σ_obs   (>1 over-dispersed, <1 damped)
#   beta   bias ratio         μ_sim / μ_obs
#
# For every retained subcatchment outlet we compute (r, α, β) SEPARATELY within each flow regime
# (lowflow / highflow / peak / monthly, defined on the scored variable's own true series), bin the
# outlets by cumulative upstream area, and draw the per-bin median with an inter-quartile ribbon —
# DISCHARGE and WATER LEVEL overlaid in every panel. Grid: one row per regime, one column per
# component. Reference line at 1.0 on every panel (perfect variability / bias; r ceiling).
#
# This makes visible:
#   * headwater STAGE over-dispersion at high flow (α_h ≫ 1) while discharge stays pinned
#     (α_q ≈ 1, β_q ≈ 1) — the mass-balance constraint fixes flux, not the rating-derived stage;
#   * downstream ACCUMULATION hitting both variables together (α, r, β all fall for q and h);
#   * the α_h crossover through 1.0 at mid-catchment that produces the inverted-U in water-level KGE.
#
# Writes to the run directory:
#   plots/<split>_subcatch_regime_size_components.png   4 regimes × 3 components, q vs h overlaid
#   metrics/<split>_subcatch_regime_size_components.csv  per-subcatchment × regime × var: area, r, α, β
#
# Usage:
#   julia --project=. scripts/subcatch_regime_size_components.jl <run_dir>
#         [--split test] [--min-area KM2] [--nbins N] [--staticmaps PATH]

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
_q25(v) = (f = filter(isfinite, v); isempty(f) ? NaN : quantile(f, 0.25))
_q75(v) = (f = filter(isfinite, v); isempty(f) ? NaN : quantile(f, 0.75))

# log-spaced cumulative-area bin edges + labels over [lo, hi].
function _logedges(lo, hi, nbins)
    lo = max(lo, eps()); hi = max(hi, lo * (1 + 1e-6))
    e = 10 .^ range(log10(lo), log10(hi); length = nbins + 1)
    e[1] *= (1 - 1e-9); e[end] *= (1 + 1e-9)
    labels = [@sprintf("%.0f–%.0f", e[i], e[i+1]) for i in 1:nbins]
    return e, labels
end

# bin index 1..nbins for each x (NaN / out-of-range -> 0).
function _binindex(x, edges)
    nb = length(edges) - 1
    out = zeros(Int, length(x))
    for (i, v) in enumerate(x)
        isfinite(v) || continue
        out[i] = clamp(searchsortedlast(edges, v), 1, nb)
    end
    return out
end

_vardesc(qvar) =
    qvar == "river_q" ? (; name = "discharge",  sym = "Q") :
    qvar == "river_h" ? (; name = "water level", sym = "h") :
                        (; name = qvar, sym = qvar)

# Per-outlet KGE components (r, alpha, beta) per regime, vectors aligned with `cells`.
function _regime_components(P, Q, cells, times)
    Pm = _monthly_means(P, times); Qm = _monthly_means(Q, times)
    out = Dict{String,NamedTuple}()
    for reg in REGIMES
        rr = Float64[]; aa = Float64[]; bb = Float64[]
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
            pp = p[m]; qq = q[m]
            if length(pp) >= 2 && std(qq) > 0 && std(pp) > 0
                km = W.kge_metrics(collect(pp), collect(qq))
                push!(rr, km.r); push!(aa, km.alpha); push!(bb, km.beta)
            else
                push!(rr, NaN); push!(aa, NaN); push!(bb, NaN)
            end
        end
        out[reg] = (; r = rr, alpha = aa, beta = bb)
    end
    return out
end

# median + IQR ribbon line of a per-outlet component vector binned by size, drawn on `ax`.
function _band!(ax, bins, vals, nb, color, label)
    med = [_med(vals[bins .== b]) for b in 1:nb]
    lo  = [_q25(vals[bins .== b]) for b in 1:nb]
    hi  = [_q75(vals[bins .== b]) for b in 1:nb]
    pv = findall(isfinite, med)
    isempty(pv) && return
    band!(ax, pv, lo[pv], hi[pv]; color = (color, 0.18))
    lines!(ax, pv, med[pv]; color = color, linewidth = 2.5, label = label)
    scatter!(ax, pv, med[pv]; color = color, markersize = 9)
end

function main(argv)
    pos = String[]; split = "val"; min_area = 100.0; nbins = 6; staticmaps = nothing
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--split";          split = argv[i+1]; i += 2
        elseif a == "--min-area";   min_area = parse(Float64, argv[i+1]); i += 2
        elseif a == "--nbins";      nbins = parse(Int, argv[i+1]); i += 2
        elseif a == "--staticmaps"; staticmaps = argv[i+1]; i += 2
        else push!(pos, a); i += 1 end
    end
    length(pos) >= 1 || error("usage: julia --project=. scripts/subcatch_regime_size_components.jl <run_dir> [--split test] [--min-area KM2] [--nbins N] [--staticmaps PATH]")
    run_dir = abspath(pos[1])
    dirs = W._run_dirs(run_dir); foreach(mkpath, (dirs.metrics, dirs.plots))

    # geometry (and size bins) shared across variables — take from discharge attribution.
    g = _attribution_with_grids(run_dir; split, min_area_km2 = min_area,
                                staticmaps_file = staticmaps, qvar = "river_q")
    R = [r for r in g.res.rows if r.retained]
    cells = [r.outlet_cell for r in R]
    cum   = [r.cum_area_km2 for r in R]
    out = isfile(joinpath(dirs.output, "$(split)_pred.nc")) ? dirs.output : run_dir
    times = W.load_regrid_times(joinpath(out, "$(split)_pred.nc"))
    edges, blabels = _logedges(minimum(cum), maximum(cum), nbins)
    bins = _binindex(cum, edges)

    # components for both variables (reuse discharge grids; load stage grids separately).
    comp = Dict{String,Dict{String,NamedTuple}}()
    comp["river_q"] = _regime_components(g.P, g.Q, cells, times)
    gh = _attribution_with_grids(run_dir; split, min_area_km2 = min_area,
                                 staticmaps_file = staticmaps, qvar = "river_h")
    comp["river_h"] = _regime_components(gh.P, gh.Q, cells, times)

    qcol = :royalblue; hcol = :crimson
    comps = (:r, :alpha, :beta)
    clabel = Dict(:r => "r  (timing)", :alpha => "α  (σ_sim/σ_obs)", :beta => "β  (bias)")

    fig = Figure(size = (1550, 1500))
    for (ri, reg) in enumerate(REGIMES), (cjx, cc) in enumerate(comps)
        ax = Axis(fig[ri, cjx];
                  title = "$(REGIME_TITLE[reg]) — $(clabel[cc])",
                  xlabel = ri == length(REGIMES) ? "cumulative upstream area bin  [km²]" : "",
                  ylabel = cjx == 1 ? "$(reg)" : "",
                  xticks = (1:nbins, blabels),
                  xticklabelrotation = π / 5)
        getc = x -> getproperty(comp[x][reg], cc)
        _band!(ax, bins, getc("river_q"), nbins, qcol, "discharge")
        _band!(ax, bins, getc("river_h"), nbins, hcol, "water level")
        hlines!(ax, [1.0]; color = :gray, linestyle = :dash)
        cc == :r && ylims!(ax, nothing, 1.03)
        ri == 1 && cjx == length(comps) && axislegend(ax; position = :lb, labelsize = 13)
    end
    Label(fig[0, :], "KGE components vs catchment size by flow regime — discharge vs water level  ($(split))";
          fontsize = 19, font = :bold)
    png = joinpath(dirs.plots, "$(split)_subcatch_regime_size_components.png")
    save(png, fig)

    csv = joinpath(dirs.metrics, "$(split)_subcatch_regime_size_components.csv")
    open(csv, "w") do io
        println(io, "variable,outlet_cell,cum_area_km2,regime,r,alpha,beta")
        for qvar in ("river_q", "river_h"), reg in REGIMES
            c = comp[qvar][reg]
            for ci in eachindex(cells)
                @printf(io, "%s,%d,%.6g,%s,%.6g,%.6g,%.6g\n",
                        qvar, cells[ci], cum[ci], reg, c.r[ci], c.alpha[ci], c.beta[ci])
            end
        end
    end

    println("\n=== regime × size KGE components ($(split)) : $run_dir ===")
    @printf("retained subcatchments=%d  (cum area %.0f → %.0f km², %d bins)\n",
            length(cells), minimum(cum), maximum(cum), nbins)
    println("wrote:\n  ", png, "\n  ", csv)
    return (; png, csv, comp, bins, blabels)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
