# Error-vs-topology attribution for a trained WflowRoutingGNN run.
#
# Companion to `scripts/subcatch_mainstem_normalized.jl`. The main-stem plots show the
# propagated discharge error grows downstream; this script asks WHAT that growth tracks:
# is it dominated by cumulative upstream AREA (more drainage ⇒ more flow ⇒ more absolute
# error), or by the number of upstream CONFLUENCES (how often two branches merge before
# reaching the outlet — each merge a place the model combines/routes and could inject or
# compound error)?
#
# For every retained subcatchment outlet it computes, by walking the upstream subtree of
# the Route-B tessellation:
#   cum_area_km2 : cumulative upstream drainage area
#   n_up_subcatch: number of upstream subcatchment nodes (tree descendants)
#   n_confluence : number of upstream nodes that are confluences (>= 2 inlets), + self if it merges
#   n_merges     : total pairwise merge events upstream incl. self = Σ max(0, n_inlets-1) = n_headwaters-1
# and correlates the propagated outlet error rms(ΔQ) against area vs n_merges, using
# Spearman ρ and — because area and merge-count are themselves correlated — PARTIAL
# Spearman to disentangle them (ρ of error vs area controlling for merges, and vice versa).
#
# Writes to the run directory:
#   plots/<split>_subcatch_error_vs_topology.png   error vs area | error vs confluences
#   metrics/<split>_subcatch_error_topology.csv    per-outlet area, topology counts, errors
#
# Usage:
#   julia --project=. scripts/subcatch_error_vs_topology.jl <run_dir> [split]
#         [--min-area KM2] [--staticmaps PATH] [--qvar river_q]

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using Statistics
using Printf

include(joinpath(@__DIR__, "subcatch_mainstem_normalized.jl"))  # reuse _attribution_with_grids

# Upstream-subtree topology per outlet (descendants in the children-tree = physically upstream).
function upstream_topology(tree)
    K = length(tree.outlets)
    n_up_sub = zeros(Int, K); n_confl = zeros(Int, K); n_merges = zeros(Int, K)
    done = falses(K)
    function acc!(k)
        done[k] && return
        ns = 0; nc = 0; nm = 0
        for u in tree.children[k]
            acc!(u)
            ns += 1 + n_up_sub[u]
            nc += n_confl[u]
            nm += n_merges[u]
        end
        n_up_sub[k] = ns
        n_confl[k]  = nc + (length(tree.children[k]) >= 2 ? 1 : 0)
        n_merges[k] = nm + max(0, length(tree.children[k]) - 1)
        done[k] = true
    end
    foreach(acc!, 1:K)
    return (; n_up_sub, n_confl, n_merges)
end

_rankof(x) = (p = sortperm(x); r = similar(float(x)); r[p] = 1:length(x); r)
_spear(a, b) = cor(_rankof(a), _rankof(b))
function _partial(a, b, c)   # Spearman corr(a, b | c)
    ra, rb, rc = _rankof(a), _rankof(b), _rankof(c)
    rab, rac, rbc = cor(ra, rb), cor(ra, rc), cor(rb, rc)
    return (rab - rac * rbc) / sqrt((1 - rac^2) * (1 - rbc^2))
end

function _error_topology(run_dir; split, min_area_km2, staticmaps_file, qvar)
    g = _attribution_with_grids(run_dir; split, min_area_km2, staticmaps_file, qvar)
    res, tree, rows = g.res, g.res.tree, g.res.rows
    topo = upstream_topology(tree)
    sel = findall(r -> r.retained, rows)
    return (; res, rows, topo, sel,
              y    = [rows[k].rms_total for k in sel],
              area = [rows[k].cum_area_km2 for k in sel],
              nmer = Float64.(topo.n_merges[sel]),
              nsub = Float64.(topo.n_up_sub[sel]),
              nconf = Float64.(topo.n_confl[sel]))
end

function main(argv)
    pos = String[]; min_area = 100.0; staticmaps = nothing; qvar = "river_q"
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--min-area";    min_area = parse(Float64, argv[i+1]); i += 2
        elseif a == "--staticmaps"; staticmaps = argv[i+1]; i += 2
        elseif a == "--qvar";    qvar = argv[i+1]; i += 2
        else push!(pos, a); i += 1 end
    end
    length(pos) >= 1 || error("usage: julia --project=. scripts/subcatch_error_vs_topology.jl <run_dir> [split] [--min-area KM2] [--staticmaps PATH] [--qvar VAR]")
    run_dir = abspath(pos[1])
    split   = length(pos) >= 2 ? pos[2] : "val"

    d = _error_topology(run_dir; split, min_area_km2 = min_area, staticmaps_file = staticmaps, qvar)
    y, area, nmer = d.y, d.area, d.nmer

    r_area  = _spear(y, area)
    r_mer   = _spear(y, nmer)
    r_collin = _spear(area, nmer)
    p_area  = _partial(y, area, nmer)   # error vs area | merges
    p_mer   = _partial(y, nmer, area)   # error vs merges | area

    # ---- plot: error vs area (log-log) and error vs confluences, coloured by the other
    fig = Figure(size = (1150, 500))
    ax1 = Axis(fig[1, 1]; xscale = log10, yscale = log10,
               xlabel = "cumulative upstream area  [km²]", ylabel = "propagated error rms(ΔQ)  [m³/s]",
               title = @sprintf("error vs AREA   (ρ = %.2f;  partial | #merges = %.2f)", r_area, p_area))
    sc1 = scatter!(ax1, area, max.(y, 1e-6); color = nmer, colormap = :viridis, markersize = 9)
    Colorbar(fig[1, 2], sc1; label = "# upstream merges")
    ax2 = Axis(fig[1, 3]; yscale = log10,
               xlabel = "# upstream merges (branch confluences)", ylabel = "propagated error rms(ΔQ)  [m³/s]",
               title = @sprintf("error vs #MERGES   (ρ = %.2f;  partial | area = %.2f)", r_mer, p_mer))
    sc2 = scatter!(ax2, nmer, max.(y, 1e-6); color = log10.(area), colormap = :plasma, markersize = 9)
    Colorbar(fig[1, 4], sc2; label = "log₁₀ area [km²]")

    dirs = W._run_dirs(run_dir); foreach(mkpath, (dirs.metrics, dirs.plots))
    png = joinpath(dirs.plots, "$(split)_subcatch_error_vs_topology.png"); save(png, fig)

    csv = joinpath(dirs.metrics, "$(split)_subcatch_error_topology.csv")
    open(csv, "w") do io
        println(io, "outlet_cell,cum_area_km2,n_up_subcatch,n_confluence,n_merges,rms_total,rms_adv,rms_local")
        for (j, k) in enumerate(d.sel)
            r = d.rows[k]
            @printf(io, "%d,%.6g,%d,%d,%d,%.6g,%.6g,%.6g\n",
                    r.outlet_cell, r.cum_area_km2, d.topo.n_up_sub[k], d.topo.n_confl[k],
                    d.topo.n_merges[k], r.rms_total, r.rms_adv, r.rms_local)
        end
    end

    println("\n=== error vs topology ($(split), route = $(d.res.route)) : $run_dir ===")
    @printf("retained outlets = %d\n", length(d.sel))
    @printf("Spearman ρ(error, area)    = %.3f\n", r_area)
    @printf("Spearman ρ(error, #merges) = %.3f   (area–#merges collinearity ρ = %.3f)\n", r_mer, r_collin)
    @printf("PARTIAL ρ(error, area | #merges) = %.3f\n", p_area)
    @printf("PARTIAL ρ(error, #merges | area) = %.3f\n", p_mer)
    verdict = abs(p_area) > abs(p_mer) ? "AREA-dominated" : "CONFLUENCE-dominated"
    println("verdict: $verdict (the metric that survives controlling for the other)")
    println("wrote:\n  $png\n  $csv")
    return (; png, csv, r_area, r_mer, p_area, p_mer)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
