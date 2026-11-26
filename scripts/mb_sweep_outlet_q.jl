# Outlet discharge hydrograph showing the unconstrained (mass balance OFF) mb_sweep member against
# wflow truth over one split's free rollout. Linear y-axis capped at --ymax (default 250 m³/s) so the
# truth stays readable while the diverging MB-off trace leaves the top of the plot.
# The outlet is the river cell with the largest mean true discharge (the basin pit). X ticks: year only.
#
# Usage:
#   julia --project=. scripts/mb_sweep_outlet_q.jl <mb_on_run> <mb_off_run> [--split val] [--ymax 250] [--fontsize 34] [--out PATH]
#   (<mb_on_run> is only used to locate the outlet and the truth series)

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using Statistics
using Dates
using Printf

function _q(run, split)
    dirs = W._run_dirs(run)
    out  = isfile(joinpath(dirs.output, "$(split)_pred.nc")) ? dirs.output : run
    qp = W.load_regrid_nc(joinpath(out, "$(split)_pred.nc"), ["river_q"])["river_q"]
    qt = W.load_regrid_nc(joinpath(out, "$(split)_true.nc"), ["river_q"])["river_q"]
    nr, nc, T = size(qp)
    times = W.load_regrid_times(joinpath(out, "$(split)_pred.nc"))
    (; Qp = reshape(Float64.(qp), nr * nc, T), Qt = reshape(Float64.(qt), nr * nc, T), T, times)
end

function main(argv)
    pos = String[]; split = "val"; fs = 40; outpath = nothing; ymax = 250.0; mbon_run = nothing
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--split";        split = argv[i+1]; i += 2
        elseif a == "--ymax";     ymax = parse(Float64, argv[i+1]); i += 2
        elseif a == "--fontsize"; fs = parse(Int, argv[i+1]); i += 2
        elseif a == "--out";      outpath = argv[i+1]; i += 2
        elseif a == "--mb-on";    mbon_run = abspath(argv[i+1]); i += 2
        else push!(pos, a); i += 1 end
    end
    length(pos) >= 2 || error("usage: julia --project=. scripts/mb_sweep_outlet_q.jl <mb_on_run> <mb_off_run> [--split S] [--fontsize F] [--out PATH]")
    on_run = abspath(pos[1]); off_run = abspath(pos[2])

    on = _q(on_run, split); off = _q(off_run, split)
    T = min(on.T, off.T, length(on.times))

    # outlet = river cell with the largest mean true discharge
    mt = [(v = filter(isfinite, @view on.Qt[i, 1:T]); isempty(v) ? -Inf : mean(v)) for i in axes(on.Qt, 1)]
    o = argmax(mt)

    tt = Date.(on.times[1:T])
    x  = Dates.value.(tt)
    qt = on.Qt[o, 1:T]
    qon = on.Qp[o, 1:T]
    qoff = off.Qp[o, 1:T]
    # log axis: drop non-positive / non-finite values (MB-off goes Inf/NaN after overflow)
    pos_(v) = [isfinite(y) && y > 0 ? y : NaN for y in v]

    years = year(first(tt)):year(last(tt)) + 1
    ytick_dates = [Date(y, 1, 1) for y in years if first(tt) <= Date(y, 1, 1) <= last(tt)]
    xticks = (Dates.value.(ytick_dates), string.(year.(ytick_dates)))

    fig = Figure(size = (1600, 900), fontsize = fs)
    ax = Axis(fig[1, 1]; ylabel = "discharge [m³/s]",
              title = "Outlet discharge — $(split) free rollout", xticks = xticks)
    fin(v) = [isfinite(y) ? y : NaN for y in v]
    lines!(ax, x, fin(qt);   color = :black,     linewidth = 5, label = "wflow (truth)")
    # optional mass-balance-ON member from another run (e.g. E22), matched to the truth by date
    if mbon_run !== nothing
        mb = _q(mbon_run, split)
        idx = Dict(Date(d) => k for (k, d) in enumerate(mb.times[1:mb.T]))
        qmb = [haskey(idx, d) ? mb.Qp[o, idx[d]] : NaN for d in tt]
        qmbt = [haskey(idx, d) ? mb.Qt[o, idx[d]] : NaN for d in tt]
        m = isfinite.(qmbt) .& isfinite.(qt)
        @printf("MB-on run: %d/%d dates matched; max |truth difference| at outlet = %.3g m³/s\n",
                count(m), length(tt), count(m) > 0 ? maximum(abs.(qmbt[m] .- qt[m])) : NaN)
        lines!(ax, x, fin(qmb); color = :seagreen, linewidth = 5, label = "GNN, mass balance ON")
    end
    lines!(ax, x, fin(qoff); color = :firebrick, linewidth = 5, label = "GNN, mass balance OFF")
    xlims!(ax, first(x), last(x))
    ylims!(ax, 0, ymax)
    axislegend(ax; position = :rt, labelsize = fs)

    out = outpath === nothing ? joinpath(W._run_dirs(off_run).plots, "mb_sweep_outlet_q_$(split).png") : String(outpath)
    mkpath(dirname(out)); save(out, fig)
    fin_off = findfirst(y -> !isfinite(y), qoff)
    println("outlet cell=$o  mean true q=$(round(mt[o], digits=2)) m³/s  span $(first(tt)) – $(last(tt))")
    println("max |q|: truth=$(round(maximum(filter(isfinite, qt)), digits=1))  MB-on=$(round(maximum(filter(isfinite, qon)), digits=1))  MB-off first non-finite at ", fin_off === nothing ? "never" : tt[fin_off])
    println("wrote: ", out)
    return out
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
