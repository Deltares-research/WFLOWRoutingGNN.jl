# Slide figure: time per model step, wflow (CPU) vs GNN surrogate (GPU).
# Two filled boxes (bars) from 0 to the per-step time, value printed above each.
#
# Usage:
#   julia --project=. scripts/timing_comparison.jl [--out PATH] [--fontsize 36]

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using CairoMakie
using Printf

function main(argv)
    out = joinpath(@__DIR__, "..", "experiments", "sava_v081_e25_fulldomain_kmin002",
                   "sava_v081_e25_fulldomain_kmin002_hps01_s01", "plots", "timing_per_step.png")
    fs = 36
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--out";          out = argv[i+1]; i += 2
        elseif a == "--fontsize"; fs = parse(Int, argv[i+1]); i += 2
        else error("unknown argument $a") end
    end

    names  = ["Wflow (cpu)", "GNN (gpu)"]
    values = [108.0, 1.4]
    colors = [:steelblue, :darkorange]

    fig = Figure(size = (900, 900), fontsize = fs)
    ax = Axis(fig[1, 1]; ylabel = "Time per step (ms)",
              xticks = (1:2, names), xgridvisible = false)
    barplot!(ax, 1:2, values; color = colors, strokecolor = :black, strokewidth = 2, width = 0.6)
    for (x, v) in zip(1:2, values)
        text!(ax, x, v; text = v < 10 ? @sprintf("%.1f", v) : @sprintf("%.0f", v),
              align = (:center, :bottom), offset = (0, 8), fontsize = fs)
    end
    ylims!(ax, 0, 1.15 * maximum(values))

    mkpath(dirname(out)); save(out, fig)
    println("wrote: ", abspath(out))
    return out
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
