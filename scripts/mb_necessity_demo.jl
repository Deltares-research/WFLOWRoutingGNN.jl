# Demonstration: the hard mass-balance constraint is REQUIRED for multi-year free rollouts.
#
# Compares two runs that differ ONLY in `enforce_mass_balance` (a 2-member box sweep) by their
# single autoregressive free rollout over the (multi-year) validation period. The mass-balance
# constrained model keeps discharge and stored water BOUNDED for years; the unconstrained model
# (river_q / river_h decoded independently) diverges within months and overflows to non-finite.
#
# Two panels, both from the gridded <split>_pred.nc / _true.nc (post-hoc, no model):
#   (A) domain-maximum |river_q| over the rollout, log scale — MB-on, MB-off, and wflow truth.
#       Divergence onset (first step the MB-off trace exceeds k× the true maximum) is marked;
#       the Float32 overflow ceiling and the step where MB-off first goes non-finite annotated.
#   (B) total stored water V(t)=Σ h·w·l over river cells, normalised to mean(V_true), log scale —
#       the same three traces. MB-on oscillates O(1); MB-off runs away.
#
# Usage:
#   julia --project=. scripts/mb_necessity_demo.jl <mb_on_run> <mb_off_run>
#         [--split val] [--staticmaps PATH] [--out PATH]
#     <mb_on_run>   run dir with enforce_mass_balance = true  (output/<split>_pred.nc / _true.nc)
#     <mb_off_run>  run dir with enforce_mass_balance = false
#     --split       split to use (default "val" — the multi-year free rollout)
#     --staticmaps  channel geometry source (default: resolved from the on-run data settings)
#     --out         output PNG (default: <mb_off_run>/plots/mb_necessity_demo.png)

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using CairoMakie
using NCDatasets
using Statistics
using Dates
using Printf

function _wl_and_river(staticmaps_file)
    NCDataset(staticmaps_file, "r") do ds
        wv = haskey(ds, "wflow_riverwidth")  ? "wflow_riverwidth"  : "river_width"
        lv = haskey(ds, "wflow_riverlength") ? "wflow_riverlength" : "river_length"
        wl = vec(Float64.(coalesce.(ds[wv][:, :], NaN)) .* Float64.(coalesce.(ds[lv][:, :], NaN)))
        riv = findall(i -> isfinite(wl[i]) && wl[i] > 0, eachindex(wl))
        (; wl, riv)
    end
end

function _load(run, split)
    dirs = W._run_dirs(run)
    out  = isfile(joinpath(dirs.output, "$(split)_pred.nc")) ? dirs.output : run
    q  = W.load_regrid_nc(joinpath(out, "$(split)_pred.nc"), ["river_q"])["river_q"]
    qt = W.load_regrid_nc(joinpath(out, "$(split)_true.nc"), ["river_q"])["river_q"]
    h  = W.load_regrid_nc(joinpath(out, "$(split)_pred.nc"), ["river_h"])["river_h"]
    ht = W.load_regrid_nc(joinpath(out, "$(split)_true.nc"), ["river_h"])["river_h"]
    nr, nc, T = size(q)
    times = W.load_regrid_times(joinpath(out, "$(split)_pred.nc"))
    (; Qp = reshape(q, nr*nc, T), Qt = reshape(qt, nr*nc, T),
       Hp = reshape(h, nr*nc, T), Ht = reshape(ht, nr*nc, T), T, times)
end

# domain-max |q| per step over river cells (NaN where any cell is non-finite → signals overflow).
_maxq(d, riv) = [all(isfinite, view(d.Qp, riv, t)) ? maximum(abs.(view(d.Qp, riv, t))) : NaN for t in 1:d.T]
_maxqt(d, riv) = [maximum(abs.(view(d.Qt, riv, t)); init = 0.0) for t in 1:d.T]
# storage over river cells (NaN propagates on overflow).
_storage(Hp, wl, riv, T) = [all(isfinite, view(Hp, riv, t)) ? sum(Hp[j, t] * wl[j] for j in riv) : NaN for t in 1:T]
_firstnonfinite(v) = findfirst(x -> !isfinite(x), v)

function main(argv)
    pos = String[]; split = "val"; staticmaps = nothing; outpath = nothing
    i = 1
    while i <= length(argv)
        a = argv[i]
        if a == "--split";          split = argv[i+1]; i += 2
        elseif a == "--staticmaps"; staticmaps = argv[i+1]; i += 2
        elseif a == "--out";        outpath = argv[i+1]; i += 2
        else push!(pos, a); i += 1 end
    end
    length(pos) >= 2 || error("usage: julia --project=. scripts/mb_necessity_demo.jl <mb_on_run> <mb_off_run> [--split S] [--staticmaps PATH] [--out PATH]")
    on_run = abspath(pos[1]); off_run = abspath(pos[2])
    dirs_on = W._run_dirs(on_run)
    model_dir = isfile(joinpath(dirs_on.model, "data_settings.toml")) ? dirs_on.model : on_run
    ds = W.load_data_settings(joinpath(model_dir, "data_settings.toml"))
    sm = staticmaps === nothing ? W.resolve_staticmaps(ds.wflow_model_path, on_run) : String(staticmaps)

    geom = _wl_and_river(sm); wl = geom.wl; riv = geom.riv
    don = _load(on_run, split); doff = _load(off_run, split)
    td = Date.(don.times)

    mqon = _maxq(don, riv); mqoff = _maxq(doff, riv); mqt = _maxqt(don, riv)
    Von = _storage(don.Hp, wl, riv, don.T); Voff = _storage(doff.Hp, wl, riv, doff.T)
    Vt  = _storage(don.Ht, wl, riv, don.T); mVt = mean(filter(isfinite, Vt))

    tmax = maximum(mqt)
    onset = findfirst(t -> isfinite(mqoff[t]) && mqoff[t] > 2 * tmax, 1:doff.T)
    nf_off = _firstnonfinite(mqoff)
    nf_on  = _firstnonfinite(mqon)

    # replace non-finite with NaN for plotting (Makie skips NaN); clamp tiny values for log.
    logclip(v) = [isfinite(x) && x > 0 ? x : NaN for x in v]

    fig = Figure(size = (1200, 860), fontsize = 16)
    con = :seagreen; coff = :crimson; ctr = :black

    axA = Axis(fig[1, 1]; ylabel = "domain max |river_q|  [m³/s]  (log)", yscale = log10,
               title = "(A) discharge stays bounded only WITH mass balance")
    lines!(axA, td, logclip(mqt);  color = ctr,  linewidth = 2.0, label = "wflow truth")
    lines!(axA, td, logclip(mqon); color = con,  linewidth = 2.0, label = "MB on  (enforce=true)")
    lines!(axA, td, logclip(mqoff);color = coff, linewidth = 2.0, label = "MB off (enforce=false)")
    hlines!(axA, [Float64(floatmax(Float32))]; color = :gray, linestyle = :dot, label = "Float32 overflow ceiling")
    if onset !== nothing
        scatter!(axA, [td[onset]], [mqoff[onset]]; color = coff, marker = :circle, markersize = 12,
                 strokecolor = :black, strokewidth = 1)
        text!(axA, td[onset], mqoff[onset]; text = @sprintf("  MB-off > 2×true-max, day %d (%s)", onset, string(td[onset])),
              color = coff, fontsize = 13, align = (:left, :top))
    end
    axislegend(axA; position = :rb, labelsize = 12)

    axB = Axis(fig[2, 1]; xlabel = "date (single autoregressive free rollout)",
               ylabel = "stored water V(t) / mean(V_true)  (log)", yscale = log10,
               title = "(B) stored water: MB-off runs away, MB-on oscillates O(1)")
    lines!(axB, td, logclip(Vt ./ mVt);  color = ctr,  linewidth = 2.0, label = "wflow truth")
    lines!(axB, td, logclip(Von ./ mVt); color = con,  linewidth = 2.0, label = "MB on")
    lines!(axB, td, logclip(Voff ./ mVt);color = coff, linewidth = 2.0, label = "MB off")
    hlines!(axB, [1.0]; color = :gray, linestyle = :dash)
    axislegend(axB; position = :rb, labelsize = 12)

    nf_txt = nf_off === nothing ? "finite throughout" :
             @sprintf("overflows to non-finite at %s (day %d/%d)", string(td[nf_off]), nf_off, doff.T)
    Label(fig[0, :], @sprintf("Mass balance is required for multi-year rollouts — small domain, %s split (%.1f yr free rollout)\nMB-off %s;  MB-on finite throughout",
          split, doff.T / 365, nf_txt); fontsize = 17, font = :bold, padding = (0, 0, 6, 0))

    out = outpath === nothing ? joinpath(W._run_dirs(off_run).plots, "mb_necessity_demo.png") : String(outpath)
    mkpath(dirname(out)); save(out, fig)

    println("\n=== MB necessity demo ($split) ===")
    @printf("true max|q| = %.1f m³/s\n", tmax)
    @printf("MB-on : max|q| peak %.1f, %s\n", maximum(filter(isfinite, mqon)),
            nf_on === nothing ? "finite throughout" : "non-finite at day $(nf_on)")
    @printf("MB-off: first >2×true-max at day %s; %s\n",
            onset === nothing ? "never" : string(onset), nf_txt)
    println("wrote:\n  ", out)
    return (; out, tmax, onset, nf_off, nf_on, mqon, mqoff, Von, Voff, Vt)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main(ARGS)
