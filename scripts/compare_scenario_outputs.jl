#!/usr/bin/env julia
#
# compare_scenario_outputs.jl — CPU/GPU agreement check for `inference_scenario` output.
#
# Compares two `scenario_pred.nc` files (variables `river_q` [m^3/s] and `river_h` [m],
# dims (lon, lat, time), NaN/_FillValue outside the river mask), typically one produced
# on CPU (--a) and one on GPU (--b) from the same inference config.
#
# Usage:
#   julia --project=. scripts\compare_scenario_outputs.jl --a=<cpu scenario_pred.nc> --b=<gpu scenario_pred.nc>
#         [--base=<factor-1.0 scenario_pred.nc>] [--bbox=lon_min,lon_max,lat_min,lat_max]
#         [--q-floor=1.0] [--h-floor=0.05] [--out=<dir for CSV>]
#
# Report per variable:
#   1. Structure: identical time axis (exact equality), grid size, lon/lat coordinates and
#      missing mask (count of cell-times where exactly one of a/b is missing; must be 0).
#      Mismatched time axes / sizes / coordinates are structural errors -> exit code 1.
#   2. Differences over cell-times valid in both: max, median, 99.9th pct of |a-b|.
#      Relative difference rel = |a-b| / max(|a|,|b|) restricted to max(|a|,|b|) >= floor
#      (--q-floor for river_q, --h-floor for river_h): median, 99th, 99.9th pct, max, count,
#      and location/values of the max.
#   3. Growth over time: per step max |a-b| and 99.9th pct rel (above floor); first/middle/
#      last steps, and least-squares slope of log10(max rel + 1e-12) vs step index (reported
#      per 100 steps). Full series -> <out>/per_step_<var>.csv when --out is given.
#   4. Noise vs scenario signal (only with --base): signal = |a - base|, noise = |a - b|,
#      restricted to river cells whose centre lies inside --bbox (lon mapped to -180..180)
#      and to cell-times where signal >= 1e-3 * max(|a|, floor). Reports median/99.9th pct
#      of noise/signal, fraction with noise/signal > 0.01, signal median/max; per-step max
#      ratio goes to the CSV.
#   5. Verdicts (PASS/FAIL, informational; never affect the exit code):
#      masks identical; median rel <= 1e-5 and 99.9th pct rel <= 1e-3 above floor;
#      growth slope < 0.5 log10 per 100 steps (heuristic); noise/signal 99.9th pct < 0.01.
#
# Reads NetCDF directly with NCDatasets (same semantics as `load_regrid_nc` /
# `load_regrid_times` in src/postprocess.jl, but in Float64 and without loading the
# WflowRoutingGNN package, which pulls in CUDA/Flux and is slow to start).
# Exit codes: 0 = compared (regardless of verdicts), 1 = structural error, 2 = usage error.

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using NCDatasets
using Statistics
using Printf
using Dates

const VARS = ("river_q", "river_h")
const SIGNAL_REL = 1e-3
const NS_RATIO_TOL = 0.01

struct StructuralError <: Exception
    msg::String
end
Base.showerror(io::IO, e::StructuralError) = print(io, "STRUCTURAL ERROR: ", e.msg)

function usage(msg = "")
    isempty(msg) || println(stderr, "error: ", msg)
    println(stderr, "Usage: julia --project=. scripts\\compare_scenario_outputs.jl --a=<nc> --b=<nc> ",
            "[--base=<nc>] [--bbox=lon_min,lon_max,lat_min,lat_max] [--q-floor=1.0] ",
            "[--h-floor=0.05] [--out=<dir>]")
    exit(2)
end

function parse_args(args)
    opts = Dict{String,String}()
    for a in args
        m = match(r"^--([A-Za-z\-]+)=(.*)$", a)
        m === nothing && usage("cannot parse argument '$a' (expected --key=value)")
        opts[m.captures[1]] = m.captures[2]
    end
    known = Set(["a", "b", "base", "bbox", "q-floor", "h-floor", "out"])
    for k in keys(opts)
        k in known || usage("unknown option --$k")
    end
    haskey(opts, "a") && haskey(opts, "b") || usage("--a and --b are required")
    for k in ("a", "b", "base")
        haskey(opts, k) && !isfile(opts[k]) && usage("file not found: --$k=$(opts[k])")
    end
    bbox = nothing
    if haskey(opts, "bbox")
        parts = split(opts["bbox"], ",")
        length(parts) == 4 || usage("--bbox needs 4 comma-separated numbers")
        bbox = Tuple(parse.(Float64, parts))
    end
    return (a = opts["a"], b = opts["b"], base = get(opts, "base", nothing), bbox = bbox,
            qfloor = parse(Float64, get(opts, "q-floor", "1.0")),
            hfloor = parse(Float64, get(opts, "h-floor", "0.05")),
            out = get(opts, "out", nothing))
end

# ---------------------------------------------------------------------------- IO

function read_scenario(path)
    NCDataset(path, "r") do ds
        for v in VARS
            haskey(ds, v) || throw(StructuralError("$path has no variable \"$v\""))
        end
        lon = Float64.(ds["lon"][:])
        lat = Float64.(ds["lat"][:])
        time = collect(ds["time"][:])
        data = Dict{String,Array{Float64,3}}()
        for v in VARS
            dn = Tuple(dimnames(ds[v]))
            dn == ("lon", "lat", "time") ||
                throw(StructuralError("$path: $v has dims $dn, expected (lon, lat, time)"))
            data[v] = Float64.(coalesce.(ds[v][:, :, :], NaN))
        end
        (path = path, lon = lon, lat = lat, time = time, data = data)
    end
end

function check_structure(x, y, label)
    length(x.time) == length(y.time) ||
        throw(StructuralError("$label: time axis length differs ($(length(x.time)) vs $(length(y.time)))"))
    i = findfirst(x.time .!= y.time)
    i === nothing || throw(StructuralError("$label: time axis differs at step $i ($(x.time[i]) vs $(y.time[i]))"))
    for v in VARS
        size(x.data[v]) == size(y.data[v]) ||
            throw(StructuralError("$label: $v size differs $(size(x.data[v])) vs $(size(y.data[v]))"))
    end
    (x.lon == y.lon && x.lat == y.lat) ||
        throw(StructuralError("$label: lon/lat coordinates differ"))
end

# ---------------------------------------------------------------------------- stats helpers

q(v, p) = isempty(v) ? NaN : quantile(v, p)
med(v) = isempty(v) ? NaN : median(v)
mx(v) = isempty(v) ? NaN : maximum(v)
fmt(x) = isnan(x) ? "       NaN" : @sprintf("%10.3e", x)
wrap_lon(l) = l > 180 ? l - 360 : l

function lsq_slope(y)
    idx = findall(isfinite, y)
    length(idx) < 2 && return NaN
    x = Float64.(idx); yy = y[idx]
    xm = mean(x); ym = mean(yy)
    return sum((x .- xm) .* (yy .- ym)) / sum((x .- xm) .^ 2)
end

# ---------------------------------------------------------------------------- main comparison

function compare_var(A, B, Base_, v, floor_, bbox, outdir)
    a = A.data[v]; b = B.data[v]
    nlon, nlat, T = size(a)
    println("\n", "="^78, "\n", v, "   (floor = ", floor_, ")\n", "="^78)

    # 1. structure
    na = isnan.(a); nb = isnan.(b)
    mask_mismatch = count(na .⊻ nb)
    nvalid = count(.!na .& .!nb)
    @printf("structure : time steps %d (identical), grid %dx%d (identical), valid cell-times %d\n",
            T, nlon, nlat, nvalid)
    @printf("            mask mismatch (exactly one missing): %d\n", mask_mismatch)

    # 2./3. differences, per step
    absd = Float64[]; reld = Float64[]
    sizehint!(absd, nvalid)
    best = (rel = -1.0, i = 0, j = 0, t = 0)
    step_maxabs = fill(NaN, T); step_p999 = fill(NaN, T); step_maxrel = fill(NaN, T)
    step_nfloor = zeros(Int, T)
    relt = Float64[]
    for t in 1:T
        empty!(relt); ma = -Inf
        for j in 1:nlat, i in 1:nlon
            x = a[i, j, t]; y = b[i, j, t]
            (isnan(x) || isnan(y)) && continue
            d = abs(x - y); push!(absd, d); ma = max(ma, d)
            m = max(abs(x), abs(y))
            if m >= floor_
                r = d / m
                push!(relt, r)
                r > best.rel && (best = (rel = r, i = i, j = j, t = t))
            end
        end
        isfinite(ma) && (step_maxabs[t] = ma)
        step_nfloor[t] = length(relt)
        if !isempty(relt)
            step_p999[t] = quantile(relt, 0.999)
            step_maxrel[t] = maximum(relt)
            append!(reld, relt)
        end
    end
    println("\n|a-b| over all valid cell-times:")
    @printf("  max %s   median %s   p99.9 %s\n", fmt(mx(absd)), fmt(med(absd)), fmt(q(absd, 0.999)))
    @printf("rel = |a-b|/max(|a|,|b|) where max(|a|,|b|) >= %g  (n = %d):\n", floor_, length(reld))
    @printf("  median %s   p99 %s   p99.9 %s   max %s\n",
            fmt(med(reld)), fmt(q(reld, 0.99)), fmt(q(reld, 0.999)), fmt(mx(reld)))
    if best.t > 0
        @printf("  max rel at lon=%.5f lat=%.5f time=%s (step %d): a=%.6g b=%.6g\n",
                A.lon[best.i], A.lat[best.j], string(A.time[best.t]), best.t,
                a[best.i, best.j, best.t], b[best.i, best.j, best.t])
    end

    logmax = log10.(step_maxrel .+ 1e-12)
    slope100 = lsq_slope(logmax) * 100
    println("\ngrowth over time (per step):")
    println("   step  time                    max|a-b|    p99.9rel    max rel  n>=floor")
    k = min(3, T)
    mid = max(1, T ÷ 2 - 1):min(T, T ÷ 2 + 1)
    shown = sort!(unique(vcat(1:k, collect(mid), max(1, T - k + 1):T)))
    prev = 0
    for t in shown
        t > prev + 1 && println("   ...")
        @printf("  %5d  %-22s %s  %s  %s  %d\n", t, string(A.time[t]),
                fmt(step_maxabs[t]), fmt(step_p999[t]), fmt(step_maxrel[t]), step_nfloor[t])
        prev = t
    end
    @printf("  slope of log10(max rel + 1e-12) vs step: %s per 100 steps (heuristic)\n", fmt(slope100))

    # 4. noise vs signal
    ns = nothing
    step_ns_max = fill(NaN, T); step_ns_n = zeros(Int, T)
    if Base_ !== nothing
        c = Base_.data[v]
        lonw = wrap_lon.(A.lon)
        inlon = bbox === nothing ? trues(nlon) : (bbox[1] .<= lonw .<= bbox[2])
        inlat = bbox === nothing ? trues(nlat) : (bbox[3] .<= A.lat .<= bbox[4])
        ratio = Float64[]; signal = Float64[]
        ncells = 0
        for j in 1:nlat, i in 1:nlon
            (inlon[i] && inlat[j] && any(!isnan, @view a[i, j, :])) && (ncells += 1)
        end
        for t in 1:T, j in 1:nlat, i in 1:nlon
            (inlon[i] && inlat[j]) || continue
            x = a[i, j, t]; y = b[i, j, t]; z = c[i, j, t]
            (isnan(x) || isnan(y) || isnan(z)) && continue
            s = abs(x - z)
            (s > 0 && s >= SIGNAL_REL * max(abs(x), floor_)) || continue
            r = abs(x - y) / s
            push!(ratio, r); push!(signal, s)
            step_ns_n[t] += 1
            step_ns_max[t] = isnan(step_ns_max[t]) ? r : max(step_ns_max[t], r)
        end
        frac = isempty(ratio) ? NaN : count(>(NS_RATIO_TOL), ratio) / length(ratio)
        ns = (p999 = q(ratio, 0.999), n = length(ratio))
        println("\nnoise vs scenario signal (signal=|a-base|, noise=|a-b|):")
        @printf("  bbox %s, river cells in bbox %d, signal >= %g*max(|a|,%g): n = %d cell-times\n",
                bbox === nothing ? "none (whole grid)" : string(bbox), ncells, SIGNAL_REL, floor_, length(ratio))
        @printf("  signal  median %s   max %s\n", fmt(med(signal)), fmt(mx(signal)))
        @printf("  noise/signal  median %s   p99.9 %s   max %s   frac>%g %s\n",
                fmt(med(ratio)), fmt(ns.p999), fmt(mx(ratio)), NS_RATIO_TOL, fmt(frac))
    end

    if outdir !== nothing
        mkpath(outdir)
        f = joinpath(outdir, "per_step_$(v).csv")
        open(f, "w") do io
            print(io, "step,time,max_abs_diff,p999_rel_diff,max_rel_diff,n_above_floor")
            Base_ !== nothing && print(io, ",max_noise_signal,n_signal")
            println(io)
            for t in 1:T
                @printf(io, "%d,%s,%.9g,%.9g,%.9g,%d", t, string(A.time[t]),
                        step_maxabs[t], step_p999[t], step_maxrel[t], step_nfloor[t])
                Base_ !== nothing && @printf(io, ",%.9g,%d", step_ns_max[t], step_ns_n[t])
                println(io)
            end
        end
        println("\nper-step series written to ", f)
    end

    # 5. verdicts
    pf(ok) = ok ? "PASS" : "FAIL"
    mrel = med(reld); prel = q(reld, 0.999)
    println("\nverdict ($v):")
    @printf("  [%s] masks identical (mismatch = %d)\n", pf(mask_mismatch == 0), mask_mismatch)
    @printf("  [%s] median rel <= 1e-5 (%s) and p99.9 rel <= 1e-3 (%s) above floor\n",
            pf(mrel <= 1e-5 && prel <= 1e-3), fmt(mrel), fmt(prel))
    @printf("  [%s] no sustained growth: slope %s < 0.5 log10/100 steps (heuristic)\n",
            pf(slope100 < 0.5), fmt(slope100))
    if ns !== nothing
        @printf("  [%s] noise/signal p99.9 < %g (%s, n = %d)\n",
                pf(ns.n > 0 && ns.p999 < NS_RATIO_TOL), NS_RATIO_TOL, fmt(ns.p999), ns.n)
    else
        println("  [----] noise/signal: skipped (no --base)")
    end
end

function main(args)
    o = parse_args(args)
    A = read_scenario(o.a)
    B = read_scenario(o.b)
    check_structure(A, B, "a vs b")
    Base_ = nothing
    if o.base !== nothing
        Base_ = read_scenario(o.base)
        check_structure(A, Base_, "a vs base")
    end
    println("a    : ", o.a)
    println("b    : ", o.b)
    o.base !== nothing && println("base : ", o.base)
    @printf("time : %s .. %s (%d steps)\n", string(A.time[1]), string(A.time[end]), length(A.time))
    for v in VARS
        compare_var(A, B, Base_, v, v == "river_q" ? o.qfloor : o.hfloor, o.bbox, o.out)
    end
end

try
    main(ARGS)
catch err
    if err isa StructuralError
        showerror(stderr, err); println(stderr)
        exit(1)
    end
    rethrow()
end
