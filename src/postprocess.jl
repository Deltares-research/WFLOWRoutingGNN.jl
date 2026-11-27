"""
    regrid(states, grid, domain) -> Dict{String, Array{Float32,3}}

Convert the `(n_state, n_nodes, T)` rollout output back to the full 2-D grid
format used by wflow (nrows × ncols × T), with `NaN32` at non-active cells.

`grid` is the `NamedTuple` returned as the third value of `build_wflow_graph`.
It holds the pre-computed `(row, col)` position of every compacted node and the
full raster dimensions — so no file I/O is needed here.

Arguments:
- `states` : `Array{Float32,3}` of shape `(n_state, n_nodes, T)` as returned by
             `rollout` or `evaluate_trajectory`.
- `grid`   : `NamedTuple` with fields `rows`, `cols`, `nrows`, `ncols` as
             returned by `build_wflow_graph`.
- `domain` : routing domain string (key of `DOMAIN_VARS`), used to look up
             variable names for the output dictionary.

Returns a `Dict{String, Array{Float32,3}}` mapping each state variable name to
an array of shape `(nrows, ncols, T)` filled with `NaN32` everywhere except at
active domain nodes.
"""
function regrid(states ::AbstractArray{Float32,3},
                grid   ::NamedTuple,
                domain ::String)

    state_vars = DOMAIN_VARS[domain]["state"]
    n_state    = size(states, 1)
    n_nodes    = size(states, 2)
    T          = size(states, 3)

    n_state == length(state_vars) ||
        throw(ArgumentError("states has $(n_state) state dimensions but domain " *
                            "\"$domain\" has $(length(state_vars)) state variables"))

    rows  = grid.rows
    cols  = grid.cols
    nrows = grid.nrows
    ncols = grid.ncols

    length(rows) == n_nodes ||
        throw(ArgumentError("grid has $(length(rows)) nodes but states n_nodes is $n_nodes"))

    # Scatter each variable back onto the full grid
    result = Dict{String, Array{Float32,3}}()
    for (vi, vname) in enumerate(state_vars)
        raster = fill(NaN32, nrows, ncols, T)
        for (ni, (r, c)) in enumerate(zip(rows, cols))
            raster[r, c, :] = states[vi, ni, :]
        end
        result[vname] = raster
    end

    return result
end

"""
    write_regrid_to_netcdf(grids, staticmaps_file, timestamps, path)

Write the gridded output from `regrid` to a NetCDF file with `lon`, `lat`, and
`time` as dimensions.

Spatial coordinates are read from `staticmaps_file`.  `timestamps` must be a
`Vector{DateTime}`; NCDatasets encodes it automatically using CF conventions.
`NaN32` values (inactive cells) are written as `_FillValue`.

Arguments:
- `grids`           : `Dict{String, Array{Float32,3}}` as returned by `regrid`.
- `staticmaps_file` : path to the wflow `staticmaps.nc` used during training.
- `timestamps`      : `Vector{DateTime}` of length `T`.
- `path`            : output file path (`.nc`).
"""
function write_regrid_to_netcdf(
        grids           :: Dict{String, Array{Float32,3}},
        staticmaps_file :: String,
        timestamps      :: AbstractVector,
        path            :: String;
        schema          :: WflowSchema = SCHEMA_V1)

    isempty(grids) && throw(ArgumentError("grids must not be empty"))

    # Read lon/lat coordinate vectors from staticmaps (dim1=lon, dim2=lat)
    lon_vals, lat_vals = NCDataset(staticmaps_file, "r") do ds
        dn = dimnames(ds[schema.ldd_var])
        Float64.(ds[dn[1]][:]), Float64.(ds[dn[2]][:])
    end

    T = length(timestamps)

    NCDataset(path, "c") do ds
        defDim(ds, "lon",  length(lon_vals))
        defDim(ds, "lat",  length(lat_vals))
        defDim(ds, "time", T)

        defVar(ds, "lon", lon_vals, ("lon",);
               attrib = ["units"         => "degrees_east",
                         "long_name"     => "longitude",
                         "standard_name" => "longitude"])

        defVar(ds, "lat", lat_vals, ("lat",);
               attrib = ["units"         => "degrees_north",
                         "long_name"     => "latitude",
                         "standard_name" => "latitude"])

        # Pass the DateTime array directly as the third arg so NCDatasets
        # infers the element type and handles CF encoding automatically
        defVar(ds, "time", timestamps, ("time",))

        fill_val = NaN32
        for (vname, raster) in grids
            attrs = ["long_name" => vname]
            vname == "river_q" && push!(attrs, "units" => "m^3 s^-1")
            vname == "river_h" && push!(attrs, "units" => "m")
            v = defVar(ds, vname, Float32, ("lon", "lat", "time");
                       fillvalue = fill_val,
                       attrib    = attrs)
            for t in 1:T
                v[:, :, t] = replace(raster[:, :, t], NaN32 => missing)
            end
        end
    end
end

"""
    load_regrid_nc(path, state_vars) -> Dict{String, Array{Float32,3}}

Read the gridded state variables `state_vars` from a NetCDF written by
[`write_regrid_to_netcdf`](@ref) back into `(lon, lat, time)` `Float32` arrays,
with `NaN32` at `missing` (inactive) cells. Exact inverse of the write: every
stored value is reproduced bit-for-bit. Throws if a variable is absent.
"""
function load_regrid_nc(path::AbstractString, state_vars::AbstractVector{<:AbstractString})
    grids = Dict{String, Array{Float32,3}}()
    NCDataset(path, "r") do ds
        for v in state_vars
            haskey(ds, v) ||
                throw(ArgumentError("$path has no variable \"$v\""))
            raw = ds[v][:, :, :]                       # (lon, lat, time), may hold `missing`
            grids[v] = Float32.(coalesce.(raw, NaN32))
        end
    end
    return grids
end

"""
    load_regrid_times(path) -> Vector{DateTime}

Read the `time` axis of a NetCDF written by [`write_regrid_to_netcdf`](@ref).
"""
function load_regrid_times(path::AbstractString)
    return NCDataset(path, "r") do ds
        collect(ds["time"][:])
    end
end

"""
    gather_nodes(grids, grid, domain) -> Array{Float32,3}

Inverse of [`regrid`](@ref): collect the active-cell values of the gridded state
variables `grids` (each `(nrows, ncols, T)`) back into node order, returning an
array of shape `(n_state, n_nodes, T)` in `DOMAIN_VARS[domain]["state"]` order.

`grid` is the node↔cell mapping `(rows, cols, nrows, ncols)` owned by the
preprocessing stage ([`PrepBundle`](@ref)); because the node order and the mapping
come from the same `build_wflow_graph` call, the gather is exact:
`gather_nodes(regrid(x, grid, domain), grid, domain) == x`. Cells outside the
mapping (inactive / `NaN`-filled) are ignored.
"""
function gather_nodes(grids::AbstractDict{String, <:AbstractArray{Float32,3}},
                      grid::NamedTuple, domain::String)
    state_vars = DOMAIN_VARS[domain]["state"]
    for vname in state_vars
        haskey(grids, vname) ||
            throw(ArgumentError("grids has no variable \"$vname\" (domain \"$domain\")"))
    end
    n_nodes = length(grid.rows)
    T       = size(grids[first(state_vars)], 3)

    states = Array{Float32}(undef, length(state_vars), n_nodes, T)
    for (vi, vname) in enumerate(state_vars)
        raster = grids[vname]
        (size(raster, 1) == grid.nrows && size(raster, 2) == grid.ncols) ||
            throw(ArgumentError("grid \"$vname\" has size $(size(raster)[1:2]) but the " *
                                "node mapping expects ($(grid.nrows), $(grid.ncols))"))
        size(raster, 3) == T ||
            throw(ArgumentError("grid \"$vname\" has $(size(raster, 3)) timesteps, expected $T"))
        for (ni, (r, c)) in enumerate(zip(grid.rows, grid.cols))
            states[vi, ni, :] = raster[r, c, :]
        end
    end
    return states
end

"""
    nodes_for_cells(grid, cells) -> Vector{Int}

Map column-major linear raster cell indices (`(col - 1) * nrows + row`) to graph-node
indices through the node↔cell mapping `grid = (rows, cols, nrows, ncols)`. Cells that
have no active node are dropped; the order of `cells` is otherwise preserved.
"""
function nodes_for_cells(grid::NamedTuple, cells::AbstractVector{<:Integer})
    lut = Dict{Int,Int}()
    for (ni, (r, c)) in enumerate(zip(grid.rows, grid.cols))
        lut[(c - 1) * grid.nrows + r] = ni
    end
    return Int[lut[c] for c in cells if haskey(lut, c)]
end

# List of per-cell metric names produced by `spatial_error_metrics`, in a
# stable order (used for NetCDF variable naming and plot panel layout).
const SPATIAL_METRIC_NAMES = ["rmse", "bias", "relbias", "overpred_freq",
                              "peak_err", "peak_lag", "nbias", "nse"]

# Cross-correlation timing lag (in timesteps) between a predicted and true
# series. Returns the integer lag `k` in `−max_lag:max_lag` that maximises
# `corr(pred(t), true(t−k))`. Positive ⇒ predicted signal (peaks) arrives late
# (behind); negative ⇒ early (ahead). `NaN32` if too few overlapping points or
# no variability. Timing is dominated by the large excursions, i.e. the peaks.
function _xcorr_lag(pv::AbstractVector, tv::AbstractVector, max_lag::Int, eps::Float32)
    T  = length(pv)
    ml = min(max_lag, T - 2)
    ml < 1 && return NaN32
    best_lag = 0
    best_c   = -Inf
    found    = false
    @inbounds for k in -ml:ml
        tlo = max(1, 1 + k)
        thi = min(T, T + k)
        n = 0
        sp = 0.0; st = 0.0; spp = 0.0; stt = 0.0; spt = 0.0
        for t in tlo:thi
            p = pv[t]; q = tv[t - k]
            (isfinite(p) && isfinite(q)) || continue
            n += 1
            sp += p; st += q; spp += p * p; stt += q * q; spt += p * q
        end
        n < 3 && continue
        cov = spt / n - (sp / n) * (st / n)
        vp  = spp / n - (sp / n)^2
        vt  = stt / n - (st / n)^2
        (vp > eps && vt > eps) || continue
        c = cov / sqrt(vp * vt)
        if c > best_c
            best_c = c; best_lag = k; found = true
        end
    end
    return found ? Float32(best_lag) : NaN32
end

"""
    spatial_error_metrics(pred_grids, true_grids, domain; eps = 1f-6, max_lag = 10)
        -> Dict{String, Dict{String, Matrix{Float32}}}

Reduce the `(nrows, ncols, T)` prediction/truth rasters over **time** into a set
of per-cell error maps, one nested `Dict` per state variable. Inactive cells
(all-`NaN` in the truth) are `NaN32`.

Metrics per cell (error `e = pred − truth`, positive `e` = **overprediction**):

- `rmse`          : `sqrt(mean(e²))`
- `bias`          : `mean(e)` — signed; the over/under-prediction map
- `relbias`       : `bias / mean(truth)` (`NaN` where `|mean(truth)| ≤ eps`)
- `overpred_freq` : fraction of timesteps with `e > 0` (0.5 ⇒ sign-unbiased)
- `peak_err`      : `maximum(pred) − maximum(truth)` — the flood-overshoot map
- `peak_lag`      : cross-correlation timing lag in timesteps (searched over
                    `±max_lag`); **positive ⇒ predicted peaks are behind (late),
                    negative ⇒ ahead (early)**
- `nbias`         : `bias / std(truth)` — bias in units of the cell's variability
- `nse`           : Nash–Sutcliffe efficiency `1 − Σe² / Σ(truth − mean(truth))²`

Only timesteps finite in **both** pred and truth contribute.
"""
function spatial_error_metrics(pred_grids ::Dict{String, Array{Float32,3}},
                               true_grids ::Dict{String, Array{Float32,3}},
                               domain     ::String;
                               eps        ::Float32 = 1f-6,
                               max_lag    ::Int     = 10)

    state_vars = DOMAIN_VARS[domain]["state"]
    out = Dict{String, Dict{String, Matrix{Float32}}}()

    for vname in state_vars
        haskey(pred_grids, vname) && haskey(true_grids, vname) || continue
        pg = pred_grids[vname]
        tg = true_grids[vname]
        nrows, ncols, T = size(tg)

        maps = Dict(m => fill(NaN32, nrows, ncols) for m in SPATIAL_METRIC_NAMES)

        @inbounds for j in 1:ncols, i in 1:nrows
            # Fast skip of inactive cells (truth all NaN).
            isnan(tg[i, j, 1]) && all(isnan, view(tg, i, j, :)) && continue

            n = 0
            se = 0.0        # Σ e²
            sb = 0.0        # Σ e
            st = 0.0        # Σ truth
            st2 = 0.0       # Σ truth²
            pmax = -Inf32
            tmax = -Inf32
            for t in 1:T
                tt = tg[i, j, t]
                pp = pg[i, j, t]
                (isfinite(tt) && isfinite(pp)) || continue
                e = pp - tt
                n += 1
                se += e * e
                sb += e
                st += tt
                st2 += tt * tt
                pp > pmax && (pmax = pp)
                tt > tmax && (tmax = tt)
                e > 0f0 && (maps["overpred_freq"][i, j] =
                    (isnan(maps["overpred_freq"][i, j]) ? 0f0 : maps["overpred_freq"][i, j]) + 1f0)
            end
            n == 0 && continue

            meant = st / n
            vart  = max(st2 / n - meant^2, 0.0)
            stdt  = sqrt(vart)
            bias  = sb / n

            maps["rmse"][i, j]  = Float32(sqrt(se / n))
            maps["bias"][i, j]  = Float32(bias)
            maps["peak_err"][i, j] = Float32(pmax - tmax)
            maps["peak_lag"][i, j] = _xcorr_lag(view(pg, i, j, :), view(tg, i, j, :), max_lag, eps)
            maps["relbias"][i, j]  = abs(meant) > eps ? Float32(bias / meant) : NaN32
            maps["nbias"][i, j]    = stdt > eps       ? Float32(bias / stdt)  : NaN32
            # overpred_freq currently holds the count of e>0; normalise to a fraction.
            cnt = maps["overpred_freq"][i, j]
            maps["overpred_freq"][i, j] = isnan(cnt) ? 0f0 : Float32(cnt / n)
            # NSE (undefined for a flat truth series).
            denom = st2 - n * meant^2
            maps["nse"][i, j] = denom > eps ? Float32(1 - se / denom) : NaN32
        end

        out[vname] = maps
    end

    return out
end

"""
    write_spatial_metrics_to_netcdf(metrics, staticmaps_file, path; schema)

Write the per-cell maps from [`spatial_error_metrics`](@ref) to a NetCDF with
`lon`/`lat` dimensions (no time axis). Each variable is named `"{var}_{metric}"`
(e.g. `river_q_rmse`). `NaN32` is stored as `_FillValue`.
"""
function write_spatial_metrics_to_netcdf(
        metrics         :: Dict{String, Dict{String, Matrix{Float32}}},
        staticmaps_file :: String,
        path            :: String;
        schema          :: WflowSchema = SCHEMA_V1)

    isempty(metrics) && throw(ArgumentError("metrics must not be empty"))

    lon_vals, lat_vals = NCDataset(staticmaps_file, "r") do ds
        dn = dimnames(ds[schema.ldd_var])
        Float64.(ds[dn[1]][:]), Float64.(ds[dn[2]][:])
    end

    NCDataset(path, "c") do ds
        defDim(ds, "lon", length(lon_vals))
        defDim(ds, "lat", length(lat_vals))
        defVar(ds, "lon", lon_vals, ("lon",);
               attrib = ["units" => "degrees_east",  "long_name" => "longitude",
                         "standard_name" => "longitude"])
        defVar(ds, "lat", lat_vals, ("lat",);
               attrib = ["units" => "degrees_north", "long_name" => "latitude",
                         "standard_name" => "latitude"])

        for (vname, maps) in metrics, m in SPATIAL_METRIC_NAMES
            haskey(maps, m) || continue
            v = defVar(ds, "$(vname)_$(m)", Float32, ("lon", "lat");
                       fillvalue = NaN32, attrib = ["long_name" => "$(vname) $(m)"])
            v[:, :] = replace(maps[m], NaN32 => missing)
        end
    end
    return path
end

"""
    spatial_metric_summary(metrics) -> Dict{String, Dict{String, NamedTuple}}

Aggregate the per-cell maps from [`spatial_error_metrics`](@ref) over all active
(finite) cells into compact summary statistics per `(variable, metric)`:
`(; n, mean, median, p10, p90, std)`. `NaN`/inactive cells are excluded. This is
the shared reduction backing both [`write_spatial_metrics_to_csv`](@ref) and the
per-run `metrics.toml` summary, so a text-only agent never needs to open the
`spatial_metrics.nc` grid.
"""
function spatial_metric_summary(metrics::Dict{String, Dict{String, Matrix{Float32}}})
    out = Dict{String, Dict{String, NamedTuple}}()
    for (vname, maps) in metrics
        mdict = Dict{String, NamedTuple}()
        for m in SPATIAL_METRIC_NAMES
            haskey(maps, m) || continue
            vals = filter(isfinite, vec(maps[m]))
            mdict[m] = isempty(vals) ?
                (; n = 0, mean = NaN, median = NaN, p10 = NaN, p90 = NaN, std = NaN) :
                (; n      = length(vals),
                   mean   = Float64(mean(vals)),
                   median = Float64(median(vals)),
                   p10    = Float64(quantile(vals, 0.10)),
                   p90    = Float64(quantile(vals, 0.90)),
                   std    = length(vals) > 1 ? Float64(std(vals)) : 0.0)
        end
        out[vname] = mdict
    end
    return out
end

"""
    write_spatial_metrics_to_csv(metrics, path) -> path

Write the aggregated [`spatial_metric_summary`](@ref) of the per-cell error maps
to a CSV with one row per `(variable, metric)` and columns
`variable,metric,n,mean,median,p10,p90,std`. A token-cheap, text-readable
companion to the full `spatial_metrics.nc` grid.
"""
function write_spatial_metrics_to_csv(metrics::Dict{String, Dict{String, Matrix{Float32}}},
                                      path::AbstractString)
    isempty(metrics) && throw(ArgumentError("metrics must not be empty"))
    summary = spatial_metric_summary(metrics)
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        println(io, "variable,metric,n,mean,median,p10,p90,std")
        for vname in sort(collect(keys(summary)))
            mdict = summary[vname]
            for m in SPATIAL_METRIC_NAMES
                haskey(mdict, m) || continue
                s = mdict[m]
                println(io, join((vname, m, s.n, s.mean, s.median, s.p10, s.p90, s.std), ","))
            end
        end
    end
    return path
end

"""
    kge_metrics(pred, truth) -> NamedTuple

Compute the Kling–Gupta efficiency decomposition and combined score for a
vectorised prediction/truth pair.
"""
function kge_metrics(pred::AbstractVector, truth::AbstractVector)
    length(pred) == length(truth) || throw(ArgumentError("pred and truth must have equal length"))
    p = Float32.(pred)
    t = Float32.(truth)
    mask = isfinite.(p) .& isfinite.(t)
    any(mask) || return (; kge = NaN32, r = NaN32, alpha = NaN32, beta = NaN32)
    p = p[mask]
    t = t[mask]

    μp = mean(p)
    μt = mean(t)
    σp = std(p)
    σt = std(t)
    if σt <= eps(Float32)
        α = NaN32
    else
        α = σp / σt
    end
    if abs(μt) <= eps(Float32)
        β = abs(μp) <= eps(Float32) ? 1.0f0 : NaN32
    else
        β = μp / μt
    end
    r = length(p) > 1 ? Float32(cor(p, t)) : 1.0f0
    if !isfinite(r)
        r = 0.0f0
    end
    if !isfinite(α)
        α = 1.0f0
    end
    if !isfinite(β)
        β = 1.0f0
    end
    kge = 1.0f0 - sqrt((r - 1.0f0)^2 + (α - 1.0f0)^2 + (β - 1.0f0)^2)
    return (; kge = Float32(kge), r = Float32(r), alpha = Float32(α), beta = Float32(β))
end

"""
    mae_metric(pred, truth) -> Float32

Mean absolute error over finite matched observation pairs.
"""
function mae_metric(pred::AbstractVector, truth::AbstractVector)
    length(pred) == length(truth) || throw(ArgumentError("pred and truth must have equal length"))
    p = Float32.(pred)
    t = Float32.(truth)
    mask = isfinite.(p) .& isfinite.(t)
    isempty(mask[mask]) && return NaN32
    return Float32(mean(abs, p[mask] .- t[mask]))
end

"""
    pbias(pred, truth) -> Float32

Percent bias, defined as 100 × (Σ(pred − truth)) / Σ(truth).
"""
function pbias(pred::AbstractVector, truth::AbstractVector)
    length(pred) == length(truth) || throw(ArgumentError("pred and truth must have equal length"))
    p = Float32.(pred)
    t = Float32.(truth)
    mask = isfinite.(p) .& isfinite.(t)
    isempty(mask[mask]) && return NaN32
    s_pred = sum(p[mask])
    s_true = sum(t[mask])
    abs(s_true) <= eps(Float32) && return NaN32
    return Float32(100f0 * (s_pred - s_true) / s_true)
end

"""
    event_peak_metrics(pred, truth; threshold = nothing) -> NamedTuple

Peak error and high-flow volume bias for event-based model selection.
"""
function event_peak_metrics(pred::AbstractVector, truth::AbstractVector;
                           threshold = nothing)
    length(pred) == length(truth) || throw(ArgumentError("pred and truth must have equal length"))
    p = Float32.(pred)
    t = Float32.(truth)
    mask = isfinite.(p) .& isfinite.(t)
    isempty(mask[mask]) && return (; peak_error = NaN32, peak_ratio = NaN32, fhv = NaN32)
    p = p[mask]
    t = t[mask]
    peak_pred = maximum(p)
    peak_true = maximum(t)
    peak_error = peak_pred - peak_true
    peak_ratio = peak_true > eps(Float32) ? peak_pred / peak_true : 1.0f0
    if isnothing(threshold)
        threshold = quantile(t, 0.9)
    end
    high_mask = t .>= threshold
    if any(high_mask)
        high_pred = sum(p[high_mask])
        high_true = sum(t[high_mask])
        fhv = abs(high_true) > eps(Float32) ? (high_pred - high_true) / high_true : 0.0f0
    else
        fhv = 0.0f0
    end
    return (; peak_error = Float32(peak_error), peak_ratio = Float32(peak_ratio), fhv = Float32(fhv))
end

"""
    event_detection_metrics(pred, truth; threshold = nothing) -> NamedTuple

Binary exceedance metrics for detection-style peak evaluation:
`pod`, `false_alarm_ratio`, and `csi`.
"""
function event_detection_metrics(pred::AbstractVector, truth::AbstractVector;
                                threshold = nothing)
    length(pred) == length(truth) || throw(ArgumentError("pred and truth must have equal length"))
    p = Float32.(pred)
    t = Float32.(truth)
    mask = isfinite.(p) .& isfinite.(t)
    isempty(mask[mask]) && return (; pod = NaN32, false_alarm_ratio = NaN32, csi = NaN32)
    p = p[mask]
    t = t[mask]
    if isnothing(threshold)
        threshold = quantile(t, 0.9)
    end
    pred_bin = p .>= threshold
    truth_bin = t .>= threshold
    tp = Int(sum(pred_bin .& truth_bin))
    fp = Int(sum(pred_bin .& .!truth_bin))
    fn = Int(sum(.!pred_bin .& truth_bin))
    pod = (tp + fn) > 0 ? tp / (tp + fn) : 0.0f0
    far = (tp + fp) > 0 ? fp / (tp + fp) : 0.0f0
    csi = (tp + fp + fn) > 0 ? tp / (tp + fp + fn) : 0.0f0
    return (; pod = Float32(pod), false_alarm_ratio = Float32(far), csi = Float32(csi))
end

"""
    river_q_performance_metrics(pred_q, true_q, upstream_area) -> NamedTuple

Tier-2 model-selection metrics (KGE + r/α/β, MAE, PBIAS, event peak error +
FHV) for a discharge (`river_q`) channel, computed both **pooled** (all nodes ×
timesteps together) and at the **outlet gauge** alone — the node with the
largest `upstream_area` (the same "most downstream active node" convention
used by [`plot_downstream_timeseries`](@ref)) — so a few large reaches don't
dominate the pooled numbers.

`pred_q`/`true_q` are `(n_nodes, T)` matrices (e.g. physical-unit discharge, as
returned by `evaluate_trajectory` for the q channel). `upstream_area` is the
same per-node value used to locate the outlet elsewhere (e.g.
`postscale["river_q"]`); `NaN` entries are ignored when finding the outlet.

Returns `(; pooled, gauge)`, where `pooled` is a `NamedTuple`
`(; kge, r, alpha, beta, mae, pbias, peak_error, peak_ratio, fhv)` over all
nodes/times, and `gauge` is the same plus `outlet_idx` (the node index used).
"""
function river_q_performance_metrics(pred_q::AbstractMatrix, true_q::AbstractMatrix,
                                    upstream_area::AbstractVector)
    size(pred_q) == size(true_q) || throw(ArgumentError("pred_q and true_q must have the same shape"))
    size(pred_q, 1) == length(upstream_area) ||
        throw(ArgumentError("upstream_area must have one entry per node (row) of pred_q/true_q"))

    function _one_gauge(p::AbstractVector, t::AbstractVector)
        k    = kge_metrics(p, t)
        peak = event_peak_metrics(p, t)
        (; kge = k.kge, r = k.r, alpha = k.alpha, beta = k.beta,
           mae = mae_metric(p, t), pbias = pbias(p, t),
           peak_error = peak.peak_error, peak_ratio = peak.peak_ratio, fhv = peak.fhv)
    end

    pooled = _one_gauge(vec(pred_q), vec(true_q))

    outlet_idx = argmax(i -> isnan(upstream_area[i]) ? -Inf : upstream_area[i],
                        1:length(upstream_area))
    gauge = merge((; outlet_idx),
                  _one_gauge(vec(pred_q[outlet_idx, :]), vec(true_q[outlet_idx, :])))

    return (; pooled, gauge)
end

# Ramp-rate class edges on g = (Qt − Qt-1)/max(Qt, eps): falling → sharp rise.
const RAMP_EDGES  = Float32[-Inf, -0.05, 0.05, 0.2, 0.4, 0.8, Inf]
const RAMP_LABELS = ["falling", "steady", "mild rise", "moderate rise",
                     "strong rise", "sharp rise (g≥0.8)"]

"""
    overprediction_vs_ramp(pred_grids, true_grids; qvar = "river_q",
                           eps = 1f-6, max_scatter = 200_000, seed = 1)
        -> NamedTuple

Test whether **discharge overprediction correlates with steep rises in Q**.

For every active river cell and timestep `t ≥ 2` it pairs the prediction error
`e = pred − truth` with the *true* normalised ramp rate
`g = (Qₜ − Qₜ₋₁) / max(Qₜ, eps)` (the same rise metric as
`scripts/oneoff/regime_analysis.jl`). Computed in a single streaming pass.

Returns a `NamedTuple`:
- `n`               : number of (cell, timestep) pairs
- `pearson_e_g`     : Pearson corr of `e` vs `g`
- `pearson_op_g`    : Pearson corr of overprediction `max(e,0)` vs `g`
- `spearman_e_g`    : Spearman corr of `e` vs `g` (on the scatter subsample)
- `bin_labels`, `bin_n`, `bin_mean_err`, `bin_mean_overpred`, `bin_frac_over`
                    : per ramp-class summaries (`RAMP_LABELS`)
- `scatter_g`, `scatter_e` : a random subsample (≤ `max_scatter`) for plotting
- `corr_map`        : `(nrows, ncols)` per-cell Pearson corr of `e` vs `g`
"""
function overprediction_vs_ramp(pred_grids ::Dict{String, Array{Float32,3}},
                                true_grids ::Dict{String, Array{Float32,3}};
                                qvar        ::String  = "river_q",
                                eps         ::Float32 = 1f-6,
                                max_scatter ::Int     = 200_000,
                                seed        ::Int     = 1)

    haskey(pred_grids, qvar) && haskey(true_grids, qvar) ||
        throw(ArgumentError("both grids must contain \"$qvar\""))
    pg = pred_grids[qvar]
    tg = true_grids[qvar]
    nrows, ncols, T = size(tg)

    nb = length(RAMP_LABELS)
    bin_n     = zeros(Int, nb)
    bin_serr  = zeros(Float64, nb)
    bin_sop   = zeros(Float64, nb)
    bin_nover = zeros(Int, nb)

    # Pearson accumulators (single pass).
    n = 0
    Se = 0.0; Sg = 0.0; See = 0.0; Sgg = 0.0; Seg = 0.0
    So = 0.0; Soo = 0.0; Sog = 0.0

    rng = Random.MersenneTwister(seed)
    scat_g = Float32[]; scat_e = Float32[]
    sizehint!(scat_g, min(max_scatter, 1024))
    sizehint!(scat_e, min(max_scatter, 1024))
    seen = 0  # for reservoir sampling

    corr_map = fill(NaN32, nrows, ncols)

    _bin(g) = begin
        b = 1
        @inbounds for k in 2:length(RAMP_EDGES)
            if g < RAMP_EDGES[k]; b = k - 1; break; end
        end
        b
    end

    @inbounds for j in 1:ncols, i in 1:nrows
        isnan(tg[i, j, 1]) && all(isnan, view(tg, i, j, :)) && continue

        # Per-cell Pearson accumulators for the corr map.
        cn = 0; ce = 0.0; cg = 0.0; cee = 0.0; cgg = 0.0; ceg = 0.0

        for t in 2:T
            tt  = tg[i, j, t];   pp  = pg[i, j, t]
            tp  = tg[i, j, t-1]
            (isfinite(tt) && isfinite(pp) && isfinite(tp)) || continue
            g = (tt - tp) / max(tt, eps)
            e = pp - tt
            o = e > 0f0 ? e : 0f0

            n += 1
            Se += e; Sg += g; See += e*e; Sgg += g*g; Seg += e*g
            So += o; Soo += o*o; Sog += o*g

            b = _bin(g)
            bin_n[b]    += 1
            bin_serr[b] += e
            bin_sop[b]  += o
            e > 0f0 && (bin_nover[b] += 1)

            cn += 1; ce += e; cg += g; cee += e*e; cgg += g*g; ceg += e*g

            # Reservoir sampling for the scatter subset.
            seen += 1
            if length(scat_g) < max_scatter
                push!(scat_g, Float32(g)); push!(scat_e, Float32(e))
            else
                r = rand(rng, 1:seen)
                if r <= max_scatter
                    scat_g[r] = Float32(g); scat_e[r] = Float32(e)
                end
            end
        end

        if cn >= 3
            cov  = ceg/cn - (ce/cn)*(cg/cn)
            ve   = cee/cn - (ce/cn)^2
            vg   = cgg/cn - (cg/cn)^2
            corr_map[i, j] = (ve > 0 && vg > 0) ? Float32(cov / sqrt(ve*vg)) : NaN32
        end
    end

    _pearson(sx, sy, sxx, syy, sxy, m) = begin
        m < 2 && return NaN32
        cov = sxy/m - (sx/m)*(sy/m)
        vx  = sxx/m - (sx/m)^2
        vy  = syy/m - (sy/m)^2
        (vx > 0 && vy > 0) ? Float32(cov / sqrt(vx*vy)) : NaN32
    end

    pearson_e_g  = _pearson(Se, Sg, See, Sgg, Seg, n)
    pearson_op_g = _pearson(So, Sg, Soo, Sgg, Sog, n)

    # Spearman on the subsample: Pearson of the rank-transformed vectors.
    spearman_e_g = if length(scat_g) >= 3
        rg = _tiedranks(scat_g); re = _tiedranks(scat_e)
        cor(rg, re) |> Float32
    else
        NaN32
    end

    bin_mean_err      = Float32[bin_n[b] > 0 ? Float32(bin_serr[b]/bin_n[b]) : NaN32 for b in 1:nb]
    bin_mean_overpred = Float32[bin_n[b] > 0 ? Float32(bin_sop[b]/bin_n[b])  : NaN32 for b in 1:nb]
    bin_frac_over     = Float32[bin_n[b] > 0 ? Float32(bin_nover[b]/bin_n[b]) : NaN32 for b in 1:nb]

    return (; n, pearson_e_g, pearson_op_g, spearman_e_g,
              bin_labels = RAMP_LABELS, bin_n, bin_mean_err, bin_mean_overpred,
              bin_frac_over, scatter_g = scat_g, scatter_e = scat_e, corr_map)
end

# Average (fractional) ranks with ties, for Spearman correlation.
function _tiedranks(x::AbstractVector)
    n = length(x)
    p = sortperm(x)
    r = Vector{Float64}(undef, n)
    i = 1
    @inbounds while i <= n
        j = i
        while j < n && x[p[j+1]] == x[p[i]]
            j += 1
        end
        avg = (i + j) / 2
        for k in i:j
            r[p[k]] = avg
        end
        i = j + 1
    end
    return r
end

# ---------------------------------------------------------------------------
# Layer-free kinematic-wave mass-balance residual (post-hoc)
# ---------------------------------------------------------------------------

"""
    mb_residual_diagnostics(q, h, inwater; edge_src, edge_tgt, wl, dt, θ = 1)
        -> NamedTuple

Layer-free, post-hoc kinematic-wave storage residual of *any* `(q, h)` trajectory,
in physical units, independent of whether the model that produced it had a
mass-balance layer. For every step `k → k+1` and node `i`

    r[i,k] = h[i,k+1] − h[i,k]
             − dt/wl[i] · ( θ·(U[i,k+1] + iw[i,k+1] − q[i,k+1])
                          + (1−θ)·(U[i,k]   + iw[i,k]   − q[i,k]) )

with `U[:,k] = Σ_{j→i} q[j,k]` the same-timestep sum of upstream discharge over the
routing edges (`edge_src[e] → edge_tgt[e]`) and `wl = w·l` the node channel area.
`θ = 1` is the fully-implicit scheme (the historical default of
[`ThetaKinematicWave`](@ref)); `r` is the *un-floored* residual, so a hard `h ≥ 0`
floor shows up as `r > 0` at dry nodes. `r ≈ 0` means the trajectory conserves
channel volume; applied to wflow's own output it gives the reference level the
data itself achieves.

Arguments (all physical units, time-aligned: column `k` is the same instant):
- `q`       : `(n_nodes, T)` discharge [m³/s].
- `h`       : `(n_nodes, T)` water depth [m].
- `inwater` : `(n_nodes, T)` lateral inflow [m³/s].
- `edge_src`, `edge_tgt` : routing edges over node indices (`prep.edge_src/edge_tgt`).
- `wl`      : length-`n_nodes` channel area `w·l` [m²] (`postscale["river_q"] ./
              postscale["river_h"]`); non-finite or non-positive entries give `NaN`.
- `dt`      : timestep [s].
- `θ`       : implicitness weight in `[0, 1]`.

Returns `(; residual, volume_residual, rms_node, n_valid_node, summary)`:
- `residual`        : `(n_nodes, T-1)` residual [m].
- `volume_residual` : length `T-1` network-integrated residual `Σ_i r·wl` [m³].
- `rms_node`        : per-node RMS residual over time [m] (`NaN` if no finite sample).
- `n_valid_node`    : per-node count of finite residual samples.
- `summary`         : scalars — `n` (finite samples), `bias`, `rms`, `median_abs`,
                      `p95_abs`, `max_abs` [m]; `rms_rel` (`rms` over the RMS of the
                      observed `Δh`); `volume_residual_rms` [m³] and
                      `volume_residual_cum` (summed over steps, [m³]).
"""
function mb_residual_diagnostics(q::AbstractMatrix, h::AbstractMatrix, inwater::AbstractMatrix;
                                 edge_src::AbstractVector{<:Integer},
                                 edge_tgt::AbstractVector{<:Integer},
                                 wl::AbstractVector,
                                 dt::Real,
                                 θ::Real = 1)
    n, T = size(q)
    size(h) == (n, T) || throw(ArgumentError("h has size $(size(h)), expected $((n, T))"))
    size(inwater) == (n, T) ||
        throw(ArgumentError("inwater has size $(size(inwater)), expected $((n, T))"))
    length(wl) == n || throw(ArgumentError("wl has length $(length(wl)), expected $n"))
    length(edge_src) == length(edge_tgt) ||
        throw(ArgumentError("edge_src and edge_tgt must have equal length"))
    T >= 2 || throw(ArgumentError("need at least 2 timesteps, got $T"))
    0 <= θ <= 1 || throw(ArgumentError("θ must lie in [0, 1], got $θ"))

    qf  = Float32.(q)
    hf  = Float32.(h)
    iwf = Float32.(inwater)
    θf  = Float32(θ)
    dtf = Float32(dt)

    # Same-timestep upstream sum  U = A·q,  A[i,j] = 1 iff j flows into i.
    A = sparse(Int.(edge_tgt), Int.(edge_src), ones(Float32, length(edge_src)), n, n)
    net = A * qf .+ iwf .- qf                       # (n, T): U + iw − q at each instant

    # dt / wl, NaN where the channel area is unusable.
    inv_wl = Float32[(isfinite(w) && w > 0) ? dtf / Float32(w) : NaN32 for w in wl]

    flux_dh = if θf == 1f0
        net[:, 2:T]
    else
        θf .* net[:, 2:T] .+ (1f0 - θf) .* net[:, 1:T-1]
    end
    dh_obs   = hf[:, 2:T] .- hf[:, 1:T-1]
    residual = dh_obs .- inv_wl .* flux_dh          # (n, T-1)

    wlf = Float32[(isfinite(w) && w > 0) ? Float32(w) : NaN32 for w in wl]
    volume_residual = Float32[
        let s = 0f0, any_ = false
            for i in 1:n
                r = residual[i, k]
                if isfinite(r) && isfinite(wlf[i])
                    s += r * wlf[i]; any_ = true
                end
            end
            any_ ? s : NaN32
        end for k in 1:T-1]

    rms_node = Vector{Float32}(undef, n)
    n_valid_node = Vector{Int}(undef, n)
    for i in 1:n
        vals = filter(isfinite, @view residual[i, :])
        n_valid_node[i] = length(vals)
        rms_node[i] = isempty(vals) ? NaN32 : Float32(sqrt(mean(abs2, vals)))
    end

    fin = filter(isfinite, vec(residual))
    fin_dh = filter(isfinite, vec(dh_obs))
    vfin = filter(isfinite, volume_residual)
    summary = if isempty(fin)
        (; n = 0, bias = NaN32, rms = NaN32, median_abs = NaN32, p95_abs = NaN32,
           max_abs = NaN32, rms_rel = NaN32,
           volume_residual_rms = NaN32, volume_residual_cum = NaN32)
    else
        rms = Float32(sqrt(mean(abs2, fin)))
        rms_dh = isempty(fin_dh) ? NaN32 : Float32(sqrt(mean(abs2, fin_dh)))
        absr = abs.(fin)
        (; n = length(fin),
           bias = Float32(mean(fin)),
           rms,
           median_abs = Float32(median(absr)),
           p95_abs = Float32(quantile(absr, 0.95)),
           max_abs = Float32(maximum(absr)),
           rms_rel = (isfinite(rms_dh) && rms_dh > 0f0) ? rms / rms_dh : NaN32,
           volume_residual_rms = isempty(vfin) ? NaN32 :
                                 Float32(sqrt(mean(abs2, vfin))),
           volume_residual_cum = isempty(vfin) ? NaN32 : Float32(sum(vfin)))
    end

    return (; residual, volume_residual, rms_node, n_valid_node, summary)
end

"""
    field_volume_bias(h_pred, h_true, wl) -> (; volume_pbias, volume_drift)

Formulation-independent domain water-volume bias of a predicted depth field against the
reference, from `(n_nodes, T)` depths `h_pred` / `h_true` [m] and the channel area per node
`wl = w·l` [m²]. With `V(t) = Σ_i h_i(t)·wl_i` over the nodes valid in both fields:

- `volume_pbias`: `100 · Σ_t (V_pred − V_true) / Σ_t V_true` [%];
- `volume_drift`: least-squares slope of `V_pred − V_true` against the step index [m³/step].

Same definitions as [`volume_budget_diagnostics`](@ref) but needs no mass-balance layer, so
it is defined for every model (the conservation companion to the stability headline).
`NaN32` where undefined.
"""
function field_volume_bias(h_pred::AbstractMatrix, h_true::AbstractMatrix, wl::AbstractVector)
    n, T = size(h_pred)
    size(h_true) == (n, T) ||
        throw(DimensionMismatch("h_pred $(size(h_pred)) and h_true $(size(h_true)) differ"))
    length(wl) == n ||
        throw(DimensionMismatch("wl has $(length(wl)) entries, expected $n"))
    v_pred = fill(NaN, T)
    v_true = fill(NaN, T)
    for t in 1:T
        sp = 0.0; st = 0.0; any_ = false
        for i in 1:n
            w = wl[i]; hp = h_pred[i, t]; ht = h_true[i, t]
            if isfinite(w) && w > 0 && isfinite(hp) && isfinite(ht)
                sp += Float64(hp) * w
                st += Float64(ht) * w
                any_ = true
            end
        end
        if any_
            v_pred[t] = sp
            v_true[t] = st
        end
    end
    ok = findall(isfinite, v_pred)
    isempty(ok) && return (; volume_pbias = NaN32, volume_drift = NaN32)
    dv    = v_pred[ok] .- v_true[ok]
    denom = sum(v_true[ok])
    pbias = abs(denom) > eps(Float32) ? Float32(100 * sum(dv) / denom) : NaN32
    drift = NaN32
    if length(ok) >= 2
        x  = Float64.(ok)
        xm = mean(x)
        d  = sum(abs2, x .- xm)
        d > 0 && (drift = Float32(sum((x .- xm) .* (dv .- mean(dv))) / d))
    end
    return (; volume_pbias = pbias, volume_drift = drift)
end
