import TOML
import Dates
using NCDatasets
using GraphNeuralNetworks
using CUDA

const SCENARIO_CONFIG_VERSION = 1

function _scenario_path(path::AbstractString, config_dir::AbstractString)
    isempty(path) && throw(ArgumentError("inference paths must not be empty"))
    return normpath(isabspath(path) ? path : joinpath(config_dir, path))
end

function _scenario_datetime(value, field::AbstractString)
    value isa AbstractString ||
        throw(ArgumentError("inference.$field must be an ISO timestamp string"))
    try
        return Dates.DateTime(value)
    catch
        throw(ArgumentError("inference.$field must be an ISO timestamp like 2025-01-01T00:00:00; got $(repr(value))"))
    end
end

const _SCENARIO_INFERENCE_KEYS = ("run_dir", "staticmaps", "forcing", "output_dir",
                                  "start", "end", "device", "spinup_days",
                                  "forcing_units", "schema", "workspace",
                                  "overwrite", "verify_checksums")
const _SCENARIO_SCENARIO_KEYS = ("lon_min", "lon_max", "lat_min", "lat_max",
                                 "manning_factor", "application")
const _SCENARIO_OUTPUT_FILES = ("scenario_pred.nc", "provenance.toml")

const _WORKSPACE_LAYOUT = """
<workspace>/
  model/                    exported trained run (export_inference_bundle)
    prep/preprocessed.jld2
    model/model.jld2
    model/model_settings.toml
    export.toml
  input/
    staticmaps.nc
    forcing.nc
  scenarios/<name>.toml     this config
  output/<name>/            created per run"""

function _strip_sep(p::AbstractString)
    s = rstrip(p, ['/', '\\'])
    return isempty(s) || endswith(s, ':') ? String(p) : String(s)
end

# Canonical form for containment checks: lexical normalization, then realpath of
# the longest existing prefix (resolves symlinks/junctions and short names).
function _canonical_path(path::AbstractString)
    p = _strip_sep(normpath(abspath(path)))
    rest = String[]
    while !ispath(p)
        parent = _strip_sep(dirname(p))
        parent == p && break
        pushfirst!(rest, basename(p))
        p = parent
    end
    base = p
    if ispath(p)
        base = try
            realpath(p)
        catch
            p
        end
    end
    return _strip_sep(normpath(joinpath(base, rest...)))
end

function _path_inside(path::AbstractString, root::AbstractString)
    a, r = _canonical_path(path), _canonical_path(root)
    if Sys.iswindows()
        a, r = lowercase(a), lowercase(r)
    end
    return a == r || startswith(a, joinpath(r, ""))
end

_scenario_bool(inf, key) = begin
    value = get(inf, key, false)
    value isa Bool || throw(ArgumentError("inference.$key must be true or false"))
    value
end

function _check_scenario_keys(parsed::AbstractDict)
    unknown = sort([k for k in keys(parsed) if !(k in ("inference", "scenario"))])
    isempty(unknown) ||
        throw(ArgumentError("config has unknown top-level entries $(join(repr.(unknown), ", ")); " *
                            "one scenario per config: only [inference] and [scenario] are allowed"))
    for (table, allowed) in (("inference", _SCENARIO_INFERENCE_KEYS),
                             ("scenario", _SCENARIO_SCENARIO_KEYS))
        haskey(parsed, table) || throw(ArgumentError("config is missing [$table]"))
        parsed[table] isa AbstractDict ||
            throw(ArgumentError("config must contain exactly one [$table] table " *
                                "(arrays of tables such as [[$table]] are not supported; one scenario per config)"))
        bad = sort([k for k in keys(parsed[table]) if !(k in allowed)])
        isempty(bad) ||
            throw(ArgumentError("[$table] has unknown keys $(join(repr.(bad), ", ")); " *
                                "allowed keys: $(join(allowed, ", "))"))
    end
end

# Workspace root: explicit `inference.workspace` (relative to the config dir), else
# the parent of a `scenarios/` directory holding the config; `nothing` = legacy mode.
function _scenario_workspace_root(inf, config_dir::AbstractString)
    if haskey(inf, "workspace")
        ws = inf["workspace"]
        ws isa AbstractString && !isempty(ws) ||
            throw(ArgumentError("inference.workspace must be a non-empty path string"))
        root = normpath(isabspath(ws) ? String(ws) : joinpath(config_dir, ws))
        isdir(root) ||
            throw(ArgumentError("inference.workspace is not a directory: $root"))
        return _strip_sep(root)
    end
    basename(_strip_sep(config_dir)) == "scenarios" || return nothing
    return _strip_sep(dirname(_strip_sep(config_dir)))
end

function _workspace_path(inf, key::AbstractString, default::AbstractString,
                         root::AbstractString)
    value = get(inf, key, nothing)
    if isnothing(value)
        return normpath(joinpath(root, default)), true
    end
    value isa AbstractString && !isempty(value) ||
        throw(ArgumentError("inference.$key must be a non-empty path string"))
    resolved = _strip_sep(normpath(isabspath(value) ? String(value) : joinpath(root, value)))
    _path_inside(resolved, root) ||
        throw(ArgumentError("inference.$key = $(repr(value)) resolves to $resolved, which is outside " *
                            "the workspace root $root; workspace paths must stay inside the root " *
                            "(relative paths resolve against the root)"))
    return resolved, false
end

function _workspace_missing(key, path, is_default, kind, root)
    what = is_default ? "default $key" : "inference.$key"
    return ArgumentError("workspace $root: $what is not a $kind: $path\n" *
                         "Expected workspace layout:\n$_WORKSPACE_LAYOUT")
end

"""
    parse_scenario_config(path) -> NamedTuple

Parse and validate the TOML configuration for a cold-start inference scenario.

Workspace mode (config inside a `scenarios/` directory, or `inference.workspace`
set): omitted paths default to the workspace layout, relative paths resolve
against the workspace root and every path must stay inside it. Legacy mode
(otherwise): `run_dir`, `staticmaps`, `forcing` and `output_dir` are required and
relative paths resolve against the config file's directory. See
`docs/INFERENCE_SCENARIO.md`.
"""
function parse_scenario_config(path::AbstractString)
    isfile(path) || throw(ArgumentError("inference config not found: $path"))
    config_dir = dirname(abspath(path))
    parsed = TOML.parsefile(path)
    _check_scenario_keys(parsed)
    inf, sc = parsed["inference"], parsed["scenario"]
    root = _scenario_workspace_root(inf, config_dir)
    if isnothing(root)
        mode = :legacy
        run_dir = _scenario_path(String(get(inf, "run_dir", "")), config_dir)
        staticmaps = _scenario_path(String(get(inf, "staticmaps", "")), config_dir)
        forcing = _scenario_path(String(get(inf, "forcing", "")), config_dir)
        output_dir = _scenario_path(String(get(inf, "output_dir", "")), config_dir)
        isdir(run_dir) || throw(ArgumentError("inference.run_dir is not a directory: $run_dir"))
        isfile(staticmaps) ||
            throw(ArgumentError("inference.staticmaps is not a file: $staticmaps"))
        isfile(forcing) ||
            throw(ArgumentError("inference.forcing is not a file: $forcing"))
    else
        mode = :workspace
        isdir(root) || throw(ArgumentError("workspace root is not a directory: $root"))
        stem = splitext(basename(path))[1]
        run_dir, d_run = _workspace_path(inf, "run_dir", "model", root)
        staticmaps, d_static = _workspace_path(inf, "staticmaps",
                                               joinpath("input", "staticmaps.nc"), root)
        forcing, d_forcing = _workspace_path(inf, "forcing", joinpath("input", "forcing.nc"), root)
        output_dir, _ = _workspace_path(inf, "output_dir", joinpath("output", stem), root)
        isdir(run_dir) || throw(_workspace_missing("run_dir", run_dir, d_run, "directory", root))
        isfile(staticmaps) ||
            throw(_workspace_missing("staticmaps", staticmaps, d_static, "file", root))
        isfile(forcing) || throw(_workspace_missing("forcing", forcing, d_forcing, "file", root))
    end
    (ispath(output_dir) && !isdir(output_dir)) &&
        throw(ArgumentError("inference.output_dir exists but is not a directory: $output_dir"))
    overwrite = _scenario_bool(inf, "overwrite")
    verify_checksums = _scenario_bool(inf, "verify_checksums")

    start = _scenario_datetime(get(inf, "start", nothing), "start")
    stop = _scenario_datetime(get(inf, "end", nothing), "end")
    start <= stop || throw(ArgumentError("inference.start must not be after inference.end"))
    device = Symbol(lowercase(String(get(inf, "device", "cpu"))))
    device in (:cpu, :gpu) ||
        throw(ArgumentError("inference.device must be \"cpu\" or \"gpu\""))
    spinup_days = Float64(get(inf, "spinup_days", 14))
    isfinite(spinup_days) && spinup_days >= 0 ||
        throw(ArgumentError("inference.spinup_days must be finite and non-negative"))
    spinup_days <= typemax(Int) / 86_400_000 ||
        throw(ArgumentError("inference.spinup_days is too large"))

    bounds = Float64[]
    for key in ("lon_min", "lon_max", "lat_min", "lat_max", "manning_factor")
        haskey(sc, key) || throw(ArgumentError("scenario.$key is required"))
        value = Float64(sc[key])
        isfinite(value) || throw(ArgumentError("scenario.$key must be finite"))
        push!(bounds, value)
    end
    lon_min, lon_max, lat_min, lat_max, factor = bounds
    -180 <= lon_min <= lon_max <= 180 ||
        throw(ArgumentError("scenario longitude bounds must satisfy -180 ≤ lon_min ≤ lon_max ≤ 180"))
    -90 <= lat_min <= lat_max <= 90 ||
        throw(ArgumentError("scenario latitude bounds must satisfy -90 ≤ lat_min ≤ lat_max ≤ 90"))
    factor > 0 || throw(ArgumentError("scenario.manning_factor must be positive"))
    application = String(get(sc, "application", "during_spinup"))
    application in ("during_spinup", "output_window") ||
        throw(ArgumentError("scenario.application must be \"during_spinup\" or \"output_window\""))

    schema = get(inf, "schema", nothing)
    base_dir = mode == :workspace ? root : config_dir
    schema = isnothing(schema) ? nothing :
             (isabspath(String(schema)) ? String(schema) :
              (isfile(joinpath(base_dir, String(schema))) ?
               joinpath(base_dir, String(schema)) : String(schema)))
    if mode == :workspace && !isnothing(schema) && isfile(schema) &&
       !_path_inside(schema, root)
        throw(ArgumentError("inference.schema resolves to $schema, which is outside the workspace root $root"))
    end
    declared_units = get(inf, "forcing_units", nothing)
    !isnothing(declared_units) && !(declared_units isa AbstractString) &&
        throw(ArgumentError("inference.forcing_units must be a string when provided"))
    return (; run_dir, staticmaps, forcing, output_dir, start, stop, device,
            spinup_days, schema, declared_units,
            lon_min, lon_max, lat_min, lat_max, factor, application,
            config_file = abspath(path), mode, workspace_root = root,
            overwrite, verify_checksums, config_contents = parsed)
end

function _load_scenario_prep(run_dir::AbstractString)
    prep_file = joinpath(run_dir, "prep", "preprocessed.jld2")
    isfile(prep_file) ||
        throw(ArgumentError("trained run is missing preprocessing artifact: $prep_file"))
    prep_data = JLD2.load(prep_file)
    version = get(prep_data, "prep_schema", nothing)
    version == PREP_SCHEMA_VERSION ||
        throw(ArgumentError("$prep_file has prep_schema $(repr(version)); this code requires $PREP_SCHEMA_VERSION"))
    required = ("wflow_schema", "domain", "dt", "times", "n_nodes", "edge_src",
                "edge_tgt", "grid", "norm_stats", "postscale", "static_arr")
    missing = filter(k -> !haskey(prep_data, k), required)
    isempty(missing) ||
        throw(ArgumentError("$prep_file is incomplete; missing artifact fields: $(join(missing, ", "))"))
    # Training/validation datasets are deliberately not loaded: arbitrary forcing-only
    # inference must not depend on reference states or the split files.
    dataset = (train = Any[], val = Any[], test = Any[])
    return PrepBundle(prep_data["prep_schema"], prep_data["wflow_schema"],
                      prep_data["domain"], get(prep_data, "staticmaps_file", ""),
                      get(prep_data, "output_file", ""), get(prep_data, "train_frac", 0.0),
                      get(prep_data, "val_frac", 0.0), get(prep_data, "nhorizon", 1),
                      prep_data["dt"], prep_data["times"], prep_data["n_nodes"],
                      prep_data["edge_src"], prep_data["edge_tgt"], prep_data["grid"],
                      prep_data["norm_stats"], prep_data["postscale"],
                      prep_data["static_arr"], get(prep_data, "peak_stats", nothing), dataset)
end

_axis_tag(name, attrs) = begin
    standard = lowercase(String(get(attrs, "standard_name", "")))
    units = lowercase(replace(String(get(attrs, "units", "")), " " => ""))
    lowered = lowercase(String(name))
    lon_units = units in ("degree_east", "degrees_east", "degree_e", "degrees_e")
    lat_units = units in ("degree_north", "degrees_north", "degree_n", "degrees_n")
    if (standard == "longitude" && (isempty(units) || lon_units)) || lon_units
        :longitude
    elseif (standard == "latitude" && (isempty(units) || lat_units)) || lat_units
        :latitude
    elseif isempty(units) && isempty(standard) && lowered in ("lon", "longitude")
        :longitude
    elseif isempty(units) && isempty(standard) && lowered in ("lat", "latitude")
        :latitude
    else
        :unknown
    end
end

"""
    _scenario_grid(staticmaps_file, schema, prep; training_grid = nothing)

Validate the input grid against the trained mapping/topology and return its
coordinates. Input lon/lat are compared with `training_grid` (`(; lon, lat)` stored
by [`export_inference_bundle`](@ref)) when given, else with `prep.staticmaps_file`
when that file still exists; `training_grid_checked` records whether either ran.
"""
function _scenario_grid(staticmaps_file::AbstractString, schema::WflowSchema, prep::PrepBundle;
                        training_grid = nothing)
    raw_src, raw_tgt = ldd_to_graph(String(staticmaps_file), prep.domain, schema)
    info = NCDataset(staticmaps_file, "r") do ds
        haskey(ds, schema.ldd_var) ||
            throw(ArgumentError("grid file is missing LDD variable $(repr(schema.ldd_var))"))
        haskey(ds, schema.mask_var) ||
            throw(ArgumentError("grid file is missing river mask $(repr(schema.mask_var))"))
        ldd = ds[schema.ldd_var]
        dims = dimnames(ldd)
        length(dims) == 2 ||
            throw(ArgumentError("grid LDD must be two-dimensional; got dimensions $dims"))
        coord_axes = map(dims) do dim
            haskey(ds, dim) || throw(ArgumentError("grid coordinate variable $(repr(dim)) is missing"))
            cv = ds[dim]
            tag = _axis_tag(dim, cv.attrib)
            tag == :unknown &&
                throw(ArgumentError("grid coordinate $(repr(dim)) has no geographic latitude/longitude metadata"))
            values = Float64.(cv[:])
            all(isfinite, values) ||
                throw(ArgumentError("grid coordinate $(repr(dim)) contains non-finite values"))
            (tag = tag, values = values)
        end
        coord_axes[1].tag == :longitude && coord_axes[2].tag == :latitude ||
            throw(ArgumentError("grid axes must be ordered (longitude, latitude), as required by the saved node mapping"))
        all(x -> -180.0001 <= x <= 360.0001, coord_axes[1].values) ||
            throw(ArgumentError("grid longitude coordinates are outside geographic longitude ranges; projected grids are not supported"))
        all(x -> -90.0001 <= x <= 90.0001, coord_axes[2].values) ||
            throw(ArgumentError("grid latitude coordinates are outside [-90, 90]; projected grids are not supported"))
        mask = ds[schema.mask_var][:, :]
        size(mask) == size(ldd) ||
            throw(ArgumentError("river mask and LDD grid dimensions differ"))
        node_ids = sort([((c - 1) * size(mask, 1) + r)
                         for c in Base.axes(mask, 2), r in Base.axes(mask, 1)
                         if !ismissing(mask[r, c]) && mask[r, c] != 0])
        (nrows = size(mask, 1), ncols = size(mask, 2),
         lon = coord_axes[1].values, lat = coord_axes[2].values, node_ids = node_ids,
         training_grid_checked = false)
    end

    info.nrows == prep.grid.nrows && info.ncols == prep.grid.ncols ||
        throw(ArgumentError("input grid size ($(info.nrows), $(info.ncols)) does not match trained mapping " *
                            "($(prep.grid.nrows), $(prep.grid.ncols))"))
    rows = [(id - 1) % info.nrows + 1 for id in info.node_ids]
    cols = [(id - 1) ÷ info.nrows + 1 for id in info.node_ids]
    rows == prep.grid.rows && cols == prep.grid.cols ||
        throw(ArgumentError("input river mask/node-to-grid mapping differs from the trained run"))
    length(info.node_ids) == prep.n_nodes ||
        throw(ArgumentError("input grid has $(length(info.node_ids)) river nodes; trained model expects $(prep.n_nodes)"))

    id_to_idx = Dict(id => i for (i, id) in enumerate(info.node_ids))
    src = [id_to_idx[x] for x in raw_src]
    tgt = [id_to_idx[x] for x in raw_tgt]
    src == prep.edge_src && tgt == prep.edge_tgt ||
        throw(ArgumentError("input LDD topology differs from the topology saved with the trained model"))
    if !isnothing(training_grid)
        length(training_grid.lon) == info.nrows && length(training_grid.lat) == info.ncols &&
        isapprox(info.lon, training_grid.lon; rtol = 1e-6, atol = 1e-8) &&
        isapprox(info.lat, training_grid.lat; rtol = 1e-6, atol = 1e-8) ||
            throw(ArgumentError("input grid longitude/latitude coordinates differ from the training grid stored in the exported bundle"))
        info = merge(info, (training_grid_checked = true,))
    elseif !isempty(prep.staticmaps_file) && isfile(prep.staticmaps_file)
        if abspath(prep.staticmaps_file) != abspath(staticmaps_file)
            ref_lon, ref_lat = NCDataset(prep.staticmaps_file, "r") do ds
                ref_dims = dimnames(ds[schema.ldd_var])
                length(ref_dims) == 2 ||
                    throw(ArgumentError("training staticmaps LDD does not have two dimensions"))
                Float64.(ds[ref_dims[1]][:]), Float64.(ds[ref_dims[2]][:])
            end
            isapprox(info.lon, ref_lon; rtol = 1e-6, atol = 1e-8) &&
            isapprox(info.lat, ref_lat; rtol = 1e-6, atol = 1e-8) ||
                throw(ArgumentError("input grid longitude/latitude coordinates differ from the training staticmaps"))
        end
        info = merge(info, (training_grid_checked = true,))
    end
    return info
end

function _same_axis(a::AbstractVector, b::AbstractVector)
    length(a) == length(b) || return :different
    isapprox(a, b; rtol = 1e-6, atol = 1e-8) && return :same
    isapprox(a, reverse(b); rtol = 1e-6, atol = 1e-8) && return :reversed
    return :different
end

function _units_key(units)
    s = lowercase(strip(String(units)))
    s = replace(s, "⁻¹" => "-1", "−1" => "-1", "³" => "3",
                " " => "", "^" => "", "**" => "")
    s = replace(s, "seconds" => "s", "second" => "s", "sec" => "s")
    s = replace(s, "per" => "/")
    return s
end

function _validate_inwater_units(raw_units, declared_units)
    units = isnothing(raw_units) || isempty(strip(String(raw_units))) ? declared_units : raw_units
    isnothing(units) &&
        throw(ArgumentError("forcing variable has no units metadata; set inference.forcing_units explicitly (expected m^3 s^-1)"))
    key = _units_key(units)
    key in ("m3/s", "m3s-1", "m3s^-1", "m3s−1") ||
        throw(ArgumentError("river_inwater units $(repr(units)) are unsupported; expected cubic metres per second (m^3 s^-1)"))
    if !isnothing(raw_units) && !isnothing(declared_units) &&
       _units_key(raw_units) != _units_key(declared_units)
        throw(ArgumentError("inference.forcing_units $(repr(declared_units)) conflicts with NetCDF units $(repr(raw_units))"))
    end
    return String(units)
end

function _read_scenario_forcing(path::AbstractString, schema::WflowSchema,
                                prep::PrepBundle, grid_info, declared_units, config)
    forcing_pairs = filter(p -> p.second.source == :output, schema.forcing_vars)
    length(forcing_pairs) == 1 ||
        throw(ArgumentError("scenario inference currently requires exactly one output-sourced forcing; found $(length(forcing_pairs))"))
    forcing_name = first(forcing_pairs).first
    forcing_name == "river_inwater" ||
        throw(ArgumentError("scenario inference supports river_inwater forcing, not $(repr(forcing_name))"))
    nc_name = first(forcing_pairs).second.ncdf_name
    @info "Checking scenario forcing coordinates and full time axis" path
    NCDataset(path, "r") do ds
        haskey(ds, nc_name) ||
            throw(ArgumentError("forcing file is missing required variable $(repr(nc_name))"))
        haskey(ds, "time") || throw(ArgumentError("forcing file is missing the time coordinate"))
        var = ds[nc_name]
        dims = collect(dimnames(var))
        length(dims) == 3 ||
            throw(ArgumentError("$nc_name must have two spatial dimensions and time; got $dims"))
        t_idx = findfirst(d -> lowercase(String(d)) == "time", dims)
        isnothing(t_idx) && throw(ArgumentError("$nc_name has no time dimension"))
        space_idx = filter(!=(t_idx), 1:3)
        coords = map(space_idx) do i
            dim = dims[i]
            haskey(ds, dim) || throw(ArgumentError("forcing coordinate $(repr(dim)) is missing"))
            cv = ds[dim]
            (index = i, tag = _axis_tag(dim, cv.attrib), values = Float64.(cv[:]))
        end
        length(filter(c -> c.tag == :longitude, coords)) == 1 &&
        length(filter(c -> c.tag == :latitude, coords)) == 1 ||
            throw(ArgumentError("forcing spatial coordinates must identify one longitude and one latitude axis"))
        lon_axis = only(filter(c -> c.tag == :longitude, coords))
        lat_axis = only(filter(c -> c.tag == :latitude, coords))
        lon_alignment = _same_axis(lon_axis.values, grid_info.lon)
        lat_alignment = _same_axis(lat_axis.values, grid_info.lat)
        lon_alignment != :different && lat_alignment != :different ||
            throw(ArgumentError("forcing coordinates do not match the input staticmaps grid"))
        times = collect(ds["time"][:])
        all(t -> t isa Dates.DateTime, times) ||
            throw(ArgumentError("forcing time coordinate must decode to CF DateTime values"))
        length(times) >= 1 || throw(ArgumentError("forcing time coordinate is empty"))
        all(diff(Dates.value.(times)) .> 0) ||
            throw(ArgumentError("forcing timestamps must be strictly increasing"))
        time_axis = _validate_scenario_time_axis(times, prep, config)
        size(var, t_idx) == length(times) ||
            throw(ArgumentError("forcing variable time dimension does not match the time coordinate"))
        raw_units = get(var.attrib, "units", get(var.attrib, "unit", nothing))
        units = _validate_inwater_units(raw_units, declared_units)

        selected = time_axis.init_i:time_axis.end_i
        selected_times = times[selected]
        rows = lon_alignment == :reversed ?
               length(lon_axis.values) .+ 1 .- prep.grid.rows : prep.grid.rows
        cols = lat_alignment == :reversed ?
               length(lat_axis.values) .+ 1 .- prep.grid.cols : prep.grid.cols
        row_span = minimum(rows):maximum(rows)
        col_span = minimum(cols):maximum(cols)
        vals = Matrix{Float32}(undef, prep.n_nodes, length(selected))
        @info "Loading scenario forcing window (including spin-up)" first_time=first(selected_times) last_time=last(selected_times) frames=length(selected) total_frames=length(times) nodes=prep.n_nodes
        progress_every = max(1, cld(length(selected), 10))
        for (t, source_t) in enumerate(selected)
            # Keep singleton dimensions, stream one spatial slab, and permute lazily.
            # Rollout advances length(selected)-1 intervals; its final t+1 is end,
            # so no sample after the requested end is needed.
            indices = ntuple(3) do dim
                dim == t_idx ? (source_t:source_t) :
                dim == lon_axis.index ? row_span : col_span
            end
            raw = var[indices...]
            ordered = PermutedDimsArray(raw, (lon_axis.index, lat_axis.index, t_idx))
            for (i, (r, c)) in enumerate(zip(rows, cols))
                x = ordered[r - first(row_span) + 1, c - first(col_span) + 1, 1]
                (ismissing(x) || !isfinite(x)) &&
                    throw(ArgumentError("forcing $nc_name contains missing/non-finite data at node $i, time $(selected_times[t])"))
                vals[i, t] = Float32(x)
            end
            if t % progress_every == 0 || t == length(selected)
                @info "Scenario forcing load progress" loaded_frames=t frames=length(selected)
            end
        end
        local_axis = merge(time_axis, (; init_i = 1,
                                        start_i = time_axis.start_i - first(selected) + 1,
                                        end_i = length(selected)))
        return (; times = selected_times, values = vals, units, time_axis = local_axis)
    end
end

function _scenario_norm_vec(x, n::Int, name::AbstractString)
    v = x isa AbstractVector ? Float32.(x) : fill(Float32(x), n)
    length(v) == n ||
        throw(ArgumentError("saved normalization statistic $name has length $(length(v)); expected $n"))
    all(isfinite, v) || throw(ArgumentError("saved normalization statistic $name contains non-finite values"))
    return v
end

function _scenario_state0(prep::PrepBundle)
    n = prep.n_nodes
    size(prep.static_arr, 2) == n ||
        throw(ArgumentError("saved static feature array does not match saved node count"))
    state_vars = DOMAIN_VARS[prep.domain]["state"]
    state = Matrix{Float32}(undef, length(state_vars), n)
    for (i, name) in enumerate(state_vars)
        haskey(prep.norm_stats, name) ||
            throw(ArgumentError("trained run has no normalization for state $name"))
        μ = _scenario_norm_vec(prep.norm_stats[name].mean, n, "$name.mean")
        σ = _scenario_norm_vec(prep.norm_stats[name].std, n, "$name.std")
        all(>(0f0), σ) || throw(ArgumentError("saved $name standard deviations must be positive"))
        haskey(prep.postscale, name) ||
            throw(ArgumentError("trained run has no physical postscale for state $name"))
        length(prep.postscale[name]) == n ||
            throw(ArgumentError("saved $name postscale does not match node count"))
        all(x -> isfinite(x) && x > 0, prep.postscale[name]) ||
            throw(ArgumentError("saved $name physical postscale must be finite and positive"))
        # A physical zero is first undone through the saved preprocessing scale,
        # then transformed with the original training affine normalization.
        state[i, :] .= (0f0 ./ prep.postscale[name] .- μ) ./ σ
    end
    return state
end

function _scenario_forcing_norm(prep::PrepBundle, forcing::AbstractMatrix)
    name = "river_inwater"
    haskey(prep.norm_stats, name) ||
        throw(ArgumentError("trained run has no normalization for $name"))
    haskey(prep.postscale, name) ||
        throw(ArgumentError("trained run has no physical postscale for $name"))
    n, nt = size(forcing)
    scale = prep.postscale[name]
    length(scale) == n && all(x -> isfinite(x) && x > 0, scale) ||
        throw(ArgumentError("saved $name postscale is missing, invalid, or incompatible"))
    μ = _scenario_norm_vec(prep.norm_stats[name].mean, n, "$name.mean")
    σ = _scenario_norm_vec(prep.norm_stats[name].std, n, "$name.std")
    all(>(0f0), σ) || throw(ArgumentError("saved $name standard deviations must be positive"))
    normed = similar(forcing, Float32)
    for t in 1:nt
        @views normed[:, t] .= (forcing[:, t] ./ scale .- μ) ./ σ
    end
    return reshape(normed, 1, n, nt)
end

function _scenario_static(prep::PrepBundle, grid_info, config)
    static = copy(prep.static_arr)
    names = DOMAIN_VARS[prep.domain]["static"]
    row = findfirst(==("river_manning_n"), names)
    isnothing(row) &&
        throw(ArgumentError("trained static feature list has no river_manning_n"))
    row <= size(static, 1) ||
        throw(ArgumentError("saved static array has no river_manning_n feature"))
    haskey(prep.norm_stats, "river_manning_n") ||
        throw(ArgumentError("trained run has no normalization for river_manning_n"))
    stats = prep.norm_stats["river_manning_n"]
    μ = Float32(stats.mean)
    σ = Float32(stats.std)
    isfinite(μ) && isfinite(σ) && σ > 0 ||
        throw(ArgumentError("saved Manning normalization statistics are invalid"))
    physical = Float32.(view(static, row, :) .* σ .+ μ)
    all(x -> isfinite(x) && x > 0, physical) ||
        throw(ArgumentError("saved baseline Manning roughness contains non-positive or non-finite values"))

    selected = Int[]
    for node in 1:prep.n_nodes
        lon = grid_info.lon[prep.grid.rows[node]]
        lat = grid_info.lat[prep.grid.cols[node]]
        # Convert 0–360 coordinate data to the conventional longitude interval
        # used by the configuration while preserving the original grid.
        lon = lon > 180 ? lon - 360 : lon
        config.lon_min <= lon <= config.lon_max &&
        config.lat_min <= lat <= config.lat_max && push!(selected, node)
    end
    isempty(selected) &&
        throw(ArgumentError("scenario bounding box selects no river nodes on the input grid"))

    if config.factor != 1
        factor = Float32(config.factor)
        isfinite(factor) && factor > 0 ||
            throw(ArgumentError("scenario.manning_factor cannot be represented as a positive Float32 value"))
        physical[selected] .*= factor
        all(x -> isfinite(x) && x > 0, physical[selected]) ||
            throw(ArgumentError("scenario factor produces non-positive or non-finite Manning roughness"))
        static[row, selected] .= (physical[selected] .- μ) ./ σ
    end
    return static, length(selected)
end

function _validate_scenario_time_axis(times, prep::PrepBundle, config)
    dt_ms = round(Int, Float64(prep.dt) * 1000)
    dt_ms > 0 || throw(ArgumentError("trained run has an invalid timestep $(prep.dt) seconds"))
    all(t -> t isa Dates.DateTime, times) ||
        throw(ArgumentError("forcing timestamps must be DateTime values"))
    all(Dates.value(times[i + 1] - times[i]) == dt_ms for i in 1:length(times)-1) ||
        throw(ArgumentError("forcing timestamps are not regularly spaced at the trained timestep ($(prep.dt) seconds)"))
    requested_dt_ms = round(Int, config.spinup_days * 86_400_000)
    n_spin = round(Int, requested_dt_ms / dt_ms)
    abs(n_spin * dt_ms - requested_dt_ms) <= 1 ||
        throw(ArgumentError("spinup_days is not an integer multiple of the trained timestep"))
    start_i = findfirst(==(config.start), times)
    end_i = findfirst(==(config.stop), times)
    isnothing(start_i) &&
        throw(ArgumentError("forcing does not contain requested start timestamp $(config.start)"))
    isnothing(end_i) &&
        throw(ArgumentError("forcing does not contain requested end timestamp $(config.stop)"))
    start_i <= end_i ||
        throw(ArgumentError("forcing end timestamp precedes start timestamp"))
    init_i = start_i - n_spin
    init_i >= 1 ||
        throw(ArgumentError("forcing coverage does not include spin-up start " *
                            "$(config.start - Dates.Millisecond(requested_dt_ms))"))
    return (; init_i, start_i, end_i, n_spin, dt_ms)
end

function _scenario_roll(model, g0, static, forcing, initial_state, device)
    size(forcing, 3) <= 1 && return Array{Float32}(undef, size(initial_state, 1),
                                                   size(initial_state, 2), 0)
    @info "Starting scenario rollout (first model call may compile)" steps=size(forcing, 3)-1 device
    return rollout(model, g0, static, forcing;
                   device, timesteps = size(forcing, 3) - 1, initial_state)
end

function _scenario_physical_states(states, prep::PrepBundle)
    out = copy(states)
    for (i, name) in enumerate(DOMAIN_VARS[prep.domain]["state"])
        μ = _scenario_norm_vec(prep.norm_stats[name].mean, prep.n_nodes, "$name.mean")
        σ = _scenario_norm_vec(prep.norm_stats[name].std, prep.n_nodes, "$name.std")
        scale = prep.postscale[name]
        @views out[i, :, :] .= (out[i, :, :] .* σ .+ μ) .* scale
    end
    return out
end

function _check_scenario_output(config)
    existing = [f for f in _SCENARIO_OUTPUT_FILES if ispath(joinpath(config.output_dir, f))]
    isempty(existing) || get(config, :overwrite, false) ||
        throw(ArgumentError("output directory $(config.output_dir) already contains " *
                            "$(join(existing, " and ")); set `overwrite = true` in [inference] " *
                            "to replace them, or choose another output_dir / config name"))
    return nothing
end

# Map files recorded in export.toml (paths relative to the export workspace) to the
# files this run uses, compare sizes and optionally SHA-256 (streamed).
function _scenario_export_inputs(config, export_meta)
    isnothing(export_meta) && return nothing
    verify = get(config, :verify_checksums, false)
    entries = Dict{String,Any}()
    mismatches = String[]
    for f in export_meta.files
        rel = String(f["path"])
        current = rel == "input/staticmaps.nc" ? config.staticmaps :
                  rel == "input/forcing.nc" ? config.forcing :
                  startswith(rel, "model/") ?
                  joinpath(config.run_dir, split(rel[length("model/")+1:end], '/')...) :
                  nothing
        isnothing(current) && continue
        exists = isfile(current)
        size_now = exists ? filesize(current) : -1
        entry = Dict{String,Any}("current_path" => current,
                                 "recorded_size" => f["size"],
                                 "recorded_sha256" => f["sha256"],
                                 "current_size" => size_now,
                                 "size_matches" => size_now == f["size"])
        if verify
            if exists
                @info "Verifying checksum against export.toml" file = current size_bytes = size_now
                _, sha = _sha256_file(current)
                entry["current_sha256"] = sha
                entry["sha256_matches"] = sha == f["sha256"]
                sha == f["sha256"] || push!(mismatches, "$rel ($current): sha256 $sha != recorded $(f["sha256"])")
            else
                entry["sha256_matches"] = false
                push!(mismatches, "$rel: file not found at $current")
            end
        end
        entries[rel] = entry
    end
    isempty(mismatches) ||
        throw(ArgumentError("verify_checksums: files differ from $(export_meta.file):\n  " *
                            join(mismatches, "\n  ")))
    return entries
end

"""
    inference_scenario(config) -> NamedTuple

Run one cold-start, forcing-only Manning scenario from a saved training run.
This operation loads no training/validation split data and never starts a
baseline run. Refuses to replace existing outputs unless `config.overwrite`.
"""
function inference_scenario(config::NamedTuple)
    _check_scenario_output(config)
    export_meta = _load_export_metadata(config.run_dir)
    get(config, :verify_checksums, false) && isnothing(export_meta) &&
        throw(ArgumentError("verify_checksums = true requires $(joinpath(config.run_dir, "export.toml")) " *
                            "(written by export_inference_bundle)"))
    export_inputs = _scenario_export_inputs(config, export_meta)
    @info "Loading saved scenario preprocessing artifacts" run_dir=config.run_dir
    prep = _load_scenario_prep(config.run_dir)
    prep.domain == "river" ||
        throw(ArgumentError("Manning scenario inference requires a river-domain trained run"))
    model_dir = joinpath(config.run_dir, "model")
    settings_file = joinpath(model_dir, "model_settings.toml")
    isfile(settings_file) ||
        throw(ArgumentError("trained run is missing model settings: $settings_file"))
    ms = load_model_settings(settings_file)
    ms.domain == prep.domain ||
        throw(ArgumentError("model settings domain $(repr(ms.domain)) does not match saved preprocessing domain $(repr(prep.domain))"))
    schema_name = !isnothing(config.schema) ? config.schema :
                  !isnothing(export_meta) && !isnothing(export_meta.schema_file) ?
                  export_meta.schema_file : prep.wflow_schema
    schema = load_schema(String(schema_name))
    logical_names(schema.state_vars) == DOMAIN_VARS[prep.domain]["state"] ||
        throw(ArgumentError("selected Wflow schema state variables do not match the trained model"))
    logical_names(schema.forcing_vars) == DOMAIN_VARS[prep.domain]["forcing"] ||
        throw(ArgumentError("selected Wflow schema forcing variables do not match the trained model"))
    logical_names(schema.static_vars) == DOMAIN_VARS[prep.domain]["static"] ||
        throw(ArgumentError("selected Wflow schema static variables do not match the trained model"))

    grid_info = _scenario_grid(config.staticmaps, schema, prep;
                               training_grid = isnothing(export_meta) ? nothing :
                                               export_meta.training_grid)
    forcing = _read_scenario_forcing(config.forcing, schema, prep, grid_info,
                                     config.declared_units, config)
    time_axis = forcing.time_axis
    if config.device == :gpu && !CUDA.functional()
        throw(ArgumentError("GPU was explicitly requested, but CUDA is unavailable or not functional. " *
                            "Check NVIDIA drivers, Container Toolkit and Docker GPU access; no CPU fallback is attempted."))
    end
    @info "Loading trained scenario model" model_dir
    model = load_model(prep, ms, model_dir)
    initial_state = _scenario_state0(prep)
    static_scenario, n_affected = _scenario_static(prep, grid_info, config)
    static_baseline = copy(prep.static_arr)
    forcing_norm = _scenario_forcing_norm(prep, forcing.values)
    selected_forcing = @view forcing_norm[:, :, time_axis.init_i:time_axis.end_i]
    n_outputs = time_axis.end_i - time_axis.start_i + 1
    g0 = GNNGraph(prep.edge_src, prep.edge_tgt; num_nodes = prep.n_nodes,
                  ndata = (state = initial_state,
                           forcing = forcing_norm[:, :, time_axis.init_i]))

    if config.application == "during_spinup"
        predicted = _scenario_roll(model, g0, static_scenario, selected_forcing,
                                   initial_state, config.device)
        if time_axis.n_spin == 0
            normalized = cat(reshape(initial_state, size(initial_state, 1),
                                     size(initial_state, 2), 1),
                             predicted[:, :, 1:n_outputs-1]; dims = 3)
        else
            first = time_axis.n_spin
            normalized = predicted[:, :, first:first+n_outputs-1]
        end
    else
        baseline_states = _scenario_roll(model, g0, static_baseline,
                                         @view(selected_forcing[:, :, 1:time_axis.n_spin+1]),
                                         initial_state, config.device)
        at_start = time_axis.n_spin == 0 ? initial_state :
                   baseline_states[:, :, end]
        scenario_g0 = GNNGraph(prep.edge_src, prep.edge_tgt; num_nodes = prep.n_nodes,
                               ndata = (state = at_start,
                                        forcing = forcing_norm[:, :, time_axis.start_i]))
        future_forcing = @view(forcing_norm[:, :, time_axis.start_i:time_axis.end_i])
        future = _scenario_roll(model, scenario_g0, static_scenario,
                                future_forcing, at_start, config.device)
        normalized = cat(reshape(at_start, size(at_start, 1), size(at_start, 2), 1),
                         future; dims = 3)
    end
    size(normalized, 3) == n_outputs ||
        throw(ArgumentError("internal rollout alignment produced $(size(normalized, 3)) frames; expected $n_outputs"))
    physical = _scenario_physical_states(normalized, prep)
    grids = regrid(physical, prep.grid, prep.domain)
    timestamps = forcing.times[time_axis.start_i:time_axis.end_i]
    mkpath(config.output_dir)
    output_file = joinpath(config.output_dir, "scenario_pred.nc")
    provenance_file = joinpath(config.output_dir, "provenance.toml")
    # Re-check: another run may have written here meanwhile; overwrite replaces.
    _check_scenario_output(config)
    rm(output_file; force = true)
    rm(provenance_file; force = true)
    @info "Writing scenario predictions" output_file frames=n_outputs
    write_regrid_to_netcdf(grids, config.staticmaps, timestamps, output_file; schema)

    provenance = Dict{String,Any}(
        "config_version" => SCENARIO_CONFIG_VERSION,
        "prep_schema_version" => prep.prep_schema,
        "config_file" => config.config_file,
        "mode" => String(get(config, :mode, :legacy)),
        "overwrite" => get(config, :overwrite, false),
        "verify_checksums" => get(config, :verify_checksums, false),
        "run_dir" => config.run_dir,
        "model_weights" => joinpath(model_dir, "model.jld2"),
        "model_settings" => settings_file,
        "prep_artifact" => joinpath(config.run_dir, "prep", "preprocessed.jld2"),
        "wflow_schema" => String(schema_name),
        "forcing_file" => config.forcing,
        "staticmaps_file" => config.staticmaps,
        "training_grid_coordinates_checked" => grid_info.training_grid_checked,
        "output_file" => output_file,
        "start" => string(config.start),
        "end" => string(config.stop),
        "device" => String(config.device),
        "spinup_days" => config.spinup_days,
        "spinup_start" => string(forcing.times[time_axis.init_i]),
        "manning_factor" => config.factor,
        "lon_min" => config.lon_min,
        "lon_max" => config.lon_max,
        "lat_min" => config.lat_min,
        "lat_max" => config.lat_max,
        "application" => config.application,
        "affected_river_nodes" => n_affected,
        "forcing_units" => forcing.units,
        "timestep_seconds" => Float64(prep.dt),
        "output_frames" => n_outputs,
    )
    root = get(config, :workspace_root, nothing)
    isnothing(root) || (provenance["workspace_root"] = root)
    contents = get(config, :config_contents, nothing)
    isnothing(contents) || (provenance["scenario_config"] = contents)
    if !isnothing(export_meta)
        provenance["export"] = Dict{String,Any}(
            "export_file" => export_meta.file,
            "export_version" => export_meta.export_version,
            "source_run_dir" => export_meta.source_run_dir,
            "files" => export_inputs)
    end
    open(provenance_file, "w") do io
        TOML.print(io, provenance)
    end
    return (; output_file, provenance_file,
            n_affected, n_timesteps = n_outputs, device = config.device)
end

function inference_scenario(path::AbstractString)
    return inference_scenario(parse_scenario_config(path))
end
