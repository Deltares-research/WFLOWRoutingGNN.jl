import TOML
import Dates
import SHA

"""
Version of the exported inference bundle layout (`<ws>/model/export.toml`).
Bump when the exported files or `export.toml` fields change meaning;
[`inference_scenario`](@ref) rejects bundles with a different version.
"""
const INFERENCE_EXPORT_VERSION = 1

# Files under the trained run directory that `inference_scenario` reads.
const _EXPORT_RUN_FILES = ("prep/preprocessed.jld2", "model/model.jld2",
                           "model/model_settings.toml")

"""
    _copy_with_sha256(src, dst; chunk = 1 << 26, log_every = 1 << 30) -> (size, sha256)

Stream `src` to `dst` in `chunk`-byte blocks while hashing it, so the file is read
once. Avoids `Base.cp`, whose libuv `sendfile` fails for very large files on
Windows. Writes to `<dst>.partial` (overwriting any leftover from an interrupted
run) and renames it to `dst` only after a complete copy; the partial file is
removed on error. Overwrites an existing `dst`.
"""
function _copy_with_sha256(src::AbstractString, dst::AbstractString;
                           chunk::Int = 1 << 26, log_every::Int = 1 << 30)
    total = filesize(src)
    partial = dst * ".partial"
    ctx = SHA.SHA2_256_CTX()
    buf = Vector{UInt8}(undef, chunk)
    done, next_log = 0, log_every
    try
        open(src, "r") do in_io
            open(partial, "w") do out_io
                while !eof(in_io)
                    n = readbytes!(in_io, buf, chunk)
                    n == 0 && break
                    SHA.update!(ctx, buf, n)
                    write(out_io, view(buf, 1:n)) == n ||
                        throw(ErrorException("short write to $partial"))
                    done += n
                    if done >= next_log
                        @info "Copying" src progress = "$(round(100 * done / total; digits = 1))%"
                        next_log += log_every
                    end
                end
            end
        end
        written = filesize(partial)
        written == done == filesize(src) ||
            throw(ErrorException("copy of $src to $dst is incomplete " *
                                 "($written of $(filesize(src)) bytes)"))
        mv(partial, dst; force = true)
    catch
        rm(partial; force = true)
        rethrow()
    end
    return done, bytes2hex(SHA.digest!(ctx))
end

"""
    _sha256_file(path; chunk = 1 << 26, log_every = 1 << 30) -> (size, sha256)

Streamed SHA-256 of `path` (same chunking/progress logging as
[`_copy_with_sha256`](@ref), without writing a copy).
"""
function _sha256_file(path::AbstractString; chunk::Int = 1 << 26, log_every::Int = 1 << 30)
    total = filesize(path)
    ctx = SHA.SHA2_256_CTX()
    buf = Vector{UInt8}(undef, chunk)
    done, next_log = 0, log_every
    open(path, "r") do io
        while !eof(io)
            n = readbytes!(io, buf, chunk)
            n == 0 && break
            SHA.update!(ctx, buf, n)
            done += n
            if done >= next_log
                @info "Hashing" path progress = "$(round(100 * done / total; digits = 1))%"
                next_log += log_every
            end
        end
    end
    return done, bytes2hex(SHA.digest!(ctx))
end

function _git_commit(dir::AbstractString)
    git = Sys.which("git")
    isnothing(git) && return nothing
    try
        commit = readchomp(pipeline(`$git -C $dir rev-parse HEAD`; stderr = devnull))
        return isempty(commit) ? nothing : commit
    catch
        return nothing
    end
end

"""
    export_inference_bundle(run_dir, ws; force = false, forcing = true,
                            staticmaps_file = nothing, output_file = nothing) -> String

Write the files [`inference_scenario`](@ref) needs from the trained run `run_dir`
into the workspace `ws`:

    <ws>/model/prep/preprocessed.jld2      byte copies of the trained run files
    <ws>/model/model/model.jld2
    <ws>/model/model/model_settings.toml
    <ws>/model/schema.toml                 only for a custom (non-preset) wflow schema
    <ws>/model/export.toml                 export metadata, checksums, training grid lon/lat
    <ws>/input/staticmaps.nc               copy of the training staticmaps
    <ws>/input/forcing.nc                  verbatim copy of the training wflow output
                                           (skipped with `forcing = false`)

Training splits, checkpoints, metrics, plots and logs are not copied. The
staticmaps/output sources default to the paths recorded in the preprocessing
artifact; `staticmaps_file`/`output_file` override them (e.g. when the run was
trained on another machine). Refuses a non-empty `<ws>/model` or existing input
files unless `force`. Returns the path of `export.toml`.
"""
function export_inference_bundle(run_dir::AbstractString, ws::AbstractString;
                                 force::Bool = false, forcing::Bool = true,
                                 staticmaps_file = nothing, output_file = nothing)
    run_dir = String(rstrip(normpath(abspath(run_dir)), ['/', '\\']))
    ws = String(rstrip(normpath(abspath(ws)), ['/', '\\']))
    isdir(run_dir) || throw(ArgumentError("trained run directory not found: $run_dir"))
    for rel in _EXPORT_RUN_FILES
        isfile(joinpath(run_dir, rel)) ||
            throw(ArgumentError("trained run is missing $(joinpath(run_dir, rel))"))
    end
    prep = _load_scenario_prep(run_dir)

    src_static = abspath(isnothing(staticmaps_file) ? prep.staticmaps_file : String(staticmaps_file))
    isfile(src_static) ||
        throw(ArgumentError("training staticmaps not found: $src_static " *
                            "(recorded in the preprocessing artifact; pass staticmaps_file / --staticmaps=<path> to override)"))
    src_forcing = nothing
    if forcing
        src_forcing = abspath(isnothing(output_file) ? prep.output_file : String(output_file))
        isfile(src_forcing) ||
            throw(ArgumentError("training wflow output not found: $src_forcing " *
                                "(recorded in the preprocessing artifact; pass output_file / --output-file=<path> " *
                                "to override, or forcing = false / --no-forcing to skip it)"))
    end
    custom_schema = !haskey(SCHEMAS, prep.wflow_schema)
    custom_schema && !isfile(prep.wflow_schema) &&
        throw(ArgumentError("custom wflow schema file of the trained run not found: $(prep.wflow_schema)"))

    model_dir = joinpath(ws, "model")
    input_dir = joinpath(ws, "input")
    inside(a, b) = a == b || startswith(a, joinpath(b, ""))
    (inside(ws, run_dir) || inside(run_dir, model_dir)) &&
        throw(ArgumentError("export workspace $ws overlaps the trained run directory $run_dir"))
    ispath(model_dir) && !isdir(model_dir) &&
        throw(ArgumentError("$model_dir exists and is not a directory"))
    !force && isdir(model_dir) && !isempty(readdir(model_dir)) &&
        throw(ArgumentError("$model_dir is not empty; pass force = true / --force to overwrite the exported files"))
    inputs = ["staticmaps.nc" => src_static]
    forcing && push!(inputs, "forcing.nc" => src_forcing)
    for (name, _) in inputs
        dst = joinpath(input_dir, name)
        !force && ispath(dst) &&
            throw(ArgumentError("$dst already exists; pass force = true / --force to overwrite it"))
    end

    # Validates the staticmaps against the trained mask/topology and yields the
    # training grid coordinates stored in export.toml.
    schema = load_schema(prep.wflow_schema)
    grid = _scenario_grid(src_static, schema, prep)

    copies = [(joinpath(run_dir, rel), joinpath("model", rel)) for rel in _EXPORT_RUN_FILES]
    custom_schema && push!(copies, (abspath(prep.wflow_schema), joinpath("model", "schema.toml")))
    append!(copies, [(src, joinpath("input", name)) for (name, src) in inputs])

    files = Dict{String,Any}[]
    for (src, rel) in copies
        dst = joinpath(ws, rel)
        mkpath(dirname(dst))
        @info "Copying" src dst size_bytes = filesize(src)
        nbytes, sha256 = _copy_with_sha256(src, dst)
        push!(files, Dict{String,Any}("path" => replace(rel, '\\' => '/'),
                                      "size" => nbytes,
                                      "sha256" => sha256))
    end

    meta = Dict{String,Any}(
        "export_version" => INFERENCE_EXPORT_VERSION,
        "prep_schema_version" => prep.prep_schema,
        "wflow_schema" => prep.wflow_schema,
        "source_run_dir" => run_dir,
        "source_staticmaps" => src_static,
        "exported_utc" => string(Dates.now(Dates.UTC)) * "Z",
        "files" => files,
        "training_grid" => Dict{String,Any}("nrows" => grid.nrows, "ncols" => grid.ncols,
                                            "lon" => grid.lon, "lat" => grid.lat),
    )
    forcing && (meta["source_forcing"] = src_forcing)
    custom_schema && (meta["schema_file"] = "schema.toml")
    version = pkgversion(@__MODULE__)
    isnothing(version) || (meta["package_version"] = string(version))
    pkg_root = pkgdir(@__MODULE__)
    commit = isnothing(pkg_root) ? nothing : _git_commit(pkg_root)
    isnothing(commit) || (meta["git_commit"] = commit)

    export_file = joinpath(model_dir, "export.toml")
    open(export_file, "w") do io
        TOML.print(io, meta; sorted = true)
    end
    @info "Exported inference bundle" ws export_file files = length(files)
    return export_file
end

"""
    _load_export_metadata(run_dir) -> Union{Nothing,NamedTuple}

Read `<run_dir>/export.toml` written by [`export_inference_bundle`](@ref);
`nothing` for a plain training run directory. Rejects unsupported export versions.
"""
function _load_export_metadata(run_dir::AbstractString)
    file = joinpath(run_dir, "export.toml")
    isfile(file) || return nothing
    meta = TOML.parsefile(file)
    version = get(meta, "export_version", nothing)
    version == INFERENCE_EXPORT_VERSION ||
        throw(ArgumentError("$file has export_version $(repr(version)); this code supports " *
                            "$INFERENCE_EXPORT_VERSION. Re-export the trained run with a matching WflowRoutingGNN version"))
    tg = get(meta, "training_grid", nothing)
    tg isa AbstractDict && all(k -> haskey(tg, k), ("nrows", "ncols", "lon", "lat")) ||
        throw(ArgumentError("$file has no complete [training_grid] table"))
    lon, lat = Float64.(tg["lon"]), Float64.(tg["lat"])
    length(lon) == tg["nrows"] && length(lat) == tg["ncols"] ||
        throw(ArgumentError("$file training_grid lon/lat lengths do not match nrows/ncols"))
    schema_file = get(meta, "schema_file", nothing)
    return (; file, training_grid = (; lon, lat),
            schema_file = isnothing(schema_file) ? nothing : joinpath(run_dir, schema_file),
            export_version = version,
            source_run_dir = String(get(meta, "source_run_dir", "")),
            files = [Dict{String,Any}(f) for f in get(meta, "files", Any[])])
end
