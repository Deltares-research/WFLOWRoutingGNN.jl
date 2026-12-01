using Test
using JLD2
using Dates
using TOML
using NCDatasets
using CUDA
using WflowRoutingGNN

# Stages 1 (preprocess), 2 (train), 3 (infer) and 4 (analyze) on the small test model.

const PL_MODEL_PATH = joinpath(@__DIR__, "..", "test_data", "test_model")

pl_settings(tmp; loss_type = :mse, steps = [1, 2], daterange = nothing) = (
    DataSettings(run_name = "pl", runs_dir = tmp, wflow_model_path = PL_MODEL_PATH,
                 train_frac = 0.6, val_frac = 0.2),
    ModelSettings(domain = "river", hidden_dim = 8, nlayers = 1),
    TrainSettings(epochs = 2, batch_size = 4, lr_start = 1f-3, lr_final = 1f-5,
                  lr_steps = 2, seed = 7, device = :cpu, val_daterange = daterange,
                  strategy = TrainingStrategy(steps, fill(1, length(steps)), 0.0;
                                              loss_type = loss_type)),
)

function write_forcing_only(path, source)
    NCDataset(source, "r") do src
        lon = Float64.(src["lon"][:])
        lat = Float64.(src["lat"][:])
        times = src["time"][:]
        inwater = src["river_inwater"][:, :, :]
        NCDataset(path, "c") do dst
            defDim(dst, "lon", length(lon))
            defDim(dst, "lat", length(lat))
            defDim(dst, "time", length(times))
            defVar(dst, "lon", lon, ("lon",);
                   attrib = ["standard_name" => "longitude", "units" => "degrees_east"])
            defVar(dst, "lat", lat, ("lat",);
                   attrib = ["standard_name" => "latitude", "units" => "degrees_north"])
            defVar(dst, "time", times, ("time",))
            forcing_var = defVar(dst, "river_inwater", Float32, ("lon", "lat", "time");
                                 fillvalue = NaN32)
            forcing_var.attrib["units"] = "m^3 s^-1"
            forcing_var[:, :, :] = inwater
        end
    end
end

@testset "preprocess_run / PrepBundle" begin
    mktempdir() do tmp
        ds, ms, ts = pl_settings(tmp)
        run_dir = joinpath(tmp, "pl")
        prep = preprocess_run(ds, ms, ts)

        @test prep isa PrepBundle
        @test prep.prep_schema == PREP_SCHEMA_VERSION
        @test prep.wflow_schema == ds.wflow_schema
        @test prep.domain == "river"
        @test prep.nhorizon == 3
        @test prep.peak_stats === nothing          # mse loss: not computed
        @test prep.dt == get_timestep(prep.output_file)
        @test length(prep.edge_src) == length(prep.edge_tgt)
        @test length(prep.grid.rows) == prep.n_nodes == length(prep.grid.cols)

        # Artifact set: new prep/ file plus the historical dataset/grid files.
        @test isfile(joinpath(run_dir, "prep", "preprocessed.jld2"))
        for f in ("grid", "train", "val", "test")
            @test isfile(joinpath(run_dir, "output", "data", "$f.jld2"))
        end
        @test isfile(joinpath(run_dir, "metrics", "normalized_tail_diagnostics.toml"))

        # Round trip through disk.
        loaded = load_prep(run_dir)
        for f in (:prep_schema, :wflow_schema, :domain, :staticmaps_file, :output_file,
                  :train_frac, :val_frac, :nhorizon, :dt, :times, :n_nodes, :edge_src,
                  :edge_tgt, :grid, :norm_stats, :postscale, :static_arr, :peak_stats)
            @test getfield(loaded, f) == getfield(prep, f)
        end
        for s in (:train, :val, :test)
            a, b = getfield(prep.dataset, s), getfield(loaded.dataset, s)
            @test length(a) == length(b)
            @test a[1][1].ndata.state == b[1][1].ndata.state
            @test a[end][end].ndata.forcing == b[end][end].ndata.forcing
        end

        # Version check and missing bundle.
        file = joinpath(run_dir, "prep", "preprocessed.jld2")
        d = JLD2.load(file)
        d["prep_schema"] = PREP_SCHEMA_VERSION + 1
        JLD2.save(file, d)
        @test_throws ArgumentError load_prep(run_dir)
        @test_throws ArgumentError load_prep(joinpath(tmp, "does_not_exist"))
    end

    @testset "peak stats follow the loss" begin
        mktempdir() do tmp
            ds, ms, ts = pl_settings(tmp; loss_type = :huber)
            prep = preprocess_run(ds, ms, ts)
            @test prep.peak_stats !== nothing
            @test length(prep.peak_stats.q.u) == prep.n_nodes
            @test length(prep.peak_stats.h.s) == prep.n_nodes
        end
    end
end

@testset "train_run reads only the PrepBundle" begin
    mktempdir() do tmp
        ds, ms, ts = pl_settings(tmp)
        run_dir = joinpath(tmp, "pl")
        preprocess_run(ds, ms, ts)

        # Resume from disk alone.
        prep = load_prep(run_dir)
        out  = train_run(prep, ds, ms, ts)
        @test out.model isa WflowGNN
        @test out.train_duration_s > 0
        @test length(out.losses.train_rollout) == ts.epochs

        for f in ("model.jld2", "data_settings.toml", "model_settings.toml",
                  "train_settings.toml", "norm_stats.toml")
            @test isfile(joinpath(run_dir, "model", f))
        end
        @test isfile(joinpath(run_dir, "metrics", "losses.csv"))

        # Same seed + same bundle -> identical training history.
        out2 = train_run(prep, ds, ms, ts)
        @test out2.losses.train_rollout == out.losses.train_rollout

        # Mismatched curriculum horizon / missing peak stats are rejected.
        _, _, ts_long = pl_settings(tmp; steps = [1, 2, 3])
        @test_throws ArgumentError train_run(prep, ds, ms, ts_long)
        _, _, ts_huber = pl_settings(tmp; loss_type = :huber)
        @test_throws ArgumentError train_run(prep, ds, ms, ts_huber)
        @test_throws ArgumentError train_run(prep, ds,
            ModelSettings(domain = "land", hidden_dim = 8, nlayers = 1), ts)
    end
end

@testset "gather_nodes inverts regrid" begin
    mktempdir() do tmp
        ds, ms, ts = pl_settings(tmp)
        prep = preprocess_run(ds, ms, ts)
        vars = WflowRoutingGNN.DOMAIN_VARS[ms.domain]["state"]
        T    = 4
        x    = randn(Float32, length(vars), prep.n_nodes, T)
        grids = regrid(x, prep.grid, ms.domain)
        @test isequal(gather_nodes(grids, prep.grid, ms.domain), x)

        # Inactive cells stay NaN and are ignored by the gather.
        active = falses(prep.grid.nrows, prep.grid.ncols)
        for (r, c) in zip(prep.grid.rows, prep.grid.cols)
            active[r, c] = true
        end
        @test all(isnan, grids[first(vars)][.!active, :])

        # Missing variable / wrong raster size are rejected.
        @test_throws ArgumentError gather_nodes(Dict{String, Array{Float32,3}}(),
                                                prep.grid, ms.domain)
        bad = Dict(v => zeros(Float32, 1, 1, T) for v in vars)
        @test_throws ArgumentError gather_nodes(bad, prep.grid, ms.domain)
    end
end

@testset "_copy_with_sha256 streams in chunks" begin
    mktempdir() do tmp
        bytes = rand(UInt8, 10_237)
        src, dst = joinpath(tmp, "src.bin"), joinpath(tmp, "dst.bin")
        write(src, bytes)
        write(dst * ".partial", "stale")  # leftover from an interrupted run
        nbytes, sha = WflowRoutingGNN._copy_with_sha256(src, dst; chunk = 1000)
        @test nbytes == length(bytes)
        @test sha == bytes2hex(WflowRoutingGNN.SHA.sha256(bytes))
        @test read(dst) == bytes
        @test !ispath(dst * ".partial")
    end
end

@testset "infer_run / analyze_run stages" begin
    mktempdir() do tmp
        @testset "scenario forcing window and dimension order" begin
            schema = WflowRoutingGNN.SCHEMA_V1
            for (nlon, nlat, nt) in ((2, 3, 8), (1, 3, 8), (2, 1, 8),
                                     (2, 3, 1), (1, 1, 1))
                lon = collect(10.0 .+ (1:nlon))
                lat = collect(40.0 .+ (1:nlat))
                times = [DateTime(2001, 1, 1) + Day(t - 1) for t in 1:nt]
                cells = vec(collect(CartesianIndices((nlon, nlat))))
                nodes = length(cells) > 1 ? cells[1:end-1] : cells
                grid = (rows = [i[1] for i in nodes], cols = [i[2] for i in nodes],
                        nrows = nlon, ncols = nlat)
                prep = PrepBundle(PREP_SCHEMA_VERSION, "", "river", "", "", 0.0, 0.0,
                                  1, 86400f0, times, length(nodes), Int[], Int[], grid,
                                  Dict{String,NamedTuple}(), Dict{String,Vector{Float32}}(),
                                  zeros(Float32, 0, length(nodes)), nothing, NamedTuple())
                grid_info = (lon = lon, lat = lat)
                values = [Float32(r + 10c + 100t)
                          for r in 1:nlon, c in 1:nlat, t in 1:nt]
                expected = [values[i[1], i[2], t] for i in nodes, t in 1:nt]
                full_config = (start = first(times), stop = last(times), spinup_days = 0.0)
                config = nt == 1 ? full_config :
                         (start = times[4], stop = times[6], spinup_days = 1.0)
                selected = nt == 1 ? (1:1) : (3:6)
                # Missing values outside the saved river nodes must be ignored.
                length(cells) > 1 && (values[cells[end][1], cells[end][2], :] .= -9999f0)

                function write_case(path, data, perm; reversed = false, case_times = times)
                    names = ("lon", "lat", "time")
                    source = reversed ? reverse(reverse(data; dims = 1); dims = 2) : data
                    NCDataset(path, "c") do out
                        defDim(out, "lon", nlon)
                        defDim(out, "lat", nlat)
                        defDim(out, "time", nt)
                        defVar(out, "lon", reversed ? reverse(lon) : lon, ("lon",);
                               attrib = ["standard_name" => "longitude",
                                         "units" => "degrees_east"])
                        defVar(out, "lat", reversed ? reverse(lat) : lat, ("lat",);
                               attrib = ["standard_name" => "latitude",
                                         "units" => "degrees_north"])
                        defVar(out, "time", case_times, ("time",))
                        dims = ntuple(i -> names[perm[i]], 3)
                        v = defVar(out, "river_inwater", Float32, dims; fillvalue = -9999f0)
                        v.attrib["units"] = "m^3 s^-1"
                        v[:, :, :] = permutedims(source, perm)
                    end
                end

                for (j, perm) in enumerate(((1, 2, 3), (3, 1, 2), (2, 3, 1),
                                           (1, 3, 2), (2, 1, 3), (3, 2, 1)))
                    path = joinpath(tmp, "forcing_$(nlon)_$(nlat)_$(nt)_$j.nc")
                    write_case(path, values, perm; reversed = j == 3)
                    result = WflowRoutingGNN._read_scenario_forcing(
                        path, schema, prep, grid_info, nothing, full_config)
                    @test result.times == times
                    @test result.values == expected
                    window = WflowRoutingGNN._read_scenario_forcing(
                        path, schema, prep, grid_info, nothing, config)
                    @test window.times == times[selected]
                    @test size(window.values) == (length(nodes), length(selected))
                    @test window.values == expected[:, selected]
                    @test window.time_axis.init_i == 1
                    @test window.time_axis.start_i == (nt == 1 ? 1 : 2)
                    @test window.time_axis.end_i == length(selected)
                    @test window.time_axis.n_spin == (nt == 1 ? 0 : 1)

                    for bad in (-9999f0, NaN32)
                        bad_values = copy(values)
                        bad_values[nodes[1][1], nodes[1][2], first(selected)] = bad
                        bad_path = joinpath(tmp, "forcing_bad_$(nlon)_$(nlat)_$(nt)_$j.nc")
                        write_case(bad_path, bad_values, perm; reversed = j == 3)
                        @test_throws ArgumentError WflowRoutingGNN._read_scenario_forcing(
                            bad_path, schema, prep, grid_info, nothing, config)
                        bad_values[nodes[1][1], nodes[1][2], first(selected)] =
                            values[nodes[1][1], nodes[1][2], first(selected)]
                        bad_values[nodes[1][1], nodes[1][2], last(selected)] = bad
                        write_case(bad_path, bad_values, perm; reversed = j == 3)
                        @test_throws ArgumentError WflowRoutingGNN._read_scenario_forcing(
                            bad_path, schema, prep, grid_info, nothing, config)

                        if nt > 1
                            unused_values = copy(values)
                            unused_values[nodes[1][1], nodes[1][2], 1] = bad
                            unused_values[nodes[1][1], nodes[1][2], last(selected)+1] = bad
                            write_case(bad_path, unused_values, perm; reversed = j == 3)
                            unused = WflowRoutingGNN._read_scenario_forcing(
                                bad_path, schema, prep, grid_info, nothing, config)
                            @test unused.values == expected[:, selected]
                            @test_throws ArgumentError WflowRoutingGNN._read_scenario_forcing(
                                bad_path, schema, prep, grid_info, nothing, full_config)
                        end
                    end
                    if nt > 1
                        # Validate the full time axis, even outside the loaded window.
                        duplicate = copy(times)
                        duplicate[2] = duplicate[1]
                        decreasing = copy(times)
                        decreasing[end] = times[end-1] - Hour(1)
                        irregular = copy(times)
                        irregular[2] += Hour(1)
                        for invalid_times in (duplicate, decreasing, irregular,
                                              Float64.(1:nt))
                            bad_path = joinpath(tmp, "forcing_bad_times.nc")
                            write_case(bad_path, values, perm; case_times = invalid_times,
                                       reversed = j == 3)
                            @test_throws ArgumentError WflowRoutingGNN._read_scenario_forcing(
                                bad_path, schema, prep, grid_info, nothing, config)
                        end
                        for invalid_config in (
                            merge(config, (start = config.start + Hour(1),)),
                            merge(config, (stop = config.stop + Hour(1),)),
                            merge(config, (start = first(times),)),
                            merge(config, (stop = times[3],)),
                            merge(config, (spinup_days = 0.5,)),
                        )
                            @test_throws ArgumentError WflowRoutingGNN._read_scenario_forcing(
                                path, schema, prep, grid_info, nothing, invalid_config)
                        end
                        # No spin-up: one timestamp is enough for a cold-state output.
                        single_config = (start = times[4], stop = times[4], spinup_days = 0.0)
                        single = WflowRoutingGNN._read_scenario_forcing(
                            path, schema, prep, grid_info, nothing, single_config)
                        @test single.times == times[4:4]
                        @test single.values == expected[:, 4:4]
                    end
                end
            end
        end

        ds, ms, ts = pl_settings(tmp; daterange = (DateTime(1900), DateTime(2100)))
        run_dir = joinpath(tmp, "pl")
        prep = preprocess_run(ds, ms, ts)
        tr   = train_run(prep, ds, ms, ts)
        vars = WflowRoutingGNN.DOMAIN_VARS[ms.domain]["state"]
        out  = joinpath(run_dir, "output")

        # train_run persists what metrics.toml needs.
        summ = load_train_summary(joinpath(run_dir, "model"))
        @test summ.n_params == tr.n_params > 0
        @test summ.train_duration_s == tr.train_duration_s
        @test summ.losses.train_rollout == tr.losses.train_rollout

        # --- Stage 3: infer ---
        inf = infer_run(tr.model, prep, ms, ts; dirs = (; output = out))
        @test inf.val_rollout_duration_s > 0
        for split in ("train", "val", "val_daterange"), kind in ("pred", "true")
            @test isfile(joinpath(out, "$(split)_$(kind).nc"))
        end
        @test !isfile(joinpath(out, "test_pred.nc"))
        # No analysis products from the inference stage.
        @test !isfile(joinpath(out, "spatial_metrics.nc"))

        p_direct, t_direct = evaluate_trajectory(
            tr.model, prep.dataset.val, prep.norm_stats, ms.domain, prep.static_arr;
            device = :cpu, postscale = prep.postscale)
        @test inf.val_n_timesteps == size(p_direct, 3)
        val_pred = joinpath(out, "val_pred.nc")
        val_true = joinpath(out, "val_true.nc")
        @test isequal(gather_nodes(WflowRoutingGNN.load_regrid_nc(val_pred, vars),
                                   prep.grid, ms.domain), p_direct)
        @test isequal(gather_nodes(WflowRoutingGNN.load_regrid_nc(val_true, vars),
                                   prep.grid, ms.domain), t_direct)

        # Time axis: val frame i is graph (n_train + 1 + i) of the series.
        n_train = length(prep.dataset.train)
        vt = WflowRoutingGNN.load_regrid_times(val_pred)
        @test vt == [prep.times[clamp(n_train + 1 + i, 1, length(prep.times))]
                     for i in 1:size(p_direct, 3)]

        @test_throws ArgumentError infer_run(tr.model, prep, ms, ts; dirs = (; output = out),
                                             splits = (:bogus,))

        # load_model reproduces the trained weights.
        m2 = load_model(prep, ms, joinpath(run_dir, "model"))
        p2, _ = evaluate_trajectory(m2, prep.dataset.val, prep.norm_stats, ms.domain,
                                    prep.static_arr; device = :cpu, postscale = prep.postscale)
        @test p2 == p_direct
        @test_throws ArgumentError load_model(prep, ms, joinpath(tmp, "nope"))

        # --- Cold-start scenario inference reads forcing only, applies saved
        # training normalization, includes spin-up alignment and emits the full grid.
        for split in ("train", "val", "test")
            rm(joinpath(run_dir, "output", "data", "$split.jld2"))
        end
        forcing_file = joinpath(tmp, "forcing_only.nc")
        write_forcing_only(forcing_file, joinpath(PL_MODEL_PATH, "run_default", "output.nc"))
        NCDataset(forcing_file, "r") do forcing_ds
            @test !haskey(forcing_ds, "river_q")
            @test !haskey(forcing_ds, "river_h")
        end
        start_time = prep.times[3]
        end_time = prep.times[5]
        lon, lat = NCDataset(joinpath(PL_MODEL_PATH, "staticmaps.nc"), "r") do grid_ds
            @test !haskey(grid_ds, "wflow_uparea")
            @test haskey(grid_ds, "gauges_grdc")
            (grid_ds["longitude"][:], grid_ds["latitude"][:])
        end
        scenario_lon = lon[prep.grid.rows[1]]
        scenario_lat = lat[prep.grid.cols[1]]
        scenario_config = Dict(
            "inference" => Dict{String,Any}(
                "run_dir" => run_dir,
                "staticmaps" => joinpath(PL_MODEL_PATH, "staticmaps.nc"),
                "forcing" => forcing_file,
                "output_dir" => joinpath(tmp, "scenario"),
                "start" => string(start_time),
                "end" => string(end_time),
                "device" => "cpu",
                "spinup_days" => 1,
                "forcing_units" => "m^3 s^-1",
            ),
            "scenario" => Dict{String,Any}(
                "lon_min" => scenario_lon,
                "lon_max" => scenario_lon,
                "lat_min" => scenario_lat,
                "lat_max" => scenario_lat,
                "manning_factor" => 1.0,
                "application" => "during_spinup",
            ),
        )
        config_file = joinpath(tmp, "scenario.toml")
        open(config_file, "w") do io
            TOML.print(io, scenario_config)
        end
        default_config = deepcopy(scenario_config)
        delete!(default_config["inference"], "spinup_days")
        default_config_file = joinpath(tmp, "scenario_default.toml")
        open(default_config_file, "w") do io
            TOML.print(io, default_config)
        end
        @test parse_scenario_config(default_config_file).spinup_days == 14
        forcing_bytes = read(forcing_file)
        grid_bytes = read(joinpath(PL_MODEL_PATH, "staticmaps.nc"))
        scenario_result = inference_scenario(config_file)
        @test scenario_result.n_affected >= 1
        @test scenario_result.n_timesteps == 3
        @test read(forcing_file) == forcing_bytes
        @test read(joinpath(PL_MODEL_PATH, "staticmaps.nc")) == grid_bytes
        scenario_grid = load_regrid_nc(scenario_result.output_file, vars)
        scenario_times = load_regrid_times(scenario_result.output_file)
        @test scenario_times == prep.times[3:5]
        @test size(scenario_grid["river_q"], 3) == 3
        @test size(scenario_grid["river_q"])[1:2] ==
              (prep.grid.nrows, prep.grid.ncols)
        @test isfile(scenario_result.provenance_file)
        NCDataset(scenario_result.output_file, "r") do scenario_ds
            @test scenario_ds["river_q"].attrib["units"] == "m^3 s^-1"
            @test scenario_ds["river_h"].attrib["units"] == "m"
        end

        # Factor 1 preserves the trained static features: compare to the
        # existing rollout API from the same cold physical-zero initialization.
        parsed_config = parse_scenario_config(config_file)
        scenario_schema = WflowRoutingGNN.load_schema(prep.wflow_schema)
        scenario_grid_info = WflowRoutingGNN._scenario_grid(
            joinpath(PL_MODEL_PATH, "staticmaps.nc"), scenario_schema, prep)
        forcing_data = WflowRoutingGNN._read_scenario_forcing(
            forcing_file, scenario_schema, prep, scenario_grid_info,
            "m^3 s^-1", parsed_config)
        forcing_norm = WflowRoutingGNN._scenario_forcing_norm(prep, forcing_data.values)
        zero_state = WflowRoutingGNN._scenario_state0(prep)
        g0 = WflowRoutingGNN.GNNGraph(prep.edge_src, prep.edge_tgt; num_nodes = prep.n_nodes,
            ndata = (state = zero_state, forcing = forcing_norm[:, :, 1]))
        reference_norm = rollout(tr.model, g0, prep.static_arr,
            forcing_norm; device = :cpu, timesteps = 3,
            initial_state = zero_state)
        reference_phys = WflowRoutingGNN._scenario_physical_states(reference_norm, prep)
        reference_grid = regrid(reference_phys, prep.grid, ms.domain)
        scenario_nodes = gather_nodes(scenario_grid, prep.grid, ms.domain)
        reference_nodes = gather_nodes(reference_grid, prep.grid, ms.domain)
        for (i, var) in enumerate(vars)
            @test scenario_nodes[i, :, :] ≈ reference_nodes[i, :, :] rtol=1e-5 atol=1e-6
        end
        manning_row = findfirst(==("river_manning_n"),
                                WflowRoutingGNN.DOMAIN_VARS[ms.domain]["static"])
        static_before = copy(prep.static_arr)
        changed_static, affected = WflowRoutingGNN._scenario_static(
            prep, scenario_grid_info, merge(parsed_config, (factor = 1.5,)))
        @test affected == scenario_result.n_affected
        @test prep.static_arr == static_before
        μn = Float32(prep.norm_stats["river_manning_n"].mean)
        σn = Float32(prep.norm_stats["river_manning_n"].std)
        for node in 1:prep.n_nodes
            if scenario_grid_info.lon[prep.grid.rows[node]] == scenario_lon &&
               scenario_grid_info.lat[prep.grid.cols[node]] == scenario_lat
                expected_n = ((prep.static_arr[manning_row, node] * σn + μn) * 1.5f0 - μn) / σn
                @test changed_static[manning_row, node] ≈ expected_n rtol=1e-6
            else
                @test changed_static[manning_row, node] == prep.static_arr[manning_row, node]
            end
        end
        @test_throws ArgumentError WflowRoutingGNN._scenario_static(
            prep, scenario_grid_info,
            merge(parsed_config, (lon_min = 179.0, lon_max = 180.0,
                                  lat_min = 89.0, lat_max = 90.0)))
        @test WflowRoutingGNN._axis_tag("x", Dict("units" => "m")) == :unknown
        physical_zero = WflowRoutingGNN._scenario_physical_states(
            reshape(zero_state, size(zero_state)..., 1), prep)
        for (i, var) in enumerate(vars)
            μ = WflowRoutingGNN._scenario_norm_vec(
                prep.norm_stats[var].mean, prep.n_nodes, "$var.mean")
            scale = Float64.(prep.postscale[var])
            # Float32 cancellation error in the inverse affine transform is
            # amplified by the per-node physical postscale.
            bound = 4 * eps(Float32) .* abs.(Float64.(μ)) .* scale .+
                    Float64(nextfloat(0f0)) .* (scale .+ 1)
            @test all(abs.(Float64.(physical_zero[i, :, 1])) .<= bound)
        end

        # With output_window timing, spin-up must remain unchanged: the first
        # emitted state is the state reached at the requested start boundary.
        window_config = deepcopy(scenario_config)
        window_config["inference"]["output_dir"] = joinpath(tmp, "scenario_window")
        window_config["scenario"]["application"] = "output_window"
        window_config["scenario"]["manning_factor"] = 1.5
        window_file = joinpath(tmp, "scenario_window.toml")
        open(window_file, "w") do io
            TOML.print(io, window_config)
        end
        window_result = inference_scenario(window_file)
        window_grids = load_regrid_nc(window_result.output_file, vars)
        window_nodes = gather_nodes(window_grids, prep.grid, ms.domain)
        for (i, var) in enumerate(vars)
            @test window_nodes[i, :, 1] ≈ scenario_nodes[i, :, 1] rtol=1e-5 atol=1e-6
        end
        if CUDA.functional()
            gpu_config = deepcopy(scenario_config)
            gpu_config["inference"]["device"] = "gpu"
            gpu_config["inference"]["output_dir"] = joinpath(tmp, "scenario_gpu")
            gpu_file = joinpath(tmp, "scenario_gpu.toml")
            open(gpu_file, "w") do io
                TOML.print(io, gpu_config)
            end
            gpu_result = inference_scenario(gpu_file)
            gpu_grids = load_regrid_nc(gpu_result.output_file, vars)
            gpu_nodes = gather_nodes(gpu_grids, prep.grid, ms.domain)
            for (i, var) in enumerate(vars)
                @test gpu_nodes[i, :, :] ≈ scenario_nodes[i, :, :] rtol=1e-4 atol=1e-5
            end
        else
            gpu_config = deepcopy(scenario_config)
            gpu_config["inference"]["device"] = "gpu"
            gpu_config["inference"]["output_dir"] = joinpath(tmp, "scenario_gpu")
            gpu_file = joinpath(tmp, "scenario_gpu.toml")
            open(gpu_file, "w") do io
                TOML.print(io, gpu_config)
            end
            @test_throws ArgumentError inference_scenario(gpu_file)
        end
        @test_throws ArgumentError WflowRoutingGNN._validate_inwater_units("mm/day", nothing)
        missing_input_config = deepcopy(scenario_config)
        missing_input_config["inference"]["forcing"] = joinpath(tmp, "not_found.nc")
        missing_input_file = joinpath(tmp, "missing_input.toml")
        open(missing_input_file, "w") do io
            TOML.print(io, missing_input_config)
        end
        @test_throws ArgumentError parse_scenario_config(missing_input_file)
        invalid_config = deepcopy(scenario_config)
        invalid_config["scenario"]["manning_factor"] = 0.0
        invalid_file = joinpath(tmp, "invalid_scenario.toml")
        open(invalid_file, "w") do io
            TOML.print(io, invalid_config)
        end
        @test_throws ArgumentError parse_scenario_config(invalid_file)

        # --- Export of the trained run to a self-contained inference workspace ---
        function write_config(name, cfg)
            local path = joinpath(tmp, name)
            open(io -> TOML.print(io, cfg), path, "w")
            return path
        end
        list_files(dir) = sort([replace(relpath(joinpath(root, f), dir), '\\' => '/')
                                for (root, _, fs) in walkdir(dir) for f in fs])
        ws = joinpath(tmp, "ws")
        export_file = export_inference_bundle(run_dir, ws)
        @test export_file == joinpath(ws, "model", "export.toml")
        sources = Dict(
            "model/prep/preprocessed.jld2" => joinpath(run_dir, "prep", "preprocessed.jld2"),
            "model/model/model.jld2" => joinpath(run_dir, "model", "model.jld2"),
            "model/model/model_settings.toml" => joinpath(run_dir, "model", "model_settings.toml"),
            "input/staticmaps.nc" => prep.staticmaps_file,
            "input/forcing.nc" => prep.output_file)
        @test list_files(ws) == sort([collect(keys(sources)); "model/export.toml"])
        meta = TOML.parsefile(export_file)
        @test meta["export_version"] == INFERENCE_EXPORT_VERSION
        @test meta["prep_schema_version"] == PREP_SCHEMA_VERSION
        @test meta["source_run_dir"] == normpath(abspath(run_dir))
        @test !haskey(meta, "schema_file")
        @test Set(f["path"] for f in meta["files"]) == Set(keys(sources))
        for f in meta["files"]
            dst = joinpath(ws, f["path"])
            @test read(dst) == read(sources[f["path"]])
            @test f["size"] == filesize(dst)
            @test f["sha256"] == bytes2hex(open(WflowRoutingGNN.SHA.sha256, dst))
            @test !isfile(dst * ".partial")
        end
        @test meta["training_grid"]["nrows"] == prep.grid.nrows
        @test meta["training_grid"]["ncols"] == prep.grid.ncols
        @test Float64.(meta["training_grid"]["lon"]) == Float64.(lon)
        @test Float64.(meta["training_grid"]["lat"]) == Float64.(lat)

        # Inference from the exported workspace equals inference from the run.
        inwater_has_units = NCDataset(prep.output_file, "r") do out_ds
            haskey(out_ds["river_inwater"].attrib, "units")
        end
        orig_config = deepcopy(scenario_config)
        orig_config["inference"]["staticmaps"] = prep.staticmaps_file
        orig_config["inference"]["forcing"] = prep.output_file
        orig_config["inference"]["output_dir"] = joinpath(tmp, "scenario_orig")
        inwater_has_units && delete!(orig_config["inference"], "forcing_units")
        ws_config = deepcopy(orig_config)
        ws_config["inference"]["run_dir"] = joinpath(ws, "model")
        ws_config["inference"]["staticmaps"] = joinpath(ws, "input", "staticmaps.nc")
        ws_config["inference"]["forcing"] = joinpath(ws, "input", "forcing.nc")
        ws_config["inference"]["output_dir"] = joinpath(ws, "output", "scenario")
        orig_result = inference_scenario(write_config("scenario_orig.toml", orig_config))
        ws_result = inference_scenario(write_config("scenario_ws.toml", ws_config))
        orig_out = load_regrid_nc(orig_result.output_file, vars)
        ws_out = load_regrid_nc(ws_result.output_file, vars)
        for var in vars
            @test isequal(ws_out[var], orig_out[var])
        end
        @test load_regrid_times(ws_result.output_file) == load_regrid_times(orig_result.output_file)
        @test TOML.parsefile(ws_result.provenance_file)["training_grid_coordinates_checked"] == true

        # Refuses a non-empty model/ without force; force never deletes other files.
        @test_throws ArgumentError export_inference_bundle(run_dir, ws)
        @test_throws ArgumentError export_inference_bundle(run_dir, joinpath(run_dir, "ws"))
        keep = joinpath(ws, "scenarios", "keep.toml")
        mkpath(dirname(keep))
        write(keep, "x = 1\n")
        export_inference_bundle(run_dir, ws; force = true)
        @test read(keep, String) == "x = 1\n"
        @test isfile(joinpath(ws, "output", "scenario", "scenario_pred.nc"))
        @test read(joinpath(ws, "model", "prep", "preprocessed.jld2")) ==
              read(sources["model/prep/preprocessed.jld2"])

        # Unsupported export version is rejected by inference.
        mkpath(joinpath(tmp, "ws_bad"))
        cp(joinpath(ws, "model"), joinpath(tmp, "ws_bad", "model"))
        bad_meta = TOML.parsefile(joinpath(tmp, "ws_bad", "model", "export.toml"))
        bad_meta["export_version"] = INFERENCE_EXPORT_VERSION + 1
        open(io -> TOML.print(io, bad_meta), joinpath(tmp, "ws_bad", "model", "export.toml"), "w")
        bad_config = deepcopy(ws_config)
        bad_config["inference"]["run_dir"] = joinpath(tmp, "ws_bad", "model")
        bad_config["inference"]["output_dir"] = joinpath(tmp, "scenario_bad")
        @test_throws ArgumentError inference_scenario(write_config("scenario_bad.toml", bad_config))

        # A run whose recorded training files later disappear: the export still
        # checks the training grid coordinates, the plain run cannot.
        moved = joinpath(tmp, "moved_sources")
        mkpath(moved)
        moved_static = joinpath(moved, "staticmaps.nc")
        moved_output = joinpath(moved, "output.nc")
        cp(prep.staticmaps_file, moved_static)
        cp(prep.output_file, moved_output)
        run_copy = joinpath(tmp, "run_copy")
        for rel in ("prep/preprocessed.jld2", "model/model.jld2", "model/model_settings.toml")
            mkpath(dirname(joinpath(run_copy, rel)))
            cp(joinpath(run_dir, rel), joinpath(run_copy, rel))
        end
        prep_copy = joinpath(run_copy, "prep", "preprocessed.jld2")
        prep_dict = JLD2.load(prep_copy)
        prep_dict["staticmaps_file"] = moved_static
        prep_dict["output_file"] = moved_output
        rm(prep_copy)
        jldopen(prep_copy, "w") do f
            for (k, v) in prep_dict
                f[k] = v
            end
        end
        ws2 = joinpath(tmp, "ws2")
        export_inference_bundle(run_copy, ws2; forcing = false)
        @test list_files(ws2) == sort(["input/staticmaps.nc", "model/export.toml",
                                       "model/model/model.jld2", "model/model/model_settings.toml",
                                       "model/prep/preprocessed.jld2"])
        @test !haskey(TOML.parsefile(joinpath(ws2, "model", "export.toml")), "source_forcing")
        rm(moved_output)
        @test_throws ArgumentError export_inference_bundle(run_copy, joinpath(tmp, "ws3"))
        @test !ispath(joinpath(tmp, "ws3"))
        rm(moved_static)
        @test_throws ArgumentError export_inference_bundle(run_copy, joinpath(tmp, "ws4"); forcing = false)
        @test !ispath(joinpath(tmp, "ws4"))
        moved_config = deepcopy(scenario_config)
        moved_config["inference"]["run_dir"] = joinpath(ws2, "model")
        moved_config["inference"]["staticmaps"] = joinpath(ws2, "input", "staticmaps.nc")
        moved_config["inference"]["output_dir"] = joinpath(tmp, "scenario_moved_ws")
        moved_result = inference_scenario(write_config("scenario_moved_ws.toml", moved_config))
        @test TOML.parsefile(moved_result.provenance_file)["training_grid_coordinates_checked"] == true
        moved_config["inference"]["run_dir"] = run_copy
        moved_config["inference"]["output_dir"] = joinpath(tmp, "scenario_moved_run")
        plain_result = inference_scenario(write_config("scenario_moved_run.toml", moved_config))
        @test TOML.parsefile(plain_result.provenance_file)["training_grid_coordinates_checked"] == false
        @test isequal(load_regrid_nc(moved_result.output_file, vars),
                      load_regrid_nc(plain_result.output_file, vars))

        # --- Config-only launch from the workspace layout ---
        errmsg(f) = try
            f(); ""
        catch e
            e isa ArgumentError ? sprint(showerror, e) : rethrow()
        end
        function write_ws_config(dir, name, inf_extra = Dict{String,Any}();
                                 extra_tables = Dict{String,Any}())
            inf_cfg = Dict{String,Any}(k => orig_config["inference"][k]
                                       for k in ("start", "end", "device", "spinup_days"))
            inwater_has_units || (inf_cfg["forcing_units"] = "m^3 s^-1")
            merge!(inf_cfg, inf_extra)
            local cfg = merge(Dict{String,Any}("inference" => inf_cfg,
                                               "scenario" => deepcopy(orig_config["scenario"])),
                              extra_tables)
            mkpath(dir)
            local path = joinpath(dir, name)
            open(io -> TOML.print(io, cfg), path, "w")
            return path
        end
        s1 = write_ws_config(joinpath(ws, "scenarios"), "s1.toml")
        s1_cfg = parse_scenario_config(s1)
        @test s1_cfg.mode == :workspace
        @test s1_cfg.run_dir == normpath(joinpath(ws, "model"))
        @test s1_cfg.output_dir == normpath(joinpath(ws, "output", "s1"))
        s1_result = inference_scenario(s1)
        @test normpath(s1_result.output_file) == normpath(joinpath(ws, "output", "s1", "scenario_pred.nc"))
        s1_out = load_regrid_nc(s1_result.output_file, vars)
        for var in vars
            @test isequal(s1_out[var], ws_out[var])
        end
        s1_prov = TOML.parsefile(s1_result.provenance_file)
        @test s1_prov["mode"] == "workspace"
        @test normpath(s1_prov["workspace_root"]) == normpath(ws)
        @test s1_prov["scenario_config"]["scenario"]["manning_factor"] == 1.0
        @test s1_prov["export"]["export_version"] == INFERENCE_EXPORT_VERSION
        @test s1_prov["export"]["source_run_dir"] == normpath(abspath(run_dir))
        @test all(f -> f["size_matches"], values(s1_prov["export"]["files"]))
        @test haskey(s1_prov["export"]["files"], "input/forcing.nc")

        # Existing outputs: refused before any work unless overwrite = true.
        s1_mtime = mtime(s1_result.output_file)
        @test occursin("overwrite", errmsg(() -> inference_scenario(s1)))
        @test mtime(s1_result.output_file) == s1_mtime
        s1_over = write_ws_config(joinpath(ws, "scenarios"), "s1.toml",
                                  Dict{String,Any}("overwrite" => true))
        @test isfile(inference_scenario(s1_over).output_file)

        # Layout and config errors.
        ws_err = joinpath(tmp, "ws_err")
        e1 = write_ws_config(joinpath(ws_err, "scenarios"), "e.toml")
        @test occursin("model", errmsg(() -> parse_scenario_config(e1)))
        @test occursin("Expected workspace layout", errmsg(() -> parse_scenario_config(e1)))
        mkpath(joinpath(ws_err, "model"))
        mkpath(joinpath(ws_err, "input"))
        touch(joinpath(ws_err, "input", "staticmaps.nc"))
        msg = errmsg(() -> parse_scenario_config(e1))
        @test occursin("forcing.nc", msg) && occursin("Expected workspace layout", msg)
        esc = write_ws_config(joinpath(ws, "scenarios"), "esc.toml",
                              Dict{String,Any}("forcing" => "../x.nc"))
        @test occursin("outside the workspace root", errmsg(() -> parse_scenario_config(esc)))
        unk = write_ws_config(joinpath(ws, "scenarios"), "unk.toml",
                              Dict{String,Any}("foo" => 1))
        @test occursin("allowed keys", errmsg(() -> parse_scenario_config(unk)))
        unt = write_ws_config(joinpath(ws, "scenarios"), "unt.toml";
                              extra_tables = Dict{String,Any}("scenario2" => Dict("x" => 1)))
        @test occursin("scenario2", errmsg(() -> parse_scenario_config(unt)))

        # Legacy mode: explicit config-relative paths keep working.
        legacy_cfg = deepcopy(ws_config)
        legacy_cfg["inference"]["run_dir"] = "../ws/model"
        legacy_cfg["inference"]["staticmaps"] = "../ws/input/staticmaps.nc"
        legacy_cfg["inference"]["forcing"] = "../ws/input/forcing.nc"
        legacy_cfg["inference"]["output_dir"] = "out"
        mkpath(joinpath(tmp, "legacy"))
        legacy_file = joinpath(tmp, "legacy", "l.toml")
        open(io -> TOML.print(io, legacy_cfg), legacy_file, "w")
        legacy_result = inference_scenario(legacy_file)
        @test normpath(legacy_result.output_file) ==
              normpath(joinpath(tmp, "legacy", "out", "scenario_pred.nc"))
        @test TOML.parsefile(legacy_result.provenance_file)["mode"] == "legacy"

        # verify_checksums: passes on a clean export, fails on a corrupted copy.
        ver = write_ws_config(joinpath(ws, "scenarios"), "ver.toml",
                              Dict{String,Any}("verify_checksums" => true))
        ver_prov = TOML.parsefile(inference_scenario(ver).provenance_file)
        @test all(f -> f["sha256_matches"], values(ver_prov["export"]["files"]))
        ws_v = joinpath(tmp, "ws_v")
        cp(ws, ws_v)
        settings_copy = joinpath(ws_v, "model", "model", "model_settings.toml")
        bytes = read(settings_copy)
        bytes[end] = bytes[end] == UInt8(' ') ? UInt8('\n') : UInt8(' ')
        write(settings_copy, bytes)
        ver_bad = write_ws_config(joinpath(ws_v, "scenarios"), "ver_bad.toml",
                                  Dict{String,Any}("verify_checksums" => true))
        @test occursin("model_settings.toml", errmsg(() -> inference_scenario(ver_bad)))

        # --- Stage 4: analyze (from the NetCDFs; no model needed) ---
        dirs = (; output = out, plots = joinpath(run_dir, "plots"),
                  metrics = joinpath(run_dir, "metrics"), model = joinpath(run_dir, "model"))
        # This fixture has gauges but no wflow_uparea for network outlet selection.
        res = analyze_run(prep, ms, ts; dirs, infer = inf, outlet_gauge_var = "gauges_grdc")
        @test res.spatial_summary !== nothing
        @test res.river_q_perf !== nothing
        @test res.volume_budget === nothing          # no mass-balance layer
        for f in ("spatial_metrics.csv", "q_overprediction_vs_ramp.csv", "metrics.toml")
            @test isfile(joinpath(dirs.metrics, f))
        end
        # One CSV per selected node (`_node<i>_r<k>` suffix) when upstream_points > 1.
        mfiles = readdir(dirs.metrics)
        @test any(f -> startswith(f, "downstream_timeseries_node") ||
                       f == "downstream_timeseries.csv", mfiles)
        @test any(f -> startswith(f, "downstream_timeseries_daterange"), mfiles)
        @test any(f -> startswith(f, "outlet_timeseries_node") ||
                       f == "outlet_timeseries.csv", mfiles)
        @test any(f -> startswith(f, "outlet_timeseries_daterange_node") ||
                       f == "outlet_timeseries_daterange.csv", mfiles)
        @test isfile(joinpath(out, "spatial_metrics.nc"))
        @test isfile(joinpath(dirs.plots, "validation.mp4"))
        @test isfile(joinpath(dirs.plots, "validation_daterange.mp4"))

        toml = TOML.parsefile(joinpath(dirs.metrics, "metrics.toml"))
        @test toml["run"]["n_params"] == tr.n_params
        @test toml["run"]["val_n_timesteps"] == inf.val_n_timesteps
        @test haskey(toml["run"], "val_rollout_duration_s")

        # Standalone analysis without timing info omits only the rollout duration.
        rm(joinpath(dirs.metrics, "metrics.toml"))
        analyze_run(prep, ms, ts; dirs, outlet_gauge_var = "gauges_grdc")
        toml2 = TOML.parsefile(joinpath(dirs.metrics, "metrics.toml"))
        @test !haskey(toml2["run"], "val_rollout_duration_s")
        @test toml2["run"]["n_params"] == tr.n_params

        # Checkpoint-style call: no metrics.toml.
        rm(joinpath(dirs.metrics, "metrics.toml"))
        analyze_run(prep, ms, ts; dirs, metrics_toml = false, outlet_gauge_var = "gauges_grdc")
        @test !isfile(joinpath(dirs.metrics, "metrics.toml"))

        # Missing inference outputs.
        empty = (; output = joinpath(tmp, "empty_out"), plots = joinpath(tmp, "empty_plots"),
                   metrics = joinpath(tmp, "empty_metrics"))
        @test_throws ArgumentError analyze_run(prep, ms, ts; dirs = empty)
    end
end

@testset "mb_residual_diagnostics (layer-free)" begin
    # Chain 1 → 2 → 3 with lateral inflow; h built exactly by the θ recursion.
    n, T = 3, 6
    src, tgt = [1, 2], [2, 3]
    wl = Float32[100, 200, 400]
    dt = 10f0
    q  = Float32[1 2 3 4 3 2; 2 3 5 6 5 4; 3 4 6 9 8 6]
    iw = Float32[0.5 0.5 1 1 0.5 0.5; 0 0.2 0.2 0.4 0.4 0; 0.1 0.1 0.1 0.3 0.3 0.1]
    A  = [0 0 0; 1 0 0; 0 1 0]
    net = Float32.(A) * q .+ iw .- q
    for θ in (1f0, 0.5f0, 0f0)
        h = zeros(Float32, n, T)
        h[:, 1] .= 1f0
        for k in 2:T
            h[:, k] = h[:, k-1] .+ dt ./ wl .* (θ .* net[:, k] .+ (1f0 - θ) .* net[:, k-1])
        end
        r = mb_residual_diagnostics(q, h, iw; edge_src = src, edge_tgt = tgt, wl, dt, θ)
        @test size(r.residual) == (n, T - 1)
        @test maximum(abs, r.residual) < 1f-5
        @test r.summary.n == n * (T - 1)
        @test all(abs.(r.volume_residual) .< 1f-3)

        # A perturbation of h[2, 3] appears as -δ at step 2 and +δ at step 3.
        hp = copy(h); hp[2, 3] += 0.25f0
        rp = mb_residual_diagnostics(q, hp, iw; edge_src = src, edge_tgt = tgt, wl, dt, θ)
        @test rp.residual[2, 2] ≈ 0.25f0 atol = 1f-5
        @test rp.residual[2, 3] ≈ -0.25f0 atol = 1f-5
        @test rp.residual[[1, 3], :] ≈ r.residual[[1, 3], :] atol = 1f-5
        @test rp.volume_residual[2] ≈ 0.25f0 * wl[2] atol = 1f-3
        @test rp.rms_node[2] > rp.rms_node[1]
    end

    # Invalid channel area -> NaN residual for that node, counted as not valid.
    h0 = ones(Float32, n, T)
    r = mb_residual_diagnostics(q, h0, iw; edge_src = src, edge_tgt = tgt,
                                wl = Float32[100, NaN, 0], dt, θ = 1f0)
    @test all(isnan, r.residual[2:3, :])
    @test r.n_valid_node == [T - 1, 0, 0]
    @test isnan(r.rms_node[2])

    @test_throws ArgumentError mb_residual_diagnostics(q, h0[:, 1:3], iw;
        edge_src = src, edge_tgt = tgt, wl, dt)
    @test_throws ArgumentError mb_residual_diagnostics(q, h0, iw;
        edge_src = src, edge_tgt = tgt, wl, dt, θ = 1.5f0)
    @test_throws ArgumentError mb_residual_diagnostics(q[:, 1:1], h0[:, 1:1], iw[:, 1:1];
        edge_src = src, edge_tgt = tgt, wl, dt)
end

@testset "field_volume_bias (layer-free volume bias)" begin
    wl = Float32[100, 200, 0, NaN]                 # nodes 3 and 4 have no valid channel area
    T  = 5
    h_true = fill(1f0, 4, T)
    r0 = field_volume_bias(h_true, h_true, wl)
    @test r0.volume_pbias == 0f0 && r0.volume_drift == 0f0
    r = field_volume_bias(h_true .* 1.1f0, h_true, wl)
    @test r.volume_pbias ≈ 10f0 atol = 1f-3
    @test abs(r.volume_drift) < 1f-3 * 300
    # linearly growing excess: the drift is the per-step slope of the volume difference
    hg = h_true .+ reshape(Float32.(0:T-1), 1, T) .* 0.01f0
    rg = field_volume_bias(hg, h_true, wl)
    @test rg.volume_drift ≈ 0.01f0 * (100 + 200) rtol = 1f-3
    @test rg.volume_pbias > 0
    # NaN depths are ignored node-wise in both fields; no valid data -> NaN
    hn = h_true .* 1.1f0; hn[1, :] .= NaN32
    @test field_volume_bias(hn, h_true, wl).volume_pbias ≈ 10f0 atol = 1f-3
    @test all(isnan, values(field_volume_bias(fill(NaN32, 4, T), h_true, wl)))
    @test_throws DimensionMismatch field_volume_bias(h_true, h_true[:, 1:3], wl)
    @test_throws DimensionMismatch field_volume_bias(h_true, h_true, wl[1:3])
end

@testset "analyze_run: residual for every model, layer diagnostics by formulation" begin
    mktempdir() do tmp
        ds, ms, ts = pl_settings(tmp)
        run_dir = joinpath(tmp, "pl")
        prep = preprocess_run(ds, ms, ts)
        tr   = train_run(prep, ds, ms, ts)
        inf  = infer_run(tr.model, prep, ms, ts; dirs = (; output = joinpath(run_dir, "output")))
        dirs = (; output = joinpath(run_dir, "output"), plots = joinpath(run_dir, "plots"),
                  metrics = joinpath(run_dir, "metrics"), model = joinpath(run_dir, "model"))
        vars = WflowRoutingGNN.DOMAIN_VARS[ms.domain]["state"]
        qi, hi = findfirst(==("river_q"), vars), findfirst(==("river_h"), vars)

        # No model supplied: the residual is still produced, layer diagnostics are not.
        # This fixture requires gauge-based outlet selection.
        res = analyze_run(prep, ms, ts; dirs, infer = inf, outlet_gauge_var = "gauges_grdc")
        @test res.mb_residual !== nothing
        @test res.mb_floor === nothing && res.mb_stiffness === nothing
        @test isfile(joinpath(dirs.metrics, "mb_residual.csv"))
        @test isfile(joinpath(dirs.metrics, "mb_residual_by_node.csv"))
        @test !isfile(joinpath(dirs.metrics, "mb_floor_fraction_by_node.csv"))
        toml = TOML.parsefile(joinpath(dirs.metrics, "metrics.toml"))
        @test haskey(toml, "mass_balance_residual")
        @test haskey(toml["mass_balance_residual"]["pred"], "rms")
        @test haskey(toml["mass_balance_residual"]["reference"], "rms")
        @test haskey(toml["mass_balance_residual"], "volume_pbias")   # layer-free, any model
        @test !haskey(toml, "mass_balance_floor")
        # theta arm: q is the carried state, h the readout; analytic gain is its companion
        @test toml["formulation"]["kind"] == "theta_kinematic_wave"
        @test toml["formulation"]["carried_state"] == "river_q"
        @test toml["formulation"]["readout"] == "river_h"
        @test haskey(toml["formulation"], "h_loss_weight")
        @test toml["stability"]["rollout_contraction"] ≥ 0
        @test haskey(toml["stability"], "analytic_gain")
        @test !haskey(toml["stability"], "backbone_rho_median")
        @test haskey(toml["training_stability"], "final_mb_gain")
        rows = readlines(joinpath(dirs.metrics, "mb_residual.csv"))
        @test length(rows) == inf.val_n_timesteps          # header + (T-1) steps
        @test length(readlines(joinpath(dirs.metrics, "mb_residual_by_node.csv"))) ==
              prep.n_nodes + 1

        # With the MB model: the layer-free residual of the predicted fields agrees
        # with the layer-internal h_raw (pred_h − h_raw is the floor correction only).
        res_m = analyze_run(prep, ms, ts; dirs, model = tr.model, infer = inf,
                            outlet_gauge_var = "gauges_grdc")
        @test res_m.mb_floor !== nothing && res_m.volume_budget !== nothing
        @test res_m.mb_residual.pred.rms ≈ res.mb_residual.pred.rms
        toml_m = TOML.parsefile(joinpath(dirs.metrics, "metrics.toml"))
        @test haskey(toml_m, "mass_balance_floor")
        @test haskey(toml_m, "mass_balance_stiffness")
        @test haskey(toml_m, "volume_budget")

        diags = rollout_mb_diagnostics(tr.model, prep.dataset.val, prep.static_arr)
        # Feed the layer's own q, h and lateral-inflow series so only the equation is
        # compared. (The NetCDF comes from a separate rollout; once the lateral inflow
        # is applied this tiny model is stiff enough that its roundoff differences to
        # the diagnostics rollout are amplified to metres in h.)
        iw = diags.inwater
        wl = prep.postscale["river_q"] ./ prep.postscale["river_h"]
        r = mb_residual_diagnostics(diags.pred_q, diags.pred_h, iw;
                                    edge_src = prep.edge_src, edge_tgt = prep.edge_tgt,
                                    wl, dt = prep.dt, θ = ms.mb_theta)
        # The residual of step t-1 -> t equals h[t] - h_raw[t] up to the roundoff of the
        # two evaluation orders.
        expected = diags.pred_h[:, 2:end] .- diags.h_raw[:, 2:end]
        ok = isfinite.(expected) .& isfinite.(r.residual)
        scale = max(1f0, maximum(abs, diags.pred_h[isfinite.(diags.pred_h)]))
        @test maximum(abs.(r.residual[ok] .- expected[ok])) < 1f-3 * scale

        # A model without a mass-balance layer: residual only.
        ms_none = ModelSettings(domain = "river", hidden_dim = 8, nlayers = 1,
                                mb_formulation = "none")
        tr_none = train_run(prep, ds, ms_none, ts)
        @test !WflowRoutingGNN.has_mass_balance(tr_none.model.mass_balance)
        @test rollout_mb_diagnostics(tr_none.model, prep.dataset.val, prep.static_arr) === nothing
        inf_n = infer_run(tr_none.model, prep, ms_none, ts; dirs = (; output = dirs.output))
        res_n = analyze_run(prep, ms_none, ts; dirs, model = tr_none.model, infer = inf_n,
                            outlet_gauge_var = "gauges_grdc")
        @test res_n.mb_residual !== nothing && isfinite(res_n.mb_residual.pred.rms)
        @test res_n.mb_floor === nothing && res_n.mb_stiffness === nothing &&
              res_n.volume_budget === nothing
        toml_n = TOML.parsefile(joinpath(dirs.metrics, "metrics.toml"))
        @test haskey(toml_n, "mass_balance_residual")
        @test !haskey(toml_n, "mass_balance_floor")
        @test !haskey(toml_n, "volume_budget")
        @test toml_n["formulation"]["kind"] == "none"
        @test toml_n["formulation"]["carried_state"] == "all"
        @test haskey(toml_n["stability"], "rollout_contraction")   # defined for every model
        @test !haskey(toml_n["stability"], "analytic_gain")
        @test !haskey(toml_n["stability"], "backbone_rho_max")
        @test !haskey(toml_n, "residual_saturation")
        @test !isfile(joinpath(dirs.metrics, "residual_saturation_by_node.csv"))
        @test all(isfinite, tr_none.losses.val_contraction)
    end
end

@testset "muskingum_continuity hybrid: train -> infer -> analyze end to end" begin
    mktempdir() do tmp
        ds, _, ts = pl_settings(tmp)
        ms  = ModelSettings(domain = "river", hidden_dim = 8, nlayers = 1,
                            mb_formulation = "muskingum_continuity")
        run_dir = joinpath(tmp, "pl")
        prep = preprocess_run(ds, ms, ts)
        tr   = train_run(prep, ds, ms, ts)
        @test tr.model.mass_balance isa MuskingumContinuityHybrid
        @test all(isfinite, tr.losses.train_rollout)
        @test load_model_settings(joinpath(run_dir, "model", "model_settings.toml")).mb_formulation ==
              "muskingum_continuity"

        inf  = infer_run(tr.model, prep, ms, ts; dirs = (; output = joinpath(run_dir, "output")))
        dirs = (; output = joinpath(run_dir, "output"), plots = joinpath(run_dir, "plots"),
                  metrics = joinpath(run_dir, "metrics"), model = joinpath(run_dir, "model"))
        res = analyze_run(prep, ms, ts; dirs, model = tr.model, infer = inf,
                          outlet_gauge_var = "gauges_grdc")
        @test res.mb_residual !== nothing && isfinite(res.mb_residual.pred.rms)
        @test res.volume_budget === nothing && res.mb_stiffness === nothing
        csv = joinpath(dirs.metrics, "mb_backbone_contraction_by_node.csv")
        @test isfile(csv)
        @test length(readlines(csv)) == prep.n_nodes + 1
        @test rollout_mb_diagnostics(tr.model, prep.dataset.val, prep.static_arr) === nothing
        @test all(0 .< backbone_contraction(tr.model.mass_balance) .< 1)

        # Hybrid arm: h is the carried state, q the readout; backbone spectrum is its companion
        toml_h = TOML.parsefile(joinpath(dirs.metrics, "metrics.toml"))
        @test toml_h["formulation"]["kind"] == "muskingum_continuity"
        @test toml_h["formulation"]["carried_state"] == "river_h"
        @test toml_h["formulation"]["readout"] == "river_q"
        @test toml_h["stability"]["rollout_contraction"] ≥ 0
        @test toml_h["stability"]["backbone_rho_max"] ≈
              maximum(backbone_contraction(tr.model.mass_balance)) rtol = 1e-4
        @test haskey(toml_h["stability"], "backbone_rho_median")
        @test !haskey(toml_h["stability"], "analytic_gain") && !haskey(toml_h["stability"], "q_to_h_amp")
        # the backbone median is no longer mislabelled as the theta gain
        @test !haskey(toml_h["training_stability"], "final_mb_gain")
        @test !haskey(toml_h["training_stability"], "final_amp")
        @test haskey(toml_h["mass_balance_residual"], "volume_pbias")
        @test all(isfinite, tr.losses.val_contraction)

        # residual saturation: per-node CSV and pooled [residual_saturation] table
        @test haskey(toml_h, "residual_saturation")
        rs = toml_h["residual_saturation"]
        @test 0 ≤ rs["frac_cap_pos"] ≤ 1 && 0 ≤ rs["frac_cap_neg"] ≤ 1
        @test rs["frac_cap_pos"] + rs["frac_cap_neg"] ≤ 1
        @test 0 ≤ rs["abs_mean"] ≤ rs["abs_max"] ≤ 1
        @test rs["tau"] ≈ RESIDUAL_CAP_TAU
        rcsv = readlines(joinpath(dirs.metrics, "residual_saturation_by_node.csv"))
        @test length(rcsv) == prep.n_nodes + 1
        @test rcsv[1] == "node_idx,K_s,contraction,frac_cap_pos,frac_cap_neg,abs_mean,abs_max,n_valid"
        @test all(length(split(l, ",")) == 8 for l in rcsv)
        sat = rollout_residual_saturation(tr.model, prep.dataset.val, prep.static_arr)
        @test rs["frac_cap_pos"] ≈ sat.frac_cap_pos atol = 1e-5
        @test rs["n_valid"] == sat.n_valid
    end
end