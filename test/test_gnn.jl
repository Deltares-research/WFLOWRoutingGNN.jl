using Test
using Flux
using GraphNeuralNetworks
using SparseArrays

# ── Constants derived from DOMAIN_VARS["river"] ────────────────────────────
const GNN_DOMAIN    = "river"
const GNN_VARS      = DOMAIN_VARS[GNN_DOMAIN]
const GNN_N_STATE   = length(GNN_VARS["state"])
const GNN_N_FORCING = length(GNN_VARS["forcing"])
const GNN_N_STATIC  = length(GNN_VARS["static"])
const GNN_IN_DIM    = GNN_N_STATE + GNN_N_FORCING + GNN_N_STATIC
const GNN_HIDDEN    = 16
const GNN_NLAYERS   = 2
const GNN_N_NODES   = 10
const GNN_N_EDGES   = 20

@testset "_activation_name" begin

    @testset "known activations return their name" begin
        @test WflowRoutingGNN._activation_name(swish)    == "swish"
        @test WflowRoutingGNN._activation_name(relu)     == "relu"
        @test WflowRoutingGNN._activation_name(identity) == "identity"
    end

    @testset "unknown activation throws ArgumentError" begin
        @test_throws ArgumentError WflowRoutingGNN._activation_name(x -> x^2)
        @test_throws ArgumentError WflowRoutingGNN._activation_name(cos)
    end

end

@testset "ModelSettings TOML round-trip" begin

    s = ModelSettings(domain          = GNN_DOMAIN,
                      hidden_dim      = GNN_HIDDEN,
                      nlayers         = GNN_NLAYERS,
                      enc_activation  = relu,
                      proc_activation = tanh,
                      mb_theta        = 0.5f0,
                      mb_augment_decoder = true,
                      include_log_upstream_area = true,
                      mb_smooth_h_floor = true,
                      mb_h_floor_softness = 0.02f0,
                      mb_sigma_h_floor = 0.5f0,
                      mb_sigma_q_floor = 0.1f0,
                      mb_sigma_inwater_floor = 0.2f0,
                      mb_inwater_unscale = false)

    path = tempname() * ".toml"
    save_model_settings(path, s)
    s2 = load_model_settings(path)
    rm(path)

    @test s2.domain          == s.domain
    @test s2.hidden_dim      == s.hidden_dim
    @test s2.nlayers         == s.nlayers
    @test s2.enc_activation  === s.enc_activation
    @test s2.proc_activation === s.proc_activation
    @test s2.mb_theta        == s.mb_theta
    @test s2.mb_augment_decoder == s.mb_augment_decoder
    @test s2.include_log_upstream_area == s.include_log_upstream_area
    @test s2.mb_smooth_h_floor == s.mb_smooth_h_floor
    @test s2.mb_h_floor_softness == s.mb_h_floor_softness
    @test s2.mb_sigma_h_floor == s.mb_sigma_h_floor
    @test s2.mb_sigma_q_floor == s.mb_sigma_q_floor
    @test s2.mb_sigma_inwater_floor == s.mb_sigma_inwater_floor
    @test s2.mb_inwater_unscale == false

    # Default is the corrected physics; a settings file without the key is a
    # pre-R5b checkpoint and must reload with the legacy behaviour.
    @test ModelSettings(domain = GNN_DOMAIN).mb_inwater_unscale
    path_legacy = tempname() * ".toml"
    save_model_settings(path_legacy, ModelSettings(domain = GNN_DOMAIN))
    d = WflowRoutingGNN.TOML.parsefile(path_legacy)
    @test haskey(d, "mb_inwater_unscale")
    delete!(d, "mb_inwater_unscale")
    open(path_legacy, "w") do io
        WflowRoutingGNN.TOML.print(io, d)
    end
    @test !load_model_settings(path_legacy).mb_inwater_unscale
    rm(path_legacy)

end

@testset "WflowGNN construction from ModelSettings" begin

    s = ModelSettings(domain     = GNN_DOMAIN,
                      hidden_dim = GNN_HIDDEN,
                      nlayers    = GNN_NLAYERS)
    m = WflowGNN(s)

    @testset "encoder shape" begin
        @test size(m.encoder.weight) == (GNN_HIDDEN, GNN_IN_DIM)
    end

    @testset "processor has correct number of layers" begin
        @test length(m.processor.layers) == GNN_NLAYERS
    end

    @testset "decoder shape" begin
        @test size(m.decoder.weight) == (GNN_N_STATE, GNN_HIDDEN)
    end

end

@testset "WflowGNN optional log-upstream-area feature" begin
    s = ModelSettings(domain = GNN_DOMAIN,
                      hidden_dim = GNN_HIDDEN,
                      nlayers = GNN_NLAYERS,
                      include_log_upstream_area = true)
    m = WflowGNN(s)

    @test size(m.encoder.weight) == (GNN_HIDDEN, GNN_IN_DIM + 1)

    static = rand(Float32, GNN_N_STATIC + 1, GNN_N_NODES)
    g = rand_graph(GNN_N_NODES, GNN_N_EDGES,
                   ndata = (state   = rand(Float32, GNN_N_STATE,   GNN_N_NODES),
                            forcing = rand(Float32, GNN_N_FORCING, GNN_N_NODES)))
    out = m(g, g.ndata.state, g.ndata.forcing, static, g.ndata.forcing)
    @test size(out) == (GNN_N_STATE, GNN_N_NODES)
    @test all(isfinite, out)
end

@testset "WflowGNN forward pass" begin

    s = ModelSettings(domain     = GNN_DOMAIN,
                      hidden_dim = GNN_HIDDEN,
                      nlayers    = GNN_NLAYERS)
    m = WflowGNN(s)

    static = rand(Float32, GNN_N_STATIC, GNN_N_NODES)
    g = rand_graph(GNN_N_NODES, GNN_N_EDGES,
                   ndata = (state   = rand(Float32, GNN_N_STATE,   GNN_N_NODES),
                            forcing = rand(Float32, GNN_N_FORCING, GNN_N_NODES)))

    out = m(g, g.ndata.state, g.ndata.forcing, static, g.ndata.forcing)

    @testset "output has shape (n_state, n_nodes)" begin
        @test size(out) == (GNN_N_STATE, GNN_N_NODES)
    end

    @testset "output is a Float32 array" begin
        @test eltype(out) == Float32
    end

    @testset "output differs from input state (model is not identity)" begin
        @test out != g.ndata.state
    end

end

@testset "WflowGNN mass-balance augmented decoder" begin

    N = GNN_N_NODES
    # Simple chain graph: node i+1 flows into node i (A_routing[i,j]=1 ⇔ j→i).
    src_r = collect(2:N)
    tgt_r = collect(1:(N - 1))
    A_routing = sparse(tgt_r, src_r, ones(Float32, N - 1), N, N)
    # SparseConv adjacency: routing edges + self-loops.
    A_self = sparse(vcat(tgt_r, collect(1:N)), vcat(src_r, collect(1:N)),
                    ones(Float32, (N - 1) + N), N, N)

    pq = fill(2.0f0, N)
    ph = fill(0.5f0, N)
    mb = WflowRoutingGNN.ThetaKinematicWave(
        pq, ph, ph ./ pq,
        fill(0.0f0, N), fill(1.0f0, N),
        fill(0.0f0, N), fill(1.0f0, N),
        fill(0.0f0, N), fill(1.0f0, N),
        fill(1.0f0, N),
        86400.0f0,
        A_routing, nothing, 0, 1.0f0,
        false, 0.05f0,
    )

    s_base = ModelSettings(domain = GNN_DOMAIN, hidden_dim = GNN_HIDDEN,
                           nlayers = GNN_NLAYERS)
    s_aug  = ModelSettings(domain = GNN_DOMAIN, hidden_dim = GNN_HIDDEN,
                           nlayers = GNN_NLAYERS, mb_augment_decoder = true)

    m_base = WflowGNN(s_base, mb, A_self)
    m_aug  = WflowGNN(s_aug,  mb, A_self)

    @testset "decoder input widths" begin
        @test size(m_base.decoder.weight, 2) == GNN_HIDDEN
        @test size(m_aug.decoder.weight, 2)  == GNN_HIDDEN + WflowRoutingGNN.MB_DECODER_FEATURES
        @test m_aug.augment_mb
        @test !m_base.augment_mb
    end

    @testset "adjacency fields have concrete types (type-stable forward)" begin
        sc = m_base.processor.layers[1]
        @test isconcretetype(typeof(sc))
        @test isconcretetype(fieldtype(typeof(sc), :A))
        @test isconcretetype(fieldtype(typeof(sc), :A_batched))   # Nothing
        @test isconcretetype(typeof(m_base.mass_balance))
        @test isconcretetype(fieldtype(typeof(m_base.mass_balance), :A_routing))
        # precompute_batched rebuilds the struct with concrete batched types
        mb_b = WflowRoutingGNN.precompute_batched(m_base.mass_balance, 2)
        sc_b = WflowRoutingGNN.precompute_batched(sc, 2)
        @test isconcretetype(typeof(mb_b)) && isconcretetype(typeof(sc_b))
        @test !isnothing(mb_b.A_routing_batched) && !isnothing(sc_b.A_batched)
        @test Flux.cpu(sc_b) isa typeof(sc_b)
    end

    g = rand_graph(N, GNN_N_EDGES,
                   ndata = (state   = rand(Float32, GNN_N_STATE,   N),
                            forcing = rand(Float32, GNN_N_FORCING, N)))
    static = rand(Float32, GNN_N_STATIC, N)

    @testset "mb_decoder_features shapes" begin
        uq, he = WflowRoutingGNN.mb_decoder_features(mb, g, g.ndata.state, g.ndata.forcing)
        @test size(uq) == (1, N)
        @test size(he) == (1, N)
        @test all(isfinite, uq)
        @test all(isfinite, he)
    end

    @testset "augmented forward pass keeps exact mass-balance output shape" begin
        out = m_aug(g, g.ndata.state, g.ndata.forcing, static, g.ndata.forcing)
        @test size(out) == (GNN_N_STATE, N)
        @test eltype(out) == Float32
        @test all(isfinite, out)
    end

    @testset "mass-balance forward floors propagated q to non-negative" begin
        m_floor = deepcopy(m_base)
        m_floor.decoder.weight .= 0f0
        m_floor.decoder.bias   .= -100f0  # force large negative Δq at every node

        state_in = copy(g.ndata.state)
        state_in[1:1, :] .= 0.1f0
        out = m_floor(g, state_in, g.ndata.forcing, static, g.ndata.forcing)

        # With pq=2, μq=0, σq=1 in this fixture, physical floor at 0 maps to q_norm=0.
        @test all(out[1:1, :] .>= 0f0)
        @test maximum(abs, out[1:1, :]) <= 1f-6
    end

    @testset "gradient flows through the augmented decoder" begin
        gs = gradient(m_aug) do model
            sum(model(g, g.ndata.state, g.ndata.forcing, static, g.ndata.forcing))
        end
        @test gs[1].decoder.weight !== nothing
        @test all(isfinite, gs[1].decoder.weight)
    end

end

@testset "mass-balance formulation hierarchy" begin

    N = GNN_N_NODES
    src_r = collect(2:N)
    tgt_r = collect(1:(N - 1))
    A_routing = sparse(tgt_r, src_r, ones(Float32, N - 1), N, N)
    A_self = sparse(vcat(tgt_r, collect(1:N)), vcat(src_r, collect(1:N)),
                    ones(Float32, (N - 1) + N), N, N)

    ph = fill(0.5f0, N)
    pq = fill(2.0f0, N)
    mb = WflowRoutingGNN.ThetaKinematicWave(
        pq, ph, ph ./ pq,
        fill(0.0f0, N), fill(1.0f0, N),
        fill(0.0f0, N), fill(1.0f0, N),
        fill(0.0f0, N), fill(1.0f0, N),
        fill(1.0f0, N),
        86400.0f0, A_routing, nothing, 0, 1.0f0, false, 0.05f0)

    s = ModelSettings(domain = GNN_DOMAIN, hidden_dim = GNN_HIDDEN, nlayers = GNN_NLAYERS)
    g = rand_graph(N, GNN_N_EDGES,
                   ndata = (state   = rand(Float32, GNN_N_STATE,   N),
                            forcing = rand(Float32, GNN_N_FORCING, N)))
    static = rand(Float32, GNN_N_STATIC, N)
    nomb   = WflowRoutingGNN.NoMassBalance()

    @testset "type hierarchy" begin
        @test nomb isa WflowRoutingGNN.MassBalanceFormulation
        @test mb   isa WflowRoutingGNN.MassBalanceFormulation
        @test WflowRoutingGNN.MassBalanceLayer === WflowRoutingGNN.ThetaKinematicWave
        @test !WflowRoutingGNN.has_mass_balance(nomb)
        @test WflowRoutingGNN.has_mass_balance(mb)
    end

    @testset "models never hold `nothing`" begin
        @test WflowGNN(s).mass_balance isa WflowRoutingGNN.NoMassBalance
        @test WflowGNN(s, A_self).mass_balance isa WflowRoutingGNN.NoMassBalance
        @test WflowGNN(s, mb).mass_balance === mb
        @test WflowGNN(s, nomb, A_self).mass_balance isa WflowRoutingGNN.NoMassBalance
    end

    @testset "dispatch interface" begin
        @test WflowRoutingGNN.decoder_outputs(nomb, GNN_N_STATE) == GNN_N_STATE
        @test WflowRoutingGNN.decoder_outputs(mb, GNN_N_STATE)   == 1
        @test WflowRoutingGNN.extra_decoder_dim(nomb) == 0
        @test WflowRoutingGNN.extra_decoder_dim(mb)   == WflowRoutingGNN.MB_DECODER_FEATURES
        @test WflowRoutingGNN.extra_decoder_features(nomb, g, g.ndata.state, g.ndata.forcing) == ()
        feats = WflowRoutingGNN.extra_decoder_features(mb, g, g.ndata.state, g.ndata.forcing)
        @test length(feats) == WflowRoutingGNN.MB_DECODER_FEATURES

        raw = randn(Float32, 1, N)
        @test WflowRoutingGNN.floor_state(nomb, g, raw) === raw
        @test WflowRoutingGNN.floor_state(mb, g, raw) ==
              WflowRoutingGNN._floor_q_norm_nonnegative(mb, g, raw)
        # pq=2, μq=0, σq=1 ⇒ physical floor at 0 is normalised 0
        @test all(WflowRoutingGNN.floor_state(mb, g, raw) .>= 0f0)

        state = g.ndata.state
        forcing = g.ndata.forcing
        Δ2 = randn(Float32, GNN_N_STATE, N)
        @test WflowRoutingGNN.apply_formulation(nomb, g, state, forcing, forcing, Δ2) == state .+ Δ2
        Δ1 = randn(Float32, 1, N)
        out = WflowRoutingGNN.apply_formulation(mb, g, state, forcing, forcing, Δ1)
        q_new = WflowRoutingGNN.floor_state(mb, g, state[1:1, :] .+ Δ1)
        @test out == vcat(q_new, mb(g, state, forcing, forcing, q_new))
    end

    @testset "NoMassBalance forward is the residual update" begin
        m = WflowGNN(s, A_self)
        @test size(m.decoder.weight, 1) == GNN_N_STATE
        out = m(g, g.ndata.state, g.ndata.forcing, static, g.ndata.forcing)
        h = m.processor(g, m.encoder(vcat(g.ndata.state, g.ndata.forcing, static)))
        @test out == g.ndata.state .+ m.decoder(h)
    end

    @testset "mb_augment_decoder is ignored without extra decoder features" begin
        s_aug = ModelSettings(domain = GNN_DOMAIN, hidden_dim = GNN_HIDDEN,
                              nlayers = GNN_NLAYERS, mb_augment_decoder = true)
        m = WflowGNN(s_aug, A_self)
        @test !m.augment_mb
        @test size(m.decoder.weight, 2) == GNN_HIDDEN
    end

    @testset "NoMassBalance is field-less and device/batch transparent" begin
        m = WflowGNN(s, A_self)
        @test fieldcount(typeof(m.mass_balance)) == 0
        @test Flux.cpu(m).mass_balance isa WflowRoutingGNN.NoMassBalance
        @test precompute_batched(m, 3).mass_balance isa WflowRoutingGNN.NoMassBalance
        @test isempty(Flux.trainable(m.mass_balance))
    end

    @testset "optimiser setup and gradients work with NoMassBalance" begin
        m = WflowGNN(s, A_self)
        opt = Flux.setup(Flux.Adam(1f-3), m)
        gs = gradient(mm -> sum(mm(g, g.ndata.state, g.ndata.forcing, static, g.ndata.forcing)), m)
        @test all(isfinite, gs[1].decoder.weight)
        Flux.update!(opt, m, gs[1])
        @test all(isfinite, m.decoder.weight)
    end

    @testset "old checkpoints (mass_balance = nothing) still load" begin
        m_src = WflowGNN(s, A_self)
        m_dst = WflowGNN(s, A_self)
        st = Flux.state(m_src)
        st_old = merge(st, (mass_balance = nothing,))
        Flux.loadmodel!(m_dst, st_old)
        @test m_dst.decoder.weight == m_src.decoder.weight
        @test m_dst.encoder.weight == m_src.encoder.weight
        # Current-format state loads too.
        m_dst2 = WflowGNN(s, A_self)
        Flux.loadmodel!(m_dst2, st)
        @test m_dst2.decoder.weight == m_src.decoder.weight
    end

    @testset "θ-kinematic-wave state loads round-trip" begin
        m_src = WflowGNN(s, mb, A_self)
        m_dst = WflowGNN(s, mb, A_self)
        Flux.loadmodel!(m_dst, Flux.state(m_src))
        @test m_dst.decoder.weight == m_src.decoder.weight
    end

end

@testset "mb_formulation setting" begin

    @testset "mb_formulation_kind mapping" begin
        k(; kw...) = mb_formulation_kind(ModelSettings(; domain = "river", kw...))
        @test k() == :theta_kinematic_wave
        @test k(enforce_mass_balance = false) == :none
        @test k(mb_formulation = "none") == :none
        @test k(mb_formulation = "theta_kinematic_wave") == :theta_kinematic_wave
        @test k(mb_formulation = "none", enforce_mass_balance = false) == :none
        @test mb_formulation_kind(ModelSettings(domain = "land")) == :none
        @test_throws ArgumentError k(mb_formulation = "bogus")
    end

    @testset "TOML round-trip and back-compat default" begin
        s = ModelSettings(domain = GNN_DOMAIN, mb_formulation = "none")
        path = tempname() * ".toml"
        save_model_settings(path, s)
        @test load_model_settings(path).mb_formulation == "none"
        # A settings file written before the key existed defaults to the θ-kinematic wave.
        d = WflowRoutingGNN.TOML.parsefile(path)
        delete!(d, "mb_formulation")
        open(path, "w") do io
            WflowRoutingGNN.TOML.print(io, d)
        end
        @test load_model_settings(path).mb_formulation == "theta_kinematic_wave"
        rm(path)
    end

end


# ── SparseConv + precompute_batched on a real (small) river graph ──────────
# (migrated from scripts/smoke_test_sparse.jl; GPU part runs only if CUDA works)
import CUDA, MLUtils

@testset "SparseConv batched / device round-trip on test_model" begin
    sm  = joinpath(@__DIR__, "..", "test_data", "test_model", "staticmaps.nc")
    out = joinpath(@__DIR__, "..", "test_data", "test_model", "run_default", "output.nc")
    graphs, norm_stats, _, postscale, static_arr = build_wflow_graph(sm, out, "river")
    g0 = graphs[1]
    n  = g0.num_nodes
    s, t = edge_index(g0)
    A         = sparse(vcat(t, collect(1:n)), vcat(s, collect(1:n)),
                       ones(Float32, length(s) + n), n, n)
    A_routing = sparse(t, s, ones(Float32, length(s)), n, n)

    ms = ModelSettings(domain = "river")
    mb = ThetaKinematicWave(
        postscale["river_q"], postscale["river_h"],
        postscale["river_h"] ./ postscale["river_q"],
        Float32.(norm_stats["river_q"].mean),  Float32.(norm_stats["river_q"].std),
        Float32.(norm_stats["river_h"].mean),  Float32.(norm_stats["river_h"].std),
        Float32.(norm_stats["river_inwater"].mean), Float32.(norm_stats["river_inwater"].std),
        postscale["river_inwater"],
        Float32(get_timestep(out)), A_routing, nothing, 0, 1.0f0, false, 0.05f0)
    model = WflowGNN(ms, mb, A)

    B = 4
    model_pre = precompute_batched(model, B)
    l1 = model_pre.processor.layers[1]
    @test l1.A_batched isa SparseMatrixCSC
    @test size(l1.A_batched) == (B * n, B * n)
    @test l1.batch_size == B
    @test model_pre.mass_balance.batch_size == B

    n_state   = size(g0.ndata.state, 1)
    n_forcing = size(g0.ndata.forcing, 1)
    n_static  = size(static_arr, 1)

    @testset "CPU batched processor path" begin
        gb = MLUtils.batch(fill(g0, B))
        X  = randn(Float32, n_state + n_forcing + n_static, n * B)
        h  = model_pre.encoder(X)
        o  = model_pre.processor(gb, h)
        @test size(o) == (ms.hidden_dim, n * B)
        @test all(isfinite, o)
    end

    @testset "CPU single-graph path" begin
        o = model(g0, g0.ndata.state, g0.ndata.forcing, static_arr, g0.ndata.forcing)
        @test size(o) == (n_state, n)
        @test all(isfinite, o)
    end

    if CUDA.functional()
        @testset "GPU round-trip and forward" begin
            m_gpu = Flux.gpu(model_pre)
            @test m_gpu.processor.layers[1].A_batched isa CUDA.CUSPARSE.CuSparseMatrixCSR
            m_cpu = Flux.cpu(m_gpu)
            @test m_cpu.processor.layers[1].A_batched isa SparseMatrixCSC

            gb = Flux.gpu(MLUtils.batch(fill(g0, B)))
            Xb = Flux.gpu(randn(Float32, n_state + n_forcing + n_static, n * B))
            o  = m_gpu.processor(gb, m_gpu.encoder(Xb))
            @test size(o) == (ms.hidden_dim, n * B)

            g_gpu = Flux.gpu(g0)
            o1 = m_gpu(g_gpu, g_gpu.ndata.state, g_gpu.ndata.forcing,
                       Flux.gpu(static_arr), g_gpu.ndata.forcing)
            @test size(o1) == (n_state, n)
            @test all(isfinite, Array(o1))
        end
    end
end

@testset "lateral inflow un-scaling (R5b)" begin

    N = GNN_N_NODES
    src_r = collect(2:N)
    tgt_r = collect(1:(N - 1))
    A_self = sparse(vcat(tgt_r, collect(1:N)), vcat(src_r, collect(1:N)),
                    ones(Float32, (N - 1) + N), N, N)

    # Upstream-area-like postscale; preprocessing divides q and inwater by it.
    a  = Float32.(range(10, 100; length = N))
    ph = fill(0.5f0, N)
    stats(μ, σ) = (mean = fill(Float32(μ), N), std = fill(Float32(σ), N))
    norm_stats = Dict("river_q" => stats(0.0, 1.0), "river_h" => stats(0.0, 1.0),
                      "river_inwater" => stats(0.1, 0.5))
    postscale = Dict("river_q" => a, "river_h" => ph, "river_inwater" => a)
    dt = 3600.0f0

    mk(unscale) = WflowRoutingGNN.build_massbalance(
        norm_stats, postscale, src_r, tgt_r, dt;
        θ = 1.0, smooth_h_floor = false, h_floor_softness = 0.05,
        unscale_inwater = unscale)
    mb_fix = mk(true)
    mb_leg = mk(false)

    @testset "build_massbalance toggle" begin
        @test mb_fix.postscale_inwater == a
        @test mb_leg.postscale_inwater == ones(Float32, N)
        @test mk(true).postscale_inwater == a   # default direction is un-scaling
    end

    g = rand_graph(N, GNN_N_EDGES,
                   ndata = (state   = rand(Float32, GNN_N_STATE,   N),
                            forcing = rand(Float32, GNN_N_FORCING, N)))
    state   = g.ndata.state
    forcing = rand(Float32, GNN_N_FORCING, N)
    q_new   = rand(Float32, 1, N) .+ 0.5f0

    # Hand-computed reference of the fully-implicit scheme in physical units.
    q_phys   = a' .* q_new
    upstream = zeros(Float32, 1, N)
    for (s, t) in zip(src_r, tgt_r)
        upstream[1, t] += q_phys[1, s]
    end
    iw_phys  = (forcing[1:1, :] .* 0.5f0 .+ 0.1f0) .* a'   # m³/s
    h_cur    = ph' .* state[2:2, :]
    h_ref    = h_cur .+ dt .* (ph ./ a)' .* (upstream .+ iw_phys .- q_phys)
    h_ref    = max.(h_ref, 0f0)

    @testset "fixed layer matches the physical budget" begin
        out = mb_fix(g, state, forcing, forcing, q_new)
        @test out .* ph' ≈ h_ref rtol = 1f-4 atol = 1f-5
    end

    @testset "legacy layer treats area-scaled inflow as m³/s" begin
        iw_leg = (forcing[1:1, :] .* 0.5f0 .+ 0.1f0)
        h_leg  = max.(h_cur .+ dt .* (ph ./ a)' .* (upstream .+ iw_leg .- q_phys), 0f0)
        out = mb_leg(g, state, forcing, forcing, q_new)
        @test out .* ph' ≈ h_leg rtol = 1f-4 atol = 1f-5
        @test !(out ≈ mb_fix(g, state, forcing, forcing, q_new))
    end

    @testset "explicit branch (θ < 1) and diagnostics use the same scaling" begin
        mb_th = WflowRoutingGNN.build_massbalance(
            norm_stats, postscale, src_r, tgt_r, dt;
            θ = 0.5, smooth_h_floor = false, h_floor_softness = 0.05)
        out = mb_th(g, state, forcing, forcing, q_new)
        @test all(isfinite, out)
        # Same forcing at t and t+1 and q_new == q_curr state ⇒ θ is irrelevant.
        st2 = copy(state); st2[1:1, :] .= q_new
        o_half = mb_th(g, st2, forcing, forcing, q_new)
        o_impl = mb_fix(g, st2, forcing, forcing, q_new)
        @test o_half ≈ o_impl rtol = 1f-4 atol = 1f-5
        _, uf = WflowRoutingGNN.mb_decoder_features(mb_fix, g, st2, forcing)
        @test all(isfinite, uf)
    end

    @testset "device / batching helpers preserve postscale_inwater" begin
        @test Flux.cpu(mb_fix).postscale_inwater == a
        @test precompute_batched(mb_fix, 3).postscale_inwater == a
        @test Flux.cpu(Flux.gpu(mb_fix)).postscale_inwater == a
    end

    @testset "legacy checkpoint state (no postscale_inwater) still loads" begin
        s = ModelSettings(domain = GNN_DOMAIN, hidden_dim = GNN_HIDDEN, nlayers = GNN_NLAYERS)
        m_src = WflowGNN(s, mb_leg, A_self)
        st = Flux.state(m_src)
        mb_st = st.mass_balance
        @test haskey(mb_st, :postscale_inwater)
        st_old = merge(st, (mass_balance = Base.structdiff(mb_st, (postscale_inwater = nothing,)),))
        m_dst = WflowGNN(s, mb_leg, A_self)
        Flux.loadmodel!(m_dst, st_old)
        @test m_dst.mass_balance.postscale_inwater == ones(Float32, N)
        @test m_dst.decoder.weight == m_src.decoder.weight
    end

end
