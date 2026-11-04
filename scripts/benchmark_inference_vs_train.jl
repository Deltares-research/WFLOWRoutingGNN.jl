"""
benchmark_inference_vs_train.jl

Reconcile the two per-step numbers that were being conflated:

  * a *rollout / inference* step  = one forward pass, and
  * a *training* step             = forward + backward (+ optimiser update).

For a trained experiment it loads the model and graph time series, then times —
on the SAME model, graph, static features and device, with a warm-up and a
`CUDA.synchronize()` after every timed call — three quantities:

    1. forward-only            model(g, state, forcing, static, forcing_next)
    2. forward + backward      Flux.withgradient(loss_function, model)
    3. full training step      (2) + ClipNorm + Adam Flux.update!

All three use exactly the same code paths as `rollout` (1) and `train_model!`
(2, 3), at the training `strategy.current_steps` horizon (1 for a 1-step model)
and `noise_scale = 0`.  This makes the forward:backward:update ratio explicit so
the honest inference cost of the surrogate is unambiguous.

Usage:
    julia --project=. scripts/benchmark_inference_vs_train.jl <experiment_dir> [options]

Options (all optional):
    --staticmaps PATH   Override staticmaps.nc path (default: from config).
    --output     PATH   Override output.nc path     (default: from config).
    --reps       N      Number of timed repetitions per quantity (default: 30).
    --warmup     N      Number of discarded warm-up calls          (default: 3).
    --index      K      Which timestep (graph index) to benchmark  (default: 1).
    --devices  LIST     Comma-separated devices: cpu,gpu
                        (default: cpu plus gpu when CUDA is functional).
    --perf_out PATH     Optional performance TOML output path
                        (default: <experiment_dir>/metrics/performance.toml).

Example:
    julia --project=. scripts/benchmark_inference_vs_train.jl experiments/test_sava_v081 \
        --reps 50 --devices cpu,gpu
"""

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using WflowRoutingGNN: load_prep, load_model, load_model_settings,
                      load_train_settings, loss_function, TrainingStrategy
using Flux
using CUDA
using Statistics
using Printf
using Dates
import TOML

# ── CLI parsing ───────────────────────────────────────────────────────────────
function parse_args(args)
    isempty(args) && error("usage: benchmark_inference_vs_train.jl <run_dir> " *
                           "[--reps N] [--warmup N] [--index K] [--devices cpu,gpu] [--perf_out PATH]")
    exp_dir = args[1]
    opts = Dict{String,String}()
    i = 2
    while i <= length(args)
        a = args[i]
        startswith(a, "--") || error("unexpected argument: $a")
        key = a[3:end]
        i + 1 <= length(args) || error("missing value for --$key")
        opts[key] = args[i+1]
        i += 2
    end
    return exp_dir, opts
end

const EXP_DIR, OPTS = parse_args(ARGS)

# ── Load run bundle + trained model (staged pipeline layout) ──────────────────
dirs  = W._run_dirs(EXP_DIR)
isdir(dirs.model) || error("no model/ dir in $EXP_DIR (is this a trained run?)")
@info "Loading run bundle from $EXP_DIR"
ms   = load_model_settings(joinpath(dirs.model, "model_settings.toml"))
ts   = load_train_settings(joinpath(dirs.model, "train_settings.toml"))
prep = load_prep(EXP_DIR)
model = load_model(prep, ms, dirs.model; batch_size = 1)
@info "Restored trained weights from $(joinpath(dirs.model, "model.jld2"))"

# Flatten the overlapping windows of a split into a consecutive single-graph
# series (same flattening as `evaluate_trajectory`).
_flatten(split) = vcat(split[1], [w[end] for w in split[2:end]])
graphs    = !isempty(prep.dataset.val) ? _flatten(prep.dataset.val) :
                                         _flatten(prep.dataset.train)
static_arr = prep.static_arr

# ── Benchmark inputs ──────────────────────────────────────────────────────────
reps   = haskey(OPTS, "reps")   ? parse(Int, OPTS["reps"])   : 30
warmup = haskey(OPTS, "warmup") ? parse(Int, OPTS["warmup"]) : 3
idx    = haskey(OPTS, "index")  ? parse(Int, OPTS["index"])  : 1
(1 <= idx < length(graphs)) || error("--index must be in 1 … $(length(graphs) - 1)")

# One training step at the model's own horizon, matching train_model! exactly:
# batch = [g_t, g_{t+1}, …], strategy.current_steps steps ahead, noise off.
nsteps   = ts.strategy.current_steps
noise0   = ts.strategy.noise_scale
strategy = TrainingStrategy(ts.strategy.steps, ts.strategy.durations, 0f0;
                            h_loss_weight = ts.strategy.h_loss_weight)
strategy.current_steps = nsteps
(idx + nsteps <= length(graphs)) ||
    error("--index $idx + horizon $nsteps exceeds graph count $(length(graphs))")

batch_cpu = [graphs[idx + k] for k in 0:nsteps]      # nsteps+1 graphs

# Devices
requested = haskey(OPTS, "devices") ?
    Symbol.(strip.(split(OPTS["devices"], ","))) :
    (CUDA.functional() ? [:cpu, :gpu] : [:cpu])
devices = Symbol[]
for d in requested
    d in (:cpu, :gpu) || error("unknown device: $d (use cpu or gpu)")
    if d == :gpu && !CUDA.functional()
        @warn "GPU requested but CUDA is not functional; skipping GPU tests"
        continue
    end
    push!(devices, d)
end
isempty(devices) && error("no runnable devices")

@info @sprintf("graph: %d nodes  |  horizon (current_steps): %d  |  reps: %d  |  warmup: %d",
               graphs[idx].num_nodes, nsteps, reps, warmup)
if noise0 != 0f0
    @info @sprintf("note: training noise_scale=%.3g disabled for timing (deterministic inputs)", noise0)
end

# ── Timing helper ─────────────────────────────────────────────────────────────
# Runs `f` `warmup` times (discarded) then `reps` times (timed), calling `sync`
# after every call.  Returns per-call times in milliseconds.
function timeit(f, sync, warmup, reps)
    for _ in 1:warmup
        f(); sync()
    end
    ts_ms = Vector{Float64}(undef, reps)
    for r in 1:reps
        t0 = time_ns()                      # nanosecond counter: ~2 ms GPU steps
        f(); sync()                         # would be lost to time()'s ~1 ms grid
        ts_ms[r] = (time_ns() - t0) / 1e6
    end
    return ts_ms
end

statline(v) = (min = minimum(v), median = median(v),
               mean = Statistics.mean(v),
               std = length(v) > 1 ? std(v) : 0.0, max = maximum(v))

results = NamedTuple[]

for dev in devices
    dev_fn = dev == :gpu ? Flux.gpu : identity
    sync   = dev == :gpu ? (() -> CUDA.synchronize()) : (() -> nothing)

    model_d  = dev_fn(model)
    static_d = dev_fn(Array{Float32}(static_arr))
    batch_d  = dev_fn.(batch_cpu)

    g0    = batch_d[1]
    state = g0.ndata.state
    f_now = g0.ndata.forcing
    f_nxt = batch_d[2].ndata.forcing

    # 3-D forcing buffer + 3-D output buffer so the rollout-step closure below
    # performs the same array slicing/copying as the real `rollout` loop body:
    # slice forcing[:,:,t] and forcing[:,:,t+1], and store state into states[:,:,t].
    n_state   = size(state, 1)
    n_nodes   = size(state, 2)
    n_forcing = size(f_now, 1)
    forcing3  = dev_fn(Array{Float32}(cat(Array(Flux.cpu(f_now)), Array(Flux.cpu(f_nxt)); dims = 3)))
    states3   = similar(state, n_state, n_nodes, 1)

    # Fresh optimiser identical to train_model! (ClipNorm ∘ Adam).
    rule = ts.grad_clip > 0 ?
        Flux.Optimisers.OptimiserChain(
            Flux.Optimisers.ClipNorm(Float32(ts.grad_clip); throw = false),
            Adam(ts.lr_start)) :
        Adam(ts.lr_start)
    opt_state = Flux.setup(rule, model_d)

    # 1. forward-only inference (pure model call, no bookkeeping)
    fwd() = model_d(g0, state, f_now, static_d, f_nxt)
    t_fwd = timeit(fwd, sync, warmup, reps)

    # 1b. rollout step: forward + forcing slices + state store (the real
    #     `rollout` loop body). Extra ops vs. `fwd` are two forcing slices and
    #     one store into the output buffer — each a separate GPU kernel launch.
    function roll()
        f_next = forcing3[:, :, 2]
        st     = model_d(g0, state, forcing3[:, :, 1], static_d, f_next)
        states3[:, :, 1] = st
        return st
    end
    t_roll = timeit(roll, sync, warmup, reps)

    # 2. forward + backward (gradient), same loss as training
    grad() = Flux.withgradient(m -> loss_function(m, batch_d, strategy, static_d), model_d)
    t_grad = timeit(grad, sync, warmup, reps)

    # 3. full training step: gradient + optimiser update
    function step()
        _, gs = Flux.withgradient(m -> loss_function(m, batch_d, strategy, static_d), model_d)
        Flux.update!(opt_state, model_d, gs[1])
    end
    t_step = timeit(step, sync, warmup, reps)

    push!(results, (device = dev, kind = "forward (pure model)",  t = t_fwd))
    push!(results, (device = dev, kind = "rollout step",          t = t_roll))
    push!(results, (device = dev, kind = "fwd+bwd (gradient)",    t = t_grad))
    push!(results, (device = dev, kind = "full train step",       t = t_step))
end

# ── Persist summary for downstream agents ────────────────────────────────────
perf_out = get(OPTS, "perf_out", joinpath(EXP_DIR, "metrics", "performance.toml"))

_round6(x) = (x isa Real && isfinite(x)) ? round(Float64(x); sigdigits = 6) : x

function _load_toml_or_empty(path)
    if isfile(path)
        try
            return TOML.parsefile(path)
        catch err
            @warn "Could not parse existing performance TOML at $path; overwriting with fresh content." exception=(err, catch_backtrace())
        end
    end
    return Dict{String,Any}()
end

ivt_tbl = Dict{String,Any}(
    "timestamp" => string(now()),
    "experiment_dir" => EXP_DIR,
    "graph_index" => idx,
    "n_nodes" => graphs[idx].num_nodes,
    "horizon_steps" => nsteps,
    "reps" => reps,
    "warmup" => warmup,
    "cuda_functional" => CUDA.functional(),
)

for r in results
    s = statline(r.t)
    key = replace(lowercase(r.kind), r"[^a-z0-9]+" => "_")
    ivt_tbl["$(r.device)_$(key)"] = Dict(
        "min_ms" => _round6(s.min),
        "median_ms" => _round6(s.median),
        "mean_ms" => _round6(s.mean),
        "std_ms" => _round6(s.std),
        "max_ms" => _round6(s.max),
    )
end

for dev in devices
    fi = findfirst(r -> r.device == dev && r.kind == "forward (pure model)", results)
    ri = findfirst(r -> r.device == dev && r.kind == "rollout step",         results)
    gi = findfirst(r -> r.device == dev && r.kind == "fwd+bwd (gradient)",   results)
    si = findfirst(r -> r.device == dev && r.kind == "full train step",      results)
    if !isnothing(fi) && !isnothing(ri) && !isnothing(gi) && !isnothing(si)
        f = median(results[fi].t); r = median(results[ri].t)
        g = median(results[gi].t); s = median(results[si].t)
        ivt_tbl["$(dev)_ratios"] = Dict(
            "rollout_over_forward" => _round6(r / f),
            "gradient_over_forward" => _round6(g / f),
            "train_step_over_forward" => _round6(s / f),
        )
    end
end

root = _load_toml_or_empty(perf_out)
root["inference_vs_train_benchmark"] = ivt_tbl
mkpath(dirname(abspath(perf_out)))
open(perf_out, "w") do io
    TOML.print(io, root)
end
@info "Wrote inference-vs-train benchmark summary to $perf_out"

# ── Report ────────────────────────────────────────────────────────────────────
println()
println("="^92)
println("INFERENCE vs TRAINING STEP  |  model: $(EXP_DIR)  |  $(graphs[idx].num_nodes) nodes  |  horizon $(nsteps)")
println("="^92)
@printf("%-6s %-22s | %8s %8s %8s %8s %8s\n",
        "device", "operation", "min", "median", "mean", "std", "max")
println("  (times in ms per step)")
println("-"^92)
for r in results
    s = statline(r.t)
    @printf("%-6s %-22s | %8.3f %8.3f %8.3f %8.3f %8.3f\n",
            string(r.device), r.kind, s.min, s.median, s.mean, s.std, s.max)
end
println("-"^92)

# Ratios per device: how much each step costs relative to one pure forward pass.
for dev in devices
    fi = findfirst(r -> r.device == dev && r.kind == "forward (pure model)", results)
    ri = findfirst(r -> r.device == dev && r.kind == "rollout step",         results)
    gi = findfirst(r -> r.device == dev && r.kind == "fwd+bwd (gradient)",   results)
    si = findfirst(r -> r.device == dev && r.kind == "full train step",      results)
    if !isnothing(fi) && !isnothing(ri) && !isnothing(gi) && !isnothing(si)
        f = median(results[fi].t); r = median(results[ri].t)
        g = median(results[gi].t); s = median(results[si].t)
        @printf("%-6s  rollout/fwd = %.2fx   |   gradient/fwd = %.2fx   |   full train step/fwd = %.2fx\n",
                string(dev), r / f, g / f, s / f)
    end
end
println("="^92)
