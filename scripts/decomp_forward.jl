"""
decomp_forward.jl

Decompose a single WflowGNN forward pass into its two phases and time each on a
chosen device:

    decoder_delta   = encoder + processor (SparseConv layers) + decoder
    apply_formulation = mass-balance physics (e.g. the hybrid's P/R SpMMs)

Purpose: attribute per-step inference cost to "network depth" vs "physics
formulation". Uses the same warm-up + CUDA.synchronize() + time_ns() + median
convention as scripts/benchmark_rollout.jl, so numbers are comparable.

Usage:
    julia --project=. scripts/decomp_forward.jl <experiment_dir> [--devices cpu,gpu] [--reps N]
"""

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using WflowRoutingGNN: load_prep, load_model, load_model_settings,
                      load_train_settings, decoder_delta, apply_formulation
using Flux
using CUDA
using Statistics
using Printf

function parse_args(args)
    isempty(args) && error("usage: decomp_forward.jl <experiment_dir> [--devices cpu,gpu] [--reps N]")
    exp_dir = args[1]
    opts = Dict{String,String}()
    i = 2
    while i <= length(args)
        a = args[i]; startswith(a, "--") || error("unexpected arg: $a")
        key = a[3:end]; i + 1 <= length(args) || error("missing value for --$key")
        opts[key] = args[i+1]; i += 2
    end
    return exp_dir, opts
end

const EXP_DIR, OPTS = parse_args(ARGS)
const REPS = haskey(OPTS, "reps") ? parse(Int, OPTS["reps"]) : 40

dirs  = W._run_dirs(EXP_DIR)
ms    = load_model_settings(joinpath(dirs.model, "model_settings.toml"))
ts    = load_train_settings(joinpath(dirs.model, "train_settings.toml"))
prep  = load_prep(EXP_DIR)
model = load_model(prep, ms, dirs.model; batch_size = 1)

_flatten(split) = vcat(split[1], [w[end] for w in split[2:end]])
graphs = !isempty(prep.dataset.val) ? _flatten(prep.dataset.val) : _flatten(prep.dataset.train)
g0         = graphs[1]
static_arr = prep.static_arr

requested = haskey(OPTS, "devices") ? Symbol.(strip.(split(OPTS["devices"], ","))) :
            (CUDA.functional() ? [:cpu, :gpu] : [:cpu])

function timed(f, device, reps)
    sync() = device == :gpu ? CUDA.synchronize() : nothing
    f(); sync()                      # warm-up (JIT + autotune)
    ts_ = Vector{Float64}(undef, reps)
    for r in 1:reps
        t = time_ns(); f(); sync(); ts_[r] = (time_ns() - t) / 1e6  # ms
    end
    (min = minimum(ts_), median = median(ts_), mean = sum(ts_)/reps, max = maximum(ts_))
end

@info @sprintf("E=%s  nodes=%d  layers=%d  mb=%s  reps=%d",
               basename(EXP_DIR), g0.num_nodes, ms.nlayers, ms.mb_formulation, REPS)

for device in requested
    (device == :gpu && !CUDA.functional()) && continue
    dev_fn  = device == :gpu ? Flux.gpu : Flux.cpu
    m       = dev_fn(model)
    g       = dev_fn(g0)
    state   = g.ndata.state
    forcing = dev_fn(Array{Float32}(g0.ndata.forcing))
    static  = dev_fn(Array{Float32}(static_arr))

    full = timed(() -> m(g, state, forcing, static, forcing), device, REPS)
    dd   = timed(() -> decoder_delta(m, g, state, forcing, static), device, REPS)
    Δ    = decoder_delta(m, g, state, forcing, static)
    af   = timed(() -> apply_formulation(m.mass_balance, g, state, forcing, forcing, Δ), device, REPS)

    println()
    println("="^72)
    @printf("FORWARD DECOMPOSITION  |  device=%s  |  %d nodes  |  %d layers  |  %s\n",
            device, g0.num_nodes, ms.nlayers, ms.mb_formulation)
    println("-"^72)
    @printf("%-22s %8s %8s %8s %8s\n", "phase", "min", "median", "mean", "max")
    @printf("%-22s %8.3f %8.3f %8.3f %8.3f\n", "decoder_delta (net)", dd.min, dd.median, dd.mean, dd.max)
    @printf("%-22s %8.3f %8.3f %8.3f %8.3f\n", "apply_formulation (phys)", af.min, af.median, af.mean, af.max)
    @printf("%-22s %8.3f %8.3f %8.3f %8.3f\n", "full forward", full.min, full.median, full.mean, full.max)
    println("-"^72)
    @printf("physics share of full (median): %.1f%%\n", 100 * af.median / full.median)
    println("="^72)
end
