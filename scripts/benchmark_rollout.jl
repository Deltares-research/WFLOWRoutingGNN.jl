"""
benchmark_rollout.jl

Benchmark the inference rollout of a **trained** WflowRoutingGNN model.

For a given experiment (a trained-run directory containing `config.toml` and
`model.jld2`), it loads the trained weights, builds the graph time series, selects
a prediction window `[start, end]`, and then times the autoregressive rollout in
four configurations:

    {CPU, GPU} × {single rollout, ensemble rollout}

The ensemble uses the **same initial state** for every member and the **training
batch size** as the number of ensemble members (overridable).  For each test it
reports the total rollout time, the number of predicted timesteps, and summary
statistics of the *per-timestep, per-ensemble-member* wall time.

Usage:
    julia --project=. scripts/benchmark_rollout.jl <experiment_dir> [options]

Positional:
    <experiment_dir>   Trained-run directory with config.toml and model.jld2.

Options (all optional):
    --start   DATETIME  First timestamp of the prediction window (ISO, e.g.
                        2001-01-01 or 2001-01-01T00:00:00).  Default: first step.
    --end     DATETIME  Last timestamp of the prediction window.  Default: last.
    --staticmaps PATH   Override the staticmaps.nc path (default: from config).
    --output     PATH   Override the output.nc path (default: from config).
    --members    N      Ensemble size (default: training batch_size from config).
    --timesteps  N      Cap the number of rollout steps (default: whole window).
    --devices  LIST     Comma-separated devices to test: cpu,gpu
                        (default: cpu plus gpu when CUDA is functional).
    --perf_out PATH     Optional performance TOML output path
                        (default: <experiment_dir>/metrics/performance.toml).

Example:
    julia --project=. scripts/benchmark_rollout.jl experiments/test_sava_v081 \
        --start 1976-01-01 --end 1976-12-31 --members 16
"""

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using WflowRoutingGNN: load_prep, load_model, load_model_settings,
                      load_train_settings, rollout, rollout_ensemble
using Flux
using CUDA
using Statistics
using Printf
using Dates
import TOML

# ── CLI parsing ───────────────────────────────────────────────────────────────
function parse_args(args)
    isempty(args) && error("usage: benchmark_rollout.jl <experiment_dir> [--start ..] [--end ..] " *
                           "[--staticmaps ..] [--output ..] [--members N] [--timesteps N] [--devices cpu,gpu]")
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
# series (same flattening as `evaluate_trajectory`). Use the validation split
# when present (inference-realistic), else the training split.
_flatten(split) = vcat(split[1], [w[end] for w in split[2:end]])
graphs     = !isempty(prep.dataset.val) ? _flatten(prep.dataset.val) :
                                          _flatten(prep.dataset.train)
static_arr = prep.static_arr

# ── Select the prediction window ──────────────────────────────────────────────
# Predict states at steps 2 … length(graphs); optional --timesteps cap.
T_window = length(graphs) - 1
T = haskey(OPTS, "timesteps") ? min(parse(Int, OPTS["timesteps"]), T_window) : T_window
T >= 1 || error("need at least 2 graphs in the split to roll out")

g0        = graphs[1]
N         = g0.num_nodes
n_forcing = size(g0.ndata.forcing, 1)

# Forcing for the window: forcing[:, :, k] drives the step producing state 1+k.
forcing = Array{Float32}(undef, n_forcing, N, T)
for k in 1:T
    forcing[:, :, k] = graphs[k].ndata.forcing
end

B = haskey(OPTS, "members") ? parse(Int, OPTS["members"]) : ts.batch_size
B >= 1 || error("--members must be ≥ 1")

# Ensemble forcing: same forcing replicated across all B members (same IC too).
forcing_ens = repeat(reshape(forcing, n_forcing, N, T, 1), 1, 1, 1, B)

# ── Devices to test ───────────────────────────────────────────────────────────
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

@info @sprintf("Rollout window: %d steps  |  graph: %d nodes  |  ensemble B=%d",
               T, N, B)

# ── Run the four benchmarks ───────────────────────────────────────────────────
# Stats of a per-member per-step time vector (seconds → reported in ms).
function summarize(step_times_per_member)
    ms_ = step_times_per_member .* 1e3
    (n      = length(ms_),
     min    = minimum(ms_),
     median = median(ms_),
     mean   = Statistics.mean(ms_),
     std    = length(ms_) > 1 ? std(ms_) : 0.0,
     max    = maximum(ms_))
end

results = NamedTuple[]

for dev in devices
    # ---- single rollout ------------------------------------------------------
    # Small warm-up call (compiles the rollout function itself), then measure.
    rollout(model, g0, static_arr, forcing;
            device = dev, timesteps = min(T, 3))
    r1 = rollout(model, g0, static_arr, forcing;
                 device = dev, timesteps = T, return_timing = true)
    s1 = summarize(r1.step_times)              # each step already per one member
    push!(results, (device = dev, mode = :single, members = 1,
                    total = r1.total_time, nsteps = r1.n_steps, stats = s1))

    # ---- ensemble rollout ----------------------------------------------------
    rollout_ensemble(model, g0, static_arr, forcing_ens;
                     device = dev, timesteps = min(T, 3))
    r2 = rollout_ensemble(model, g0, static_arr, forcing_ens;
                          device = dev, timesteps = T, return_timing = true)
    s2 = summarize(r2.step_times ./ B)         # per-member = whole-batch step / B
    push!(results, (device = dev, mode = :ensemble, members = B,
                    total = r2.total_time, nsteps = r2.n_steps, stats = s2))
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

function _dump_stats(st)
    Dict("n" => st.n,
         "min_ms" => _round6(st.min),
         "median_ms" => _round6(st.median),
         "mean_ms" => _round6(st.mean),
         "std_ms" => _round6(st.std),
         "max_ms" => _round6(st.max))
end

rollout_tbl = Dict{String,Any}(
    "timestamp" => string(now()),
    "experiment_dir" => EXP_DIR,
    "window_steps" => T,
    "n_nodes" => N,
    "ensemble_members" => B,
    "cuda_functional" => CUDA.functional(),
)

for r in results
    key = "$(r.device)_$(r.mode)"
    rollout_tbl[key] = Dict(
        "members" => r.members,
        "total_s" => _round6(r.total),
        "nsteps" => r.nsteps,
        "per_step_per_member_ms" => _dump_stats(r.stats),
    )
end

for dev in devices
    single = findfirst(r -> r.device == dev && r.mode == :single,   results)
    ens    = findfirst(r -> r.device == dev && r.mode == :ensemble, results)
    if !isnothing(single) && !isnothing(ens)
        sp = results[single].stats.median / results[ens].stats.median
        rollout_tbl["$(dev)_ensemble_speedup_vs_single"] = _round6(sp)
    end
end

root = _load_toml_or_empty(perf_out)
root["rollout_benchmark"] = rollout_tbl
mkpath(dirname(abspath(perf_out)))
open(perf_out, "w") do io
    TOML.print(io, root)
end
@info "Wrote rollout benchmark summary to $perf_out"

# ── Report ────────────────────────────────────────────────────────────────────
println()
println("="^96)
println("ROLLOUT PERFORMANCE  |  model: $(EXP_DIR)  |  $(N) nodes  |  window $(T) steps")
println("="^96)
@printf("%-6s %-9s %8s %8s | %-42s\n", "device", "mode", "members", "total_s",
        "per-timestep per-member (ms)")
@printf("%-6s %-9s %8s %8s | %8s %8s %8s %8s %8s\n", "", "", "", "",
        "min", "median", "mean", "std", "max")
println("-"^96)
for r in results
    st = r.stats
    @printf("%-6s %-9s %8d %8.3f | %8.3f %8.3f %8.3f %8.3f %8.3f\n",
            string(r.device), string(r.mode), r.members, r.total,
            st.min, st.median, st.mean, st.std, st.max)
end
println("-"^96)

# Ensemble efficiency vs single (per-member median step time), per device.
for dev in devices
    single = findfirst(r -> r.device == dev && r.mode == :single,   results)
    ens    = findfirst(r -> r.device == dev && r.mode == :ensemble, results)
    if !isnothing(single) && !isnothing(ens)
        sp = results[single].stats.median / results[ens].stats.median
        @printf("%-6s  ensemble per-member median speedup vs single: %.2fx  (B=%d)\n",
                string(dev), sp, results[ens].members)
    end
end
println("="^96)
