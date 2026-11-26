"""
profile_forward.jl

Run `CUDA.@profile` over a handful of WflowGNN forward passes (after warm-up) and
print the aggregated kernel table, so the per-forward GPU cost can be attributed
to GEMM (dense matmuls) vs SpMM (topology) vs broadcast/elementwise kernels.

Usage:
    julia --project=. scripts/profile_forward.jl <experiment_dir> [--calls N]
"""

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using WflowRoutingGNN: load_prep, load_model, load_model_settings
using Flux
using CUDA
using Printf

function parse_args(args)
    isempty(args) && error("usage: profile_forward.jl <experiment_dir> [--calls N]")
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
const CALLS = haskey(OPTS, "calls") ? parse(Int, OPTS["calls"]) : 20

CUDA.functional() || error("CUDA not functional; this script profiles the GPU path")

dirs  = W._run_dirs(EXP_DIR)
ms    = load_model_settings(joinpath(dirs.model, "model_settings.toml"))
prep  = load_prep(EXP_DIR)
model = load_model(prep, ms, dirs.model; batch_size = 1)

_flatten(split) = vcat(split[1], [w[end] for w in split[2:end]])
graphs = !isempty(prep.dataset.val) ? _flatten(prep.dataset.val) : _flatten(prep.dataset.train)
g0 = graphs[1]

m       = Flux.gpu(model)
g       = Flux.gpu(g0)
state   = g.ndata.state
forcing = Flux.gpu(Array{Float32}(g0.ndata.forcing))
static  = Flux.gpu(Array{Float32}(prep.static_arr))

# warm-up (JIT + CUSPARSE/CUBLAS autotune)
for _ in 1:3
    m(g, state, forcing, static, forcing)
end
CUDA.synchronize()

@info @sprintf("Profiling %d forward calls  |  %d nodes  |  %d layers  |  %s",
               CALLS, g0.num_nodes, ms.nlayers, ms.mb_formulation)

res = CUDA.@profile begin
    for _ in 1:CALLS
        m(g, state, forcing, static, forcing)
    end
    CUDA.synchronize()
end
show(IOContext(stdout, :limit => false, :displaysize => (10_000, 200)), MIME("text/plain"), res)
println()
