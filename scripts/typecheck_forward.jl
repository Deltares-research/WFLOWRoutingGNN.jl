"""
typecheck_forward.jl  (performance-diagnostic script)

Confirm/deny the hypothesis that the abstract adjacency fields
(`SparseConv.A::AbstractMatrix`, `ThetaKinematicWave.A_routing::AbstractMatrix`,
`MuskingumContinuityHybrid.P/R::AbstractMatrix`) introduce type instability /
dynamic dispatch in the mission-critical forward path.

Diagnoses on CPU (type instability is a property of the *declared field type*,
device-independent). Prints:
  * the concrete field types actually stored,
  * `@code_warntype` of each hot layer forward and the split model call
    (`decoder_delta` + `apply_formulation`),
  * BenchmarkTools allocation/time for the processor layer forward (a size-
    independent allocation signature is the fingerprint of a runtime dispatch).

Updated for the restructured staged pipeline: loads a RUN directory via
`load_prep` / `load_model` (per-run `model/*.toml`), not a single config.toml.

Usage:
    julia --project=. scripts/typecheck_forward.jl <run_dir>
"""

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN
const W = WflowRoutingGNN
using WflowRoutingGNN: load_prep, load_model, load_model_settings,
                      decoder_delta, apply_formulation
using Flux
using InteractiveUtils
using BenchmarkTools

RUN_DIR = isempty(ARGS) ? error("usage: typecheck_forward.jl <run_dir>") : ARGS[1]

dirs  = W._run_dirs(RUN_DIR)
ms    = load_model_settings(joinpath(dirs.model, "model_settings.toml"))
prep  = load_prep(RUN_DIR)
model = load_model(prep, ms, dirs.model; batch_size = 1)

# CPU inputs for a single graph from the training split. Each training sample is
# a horizon trajectory (Vector{GNNGraph}); take the first frame.
g       = prep.dataset.train[1][1]
state   = g.ndata.state
forcing = g.ndata.forcing
static  = Array{Float32}(prep.static_arr)
fnext   = forcing
h       = randn(Float32, ms.hidden_dim, g.num_nodes)

sc = model.processor.layers[1]           # first SparseConv
mb = model.mass_balance

println("="^72)
println("CONCRETE FIELD TYPES (should be concrete, not AbstractMatrix)")
println("="^72)
println("typeof(model)                       = ", typeof(model))
println("isconcretetype(typeof(model))       = ", isconcretetype(typeof(model)))
println("typeof(sc)                          = ", typeof(sc))
println("typeof(sc.A)                        = ", typeof(sc.A))
println("typeof(sc.A_batched)                = ", typeof(sc.A_batched))
println("fieldtype(SparseConv, :A)           = ", fieldtype(typeof(sc), :A))
println("fieldtype(SparseConv, :A_batched)   = ", fieldtype(typeof(sc), :A_batched))
println("isconcretetype(typeof(sc))          = ", isconcretetype(typeof(sc)))
println()
println("mass-balance formulation            = ", typeof(mb))
for fn in fieldnames(typeof(mb))
    ft = fieldtype(typeof(mb), fn)
    if ft <: AbstractMatrix || ft <: Union{Nothing, AbstractMatrix}
        println("  fieldtype(", rpad(string(fn), 18), ") = ", ft,
                "   (stored: ", typeof(getfield(mb, fn)), ")")
    end
end
println("isconcretetype(typeof(mb))          = ", isconcretetype(typeof(mb)))

println()
println("="^72)
println("@code_warntype  SparseConv forward  (sc(g, h))")
println("="^72)
@code_warntype sc(g, h)

println()
println("="^72)
println("@code_warntype  decoder_delta (encoder->processor->decoder)")
println("="^72)
@code_warntype decoder_delta(model, g, state, forcing, static)

println()
println("="^72)
println("@code_warntype  apply_formulation (mass-balance step)")
println("="^72)
Δ = decoder_delta(model, g, state, forcing, static)
@code_warntype apply_formulation(mb, g, state, forcing, fnext, Δ)

println()
println("="^72)
println("@code_warntype  top-level model forward")
println("="^72)
@code_warntype model(g, state, forcing, static, fnext)

println()
println("="^72)
println("BenchmarkTools: processor-layer forward (alloc = dispatch fingerprint)")
println("="^72)
sc(g, h)  # warm
b = @benchmark $sc($g, $h)
println("min time   = ", minimum(b).time / 1e3, " µs")
println("median     = ", median(b).time / 1e3, " µs")
println("allocs     = ", minimum(b).allocs)
println("alloc mem  = ", minimum(b).memory, " bytes")

println()
println("="^72)
println("BenchmarkTools: apply_formulation forward")
println("="^72)
apply_formulation(mb, g, state, forcing, fnext, Δ)  # warm
bm = @benchmark apply_formulation($mb, $g, $state, $forcing, $fnext, $Δ)
println("min time   = ", minimum(bm).time / 1e3, " µs")
println("allocs     = ", minimum(bm).allocs)
println("alloc mem  = ", minimum(bm).memory, " bytes")
