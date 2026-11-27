#!/usr/bin/env julia

if length(ARGS) != 1
    println(stderr, "Usage: julia --project=<repo_root> scripts/infer_scenario.jl <inference.toml>")
    exit(2)
end

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN

try
    result = inference_scenario(ARGS[1])
    println("Scenario output: ", result.output_file)
    println("Provenance: ", result.provenance_file)
    println("Affected river nodes: ", result.n_affected)
    println("Output frames: ", result.n_timesteps, " (device: ", result.device, ")")
catch err
    showerror(stderr, err, catch_backtrace())
    println(stderr)
    exit(1)
end
