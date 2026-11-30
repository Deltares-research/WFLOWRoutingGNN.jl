#!/usr/bin/env julia

const USAGE = "Usage: julia --project=<repo_root> scripts/export_inference_bundle.jl <run_dir> <workspace> " *
              "[--force] [--no-forcing] [--staticmaps=<path>] [--output-file=<path>]"

positional = filter(a -> !startswith(a, "--"), ARGS)
flags = filter(a -> startswith(a, "--"), ARGS)
option(name) = (i = findfirst(f -> startswith(f, "--$name="), flags);
                isnothing(i) ? nothing : split(flags[i], "="; limit = 2)[2])
known = ("--force", "--no-forcing")
bad = filter(f -> !(f in known) && !startswith(f, "--staticmaps=") &&
                  !startswith(f, "--output-file="), flags)
if length(positional) != 2 || !isempty(bad)
    println(stderr, USAGE)
    exit(2)
end

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."); io = devnull)

using WflowRoutingGNN

try
    export_file = export_inference_bundle(positional[1], positional[2];
                                          force = "--force" in flags,
                                          forcing = !("--no-forcing" in flags),
                                          staticmaps_file = option("staticmaps"),
                                          output_file = option("output-file"))
    println("Export metadata: ", export_file)
catch err
    showerror(stderr, err, catch_backtrace())
    println(stderr)
    exit(1)
end
