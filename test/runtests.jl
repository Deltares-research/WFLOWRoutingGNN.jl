using Test
using WflowRoutingGNN

@testset "Tests for WflowRoutingGNN" begin
    include("test_container_config.jl")
    include("test_preprocess.jl")
    include("test_gnn.jl")
    include("test_mb_hybrid.jl")
    include("test_normalization.jl")
    include("test_hparsearch.jl")
    include("test_strategy.jl")
    include("test_lr_autotune.jl")
    include("test_consistency.jl")
    include("test_training.jl")
    include("test_pipeline.jl")
    include("test_analysis.jl")
    include("test_attribution.jl")
    include("test_stages.jl")
end