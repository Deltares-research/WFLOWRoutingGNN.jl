using Test
using TOML

@testset "Container CUDA preference" begin
    root = dirname(@__DIR__)
    dockerfile = read(joinpath(root, "Dockerfile"), String)
    project = TOML.parsefile(joinpath(root, "Project.toml"))
    manifest = TOML.parsefile(joinpath(root, "Manifest.toml"))
    ignore = readlines(joinpath(root, ".dockerignore"))

    uuid = "76a88914-d11a-5bdc-97e0-2f5a05c973a2"
    @test project["extras"]["CUDA_Runtime_jll"] == uuid
    @test manifest["deps"]["CUDA_Runtime_jll"][1]["uuid"] == uuid
    @test "LocalPreferences.toml" in ignore

    preference = match(r"RUN printf '([^']+)' > /app/LocalPreferences\.toml", dockerfile)
    @test preference !== nothing
    if preference !== nothing
        prefs = TOML.parse(replace(preference.captures[1], "\\n" => "\n"))
        @test prefs["CUDA_Runtime_jll"]["version"] == "12.4"
        @test !haskey(prefs["CUDA_Runtime_jll"], "local")
        precompile = findfirst("Pkg.precompile()", dockerfile)
        instantiate = findfirst("Pkg.instantiate()", dockerfile)
        @test precompile !== nothing
        @test instantiate !== nothing
        if precompile !== nothing && instantiate !== nothing
            @test preference.offset < first(instantiate) < first(precompile)
        end
        @test occursin("Base.get_preferences", dockerfile)
    end
end
