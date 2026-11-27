FROM julia:1.12.6

WORKDIR /app

COPY Project.toml Manifest.toml ./
COPY src ./src
COPY scripts/infer_scenario.jl ./scripts/infer_scenario.jl

# Set the artifact toolkit before Pkg can select artifacts or precompile, even
# when the builder has no NVIDIA driver. This preference exists only in /app.
RUN printf '[CUDA_Runtime_jll]\nversion = "12.4"\n' > /app/LocalPreferences.toml && \
    julia --project=/app -e 'using Pkg; @assert get(Base.get_preferences(Base.UUID("76a88914-d11a-5bdc-97e0-2f5a05c973a2")), "version", nothing) == "12.4"; Pkg.instantiate(); Pkg.precompile()'

ENTRYPOINT ["julia", "--project=/app", "/app/scripts/infer_scenario.jl"]
