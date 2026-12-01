# Cold-start Manning roughness inference

The inference runner loads a trained run's `prep/preprocessed.jld2`,
`model/model_settings.toml`, and `model/model.jld2`. It does not load the
training/validation split files, train a model, or run a baseline scenario.
The run must contain artifacts written by this repository with the current
`PREP_SCHEMA_VERSION`; keep the original `model/` and `prep/` directories
together.

## Workspace usage (primary)

1. On the training machine, export the trained run (see *Exporting a trained
   run* below): `julia --project=. scripts/export_inference_bundle.jl <run_dir> <ws>`.
2. Copy the whole workspace `<ws>` to the target machine.
3. Put one scenario config per run in `<ws>/scenarios/<name>.toml` and run

```sh
docker run --rm [--gpus all] -v "<ws>:/work" wflow-routing-gnn-infer:1.12.6 /work/scenarios/<name>.toml
```

Results go to `<ws>/output/<name>/` (`scenario_pred.nc`, `provenance.toml`).
Workspace layout:

```text
<ws>/
  model/                        exported trained run
    prep/preprocessed.jld2
    model/model.jld2
    model/model_settings.toml
    export.toml
  input/
    staticmaps.nc
    forcing.nc
  scenarios/<name>.toml
  output/<name>/                created per run
```

A minimal scenario config (`experiments/inference_scenario.example.toml`):

```toml
[inference]
start = "2000-01-15T00:00:00"
end = "2000-01-31T00:00:00"
device = "cpu"                  # or "gpu" (add --gpus all)
spinup_days = 14
# forcing_units = "m^3 s^-1"    # only if the forcing variable has no units attribute

[scenario]
lon_min = 14.0
lon_max = 16.0
lat_min = 45.0
lat_max = 47.0
manning_factor = 1.2
application = "during_spinup"
```

**Path rule.** *Workspace mode* applies when the config file's parent directory
is named `scenarios` (workspace root = its parent, `/work` in the container; the
same works for local runs, e.g. `julia --project=. scripts/infer_scenario.jl
<ws>\scenarios\<name>.toml`), or when `[inference] workspace = "<path>"` is set
(relative to the config directory). Omitted paths default to `run_dir =
<root>/model`, `staticmaps = <root>/input/staticmaps.nc`, `forcing =
<root>/input/forcing.nc`, `output_dir = <root>/output/<config file stem>`.
Explicit paths are allowed; relative ones resolve against the workspace root
(not the config directory), and every resolved path (after resolving `..` and,
for existing paths, symlinks) must lie inside the root. A missing default file
or directory is reported together with the expected layout. *Legacy mode*
(config not in `scenarios/`, no `workspace` key) is unchanged: `run_dir`,
`staticmaps`, `forcing` and `output_dir` are required, relative paths resolve
against the config file's directory, and there is no containment restriction.

**One scenario per config.** Only one `[inference]` and one `[scenario]` table
are accepted; unknown tables and unknown keys are rejected with the list of
allowed keys.

**Output safety.** If `output_dir` already holds `scenario_pred.nc` or
`provenance.toml`, the run fails before loading the model or forcing unless
`[inference] overwrite = true` (default `false`), which replaces both files.
This applies in both modes.

**Checksums.** Provenance records the mode, the workspace root, the full config
contents and, when `run_dir` has `export.toml`, its `export_version`,
`source_run_dir` and per exported file the recorded size/SHA-256, the file now
used and whether its size matches. Large files are not hashed by default;
`[inference] verify_checksums = true` hashes the model files, staticmaps and
forcing (streamed; slow for a 12 GB forcing) and fails on any mismatch with
`export.toml` — so it also fails for user-supplied forcing that differs from the
exported one.

## Config reference

`run_dir` points
to the trained run directory; `staticmaps` is the input Wflow grid and `forcing`
is a CF-NetCDF containing the configured schema's `river_inwater` variable and
a `time` coordinate. Ground-truth `river_q` and `river_h` are neither read nor
required. If the forcing variable has no `units`/`unit` attribute, explicitly
declare `forcing_units = "m^3 s^-1"`; other units are rejected rather than
silently converted. For custom schemas, set `schema` to an available preset or
mount/provide its TOML path.

The input grid must have geographic longitude/latitude coordinates, the same
river mask, node ordering, and LDD topology as the trained run. When the
training staticmaps path saved in the run artifact is available, the geographic
coordinate vectors are compared too. Older run artifacts store the source path
but not coordinate vectors, so when that path is unavailable (for example
inside a container) mount the same staticmaps grid used for training. Projected
coordinates are rejected. The forcing grid may have its two spatial axes
reversed, but coordinate values must match the input staticmaps grid. Forcing
timestamps must be strictly increasing and regularly spaced at the saved model
timestep. The configured window and all spin-up timestamps must exist exactly
in the forcing file.

The full timestamp coordinate is validated before forcing data is read. Only
the inclusive span from `start - spinup_days` through `end` is loaded, one
spatial slab at a time, restricted to the river nodes' bounding rectangle.
Axis permutations are views rather than full-array copies, and only saved
river-node values are retained. Missing/non-finite forcing outside that time
span or outside the saved river nodes is ignored; invalid timestamps anywhere
in the file are still rejected. For example, a January 15–31, 2000 output window
with 14 days of spin-up reads January 1–31 only, not the entire historical
NetCDF. Progress messages identify artifact loading, the selected forcing
window, read progress, rollout/JIT compilation, and output writing.

## Time and initial-state convention

`start` and `end` are inclusive output-state timestamps, and they must lie on
the forcing time axis. `spinup_days` defaults to 14 and must be an integer
number of trained timesteps. The cold initial state is physical `q = 0` and
`h = 0` at `start - spinup_days`; those zeros are scaled and normalized with
the saved training postscales and statistics. The model then advances across
each forcing interval through `end`. Its existing two-forcing-step call
convention is retained: the interval from timestamp `t` to `t + dt` receives
the forcing samples at both `t` and `t + dt`. Output includes both requested
endpoints, but not spin-up frames. The last transition uses `end` as its
explicit `t + dt` forcing sample; no forcing after `end` is required.
Config timestamps are timezone-free ISO strings and must exactly match the
timezone-free `DateTime` values decoded from the CF time axis.

`scenario.application = "during_spinup"` applies the Manning multiplier to the
static feature for the entire rollout. `"output_window"` uses unmodified
training static features for spin-up and applies the scenario for transitions
starting at `start`. Thus the state emitted at `start` in this mode is the
baseline-feature spin-up endpoint; scenario forcing affects subsequent
transitions. With zero spin-up, the `start` state is the cold initial state in
either mode.

The inclusive longitude/latitude bounding box selects river nodes only; an
empty selection is an error. The factor must be finite and positive. The
physical Manning values are adjusted on a copy of the saved normalized static
feature, using the original training mean/std; input files are never modified.
All nodes in the domain are still simulated and written. The output is
`scenario_pred.nc` (gridded `river_q` in m³/s and `river_h` in m) plus
`provenance.toml`.
The 14-day spin-up is provisional, and this workflow makes no guarantee that
the learned roughness response matches Wflow physics.

## Local invocation

```powershell
julia --project=. scripts/infer_scenario.jl .\inference.toml
```

For an explicitly requested GPU, the runner checks `CUDA.functional()` and
fails with an actionable error if CUDA is unavailable; it never silently
switches to CPU. CPU is the default.

## Exporting a trained run

```powershell
julia --project=. scripts/export_inference_bundle.jl <run_dir> <workspace> [--force] [--no-forcing] [--staticmaps=<path>] [--output-file=<path>]
```

(or `export_inference_bundle(run_dir, ws; force, forcing)` from Julia) copies
exactly the files inference reads, byte for byte:

- `<ws>/model/prep/preprocessed.jld2`, `<ws>/model/model/model.jld2`,
  `<ws>/model/model/model_settings.toml`;
- `<ws>/model/schema.toml`, only when the run used a custom (non-preset) schema
  file; inference picks it up via `export.toml` unless `schema` is set;
- `<ws>/input/staticmaps.nc`, the training staticmaps;
- `<ws>/input/forcing.nc`, a verbatim streamed copy of the full training Wflow
  output (all variables and timesteps; skipped with `--no-forcing`).

Split datasets (`output/data/`), checkpoints, metrics, plots and logs are not
copied, and the source run is not modified. Sources default to the paths
recorded in the preprocessing artifact; `--staticmaps`/`--output-file` override
them when the run was trained elsewhere. A missing source is an error. The
export refuses a non-empty `<ws>/model` or existing input files unless
`--force`, which overwrites only the exported files.

`<ws>/model/export.toml` records the export format version
(`INFERENCE_EXPORT_VERSION`), `PREP_SCHEMA_VERSION`, package version and git
commit (when available), source paths, UTC export time, every exported file
(path relative to `<ws>`, size, SHA-256) and the training grid
(`[training_grid]` lon/lat vectors and size). `run_dir` defaults to `<ws>/model`
in workspace mode:
inference rejects an unsupported export version and compares the input grid
coordinates with the stored training grid, so provenance records
`training_grid_coordinates_checked = true` even without the original training
files.

## Container

The image uses Julia `1.12.6`; the repository `Manifest.toml` pins Julia
package versions. Before instantiation and precompilation, the build writes an
image-only `LocalPreferences.toml` selecting the CUDA 12.4 artifact runtime.
It does not modify the host project or use a host CUDA toolkit. The existing
`CUDA_Runtime_jll` project extra makes the preference visible to Julia.
CPU inference remains the default and does not require an NVIDIA driver.
The launcher is copied from `scripts/` during image build:

```sh
docker build -t wflow-routing-gnn-infer:1.12.6 .
docker run --rm -v "/path/to/ws:/work" wflow-routing-gnn-infer:1.12.6 /work/scenarios/<name>.toml
```

Only the workspace is mounted (read-write; inference writes only to
`output/`); no launcher/script mount is needed. On Windows PowerShell use the
absolute Windows path, e.g. `-v "C:\Users\me\ws:/work"`; ensure the drive is
shared with Docker Desktop.

*Advanced (legacy multi-mount).* A config outside a `scenarios/` directory with
explicit container paths still works, e.g. `-v "$PWD/inference.toml:/config/inference.toml:ro"
-v "/path/to/trained-run:/models/trained-run:ro" -v "/path/to/input:/data:ro"
-v "/path/to/output:/output" ... /config/inference.toml`, with all four paths set
in the config (see `experiments/sava_v081_inference_check/inference.toml`).

The locked CUDA.jl 5.11.1 runtime JLL provides a 12.4 artifact for Linux
x86_64 and aarch64; its compiler and cuDNN JLLs also provide CUDA 12
artifacts. This choice follows [CUDA.jl's documented preference mechanism
for driverless precompilation](https://github.com/JuliaGPU/CUDA.jl/blob/v5.11.1/docs/src/installation/overview.md#precompiling-cudajl-without-cuda)
and the [locked runtime JLL artifact list](https://github.com/JuliaBinaryWrappers/CUDA_Runtime_jll.jl/blob/CUDA_Runtime-v0.21.0%2B1/Artifacts.toml).
The container still needs a compatible host driver: for CUDA 12.4 Update 1,
NVIDIA lists Linux driver **550.54.15** or newer and Windows driver **551.78**
or newer. NVIDIA's lower CUDA 12.x minor-compatibility minimums have limitations,
including PTX JIT; do not assume those older drivers will work with CUDA.jl.
See the [NVIDIA release notes](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-toolkit-release-notes/index.html)
and [compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).
The host driver version and GPU architecture must also be supported by the
driver and the selected CUDA packages. Newer compatible drivers can run this
older runtime; the CUDA version shown by `nvidia-smi` is a driver capability,
not the Julia runtime version.

For NVIDIA GPU execution, configure NVIDIA Container Toolkit for Docker.
Verify Docker GPU access first with
`docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`,
then verify the rebuilt image's CPU import and GPU kernel (shell syntax):

```sh
docker run --rm --entrypoint julia wflow-routing-gnn-infer:1.12.6 --project=/app -e 'using WflowRoutingGNN; println("CPU import OK")'
docker run --rm --gpus all --entrypoint julia wflow-routing-gnn-infer:1.12.6 --project=/app -e 'using CUDA; CUDA.functional() || error("CUDA unavailable"); CUDA.versioninfo(); @assert Array(CUDA.ones(Float32, 2) .+ 1) == Float32[2, 2]'
```

Set `device = "gpu"` in the config and add `--gpus all` to the earlier
inference `docker run` command. On Windows,
GPU passthrough requires Docker Desktop using the WSL 2 backend, a current
NVIDIA Windows driver with WSL CUDA support, and GPU-enabled WSL 2. Verify
`nvidia-smi` from the WSL environment and the Docker probe above before running
the container. An unavailable requested GPU is an error, not a CPU fallback.

## Local validation inventory

The repository currently contains the test-model static grid and forcing/Wflow
fixture under `test_data/test_model`, and 51 complete trained run directories
with `prep/preprocessed.jld2` and `model/model.jld2` under `experiments/`.
Targeted scenario tests are in `test/test_pipeline.jl`; they cover factor 1,
bounding-box selection, input immutability, normalization/physical state
round trips, spin-up and output shape, and missing/invalid inputs, with a
CPU/GPU comparison guarded by `CUDA.functional()`. Forcing-reader cases also
cover partial time selection, all dimension orders, reversed coordinates,
singleton dimensions, full-axis timestamp validation, and unused missing data.

From the repository root in PowerShell, validate and rebuild the image
(the source is copied into the image, so restarting the old image is not enough):

```powershell
julia --project=. -e 'include(joinpath("test", "test_pipeline.jl"))'
julia --project=. test\test_container_config.jl
docker build -t wflow-routing-gnn-infer:1.12.6 .
```

Then rerun the original Docker launch with
`experiments\sava_v081_inference_check\inference.toml` mounted as its config,
retaining the original model/input/output mounts. If reusing a container name
and Docker reports that `wflow-inference-debug` already exists, remove only
that stopped debug container with `docker rm wflow-inference-debug` before
launching again. Do not remove model, forcing, output directories, or volumes.

Execution status is not assumed: in the current host session Julia cache
permissions and Docker Desktop's daemon access were denied, and this rebuild,
the CPU and GPU container smoke tests, and inference itself remain
**UNVERIFIED**. An NVIDIA RTX A1000 Laptop GPU was visible to the host, but its
actual driver/runtime compatibility and Docker GPU passthrough remain
**UNVERIFIED** until those runtimes are accessible.
