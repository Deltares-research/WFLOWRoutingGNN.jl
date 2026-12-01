# WflowRoutingGNN.jl

WflowRoutingGNN.jl is a graph neural network (GNN) emulator of the river routing in
[Wflow.jl](https://github.com/Deltares/Wflow.jl). The graph is built from the Wflow river
cells: nodes are cells inside the river mask, and directed edges follow the local drainage
direction (LDD). An encode–process–decode GNN takes lateral inflow into the river
(`river_inwater`) and static river properties as input. It then predicts river discharge `q`
(`river_q`) and water level `h` (`river_h`) autoregressively, one model timestep at a time.
Training data comes from a long Wflow simulation. The repository contains the full workflow:
preprocessing, training, rollout inference, analysis, hyperparameter search, and a Docker
container for cold-start roughness scenarios.

## Project goal

The emulator should be **computationally faster and use less memory than Wflow.jl** while
keeping **comparable accuracy**. It should also stay physically consistent without relying on
elaborate traditional numerical schemes, in particular:

- mass conservation;
- stable long-term (rollout) behaviour;
- robustness to unseen forcing conditions.

See [docs/PROJECT.md](docs/PROJECT.md) for the architecture.

## Prerequisites

- **Julia 1.12.6** (the version recorded in `Manifest.toml` and used by the `Dockerfile`).
  Install the dependencies from the repository root:

  ```powershell
  julia --project=. -e "using Pkg; Pkg.instantiate()"
  ```

- **Optional:** an NVIDIA GPU with a CUDA-capable driver for GPU training (`device = "gpu"`).
  CPU is the default.

### Training data

A training run needs a Wflow model directory (`wflow_model_path`) containing:

- `<wflow_model_path>/staticmaps.nc`, and
- `<wflow_model_path>/<output_run_dir>/output.nc` (`output_run_dir` defaults to
  `run_default`). This is the output of a long Wflow run (multi-year to multi-decadal) with
  the schema's state and forcing variables at every timestep.

The output grid must match the staticmaps grid. Preprocessing checks that both files have the
same number of spatial dimensions, the same axis lengths, and the same coordinate extents. It
also detects reversed axes and corrects for them. The model timestep is read from the first
two `time` values of `output.nc`.

The **schema** maps the logical variable names to NetCDF names and source files. Set it with
`[data] wflow_schema`. You can use a preset or give the path to a custom schema TOML; see
[src/schema.jl](src/schema.jl) (`save_schema` / `load_schema`). The two presets are:

| Role | `"v1"` (default) | `"v0.8.1"` |
|---|---|---|
| LDD (graph edges) | `local_drain_direction` (staticmaps) | `wflow_ldd` (staticmaps) |
| River mask (graph nodes) | `river_mask` (staticmaps) | `wflow_river` (staticmaps) |
| Upstream area (scaling) | `meta_upstream_area` (staticmaps) | `wflow_uparea` (staticmaps) |
| River length | `river_length` (staticmaps) | `wflow_riverlength` (staticmaps) |
| River width | `river_width` (staticmaps) | `wflow_riverwidth` (staticmaps) |
| River slope | `river_slope` (staticmaps) | `RiverSlope` (staticmaps) |
| River depth | `river_depth` (staticmaps) | `river_depth` (output) |
| Manning's n | `river_manning_n` (staticmaps) | `river_manning_n` (output) |
| State: discharge | `river_q` (output) | `river_q` (output) |
| State: water level | `river_h` (output) | `river_h` (output) |
| Forcing: lateral inflow | `river_inwater` (output) | `river_inwater` (output) |

Only the `"river"` domain is implemented. The `"land"` and `"subsurface"` entries have no
variables.

## Setting up a training run

1. Copy the template config and edit it:

   ```powershell
   Copy-Item experiments\template.toml experiments\my_run.toml
   ```

   Relative paths in `[data]` are resolved against the folder that contains the config file.

2. The main sections (every key is documented in
   [experiments/template.toml](experiments/template.toml)):

   - `[data]`: `run_name`, `runs_dir`, `wflow_model_path`, `output_run_dir`
     (default `"run_default"`), `wflow_schema` (default `"v1"`), `train_frac` and `val_frac`
     (the fractions of sliding windows used for training and validation; the rest is the test
     split, and `train_frac + val_frac` must be `< 1`).
   - `[model]`: `domain = "river"`, the network size (`hidden_dim`, `nlayers`, `mlp_layers`),
     activations, the mass-balance options (see below), and optional input normalisation
     (`[model.normalization]`).
   - `[train]`: `epochs`, `batch_size`, the learning-rate schedule (`lr_start`, `lr_final`,
     `lr_warmup_epochs`, `lr_peak_decay`), `grad_clip`, `rollout_grad`, `device`
     (`"cpu"`/`"gpu"`), optional `seed`, fixed-horizon validation (`eval_horizon`,
     `eval_anchors`), early stopping, and checkpointing.
   - `[train.strategy]`: the rollout-length curriculum (`steps`, `durations`), `noise_scale`,
     and `pushforward_tf_weight`.
   - `[eval]`: analysis options (`upstream_points`, `subcatch_attribution`, `subcatch_rank`).

3. Run the pipeline. The syntax is `scripts\pipeline.jl <stage> <config.toml>`, and the stage
   is one of `prep`, `train`, `infer`, `analyze`, or `all`:

   ```powershell
   # all four stages in one process
   julia --project=. scripts\pipeline.jl all experiments\my_run.toml

   # or stage by stage (each stage reads the previous stage's artifacts from disk)
   julia --project=. scripts\pipeline.jl prep    experiments\my_run.toml
   julia --project=. scripts\pipeline.jl train   experiments\my_run.toml
   julia --project=. scripts\pipeline.jl infer   experiments\my_run.toml
   julia --project=. scripts\pipeline.jl analyze experiments\my_run.toml
   ```

   `scripts\train.jl [--resume] <config.toml>` runs all stages as well. With `--resume`, it
   skips the leading stages whose artifacts already exist.

Outputs are written to `<runs_dir>/<run_name>/`:

```text
prep/      graph, normalisation statistics and datasets (preprocessed.jld2)
model/     trained weights (model.jld2) and model_settings.toml
output/    gridded rollout NetCDFs (<split>_pred.nc, <split>_true.nc); output/data/ split datasets
metrics/   loss curves (CSV) and metrics.toml (skill, stability, mass-balance residuals)
plots/     training curves, rollout and spatial diagnostics
```

**Hyperparameter search:** copy
[experiments/template_hparsearch.toml](experiments/template_hparsearch.toml) (it has the same
sections plus `[hparsearch]`) and run
`julia --project=. scripts\hparsearch.jl [--resume] <config.toml>`. A results CSV is written
to `<runs_dir>/<run_name>_hps_results.csv`.

**Tests:** `julia --project=. test\runtests.jl`

## Mass-balance options

The `[model]` keys `enforce_mass_balance` (default `true`) and `mb_formulation` control
whether a mass-balance layer is applied at the end of each forward pass (river domain only).
The **default is `mb_formulation = "theta_kinematic_wave"`**. With
`enforce_mass_balance = false`, `"none"` is always used.

- **`"none"`**: no physics constraint. The GNN decoder predicts both `river_q` and `river_h`
  without a mass-balance layer. This option is useful as a baseline.

- **`"theta_kinematic_wave"`**: the decoder predicts only the discharge increment `Δq`.
  `river_h` is then derived from a θ-weighted kinematic-wave water balance. The key option is
  `mb_theta` (default `1.0` = fully implicit / backward Euler; `0.5` = Crank–Nicolson;
  `0.0` = explicit). *Known limitation:* `q` is the carried state, so its error can be
  amplified from step to step, and rollouts from stiff high-flow conditions can still
  diverge.

- **`"muskingum_continuity"`**: water level (storage) is the only carried state. Each step
  applies an implicit linear-reservoir backbone (contractive for any timestep) and then adds
  a bounded learned residual, `h = h_backbone + mb_residual_bound·tanh(Δ)`
  (`mb_residual_bound` default `0.5`, in units of σ_h). The per-node reservoir constant `K`
  is clamped to `[mb_K_min_dt, mb_K_max_dt]·dt` (defaults `0.05` / `100`). Discharge is
  diagnosed from network continuity and is not fed back into the model. This option is
  designed to improve rollout stability. Conservation holds by construction, except where
  the positivity floors (`q ≥ 0`, `h ≥ 0`) are applied. The stability of the full learned
  model is assessed empirically; see [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) and
  [docs/DECISIONS.md](docs/DECISIONS.md).

Other mass-balance options (`mb_augment_decoder`, `mb_smooth_h_floor`, `mb_sigma_*_floor`,
etc.) are described in [experiments/template.toml](experiments/template.toml) and in the
`ModelSettings` docstring in [src/gnn.jl](src/gnn.jl).

## Inference with the container

The Docker image runs **cold-start Manning roughness scenarios** with a trained model. Each
scenario multiplies Manning's n by `manning_factor` for the river cells inside a lon/lat box.
The run starts from `q = 0`, `h = 0` at `start − spinup_days`, rolls the model forward over
the spin-up period and the output window, and writes `river_q` / `river_h` for all river
cells. The forcing (`river_inwater`) is not changed, and only routing is emulated.
Full reference: [docs/INFERENCE_SCENARIO.md](docs/INFERENCE_SCENARIO.md).

The examples below use Windows PowerShell; on Linux the commands are the same apart from the
path style.

**1. Build the image** (from the repository root):

```powershell
docker build -t wflow-routing-gnn-infer:1.12.6 .
```

**2. Export a trained run** to a workspace. The export copies only the files that inference
reads, plus the full training Wflow `output.nc` as `forcing.nc` (skip that copy with
`--no-forcing`). If the run was trained on another machine, use `--staticmaps` /
`--output-file` to point to the source files. `--force` overwrites existing exported files.

```powershell
julia --project=. scripts\export_inference_bundle.jl <run_dir> C:\path\to\ws `
    --staticmaps=D:\wflow\staticmaps.nc --output-file=D:\wflow\run_default\output.nc
```

Workspace layout:

```text
<ws>/
  model/                        exported trained run
    prep/preprocessed.jld2
    model/model.jld2
    model/model_settings.toml
    export.toml                 provenance: versions, source paths, sizes, SHA-256, training grid
  input/
    staticmaps.nc
    forcing.nc
  scenarios/<name>.toml         one scenario per config
  output/<name>/                created per run
```

**3. Write a scenario** at `<ws>\scenarios\<name>.toml` (see
[experiments/inference_scenario.example.toml](experiments/inference_scenario.example.toml)):

```toml
[inference]
start = "2000-01-15T00:00:00"
end = "2000-01-31T00:00:00"
device = "cpu"                  # "gpu" requires --gpus all; no CPU fallback
spinup_days = 14

[scenario]
lon_min = 14.0
lon_max = 16.0
lat_min = 45.0
lat_max = 47.0
manning_factor = 1.2
application = "during_spinup"   # or "output_window"
```

**4. Run** (add `--gpus all` for `device = "gpu"`):

```powershell
docker run --rm -v "C:\path\to\ws:/work" wflow-routing-gnn-infer:1.12.6 /work/scenarios/<name>.toml
```

The results are written to `<ws>\output\<name>\`: `scenario_pred.nc` (gridded `river_q` in
m³/s and `river_h` in m) and `provenance.toml`. If those files already exist, the run fails
unless `[inference] overwrite = true` is set.

**Caveats**

- The 14-day spin-up is provisional.
- The roughness response is learned by the GNN and has not been validated against Wflow.
- CPU and GPU results were compared on the Sava workspace for 2000-01-15 to 2000-06-30 and
  agree closely: the 99.9th-percentile relative differences are about 1e-5 (`river_q`) and
  7e-5 (`river_h`), the medians are about 1e-7, and the differences do not grow over the
  rollout.
- The input grid must match the training grid (river mask, node ordering, LDD topology, and
  coordinates).

## Repository layout

```text
src/          package source (preprocessing, GNN, mass balance, training, pipeline, inference)
scripts/      command-line entry points (pipeline, train, hparsearch, export, infer) and utilities
experiments/  config templates and archived experiment configs/results
models/       Wflow models used to generate training data
test/         test suite (runtests.jl); test_data/ holds test fixtures
docs/         project documentation
Dockerfile    inference container image
```

## Documentation

- [docs/PROJECT.md](docs/PROJECT.md): goals, design, and current architecture
- [docs/DECISIONS.md](docs/DECISIONS.md): architecture and design decisions
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): experiment archive and results
- [docs/PERFORMANCE.md](docs/PERFORMANCE.md): computational performance benchmarks
- [docs/TODO.md](docs/TODO.md): open work items
- [docs/INFERENCE_SCENARIO.md](docs/INFERENCE_SCENARIO.md): scenario inference, export, and container
