Concrete todos of changes and features to be implemented.

Distilled from the `slurm-246431` (full-basin divergence) post-mortem and the
peak-discharge research notes. Full detail and parameter-estimation recipes in
[notes/peak_accuracy_todo.md](notes/peak_accuracy_todo.md). Each item should land
behind a toggle so it can be A/B-tested against current behaviour.

---

# Inference container — Manning roughness scenario

Package inference for an existing trained model, with a spatial roughness
adjustment and no training or per-scenario baseline run. The current `infer_run`
operates on prepared train/validation splits and reference states; the new
workflow must also accept an arbitrary requested window and forcing without
requiring ground-truth q/h throughout the window.

- [x] Define and document a TOML inference configuration: trained run/artifact
      path, input forcing and grid paths, output directory, simulation start/end,
      CPU/GPU device, spin-up duration (initial default 14 days), and scenario
      bounding box in latitude/longitude, positive finite Manning multiplier and application
      timing (during spin-up or starting at the output window).
- [x] Load the trained weights **and their matching saved model settings,
      topology, node-to-grid mapping, training normalization and physical
      postscales**. Validate artifact/version compatibility and input grid,
      units, timestep, timestamps and forcing coverage, including spin-up;
      report invalid or missing inputs explicitly. Do not refit normalization
      on the inference or scenario data.
- [x] Initialize q and h to zero in physical units, then apply the saved
      normalization. Run the full network with preceding forcing for the
      configured spin-up and emit only the requested window. Specify and test
      the initial-state/forcing timestamp convention and output endpoints.
- [x] Apply the multiplier to Manning roughness in physical units for river nodes
      inside the latitude/longitude bounding box using the existing node mapping,
      before applying the **original** static-feature normalization. Validate
      coordinate compatibility with the input grid; do not silently interpret
      projected coordinates as latitude/longitude. Do not modify the source data;
      reject invalid bounds or factor and report how many nodes were affected.
      Preserve the rest of the domain.
- [x] Reuse the existing model-loading, rollout and NetCDF-writing functionality
      where appropriate, without invoking training or requiring validation truth.
      Write Wflow-compatible gridded q/h and provenance including model and
      input identifiers, scenario, spin-up, timestamps and device. An individual
      scenario run must not also execute a baseline run.
- [x] Build a reproducible inference image pinned to compatible Julia and
      project dependencies. Put any new launcher scripts in `scripts/` and copy
      them into the image **at build time**; launch requires no script mount.
      Document mounting the config and model/input data read-only and an output
      directory writable, including container-visible paths.
- [x] Support CPU and NVIDIA GPU execution. Document host driver, NVIDIA
      Container Toolkit and Docker GPU access (including Windows/WSL 2 where
      relevant); when GPU is explicitly requested, check CUDA availability and
      fail clearly rather than silently switching to CPU.
- [ ] Test factor 1 against an existing reference rollout, bounding-box
      selection and unchanged input data, normalization round trips, spin-up
      alignment and output shape/timestamps, missing/incompatible inputs, and
      CPU/GPU agreement within tolerances where GPU is available. Smoke-test the
      built image using only the documented launch-time mounts.
      **UNVERIFIED — execution unavailable in this session:** the existing
      test suite contains the targeted CPU/reference/bbox/normalization/spin-up
      coverage, but this worktree could not launch its Julia executable. Docker
      Desktop was reachable as a client but the daemon was denied access, and
      therefore no Docker or Docker-GPU smoke test was executable. The host has
      an NVIDIA RTX A1000 Laptop GPU, but Julia/CUDA agreement and container GPU
      access remain unverified.
      **Update 27-11-2026 (user-reported):** the rebuilt image ran the Sava
      scenario successfully on CPU and on GPU (`--gpus all`) with only the
      documented mounts. CPU/GPU numerical agreement of those outputs has not
      yet been compared.
      **Planned 01-12-2026 (CPU/GPU agreement on Sava):** in the exported
      workspace run three configs over 2000-01-15..2000-06-30 with 14 d spin-up:
      factor 1.2 on CPU, factor 1.2 on GPU, factor 1.0 on CPU. Compare with
      `scripts/compare_scenario_outputs.jl` (river_q/river_h): identical missing
      mask; relative diff above a flow/depth floor (q ≥ 1 m³/s, h ≥ 0.05 m) with
      median ≤ 1e-5 and 99.9th pct ≤ 1e-3; no sustained growth of the per-step
      max relative diff; CPU–GPU noise < 1 % of the scenario signal
      (factor 1.2 − 1.0) inside the bbox where the signal is non-negligible.
      Thresholds are provisional; sustained growth would indicate rollout error
      amplification (a model-stability finding), not just a device issue.
      **Result 01-12-2026 (user-run, PASS):** Sava exported workspace,
      2000-01-15..2000-06-30 (168 output steps, 14 d spin-up), factor 1.2 CPU vs
      GPU, base factor 1.0 CPU. Masks identical. river_q: rel diff median 1.1e-7,
      p99.9 1.3e-5, max 4.5e-5 (at the Sava outlet, ~351 m³/s); per-step max rel
      decreases 4.5e-5 → ~6e-6. river_h: rel median 2.3e-7, p99.9 6.7e-5, max
      1.1e-4; max |Δh| 0.23 mm → ~0.65 mm (early April) → 0.25 mm, tracking the flow
      regime with flat relative error (~6–7e-5), i.e. bounded, no accumulation.
      Noise/scenario-signal inside the bbox: q median 9.6e-6, p99.9 8.7e-4, max
      2.6e-3; h median 4.2e-6, p99.9 6.4e-4, max 3.2e-3; none > 1 %. CPU and GPU
      are interchangeable for these scenarios. Not covered: spin-up frames,
      multi-year runs, other models/extremes; accuracy vs Wflow remains open.
- [ ] Validate the provisional 14-day spin-up across additional dates, flow
      regimes and locations by comparing cold-start and Wflow-initialized
      rollouts. The initial local check covered three small-Sava validation
      starts and basin-wide RMSE only. Compare selected roughness scenarios
      against Wflow for q/h peaks, timing and mass balance; the hybrid backbone
      remains based on training statistics, so roughness sensitivity is not
      guaranteed to be physically accurate.
      **UNVERIFIED — no additional suitable execution/reference set was
      available:** 51 complete trained small-Sava run directories were
      inventoried, along with the local test-model static/forcing/Wflow fixture,
      but no additional 14-day Wflow cold-versus-initialized reference runs or
      trained roughness-vs-Wflow scenario set could be executed here. Do not
      infer completion from the existing basin-wide check.
- Touch: `src/pipeline.jl`, `src/rollout.jl`, `src/preprocess.jl` as needed,
  `scripts/`, container build files, relevant tests and user documentation.

## Inference container — reduce first-call compilation (ABANDONED 27-11-2026)

See DECISIONS.md, "DECIDED 27-11-2026 — ABANDONED". A PackageCompiler
sysimage build was implemented but its build stage repeatedly ran out of memory
(signal 9 / BuildKit EOF), and the user judged the optimization not worth it.
The container stays on the single-stage image with runtime JIT compilation on
the first model call; the sysimage changes are reverted. Nothing to pick up.

---

# Inference container — config-only launch from a workspace layout (IMPLEMENTED 01-12-2026)

See DECISIONS.md, 30-11-2026. Goal: on a machine without the repo or training,
run `docker run --rm [--gpus all] -v "<ws>:/work" wflow-routing-gnn-infer:1.12.6
/work/scenarios/<name>.toml` with nothing else. Workspace layout:

```text
<ws>/
  model/                        exported trained run (export step below)
    prep/preprocessed.jld2
    model/model.jld2
    model/model_settings.toml
    (schema TOML only if the run used a custom, non-preset schema)
    export.toml                 export metadata
  input/
    staticmaps.nc               exported with the model
    forcing.nc                  exported: verbatim copy of the training Wflow output
                                (full file); may be replaced by user-supplied forcing
  scenarios/<name>.toml
  output/<name>/                created per run
```

- [x] **Export command.** Add `export_inference_bundle(run_dir, dest)` plus a
      launcher `scripts/export_inference_bundle.jl <run_dir> <ws>` that writes
      `<ws>/model/` and `<ws>/input/staticmaps.nc`. Copy **only** files the
      inference path actually loads (determine by reading `inference_scenario` /
      `load_model` / `load_schema`; do not copy `output/data/{train,val,test}.jld2`,
      checkpoints, metrics, plots, logs). Copy the training staticmaps from
      `prep.staticmaps_file`; fail clearly if it is missing. Copy a custom schema
      TOML only when `prep.wflow_schema` is not a preset, and make the bundle
      refer to it by relative path. Refuse to overwrite an existing non-empty
      `model/` unless `--force`.
      *Implemented 30-11-2026 (`src/export.jl`, `scripts/export_inference_bundle.jl`;
      extra `--staticmaps`/`--output-file` overrides for runs trained on another
      machine; custom schema → `model/schema.toml`, referenced from `export.toml`).
      Tests in `test/test_pipeline.jl` pass (user-run 30-11-2026).*
- [x] **Export forcing (verbatim).** Copy the training Wflow output
      (`prep.output_file`) unchanged to `<ws>/input/forcing.nc` — the full file,
      all variables and the full time span — so one export serves every
      scenario; time-window selection stays in the inference routine. Use a
      streamed file copy (Sava source is ~12 GB); fail clearly if the source is
      missing. `--no-forcing` skips it for users who supply their own forcing.
      Record source path, size and checksum in `export.toml` (log progress while
      hashing). Test: the exported file is byte-identical to the source.
      *Implemented 30-11-2026; byte-identity test passes.*
      *Fixed 30-11-2026: `Base.cp` (libuv `sendfile`) failed on the ~12.4 GB Sava file on
      Windows; now a chunked copy+SHA-256 in one pass via `<dst>.partial`. Verified: Sava
      export 30-11-2026 copied all files with sizes equal to the sources (forcing
      12 435 203 330 B); tests pass.*
- [x] **Store training grid coordinates.** Make the exported artifact carry the
      training lon/lat vectors (and grid size), e.g. in `export.toml` or an extra
      field, so `_scenario_grid` always compares input coordinates against the
      training grid instead of skipping the check when the original staticmaps
      path is absent. Keep reading older run directories (fall back to current
      behaviour with the existing warning/provenance flag).
      *Implemented 30-11-2026: `[training_grid]` (lon, lat, nrows, ncols) in
      `export.toml`; `preprocessed.jld2` stays byte-identical. Test passes; container
      run from the exported Sava workspace recorded
      `training_grid_coordinates_checked = true` (user-run 30-11-2026).*
- [x] **Export metadata/versioning.** `export.toml`: export format version,
      `PREP_SCHEMA_VERSION`, package version/commit if available, source run dir,
      export time, SHA-256 of every exported file. The runner rejects an
      unsupported export version with a clear message.
      *Implemented 30-11-2026 (`INFERENCE_EXPORT_VERSION = 1`; `SHA` stdlib added
      to Project.toml, Manifest resolved). Tests pass. Note: `git_commit` records
      HEAD only, not uncommitted changes.*
- [x] **Layout defaults in the scenario config.** When omitted: `run_dir =
      "/work/model"`, `staticmaps = "/work/input/staticmaps.nc"`, `forcing =
      "/work/input/forcing.nc"`, `output_dir = "/work/output/<config file stem>"`.
      Explicit paths stay allowed; relative paths resolve against the workspace
      root (`/work`) — **document the change** from config-relative resolution, or
      keep config-relative and adjust defaults consistently; pick one rule and
      test it. Reject resolved paths outside the workspace root with a clear
      error. The workspace root defaults to `/work`, overridable for local
      (non-container) runs via an env var or config key.
      *Implemented 01-12-2026 (`parse_scenario_config`): workspace mode when the
      config's parent dir is `scenarios/` (root = its parent) or `[inference]
      workspace` is set; relative paths → root, containment checked after
      normpath/realpath. Legacy mode (otherwise) unchanged. Documented in
      INFERENCE_SCENARIO.md. Tests pass (user-run 01-12-2026).*
- [x] **One scenario per config.** Keep single `[scenario]`; reject unknown keys
      / extra scenario tables with a clear error.
      *Implemented 01-12-2026: unknown top-level tables, `[[...]]` arrays and
      unknown keys rejected (error lists allowed keys). Tests pass.*
- [x] **Output safety.** Fail if `output/<name>/` already contains
      `scenario_pred.nc` unless `overwrite = true` in the config.
      *Implemented 01-12-2026: also `provenance.toml`; checked first in
      `inference_scenario` (before export/model/forcing loading), both modes.
      Tests pass.*
- [x] **Errors and provenance.** Missing layout entries produce an error that
      prints the expected layout. Provenance additionally records workspace root,
      the scenario config contents/path, SHA-256 of model files (from
      `export.toml`), staticmaps and forcing (hashing the large forcing may be slow —
      log progress or allow `hash_forcing = false`).
      *Implemented 01-12-2026: provenance `mode`, `workspace_root`,
      `[scenario_config]` (parsed config), `[export]` (version, source run dir,
      recorded size/SHA-256 per file, current size + `size_matches`). Hashing is
      opt-in: `verify_checksums = true` streams SHA-256 of model files, staticmaps
      and forcing (`_sha256_file`) and fails on mismatch. Tests pass.*
- [x] **Docs & example.** Update `docs/INFERENCE_SCENARIO.md` and
      `experiments/inference_scenario.example.toml` to the workspace layout as
      the primary usage (export → copy workspace → `docker run`), keep the
      multi-mount form only as an advanced note. Show the minimal scenario TOML.
      *Done 01-12-2026.*
- [x] **Tests.** (1) Export the test-fixture trained run to a temp workspace and
      assert the exact file list (nothing extra, nothing missing). (2) Run
      `inference_scenario` from the exported workspace with workspace root set to
      the temp dir and compare outputs with a run from the original run directory
      (identical). (3) Minimal config with only window/device/spin-up/scenario
      works. (4) Errors: missing `model/`, missing `input/forcing.nc`, path outside
      workspace, export-version mismatch, existing output without overwrite.
      (5) Training-grid coordinate check runs (provenance flag true) from an
      exported bundle without the original staticmaps path.
      *(3), (4) added 01-12-2026 in `test/test_pipeline.jl` (plus overwrite=true,
      unknown key/table, legacy relative paths, verify_checksums pass/fail);
      all pass (user-run 01-12-2026, after fixing a test-only closure that
      rebound the outer `inf`).*
- [x] **Container smoke test (user-run).** Export the Sava run
      (`experiments/sava_v081_e25_fulldomain_kmin002/..._hps01_s01`), including
      the full forcing file, to a fresh workspace outside the repo and run CPU
      and GPU with only the workspace mount, for at least two scenario configs
      with different windows against the same export. Report exported size and
      file list.
      *Done 01-12-2026 (user-run): Sava export to `C:\Users\tromp_wm\wflow_ws_sava`
      (6 files, ~12.5 GB, forcing 12 435 203 330 B); rebuilt image run with only
      `-v <ws>:/work` for `manning_x1.2` (GPU, 2000-01-15..31, 14 d spin-up) and
      `manning_x0.8` (CPU, 2000-01-22..31, 14 d spin-up). Both provenance files show
      `mode = "workspace"`, `workspace_root = "/work"`, `export_version = 1`,
      `training_grid_coordinates_checked = true`, `size_matches = true` for all
      exported files. Numerical CPU/GPU agreement and scenario accuracy vs Wflow
      are not covered by this smoke test.*
- Touch: `src/inference.jl`, `src/pipeline.jl` (export/load helpers),
  `scripts/export_inference_bundle.jl` (new), `docs/INFERENCE_SCENARIO.md`,
  `experiments/inference_scenario.example.toml`, `test/test_pipeline.jl`.
  No change to model numerics; the image itself (Dockerfile) should need no
  change beyond documentation.

---

# Code cleanup & reuse (PROPOSED 27-11-2026)

See DECISIONS.md, 27-11-2026 "Code cleanup & reuse". Refactor only — **no change
to model numerics, normalization, defaults or output formats.** Guardrails for
every item: existing tests pass unchanged (`julia --project=. test\runtests.jl`);
a fixed CPU rollout, `infer_run` output and `inference_scenario` output on the
test fixture are bit-identical before/after (compare saved arrays/NetCDF);
public names keep working (add the new name, keep the old as an alias where
scripts/tests use it). Land items as separate small commits in the order below.

## C1. Shared normalization helpers (highest value)

- [ ] Add in `src/preprocess.jl` (next to the normalization code):
      `norm_stat_vec(x, n)` (scalar or per-node → `Vector{Float32}`, length and
      finiteness checked), `to_normalized(prep_or_stats, postscale, name, x)` =
      `(x ./ postscale .- μ) ./ σ` and `to_physical(..., name, z)` =
      `(z .* σ .+ μ) .* postscale` (postscale optional), for node-major
      matrices/3-D arrays.
- [ ] Replace the copies: `_scenario_norm_vec`, `_scenario_state0`,
      `_scenario_forcing_norm`, `_scenario_physical_states` (`src/inference.jl`);
      `stat_vec` + denormalization in `evaluate_trajectory` and the other
      state→physical conversions in `src/rollout.jl` (~L306–317, 438–439,
      510–512, 647–654); `src/analysis.jl` ~L420. Keep inference's explicit
      validation errors (positive σ/postscale) in the helper or at the call site.
- [ ] Add a static-feature inverse (or explicit assertion) used by
      `_scenario_static` so recovering physical `river_manning_n` fails loudly if
      `STATIC_TRANSFORMS` ever gains a Manning transform (today it relies on
      Manning being plain z-score, `src/preprocess.jl` ~L322–329).
- Test: one round-trip test (`to_physical(to_normalized(x)) ≈ x`, scalar and
  per-node stats).

## C2. Prep / run loading

- [ ] `load_prep(run_dir; load_splits = true)`: when `false`, skip the
      `train/val/test.jld2` files (empty splits) and validate required fields as
      `_load_scenario_prep` does now. Delete `_load_scenario_prep` and use this.
- [ ] Rename `_run_dirs` to a public, exported `run_dirs` (keep `_run_dirs` as
      alias); 26 scripts call `W._run_dirs`.
- [ ] Add `load_trained_run(run_dir; load_splits = true) -> (; prep, ms, ts, model)`
      wrapping settings + `load_prep` + `load_model`; use it in the six profiling
      / benchmark scripts that repeat this sequence (`benchmark_inference_vs_train`,
      `benchmark_rollout`, `decomp_forward`, `diag_overhead`, `profile_forward`,
      `typecheck_forward`) and in `inference_scenario`.
- [ ] Add `split_output_path(run_dir, split; kind = "pred")` resolving
      `output/<split>_<kind>.nc` with the legacy `<run_dir>/<split>_<kind>.nc`
      fallback.

## C3. Grid / node mapping / axis alignment

- [ ] Extract `river_nodes(staticmaps_file, domain, schema) -> (; node_ids, rows,
      cols, nrows, ncols, edge_src, edge_tgt)` from `build_wflow_graph` steps 2–3;
      use it in `build_wflow_graph` and `_scenario_grid` (inference keeps its
      comparison against the saved mapping/topology).
- [ ] Extract `grid_lonlat(staticmaps_file, schema)`; use in `_scenario_grid`
      and `write_regrid_to_netcdf`.
- [ ] Unify axis-alignment logic: make inference's tagged-axis matcher
      (`_axis_tag`, `_same_axis`) the shared implementation and have
      `check_and_correct_grid_alignment` use it. **Check** that the stricter
      tolerance (rtol 1e-6/atol 1e-8 vs current rtol 1e-5 on sorted coords) still
      accepts all existing training datasets (test fixture + `models/sava_v081`);
      if not, keep the old tolerance for preprocessing and document why.

## C4. Memory-safe preprocessing reads

- [ ] `build_wflow_graph`/`extract_timeseries` reads each output variable whole
      (`out_ds[name][:, :, :]`), the pattern that OOM-killed the container on the
      12 GB Sava `output.nc`. Reuse the streaming, river-bounding-box slab reader
      from `_read_scenario_forcing` (factor it into a shared reader) so
      preprocessing memory scales with river nodes × time, not the full raster.
      Verify identical `preprocessed.jld2` contents on the test fixture.

## C5. Rollout core

- [ ] Factor the shared parts of `rollout` and `rollout_ensemble`
      (`src/rollout.jl` ~L28–99, 137–228): device transfer, warm-up, GPU sync,
      per-step `time_ns` timing and summary log, CPU return. Keep their distinct
      state/forcing layouts.
- [ ] Add `flatten_windows(split)` and use it in `evaluate_trajectory`, the
      fixed-horizon evaluation, rollout diagnostics and the four scripts defining
      `_flatten`.
- [ ] Optional: simplify the two `application` branches of `inference_scenario`
      into one "roll segments with given static features" helper.

## C6. Mass-balance builders

- [ ] Extract the common setup of `build_massbalance` and
      `build_muskingum_continuity` (`src/massbalance.jl` ~L197–228, 837–880):
      stats broadcasting, inflow-postscale choice, q/h/inwater constants and
      routing adjacency from `src_edges`/`tgt_edges`. Formulation-specific
      operators stay separate. Bit-identical model outputs required.
- [ ] Update the stale interface comment (`src/massbalance.jl` ~L16–22) to list
      `MuskingumContinuityHybrid`.

## C7. Shared metrics

- [ ] Add `nse(pred, truth)` and `rmse(pred, truth)` next to `kge_metrics`
      (`src/postprocess.jl`), with explicit NaN / zero-variance behaviour matching
      the current src implementations. Use them in `src/attribution.jl` ~L275–286
      and `spatial_error_metrics` where the semantics match.
- [ ] Replace script copies: `_nse` (`skill_vs_rollout_time`,
      `test_vs_val_summary`), `_rmse`/`_rmse_nse`, and `_kge` (3 copies:
      `representative_node_hydrographs`, `skill_vs_time_qh`,
      `subcatch_size_rmse_nse`) with the src functions / `kge_metrics`. If a copy
      differs semantically (e.g. NaN filtering), note it and keep behaviour.

## C8. Scripts: use src, share script-only helpers

- [ ] Replace the 4 time-axis loaders (`_times` in `mass_balance_figure`,
      `_timeaxis` in `peak_timing_analysis`, `_rollout_times` in
      `skill_vs_rollout_time`, `_load_times` in
      `subcatch_size_composition_regimes`) with
      `load_regrid_times(split_output_path(...))`.
- [ ] Replace the 3 channel-area helpers (`_channel_area`, `_wl`, `_wl_and_river`
      in `mass_balance_figure`, `strict_mass_balance`, `mb_necessity_demo`) with
      `prep.postscale["river_q"] ./ prep.postscale["river_h"]` (as in
      `src/analysis.jl` ~L433) or a small src helper. These copies hardcode NetCDF
      names instead of the schema — verify the values agree before switching.
- [ ] Create `scripts/lib/analysis_common.jl` for the `subcatch_*` family:
      `_med` (5 copies), `_logedges` (4), `_binindex` (4), `_vardesc` (3),
      `_regime_labels` / `_scores` / `_regime_scores` (2 near-identical copies —
      reconcile the 8 differing lines deliberately).
- [ ] Create `scripts/lib/bench_common.jl` for benchmark/profiling scripts:
      `parse_args`, `timeit` (3 signatures → one), `_round6`,
      `_load_toml_or_empty`. Evaluate merging `benchmark_rollout.jl` into
      `benchmark_inference_vs_train.jl`.
- [ ] Optional: a shared script preamble (`Pkg.activate`, CairoMakie setup)
      included by scripts.
- [ ] Check overlap of `up_sum` (`strict_mass_balance`) and `upstream_topology`
      (`subcatch_error_vs_topology`) with network helpers in `src/attribution.jl`;
      reuse src where equivalent.

## C9. Long functions (readability; lower priority)

- [ ] Split by I/O / computation / orchestration, no behaviour change:
      `build_wflow_graph` (`src/preprocess.jl` ~L477–700), `train_model!`
      (`src/training.jl` ~L660–1047), `autotune` (`src/tune.jl` ~L542–731),
      `hpar_search` (`src/hparsearch.jl` ~L470–572), `_rollout_mb_diagnostics`
      (`src/rollout.jl` ~L604–680).
- [ ] Consolidate GPU memory/status helpers (`src/pipeline.jl` ~L283–291,
      `src/tune.jl` ~L102–118, `src/hparsearch.jl` ~L393–400) into one utility;
      keep the OOM policy in `tune.jl`.

## C10. Housekeeping

- [ ] Mark compatibility surfaces explicitly as legacy in docstrings/docs (no
      removal): `MassBalanceLayer` alias, `mb_inwater_unscale`, the `run.jl`
      wrappers around the 4-stage pipeline, the unused `lr_steps` config key.
- [ ] Move or ignore committed benchmark outputs in `scripts/`
      (`benchmark_batched_agg.png`, `benchmark_message_passing.png`,
      `benchmark_scaling.png`) — e.g. to `docs/figures/` if referenced, else delete
      and add to `.gitignore`.
- [ ] Add the root-level scratch outputs to `.gitignore` (`*_out.txt`,
      `_out_test_pipeline.txt`, `regen_mb.log`, `slurm-*.out` already partly
      covered).
- [ ] Researcher/user decision first: list analysis scripts whose results are
      already recorded in `docs/EXPERIMENTS.md` and are no longer run; archive
      those (e.g. `scripts/archive/`) instead of refactoring them under C7/C8.
- Touch: `src/preprocess.jl`, `src/pipeline.jl`, `src/inference.jl`,
  `src/rollout.jl`, `src/massbalance.jl`, `src/postprocess.jl`,
  `src/attribution.jl`, `src/analysis.jl`, `src/training.jl`, `src/tune.jl`,
  `src/hparsearch.jl`, `src/WflowRoutingGNN.jl` (exports), `scripts/`,
  `scripts/lib/` (new), tests for new helpers, `.gitignore`.

---

# Code restructuring — 4-stage pipeline + mass-balance separation

**DONE (shipped 2026-10-21).** The restructure landed as R1–R7 + the performance
acceptance gate: the 4-stage pipeline (`preprocess → train → infer → analyze`,
dispatched via a `Stage` hierarchy, CLI `scripts/pipeline.jl`), MB code split into
`src/sparse_ops.jl` + `src/massbalance.jl` with a `MassBalanceFormulation` dispatch
hierarchy, and the layer-free post-hoc `mb_residual_diagnostics`. Verified
bit-for-bit against the pre-refactor fused path on a golden run (`sava_small_v081`,
CPU+GPU) with no performance regression. See [DECISIONS.md](DECISIONS.md) →
IMPLEMENTED 19-10-2026 and [CHANGELOG.md](CHANGELOG.md) 2026-10-21. Only the R5b
lateral-inflow experimental follow-up (below) is still open.

## R5b. Lateral-inflow (inwater) scaling in `ThetaKinematicWave`

Behaviour-changing, so kept out of the restructuring steps; done as a separate,
A/B-tested change (default now uses the fixed physics).

- [x] Confirm the discrepancy: `inwater_phys = forcing·σ_iw + μ_iw` lacked the
      `postscale["river_inwater"]` (upstream area `a`) factor, whereas
      preprocessing divides inwater by `a` before z-scoring. True-data check
      (`sava_small_v081`, val split, layer `h_raw(true q)` − wflow `river_h`):
      legacy rms 3.92 m / median 0.29 m / max 252 m; fixed rms 0.0331 m /
      median 0.0016 m / max 2.7 m (equal to the wflow reference residual, so the
      remaining error is data-intrinsic, see last item).
- [x] Where the factor lives: `build_massbalance(...; unscale_inwater = true)`
      stores the per-node `postscale["river_inwater"]` in the new
      `ThetaKinematicWave.postscale_inwater` field; forward, `mb_decoder_features`
      and `mb_diagnostics` use `(forcing·σ + μ)·a`. Toggle:
      `ModelSettings.mb_inwater_unscale` (config key `mb_inwater_unscale`,
      default `true`; `load_model_settings` defaults a missing key to `false`, so
      old checkpoints keep the legacy behaviour; `Flux.loadmodel!` fills the new
      field for legacy checkpoints). Templates updated.
- [x] Related bug fixed in `_rollout_mb_diagnostics` ([src/rollout.jl](../src/rollout.jl)):
      `mb_diagnostics` got the **predicted** state as the current state. It now
      gets the state before the step, with the new q from the prediction. This
      changes `h_raw`, floor fractions, `net_flux` and volume-budget numbers of
      **all** runs (old values in `docs/EXPERIMENTS.md` are not comparable).
- [x] Tests: `test/test_gnn.jl` ("lateral inflow un-scaling (R5b)": toggle,
      physical budget, legacy layer, θ < 1, gpu/cpu/precompute, legacy checkpoint
      loading, settings round-trip); `test/test_pipeline.jl` residual agreement
      now compares the layer's own `pred_q/pred_h/inwater`. Full suite 4870/4870.
- [x] Effect on a learned model. (a) e13b weights (co-adapted to the legacy layer),
      inference only, val: legacy toggle reproduces e13b (pooled q KGE 0.877 vs.
      stored 0.887); the fixed layer with those weights degrades (0.379), as
      expected for a mismatched layer. (b) Compressed retrain from scratch, GPU,
      seed 1, 42 epochs (strategy steps [1,2,4,6,8,10] × 7), same hyper-parameters
      as e13b (legacy | fixed): pooled q KGE 0.490 | 0.547, gauge q KGE
      0.281 | 0.370, gauge peak ratio 1.27 | 0.98, `frac_h_raw_neg_node_mean`
      0.587 | 0.120, layer residual rms 2.06 | 1.60 m; but depth worse: median
      `river_h` rmse 0.53 | 2.58 m, `overpred_freq` 0.24 | 0.90, volume_pbias
      458 | 593 %, val h_1step 8.5 | 71. Both variants are unstable in fixed-horizon
      rollouts at this length (rmse 2e16 | 3e6). Conclusion: q improves and the
      floor stops being hit by most nodes, but depth is not better yet;
      **inconclusive** because of the single seed and the 42-epoch schedule.
- [ ] Full-length A/B on HPC (300 epochs, several seeds, e13b recipe, with/without
      `mb_inwater_unscale`) before relying on the fixed layer for results; check
      the depth bias with the fixed layer (possibly needs re-tuned `h_floor`/prior).
- [ ] Explain the non-zero residual of the wflow reference on `sava_small_v081`
      (rms 0.033 m, max 2.7 m; `[mass_balance_residual.reference]`): dry/floored
      nodes, lakes/reservoirs, or a different inflow definition (e.g. `inwater`
      vs. `inwater + runoff`); inspect `metrics/mb_residual_by_node.csv`.

---

# Enforce non-negative predicted discharge (physics floor)

From E3: the free-rollout produced **unphysical negative discharge** (daterange
`river_q_pred` min ≈ −6 m³/s across cells) as the model collapsed toward zero.
River discharge cannot be negative.

- **Current code (partial floor already exists — do NOT re-implement it).** The
  MB layer already floors its *internal* physical discharge at zero
  (`q_phys_new = max.(0f0, …)`, [src/massbalance.jl](../src/massbalance.jl#L299),
  since commit `5cb4922`), and `rollout_mb_diagnostics` reports that floored copy.
  The gap is
  that this floored value does **not** propagate: the MB layer returns only `h`,
  so the **state/decoder q that carries to the next step is un-floored**, and
  `fixed_horizon_metrics` reconstructs its reported q directly from `q_norm`
  **without** a floor ([src/rollout.jl](../src/rollout.jl#L483)) — hence E3's
  negative anchor/daterange q.
- [x] Floor the **propagating** predicted `river_q` (the decoder/state q, not
      just the internal h-path copy) so negative flow cannot feed the next step —
      e.g. `softplus`/`relu`/`max(·,0)` on the reconstructed absolute flow, chosen
      so it does not break the MB water-balance derivation of `river_h` or its
      gradients.
- [x] Floor the reported q in `fixed_horizon_metrics`
      ([src/rollout.jl](../src/rollout.jl#L483)) consistently with the state floor.
- [ ] Verify it does not mask instability (a floored-but-still-collapsing model
      should still be detectable via PBIAS / peak_ratio, not hidden by clamping).
- Touch: `src/gnn.jl` (decoder / state q), `src/rollout.jl`
  (`fixed_horizon_metrics`), a test asserting `q ≥ 0`.

---

## 2b. Validation metrics — remaining items

Tier 1 (peak diagnostics: `peak_epoch_diagnostics`) and Tier 2
(`river_q_performance_metrics`: KGE, r/α/β, MAE, PBIAS, event peak + FHV, pooled)
are **done and wired in** (see [CHANGELOG.md](CHANGELOG.md) 2026-09-04).
Remaining:

- [ ] **Per-gauge (not pooled) reporting** — blocked: no "gauge" concept exists
      in the codebase yet; needs a design decision (which nodes count as gauges)
      before implementing. `river_q_performance_metrics` currently reports pooled
      (all-river-node) metrics only.
- [ ] **Tier 3 detection metrics (POD / FAR / CSI)** — `event_detection_metrics`
      exists as a unit-tested helper but is **not wired in**; deferred until a
      detection/exceedance head exists in the codebase.
- Touch: `src/postprocess.jl` (metric helpers), `src/analysis.jl` (stage-4
  wiring) (when unblocked).

## 3. Pushforward / detached-rollout trick (toggle)

- **Definitions (both cut the BPTT tape to O(1) via stop-gradient — this is the
  `Flux.ignore_derivatives` primitive already used in `src/strategy.jl`, NOT a
  forward-mode/JVP linearisation of `f_θ`):**
  - **`:pushforward` (Brandstetter et al. 2022).** Unroll `k` steps with the
    *actual* nonlinear `f_θ` but under stop-gradient, then take **one**
    gradient-carrying step from that self-generated state and score **only that
    final step**: `x_{t+k-1} = detach(f_θ∘…∘f_θ(x_t))`, loss on
    `f_θ(x_{t+k-1})` vs `y_{t+k}`. The differentiated step sees a
    distribution-shifted (self-rolled) input → teaches robustness to the model's
    own rollout error. Supervises the endpoint only.
  - **`:detached` (truncation-length-1).** Detach the incoming state at **every**
    step, take one differentiable `f_θ` application, score **that** step, then
    detach its output before the next: `x̂_{t+1} = f_θ(detach(x_t))`, loss each
    step. Keeps per-step hydrograph supervision (matters for the dense daily q/h
    targets + peak-weighted loss) with O(1) tape depth. `k` is fixed at 1 — there
    is no configurable TBPTT window in this design.
- [x] `rollout_grad = :full_bptt | :pushforward | :detached`, default full-BPTT.
- [x] Detached (truncation-length-1) variant preferred: per-step loss, backprop
      one step, O(1) tape depth — should make gradient checkpointing unnecessary.
- [ ] Benchmark step time & peak memory vs. full-BPTT at `steps=10`.
- **Note:** fixes rollout-depth instability & training time, *not* the epoch-2
  single-step blow-up (that is items 1 & 2). Pair it with them.
- Touch: `src/strategy.jl`, `src/training.jl`, config.

## 3c. Hybrid pushforward + teacher-forced 1-step loss

**Motivation (E6).** Pure `pushforward` is the first lever to lower `amp`
(11.0→6.4) and give a finite fixed-horizon rollout, but it supervises **only the
detached endpoint**, so in deep curriculum phases the 1-step map and `river_h` are
never directly trained — E6 regressed `val_q_1step` 0.0144→0.165 and `river_h`
spatial NSE −7.9→−96. Decouple long-horizon self-correction from 1-step/h
supervision with a convex combination:
`L = α·L_pushforward + (1−α)·L_1step`.

- [x] Add the **teacher-forced** 1-step term: for `t in 1:k`, forward from the
      **ground-truth** state `batch[t].ndata.state` (NOT the rolled/detached
      state — that is the `:detached` signal, which E6 showed is a net negative,
      `amp`↑12.7) and score `step_loss` vs `targets[t]`. O(1) tape, no BPTT; reuse
      the existing `one_step_loss` machinery ([src/strategy.jl](../src/strategy.jl#L516)).
- [x] Only active when `rollout_grad = :pushforward`; keep `step_loss` shared so
      `loss_type` / `h_loss_weight` / peak params apply consistently to both terms.
- [x] Config knob `pushforward_tf_weight = (1−α)`, **default 0.0** (= today's pure
      pushforward exactly; no behaviour change for existing configs). Prefer a
      weight over a new enum value so `α=1` continuously recovers pure pushforward.
- [ ] Validate with an **α sweep** on the E6-pushforward base
      (`pushforward_tf_weight ∈ {0.0, 0.25, 0.5, 0.75}`). Win condition: recover
      `val_q_1step`/`river_h` toward full_bptt **while** `amp` stays ~6.4 and the
      fixed-horizon RMSE stays finite (i.e. break the E6 trade-off).
- **Prerequisite** for the deeper curriculum schedule (extending `steps` toward
  `eval_horizon`): decoupled 1-step/h supervision is what lets the deep phases be
  front-loaded without starving h.
- Touch: `src/strategy.jl` (`loss_function` pushforward branch), `src/training.jl`
  / `TrainingStrategy` (the weight field), config.

---

# Mass-balance redesign — B/C hybrid (Muskingum backbone + continuity readout)

> **✔✔ VALIDATED & ADOPTED (E15, 2026-10-25); CONFIRMED ROBUST + SCALED (E16/E18, 2026-10-26);
> HEADWATER LEVER FOUND & KNEE CLOSED (E17→E20, 2026-10-28/29).**
> The B/C hybrid (`mb_formulation = "muskingum_continuity"`) is implemented, passed its A/B
> validation on `sava_small_v081`, and is now the working base: it delivered the first positive
> `river_h` NSE in the E-series (+0.22 vs theta ≈ −112), best-ever q (KGE 0.9963), a finite
> past-horizon rollout, and ρ̂ = 0.33 < 1. **E16** (5-seed) confirmed it is robust (not a seed
> fluke); **E18** deployed it on the **full `sava_v081`** (8235 nodes) and proved the structural
> contraction **scales** (ρ̂ = 0.49, `backbone_rho_max` 0.845 < 1, finite rollout, KGE 0.923) where
> theta diverges at epoch 2. **E17** then attacked the headwater over-dispersion: the `h/q`/K-floor
> hypothesis was **REFUTED** (raising `mb_K_min_dt` above 0.05 is catastrophic — the backbone
> over-stores *more*, h-NSE → −10⁴, q collapses), while **`mb_residual_bound 0.5 → 1.0`** doubled
> river_h NSE (0.230 → 0.559 small Sava) with q unchanged and all stability guardrails holding;
> `mb_sigma_h_floor` was inert. **E19** (`{1.0,1.5,2.0}`) showed the cap climbs monotonically with
> no plateau, and **E20** (`{2.5,4.0,6.0,8.0}`) **found the knee: `mb_residual_bound = 6.0`**
> (river_h NSE 0.9415 → **0.9934** → 0.9925; both headwater `h peak_err` and past-horizon
> `peak_ratio` best at 6.0 then regress at 8.0; all guardrails monotone-clean). river_h NSE rose
> **0.230 → 0.9934** across the arc purely by widening the cap. **Current working base:
> `mb_residual_bound = 6.0`.** Remaining open items: (a) a single-seed full-`sava_v081` confirm of
> bound = 6.0; (b) an **asymmetric residual** (small +, large − headroom, data-set from the
> model-free backbone-demand estimator — positive demand never exceeds ~1.15, negative tail
> reaches −88) to close the node-21-class deep-recession tail no symmetric bound covers. The two
> design choices (level-pool backbone, residual placement) remain optional revisits.

**Why (the root-cause fix for the `amp≈12` blow-up).** The current
`ThetaKinematicWave` (Option A) carries the *fragile* discharge `q` as the fed-back
state with the normalisation stiffness `κ(Aᵀ−I) = −21.95` in the same loop, so the
rollout Jacobian has `ρ(J) > 1` from stiff high-flow anchors — the demonstrated
geometric amplification (`peak_ratio ≈ amp^H`). The design thread concluded the
**B/C hybrid** is the recommended target architecture: it is the only closure that
satisfies all four design constraints simultaneously, including the decisive
train-short (≤10) / roll-long (1000s) gap. Full derivation, Jacobian analysis and
side-by-side comparison in
[notes/mass_balance_formulations.md](notes/mass_balance_formulations.md) §4.2 / §6;
see also [DECISIONS.md](DECISIONS.md) and the `amp` lever in
[PROJECT.md](PROJECT.md) Known limitations.

**The construction (§4.2).** Carry `h` (≡ storage `S`) as the state; advance it
with a **Muskingum–Cunge backbone `P_MC`** (Option B) giving a *structural*
contraction `ρ(∂_h F) = C₃ < 1` (horizon-independent); add the decoder's freedom as
a **bounded residual in the source** (cannot move the spectrum); and **diagnose `q`
by the exact continuity readout** `q = (I−Aᵀ)⁻¹(I_lat − dS/dt)` (Option C) so the
fragile discharge is *never a state and never fed back*:

    S^{t+1} = P_MC·S^t + P_MC·source(z^t, r)         # contracting backbone + bounded residual
    q^{t+1} = (I−Aᵀ)⁻¹·(I_lat − dS/dt)                # exact readout, out of the loop

Both operators are static SpMVs → precompute once (`A` is static, constraint 3).

- [x] **New formulation struct** implementing the `MassBalanceFormulation`
      interface in [src/massbalance.jl](../src/massbalance.jl) (e.g.
      `MuskingumContinuityHybrid <: MassBalanceFormulation`, alongside
      `ThetaKinematicWave`/`NoMassBalance`). Must provide every interface method the
      abstract type lists: `decoder_outputs`, `extra_decoder_features` /
      `extra_decoder_dim`, `floor_state`, `apply_formulation`, `has_mass_balance`,
      `mb_h_loss_weight`, `precompute_batched`, `Flux.gpu`/`Flux.cpu`. The decoder
      now predicts a **bounded source residual** (not `Δq`), so `decoder_outputs`
      and the decoder-feature set change accordingly.
- [x] **Muskingum backbone `P_MC`.** Build the static three-coefficient operator
      from reference `(K, x)` so the coefficients are non-negative (M-matrix ⇒
      `C₃ < 1`, the contraction guarantee). Validate `C₂ ≥ 0` (no negative-
      coefficient oscillation) at build time and **abort** if violated, mirroring
      how `build_massbalance` sets up the routing operator today. Precompute as a
      sparse operator in the same class as the current `A_routing`.
- [x] **Continuity readout `(I−Aᵀ)⁻¹`.** Precompute the accumulation inverse once
      (same sparsity/precompute path as the current adjoint in
      [src/sparse_ops.jl](../src/sparse_ops.jl)); apply as one SpMV each step to
      diagnose `q` from `I_lat − dS/dt`. Keep a positivity transform (softplus) on
      `h` outside the solve. `q` is diagnostic-only → it must **not** be fed back
      into the decoder by default.
- [x] **Open design decisions (resolve before/within implementation, from §5).**
      (a) Is `q` a **pure readout** or a **defensively-regularised input feature**
      (`C+q-input`, §3.3 — small/stop-gradient weights so `∂_q F ≈ 0`)? Default to
      pure readout. (b) Does "increment beats absolute" (measured under A) still
      hold with `h` as the free state? §3.3/§6 warn **increment-`h` breaks
      constraint 4** (undamped integrator drift) — so predict the source
      conservatively via `P_MC`, not a raw `h` increment. Record the choice in
      [DECISIONS.md](DECISIONS.md).
- [x] **Config toggle (reuses the existing mechanism).** The formulation is
      already selected by the `mb_formulation` string key
      ([src/gnn.jl](../src/gnn.jl) `ModelSettings.mb_formulation`,
      `mb_formulation_kind`, dispatched via `_build_mb_formulation(::Val{…})` in
      [src/run.jl](../src/run.jl)). Add the new name to the `MB_FORMULATIONS` tuple,
      add the `Val{:muskingum_continuity}` (or chosen symbol) dispatch method, and
      keep the default `"theta_kinematic_wave"` so existing configs are unchanged.
      Update `MB_FORMULATIONS` error text + templates.
- [x] **Wire all formulation-dispatched sites.** Add methods for the new type to:
      `_loss_components` / `_mb_amplification` ([src/strategy.jl](../src/strategy.jl)),
      `_rollout_mb_diagnostics` ([src/rollout.jl](../src/rollout.jl)),
      `layer_mb_analysis` ([src/analysis.jl](../src/analysis.jl)), and the
      `mb_h_loss_weight` path. The `amplification.png`/volume-budget diagnostics
      should report the new backbone's `C₃` contraction instead of A's −21.95
      stiffness.
- [x] **Expose to the hpar search.** `model.mb_formulation` is a plain string key,
      so the box search can sweep it today via `_set!`
      ([src/hparsearch.jl](../src/hparsearch.jl)) once the new value is accepted —
      add `"model.mb_formulation"` with `["theta_kinematic_wave",
      "muskingum_continuity"]` to
      [experiments/template_hparsearch.toml](../experiments/template_hparsearch.toml)
      as the A/B example. Confirm a search cell with the new value preprocesses,
      trains and evaluates end-to-end.
- **Implemented (all items except the validation A/B).**
  `MuskingumContinuityHybrid` / `build_muskingum_continuity` in
  [src/massbalance.jl](../src/massbalance.jl), selected by
  `mb_formulation = "muskingum_continuity"` (default unchanged), residual bound
  `mb_residual_bound` (default 0.5). Deviations from the text above, all recorded in
  [DECISIONS.md](DECISIONS.md): the backbone is an implicit-Euler *linear-reservoir cascade*
  (Muskingum with `x = 0`), not the three-coefficient MC form (daily steps give Courant
  numbers ≫ 1, so `C₃ < 0` for physical `K` and the "abort on a negative coefficient" check
  would always fire; the reservoir backbone has spectrum `1/(1+dt/K) < 1` for any `K > 0`
  and `P ≥ 0`); the residual guarantee is bounded-input/bounded-state, not "cannot move the
  spectrum"; the encoder sees a zeroed `q` row (`encoder_state`) so `q` is out of the loop.
  The hybrid has no rollout/volume-budget layer record yet (`layer_mb_analysis` writes
  `metrics/mb_backbone_contraction_by_node.csv`); a volume budget for it is a follow-up.
  Tests: [test/test_mb_hybrid.jl](../test/test_mb_hybrid.jl) (44) and an end-to-end
  train/infer/analyze case in [test/test_pipeline.jl](../test/test_pipeline.jl).
- [ ] **Open design choices to revisit (not defects — the stability guarantee holds
      either way).** Two simplifications vs the §4.2 construction, worth a deliberate
      decision before/after the A/B validation:
      (a) **Level-pool backbone (Muskingum `x = 0`).** `P` is an implicit-Euler
      *linear-reservoir cascade* with a static per-node `K = μ_h/μ_q`, so it has the
      degenerate diffusive wedge: pure attenuation, no kinematic translation/sharpening.
      The `C₃ < 1` contraction is intact, but hydrograph-shape fidelity (travel time,
      peak attenuation) is the crudest MC case. Revisit if the A/B shows timing/peak
      bias that a true three-coefficient `(K, x)` operator — or a flow-dependent `K` —
      would fix. (Daily Courant ≫ 1 is why the physical three-coefficient form was
      dropped; a revisit would need a Courant-robust coefficient scheme.)
      (b) **Residual added *after* the backbone, not routed through it.** The code uses
      `h_pre = h_bb + residual_bound·tanh(Δ)`, whereas §4.2 wrote the residual inside
      the source, `S^{t+1} = P_MC·(S^t + source)`. Bounded-additive on a contraction is
      still BIBO-stable (why the guarantee survives), but the residual is not smoothed/
      routed by `P` and acts one step more directly on `h`. Decide whether to route it
      through `P` for a smoother, physically-sourced correction. Record the resolution
      of both in [DECISIONS.md](DECISIONS.md).
- [x] **Validation (win conditions) — DONE (E15, 2026-10-25;
      `sava_small_v081_e15_newfeatures_ab`).** The A/B vs `ThetaKinematicWave` on
      `sava_small_v081` confirmed every win condition and resolved the `river_h`
      binding failure (first positive `river_h` NSE in the series, spatial-median
      **+0.22** vs theta ≈ −112). (i) `frac_gt2 → 0` (geometric over-shoot GONE) and
      fixed-horizon RMSE FINITE (0.44) where every theta cell is NaN; (ii) stable past
      the training horizon with `rollout_contraction` ρ̂ = 0.33 < 1, backbone ρ median
      0.048 / max 0.56 < 1 — the structural contraction claim holds empirically; (iii)
      mass conservation near-exact (`volume_pbias` 16 % vs theta 255–400 %,
      `mb_residual_rms` 0.017 vs 1.1–1.26); (iv) `q` out of the loop — it is the exact
      continuity readout, physically ≥0, pooled KGE 0.9963 (best in series). Adopted as
      the new working base (see [EXPERIMENTS.md](EXPERIMENTS.md) E15 + PROPOSED banner).
      **One remaining weak spot:** smallest-catchment headwater `node48` h still
      over-disperses (hNSE −69, std ratio 8.85, 9× better than theta's 77× explosion) —
      the headwater-depth attack is the next frontier. **E16/E18 (2026-10-26) confirmed the
      hybrid robust (5-seed) and stable at the full `sava_v081` domain (8235 nodes, ρ̂ = 0.49,
      `backbone_rho_max` 0.845 < 1, KGE 0.923), and pinned the headwater mechanism: the
      per-cell h-error is governed by the `h/q` ratio (= backbone storage timescale
      `K = μ_h/μ_q`), NOT q or h alone — cells with `q ≫ h` (small `K`: shallow, flashy, steep)
      are over-dispersed (h std ratio > 1), while deep high-`h/q` channels are accurate. On the
      full domain the vast low-`K` headwater population drags the spatial-median `river_h` NSE
      to −1.99 even though large-outlet h is positive (+0.17…+0.25). So E17 should target
      low-`h/q`/short-`K` cells specifically — raise the per-node `K`-clamp floor and/or give
      the decoder more `mb_residual_bound` depth-residual headroom there.** **E17 (2026-10-28,
      12-cell box) RESOLVED it — and the K-floor half of the hypothesis was REFUTED:** raising
      `mb_K_min_dt` above 0.05 is catastrophic (h-NSE −670 at K=0.5, −13805 at K=2.0; q KGE
      collapses 0.996 → 0.835; residual pinned fully at the −cap; `volume_pbias` → 2487 %) —
      a larger K *lengthens* retention so the backbone over-stores **more**, not less. The win
      is the **residual bound**: at K=0.05, `mb_residual_bound 0.5 → 1.0` lifts river_h
      spatial-median NSE **0.230 → 0.559** (2.4×), cuts residual cap saturation 0.374 → 0.256,
      halves `volume_pbias` 337 → 204 %, q unchanged (KGE 0.9971). `mb_sigma_h_floor` was inert
      (< 0.015). **New working base: `mb_residual_bound = 1.0`; keep `mb_K_min_dt = 0.05`.**
      The full `sava_v081`
      deployment is now DONE (E18); the open design choices (a)/(b) above remain optional.
- Touch: `src/massbalance.jl` (new struct + interface), `src/sparse_ops.jl` /
  precompute (both static operators), `src/run.jl` (`_build_mb_formulation` Val
  dispatch), `src/gnn.jl` (`MB_FORMULATIONS`, decoder out-dim), `src/strategy.jl` +
  `src/rollout.jl` + `src/analysis.jl` (dispatched diagnostics), config templates +
  `scripts`/`experiments`; tests in `test/test_gnn.jl` (interface + conservation +
  contraction) and `test/test_training.jl` (a short hybrid run).
- **Note:** A and C are mutually-exclusive closures; the hybrid is additive (B
  backbone + C readout) and does **not** share state with `ThetaKinematicWave`, so
  it lands as a *parallel* formulation behind the toggle — no change to the legacy
  path, so existing checkpoints and A/B comparisons stay valid.

## 3i. Expose the reservoir `K`-clamp bounds (`K_min_dt` / `K_max_dt`) in the config

**Why.** The backbone residence time is `K = μ_h/μ_q` per node, clamped to
`[MCH_K_MIN_DT, MCH_K_MAX_DT]·dt` in
[src/massbalance.jl](../src/massbalance.jl) (`build_muskingum_continuity`), where both
bounds are currently hard-coded `const`s (`MCH_K_MIN_DT = 0.05f0`,
`MCH_K_MAX_DT = 100f0`). E16/E18 pinned the headwater over-dispersion to the **small-`K`
(flashy, `q ≫ h`) population**: at the floor `K = 0.05·dt` the backbone contraction is
`1/(1+20) ≈ 0.048`, so it drains almost instantly and **cannot hold a peak `h`**, leaving
the bounded residual to do all the work (and saturate). Raising the floor is the most
targeted lever for exactly those cells, but it is not sweepable while the bound is a
`const` — so it can't be A/B-tested or autotuned. Exposing both bounds makes the
`K_min_dt × residual_bound` 2×2 (see §3j / the peak-`h` discussion) a plain box search.

- [x] Add `mb_K_min_dt` / `mb_K_max_dt` to `ModelSettings`
      ([src/gnn.jl](../src/gnn.jl)), parsed from `[model]`, defaulting to the current
      `0.05` / `100` so existing configs and checkpoints are byte-unchanged. Validate
      `0 < K_min_dt < K_max_dt` at load (`ArgumentError` otherwise), mirroring the
      existing `mb_residual_bound` validation.
- [x] Thread both into `build_muskingum_continuity(...; K_min_dt, K_max_dt)` and replace
      the `MCH_K_MIN_DT`/`MCH_K_MAX_DT` references in the `clamp!` + the `n_clipped`
      count; keep the two `const`s only as the default values. Log the active bounds in
      the existing `@info` line (median `K/dt`, contraction, fallback/clamp counts).
- [x] Serialize the two fields in `save_model_settings` and round-trip them in
      `load_model_settings` (default a missing key to the `const`, so pre-E19 checkpoints
      load unchanged).
- [x] Make them hpar-searchable: add `model.mb_K_min_dt` (and optionally `mb_K_max_dt`)
      to [experiments/template_hparsearch.toml](../experiments/template_hparsearch.toml)
      as a commented example; confirm a search cell sets them via `_set!`
      ([src/hparsearch.jl](../src/hparsearch.jl)).
- [x] Tests: `test/test_mb_hybrid.jl` — a custom `(K_min_dt, K_max_dt)` changes the
      per-node `contraction`/`K` as expected, the clamp count is correct, the
      invalid-bounds error fires, and the settings round-trip. Docs: docstring +
      [PROJECT.md](PROJECT.md) config table.
- Touch: `src/gnn.jl` (`ModelSettings` + parse/serialize), `src/massbalance.jl`
      (factory signature + clamp), `src/run.jl` (pass-through if the builder is called
      there), `experiments/template*.toml`, `test/test_mb_hybrid.jl`, `docs/PROJECT.md`.
      No change to the legacy θ path.

## 3j. Track how often the bounded source residual saturates (both caps)

**Why.** The hybrid's only freedom above the contracting backbone is the bounded residual
`h_pre = h_bb + residual_bound·tanh(Δ)` ([src/massbalance.jl](../src/massbalance.jl), the
`MuskingumContinuityHybrid` forward). When `|tanh(Δ)| → 1` the residual is **pinned at the
cap** and the decoder has no further authority — a peak the backbone washed out is then
*representationally unreachable* regardless of the loss. This is the single diagnostic that
decides the §3i-vs-loss question: if the failing small-`K` headwater cells are
**floor-pinned on `K` but NOT saturated on the residual**, raise the `K` floor (§3i); if
they are **saturated**, the binding ceiling is `mb_residual_bound` / peak emphasis instead.
Right now nothing records the saturation rate, so we can't tell which wall is binding. Track
it **separately at the positive (+1) and negative (−1) ends** — asymmetry is informative
(peaks need the +cap to build up; recessions/over-dispersion may ride the −cap).

- [x] In the post-hoc diagnostics path for the hybrid (`layer_mb_analysis` /
      `_rollout_mb_diagnostics`, dispatched on `MuskingumContinuityHybrid`), compute per
      step/per node `t = tanh(Δ)` and the two saturation fractions
      `frac_resid_cap_pos = mean(t > +τ)` and `frac_resid_cap_neg = mean(t < −τ)` for a
      near-cap threshold `τ` (e.g. 0.99), plus the mean/max `|t|`. Keep it
      `Flux.ignore_derivatives` / forward-only (diagnostic, must not touch the gradient).
- [x] Emit to `metrics.toml` under a `[mass_balance_residual]` (or a new
      `[residual_saturation]`) table: `frac_cap_pos`, `frac_cap_neg`, `abs_mean`,
      `abs_max` — pooled and, if cheap, a per-node CSV
      (`metrics/residual_saturation_by_node.csv`) so the small-`K` headwater subset can be
      cross-tabulated against `mb_backbone_contraction_by_node.csv` (the K-pinned cells).
- [x] Surface the pooled pair in the hpar-search results CSV
      ([src/hparsearch.jl](../src/hparsearch.jl) `_hps_result_row`) so a `K_min_dt ×
      residual_bound` sweep shows, per cell, whether raising the floor *reduced*
      saturation (the mechanism check), not just whether the metric moved.
- [x] Tests: `test/test_mb_hybrid.jl` — a forced near-±1 `Δ` yields the expected
      `frac_cap_pos`/`frac_cap_neg`; an interior `Δ` yields ~0; the diagnostic is
      gradient-free (no effect on a training step). Docs: docstring + a line in
      [PROJECT.md](PROJECT.md) / the metrics reference.
- Touch: `src/analysis.jl` and/or `src/rollout.jl` (hybrid-dispatched diagnostic),
      `src/run.jl` (`metrics.toml` writer), `src/hparsearch.jl` (results row),
      `test/test_mb_hybrid.jl`, `docs/PROJECT.md`. No model-source (forward-path) change —
      this reads `Δ`, it does not alter the dynamics.

## 3k. Asymmetric bounded residual (`residual_bound_pos` / `residual_bound_neg`)

**Why.** E17→E20 closed the *symmetric* residual lever (small-domain knee
`mb_residual_bound = 6`, full-domain ≈ 8), but the correction the residual must apply is
strongly **one-sided**, so a symmetric cap is the wrong shape. A model-free estimator — the
teacher-forced one-step backbone demand `demand[t+1] = h_true_norm[t+1] −
backbone_step(h_true[t], I[t+1])`, which needs **no trained model** because the backbone
(`P`) has no learned parameters — quantifies it on the val split:

  | demand side              | sava_small p99 | sava_v081 full p99 | max (full) |
  |--------------------------|----------------|--------------------|------------|
  | positive (add `h`)       | **0.49**       | **1.18**           | 8.3        |
  | negative (subtract `h`)  | −14.9          | −28.7              | −581       |

56 % of corrections are negative and the **positive tail never exceeds ~1.2**, while the
negative recession tail runs to −29 (full p99). The contracting backbone systematically
*over-stores* during/after sharp peaks at small-`K` headwater cells, so the residual's real
job is almost entirely to pull `h` **down**. A symmetric `ρ_max` big enough to cover the
negative tail (≈ 8–15) hands the decoder ~8–15 of **unused positive headroom** it can use to
inject spurious `h`, while *still* under-covering the deepest recessions (node-21-class cells
have demand p99 ≈ 35 on small-domain — beyond any sane symmetric bound). The estimator is
validated against the trained model it never saw: per-node p99 demand ↔ actual
`frac_cap_neg` r = 0.70; deep-negative demand ↔ actual peak `h`-bias r = 0.84. (Analysis +
numbers: [EXPERIMENTS.md](EXPERIMENTS.md) E20 entry; `scripts/` one-off not yet committed —
see the recipe in the implementation items.)

**Design.** Replace the single symmetric cap `h_pre = h_bb + ρ_max·tanh(Δ)` with an
asymmetric map that has a small positive and a large negative bound. Two interchangeable
parameterizations (decide in DECISIONS.md):
  - **(A) scaled-sigmoid (recommended):** `h_pre = h_bb + [ρ⁺·σ(Δ) − ρ⁻·(1−σ(Δ))]` where
    `σ` is the logistic — output ranges smoothly in `(−ρ⁻, +ρ⁺)`, monotone in `Δ`, reduces
    to the current `ρ_max·tanh` when `ρ⁺ = ρ⁻ = ρ_max` (so the symmetric base is the exact
    special case — keeps E15–E20 reproducible). `dΔ`-gradient is well-conditioned.
  - **(B) two-sided tanh:** `ρ⁺·relu(tanh Δ) − ρ⁻·relu(−tanh Δ)` — same range, but the
    gradient kinks at `Δ = 0`; (A) is preferred.
Both keep the **BIBO-stability guarantee** (bounded additive residual on a contraction),
so the structural-contraction claim is untouched — the bound just becomes two numbers.

**Implementation items.**
- [ ] **Config + settings.** Add `mb_residual_bound_pos` / `mb_residual_bound_neg` to
      `ModelSettings` ([src/gnn.jl](../src/gnn.jl)), parsed from `[model]`. **Back-compat:**
      if only the legacy `mb_residual_bound` is present, set both to it (symmetric — exact
      current behaviour); if the new keys are present they win. Validate `ρ⁺ > 0`, `ρ⁻ > 0`
      at load (mirror the existing `mb_residual_bound` validation). Serialize/round-trip in
      `save_model_settings`/`load_model_settings` (default a missing key to the symmetric
      `mb_residual_bound`, so **every pre-3k checkpoint loads byte-unchanged**).
- [ ] **Layer.** Store `residual_bound_pos` / `residual_bound_neg` on
      `MuskingumContinuityHybrid` ([src/massbalance.jl](../src/massbalance.jl)); replace the
      `l.residual_bound .* tanh.(Δ)` line in the forward with the chosen asymmetric map.
      Keep a single `residual_bound` field too (or derive it) so the existing
      `residual_saturation` diagnostic and any symmetric configs keep working; when
      asymmetric, the saturation diagnostic must know **which** bound each side is near
      (τ-threshold on the pre-scaled activation, not on `h_pre`). Update
      `build_muskingum_continuity(...)` to thread both bounds.
- [ ] **Saturation diagnostic (extend §3j).** The current `residual_saturation` counts
      `tanh(Δ) > ±τ`. Under the asymmetric map the positive and negative ranges differ, so
      report `frac_cap_pos`/`frac_cap_neg` against their **own** bounds and keep
      `abs_max`/`abs_mean` in the normalized-h units of the *applied* residual (so
      `metrics.toml` saturation is comparable across symmetric and asymmetric runs).
- [ ] **Data-driven bound estimator (new script).** Add
      `scripts/estimate_residual_bound.jl <run_dir_or_config>` that loads a prep
      (`load_prep`) + the layer's backbone (`load_model`, read `P`/per-node stats off
      `model.mass_balance`), computes the teacher-forced one-step demand over the val split
      (`h_true_norm[t+1] − backbone_step(h_true[t], I[t+1])`), and prints the signed demand
      quantiles + suggested `(ρ⁺, ρ⁻)` at p95/p99 each side. This is **model-free** (backbone
      has no learned params) so it runs on a prep alone — no training. Reuse the validated
      recipe from the E20 analysis (per-node demand ↔ `frac_cap_neg` r = 0.70). Emit a small
      `residual_demand_quantiles.toml` next to the run for the record.
- [ ] **Decoder out-dim unchanged.** The decoder still emits one `Δ` per node; only the
      output map changes — confirm `extra_decoder_dim(::MuskingumContinuityHybrid) = 0`
      still holds and no encoder/decoder shape changes.
- [ ] **Tests** (`test/test_mb_hybrid.jl`): (i) `ρ⁺ = ρ⁻` reproduces the symmetric
      `tanh` output bit-for-bit (back-compat); (ii) the asymmetric map's range is
      `(−ρ⁻, +ρ⁺)` and monotone in `Δ`; (iii) settings round-trip incl. the legacy→symmetric
      default; (iv) BIBO/contraction check still passes (state stays bounded for extreme `Δ`);
      (v) the estimator script returns sensible quantiles on a tiny fixture.
- [ ] **Docs.** DECISIONS.md: record the chosen parameterization (A vs B) and the
      back-compat default. PROJECT.md config table: the two new keys. Reference the E20
      estimator analysis.
- Touch: `src/gnn.jl` (`ModelSettings` parse/serialize/validate), `src/massbalance.jl`
      (struct field + forward map + factory + saturation diagnostic), `src/analysis.jl`
      (saturation reporting), `scripts/estimate_residual_bound.jl` (new),
      `experiments/template*.toml` (commented example), `test/test_mb_hybrid.jl`,
      `docs/DECISIONS.md`, `docs/PROJECT.md`. **No legacy-θ path change; the symmetric hybrid
      is the exact `ρ⁺ = ρ⁻` special case, so E15–E21 stay reproducible.**
- **Follow-up experiment (eval agent, after the layer lands).** A/B the asymmetric cap
      (e.g. `ρ⁺ ≈ 1.5`, `ρ⁻ ≈ 12–15` from the full-domain estimator) vs the adopted symmetric
      bound on `sava_small_v081` first (cheap), targeting the node-21-class deep-recession tail
      (track per-node `frac_cap_neg` + peak `h`-bias at nodes 21/213/222/250/289), then promote
      to full domain if it clears the tail without q/stability regression.

---


# Input feature normalization — selectable nonlinear scaling

**Why.** Physical river features span many orders of magnitude and are
heavy-tailed (discharge, upstream area, inwater), so a plain per-variable z-score
leaves the high-flow tail dominating the feature scale and compresses the dynamic
range the encoder sees at low/median flow. Static river geometry already gets a
`log1p` pre-standardization (`STATIC_TRANSFORMS`: `river_length/slope/width/depth`
via `_log1p_nonnegative!`) and `wflow_uparea` gets `_log_upstream_area_feature`,
but the **time-varying physical inputs** (`river_q`, `river_h`, `river_inwater`)
currently go straight to z-score (per-node for the `PER_NODE_NORM_VARS` set) with
no nonlinear squashing. Goal: let each physical feature pick a nonlinear transform
(e.g. `log1p`, signed-log, `asinh`) applied **before** z-score, selectable from
config and sweepable in the hpar search.

**Current state (grounding, [src/preprocess.jl](../src/preprocess.jl)).**
Normalization is hardcoded in two places: `STATIC_TRANSFORMS` (per-node static
transform before `standardize!`) and the time-series path, where
`PER_NODE_NORM_VARS` get `standardize_per_node!` and everything else gets plain
`standardize!`. `VAR_SCALERS` additionally applies the area/storage postscale and
records the per-node inverse multiplier in `postscale`. De-normalization
(`evaluate_trajectory` in [src/rollout.jl](../src/rollout.jl), the MB-residual path
in [src/analysis.jl](../src/analysis.jl)) undoes **z-score then `postscale`** — it
knows nothing about a nonlinear transform yet.

- [x] **Normalization-scheme abstraction.** Replace the hardcoded transform Dicts
      with a small selectable scheme per variable: at minimum `:zscore` (today's
      behaviour, the default), `:log1p_zscore`, `:signed_log_zscore`,
      `:asinh_zscore`. Each scheme is a `(forward, inverse)` pair so it is exactly
      invertible; z-score stays the outer affine step. Keep the per-node vs global
      z-score choice (`PER_NODE_NORM_VARS`) orthogonal to the nonlinear transform.
- [x] **Wire the inverse into every de-normalization path.** *(Resolved by design: encoder-only, no inverse path needed; see the Implemented note.)* The transform id must
      be persisted in `norm_stats` (→ `norm_stats.toml`) so `evaluate_trajectory`
      and the analysis/MB-residual code invert `nonlinear ∘ zscore ∘ postscale`
      symmetrically. Audit all readers of `norm_stats`/`postscale` (rollout.jl,
      analysis.jl, rollout fixed-horizon eval) — a missing inverse silently
      corrupts physical-unit output.
- [x] **Mass-balance correctness gate (critical).** The `ThetaKinematicWave` layer
      and the loss evaluate physics in **physical units** and the per-node z-score
      is deliberately kept **affine** to preserve routing additivity (see the
      `PER_NODE_NORM_VARS` comment in preprocess.jl and
      [src/massbalance.jl](../src/massbalance.jl)). A nonlinear transform on the
      **state** variables (`river_q`/`river_h`) would break that additivity, so
      scope the nonlinear option to **encoder input features** (forcing +
      static + the state *as fed to the encoder*) while the decoder/MB/loss keep
      operating on physical (affine-recoverable) `q`/`h`. Decide and document
      whether `river_inwater` (a forcing, not a looped state) may use a nonlinear
      transform freely. Add a test that the MB physical budget is unchanged when
      only input-feature normalization changes.
- [x] **Config switch (per variable).** Expose the scheme in the run config
      (data/model settings TOML), e.g. a `[normalization]` table mapping variable
      name → scheme, defaulting every variable to `:zscore` so existing configs are
      unchanged. Plumb through `DataSettings`/`ModelSettings`
      ([src/run.jl](../src/run.jl), [src/gnn.jl](../src/gnn.jl)) into
      `build_wflow_graph`'s kwargs (mirror how `sigma_floor_*` /
      `include_log_upstream_area` already flow via `preprocess_run`,
      [src/pipeline.jl](../src/pipeline.jl#L198)). Persist the choice so inference
      reuses it.
- [x] **Expose to the hpar search.** The box search already applies arbitrary
      dot-path overrides via `_set!` ([src/hparsearch.jl](../src/hparsearch.jl)), so
      a key like `"normalization.river_inwater"` is sweepable **once it exists in
      the parsed config**. Add the key(s) to the search-space and confirm `_set!`
      reaches the nested table (it indexes existing sub-dicts — pre-create the
      `[normalization]` table or teach `_set!` to create missing intermediate
      nodes). Add an example to
      [experiments/template_hparsearch.toml](../experiments/template_hparsearch.toml).
- **Implemented (all items except the validation A/B).** The nonlinear scaling is an
  **encoder-input-only** transform applied *inside the model*, not in the data
  pipeline, so the stored (affine) state/forcing, `norm_stats` `(mean, std)`,
  `postscale`, the mass-balance layer, the loss, `evaluate_trajectory` and the
  analysis code are untouched and no inverse is needed in any de-normalization path
  (the "wire the inverse" item is satisfied by construction; the MB budget is
  bit-unchanged, tested). Schemes (`NORMALIZATION_SCHEMES`): `:zscore` (default),
  `:log1p_zscore`, `:signed_log_zscore`, `:asinh_zscore`; `nonlinear_forward`
  / `nonlinear_inverse` are an exact pair (inverse used for tests). The scale `s`
  is fitted automatically (median non-zero `|x|` of the training window, per node for
  `PER_NODE_NORM_VARS`) because area-normalised `river_inwater` is ~1e-8, where a
  plain `log1p`/`asinh` is the identity; `f(x/s)` is re-standardised with
  training-window `nl_mean`/`nl_std`. `build_wflow_graph(...; normalization)`
  stores `scheme, scale, nl_mean, nl_std` in the stats of non-zscore variables only
  (also written to `norm_stats.toml`). The model prepends a non-trainable
  `EncoderInputTransform` to the encoder only when a scheme is set (default model and
  old checkpoints unchanged). Config: `[model.normalization]` (`variable = scheme`),
  validated, persisted in `model_settings.toml`; hpar key
  `model.normalization.river_inwater` works (`_set!` now creates missing tables).
  Scope: time-varying state/forcing variables; static variables keep
  `STATIC_TRANSFORMS`. Tests: [test/test_normalization.jl](../test/test_normalization.jl).
- [ ] **Validation A/B (open).** Run 
iver_inwater :zscore vs :log1p_zscore /
      :asinh_zscore on sava_small_v081 (config key above) and compare peak/low-flow
      skill.
- Touch: `src/preprocess.jl` (scheme abstraction, forward+inverse,
  `build_wflow_graph` kwargs), `src/rollout.jl` + `src/analysis.jl` (inverse in
  de-normalization), `src/run.jl` / `src/gnn.jl` (settings fields),
  `src/pipeline.jl` (`preprocess_run` plumbing), `src/hparsearch.jl` (`_set!`
  nested-create if needed), config templates + `norm_stats.toml` schema; tests in
  `test/test_preprocess.jl` (round-trip invertibility) + `test/test_gnn.jl` (MB
  budget unchanged).

---

# Diagnostics & plotting

## 3e. Subcatchment error attribution (post-hoc; which subcatchments inject error)

**Why (see [DECISIONS.md](DECISIONS.md) → PROPOSED 19-10-2026 and
[notes/subcatchment_error_attribution.md](notes/subcatchment_error_attribution.md)).**
Tests the hypothesis that *some subcatchments contribute disproportionately to
downstream error* and that this correlates with WFLOW subcatchment attributes.
Raw per-outlet NSE conflates **locally injected** error with **advected** error
(discharge accumulates), so the key quantity is the **incremental** error each
subcatchment adds. Post-hoc like [src/analysis.jl](../src/analysis.jl)'s
`spatial_eval_run` (thin CLI [scripts/spatial_eval.jl](../scripts/spatial_eval.jl))
— no retraining, primary method needs no forward pass. Add a `subcatch_error_attribution`
analysis function in [src/analysis.jl](../src/analysis.jl) with a thin CLI,
reusing the now-promoted `resolve_staticmaps` / `load_regrid_nc` plus
`ldd_to_graph`, `river_q_performance_metrics`.

- [x] **Subcatchment definition + size filter.** *(done: both routes behind one outlet-set interface; `--gauges VAR` = A, default = B; `--min-area` sets the retained threshold, default 100 km2. `sava_small_v081` has one gauge so only B applies there.)* Route (A, preferred): use
      WFLOW-native `wflow_subcatch` (or a gauge-set variant) with outlets from
      `wflow_gauges` / `idx_out`. Route (B, fallback): delineate incremental
      catchments from the LDD tree, splitting at confluences where both branches
      exceed an upstream-area threshold. Keep only subcatchments whose incremental
      `wflow_uparea` (or median outlet flow) exceeds a **configurable threshold**
      ("sufficiently large" — also dodges the dry-headwater floor regime where NSE
      is degenerate).
- [x] **Subcatchment tree from LDD.** *(done: cells are labelled by their first downstream outlet, so the partition is a tessellation by construction; `tree.check` verifies it and the area vs `wflow_uparea`, and the run aborts if it fails. Cells with no outlet downstream stay `unassigned`.)* Build which subcatchment drains into which
      (immediate upstream sub-outlets per outlet) via `ldd_to_graph`. **Verify the
      partition is a proper tessellation** (every cell in exactly one subcatchment;
      all non-local inflow passes through tracked sub-outlets) — the incremental
      form below depends on it.
- [x] **Per-outlet skill (baseline).** *(done for `river_q` only; `h` is not covered.)* Extract pred/true `q` (and `h`) at each
      retained outlet; compute NSE / KGE(+r,α,β) / PBIAS / peak_ratio / RMSE via
      `river_q_performance_metrics`. This is total (local+advected) error, not yet
      an attribution.
- [x] **Incremental (contributed) error — the crux.** *(done, same-time difference with no routing-lag correction.)* For subcatchment `S` with
      outlet `o` and immediate upstream sub-outlets `{u_i}`,
      `e_local(S,t) = [Q_pred(o)−Q_true(o)] − Σ_i [Q_pred(u_i)−Q_true(u_i)]`.
      Report `rms(e_local)`, signed `mean(e_local)`, and a **specific injection**
      (`rms(e_local)` ÷ incremental Σ inwater or incremental area) so sizes are
      comparable. Also report the **advected-vs-local split** (`rms(Σ upstream
      error)` vs `rms(e_local)`) per outlet.
- [ ] **(Optional Tier-2 counterfactual — needs re-inference, still no
      retraining.)** Re-run the trained model with *true* upstream inflow
      substituted at `S`'s boundary; measure outlet error to isolate local skill
      exactly. Inference-time intervention on fixed weights.
- [x] **Attribute aggregation (per subcatchment).** *(done via the `SUBCATCH_ATTRIBUTES` table; variables absent from `staticmaps.nc` are skipped.)* Outlet-cell value
      (`wflow_uparea`, `wflow_streamorder`, `RiverSlope`); incremental mean/median
      (`KsatVer`, `SoilThickness`, `M`, `f`, `PathFrac`, `WaterFrac`, `Slope`,
      `N_River`, `RiverSlope`); presence (reservoir `ResTrapEff>0`, glacier
      `wflow_glacierfrac>0`); nonlinearity (fraction of time `Q > qbankfull`).
- [x] **Attribute ranking.** *(code done: permutation p, Fisher-z CI, Bonferroni, `low_power` flag, near-constant attributes skipped. **The `sava_v081` run is still open**: the only local full-Sava runs, `experiments/sava_full_v081` and `experiments/test_sava_v081`, have diverged predictions (|Q| ~ 1e38 from step 7), so rerun on a healthy full run, e.g. from the HPC.)* Spearman rank-correlate each attribute vs the
      local-error metric across subcatchments; scatter per attribute with ρ; rank
      by |ρ|. Report ρ CI/p; flag low power + multiple-comparison on small basins —
      run on **`sava_v081`** (many subcatchments) for a real test, not just
      `sava_small`.
- [x] **Outputs (mirror `spatial_eval.jl`).** `metrics/<split>_subcatch_error_attribution.csv`
      (row per subcatchment: id, outlet node, incremental area, n_cells, outlet
      skill, `e_local` stats, specific injection, advected RMS, aggregated
      attributes); plots: subcatchment map coloured by local injection,
      advected-vs-local stacked bars along the main stem, attribute scatter panel.
- **Note:** partly unblocks §2b (`wflow_gauges*`/`wflow_subcatch*` is a ready-made
  gauge/subcatchment definition for per-gauge reporting).
- Touch: new `subcatch_error_attribution` in `src/analysis.jl` + a thin
  `scripts/subcatch_error_attribution.jl` CLI (`resolve_staticmaps`/`load_regrid_nc`
  are already in `src/`); no source-model change for the primary method.

## 3f. Outlet timeseries at the attribution outlets (in the analyze stage)

**Why.** The longitudinal `downstream_timeseries.png` nodes come from
`_upstream_percentile_nodes` (an upstream-area percentile ladder in
[src/plot.jl](../src/plot.jl)), which is chosen on a *different* criterion than the
subcatchment error-attribution outlets (confluence/gauge-defined in
[src/attribution.jl](../src/attribution.jl)). Only the single most-downstream node
(largest upstream area = attribution tree root) is guaranteed to coincide; the rest
differ in count and location. Plotting pred-vs-true discharge at **exactly** the
attribution outlets (plus the whole-basin outlet) lets the timeseries be read
cell-for-cell against the attribution eval.

- [x] **Explicit-node plotting.** Give `plot_downstream_timeseries` a `nodes`
      kwarg (graph-node indices) that bypasses `_upstream_percentile_nodes` and
      plots the given nodes in order. `upstream_area` then only labels. Existing
      callers (percentile ladder) keep the current default when `nodes === nothing`.
- [x] **Cell→node mapping.** Attribution stores outlets as **linear (column-major)
      cell indices** (`(col-1)*nrows+row`), the plotter works in **graph nodes**.
      Add a small inverse LUT (e.g. near `gather_nodes` in
      [src/postprocess.jl](../src/postprocess.jl) or in `src/analysis.jl`):
      `nodes_for_cells(grid, cells)` dropping cells with no active node.
- [x] **Cheap outlet derivation.** Add a `rank = false` kwarg to
      `subcatch_error_attribution` so the tree/outlets/decomposition are returned
      without the (5000-shuffle) permutation ranking — the analyze stage only needs
      the outlet set, not the attribute ranking.
- [x] **Wire into `analyze_run` by default.** Derive the retained attribution
      outlets + the largest-area basin root (`parent_id == 0`, listed first,
      de-duplicated), map to nodes, and write `<split>_outlet_timeseries*.png`/`.csv`.
      Make it **best-effort**: wrap in try/catch and skip with a notice when
      `river_q` is absent, `wflow_uparea` is missing (network route), or the rollout
      diverged — the analyze stage must not crash on it. Document the new output in
      the `analyze_run` docstring and [PROJECT.md](PROJECT.md) Evaluation Metrics.
- [x] **Open choices for the engineer.** (a) Expose `gauge_var`/`min_area_km2` from
      run config so the analyze-stage outlets can use Route A / a non-default size
      filter (default otherwise: network route, 100 km²). (b) Optionally cap to the
      main-stem outlets (`mainstem(tree)`) when the retained set is large (16 on
      `sava_small_v081`) to limit the number of figures. (c) Also emit for the
      optional date-range split.
- Touch: `src/plot.jl` (`nodes` kwarg), `src/attribution.jl` (`rank` kwarg),
  `src/analysis.jl` (`nodes_for_cells` + outlet-timeseries call in `analyze_run`);
  docstring + `docs/PROJECT.md`. No model-source change.
- **Implemented.** (a) done as `analyze_run` kwargs `outlet_gauge_var` / `outlet_min_area_km2` (default network route, 100 km^2), not yet in the run config / TOML; (b) not done (all retained outlets are plotted, whole-basin outlet first); (c) done (`_daterange` suffix). `nodes_for_cells` lives in `src/postprocess.jl`; outlet selection is `attribution_outlet_cells`; the diverged-rollout check is `rollout_diverged`. The whole-basin node (largest upstream area) is prepended to the attribution outlets, and files are un-prefixed like the other analyze-stage outputs (`outlet_timeseries*.png`).

## 3f-bis. Refocus `downstream_timeseries` on headwater / far-upstream nodes only

**Why.** With §3f the subcatchment-attribution outlet timeseries
(`outlet_timeseries*.png`) now cover the large, downstream, confluence/gauge outlets.
The longitudinal `downstream_timeseries*.png` currently plots an **upstream-area
percentile ladder** (`_upstream_percentile_nodes`, [src/plot.jl](../src/plot.jl)) from
the most-downstream node up — so its downstream/mid nodes are **redundant** with the
attribution outlets (only the single largest-area node is guaranteed to coincide).
Keep the ladder, but **repurpose it to the one regime attribution does not cover**: the
headwater / far-upstream nodes (small catchments, below the `outlet_min_area_km2`
filter — exactly the dry/floored regime where behaviour is often worst).

- [x] **Select only the upstream tail.** Replace/augment `_upstream_percentile_nodes`
      so the ladder draws from the **low** end of the upstream-area distribution
      (headwaters) rather than spanning 0→100th percentile. Options: take the `k`
      smallest-area active nodes, or sample percentiles within the lowest band (e.g.
      ≤ 25th), optionally excluding nodes already emitted as attribution outlets so the
      two figures are disjoint. Keep `k` = `upstream_points`.
- [x] **Drop the guaranteed most-downstream node** from this plot (it is the
      whole-basin attribution outlet, already plotted by §3f) — or keep exactly one as
      an anchor if a single downstream reference line is still wanted; decide and
      document.
- [x] **Keep it always-on / robust.** The ladder needs only `upstream_area`, so it
      still works for non-river domains and when the attribution timeseries is skipped
      (missing `wflow_uparea`/subcatch, diverged rollout). This makes it the headwater
      complement to the (best-effort) attribution outlets, not a competitor.
- [x] **Docs.** Update the `plot_downstream_timeseries` docstring (the
      `upstream_points` semantics change from "percentile ladder over all nodes" to
      "headwater/far-upstream nodes") and [PROJECT.md](PROJECT.md) Evaluation Metrics to
      state the split of responsibility (attribution outlets = downstream/large;
      downstream_timeseries = headwater/upstream).
- Touch: `src/plot.jl` (`_upstream_percentile_nodes` → headwater selection, docstring),
  `src/analysis.jl` (optionally pass the attribution outlet nodes to exclude);
  `docs/PROJECT.md`. No model-source change.

## 3g. Subcatchment error-attribution plots are not produced by the pipeline / hpar search

**Symptom.** A hyperparameter search produces **no** subcatchment error-attribution
figures for its cells. Only the `outlet_timeseries*.png`/`.csv` (3f) appear in each
cell's `plots/`/`metrics/`; the actual attribution products — `<split>_subcatch_error_map.png`,
`<split>_subcatch_mainstem.png`, `<split>_subcatch_attributes.png` and
`<split>_subcatch_error_attribution.csv` / `<split>_subcatch_attribute_ranking.csv` —
are missing.

**Root cause.** The analyze stage ([`analyze_run`](../src/analysis.jl)) only calls
`subcatch_error_attribution(...; rank = false)` **internally**, to pick the outlet
*cells* for the 3f outlet timeseries. The attribution maps/ranking themselves are
written only by the standalone `subcatch_error_attribution_run(run_dir)` /
[scripts/subcatch_error_attribution.jl](../scripts/subcatch_error_attribution.jl),
which must be invoked **per run directory** post-hoc. The 4-stage pipeline
(`preprocess → train → infer → analyze`) — and therefore `hpar_search`, which runs
`run_wflow_gnn` per cell — never invokes it, so a search of N cells yields N run dirs
with no attribution plots. (A single run has the same gap; it only *looks* generated
if the user ran the CLI afterwards.)

- [x] **Pick the fix.** Either (a) call `subcatch_error_attribution_run`-equivalent
      plotting from inside `analyze_run` (reuse the already-computed `res` from the
      3f outlet-cell step so the 5000-shuffle ranking is the only extra cost; gate the
      ranking behind a flag since it is expensive and degenerate on small basins),
      **best-effort** (try/catch + `@info` skip, mirroring `_analyze_outlet_timeseries`),
      so every pipeline/hpar run emits the plots; or (b) add a post-search hook in
      `hpar_search` that runs `subcatch_error_attribution_run` over each cell's
      `run_dir` after training. Prefer (a): one attribution pass, consistent with how
      the outlet timeseries are already wired, and it also covers single runs.
- [x] **Avoid double work / divergence guard.** Share the single
      `subcatch_error_attribution` result between the 3f outlet-timeseries derivation
      and the new plotting; keep the same `rollout_diverged` early-out so diverged
      cells skip cleanly instead of plotting garbage.
- [x] **Expose the toggle** (and the expensive ranking on/off) in the run config so a
      search can turn it off for speed, defaulting to on for single runs. Document the
      new analyze-stage outputs in the `analyze_run` docstring and
      [PROJECT.md](PROJECT.md) Evaluation Metrics.
- Touch: `src/analysis.jl` (`analyze_run` wiring + `rank`/plot flag), possibly
  `src/hparsearch.jl` (if route (b)), config templates; no model-source change.
- **Implemented (route a).** `analyze_run` now computes one `subcatch_error_attribution`
  per rollout (`_analyze_subcatchments` in [src/analysis.jl](../src/analysis.jl)), uses it
  for the 3f outlet timeseries and, when `[eval] subcatch_attribution` is on (default),
  writes `val_subcatch_*` (and `val_daterange_subcatch_*`) via the new
  `write_subcatch_error_attribution` ([src/attribution.jl](../src/attribution.jl), shared with
  `subcatch_error_attribution_run`). `[eval] subcatch_rank` (default on) gates the
  permutation ranking, i.e. the attribute figure and ranking CSV. Both are new
  `TrainSettings` fields (TOML round trip, `[eval]` or `[train]` key, sweepable in an
  hpar search as `eval.subcatch_attribution`). Best effort with the same
  `rollout_diverged` early-out; each write is wrapped so a failure only skips that product.

## 3g-bis. Overlay the river network and subcatchment boundaries on the attribution maps

**Why.** The `<split>_subcatch_error_map.png` figure
([`plot_subcatch_error_attribution`](../src/attribution.jl), figure (1)) draws two
`lon/lat` heatmaps (specific local error `rms(e_local)/area` and the local share
`rms(e_local)/rms(ΔQ outlet)`) coloured per subcatchment, with only the outlet cells
marked as red dots. Without the river channels or the subcatchment outlines it is hard
to read *where* a highlighted region sits in the drainage network and *which* cells
belong to which subcatchment — especially where neighbouring subcatchments take similar
colours. Adding (a) the river network and (b) the subcatchment boundaries on top of
**each** of the two subplots makes the spatial story legible at a glance.

- [x] **Draw subcatchment boundaries on every map subplot.** Derive the outlines from
      `tree.label` (already on `res.tree`: per-cell subcatchment id, `0` = unassigned):
      for each active cell, compare its label with the right and lower neighbours and
      emit a short border segment (at the shared cell edge, in `lon/lat`) wherever the
      labels differ or the neighbour is unassigned/off-grid — i.e. the outer boundary too.
      Overlay as thin dark `lines!`/`linesegments!` on both the specific-error and the
      local-share axes. A small helper `_subcatch_boundary_segments(label, nrows, ncols,
      lon, lat; flip)` keeps it reusable and honours the existing `flip`
      (descending-latitude) handling so the overlay registers with the heatmap.
- [x] **Draw the river network on every map subplot.** Thread the flow network into the
      result so the plotter can draw it: `subcatch_error_attribution` already has the
      land `down` map (and the `river` mask) in scope — return them on `res` (e.g.
      `res.down`, `res.river`) so no re-read of staticmaps is needed. For each river cell
      draw a segment from its centre to its downstream cell centre (reuse the
      cell→`lon/lat` mapping, mirror the `_inset_edge_segments` pattern in
      [src/plot.jl](../src/plot.jl) but in geographic coords), optionally scaling width by
      `wflow_uparea` if cheap. Keep the channels visually subordinate to the boundaries
      (e.g. thin steel-blue under dark boundary lines) and under the red outlet dots.
- [x] **Keep it robust and cheap.** Both overlays are pure geometry from data already on
      `res` (or newly threaded through it) — no model, no extra rollout. They must not
      break the best-effort contract: if `down`/`river`/`label` are missing or empty,
      skip that overlay and still save the heatmaps. Guard against the diverged-rollout
      and non-river cases the surrounding code already tolerates.
- [x] **Docs.** Note the two overlays in the `plot_subcatch_error_attribution` docstring
      and the [PROJECT.md](PROJECT.md) Evaluation Metrics description of the attribution
      map, so the figure legend is self-explanatory.
- Touch: `src/attribution.jl` (`subcatch_error_attribution` return gains `down`/`river`;
  `plot_subcatch_error_attribution` figure (1) overlays + a boundary/river segment
  helper), optionally `src/plot.jl` if the segment helper is shared; `docs/PROJECT.md`.
  No model-source change.

## 3h. MB diagnostics assume the old q/h roles — stale under the Muskingum-continuity hybrid

**Why.** Several diagnostics were designed under the `ThetaKinematicWave` (Option A)
assumption that **`q` is the fed-back state** and **`h` the stiff derived readout**.
The hybrid (`MuskingumContinuityHybrid`) **switches those roles**: `h`/storage is the
carried state and `q` is a diagnostic continuity readout out of the loop. Reported
side-by-side in one hpar results CSV, the affected columns are either `NaN`/empty for
the hybrid arm or silently mean something different, so cross-arm (A/B) comparison is
misleading. This surfaced on the E15 A/B search
([experiments/sava_small_v081_e15_newfeatures_ab](../experiments/sava_small_v081_e15_newfeatures_ab)).

**Design (chosen; full rationale in [DECISIONS.md](DECISIONS.md) → PROPOSED
23-10-2026).** Separate the **axis of comparison** (scientific skill — must be
identical across arms) from the **mechanism diagnostic** (stability — must be
meaningful per mechanism). Scientific metrics use a single *works-for-both* path;
stability uses one measured *works-for-both* headline plus *auto-switched* analytic
companions. Scope is reporting/labelling + the results-CSV schema, **not** the hybrid
physics.

**Implemented (2026-10-23).** `rollout_contraction` ([src/strategy.jl](../src/strategy.jl))
is evaluated every epoch on all validation batches for every arm (`losses.val_contraction`).
`metrics.toml` gains `[formulation]` (kind, carried state / readout, effective
`h_loss_weight`) and `[stability]` (`rollout_contraction`, `rollout_contraction_margin`;
theta: `analytic_gain`, `q_to_h_amp`; hybrid: `backbone_rho_median`, `backbone_rho_max`);
`[mass_balance_residual]` gains layer-free `volume_pbias` / `volume_drift`
(`field_volume_bias`); the hpar CSV / summary replace `final_amp` with
`rollout_contraction` plus presence-based companions. ρ̂ is a one-step finite-difference
gain, see [DECISIONS.md](DECISIONS.md) (implementation notes). Skill-metric audit: all of
`river_q_performance_metrics`, the spatial medians and the fixed-horizon RMSE are computed
from the gridded fields / physical `q`, none is gated on the formulation. **Still open:**
the `increment` vs `absolute` default per formulation is not revisited, and
`plot_amplification` still labels the hybrid backbone contraction as "gain".

### Scientific-skill metrics — one formulation-agnostic path (no switching)

- [x] **Keep the field-based skill metrics arm-independent.** `q` is physical
      discharge in both arms, so `river_q_performance_metrics` (KGE, r/α/β, PBIAS,
      peak_ratio, FHV, per-node NSE), `river_h` RMSE/NSE/spatial medians, and the
      fixed-horizon RMSE on `q` are already comparable — just audit that none of them
      route through a layer-internal readout or get gated on the formulation.
- [x] **Unify conservation across arms.** Retire the theta-only *layer-internal*
      volume budget as the canonical conservation number and promote the **layer-free**
      `mb_residual_diagnostics` / `_analyze_mb_residual` (recomputed from the `q` & `h`
      fields; already "applies to any model") to the single conservation metric for
      both arms, writing the same `volume_pbias`/`drift` columns. The hybrid's exact
      continuity readout should drive its field residual ≈ 0; theta exposes its
      structural mismatch.

### Stability / amplification metrics — measured headline + auto-switched companions

- [x] **Add a works-for-both headline `rollout_contraction` ρ̂.** `ρ̂ =
      median_t ‖Δs_{t+1}‖/‖Δs_t‖` under teacher forcing, where `s` is **the
      formulation's own state row(s)** — dispatch only selects which row is the state
      (`q`-row for theta, `h`-row for the hybrid, via the existing `encoder_state`/
      state layout). Single orientation: **ρ̂ < 1 ⇒ contractive**, margin = 1 − ρ̂.
      This **replaces `final_amp`** as the sortable stability column present for every
      run, and fixes the current NaN-for-hybrid `final_amp`.
- [x] **Keep the analytic companions, namespaced + presence-based (drill-down only).**
      theta: `stability.analytic_gain = median(θ·dt·σ_q/σ_h)` (today's `gain`) and the
      realised `stability.q_to_h_amp` (today's `amp`); hybrid:
      `stability.backbone_rho = ρ(P)` (max + median backbone contraction, exact /
      horizon-independent) from `backbone_contraction(mb)`. A companion column **exists
      only for the arm it means something for** (not NaN for the other).
- [x] **`fixed_horizon` framing.** The fixed-horizon RMSE / `peak_ratio_frac_gt2` on
      `q` stay meaningful (physical), but any pass/fail gate or plot annotation keyed on
      the theta `amp` blow-up must be conditioned on the formulation (use ρ̂/margin, not
      `amp`, for the cross-arm gate).

### Results-CSV schema

- [x] **Headline always present, companions skipped-not-NaN.** `_read_run_scalar_metrics`
      / `_aggregate_repetition_rows` ([src/hparsearch.jl](../src/hparsearch.jl)) emit
      `rollout_contraction` for every run (the one stability column the summary
      averages) and the companions under their own keys, **skipping keys absent for an
      arm** (explicit not-applicable) so the aggregation never averages a NaN or
      compares incomparable quantities. Scientific columns stay identical-definition
      across arms.

### Loss weighting & labels (A/B fairness; not reported metrics)

- [x] **Keep the scientific loss identical across arms** (physical `q` and `h` errors)
      for a fair A/B; let each formulation declare its internal weighting via the
      existing `mb_h_loss_weight` dispatch (hybrid returns `nothing` = plain strategy
      weight; theta keeps the q→h-stiffness compensation that justified
      `h_loss_scale = "increment"` — a rationale that no longer holds when `h` is the
      primary state). Record the **effective** weight in `metrics.toml` so the
      comparison is auditable; revisit whether `increment` vs `absolute` is the right
      default per formulation.
- [x] **Annotate `loss_components`.** Keep the physical column names (`q_mse`,`h_mse`)
      but tag which row is the carried **state** vs the diagnostic **readout** for the
      active formulation, so logs/plots don't flip meaning silently between arms.
- **Scope:** reporting/labelling + the results-CSV schema, not the hybrid physics
  (which is correct). Record the chosen reporting convention in
  [DECISIONS.md](DECISIONS.md) (done: IMPLEMENTED 23-10-2026).
- Touch: `src/strategy.jl` (`_mb_amplification` → `rollout_contraction` headline +
  companions), `src/analysis.jl` / `src/postprocess.jl` (`layer_mb_analysis`,
  unified conservation via the layer-free residual, metrics.toml fields),
  `src/hparsearch.jl` (`_read_run_scalar_metrics` + summary aggregation: headline +
  skip-not-NaN companions), plotting/labels; no change to the MB layer itself.

---

# Resumable hpar search & training runs (opt-in CLI flag)

**Why.** An interrupted run restarts from scratch today. `hpar_search`
([src/hparsearch.jl](../src/hparsearch.jl)) unconditionally loops over every
combination and calls `run_wflow_gnn` ([src/run.jl](../src/run.jl)), which always runs
all four stages (`preprocess → train → infer → analyze`) from the beginning; there is
no completion check, progress file, or skip-if-exists logic. So relaunching an
interrupted search **reruns every cell** (overwriting the already-finished ones, since
the combo→folder map `<run_name>_hps<NN>[_s<seed>]` is deterministic) and, because the
aggregate `*_hps_results.csv` / `*_hps_summary.*` are only written at the very end, an
interrupted search leaves **no** results CSV. A single `scripts/train.jl` run has the
same all-or-nothing behaviour across its four stages.

**Scope decision (from discussion).** Resume at **cell / stage granularity** — *no*
checkpointing or warm-start of an individual training run; a cell that was mid-train is
simply **rerun from scratch**. Resumability is **off by default** and enabled by an
explicit CLI flag on both the hpar-search and train scripts (so default behaviour and
existing reproducibility are unchanged).

- [x] **Define "cell complete".** *(done: `metrics/metrics.toml` + the four
      `output/{train,val}_{pred,true}.nc`; in `hpar_search` additionally the saved
      `model/{data,model,train}_settings.toml` must equal the cell's current settings, so a
      reconfigured cell is rerun — this resolves caveat (a) below for searches. Single runs
      use per-stage artifact predicates `_stage_done`, trusted as they are.)* A run directory counts as done iff its terminal
      artifact exists and is self-consistent — propose `metrics/metrics.toml` present
      (written last by `analyze_run` when `metrics_toml = true`) **and** the expected
      `output/<split>_{pred,true}.nc` present. A partial/aborted cell (no/stale
      `metrics.toml`) is treated as incomplete and **rerun from scratch** (its dir is
      overwritten), per the scope decision.
- [x] **Hpar-search resume.** When the flag is set, before calling `run_wflow_gnn` for
      a cell, check the deterministic run dir (`joinpath(ds.runs_dir, ds.run_name)`): if
      complete, `@info` skip and `continue`; else run it. Keep the deterministic
      combo/seed → folder naming so the check is a pure function of the config (already
      the case).
- [x] **Reconstruct the aggregate on resume.** *(done: `_read_run_core_metrics` reads
      `n_params`, durations, `val_n_timesteps` and the final losses from `metrics.toml`, which
      already holds them; the results CSV and replicate summaries are also rewritten after
      every run, so an interrupted search leaves partial results.)* The results CSV must still be produced
      even though skipped cells weren't run this invocation: read each finished cell's
      `metrics/metrics.toml` via the existing `_read_run_scalar_metrics` to rebuild its
      `rows` entry (metrics come from disk; `n_params`/durations that currently come
      from the in-memory `metrics` return need a disk fallback — persist them into
      `metrics.toml` if not already there, or mark them `NaN`/missing for skipped
      cells). Then `_write_hps_csv` / `_aggregate_repetition_rows` as today over the
      full set.
- [x] **Singleton `run_wflow_gnn` / train resume.** Add the same opt-in skip to the
      four-stage `AllStages` fold so a resumed single run skips stages whose artifacts
      already exist (prep → `prep/` + datasets; train → `model/model.jld2`; infer →
      `output/<split>_{pred,true}.nc`; analyze → `metrics/metrics.toml`). A stage with
      a missing/stale artifact and **all** later stages are (re)run. This also makes the
      existing per-stage `scripts/pipeline.jl` entry points composable for manual resume.
      Still **no** intra-train checkpoint resume — `train` reruns fully when selected.
- [x] **CLI flag on both scripts.** *(done for `scripts/hparsearch.jl` and `scripts/train.jl`;
      `scripts/pipeline.jl` left as is — its stages are already run one at a time.)* Add an opt-in flag (e.g. `--resume`) to
      [scripts/hparsearch.jl](../scripts/hparsearch.jl) and
      [scripts/train.jl](../scripts/train.jl) (and optionally
      [scripts/pipeline.jl](../scripts/pipeline.jl)). Both scripts currently parse
      **positional args only** (`ARGS` length checks), so add minimal flag parsing that
      keeps the existing positional usage working when the flag is absent; thread a
      `resume::Bool` kwarg through `hpar_search` / `run_wflow_gnn_from_toml` /
      `run_wflow_gnn`. Default `false` (today's behaviour). Update each script's usage
      string / header comment.
- **Caveats to document.** (a) Resume trusts on-disk artifacts — a config edited
      between runs is **not** detected, so a changed cell with a stale complete dir is
      skipped; note this (optionally hash the effective per-cell config into
      `metrics.toml` for a mismatch warning, out of scope for v1). (b) Skipped cells
      contribute their **persisted** metrics to the CSV, so columns sourced only from
      the in-memory return must gain a disk fallback (above).
- [x] **Search-loop robustness (added with the above).** *(done)* A failing run no longer
      aborts the search (`[hparsearch] continue_on_error`, default `true`; listed in
      `<run_name>_hps_failures.csv`), and the per-run GPU model is dropped + `GC.gc` /
      `CUDA.reclaim` run after each run — the old `models` vector kept every trained model
      on the GPU, a plausible contributor to the `Out of GPU memory` in `slurm-246431.out`.
- Touch: `src/hparsearch.jl` (`hpar_search` skip + CSV reconstruction),
  `src/run.jl` (`run_wflow_gnn` / `AllStages` stage-skip + `resume` kwarg),
  `src/pipeline.jl` (artifact-existence predicates, if not reused from the stage
  readers), `scripts/hparsearch.jl` + `scripts/train.jl` (+ optionally
  `scripts/pipeline.jl`) flag parsing; a test that a resumed search skips a
  pre-populated cell dir and still writes the full results CSV.

---

# Computational performance

Distilled from the benchmark logs in
[PERFORMANCE.md](PERFORMANCE.md). The actionable engineer checklist below
reflects the **04-11-2026** re-assessment (post-restructure r1-r7,
`muskingum_continuity` hybrid, model
`sava_small_v081_e26_backbone_only_hps01_s01`, 323 nodes / 8 layers); the
older §4-§7 notes beneath it retain the 02-09 θ-KW evidence for history.
Each item should land behind a toggle / be A/B-tested with the existing
`scripts/typecheck_forward.jl`, `scripts/diag_overhead.jl`,
`scripts/benchmark_inference_vs_train.jl`, `scripts/benchmark_rollout.jl`.

## Engineer implementation checklist (04-11-2026 re-assessment)

Suggested order: Rec 1 → Rec 2 (biggest, lowest-risk wins) → Rec 3 → Rec 4.
Recs 1-3 are independent and can be parallelised; Rec 4 just needs hardware
access. Recs 5-7 are the kernel-profile-driven inference wins added after the
E25 GPU `CUDA.@profile` (Rec 5 merge-GEMMs is independent; Rec 6 CUDA-graph
capture depends on Rec 1 + an allocation-free step; Rec 7 is diagnostic-first).
Every perf claim must be backed by a persisted `performance.toml` diff, not
source inspection.

### Rec 1 — Parameterise the adjacency fields (highest priority, both devices)

Goal: eliminate runtime dispatch in the hot path by making stored sparse
matrices concrete type parameters.

- [x] `src/gnn.jl` `SparseConv` (~L296-304): change `A::AbstractMatrix{Float32}`
      and `A_batched::Union{Nothing,AbstractMatrix{Float32}}` to type parameters,
      e.g. `SparseConv{M<:AbstractMatrix{Float32}, Mb, W, V, F}` with `A::M`,
      `A_batched::Mb` (`Mb<:Union{Nothing,AbstractMatrix{Float32}}`).
- [x] `src/massbalance.jl` `ThetaKinematicWave` (~L80): same treatment for
      `A_routing` / `A_routing_batched`.
- [x] `src/massbalance.jl` `MuskingumContinuityHybrid` (~L697): same for `P`,
      `R`, `P_batched`, `R_batched`.
- [x] Verify the `Flux.gpu`/`Flux.cpu` overloads and `@functor`/`@layer
      trainable=(…)` still reconstruct correctly after device moves (the concrete
      param must update `SparseMatrixCSC` → `CuSparseMatrixCSR`). Rebuild the
      struct rather than mutate.
- [x] Confirm constructors still infer the parameter from the passed matrix (no
      manual type args at call sites in `src/run.jl` / `src/pipeline.jl`).
- [ ] **Acceptance** (type-stability part met 2026-11-04: `SparseConv` and `apply_formulation`
      `Body::ANY` → `Body::Matrix{Float32}`, red `getproperty(l, :A)` gone, allocs 18 → 12 and
      71 → 48; CPU min times unchanged within noise, so no CPU wall-clock gain at 323 nodes. Still
      open: rollout + inference_vs_train re-run on an idle machine, and the GPU path
      (`CuSparseMatrixCSR`) is untested locally): `scripts/typecheck_forward.jl` `Body::ANY` → concrete for
      **both** `SparseConv` forward and hybrid `apply_formulation`; red
      `getproperty(l, :A)::ABSTRACTMATRIX` gone. Alloc drop vs baseline
      (`SparseConv` 18 allocs / 331 KB / 316 µs; `apply_formulation` 71 allocs /
      37.5 µs). Re-run rollout + inference_vs_train on an **idle** machine; CPU
      improves, GPU no worse.
- Touch: `src/gnn.jl`, `src/massbalance.jl`.

### Rec 2 — Gate per-batch training diagnostics to once-per-epoch

Goal: remove the 39.1 % CPU / 23.5 % GPU per-batch logging tax at zero accuracy
cost.

- [x] `src/training.jl` batch loop (~L772): guard the three diagnostic forwards
      (`one_step_loss`, `loss_components`, `mb_amplification`) behind a cadence
      check instead of running every batch.
- [x] Add a `TrainSettings` toggle (e.g. `diag_every::Int` or
      `per_batch_diagnostics::Bool`, default matching `peak_epoch_diagnostics`
      cadence at ~L456). Plumb through `load_train_settings` and the run-dir
      `train_settings.toml`.
- [x] Keep the once-per-epoch `peak_epoch_diagnostics` path unchanged; leave the
      training loss/gradient path untouched (diagnostics are logging-only).
- [x] **Acceptance** (met on CPU 2026-11-04, machine not idle; GPU not run): per-batch
      diagnostics were 39.1 % of a batch (84.3 + 77.6 ms vs a 252 ms step, B=8, horizon 1); an
      end-to-end 2-epoch x 24-batch training on the 323-node hybrid model took 22.7 s with
      `per_batch_diagnostics = true` vs 14.3 s with `false` (1.59x, min of 4 interleaved runs),
      with `train_rollout`/`val_rollout` identical and the final weights equal (test). The
      `train_1step`/`train_q/h_1step`/`train_amp` columns now come from one batch per epoch (a
      single sample, noisier than the batch average). `scripts/diag_overhead.jl` is unchanged: it
      still times the diagnostics directly (the cost that is now paid once per epoch).
- Touch: `src/training.jl`, config plumbing in `src/run.jl`.

### Rec 3 — Fuse the hybrid's elementwise broadcasts

Goal: cut kernel-launch count in the GPU-latency-bound regime; worth ~2× vs
θ-KW since the hybrid runs two physics SpMMs per step.

- [x] `src/massbalance.jl` `MuskingumContinuityHybrid` forward (~L913) /
      `apply_formulation` (~L948): fuse the ~12 elementwise broadcasts (`S_curr`,
      `I_next`, `h_bb`, `h_pre`, `h_phys`, readout de/renormalise) into fewer
      fused kernels. (Done 2026-11-04 as `_mch_step_fused`: 5 scalar-function broadcasts over an
      `(N, n_rep)` view with `(N, 1)` constants, no tiling; used for GPU arrays only, see below.)
- [x] Keep numerics bit-identical for the backbone-only path
      (`mb_residual_bound=0`) used by the e26 model; preserve the K-clamp
      (`MCH_K_MIN_DT`/`MCH_K_MAX_DT`) semantics. (CPU: bit-identical, because CPU keeps the
      unfused step `_mch_step_unfused`. GPU: fused values differ by <= 1.5e-6 absolute, gradients
      by ~1e-7 relative, from the device `tanh`/`log1p` rounding; the K clamp is in the builder and
      untouched.)
- [ ] **Acceptance** (partly met 2026-11-04, RTX A1000 4 GB, machine not idle): output arrays
      match pre-fusion within fp tolerance (met, CPU and GPU, B=1/3/8, hard and smooth floor,
      values and gradients; test in `test/test_mb_hybrid.jl`). GPU step on the 323-node model
      (`BenchmarkTools`, two runs): forward ~700 us -> ~110-300 us at B=8, forward+backward
      2.2-6.1 ms -> 1.6-3.8 ms, GPU allocations 1475 -> 607 (forward); the timings are noisy and
      the baseline/new runs were not interleaved. Fusing on the CPU made the Zygote backward ~40x
      slower (0.8 -> 30 ms at B=8), hence the CPU/GPU split. Still open: `CUDA.@profile`
      launch counts and `scripts/benchmark_rollout.jl` on an idle machine (and a >= 16 GB GPU).
- Touch: `src/massbalance.jl` (`MuskingumContinuityHybrid` forward).

### Rec 4 — Re-baseline on the full domain (`sava_v081`, 8235 nodes)

Goal: real surrogate-vs-Wflow number + test the `R`-readout scaling hypothesis
(cannot run locally — 4 GB VRAM).

- [ ] Run `scripts/benchmark_rollout.jl` + `benchmark_inference_vs_train.jl` on a
      **≥16 GB GPU** against a trained `sava_v081` run.
- [ ] Persist to that run's `experiments/<run>/metrics/performance.toml`.
- [ ] Record `nnz(P)` and `nnz(R)` at full scale to confirm/deny that `R`
      (accumulation operator) grows denser than `A`.
- [ ] **Acceptance:** `performance.toml` written for the full-domain run;
      PERFORMANCE.md SUMMARY updated with the 8235-node inference/rollout figures.
- Touch: `scripts/*`, `docs/PERFORMANCE.md` (no source change).

### Rec 5 — Merge the two per-layer dense GEMMs (`SparseConv`, both devices)

Goal: collapse the two per-layer dense matmuls (`W_self·h` + `W_neigh·neigh`,
19 `sgemm` launches/forward in the E25 GPU profile) into **one** GEMM over
stacked features. Fewer launches, wider/better-occupancy GEMM in the
launch-bound regime; a clearer win on CPU (one BLAS call). Semantics
bit-identical.

Evidence: `scripts/profile_forward.jl` on E25 (per forward) — `ampere_sgemm_nn`
11 calls / 0.44 ms + `ampere_sgemm_nt` 8 calls / 0.37 ms; GPU busy 2.90 ms but
wall 6.35 ms ⇒ ~45 % host-side launch/alloc even at 8235 nodes.

Sketch:

```julia
struct SparseConv{M<:AbstractMatrix{Float32}, V<:AbstractVector{Float32}, F,
                  SA<:AbstractMatrix{Float32},
                  SB<:Union{Nothing,AbstractMatrix{Float32}}} <: GNNLayer
    W          :: M    # (out, 2·in) = hcat(W_self, W_neigh)
    bias       :: V
    σ          :: F
    A          :: SA
    A_batched  :: SB
    batch_size :: Int
end
Flux.@layer SparseConv trainable=(W, bias)
Functors.@functor SparseConv (W, bias)

function (l::SparseConv)(::GNNGraph, h::AbstractMatrix{Float32})
    H, N_total = size(h); N_per = size(l.A, 1)
    neigh = if N_total == N_per
        (_topology_mul(l.A, h'))'
    elseif !isnothing(l.A_batched) && N_total == l.batch_size * N_per
        (_topology_mul(l.A_batched, h'))'
    else
        B  = N_total ÷ N_per
        h2 = reshape(permutedims(reshape(h, H, N_per, B), (1,3,2)), H*B, N_per)
        n2 = (_topology_mul(l.A, h2'))'
        reshape(permutedims(reshape(n2, H, B, N_per), (1,3,2)), H, N_total)
    end
    l.σ.(l.W * vcat(h, neigh) .+ l.bias) .+ h     # one GEMM instead of two
end
# constructor: W = hcat(glorot(out,in), glorot(out,in))
```

- [ ] Replace `W_self`/`W_neigh` with a single `W = hcat(W_self, W_neigh)`
      `(out, 2·in)`; update struct, `@layer`/`@functor`, `gpu`/`cpu`,
      `precompute_batched`, and the constructor's Glorot init.
- [ ] **Migration:** old `model.jld2` checkpoints store `W_self`/`W_neigh`
      separately — add a load shim that `hcat`s them into `W` so existing trained
      runs (e25, e26, …) still load. Do **not** silently drop old weights.
- [ ] Keep the forward **bit-identical** (`hcat(W_self,W_neigh)·vcat(h,neigh) ==
      W_self·h + W_neigh·neigh`); verify in `test/test_gnn.jl` against saved
      reference output.
- [ ] **Acceptance:** `scripts/decomp_forward.jl` + `benchmark_rollout.jl` on an
      **idle** machine show fewer `sgemm` launches and equal-or-better per-step
      time, CPU and GPU; `scripts/profile_forward.jl` confirms the GEMM count
      drop. Watch the added `vcat` temporary (one of the 99 allocs/forward) — if
      it regresses CPU, write `h`/`neigh` into a pre-sized scratch via `copyto!`.
- Touch: `src/gnn.jl` (`SparseConv` struct + forward + `gpu`/`cpu`/
  `precompute_batched` + constructor), `src/pipeline.jl` (`load_model` weight
  shim), `test/test_gnn.jl`.

### Rec 6 — CUDA-graph capture of the rollout step (highest GPU inference win)

Goal: collapse the ~74 kernel launches/forward and the ~45 % host-side latency
by capturing one rollout step into a replayable CUDA graph and replaying it each
timestep. Rollout is the ideal target: fixed shapes, identical kernel sequence
every step. **Hard prerequisite:** the captured region must be allocation-free
and in-place (today the step does 99 pool allocs/forward), so this depends on
Rec 1 (type instability) and a new in-place `forward!`.

Evidence: `scripts/profile_forward.jl` on E25 (per forward) —
`cuMemAllocFromPoolAsync` 99 calls, `cudaLaunchKernel`+`cuLaunchKernel` 74
launches, `cuMemcpyHtoDAsync` 40 copies; GPU busy 2.90 ms vs wall 6.35 ms.

Sketch (two stages):

```julia
# Stage 1 — allocation-free, in-place step (thread pre-allocated scratch,
# use mul!/@. everywhere; ping-pong the state buffer, no reassignment):
forward!(state_buf, model_d, g0_d, state, f_t, static_d, f_next)
state, state_buf = state_buf, state

# Stage 2 — capture once, replay each step (verify API names vs installed CUDA.jl):
forward!(state_buf, model_d, g0_d, state, view(forcing_d,:,:,1), static_d, view(forcing_d,:,:,2))
CUDA.synchronize()
graph = CUDA.capture() do
    forward!(state_buf, model_d, g0_d, state, f_slot, static_d, f_next_slot)
end
exec = CUDA.instantiate(graph)
for t in 1:T
    copyto!(f_slot,      view(forcing_d, :, :, t))
    copyto!(f_next_slot, view(forcing_d, :, :, min(t+1, T_max)))
    copyto!(state,       state_buf)
    CUDA.launch(exec)                 # one host call replays the whole step
    states_d[:, :, t] = state_buf
end
```

- [ ] **Prereq:** land Rec 1, then add an in-place `forward!(out, model, g, state,
      f_t, static, f_next)` that threads pre-allocated scratch through
      encoder/processor/decoder (`mul!`, in-place `@.` broadcasts) so the
      steady-state step does **zero** pool allocations. Confirm with
      `scripts/profile_forward.jl` (`cuMemAllocFromPoolAsync` → ~0 in the loop).
- [ ] Add a CUDA-graph capture/replay path to `rollout` (and `rollout_ensemble`)
      in `src/rollout.jl`, behind a keyword (e.g. `use_cuda_graph::Bool=false`)
      so the plain path stays as a correctness reference. Verify the exact
      capture→instantiate→replay API against the installed CUDA.jl version.
- [ ] Capture **per shape**: one graph for single rollout, one per ensemble `B`.
      Update inputs only via `copyto!` into persistent slots; never reassign.
- [ ] **Acceptance:** `scripts/benchmark_rollout.jl` on an **idle** machine shows
      a per-step speedup for both single and B=16 (expect the larger gain where
      the step is most launch-bound); rolled-out states bit-identical to the
      non-captured path (same model, forcing, seed).
- Touch: `src/rollout.jl` (in-place `forward!` + graph path), `src/gnn.jl`
  (in-place forward helpers), `scripts/benchmark_rollout.jl`.

### Rec 7 — Investigate the 40 host→device copies/forward (diagnostic first)

Goal: all rollout inputs are pre-staged on the GPU, yet the E25 profile shows
**40 `cuMemcpyHtoDAsync`/forward**. If these are per-step scalar uploads or
cuSPARSE workspace, hoist them to device constants once. **Speculative** — do
the trace before any code change.

- [ ] Run a finer `CUDA.@profile` (or NSight) trace to attribute the 40 HtoD
      copies to a call site (model scalars? cuSPARSE descriptors? `vcat` of a
      host array?).
- [ ] Only then: hoist any per-step host→device scalar to a device constant
      created once outside the loop.
- [ ] **Acceptance:** `scripts/profile_forward.jl` shows the HtoD count drop with
      bit-identical output.
- Touch: TBD after the trace (likely `src/gnn.jl` / `src/massbalance.jl`).

### Cross-cutting guardrails

- [ ] Run `scripts/typecheck_forward.jl` **before and after** each change — type
      stability must only improve.
- [ ] Re-run all four A/B scripts on an **idle** machine (no `scp`, no second
      Julia REPL, optionally pin `JULIA_NUM_THREADS`/`BLAS.set_num_threads`) so
      CPU absolutes are trustworthy — the last run's CPU forward std was 30 ms on
      an 18 ms median.

## 4. Fix type instability in the hot forward path (highest-confidence win)

- **Evidence:** `fieldtype(SparseConv, :A)` and
  `fieldtype(ThetaKinematicWave, :A_routing)` are `AbstractMatrix{Float32}`
  (abstract) though the stored value is concrete `SparseMatrixCSC`.
  `@code_warntype` shows `Body::ANY` with red
  `getproperty(l, :A)::ABSTRACTMATRIX{FLOAT32}` propagating `::ANY` through
  `neigh`/`net_flux`/`q_new`/`h_new`/`Δ`. One `SparseConv` forward measures
  **18 allocs / 331 KB / ~289 µs** (323-node CPU graph). Paid every layer,
  every step, in both rollout and training.
- [x] Parameterise the adjacency field on `SparseConv`: add type params
      `SA<:AbstractMatrix{Float32}` (currently the struct is parametric only on
      `W_self`/`W_neigh`/`bias`/`σ`, not `A`) and `SB` (covers
      `Nothing`/concrete) so `A::SA; A_batched::SB`. Update the
      `Flux.gpu`/`Flux.cpu` overloads and `precompute_batched` to preserve the
      concrete types.
- [x] Same treatment for `ThetaKinematicWave.A_routing` / `A_routing_batched`
      (currently `AbstractMatrix{Float32}` / `Union{Nothing,AbstractMatrix}`).
- [x] Verify the fix (layer and `apply_formulation` blue; the top-level `WflowGNN` forward and
      `decoder_delta` still `Body::ANY` because `encoder`/`decoder` are `Union{Dense,Chain}` fields,
      outside Rec 1): `@code_warntype` red→blue (no `::ANY` on the layer and
      top-level `WflowGNN` forwards) and BenchmarkTools allocs drop, via
      `scripts/typecheck_forward.jl` before/after.
- [ ] Re-run `scripts/benchmark_rollout.jl` +
      `scripts/benchmark_inference_vs_train.jl` to quantify the wall-clock gain
      (the cuSPARSE/BLAS SpMM may still dominate; record the delta regardless).
- Touch: `src/gnn.jl` (`SparseConv` struct + `gpu`/`cpu`/`precompute_batched`),
  `src/massbalance.jl` (`ThetaKinematicWave` struct + `gpu`/`cpu`/
  `precompute_batched`).

## 5. Gate per-batch training diagnostics to once-per-epoch

- **Evidence:** `training_diagnostic_overhead` — the logging-only forwards
  (`one_step_loss` unconditionally + `loss_components` + `mb_amplification`
  when a mass balance is present) cost **62.4 ms CPU / 25.6 ms GPU** vs a real
  train step of **61.9 / 15.5 ms**, i.e. **50.2% (CPU) / 62.2% (GPU)** of every
  batch at horizon 1. Fraction shrinks at deeper BPTT horizons but dominates the
  many horizon-1 epochs.
- [x] In the `train_model!` batch loop, stop calling `one_step_loss`,
      `loss_components`, `mb_amplification` every batch; compute them **once per
      epoch on a single fixed batch** (mirror the pattern already documented for
      `peak_epoch_diagnostics`). Keep the per-epoch history fields populated.
- [x] Put it behind a `TrainSettings` toggle (e.g. `diagnostics::Bool = true`)
      so the per-batch behaviour can be restored for debugging and A/B'd.
- [x] Confirm ~1.3–2× shallow-horizon training speedup with
      `scripts/diag_overhead.jl` (and an end-to-end `@elapsed` on one epoch).
- Touch: `src/training.jl` (batch loop + `TrainSettings`), config in
  `src/run.jl`.

## 6. Re-baseline on the production model / refresh smoke model

- **Evidence:** the 02-09 numbers are a 323-node / 8-layer proxy on a 4 GB
  laptop GPU; `sava_v081` (8235 nodes) does not fit locally, and
  `test_sava_small` fails to load (pre-restructure `WflowGNN` state predates the
  `augment_mb` field, `5b75540`; the struct changed again to `WflowGNN{M}` +
  `ThetaKinematicWave` in the restructure).
- [ ] Run `scripts/benchmark_rollout.jl` +
      `scripts/benchmark_inference_vs_train.jl` on `sava_v081` (8235 nodes) on a
      ≥16 GB GPU to get the real surrogate-vs-Wflow inference number; persist to
      that run's `metrics/performance.toml` and add a STATUS entry to
      PERFORMANCE.md.
- [ ] Re-train / re-save a lightweight smoke model with the current
      `WflowGNN{M}` struct (e.g. under `test_data/test_model/`) so a
      current-struct smoke model exists for future benchmarks.
- Touch: `scripts/*`, `docs/PERFORMANCE.md` (no source change).

## 7. (Lower priority) Fuse ThetaKinematicWave broadcasts

- **Evidence (partly speculative):** GPU is launch-latency bound at ~323 nodes
  (single forward 1.71 ms → 0.25 ms/member under B=16). The MB layer issues many
  small separate-kernel broadcasts (`q_phys_new`, `upstream_q`, `net_flux`,
  `h_phys_new`, re-normalise).
- [ ] Fuse the elementwise broadcasts in the `ThetaKinematicWave` forward into
      fewer kernels; keep the θ=1 fast path bit-identical.
- [ ] Quantify launch-count/time change with `CUDA.@profile` before committing.
- Touch: `src/massbalance.jl` (`ThetaKinematicWave` forward).

## 8. Trim wasteful / redundant tests (runtime, not coverage)

**Context.** `test/runtests.jl` takes ~14 min (measured per-file: pipeline 275 s,
training 173 s, gnn 135 s, attribution 85 s, preprocess 48 s, stages 43 s,
lr_autotune 24 s, mb_hybrid 17 s, the rest ≤ 10 s each; total ≈ 837 s). The
~5 000 runtime `@test`s are a **red herring** — only ~1 100 are statically written;
the rest are loop-expanded per-element assertions costing microseconds. Cutting
assertions saves ~nothing. The cost is (a) Julia first-time compilation (TTFX) and
(b) a handful of heavy integration operations. Evidence for (a): `test_gnn.jl`
burns 135 s on forward/gradient passes with **no training and no I/O** — nearly
pure compilation of the Flux/GNN/Zygote paths, paid once regardless of test count.
So the goal here is to remove *genuinely wasteful work*, not real correctness
checks. The physics/math suites (`test_mb_hybrid`, `test_consistency`,
`test_strategy`, `test_hparsearch`, `test_normalization`) are exemplary, fast, and
must stay untouched.

**Do not** delete correctness assertions to chase the number down; target the
~100–150 s of recoverable waste below. Realistic default-suite target ≈ 10–11 min.

- [ ] **Stop launching cold Julia subprocesses for arg-validation.** `test_stages.jl`
      `cli_exit(...)` spawns **three** `julia --project` subprocesses (each pays a full
      package load/compile) only to assert `scripts/pipeline.jl` returns exit code 1 on
      bad args. The same validation is already covered **in-process** in the same file
      via `run_stage_from_toml("bogus", cfg)` / a missing-file path. Keep **one**
      subprocess as a smoke test of the actual CLI entry point and drop the other two
      (or replace all three with the in-process checks).
- [ ] **Gate MP4 video rendering behind an opt-in flag.** `test_pipeline.jl` and
      `test_attribution.jl` encode `validation.mp4` / `validation_daterange.mp4` just to
      assert `isfile(...)`. Video encoding is among the slowest steps and tests plumbing,
      not correctness. Put it (and any other heavy render-only `isfile` checks) behind a
      `WFLOW_SLOW_TESTS` env gate (default off), run in CI's slow lane only. Keep a cheap
      assertion that the analyze stage *requests* the animation (e.g. mock/flag) in the
      default suite.
- [ ] **Share one trained-run fixture instead of re-training per block.**
      `test_pipeline.jl`, `test_stages.jl`, `test_analysis.jl` and `test_attribution.jl`
      each independently re-run `preprocess_run` + `train_run` inside multiple
      `mktempdir` blocks on the same tiny test model. Build one preprocessed+trained run
      once (module-level `const`, as `test_training.jl`/`test_strategy.jl` already do with
      `TR_*`/`ST_*`) and have the analyze/infer-stage assertions reuse it. Removes several
      cold pipeline runs without losing any assertion.
- [ ] **Decide an explicit slow/integration tier.** Introduce a single
      `WFLOW_SLOW_TESTS` (or `@testset`-level `slow`) convention so the default
      `julia test/runtests.jl` runs the fast correctness suite (~target 10–11 min) and the
      full video/subprocess/large-rollout set runs only in CI or on request. Document the
      flag in `test/runtests.jl` and `README`/`docs`.
- [ ] **(Investigate, optional) Cut first-time-compilation latency.** The dominant
      cost is TTFX, not assertions. Evaluate a `PrecompileTools`-based workload (or
      ensuring the package is precompiled before the test run) so the Flux/GNN forward and
      gradient paths compile once at build time rather than inside `test_gnn.jl`. Measure
      before/after; only adopt if it meaningfully moves the 135 s gnn figure.
- Touch: `test/test_stages.jl` (drop 2 of 3 `cli_exit` subprocess checks),
  `test/test_pipeline.jl` + `test/test_attribution.jl` (gate video rendering; reuse
  fixture), `test/test_analysis.jl` (reuse fixture), `test/runtests.jl` (slow-tier flag
  + docs), optionally `src/WflowRoutingGNN.jl` (PrecompileTools workload). No change to
  the physics/math test files, and no correctness assertion removed.
