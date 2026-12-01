This document serves as a changelog of architectural and design decisions.

Each entry records *what* was decided and *why*, with pointers to the research
note that holds the full reasoning. Newest at the top.

---


# IMPLEMENTED 30-11-2026 (shipped 2026-12-01)

## Inference container: config-only launch from a fixed workspace layout

**What.** The inference container runs with one workspace mount and one
scenario config: `docker run [--gpus all] -v "<ws>:/work" <image>
/work/scenarios/<name>.toml`. The workspace has a fixed layout: `model/` (exported
trained artifact), `input/staticmaps.nc`, `input/forcing.nc`,
`scenarios/*.toml`, `output/<name>/`. Config paths default to this layout (a
scenario config then only holds window, device, spin-up and `[scenario]`);
explicit paths are allowed but must stay inside `/work`. One scenario per
config/run. A new export step on the training machine writes the self-contained
`model/` bundle plus `input/staticmaps.nc`: exactly the files inference loads,
nothing more (no train/val/test splits, checkpoints, plots or metrics). The
export stores the training grid's lon/lat in the artifact so the grid-coordinate
check also runs on machines without the original training files.

**Why.** Target use includes machines without the repository and without any
training; data must be copied there anyway, so a convention beats a host-side
launcher: no host tooling, identical command on Windows/Linux/HPC, and the
shared `model/`/`input/` avoid copying large forcing per scenario. Chosen over a
per-path mount list (option A/B) by the user, 30-11-2026.

**Limits.** The workspace mount is read-write (inference never writes inputs;
provenance records input checksums). Fixed file names unless overridden.
The export also copies the training Wflow output **verbatim** as
`input/forcing.nc` (full file, all variables, full time span), added 30-11-2026
at the user's request, so one export serves all scenarios and windows; time
selection stays in the inference routine. User-supplied forcing for other
periods remains possible. The scenario never modifies forcing: it changes only the
static Manning feature, and lateral inflow is treated as independent of river
roughness (routing-only scenario).
The exported bundle is versioned (prep schema + export version) and rejected
clearly when incompatible.

---


# PROPOSED 27-11-2026

## Code cleanup & reuse (refactor only)

**What.** Consolidate duplicated logic found in a repo-wide review: shared
normalization/denormalization helpers (currently re-implemented in inference,
rollout and analysis), one prep/run loader with an optional no-splits mode,
shared river-node mapping and axis-alignment code between preprocessing and
inference, a memory-safe streaming reader for preprocessing, a common rollout
core, shared mass-balance builder setup, shared series metrics (NSE/RMSE/KGE),
and script helpers — domain logic used by the pipeline or by ≥2 scripts moves to
`src`; CLI/timing/binning/plot helpers go to `scripts/lib`; finished one-off
analyses are archived rather than refactored. Details: TODO.md "Code cleanup &
reuse".

**Why.** The same physical↔normalized conversion exists in at least three
places and inference's Manning inverse silently relies on Manning being plain
z-scored; drift between copies is a correctness risk, not just style.
Preprocessing still reads full output rasters, the pattern that caused the
container OOM. Scripts re-implement src functions (`load_regrid_times`,
`kge_metrics`, channel area) and some copies hardcode NetCDF names instead of
the schema.

**Constraints.** No change to numerics, normalization, defaults or output
formats; verified by unchanged tests plus bit-identical rollout/inference
outputs on the test fixture. Public names used by scripts/tests keep working.
No dead code was confirmed, so nothing is deleted on that basis.

---


# DECIDED 27-11-2026 — ABANDONED: sysimage compile-latency optimization

The PROPOSED 27-11-2026 entry below (move first-call compilation into the
inference image) is **not pursued**. The PackageCompiler sysimage build stage
was killed for lack of memory (signal 9 with the three-target portable CPU
string; BuildKit EOF with a single `x86-64-v3` target at ~9.7 GB Docker memory,
and still failing after raising WSL memory on a 32 GB host). The user judged
the remaining startup cost acceptable relative to the build complexity, so the
container stays on the previous single-stage image (package precompilation only)
and accepts runtime JIT compilation on the first model call. Revisit only if
startup latency becomes a bottleneck (e.g. many short scenario runs); a
lighter PrecompileTools workload or a long-running inference process would then
be the first options.

---


# PROPOSED 27-11-2026

## Inference container: move first-call compilation out of each container run

**What.** Reduce per-run JIT compilation in the inference image in two stages.
(1) Run a representative CPU inference workload on a small bundled fixture
during `docker build`: artifact loading, forcing/static NetCDF reading, cold
initialization, a short rollout and output writing. (2) Because `docker build`
has no GPU access even on a GPU host, evaluate a separate GPU-enabled step
(`docker run --gpus all`) that exercises the same workload on CUDA and persists
the compiled result, preferably as a PackageCompiler sysimage copied into the
final image. Fall back to a baked workload only if the sysimage is impractical.

**Why.** A timed compilation trace of the Sava GPU scenario showed substantial
runtime compilation outside the reported rollout steps: JLD2 artifact loading
(~11 s entry), GPUCompiler/LLVM (~5–6 s entries), the rollout wrapper (~3 s,
including the untimed warm-up) and GPU model calls (~1–2 s each). Trace times
are nested and overlapping, so they do not sum to wall-clock time; the measured
gain must come from total container time. The 0.35 s maximum rollout step was
measured after warm-up and did not reflect the startup cost.

**Limits.** GPU kernel/PTX compilation may still occur at runtime, and a
GPU-built sysimage may be tied to the build machine's CPU target, CUDA runtime
and driver. Results must remain numerically unchanged; this is a startup-latency
optimization only. Trace evidence: `experiments/sava_v081_inference_check/output_gpu/trace_gpu.jl`.

---


# DESIGN NOTE 30-10-2026

## Residual-on-a-physics-baseline is necessary but not sufficient — it does not rescue theta

**Status: DESIGN NOTE (no code change).** Prompted by the question "the hybrid makes a
physics first guess then applies a learned correction — could that same pattern also work
with the old `ThetaKinematicWave`?" Recorded here so the "physics first guess + learned
correction" framing is not mistaken for the hybrid's actual stability mechanism.

- **Theta is *already* residual-on-a-baseline.** Its update is
  `q_new = floor(q_old + Δ)` then `h` derived deterministically from the mass balance
  ([src/massbalance.jl](../src/massbalance.jl), `apply_formulation(::ThetaKinematicWave, …)`).
  So theta's "first guess" is the **persistence baseline** `q_old` and `Δ` is the learned
  correction. The hybrid differs by (a) a **physics-routed** baseline (`h_bb` from the
  implicit-Euler reservoir cascade) and (b) a **bounded** correction
  (`residual_bound·tanh(Δ)`). The *pattern* is common to both; it is therefore not what
  distinguishes them.
- **The baseline quality was never the hybrid's secret.** The hybrid is stable because of
  three things, none of which is "the first guess is good": (1) the baseline is a
  **contraction** (backbone spectrum `1/(1+dt/K) < 1`, horizon-independent); (2) it carries
  the **stable state variable** — storage `h`, whose linear-reservoir dynamics are
  self-damping; (3) the correction is **bounded** (BIBO: bounded input to a contraction ⇒
  bounded state). Theta's `amp ≈ 12` blow-up is a *feedback* defect — it carries the fragile
  `q` with normalisation stiffness `κ(Aᵀ−I) = −21.95` in the loop and an **unbounded** `Δ`,
  giving `ρ(J) > 1`. Baseline quality does not enter that Jacobian.
- **A routed-`q` first guess would *import* the stiffness, not remove it.** Routing discharge
  is exactly the stiff `κ(Aᵀ−I)` operator the hybrid escaped by routing *storage* instead.
  Making a `q`-carrying scheme stable requires (a) a contracting baseline, (b) a bounded
  correction, **and** (c) not feeding back `q` — and (a)+(c) for a discharge scheme *is*
  "route storage, read out `q`", i.e. you have rebuilt the hybrid. The design converges on
  the hybrid because the **choice of stable carried variable is forced**, not optional.
- **Decision / takeaway.** Do **not** pursue "upgrade theta's baseline to routed physics" as
  a stability fix — it keeps `ρ(J) > 1`. Residual-on-a-physics-baseline is *necessary but not
  sufficient*; the hybrid works because the baseline is **a contraction in the stable state
  variable**, not because it is a physics first guess. A **bounded-correction theta**
  (`q_new = q_baseline + bound·tanh(Δ)`, `q` still the state) remains valid only as an
  *ablation* to confirm this empirically — expect it to be modestly less explosive but still
  `ρ(J) > 1` and strictly inferior to the hybrid, since bounding `Δ` limits one-step growth
  but cannot move the fed-back Jacobian's spectrum below 1. Full reasoning: the B/C-hybrid
  thread in [TODO.md](TODO.md) and
  [notes/mass_balance_formulations.md](notes/mass_balance_formulations.md) §4.2 / §6.


# IMPLEMENTED 23-10-2026

## Diagnostic-metric convention for A/B across mass-balance formulations

**Status: IMPLEMENTED (see [TODO.md](TODO.md) §3h and the implementation notes at the
end of this entry).** Several MB
diagnostics were written under the `ThetaKinematicWave` assumption that **`q` is the
fed-back state** and **`h` the stiff derived readout**. The hybrid
(`MuskingumContinuityHybrid`) **switches those roles** (`h`/storage is the carried
state, `q` a continuity readout out of the loop), so reported side-by-side in one
hpar CSV the affected columns are `NaN`/empty for the hybrid arm or silently mean
something different, making the A/B over `model.mb_formulation` misleading
(surfaced on the E15 search). Decision: **separate the axis of comparison (scientific
skill, must be identical across arms) from the mechanism diagnostic (stability, must
be meaningful per mechanism)** and treat each with a different strategy.

- **Scientific-skill metrics → one formulation-agnostic path, no switching.** All
  skill numbers are computed post-hoc from the physical `val_pred.nc`/`val_true.nc`
  fields and must never route through a layer-internal readout or be gated on the
  formulation. `q` is physical discharge in both arms (readout in the hybrid, state
  in theta), so `river_q_performance_metrics` (KGE, r/α/β, PBIAS, peak_ratio, FHV,
  per-node NSE), `river_h` RMSE/NSE/spatial medians, and the fixed-horizon RMSE on
  `q` are already directly comparable and stay as-is.
  - **Conservation is unified:** retire the theta-only *layer-internal* volume budget
    as the canonical conservation number and promote the **layer-free**
    `mb_residual_diagnostics` / `_analyze_mb_residual` (recomputed from the `q` & `h`
    fields, already "applies to any model with or without a MB layer") to the single
    conservation metric for both arms. The hybrid's exact continuity readout drives
    its field residual ≈ 0; theta exposes its structural mismatch — both land in the
    same `volume_pbias`/`drift` columns.
- **Stability metrics → one measured works-for-both headline + auto-switched analytic
  companions.** `amp` (q→h cross-amplification) and backbone contraction (h self-map
  spectral radius) measure different objects, but both proxy the per-step growth of
  the carried-state error. Define a single comparable **headline**:
  - `rollout_contraction` ρ̂ = `median_t ‖Δs_{t+1}‖/‖Δs_t‖` under teacher forcing,
    where `s` is **the formulation's own state row(s)** (dispatch only selects which
    row is the state: `q`-row for theta, `h`-row for the hybrid, via the existing
    `encoder_state`/state layout). Single orientation/target: **ρ̂ < 1 ⇒ contractive**,
    margin = 1 − ρ̂. This replaces `final_amp` as the sortable stability column.
  - **Companions (drill-down, namespaced, presence-based):** theta keeps
    `stability.analytic_gain = median(θ·dt·σ_q/σ_h)` and the realised
    `stability.q_to_h_amp`; the hybrid keeps `stability.backbone_rho = ρ(P)` (max and
    median backbone contraction, exact and horizon-independent). A companion column
    **exists only for the arm it means something for**.
- **Results-CSV schema.** The hpar scalar reader/aggregator
  (`_read_run_scalar_metrics`, `_aggregate_repetition_rows`) emits `rollout_contraction`
  for every run (the one stability column it averages) and the companions under their
  own keys, **skipping keys absent for an arm** (explicit not-applicable, never a NaN
  that silently averages to NaN — which is the current `final_amp` bug). Scientific
  columns are identical-definition across arms.
- **Loss weighting & labels (A/B fairness, not reported metrics).** Keep the
  *scientific* loss (physical `q` and `h` errors) identical across arms for a fair
  A/B; each formulation declares its internal weighting via the existing
  `mb_h_loss_weight` dispatch (hybrid returns `nothing` = plain strategy weight; theta
  keeps its q→h-stiffness compensation, the original rationale for
  `h_loss_scale="increment"`, which no longer applies when `h` is the primary state).
  Record the *effective* weight in `metrics.toml` so the comparison is auditable. Keep
  `loss_components` column names physical (`q_mse`,`h_mse`) but annotate which is the
  carried state vs the diagnostic readout per formulation.
- **Scope.** Reporting/labelling + the results-CSV schema, **not** the hybrid physics
  (which is correct). Goal: an A/B search over `model.mb_formulation` yields columns
  that are either directly comparable or clearly marked not-applicable per arm.

**Implementation notes (deviations from the proposal).**

- **ρ̂ is a one-step finite-difference gain, not a trajectory median.** Each epoch, on
  every validation batch, the carried-state rows of the teacher-forced input are perturbed
  by a fixed pseudo-random ±ε pattern (ε = 0.01 in normalised units; no RNG consumed) and
  `ρ̂ = ‖Δ(next state)‖ / ‖Δ(input state)‖` over those rows (`rollout_contraction`,
  `src/strategy.jl`); the per-epoch value is the median over batches and the last epoch is
  reported. This needs no extra rollout, does not depend on the size of the prediction
  error, and is defined for every model (all state rows for `NoMassBalance`). It is the gain
  along one fixed direction, so it lower-bounds the local spectral radius; it equals
  `‖D⁻¹PD δ‖/‖δ‖` exactly for the hybrid with `mb_residual_bound = 0` (unit-tested).
- **Names.** `metrics.toml` `[stability]`: `rollout_contraction`,
  `rollout_contraction_margin` (`1 − ρ̂`); theta: `analytic_gain`, `q_to_h_amp`; hybrid:
  `backbone_rho_median`, `backbone_rho_max` (the proposal's single `backbone_rho`).
  `[formulation]`: `kind`, `carried_state`, `readout`, effective `h_loss_weight`.
- **Backward compatibility.** `training_stability.final_amp` / `final_mb_gain` are kept
  for theta and no-MB runs (`EXPERIMENTS.md` references them); `final_mb_gain` is no longer
  written for the hybrid, where it held the backbone median under a theta label (now
  `stability.backbone_rho_median`). The hpar CSV/summary drop `final_amp` for
  `rollout_contraction` + companions (CSV: empty cell when not applicable).
- **Conservation.** `[mass_balance_residual]` gained the layer-free `volume_pbias` /
  `volume_drift` (`field_volume_bias`, same definitions as the layer-internal budget); the
  theta-only `[volume_budget]` remains as a legacy table.
- **Not done.** Revisiting the `increment` vs `absolute` default per formulation.
  (`plot_amplification` was made formulation-aware afterwards: the hybrid shows the backbone
  contraction and the measured ρ̂, no amplification curves.)
  `loss_components` keeps its physical names; the carried state / readout roles are logged
  at the start of training and recorded in `[formulation]`.

---


# IMPLEMENTED 21-10-2026

## Mass-balance redesign: reservoir backbone + continuity readout (`muskingum_continuity`)

**Status: IMPLEMENTED (A/B validation open).** A parallel `MassBalanceFormulation`
(`MuskingumContinuityHybrid`), selected by `mb_formulation = "muskingum_continuity"`;
the default `"theta_kinematic_wave"` and its checkpoints are untouched. Design:
[notes/mass_balance_formulations.md](notes/mass_balance_formulations.md) Â§4.2 / Â§6.

- **State and readout.** `h` (storage `S = hÂ·wÂ·l`) is the only carried state;
  `q = (Iâˆ’A)â»Â¹(I_lat âˆ’ Î”S/Î”t)` is a readout, never fed back. The encoder receives a
  zeroed `q` row (`encoder_state`), so `in_dim` and the checkpoint layout are unchanged
  but the dynamics cannot depend on `q`. *Open decision (a): pure readout (default).*
- **Backbone = implicit-Euler linear-reservoir cascade, not three-coefficient
  Muskingumâ€“Cunge.** `S_bb = P (S + Î”tÂ·I)`, `P = (I + Î”tÂ·D âˆ’ Î”tÂ·AÂ·D)â»Â¹`, `D = diag(1/K)`,
  `K_i = Î¼_h/Î¼_q` clamped to `[0.05, 100]Â·Î”t`. At daily steps the Courant number is â‰« 1, so
  the MC coefficient `Câ‚ƒ = (K(1âˆ’x) âˆ’ Î”t/2)/D` is negative for physical `K` (the build-time
  abort of the original plan would always fire). The reservoir form is the `x = 0` member
  of the Muskingum family with `P â‰¥ 0` (M-matrix) and spectrum `1/(1+Î”t/K_i) < 1` for any
  `K_i > 0`, with no Courant condition. `P` and `(Iâˆ’A)â»Â¹` are exact sparse inverses built
  in `O(nnz)` by a topological sweep (no dense inverse); the build aborts on a cyclic graph
  or a bad `mb_residual_bound`.
- **Residual is a bounded source, not an `h` increment.** `h_norm = h_bb + Ï_maxÂ·tanh(Î”)`
  (`mb_residual_bound = Ï_max`, default 0.5 Ïƒ_h), applied *after* the contracting backbone,
  so a raw increment (undamped integrator, constraint 4) is avoided. *Open decision (b).*
- **Nuance versus the design note.** The note says the residual "cannot move the
  spectrum". As implemented the guarantee is **bounded-input/bounded-state**: the carried
  map is a contraction plus a bounded term, so the state stays bounded for any weights; the
  learned part can still change the local Jacobian through the encoder's `h` input.
- **Conservation.** The readout satisfies `Î”S/Î”t = AÂ·Q + I âˆ’ Q` exactly for the produced
  storage. The only break is the output floor `Q â‰¥ 0` (outside the dynamics) and the
  non-negative `h` floor.
- **Not done / deferred.** The `K, x` bank and iterative variants; a rollout/volume-budget
  diagnostic for the hybrid (`layer_mb_analysis` only writes the contraction CSV);
  `amplification.png` shows the backbone contraction (labelled as such) and the measured ρ̂.

---
# IMPLEMENTED 19-10-2026 (shipped 2026-10-21)

## Four-stage pipeline + mass-balance code separation

**Status: IMPLEMENTED.** Landed as TODO steps R1–R7 (plus the R5b inwater fix)
and verified bit-for-bit against the pre-refactor fused path on a golden run
(`sava_small_v081`, seed 42, CPU+GPU); the performance acceptance gate shows no
regression (see [CHANGELOG.md](CHANGELOG.md) 2026-10-21 and
[PERFORMANCE.md](PERFORMANCE.md), STATUS AS OF 21-10-2026). All four stages are
dispatched through a `Stage` type hierarchy in `src/run.jl`
(`run_stage(::PreprocessStage/TrainStage/InferStage/AnalyzeStage, ctx)`, folded by
`AllStages`), driven by `scripts/pipeline.jl <prep|train|infer|analyze|all>`; MB
code now lives in `src/sparse_ops.jl` + `src/massbalance.jl` with a
`MassBalanceFormulation` dispatch hierarchy (`ThetaKinematicWave` /
`NoMassBalance`), and post-hoc `mb_residual_diagnostics` makes MB analysis work on
any model. The original proposal is preserved below.

- **Restructure the monolithic `run_wflow_gnn` into four independently runnable
  stages** — (1) preprocess, (2) train, (3) infer, (4) analyze — that exchange
  **on-disk artifacts**, composed back-to-back to reproduce every artifact
  produced today. Full methodology in
  [notes/pipeline_and_massbalance_redesign.md](notes/pipeline_and_massbalance_redesign.md);
  implementation checklist in [TODO.md](TODO.md) → "Code restructuring".
- **Why.** Today preprocessing products live in memory only and inference +
  analysis are fused inside `evaluate_and_write`, so analysis cannot be re-run
  without re-inference, nor inference without the in-memory preprocessing state.
  Clean stage boundaries make each re-runnable from its predecessor's artifacts
  (the post-hoc pattern `spatial_eval.jl` already proves works).
- **Stage contract.** Preprocess owns the serialized bundle
  (`norm_stats`/`postscale`/`static_arr`/topology) **and the node↔cell mapping**
  (a pure function of staticmaps/LDD + node ordering). Inference produces **only**
  gridded `(lon,lat,time)` NetCDF matching wflow's `output.nc` as closely as
  possible. Analysis recovers node arrays by gathering river cells via the
  prep-owned mapping — no per-split node dump, no ordering drift.
- **Mass-balance separation.** Move all MB code out of `gnn.jl` into
  `src/massbalance.jl`; model formulations as a `MassBalanceFormulation` dispatch
  hierarchy (`NoMassBalance` null object replaces the `nothing` sentinel;
  `ThetaKinematicWave` wraps today's layer). The forward pass collapses to a
  three-line dispatch, removing every `isnothing(mass_balance)` branch across
  `gnn.jl`/`run.jl`/`rollout.jl`/`training.jl`. Adding a new formulation = one
  struct + a few dispatch methods + a factory + a settings enum value, with **no**
  edits to the generic GNN forward. Prefer multiple dispatch over `if/else`
  ladders throughout.
- **Layer-free MB analysis.** Add a post-hoc `mb_residual_diagnostics` that
  recomputes the kinematic-wave residual **from predicted q/h fields**, so
  mass-balance analysis works on **any** trained model (MB or not). The existing
  layer-internal diagnostics (floor fraction, stiffness) remain, dispatched on the
  formulation type and run only when a layer is present.
- **Scripts consolidation.** Promote reusable logic from `scripts/` into `src/`:
  the post-hoc helpers (`resolve_staticmaps`/`load_regrid_nc`), the layer-free MB
  routing/residual (prototyped by `check_mass_balance*.jl`), and the LR/batch
  tuning toolkit (`lr_range_test`/`autotune_train`). Thin drivers + benchmarks
  stay in `scripts/`; `smoke_test_sparse.jl` migrates into the test suite;
  `plot_ldd.jl`'s network drawing factors into `src/plot.jl`.
- **Performance invariants preserved (non-negotiable).** The `_topology_mul`
  rrule, `SparseConv` three-path dispatch + `precompute_batched`, CuSPARSE CSR
  conversions, zero-copy per-node reshape, and CPU-build-before-`gpu` ordering
  must be byte-for-byte preserved; `benchmark_message_passing`/`benchmark_rollout`
  are the before/after acceptance gate.
- **Migration** is a 7-step, individually-testable, reversible sequence;
  equivalence is checked by diffing the artifact set of a small golden run
  (`test_sava_small_v081`).

---

# IMPLEMENTED 19-10-2026 (shipped 2026-10-21)

## Subcatchment error-attribution diagnostic (post-hoc)

**Status: IMPLEMENTED** (TODO §3e, [src/attribution.jl](../src/attribution.jl),
[scripts/subcatch_error_attribution.jl](../scripts/subcatch_error_attribution.jl)).
Open: the Tier-2 counterfactual and a run on a non-diverged full `sava_v081` model.

- **Add a post-hoc analysis that attributes downstream error to the subcatchments
  that inject it**, testing the hypothesis that *some subcatchments contribute
  disproportionately to downstream error* and that this correlates with WFLOW
  subcatchment attributes (stream order, slope, soil, reservoir presence, …).
  Full methodology in
  [notes/subcatchment_error_attribution.md](notes/subcatchment_error_attribution.md);
  implementation checklist in [TODO.md](TODO.md) §3e.
- **Why incremental, not raw outlet NSE.** Discharge accumulates downstream, so a
  per-outlet metric conflates *locally injected* error with *advected* error. The
  decisive quantity is the **incremental** error a subcatchment adds on top of
  what it receives:
  `e_local(S,t) = [Q_pred(o)−Q_true(o)] − Σ_i [Q_pred(u_i)−Q_true(u_i)]`
  for outlet `o` and immediate upstream sub-outlets `{u_i}`, plus an
  advected-vs-local split and a size-normalised specific-injection metric.
- **Post-hoc, like every analysis in the repo.** Consumes only the artifacts
  `run_wflow_gnn` already writes (`output/<split>_{pred,true}.nc`) plus
  `staticmaps.nc` (`wflow_subcatch*`, `wflow_gauges*`, `wflow_ldd`,
  `wflow_streamorder`, `wflow_uparea`, channel/soil/reservoir attributes) — no
  retraining; the primary difference-of-errors method needs no forward pass
  (mirrors `scripts/spatial_eval.jl`). Only an optional Tier-2 boundary-forced
  counterfactual re-runs inference on the fixed weights.
- **Subcatchment definition.** Prefer WFLOW-native `wflow_subcatch` + `wflow_gauges`
  outlets (attributes map one-to-one); fall back to LDD-derived incremental
  catchments split at above-threshold confluences when the gauge set is too
  sparse. A configurable size threshold enforces "sufficiently large" and avoids
  the degenerate dry-headwater/floor regime.
- **Scope / open items.** Depends on a verified subcatchment **tessellation** for
  the incremental form; reservoirs/lakes break simple routing and are flagged;
  the test is under-powered on `sava_small` and should be run on `sava_v081`
  (many subcatchments). Partly unblocks the TODO §2b "no gauge concept" item.

---

# IMPLEMENTED 08-09-2026 (shipped 2026-09-11)

## System water-volume and longitudinal upstream validation diagnostics

**Status: IMPLEMENTED.** Both diagnostics landed on 2026-09-11 (see
[CHANGELOG.md](CHANGELOG.md)): `volume_budget_diagnostics` +
`plot_volume_budget` + `volume_pbias`/`volume_drift` metrics for the storage
diagnostic, and the `plot_downstream_timeseries` percentile-ladder + inset
generalisation with `[eval].upstream_points` (default 5) for the longitudinal
plots. The single-outlet `argmax(upstream_area)` convention was taken; the
multi-sink variant remains a documented future extension.

- **Add a system water-volume diagnostic on the validation set, computed for
  BOTH prediction and ground truth.** Total storage
  `V(t) = Σ_i h_i(t) · w_i · l_i` (m³) is reduced from the per-node physical
  series already produced by `rollout_mb_diagnostics` (`src/rollout.jl`), using
  `w_i · l_i = postscale_q_i / postscale_h_i` from the `MassBalanceLayer`. Both
  the `pred_h` and `true_h` matrices are summed, so `V_pred(t)` and
  `V_true(t)` are always plotted and scored together — the diagnostic is a
  **pred-vs-truth storage-tracking** signal, not a conservation check (the river
  is an open system; local conservation is already guaranteed by the hard-MB
  layer). Two framings are recorded:
  - **Storage series** `V_pred(t)` vs `V_true(t)` over the validation
    trajectory, plus headline scalars written to the run's metrics TOML:
    **volume PBIAS** (`V_pred` vs `V_true`) and **volume drift** (slope of
    `V_pred − V_true` over the horizon). Drift is the integrated signature of the
    compounding `river_h` error flagged in the `s2_stability` post-mortem, which
    per-cell RMSE hides.
  - **Budget closure** for both pred and truth: cumulative lateral inflow
    `Σ inwater·Δt`, cumulative outlet outflow `Σ q_outlet·Δt`, and
    `ΔV(t) = V(t) − V(0)`. For the hard-MB model
    `ΔV = Δt · Σ_i net_flux_i` holds by construction, so the pred budget closing
    to ~0 residual doubles as a self-test; the truth budget need not close
    through the daily discretisation, which is itself informative.
- **Rationale for computing both.** Comparing the model's storage trajectory to
  the ground-truth storage trajectory (rather than to a constant) is what makes
  volume drift/PBIAS interpretable; a truth-only or pred-only curve carries no
  accuracy information.
- **Add longitudinal upstream timeseries plots.** Generalise
  `plot_downstream_timeseries` (`src/plot.jl`, currently outlet-only via
  `argmax(upstream_area)`) to a **percentile ladder over `upstream_area`** —
  outlet (max) → headwater (min active) — with the number of points **K
  configurable via TOML, default 5**. Each node reuses `plot_timeseries`, with a
  **small per-panel inset** showing the node's location within the catchment
  (all active nodes in grid space, selected node highlighted). Purpose: localise
  *where* along the network routing error is injected vs merely advected, and
  expose the regime-dependence of the `river_h` failure (low-flow / small-area
  headwaters vs the outlet).
- **Cadence: end-of-run only.** Both diagnostics are derived from the
  date-range validation rollout already produced for the MB plots — no new
  rollout cost and no per-epoch overhead. A per-epoch volume-drift scalar is
  deferred.
- **Open question carried into TODO.** Outlet definition for the outflow term
  (single max-`upstream_area` node vs all sink nodes) is left to the engineering
  task; multi-outlet basins need the sink-set variant.

---

# STATUS AS OF 07-09-2026

## Peak-weighted Huber loss: implementation and device-safety

- **Peak-aware Huber is the supported alternative to MSE.** Training keeps MSE
  as default but supports `loss_type = :huber` with tunable
  `peak_delta`/`peak_lambda`/`peak_gamma`/`peak_w_max`. Weights are computed
  from untransformed targets and normalised by total weight, so peak emphasis is
  explicit without changing the base optimisation interface.
- **Per-node peak statistics are train-split derived and threaded explicitly.**
  `peak_node_stats` (98th percentile / IQR) is computed from training graphs and
  passed through training/loss evaluation so peak weighting is tied to local node
  regimes rather than a global pooled threshold.
- **GPU safety rule: fallback tensors must be allocated on the input device.**
  Loss-path fallback arrays now use device-matched `similar`/`fill!` helpers
  (`_same_device_fill`, `_same_device_falses`) instead of host `ones`/
  `Float32[...]` literals. This avoids CUDA kernel argument type violations in
  Zygote-broadcasted loss code and is now the required pattern for future loss
  fallback allocations.

---

## Rollout-path equivalence: fixed-horizon metric vs date-range trajectory

- **The two autoregressive rollout paths are equivalent from the same initial
  state.** The batched fixed-horizon anchor eval (`fixed_horizon_metrics` /
  `build_fixed_horizon_eval` in `src/rollout.jl`) and the single-trajectory
  date-range path (`evaluate_trajectory`) share the same state update and
  `forcing_next` convention, seed `states0` from `graphs[s].ndata.state`, and
  both run from the restored best-epoch checkpoint. A same-start regression in
  `test/test_training.jl` guards this to tolerance.
- **The earlier "discrepancy" was a diagnostic-interpretation issue, not a bug.**
  The fixed-horizon metric diverges from stiff high-flow-start anchors while the
  single benign date-range trajectory stays bounded — a real *conditional*
  instability of the MB rollout operator, surfaced (not caused) by the anchor
  eval. Model-selection metrics (`fixed_horizon.*`, `val_peak_ratio*`) are
  therefore trustworthy as a stability signal; the open work is the instability
  itself (`mb_theta`, noise, detached rollout), tracked in TODO.md.

---

# OLD STATUS AS OF 27-08-2026

*Everything below this header predates the introduction of these structured
status logs; it back-fills decisions made before 27-08-2026.*

---

## Model architecture: encode–process–decode GNN

- **GNN emulator of Wflow river routing.** The graph mirrors the river network
  (river mask + local drainage direction); nodes are river cells, edges follow
  drainage. Encode–process–decode with a physics decoder. Training data comes
  from a multi-decadal Wflow simulation.
- **Fixed-topology message passing via SpMM, not scatter-gather.** Neighbour
  aggregation `out[i] = Σ_{j→i} h[:,j]` is a sparse matrix–dense multiply
  `(A·hᵀ)ᵀ`. `SparseConv` uses cuSPARSE SpMM, fastest on GPU (~1.6× over
  `GraphConv` sparse; scatter slowest). See
  [notes/efficient_message_passing_with_edge_features.md](notes/efficient_message_passing_with_edge_features.md),
  [notes/message_passing_notes.md](notes/message_passing_notes.md).

## Mass balance: hard constraint

- **Hard constraint, not soft penalty (Option B).** The decoder predicts only
  `Δq` (`out_dim = 1`); `river_h` is derived analytically from the kinematic-wave
  water balance every step, so conservation is exact by construction. Soft
  penalty (A) and constrained-projection (C) rejected. See
  [notes/mass_balance_notes.md](notes/mass_balance_notes.md).
- **Fully-implicit discretisation (all fluxes at t+1).** Verified vs real Wflow
  output (median |residual| = 0, max 7e-4 m) against semi-implicit and lagged
  schemes which were wrong. Requires threading `forcing_next` (inwater at t+1).
- **Gradients flow through the mass balance, weighted.**
  `h_loss_weight = σ_h/(dt·σ_q)` equalises q and h gradient magnitudes
  (unweighted h-loss is ~dt× too strong, collapses q→0). Runtime-derived, not
  persisted to TOML.
- **Positivity floors in physical units, inside the layer.** A z-scored floor
  once forced ≥ mean discharge and collapsed h to 0 — a fixed bug.
- **θ-method implemented** (`mb_theta`, default `1.0` = fully implicit);
  `θ* = σ_h/(dt·σ_q)` cancels gradient stiffness. See
  [notes/mass_balance_stability_notes.md](notes/mass_balance_stability_notes.md).
- **Confirmed empirically:** the hard constraint is a *rollout governor* — MB-off
  diverges to Float32 overflow while MB-on stays finite over 1906 steps.
- **Manning rating is NOT used as a hard constraint.** Tested against Wflow over
  8.1M cell-steps, the daily-averaged rating holds only qualitatively (~15–23% of
  samples within ±25% even in the best wet/quasi-steady/in-bank regime; worse
  under unsteady / overbank flow). Daily-averaging a nonlinear law (Jensen +
  rising/falling-limb hysteresis) is the dominant error, not calibration. At most
  a one-sided soft cap on over-prediction; never a hard constraint. See
  [notes/mass_balance_stability_notes.md](notes/mass_balance_stability_notes.md).

## Normalisation & features

- **Per-variable z-score + physical postscale.** `river_q` area-normalised
  (specific discharge), `river_h` scaled by `w·l/A`; the MB layer stores inverse
  constants and evaluates physics in physical units. Stats fit on train split.
- **Nonlinear input scaling is encoder-input-only.** A selectable per-variable
  scheme (`log1p`/signed-log/`asinh` then re-z-score, auto scale = median non-zero
  `|x|`) is applied inside the model by a non-trainable first encoder layer, not in
  the data pipeline. Baking it into `ndata.state/forcing` would break the MB layer's
  affine physical-unit de-normalisation (routing additivity) and require inverses in
  `rollout.jl`/`analysis.jl`; the in-model design leaves data, `norm_stats`
  `(mean, std)`, `postscale`, MB, loss and de-normalisation untouched, so the MB
  budget is bit-unchanged and no inverse path exists to get wrong. Cost: one
  elementwise op per forward pass, and only when a scheme is configured. Static
  variables keep `STATIC_TRANSFORMS`.

## Training

- **Custom `_topology_mul` rrule** returns `NoTangent()` for the adjacency,
  avoiding a dense `∂A` (~17 GB at batched `(B·N)²`) — the OOM fix. Complementary
  to `@functor` field restriction (keeps `A` out of the optimiser). See
  [notes/training_tuning_notes.md](notes/training_tuning_notes.md).
- **Static features threaded separately** (removed from `GNNGraph.ndata`) for
  explicit data flow and a cleaner Zygote path; net GPU memory ≈ unchanged.
- **Curriculum learning:** rollout-length curriculum (`steps = [1,2,5,8,10]`)
  with a curriculum LR schedule and BPTT via `Zygote.checkpointed`; gradient
  clipping + adaptive backoff on non-finite/unstable epochs.
- **Ensemble rollout path** for GPU throughput (~2.5× per-member gain).
- **Batched training uses a precomputed block-diagonal SpMM**, ~2× faster than
  the reshape trick at batch size 16 on GPU (a single cuSPARSE call parallelises
  across all batch elements). `precompute_batched(model, B)` must be called on
  CPU **before** `Flux.gpu`, and re-synced whenever `B` changes. On CPU the
  reshape-trick fallback wins. See
  [notes/message_passing_notes.md](notes/message_passing_notes.md).
- **Curriculum LR schedule = SGDR-style warm restarts.** Monotone decay fails
  because each curriculum depth increase opens a *new, harder* objective; instead
  cosine decay within each phase, a linear warmup (`lr_warmup_epochs`) at each
  restart, and a geometrically shrinking peak (`lr_peak_decay`) per phase, with
  phase boundaries driven by `strategy.durations`. Batch↔LR follows **sqrt**
  scaling (Adam), not linear. Watch `grad_norm` at phase restarts as the
  overheating signal. See
  [notes/training_tuning_notes.md](notes/training_tuning_notes.md).
- **Autotune infrastructure** (`scripts/autotune_train.jl`): a horizon-1 LR
  range test (Leslie Smith) plus a batch-size estimator size the LR and batch
  before launch. The range test is teacher-forced / horizon-1 and blind to
  multi-step rollout collapse, so the autotuned LR is treated as an upper bound.