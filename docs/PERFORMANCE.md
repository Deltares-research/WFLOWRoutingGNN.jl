This document serves as an archive of benchmarks, listing the computational performance of the mission critical aspects of the project.

Full methodology and tables in
[notes/timing_findings.md](notes/timing_findings.md),
[notes/message_passing_notes.md](notes/message_passing_notes.md),
[notes/training_tuning_notes.md](notes/training_tuning_notes.md).
Model unless noted: `experiments/test_sava_v081`, 8235 nodes, hidden 64,
3 SparseConv layers.

> **Measurement caveat:** GPU kernels launch asynchronously — always
> `CUDA.synchronize()` before reading the clock, warm up 1–3 calls, report the
> **median**. An inference step = one forward pass; a training step =
> forward + backward + optimiser. Never compare training per-batch time to a
> forward-only step. Verify from the printed table, not the shell exit code
> (benign CUDA 13.1-vs-13.2 stderr warning makes exit non-zero on success).

---

# ADDENDUM 13-11-2026 — WFLOW baseline refresh: single- vs multi-threaded

**Supersedes the WFLOW baseline in the 04-11-2026 addendum below.** The WFLOW
timing capture was re-run and now exists in two threading configurations, both
on the **same 8235-node Sava domain**, **daily dt (86400 s)**, kinematic-wave
river routing only (the component the GNN replaces), n=2191 steps each:

| WFLOW config | file | min | median | mean | max |
|---|---|---|---|---|---|
| single-threaded | `…/outstate/river_routing_times_single_thread.txt` | 93 ms | **309 ms** | 383 ms | 1635 ms |
| 24-threaded | `…/outstate/river_routing_times_24thread.txt` | 55 ms | **284 ms** | 356 ms | 1663 ms |

(Path: `models/sava_v081_short/run_historical/outstate/`.)

**Key finding — WFLOW river routing barely parallelizes.** 24 threads buy only
~8% at the median (309 → 284 ms) and ~7% at the mean. Kinematic-wave routing is
dominated by the sequential upstream→downstream dependency, so throwing cores at
it yields almost nothing. **This makes the GNN comparison threading-insensitive:**
the surrogate's advantage is essentially the same whether WFLOW runs on 1 core or
24. (The earlier single-file median of 325 ms was a prior capture; the refreshed
single-threaded file is 309 ms.)

**Refreshed speedups** (GNN = E27, full domain, 3 layers; numbers unchanged from
the 04-11 addendum — only the WFLOW denominator is updated):

| GNN mode | per-step | vs WFLOW 1-thread (309 ms) | vs WFLOW 24-thread (284 ms) |
|---|---|---|---|
| CPU single | 35.8 ms | **8.6×** | **7.9×** |
| GPU single (stepped rollout) | 3.0 ms | **103×** | **95×** |
| GPU single (tight-loop kernel cost) | 1.6 ms | **~193×** | **~178×** |
| GPU ensemble B=16 | 2.48 ms/member | **125×**/member | **115×**/member |

**Conclusion.** The GNN CPU single-member step (35.8 ms) is ~8× faster than even
**24-threaded** WFLOW routing — i.e. the surrogate beats WFLOW's best-threaded
numerical routing on a single thread's worth of work. On GPU it is ~95–180× per
step depending on harness, and a full 16-member probabilistic ensemble step
(2.48 ms/member) is still far cheaper in wall-time than a single WFLOW step at
any thread count. Mission priority #1 (rollout speed) holds against the
strongest WFLOW baseline, not just the single-threaded one.

---

# ADDENDUM 04-11-2026 — WFLOW native routing vs GNN surrogate (E27, 3-layer)

**The surrogate-vs-numerical speedup number.** Compares WFLOW.jl's own river
routing against the GNN emulator on the **same 8235-node Sava domain**.

**WFLOW baseline.** `models/sava_v081_short/run_historical/outstate/river_routing_times.txt`
— kinematic-wave river routing, **single-threaded CPU** (`nthreads()=1`), **daily
dt (86400 s)**, exactly the component the GNN replaces. n=2191 steps:
**median 325 ms/step** (mean 405, min 95, max 1710). Each step advances one day,
directly comparable to one GNN forward.

**GNN baseline.** E27 = `experiments/sava_v081_e27_fulldomain_3layers/…_hps01_s01`
— full domain 8235 nodes, hidden 64, **3 SparseConv layers**, `muskingum_continuity`
hybrid. Chosen as the 3-layer counterpart to the archived `test_sava_v081`.
Benchmarked under quiet background load (CPU 15%→4%, GPU idle 469–628 MiB/4096 MiB,
44–58°C before/after).

**Two harnesses, two honest numbers (see note below).** The GNN per-step GPU
cost depends on which harness you use, and both archived and E27 agree under each:

| harness | archived `test_sava_v081` | E27 (13-11) |
|---|---|---|
| `benchmark_inference_vs_train.jl` rollout step (tight loop, min) | 1.09 ms | **1.53 ms** |
| `benchmark_inference_vs_train.jl` rollout step (median) | 1.38 ms | **1.63 ms** |
| `benchmark_rollout.jl` single (stepped rollout, median) | 3.0 ms | **3.0 ms** |

**No regression.** E27 and the archived 3-layer model land in the same place
under each harness. The ~1.6 ms vs 3.0 ms gap is *measurement method*, not model:
the tight loop re-times one fixed timestep 100× with the GPU queue saturated
(launch latency hidden → true back-to-back kernel cost ≈ 1.5 ms); the stepped
rollout walks 100 distinct timesteps with a **per-step `CUDA.synchronize()`**, so
each step pays full launch + host-sync latency and cannot pipeline (≈ 3.0 ms).
That sync-per-step overhead is the same ~45% host-side cost the kernel profile
flagged (GPU busy 2.9 ms, wall 6.35 ms). Single-member GPU is launch-bound
(~74 kernels/step), which is why the ensemble is the real deployment number.

**Speedup vs WFLOW (325 ms/step), full rollout benchmark (`benchmark_rollout.jl`):**

| device | mode | per-step median | speedup vs WFLOW |
|---|---|---|---|
| CPU | single | 35.8 ms | **9.1×** (fair: both single-threaded CPU) |
| CPU | ensemble B=16 | 42.0 ms/member | 7.7×/member |
| GPU | single (stepped) | 3.0 ms | **108×** |
| GPU | single (tight-loop kernel cost, 1.6 ms) | — | **~200×** |
| GPU | ensemble B=16 | 2.48 ms/member | **131×**/member |

**Conclusion.** On the **same CPU footing** the GNN is ~9× faster than WFLOW's
numerical routing. On the GPU the honest end-to-end stepped-rollout cost is
~108× faster per step; the bare kernel cost (1.6 ms, launch latency hidden) is
~200×. A full 16-member probabilistic rollout costs 2.48 ms/member — a complete
16-member ensemble step is still cheaper in wall-time than a *single* WFLOW step.
This is the mission priority #1 (autoregressive rollout speed) justification for
the surrogate. The E27 ensemble 2.48 ms/member vs archived 1.19 ms/member is the
one genuine open gap (likely 4 GB occupancy + the hybrid's second SpMM), not a
regression in the forward network.

---

# ADDENDUM 04-11-2026 — full-domain (E25) inference DOES fit on 4 GB

**Correction to an earlier claim.** The 04-11 status below benchmarked a
323-node proxy and stated the full `sava_v081` domain "does not fit the 4 GB
laptop GPU." That is wrong for **inference**. The full-domain, 8-layer
`muskingum_continuity` hybrid rolls out on the 4 GB GPU for both single and
B=16 ensemble — inference retains no autograd graph, so model size, not training
memory, is the only constraint, and it fits. What does *not* fit is **training**
(fwd+bwd retains the per-layer × per-step BPTT graph, doubled by the hybrid's two
SpMMs). The distinction is training-memory, not node count.

**Model.** `experiments/sava_v081_e25_fulldomain_kmin002/…_hps01_s01` — **8235
nodes**, hidden 64, **8** `SparseConv` layers, `mb_formulation="muskingum_continuity"`,
`mb_residual_bound=8.0`, `mb_K_min_dt=0.002`, `nnz(P)=2 647 301`. 50-step window.
Persisted to that run's `metrics/performance.toml` (`rollout_benchmark`).

| Device | Mode | Per-member median | Per-member speedup |
|---|---|---|---|
| GPU | single | **8.36 ms/step** | — |
| GPU | ensemble B=16 | **4.11 ms/step/member** | **2.03×** |

Observations:
- The **full-domain hybrid single-step (8.36 ms)** is almost identical to the
  **323-node proxy single-step (7.73 ms)** — at these sizes the GPU is still
  largely launch-latency bound, so an 25× node increase barely moves the
  per-step wall time. The two SpMMs (`nnz(P)=2.6 M`) have not yet overtaken the
  launch floor.
- Ensemble per-member speedup is **lower at full domain (2.03×) than at the
  323-node proxy (11.39×)**: at 8235 nodes each member already carries enough
  arithmetic to fill more of the GPU, so there is less launch latency left to
  amortise, and 16 members compete for the 4 GB budget. This is the expected
  direction — batching helps most when the single-member step is most
  latency-starved.
- This supersedes the "re-baseline needs a ≥16 GB GPU" caveat **for inference**:
  the surrogate-vs-Wflow inference number can be taken locally. A ≥16 GB GPU is
  still needed only for full-domain **training** at 8 layers.

---

# ADDENDUM 04-11-2026 — forward decomposition (network vs physics)

**Why is E25 GPU inference slower than the archived 3-layer `test_sava_v081`?**
It is the **network depth, not the hybrid physics.** `scripts/decomp_forward.jl`
splits one forward into `decoder_delta` (encoder + the `nlayers` `SparseConv`
layers + decoder) and `apply_formulation` (the mass-balance physics), timed with
the same warm-up / `CUDA.synchronize()` / `time_ns()` / median convention as the
rollout benchmark. E25 full domain (8235 nodes, 8 layers, hybrid), GPU, median ms:

| Phase | min | median | share of full |
|---|---|---|---|
| `decoder_delta` (encoder + 8× `SparseConv` + decoder) | 2.71 | 5.64 | **90.3 %** |
| `apply_formulation` (hybrid, 2 SpMMs, `nnz(P)=2.6 M`) | 0.42 | 0.61 | **9.7 %** |
| full forward | 2.80 | 6.35 | 100 % |

Interpretation (compare on `min`, which has the least launch jitter):

- E25 GPU forward `min` 2.80 ms vs archived `test_sava_v081` (3 layers, θ-KW,
  1 SpMM) GPU forward `min` ~1.03 ms → **2.72×**, almost exactly the layer ratio
  **8/3 = 2.67×**. The processor scales ~linearly with depth (each `SparseConv`
  is one topology SpMM + two dense matmuls), and it is **90 %** of the forward.
- The **hybrid formulation is cheap**: ~0.6 ms / 9.7 %, despite two SpMMs and
  `nnz(P)=2.6 M`. The restructure did not slow the compute path; the model is
  simply deeper and slightly heavier.
- **Re-prioritisation for this model.** Broadcast-fusion inside the hybrid
  (RECOMMENDATIONS §3) only touches that ~10 % slice, so its *inference* upside
  on E25 is small — its value is in **training**, where the physics runs twice
  (fwd+bwd). The **type-instability fix (§1)** matters more for inference because
  it is paid in **every one of the 8 `SparseConv` layers** (90 % slice) plus the
  physics.

Persisted/raw: `decomp_e25_out.txt` (repo root); script `scripts/decomp_forward.jl`.

---

# ADDENDUM 04-11-2026 — GPU kernel profile (where the 90 % network slice goes)

`scripts/profile_forward.jl` wraps `CUDA.@profile` around 20 warmed E25 forward
passes (8235 nodes, 8 layers, hybrid, B=1). Raw table in `profile_e25_out.txt`.
Totals below are divided by 20 to give **per-forward** figures.

**Device (GPU-busy 2.90 ms/forward) — top kernels:**

| Kernel | calls/fwd | ms/fwd | what it is |
|---|---|---|---|
| `gpu_broadcast` (swish-fused) | 8 | **0.55** | per-layer `σ.(W_self·h .+ W_neigh·neigh .+ bias) .+ h` |
| `cusparse csrmm` | 8 | **0.53** | per-layer topology SpMM (`A·hᵀ`) |
| `ampere_sgemm_nn` | 11 | 0.44 | dense GEMM (`W_self·h`) |
| `ampere_sgemm_nt` | 8 | 0.37 | dense GEMM (`W_neigh·neigh`) |
| `cusparse csrmv` | 2 | 0.29 | hybrid `P`/`R` applies (vector path at B=1) |
| `gpu_setindex` | ~7 | 0.27 | slices / state writes |
| cuSPARSE setup (`matrix_scalar_multiply` + `csr_partition`) | ~18 | 0.20 | per-SpMM scaling/partition overhead |

**Host (CPU-side API 2.19 ms/forward — 59.6 % of the trace):**

| API | calls/fwd | note |
|---|---|---|
| `cuMemAllocFromPoolAsync` | **99** | one pool alloc per temporary (every matmul/broadcast/`vcat`/slice) |
| `cudaLaunchKernel` + `cuLaunchKernel` | **74** | kernel launches per forward |
| `cuMemcpyHtoDAsync` | **40** | host→device copies per forward (all inputs already on-device — unexpected) |

**Interpretation.**

- The forward is **already well-optimised**: broadcasts are fused (one swish
  kernel per layer, not ~5), the SpMM uses the topology rrule, and the hybrid
  physics is fused into ~5 elementwise kernels. The restructure did not add fat.
- The GPU is busy only **2.90 ms** but the step takes **6.35 ms** median, so
  **~45 % is host-side** launch/alloc latency **even at 8235 nodes** — the model
  is still partly launch-bound, not arithmetic-bound. This is why an 25× node
  increase barely moved per-step time (E25 addendum).
- The two biggest device kernels are the **per-layer swish-broadcast (0.55 ms)**
  and the **csrmm SpMM (0.53 ms)**; the two dense GEMMs together are 0.81 ms.
- **99 allocations and 74 launches per forward** are the real overhead budget,
  consistent with the §1 type-instability allocations and the GEMM/broadcast
  kernel count.

## RECOMMENDATIONS (refined with the kernel profile)

In addition to the four standing recommendations below, the profile makes these
concrete, code-level inference wins visible — all A/B-testable with
`scripts/decomp_forward.jl` + `scripts/benchmark_rollout.jl`:

1. **Capture the rollout step in a CUDA graph** (CUDA.jl `@captured` / manual
   graph capture). Highest-leverage GPU inference win: with 74 launches/forward
   and ~45 % host-bound time, replaying a captured graph collapses per-launch CPU
   cost. Rollout is the ideal target — fixed shapes, same kernels every step.
2. **Merge the two per-layer dense GEMMs.** `W_self·h` and `W_neigh·neigh` are
   two separate `sgemm` launches (19/forward). Stacking `[W_self W_neigh]·[h;
   neigh]` is one GEMM — fewer launches, better occupancy. Helps **both** devices.
3. **Find the 40 host→device copies/forward.** All inputs are pre-staged on the
   GPU, so these are unexpected (likely per-step scalar uploads or cuSPARSE
   workspace). If per-step scalars, hoist them to device constants once.
   *(Hypothesis — confirm with a finer `CUDA.@profile` trace before acting.)*
4. **(hybrid, low priority) Route `P`/`R` through `csrmm` even at B=1.** The
   vector path (`csrmv_v3`, 145 µs/call) is slower per call than `csrmm`
   (67 µs); physics is only 9.7 %, so this is a minor win.

The standing four (type instability, gate diagnostics, fuse hybrid broadcasts,
re-baseline) remain valid; §1 is reinforced by the 99-allocs/forward figure.

---

# STATUS AS OF 04-11-2026 (post-restructure r1-r7 re-assessment; muskingum_continuity hybrid)

## SUMMARY

**When / code state.** Benchmarks run 04-11-2026 against `HEAD = 3b0cad8`
(*"bug fix movie plot; update docs"*). This is a re-assessment after the
`r1`–`r7` restructure (`ec3618a`…`8f6bcce`), the new `MuskingumContinuityHybrid`
mass-balance formulation (`2c9bb24`), the new input-normalisation layer
(`ecefd2e`), and the configurable K-clamp (`f7a8c4b`). The forward pass is now
split into `decoder_delta` (encode→process→decode) + `apply_formulation`
(physics); `WflowGNN` is parametric on the formulation type
(`WflowGNN{M<:MassBalanceFormulation}`).

**Device / specs.**

| | |
|---|---|
| CPU | 12th Gen Intel Core i7-12800HX, 31.5 GB RAM |
| GPU | NVIDIA RTX A1000 Laptop, **4 GB VRAM** (small) |
| Julia | 1.12.6 · CUDA functional = true |

**Model benchmarked.**
`experiments/sava_small_v081_e26_backbone_only/…_hps01_s01` — **323 nodes**,
hidden 64, **8** `SparseConv` layers, `mlp_layers=2`,
`mb_formulation="muskingum_continuity"` (backbone only, `mb_residual_bound=0`),
`mb_K_min_dt=0.01`. Chosen as the most recent trained run that loads cleanly
under the restructured `load_prep`/`load_model` API. The full `sava_v081` domain
(8235 nodes) does not fit the 4 GB GPU **for training** (BPTT memory); it **does**
fit for inference — see the full-domain E25 addendum above. **Not comparable to
the archived 8235-node / 3-layer figures**, and not directly comparable to the
02-09 `θ`-kinematic-wave numbers below (different, heavier formulation).

Persisted artefacts:
[experiments/sava_small_v081_e26_backbone_only/sava_small_v081_e26_backbone_only_hps01_s01/metrics/performance.toml](../experiments/sava_small_v081_e26_backbone_only/sava_small_v081_e26_backbone_only_hps01_s01/metrics/performance.toml)
(`rollout_benchmark`, `inference_vs_train_benchmark`,
`training_diagnostic_overhead` tables).

### Inference / rollout (the surrogate-decision number)

Per-timestep, per-member wall time (median), 200-step window, B=16 ensemble:

| Device | Single rollout | Ensemble (B=16), per member | Per-member speedup |
|---|---|---|---|
| GPU | **7.73 ms/step** | **0.678 ms/step/member** | **11.39×** |
| CPU | 15.19 ms/step | 9.97 ms/step/member | 1.52× |

### Inference vs training step (horizon 1, 40 reps, median ms)

| Device | forward | rollout step | fwd+bwd | full train step | grad/fwd | train/fwd |
|---|---|---|---|---|---|---|
| GPU | 7.19 | 6.93 | 44.03 | 52.28 | 6.12× | 7.27× |
| CPU | 18.28 | 15.08 | 14.84 | 14.63 | 0.81× | 0.80× |

(The CPU `fwd < fwd+bwd` ordering is inverted by BLAS-thread contention and
large run-to-run variance at 323 nodes — the CPU forward `std` is 30 ms on an
18 ms median; treat CPU absolute numbers as indicative only.)

## IMPROVEMENTS

- **GPU ensemble per-member speedup rose to 11.39×** (was 6.78× on 02-09 with
  the θ-KW model). The block-diagonal SpMM batching path amortises the fixed
  per-launch cost over 16 members even more effectively now that each step does
  more arithmetic (two physics SpMMs — see DEGRADED). `gpu_single` 7.73 ms →
  `gpu_ensemble` 0.678 ms/member.
- **Pushforward / detached rollout gradient implemented** (`rollout_grad ∈
  {:full_bptt, :detached, :pushforward}` in `loss_function`), closing TODO §3.
  `:detached`/`:pushforward` drop the BPTT graph retention, which is the lever
  for deep-horizon training memory/speed.
- **hpar-search GPU hygiene**: `GC.gc()` + `CUDA.reclaim()` after each run
  (addresses the earlier GPU-memory accumulation / OOM risk).

## DEGRADED

- **Absolute per-step cost is higher than the θ-KW model** because
  `MuskingumContinuityHybrid` does **two** sparse solves per step (the backbone
  operator `P` and the continuity readout `R = (I−A)⁻¹`, `nnz(P)=10163`) plus a
  reservoir update and ~12 elementwise broadcasts, versus one SpMM in θ-KW. This
  is an intended accuracy/stability trade, not a regression to fix — but it
  makes the per-step physics a larger share of the budget and raises the value
  of fusing those broadcasts (RECOMMENDATIONS §7).

## HYPOTHESES

- **(Evidence) The abstract adjacency fields still cause type instability in the
  hot path — now in two layers.** `scripts/typecheck_forward.jl` on this model:
  `fieldtype(SparseConv, :A) = AbstractMatrix{Float32}` and
  `fieldtype(MuskingumContinuityHybrid, :P/:R) = AbstractMatrix{Float32}` though
  the stored values are concrete `SparseMatrixCSC`. `@code_warntype` shows
  `Body::ANY` with red `getproperty(l, :A)::ABSTRACTMATRIX{FLOAT32}` for the
  `SparseConv` forward **and** `Body::ANY` for the hybrid `apply_formulation`.
  Measured allocation fingerprints (size-independent ⇒ runtime dispatch):
  `SparseConv` forward **18 allocs / 331 308 bytes / min 316 µs**;
  `apply_formulation` **71 allocs / 28 167 bytes / min 37.5 µs** (323-node CPU).
  `WflowGNN{M}` itself is now type-stable at the top level, but the inner SpMM
  wrappers are not. This is paid every layer, every step, in rollout and
  training.
- **(Evidence) Per-batch training diagnostics remain a large logging-only tax.**
  `scripts/diag_overhead.jl` (B=8, horizon 1): the three diagnostic forwards
  (`one_step_loss` unconditional + `loss_components` + `mb_amplification` when a
  mass balance is present) cost **157.1 ms CPU / 16.6 ms GPU** vs a real train
  step of **244.7 ms CPU / 53.97 ms GPU** → **39.1 % (CPU) / 23.5 % (GPU)** of
  every batch. For the hybrid, `loss_components` dominates (82.2 ms CPU) and
  `mb_amplification` is ~free (0.003 ms). The fraction is lower than the 02-09
  θ-KW figure (50/62 %) only because the heavier hybrid train step grew the
  denominator; the diagnostics themselves did not get cheaper.
- **(Speculation) The two physics SpMMs are not yet the bottleneck at 323 nodes**
  but will scale worse than the processor on the 8235-node domain, where `R`
  (an accumulation operator, denser than `A`) has many more non-zeros. Needs the
  §6 re-baseline on a ≥16 GB GPU to confirm.

## RECOMMENDATIONS

Priority order (mission: 1 rollout, 2 training). All are behind the existing
A/B scripts (`typecheck_forward.jl`, `diag_overhead.jl`,
`benchmark_inference_vs_train.jl`, `benchmark_rollout.jl`).

1. **Parameterise the adjacency fields (highest-confidence, both devices).**
   Make `SparseConv.A`/`A_batched` and `MuskingumContinuityHybrid.P`/`R`/
   `P_batched`/`R_batched` (and `ThetaKinematicWave.A_routing`/`_batched`)
   concrete type parameters, so `@code_warntype` goes red→blue and the
   per-forward dispatch allocations drop. Expect the clearest win on CPU
   rollout/training (dynamic dispatch is pure overhead there) and a smaller but
   real GPU gain. See TODO §4.
2. **Gate per-batch diagnostics to once-per-epoch** behind a `TrainSettings`
   toggle. ~1.3–1.6× shallow-horizon training speedup at zero accuracy cost.
   See TODO §5.
3. **Fuse the hybrid's elementwise broadcasts** (`S_curr`, `I_next`, `h_bb`,
   `h_pre`, `h_phys`, readout de/renormalise — ~12 broadcasts) into fewer
   kernels; profile with `CUDA.@profile`. Now worth more than for θ-KW because
   the hybrid has twice the physics. See TODO §7.
4. **Re-baseline on `sava_v081` (8235 nodes).** Full-domain **inference** now
   has a local number (E25 addendum above: GPU single 8.36 ms/step, B=16
   4.11 ms/step/member). Still open: full-domain **training** needs a ≥16 GB
   GPU (BPTT memory), and the `R`-readout scaling hypothesis should be confirmed
   there. See TODO §6.

---


Before/after on the same machine (RTX A1000 4 GB, Julia 1.12.6, identical `Manifest.toml`),
baseline = `829c432` (pre-restructure, separate worktree), after = `a8b4cba` + uncommitted R5b.
Model: `sava_small_v081_e13b_depth_floored_hps01_s01` weights (323 nodes, 8 `SparseConv`
layers, hidden 64, MB layer), 200-step window, B = 16. Median ms per step per member.

| benchmark | baseline | after |
|---|---|---|
| rollout CPU single | 8.66 | 10.01 (noise: min 5.91 vs 5.88) |
| rollout CPU ensemble | 3.78 | 3.82 |
| rollout GPU single (3 runs) | 2.35 / 2.34 / 2.26 | 2.55 / 2.15 / 7.62 (one run hit contention) |
| rollout GPU ensemble (3 runs) | 0.234 / 0.270 / 0.237 | 0.371 / 0.276 / 0.693 (min 0.20-0.23 in all) |
| message passing, 743 nodes, CPU (COO / sparse / dense / adj-sparse) | 1.66 / 1.78 / 3.60 / 2.02 | 2.16 / 1.90 / 3.65 / 2.06 |
| message passing, 743 nodes, GPU (same order) | 0.475 / 0.352 / 0.296 / 0.298 | 0.423 / 0.389 / 0.280 / 0.271 |
| batched aggregation n = 5000, B = 16, GPU sparse / blkdiag_pre | 1.647 / 0.821 | 1.654 / 0.815 |
| batched aggregation n = 5000, B = 32, GPU sparse / blkdiag_pre | 3.139 / 1.595 | 3.006 / 1.555 |

Conclusion: no regression beyond run-to-run noise. The two high GPU outliers
(0.371, 0.693) have inflated max/std (a 336 ms single-rollout spike) and did not
reproduce in the alternating reruns; the minima are identical. Absolute numbers are
not comparable with the 02-09 tables (different model/window).

Note: `scripts/benchmark_rollout.jl` now passes `include_log_upstream_area` to
`build_wflow_graph`; without it, models trained with that option fail with an input
width mismatch (9 vs 8).
---

# STATUS AS OF 02-09-2026

## SUMMARY

**When / code state.** Benchmarks run 02-09-2026 against `HEAD = 0ad6586`
(*"uppdate agent prompts"*, 2026-09-01) **with uncommitted working-tree edits**
to `src/{run,training,strategy,postprocess,WflowRoutingGNN}.jl` (working tree
dirty; `docs/CHANGELOG.md` was reset to a one-line header, so there is no
per-commit changelog to attribute these edits to). Numbers reflect that dirty
tree, not a clean tagged commit.

**Device / specs.**

| | |
|---|---|
| CPU | 12th Gen Intel Core i7-12800HX, 31.5 GB RAM |
| GPU | NVIDIA RTX A1000 Laptop, **4 GB VRAM** (small) |
| Julia | 1.12.6 · CUDA functional = true |

**Model benchmarked.** `experiments/sava_small_v081_mb_prior_increment` —
**323 nodes**, hidden 64, **8** `SparseConv` layers, `mlp_layers=2`, hard mass
balance (`mb_augment_decoder=true`, `θ=1`). This run was chosen because it is
the smallest/most-recent trained model **compatible with the current struct**:
`test_sava_small` (the nominal smallest run) fails to load — its 4-field
`WflowGNN` state predates the `augment_mb` field added 2026-08-14 (`5b75540`),
so `loadmodel!` errors on a structure mismatch. The full `sava_v081` (8235
nodes) was not benchmarked here: it does not fit the 4 GB laptop GPU. **These
numbers are therefore not directly comparable to the archived 8235-node /
3-layer `test_sava_v081` figures below** (fewer/​smaller nodes, but more and
wider layers).

Persisted artefacts:
[experiments/sava_small_v081_mb_prior_increment/metrics/performance.toml](../experiments/sava_small_v081_mb_prior_increment/metrics/performance.toml)
(`rollout_benchmark`, `inference_vs_train_benchmark`,
`training_diagnostic_overhead` tables).

### Inference / rollout (the surrogate-decision number)

Per-timestep, per-member wall time (median), 200-step window, B=16 ensemble:

| Device | Single rollout | Ensemble (B=16), per member | Per-member speedup |
|---|---|---|---|
| GPU | **1.70 ms/step** | **0.25 ms/step/member** | **6.78×** |
| CPU | 3.94 ms/step | 2.75 ms/step/member | 1.43× |

- A rollout step ≈ a bare forward pass on both devices (rollout/forward = 0.95×
  GPU, 0.98× CPU) — rollout adds no measurable overhead over the model call.
- GPU ensembling delivers a **6.78× per-member throughput gain** (vs. the ~2.5×
  archived on the 8235-node model): the single-member GPU step is launch-latency
  bound and batching 16 members fills the device far more effectively at
  323 nodes. GPU ensemble variance is also far tighter (std 0.20 vs 4.11 ms).
- CPU ensembling is a modest 1.43× (compute-bound, little launch latency to
  amortise).

### Training step

Median per-step (horizon = current_steps = 1, reps = 50):

| Device | forward | fwd+bwd | full train step | bwd/fwd | step/fwd |
|---|---|---|---|---|---|
| GPU | 1.71 ms | 11.99 ms | 13.32 ms | 6.99× | 7.77× |
| CPU | 4.37 ms | 14.56 ms | 15.17 ms | 3.33× | 3.47× |

- GPU fwd:bwd ratio (~7×) is higher than the textbook ~2.5–3× and than CPU
  (~3.3×). At 323 nodes the *forward* is almost pure launch latency (1.7 ms),
  while the backward pass launches many more (and larger) kernels through the
  Zygote tape, so the ratio inflates. Not a regression — an artefact of a tiny
  forward on GPU.
- Full-train-step distributions are heavy-tailed (GPU max 119 ms vs median
  13 ms; CPU max 538 ms): optimiser update, `isfinite`/grad-norm host syncs, and
  GC pauses. Report medians only.

## IMPROVEMENTS

- **GPU ensemble rollout throughput: 6.78× per member** (evidence:
  `rollout_benchmark.gpu_ensemble` 0.251 ms vs `gpu_single` 1.700 ms median).
  The block-diagonal single-SpMM ensemble path is doing its job and then some at
  this graph size.
- **Rollout ≈ forward (no rollout-loop overhead)** on both devices
  (`*_ratios.rollout_over_forward` ≈ 0.95–0.98).

## DEGRADED

- No prior structured status log with matching model/hardware exists, so no
  strict regression can be asserted. Relative to the archived 8235-node figures,
  absolute per-step GPU rollout is faster (1.70 vs ~2.0 ms) but on a
  much smaller graph — **not** a like-for-like comparison; treat as a new
  baseline, not a delta.

## HYPOTHESES  (evidence vs speculation)

1. **Type instability in the hot forward path — CONFIRMED (evidence).**
   `fieldtype(SparseConv, :A)` and `fieldtype(MassBalanceLayer, :A_routing)` are
   both `AbstractMatrix{Float32}` (abstract) even though the concrete stored
   value is `SparseMatrixCSC{Float32,Int64}`. `@code_warntype` on `SparseConv`,
   `MassBalanceLayer`, and the top-level `WflowGNN` forward shows `Body::ANY`
   with red `getproperty(l, :A)::ABSTRACTMATRIX{FLOAT32}` propagating `::ANY`
   through every downstream value (`neigh`, `net_flux`, `q_new`, `h_new`, `Δ`).
   Measured cost of one `SparseConv` forward (323-node CPU graph, BenchmarkTools):
   **18 allocations / 331 KB / ~289 µs** — a non-trivial, size-independent
   dispatch/boxing tax paid on *every* layer, *every* step, in both rollout and
   training. *Speculation:* parameterising the adjacency fields to their concrete
   type should remove the `::ANY` propagation and cut these allocations; needs an
   A/B to quantify the wall-clock gain (the SpMM itself may still dominate).

2. **Per-batch training diagnostics cost as much as the train step — CONFIRMED
   (evidence).** `training_diagnostic_overhead`: the logging-only forward passes
   run every batch (`one_step_loss` unconditionally, plus `loss_components` +
   `mb_amplification` when a mass balance is present) sum to **62.4 ms CPU /
   25.6 ms GPU**, versus a real train step of **61.9 ms CPU / 15.5 ms GPU** —
   i.e. **50.2% (CPU) / 62.2% (GPU)** of each batch is spent on epoch-granularity
   metrics. *Caveat / speculation:* measured at horizon = 1. At deeper curriculum
   horizons the real train step grows (BPTT over up to 10 steps) while these
   diagnostics stay ~1-step, so the fraction shrinks with horizon — but for the
   many horizon-1 epochs it is a ~2× training slowdown. Moving them to
   once-per-epoch on a single fixed batch (as `peak_epoch_diagnostics` already
   documents for itself) is the obvious fix.

3. **GPU is launch-latency bound at this scale (evidence + interpretation).**
   Single-member GPU forward 1.71 ms for a 323-node / 8-layer model, dropping to
   0.25 ms/member under B=16 batching, is the classic signature of kernel-launch
   overhead dominating arithmetic below a few thousand nodes (consistent with
   `docs/DECISIONS.md` message-passing notes). The many small per-step broadcasts
   in `MassBalanceLayer` (separate kernels for `q_phys_new`, `upstream_q`,
   `net_flux`, `h_phys_new`, re-normalise) compound this. *Speculation:* fusing
   those broadcasts would reduce launch count; unquantified.

## RECOMMENDATIONS

1. **Parameterise the adjacency fields** (`SparseConv{...,SA<:AbstractMatrix}`,
   same for `MassBalanceLayer.A_routing`/`A_routing_batched`) to restore type
   stability in the innermost SpMM. A/B with `@code_warntype` (red→blue) and
   BenchmarkTools allocations before/after. Cheapest, highest-confidence win.
2. **Gate the per-batch diagnostics** behind an epoch-level toggle (compute
   `one_step_loss`/`loss_components`/`mb_amplification` once per epoch on one
   fixed batch, not every batch). Expected ~1.3–2× training speedup at shallow
   curriculum horizons.
3. **Re-baseline on the production model.** These numbers are a 323-node /
   8-layer proxy on a 4 GB laptop GPU. Run `benchmark_rollout.jl` +
   `benchmark_inference_vs_train.jl` on `sava_v081` (8235 nodes) on a ≥16 GB GPU
   to get the real surrogate-vs-Wflow inference number, and re-train/refresh
   `test_sava_small` so a lightweight current-struct smoke model exists.
4. **(Lower priority) Fuse the `MassBalanceLayer` broadcasts** to cut GPU
   kernel-launch count; quantify with `CUDA.@profile` before committing.

---

# OLD STATUS AS OF 27-08-2026

*Everything below this header predates the introduction of these structured
status logs; it back-fills benchmarks recorded before 27-08-2026.*

---

## Inference / rollout (the number for the surrogate decision)

| Device | Single rollout | Ensemble (B=16), per member |
|---|---|---|
| GPU | **~2 ms/step** | **~1.2 ms/step/member** |
| CPU | ~25 ms/step | ~36 ms/step/member |

- **GPU ensembling ~2.53× per-member throughput**, far tighter variance
  (std 0.09 vs 10.7 ms): single-member GPU step is launch-latency bound; batching
  fills the GPU. CPU ensembling is a slight loss (0.69×).
- A rollout step ≈ one bare forward pass on both devices.

## Training step

| Device | forward | fwd+bwd | full train step |
|---|---|---|---|
| GPU | 2.57 ms | 6.63 ms | 8.53 ms |
| CPU | 34.9 ms | 99.8 ms | 102.8 ms |

- forward:(fwd+bwd) ratio ≈ 2.5–3× (textbook).
- Full train step adds side-forwards, grad-norm/`isfinite` host syncs, optimiser
  update, per-batch host→GPU transfer → ~18–27 ms/batch. Not inference.
- No unexplained speedup ever occurred — an earlier "6×" was a training-iteration
  time compared against a forward step.

## Message passing (single layer, N=743)

| Device | Fastest | Note |
|---|---|---|
| GPU | AdjMat **sparse** ≈ dense (~0.26–0.28 ms) | ~1.6× over GraphConv sparse; scatter (COO) ~0.43 ms |
| CPU | GraphConv sparse ≈ AdjMat sparse (~1.85–1.95 ms) | AdjMat dense ~2× slower |

CPU→GPU speedups ~4–13×; below a few thousand nodes launch/overhead dominates.

## GPU memory

- **OOM root cause & fix:** dense `∂A` (~17 GB at `(B·N)² = 65880²`) from
  Zygote's generic `*` rrule → custom `_topology_mul` rrule never materialises it.
- **Resident dataset ≈ 1.1 GB** for full `sava_v081` train+val (uploaded once).
  Windowing is free (overlapping windows share graph objects, deduped by
  `objectid`).
- Peak model: `peak ≈ (D_resident + M_model) + c₁·B + c₂·B·N·S`
  (`S` = unrolled steps / BPTT tape depth).